"""Recording discovery and fold handling.

Ported from ``util/data_paths.py`` and ``data_p2p/image_folder.py`` in
b2b-pretrain-charlie, trimmed to what the diffusion pretraining needs: locate
the data root, list the recordings that have both a breathing channel and an EEG
multitaper spectrogram, and apply the held-out fold definition.
"""

from __future__ import annotations

import os
import random
import socket
from dataclasses import dataclass
from pathlib import Path

NETMIT_DATA_ROOT = Path("/data/netmit/wifall/ADetect/data")
SATORI_DATA_ROOT = Path("/nobackup/users/tianhong/br-eeg-data")
ORCD_DATA_ROOT = Path("/orcd/data/dinaktbi/001/b2b/datasets")


def get_hostname() -> str:
    return socket.gethostname().lower()


def is_netmit_host() -> bool:
    host = get_hostname()
    return host.startswith("netmit") or host.startswith("vision")


def is_orcd_node_host() -> bool:
    return get_hostname().startswith("node")


def default_data_root() -> Path:
    if is_orcd_node_host():
        return ORCD_DATA_ROOT
    if is_netmit_host():
        return NETMIT_DATA_ROOT
    return SATORI_DATA_ROOT


def resolve_data_root(configured_root: str | os.PathLike[str] | None = None) -> Path:
    if configured_root:
        return Path(str(configured_root)).expanduser()
    env_root = os.getenv("BREEG_DATA_ROOT")
    if env_root:
        return Path(env_root).expanduser()
    return default_data_root()


@dataclass(frozen=True)
class Recording:
    dataset: str  # e.g. "shhs1" (the "_new" suffix stripped)
    uid: str  # file stem
    breath_dir: Path  # directory holding <uid>.npz for the chosen channel
    eeg_path: Path
    stage_path: Path
    # None when ECG was not requested or this recording has no ECG file.
    ecg_path: Path | None = None
    # <v2_data_root>/<dataroot>, when v2 extractions are enabled. A channel
    # file present there wins over the original; otherwise the original is used.
    v2_dir: Path | None = None

    def breath_path(self, channel: str) -> Path:
        if self.v2_dir is not None:
            candidate = self.v2_dir / channel / f"{self.uid}.npz"
            if candidate.is_file():
                return candidate
        return self.breath_dir.parent / channel / f"{self.uid}.npz"

    def is_v2(self, path: Path) -> bool:
        """Whether ``path`` was served from the v2 tree."""
        return self.v2_dir is not None and self.v2_dir in path.parents


def dataset_key(dataroot: str) -> str:
    return dataroot.removesuffix("_new")


def list_recordings(
    root: Path,
    dataroot: str,
    breathing_channel: str,
    eeg_channel: str,
    keep: set[str] | None = None,
    exclude: set[str] | None = None,
    ecg_channel: str | None = None,
    v2_root: Path | None = None,
) -> list[Recording]:
    """List recordings under ``<root>/<dataroot>`` present in both modalities.

    ``keep`` and ``exclude`` are sets of ``<uid>.npz`` file names, matching the
    fold files' granularity. ECG is optional: with ``ecg_channel`` set, a
    recording gets an ``ecg_path`` when ``<dataroot>/<ecg_channel>/<uid>.npz``
    exists and keeps ``None`` otherwise (bwh and sleepfm have no ECG at all).

    ``v2_root`` points at a re-extraction tree with the same layout
    (``<v2_root>/<dataroot>/<channel>/<uid>.npz``, see
    b2b-pretrain-charlie/scripts/extract_psg_sessions_v2.py). Per file, a v2
    breathing or EEG file is used when it exists and the original otherwise,
    so a partial v2 tree is fine. A recording present only in v2 is included.
    """
    base = root / dataroot
    breath_root = base / breathing_channel
    eeg_root = base / eeg_channel
    v2_base = v2_root / dataroot if v2_root is not None else None
    v2_names = lambda channel: (
        {p.name for p in (v2_base / channel).glob("*.npz")}
        if v2_base is not None and (v2_base / channel).is_dir()
        else set()
    )
    v2_breath, v2_eeg = v2_names(breathing_channel), v2_names(eeg_channel)
    if not (breath_root.is_dir() or v2_breath) or not (eeg_root.is_dir() or v2_eeg):
        raise FileNotFoundError(
            f"missing channel directory for {dataroot}: {breath_root} / {eeg_root}"
        )
    listed = lambda folder: {p.name for p in folder.glob("*.npz")} if folder.is_dir() else set()
    names = sorted(
        (listed(breath_root) | v2_breath) & (listed(eeg_root) | v2_eeg)
    )
    if exclude:
        names = [name for name in names if name not in exclude]
    if keep is not None:
        names = [name for name in names if name in keep]
    key = dataset_key(dataroot)
    ecg_root = base / ecg_channel if ecg_channel else None
    ecg_names = (
        {p.name for p in ecg_root.glob("*.npz")}
        if ecg_root is not None and ecg_root.is_dir()
        else set()
    )
    return [
        Recording(
            dataset=key,
            uid=Path(name).stem,
            breath_dir=breath_root,
            eeg_path=(v2_base / eeg_channel / name) if name in v2_eeg else eeg_root / name,
            stage_path=base / "stage" / name,
            ecg_path=ecg_root / name if name in ecg_names else None,
            v2_dir=v2_base,
        )
        for name in names
    ]


def _fold_file(split_root: Path, var_split: str, phase: str) -> Path:
    name, fold = var_split.split("/")
    return split_root / name / f"{phase}.{fold}.txt"


def load_fold(split_root: str | os.PathLike[str], var_split: str) -> tuple[set[str], set[str]]:
    """Read a held-out fold definition.

    Returns ``(exclude_fnames, test_ds_fnames)`` where the first is the set of
    ``<uid>.npz`` names to drop from training (expanded across the visits that
    share a subject, as the original loader does) and the second is the set of
    ``<dataset>/<uid>.npz`` entries forming the validation set.
    """
    path = _fold_file(Path(split_root), var_split, "test")
    exclude: set[str] = set()
    test: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            dataset, uid = line.split()[0].split("/")
            parts = uid.split("-")
            if dataset in ("shhs1", "shhs2"):
                exclude.add("-".join(["shhs1"] + parts[1:]) + ".npz")
                exclude.add("-".join(["shhs2"] + parts[1:]) + ".npz")
            elif dataset in ("mros1", "mros2"):
                exclude.add("-".join([parts[0], "visit1"] + parts[2:]) + ".npz")
                exclude.add("-".join([parts[0], "visit2"] + parts[2:]) + ".npz")
            elif dataset == "wsc":
                for visit in range(1, 6):
                    exclude.add(
                        "-".join([parts[0], f"visit{visit}"] + parts[2:]) + ".npz"
                    )
            else:
                exclude.add(f"{uid}.npz")
            test.add(f"{dataset}/{uid}.npz")
    return exclude, test


def _split_part_file(split_root: Path, var_split: str, part: str) -> Path:
    name, fold = var_split.split("/")
    return Path(split_root) / name / f"{part}.{fold}.txt"


def load_split_part(
    split_root: str | os.PathLike[str], var_split: str, part: str
) -> set[str]:
    """Read one fold file as a set of ``<dataset>/<uid>.npz`` entries.

    Unlike :func:`load_fold`, this reads the part it is asked for and applies no
    visit expansion: ``split_mode: explicit`` uses these files as allowlists, so
    the caller is responsible for subject-level hygiene (see
    :func:`subject_key`).
    """
    path = _split_part_file(Path(split_root), var_split, part)
    entries: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            dataset, uid = line.split()[0].split("/")
            if not uid.endswith(".npz"):
                uid = f"{uid}.npz"
            entries.add(f"{dataset}/{uid}")
    return entries


def subject_key(dataset: str, uid: str) -> tuple[str, str]:
    """Collapse repeat visits of one subject onto a single key.

    The cohorts that recorded a subject more than once encode the visit in the
    file name, so a subject-level split has to normalise it away: holding out
    one night while training on the same person's other night lets the model
    recognise the individual rather than generalise.
    """
    parts = uid.removesuffix(".npz").split("-")
    if dataset in ("shhs1", "shhs2"):
        return ("shhs", "-".join(parts[1:]))
    if dataset in ("mros1", "mros2"):
        return ("mros", "-".join([parts[0]] + parts[2:]))
    if dataset == "wsc":
        return ("wsc", "-".join([parts[0]] + parts[2:]))
    return (dataset, "-".join(parts))


def carve_subject_holdout(
    entries: set[str], fraction: float, seed: int
) -> tuple[set[str], set[str]]:
    """Split ``entries`` into ``(kept, held_out)`` by subject.

    Deterministic given ``seed``: subjects are hashed, sorted and partitioned,
    so the same fold and seed always produce the same selection set regardless
    of rank, restart or set iteration order. Every recording of a held-out
    subject goes to the held-out side.
    """
    if not 0.0 < fraction < 1.0:
        raise ValueError(f"fraction must be in (0, 1), got {fraction}")
    by_subject: dict[tuple[str, str], set[str]] = {}
    for entry in entries:
        dataset, uid = entry.split("/")
        by_subject.setdefault(subject_key(dataset, uid), set()).add(entry)
    subjects = sorted(by_subject)
    rng = random.Random(seed)
    rng.shuffle(subjects)
    n_holdout = max(1, round(len(subjects) * fraction))
    holdout_subjects = set(subjects[:n_holdout])
    kept: set[str] = set()
    held: set[str] = set()
    for subject, group in by_subject.items():
        (held if subject in holdout_subjects else kept).update(group)
    return kept, held
