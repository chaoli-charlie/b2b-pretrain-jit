"""Backfill a W&B run from a training job's stdout log (and its sample images).

For when the job's own W&B upload broke (e.g. the run was moved to another
entity while the job was live, so its uploads hit 404). Everything the job
would have logged is also in its stdout:

  * one JSON line of training metrics every ``log_every`` steps;
  * one ``[val] key=value ...`` line per validation (values printed to 4 dp),
    plus preview images under ``<output_dir>/samples/``.

Safe to re-run: training rows are sent only for steps newer than the run's
latest ``step``, and a validation only if its step has no ``val/ema/l1_all``
in the run yet. Points are placed on the run's own ``step`` x-axis.

Usage:
  python scripts/wandb_backfill.py --run ENTITY/PROJECT/RUN_ID \\
      --log scripts/output/b2b_jit_all-24216748.txt --output-dir /path/to/run [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def parse_log(path: Path) -> tuple[dict[int, dict], dict[int, dict]]:
    """(training rows by step, validation rows by step) from a job log."""
    train, val = {}, {}
    last_step = None
    for line in path.read_text(errors="ignore").splitlines():
        if line.startswith("{") and '"step"' in line:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if "loss" in row:
                last_step = int(row["step"])
                train[last_step] = row
        elif line.startswith("[val] ") and last_step is not None:
            metrics = {}
            for token in line[len("[val] "):].split():
                key, _, value = token.partition("=")
                try:
                    metrics[key] = float(value)
                except ValueError:
                    pass
            # run_validation runs right after the training step it is due at
            val[last_step] = metrics
    return train, val


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="entity/project/run_id")
    ap.add_argument("--log", required=True, nargs="+", help="job stdout log(s)")
    ap.add_argument("--output-dir", default=None, help="run output_dir, for samples/*.png")
    ap.add_argument("--max-step", type=int, default=None,
                    help="send nothing past this step (e.g. the checkpoint a restarted job resumes from; later steps are re-logged by the job)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    import wandb

    train, val = {}, {}
    for log in args.log:
        t, v = parse_log(Path(log))
        train.update(t)
        val.update(v)

    api = wandb.Api(timeout=120)
    remote = api.run(args.run)
    have_step = int(remote.summary.get("step") or 0)
    have_val = {
        int(h["step"])
        for h in remote.history(keys=["step", "val/ema/l1_all"], samples=100000, pandas=False)
        if h.get("val/ema/l1_all") is not None
    }
    cap = args.max_step if args.max_step is not None else float("inf")
    new_train = sorted(s for s in train if have_step < s <= cap)
    new_val = sorted(s for s in val if s not in have_val and s <= cap)
    print(f"[backfill] {args.run}: W&B has step {have_step} and validations at {sorted(have_val)}")
    print(f"[backfill] log has training steps {min(train, default=0)}-{max(train, default=0)} and validations at {sorted(val)}")
    print(f"[backfill] to send: {len(new_train)} training rows"
          f"{f' ({new_train[0]}-{new_train[-1]})' if new_train else ''}, validations at {new_val}")
    if args.dry_run or not (new_train or new_val):
        return

    entity, project, run_id = args.run.split("/")
    run = wandb.init(entity=entity, project=project, id=run_id, resume="must")
    run.define_metric("step")
    run.define_metric("*", step_metric="step")
    samples = Path(args.output_dir) / "samples" if args.output_dir else None
    for step in sorted(set(new_train) | set(new_val)):
        payload = dict(train.get(step, {})) if step in new_train else {}
        if step in new_val:
            payload.update(val[step])
            if samples is not None:
                for name in (f"val_sample_{step:06d}", f"val_sample_ema_{step:06d}"):
                    image = samples / f"{name}.png"
                    if image.is_file():
                        payload[re.sub(r"_\d{6}$", "", name)] = wandb.Image(str(image))
        if step in train and samples is not None:
            for name, key in ((f"sample_{step:06d}", "sample"), (f"sample_ema_{step:06d}", "sample_ema")):
                image = samples / f"{name}.png"
                if image.is_file():
                    payload[key] = wandb.Image(str(image))
        payload["step"] = step
        run.log(payload)
    run.finish()
    print(f"[backfill] sent {len(new_train)} training rows and {len(new_val)} validations")


if __name__ == "__main__":
    main()
