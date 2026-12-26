"""Print an EDF/EDF+ header without reading signal data.

Shows the format flag (EDF+C continuous / EDF+D discontinuous), record count
and duration, and each signal's label and samples per record (-> rate).

Usage: python scripts/data_audit/edf_header.py FILE.edf [label-substring ...]
"""
import os
import sys


def header(path):
    with open(path, "rb") as f:
        h = f.read(256)
        ns = int(h[252:256])
        s = f.read(256 * ns)
    field = lambda start, width: [s[start + i * width : start + (i + 1) * width].decode("latin-1").strip() for i in range(ns)]
    offs = {"label": 0, "transducer": 16 * ns, "dim": 96 * ns, "pmin": 104 * ns, "pmax": 112 * ns,
            "dmin": 120 * ns, "dmax": 128 * ns, "prefilter": 136 * ns, "spr": 216 * ns}
    widths = {"label": 16, "transducer": 80, "dim": 8, "pmin": 8, "pmax": 8, "dmin": 8, "dmax": 8, "prefilter": 80, "spr": 8}
    sig = {k: field(o, widths[k]) for k, o in offs.items()}
    n_records, rec_dur = int(h[236:244]), float(h[244:252])
    header_bytes = int(h[184:192])
    return {
        "reserved": h[192:236].decode("latin-1").strip(),
        "start": h[168:184].decode("latin-1"),
        "n_records": n_records,
        "record_s": rec_dur,
        "n_signals": ns,
        "header_bytes": header_bytes,
        "file_bytes": os.path.getsize(path),
        "bytes_per_record": 2 * sum(int(x) for x in sig["spr"]),
        "signals": sig,
    }


def main():
    path, wanted = sys.argv[1], [w.lower() for w in sys.argv[2:]]
    h = header(path)
    expected = h["header_bytes"] + h["n_records"] * h["bytes_per_record"]
    print(f"{os.path.basename(path)}")
    print(f"  format={h['reserved'] or 'EDF'} start={h['start']} records={h['n_records']} x {h['record_s']:g}s "
          f"= {h['n_records'] * h['record_s'] / 3600:.2f} h, signals={h['n_signals']}")
    print(f"  file size {h['file_bytes']:,} vs header+records {expected:,} "
          f"({'match' if expected == h['file_bytes'] else 'MISMATCH'})")
    sig = h["signals"]
    rates = {}
    for i, label in enumerate(sig["label"]):
        rate = int(sig["spr"][i]) / h["record_s"] if h["record_s"] else float("nan")
        rates[rate] = rates.get(rate, 0) + 1
        if not wanted or any(w in label.lower() for w in wanted):
            print(f"  [{i:2d}] {label:16s} {rate:7g} Hz  dim={sig['dim'][i]:4s} phys=[{sig['pmin'][i]}, {sig['pmax'][i]}] "
                  f"dig=[{sig['dmin'][i]}, {sig['dmax'][i]}] filt='{sig['prefilter'][i][:30]}'")
    print(f"  rates across all signals: {dict(sorted(rates.items()))}")


if __name__ == "__main__":
    main()
