"""Stack the sampler-step sweep's previews into one labelled comparison figure.

Each cell of engaging_steps_sweep.sh writes its own preview PNG, which makes
comparing step counts a matter of opening a dozen files side by side. This
crops the same region out of each and stacks them in one image, with the
ground truth last for reference.

The crop matters. A full preview renders 512 epochs into roughly 500 pixels,
so the per-epoch structure that separates step counts sits right at the
resolution limit and is aliased away -- at a glance every cell looks identical.
Cropping a slice and upscaling with NEAREST (never a smooth filter, which would
reintroduce exactly the blur being measured) shows what is actually there.

  python scripts/plot_steps_comparison.py --steps 1 4 32 --out compare.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

SWEEP_ROOT = "/orcd/data/dinaktbi/001/b2b/output_dir/b2b-jit-steps-sweep"
# Panel 1 of the preview grid: generated spectrogram (top row) and the matching
# ground truth (middle row), in pixel coordinates of the 2640x990 preview.
GENERATED_ROW = (30, 290)
TRUTH_ROW = (350, 610)
DEFAULT_X = (150, 450)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, nargs="+", default=[1, 4, 32])
    p.add_argument("--root", default=SWEEP_ROOT)
    p.add_argument("--checkpoint-step", type=int, default=54400)
    p.add_argument("--weights", choices=["ema", "model"], default="ema")
    p.add_argument("--x", type=int, nargs=2, default=list(DEFAULT_X),
                   help="time-axis crop in preview pixels")
    p.add_argument("--zoom", type=int, default=4)
    p.add_argument("--out", default="scripts/output/steps_comparison.png")
    args = p.parse_args()

    tag = "ema_" if args.weights == "ema" else ""
    name = f"val_sample_{tag}{args.checkpoint_step:06d}.png"
    x0, x1 = args.x
    rows: list[tuple[str, Image.Image]] = []
    source = None
    for s in args.steps:
        path = Path(args.root) / f"g1.0_s{s}" / "samples" / name
        if not path.exists():
            print(f"  skipping steps={s}: {path} not found")
            continue
        source = Image.open(path).convert("RGB")
        rows.append((f"{s} step" + ("" if s == 1 else "s"),
                     source.crop((x0, GENERATED_ROW[0], x1, GENERATED_ROW[1]))))
    if not rows:
        raise SystemExit("no preview images found; check --root and --steps")
    rows.append(("ground truth",
                 source.crop((x0, TRUTH_ROW[0], x1, TRUTH_ROW[1]))))

    z = args.zoom
    w, h = rows[0][1].size
    w, h = w * z, h * z
    label_w = 150
    sheet = Image.new("RGB", (label_w + w, h * len(rows)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (label, tile) in enumerate(rows):
        sheet.paste(tile.resize((w, h), Image.NEAREST), (label_w, i * h))
        draw.text((10, i * h + h // 2), label, fill="black")
        draw.line([(label_w, i * h), (label_w + w, i * h)], fill="black", width=2)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(f"wrote {out}  ({sheet.size[0]}x{sheet.size[1]}, rows: "
          f"{', '.join(label for label, _ in rows)})")


if __name__ == "__main__":
    main()
