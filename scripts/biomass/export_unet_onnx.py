"""Trained BIOMASS U-Net -> ONNX, with a parity check against the PyTorch model.

    python scripts/biomass/export_unet_onnx.py <run dir or checkpoint stem>  [options]

    # a training run directory (uses its unet_best):
    python scripts/biomass/export_unet_onnx.py $OUTPUT_DIR/models/bio_unet_split8
    # a specific checkpoint of that run:
    python scripts/biomass/export_unet_onnx.py $OUTPUT_DIR/models/bio_unet_split8/unet_last
    # also compare the two on real tiles from a granule (recommended before shipping it):
    python scripts/biomass/export_unet_onnx.py <run dir> --granule <BIO_... dir> --n-tiles 8

Writes `<stem>_seg.onnx` and `<stem>_seg.json` (mu/sd/channels) next to the checkpoint, unless
`--out` is given. Use it with the CLI as `--onnx <that .onnx>`, or in Python as
`BiomassOnnxSegmenter(path)` / `BiomassCrevassePipeline(onnx=path)`.

The default shipped checkpoint's file is `unet_seg.onnx` (`python -m crevasse.biomass.bio_unet_onnx
export`); this script is the same export for ANY trained run. Needs torch, onnx, onnxscript and
onnxruntime. The .onnx is derived from the checkpoint: re-export after retraining.
"""
import argparse
import sys
from pathlib import Path

import numpy as np


def resolve_checkpoint(arg):
    """Run directory -> <dir>/unet_best; stem -> itself; also tolerates a .safetensors path."""
    p = Path(arg)
    if p.suffix in (".safetensors", ".json"):
        p = p.with_suffix("")
    if p.is_dir():
        for name in ("unet_best", "unet_best_loss", "unet_last"):
            if (p / f"{name}.safetensors").exists():
                return p / name
        raise SystemExit(f"{p}: no unet_best / unet_best_loss / unet_last .safetensors inside")
    if not p.with_suffix(".safetensors").exists():
        raise SystemExit(f"{p}.safetensors not found (give a run directory or a checkpoint stem)")
    return p


def real_tile_parity(ckpt, onnx_path, granule, n_tiles, seed):
    """Same N tiles of a real granule through both models; returns (max|diff|, flips, px)."""
    from crevasse.biomass.run_granule import tile_granule
    from crevasse.biomass.bio_unet_predict import BiomassUNetSegmenter
    from crevasse.biomass.bio_unet_onnx import BiomassOnnxSegmenter
    _, _, _, inten = tile_granule(granule, max_tiles=n_tiles, seed=seed)
    db = 10 * np.log10(np.where(inten > 0, inten, np.nan)).astype(np.float32)
    ref = BiomassUNetSegmenter(checkpoint=ckpt, device="cpu").predict_proba(db)
    got = BiomassOnnxSegmenter(onnx_path).predict_proba(db)
    return (float(np.abs(ref - got).max()), int(((ref > 0.5) != (got > 0.5)).sum()), ref.size, len(db))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="training run directory, or a checkpoint stem (no extension)")
    ap.add_argument("--out", default=None, help="output .onnx (default: <stem>_seg.onnx next to the checkpoint)")
    ap.add_argument("--granule", default=None, help="BIOMASS granule directory for a real-tile parity check")
    ap.add_argument("--n-tiles", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-check", action="store_true", help="skip the synthetic-tile parity check")
    a = ap.parse_args(argv)

    from crevasse.biomass.bio_unet_onnx import export, BiomassOnnxSegmenter
    ckpt = resolve_checkpoint(a.model)
    out = Path(a.out) if a.out else ckpt.parent / f"{ckpt.name}_seg.onnx"
    print(f"checkpoint: {ckpt}\nonnx out  : {out}")
    export(str(ckpt), out, check=not a.no_check)

    seg = BiomassOnnxSegmenter(out)
    print(f"sidecar   : mu={seg.mu:.3f} sd={seg.sd:.3f} channels={seg.channels} "
          f"epoch={seg.epoch} val_iou={seg.val_iou}")
    if a.granule:
        d, flips, px, n = real_tile_parity(str(ckpt), out, a.granule, a.n_tiles, a.seed)
        print(f"real tiles: {n} tiles of {Path(a.granule).name[:40]}..: max|diff| {d:.1e}, "
              f"pixels flipping at 0.5: {flips} of {px}")
        if d > 1e-3:
            raise SystemExit("ONNX output does not match PyTorch on real tiles; do not use it")
    print(f"\nuse it:  crevasse-run-granule biomass --granule <dir> --onnx {out}")


if __name__ == "__main__":
    sys.exit(main())
