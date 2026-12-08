"""ONNX Runtime U-Net segmenter: same `predict_proba` contract as `BiomassUNetSegmenter`,
no PyTorch at inference time.

Why: on CPU (the Lambda-style deployment case) it is ~1.4-2x faster than PyTorch eager, has
no compile step, peaks at ~0.5 GB for a single tile instead of ~2 GB, and the runtime image
does not need torch. The RF gate already runs without torch, so with this the whole
prediction pipeline can too.

    # once, on a machine that has torch (writes unet_seg.onnx + unet_seg.json next to it)
    python -m crevasse.biomass.bio_unet_onnx export            # default checkpoint
    python -m crevasse.biomass.bio_unet_onnx export --checkpoint <stem> --out <dir>/unet_seg.onnx

    # then, anywhere (needs only numpy + onnxruntime):
    from crevasse.biomass.bio_unet_onnx import BiomassOnnxSegmenter
    seg = BiomassOnnxSegmenter("models/biomass/unet/bio_unet_4ch_frangi_aux_nw0p02/unet_seg.onnx")
    prob = seg.predict_proba(db_stack)                          # (N, 4, 512, 512) dB -> (N, 512, 512)

What is exported: the segmentation decoder only (`UNet.segment`) followed by the sigmoid,
input already normalised -- the noise decoder is never used for inference, and this
module applies the checkpoint's `mu`/`sd` itself (stored in the sidecar JSON, not baked in,
so the model file stays a plain network). Dynamic batch axis; opset 17.

Measured on one machine (Apple M-series, 4 threads, 84 real gate-passed tiles; Lambda cores
will differ): 0.80 s/tile vs 1.71 for PyTorch `segment` vs 2.79 for the old full forward;
output within ~6e-6 of PyTorch, 1 pixel in 22M flips at 0.5. Batch 1 is the fastest on CPU
(0.78 s/tile; batch 4/8 ~0.98), so `batch_size` defaults to 1 here, not 8.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

# keep this module importable without torch: the torch-only pieces are imported inside
# `export`, and the normalisation is the same two lines as `bio_sar_dataset.normalize_stack`
# (re-implemented so the runtime path does not pull in torch through that module).
POLS = ["HH", "HV", "VH", "VV"]
OPSET = 17
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CHECKPOINT = ROOT / "models" / "biomass" / "unet" / "bio_unet_4ch_frangi_aux_nw0p02" / "unet_best"
DEFAULT_ONNX = DEFAULT_CHECKPOINT.parent / "unet_seg.onnx"


def _sidecar(onnx_path):
    return Path(str(onnx_path)[:-5] + ".json") if str(onnx_path).endswith(".onnx") \
        else Path(str(onnx_path) + ".json")


def _normalize(stack_chw, mu, sd):
    x = (np.asarray(stack_chw, dtype=np.float32) - mu) / sd
    return np.nan_to_num(x, nan=0.0).astype(np.float32)


# -- export (needs torch) -----------------------------------------------------------------

def export(checkpoint=DEFAULT_CHECKPOINT, out=DEFAULT_ONNX, check=True):
    """Checkpoint stem -> `out` (.onnx) + sidecar JSON with mu/sd/channels. Returns `out`."""
    import torch
    from crevasse.biomass.bio_unet_predict import BiomassUNetSegmenter

    seg = BiomassUNetSegmenter(checkpoint=checkpoint, device="cpu")
    out = Path(out)
    if _sidecar(out).resolve() == Path(str(checkpoint) + ".json").resolve():
        raise SystemExit(f"--out {out} would overwrite the checkpoint's own metadata "
                         f"({_sidecar(out).name}); pick another name, e.g. {out.stem}_seg.onnx")
    out.parent.mkdir(parents=True, exist_ok=True)

    class _SegSigmoid(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            return torch.sigmoid(self.m.segment(x))

    wrapped = _SegSigmoid(seg._model).eval()
    n_ch = len(seg.channels)
    dummy = torch.zeros(1, n_ch, seg.tile_size, seg.tile_size)
    torch.onnx.export(wrapped, (dummy,), str(out), input_names=["x"], output_names=["prob"],
                      dynamic_axes={"x": {0: "n"}, "prob": {0: "n"}},
                      opset_version=OPSET, dynamo=False)
    try:                                  # repo-relative if possible: no home directory in a committed file
        src = str(Path(checkpoint).resolve().relative_to(ROOT))
    except ValueError:
        src = Path(checkpoint).name
    meta = dict(mu=seg.mu, sd=seg.sd, channels=list(seg.channels), tile_size=seg.tile_size,
                opset=OPSET, source_checkpoint=src, epoch=seg.epoch,
                val_iou=seg.val_iou)
    _sidecar(out).write_text(json.dumps(meta, indent=2))
    print(f"wrote {out} ({os.path.getsize(out) / 1e6:.1f} MB) and {_sidecar(out).name}")

    if check:
        rng = np.random.default_rng(0)
        raw = rng.normal(seg.mu, seg.sd, (2, n_ch, seg.tile_size, seg.tile_size)).astype(np.float32)
        raw[0, :, :16, :16] = np.nan                       # exercise the NaN -> 0 path
        ref = seg.predict_proba(raw)
        got = BiomassOnnxSegmenter(out).predict_proba(raw)
        d = float(np.abs(ref - got).max())
        flips = int(((ref > 0.5) != (got > 0.5)).sum())
        print(f"parity vs PyTorch on 2 synthetic tiles: max|diff| {d:.1e}, pixels flipping at 0.5: {flips}")
        if d > 1e-3:
            raise SystemExit(f"ONNX export does not match PyTorch (max|diff| {d:.1e}); not usable")
    return out


# -- runtime (numpy + onnxruntime only) ---------------------------------------------------

class BiomassOnnxSegmenter:
    """Drop-in for `BiomassUNetSegmenter.predict_proba` / `.predict` on CPU."""

    def __init__(self, onnx_path=DEFAULT_ONNX, threads=None, tile_size=None):
        import onnxruntime as ort
        onnx_path = Path(onnx_path)
        if not onnx_path.exists():
            raise FileNotFoundError(
                f"{onnx_path} not found. Create it once, on a machine with torch, with:\n"
                f"  python -m crevasse.biomass.bio_unet_onnx export")
        meta_path = _sidecar(onnx_path)
        if not meta_path.exists():
            raise FileNotFoundError(f"{meta_path} (mu/sd/channels sidecar) not found next to the model")
        meta = json.loads(meta_path.read_text())
        self.mu, self.sd = float(meta["mu"]), float(meta["sd"])
        self.channels = list(meta["channels"])
        self.tile_size = int(tile_size or meta.get("tile_size", 512))
        self.checkpoint = meta.get("source_checkpoint")
        self.epoch, self.val_iou = meta.get("epoch"), meta.get("val_iou")
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(threads) if threads else (os.cpu_count() or 1)
        so.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])

    def _as_batch(self, stack):
        a = np.asarray(stack)
        if a.ndim == 3:
            a = a[None]
        if a.ndim != 4:
            raise ValueError(
                f"stack must be (N, {len(self.channels)}, {self.tile_size}, {self.tile_size}) or "
                f"({len(self.channels)}, {self.tile_size}, {self.tile_size}); got shape {a.shape}")
        if a.shape[1] != len(self.channels):
            raise ValueError(
                f"stack has {a.shape[1]} channels but this model was trained on "
                f"{len(self.channels)} ({self.channels}); got shape {a.shape}")
        if a.shape[2:] != (self.tile_size, self.tile_size):
            raise ValueError(f"tiles must be {self.tile_size}x{self.tile_size}; got {a.shape[2:]}")
        return a.astype(np.float32, copy=False)

    def predict_proba(self, stack, batch_size=1):
        """(N, C, 512, 512) dB -> (N, 512, 512) float32 P(crevasse) per pixel."""
        a = self._as_batch(stack)
        out = np.empty((len(a), self.tile_size, self.tile_size), dtype=np.float32)
        for i in range(0, len(a), batch_size):
            chunk = a[i:i + batch_size]
            x = np.stack([_normalize(t, self.mu, self.sd) for t in chunk])
            out[i:i + batch_size] = self._sess.run(None, {"x": x})[0][:, 0]
        return out

    def predict(self, stack, thresh=0.5, batch_size=1):
        """(N, ...) -> (N, 512, 512) bool, P >= thresh (same plain default as the PyTorch one)."""
        return self.predict_proba(stack, batch_size=batch_size) >= float(thresh)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export", help="checkpoint -> .onnx + sidecar json (needs torch)")
    e.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT), help="checkpoint stem, no extension")
    e.add_argument("--out", default=None, help="output .onnx (default: next to the checkpoint)")
    e.add_argument("--no-check", action="store_true", help="skip the PyTorch parity check")
    a = p.parse_args(argv)
    out = a.out or str(Path(a.checkpoint).parent / "unet_seg.onnx")
    export(a.checkpoint, out, check=not a.no_check)


if __name__ == "__main__":
    main()
