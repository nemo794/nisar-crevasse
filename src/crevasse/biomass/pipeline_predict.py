"""Array-in Python API coordinating the BIOMASS gate and U-Net: N tiles in, N results
out, in the original order, with a per-pixel segmentation only where the gate says to
look.

    from crevasse.biomass.pipeline_predict import BiomassCrevassePipeline
    pipe = BiomassCrevassePipeline()
    out = pipe.run(inten)          # inten (N, 4, 512, 512) linear intensity at 5 m

    out.gate_prob     # (N,)             float32  -- BiomassGate.predict_proba(...)[gate_method]
    out.gate_flag     # (N,)             bool     -- gate_prob >= gate_thresh
    out.unet_prob     # (N, 512, 512)    float32  -- NaN where gate_flag is False
    out.unet_mask     # (N, 512, 512) | None bool  -- only populated if unet_thresh is given

This is pure plumbing over two sibling modules' array APIs, in this same `src/biomass/`
directory. It does not retrain, refit, or re-derive anything:

* `bio_predict.py` (`BiomassGate`) -- stage 4, the tile gate.
* `bio_unet_predict.py` (`BiomassUNetSegmenter`) -- stage 5, the U-Net (defaults to the
  `nw=0.02` aux-noise-branch checkpoint -- see `docs/biomass/UNET_PIPELINE.md` for why).

Why the gate filter is not optional: `bio_build_shard_frangi.py`'s soft labels were
generated exclusively on `BiomassGate` (RF, `P>=0.65`) survivors -- the Frangi step never
ran on a tile the gate rejected. Calling `BiomassUNetSegmenter` on a gate-rejected tile
would be running it out of the distribution it was trained and evaluated on. `run` enforces
that ordering; there is no argument to skip it.

Why the default gate method is RF, not CNN: `bio_build_shard_frangi.py` (the actual label
generator) uses `method="rf"` at `gate_thresh=0.65` -- reproducing that is the point, not
an arbitrary choice. `method="cnn"`/`"both"` need `x_m`/`y_m` (EPSG:3031 tile top-left,
for the CNN's ice-velocity lookup); `BiomassGate` itself raises a clear error if they're
required and missing, so this module does not duplicate that check.

Restoring the stack
--------------------
`unet_prob` is always the same length and order as the input `inten`. Tiles the gate
rejected (or that were unscoreable -- `gate_prob` is NaN, `gate_flag` is False) get an
all-NaN mask at their position rather than being dropped, so a caller can zip `unet_prob`
back against its own tile positions without re-deriving which indices were skipped.
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np

from crevasse.biomass.bio_predict import BiomassGate


def rank_flags(gate_prob, gate_rank):
    """Per-granule rank cutoff: True for the top `gate_rank` fraction of the scoreable
    tiles in `gate_prob` (ties at the cut are kept). NaN scores are never flagged.

    Why rank and not a probability: the gate's score scale shifts with track. The
    shipped 38-feature RF at 0.65 passes 0% of grounded Brunt and Larsen tiles. The
    frozen 20-feature RF passed a pre-registered Brunt check at top-50%
    (data/biomass/gate/reports/brunt_gate_check_plan.md: recall 47/60, both crevasse
    fields >= 0.74). A rank needs every tile's score first, which is why
    export_geotiff scores the gate in a separate first pass when this is used."""
    if not 0.0 < gate_rank <= 1.0:
        raise ValueError(f"gate_rank must be in (0, 1], got {gate_rank}")
    p = np.asarray(gate_prob, np.float64)
    ok = np.isfinite(p)
    flag = np.zeros(len(p), bool)
    if ok.any():
        cut = np.quantile(p[ok], 1.0 - gate_rank)
        flag[ok] = p[ok] >= cut
    return flag


@dataclass
class PipelineResult:
    gate_prob: np.ndarray
    gate_flag: np.ndarray
    unet_prob: np.ndarray
    unet_mask: Optional[np.ndarray]


class BiomassCrevassePipeline:
    """Coordinates `BiomassGate` -> filter -> `BiomassUNetSegmenter` -> scatter back."""

    def __init__(self, gate=None, segmenter=None, gate_method="rf", gate_thresh=0.65,
                 onnx=None, onnx_threads=None, gate_bundle=None):
        """`gate=`/`segmenter=` accept pre-built `BiomassGate`/`BiomassUNetSegmenter`
        instances, for a caller that needs a non-default bundle/checkpoint.
        `onnx`: run the U-Net through ONNX Runtime instead of PyTorch (CPU, no torch needed at
        inference; see `bio_unet_onnx.py`). `True` = the model file next to the default
        checkpoint (`unet_seg.onnx`, made once with `python -m crevasse.biomass.bio_unet_onnx
        export`); a path = that file. Ignored if `segmenter=` is given. `onnx_threads` caps its
        CPU threads (default: all).
        `gate_method`: "rf" (default, matches `bio_build_shard_frangi.py`) or "cnn" --
        NOT "both", since `run` has one gate_prob/gate_flag output to threshold; use
        `BiomassGate` directly for a two-model comparison, this class does not merge or
        choose between them any more than `BiomassGate.predict` does. `gate_thresh=0.65`:
        `BiomassGate` ships no default threshold at all (unlike `NisarGate`) -- `0.65` is
        the value already validated and used in production by `bio_build_shard_frangi.py`,
        not an arbitrary pick. `gate_bundle`: a different RF `.joblib` for the default
        `BiomassGate`, e.g. the 20-feature bundle written by `bio_train_gate.py
        --feature-set radiometry20`; ignored if `gate=` is given.
        """
        if gate_method not in ("rf", "cnn"):
            raise ValueError(
                f"gate_method must be 'rf' or 'cnn', got {gate_method!r} -- 'both' isn't "
                f"supported here because run() has one gate_prob/gate_flag output; call "
                f"BiomassGate.predict_proba(..., method='both') directly for a two-model "
                f"comparison, this class does not merge or choose between them.")
        if gate is None:
            gate = BiomassGate(**({} if gate_bundle is None else {"bundle": gate_bundle}))
        self.gate = gate
        if segmenter is None and onnx:
            from crevasse.biomass.bio_unet_onnx import BiomassOnnxSegmenter, DEFAULT_ONNX
            segmenter = BiomassOnnxSegmenter(DEFAULT_ONNX if onnx is True else onnx,
                                             threads=onnx_threads)
        if segmenter is None:
            from crevasse.biomass.bio_unet_predict import BiomassUNetSegmenter
            segmenter = BiomassUNetSegmenter()
        self.segmenter = segmenter
        self.gate_method = gate_method
        self.gate_thresh = gate_thresh

    def run(self, inten, x_m=None, y_m=None, gate_thresh=None, unet_thresh=None,
            batch_size=None, gate_prob=None, gate_flag=None):
        """(N, 4, 512, 512) linear intensity -> `PipelineResult`, N in, N out, same order.

        `x_m`/`y_m`: EPSG:3031 tile top-left metres, one per tile. Only required if this
        pipeline's `gate_method` is "cnn"/"both" -- `BiomassGate.predict_proba` raises its
        own clear error if they're needed and missing.

        `gate_thresh`: overrides the constructor's `gate_thresh` for this call only.

        `batch_size`: U-Net batch size; `None` (default) uses the segmenter's own default (8 for
        PyTorch, 1 for ONNX -- batch 1 is the fastest on CPU).

        `unet_thresh`: if given, also returns a binarized `unet_mask` at `P >= unet_thresh`
        for the flagged tiles. Left `None` by default -- soft probability masks are the
        primary output, matching this project's preference for continuous targets over
        premature binarization.

        `gate_prob`/`gate_flag`: pass both to skip the gate and use a decision made
        elsewhere, e.g. a per-granule rank cutoff (`rank_flags`) that needs every tile's
        score before any tile can be flagged. The U-Net still only runs where
        `gate_flag` is True, so the gate-before-U-Net ordering above still holds.
        """
        a = np.asarray(inten)
        if a.ndim == 3:
            a = a[None]

        if (gate_prob is None) != (gate_flag is None):
            raise ValueError("pass gate_prob and gate_flag together, or neither")
        if gate_flag is not None:
            gate_prob = np.asarray(gate_prob, np.float32)
            gate_flag = np.asarray(gate_flag, bool)
            if gate_prob.shape != (len(a),) or gate_flag.shape != (len(a),):
                raise ValueError(f"gate_prob/gate_flag must be ({len(a)},), got "
                                 f"{gate_prob.shape}/{gate_flag.shape}")
        else:
            gate_out = self.gate.predict_proba(a, x_m, y_m, method=self.gate_method)
            gate_prob = gate_out[self.gate_method]
            thresh = gate_thresh if gate_thresh is not None else self.gate_thresh
            gate_flag = np.where(np.isfinite(gate_prob), gate_prob, -np.inf) >= float(thresh)

        unet_prob = np.full((len(a), a.shape[2], a.shape[3]), np.nan, dtype=np.float32)
        idx = np.flatnonzero(gate_flag)
        if len(idx):
            db = 10 * np.log10(np.where(a[idx] > 0, a[idx], np.nan)).astype(np.float32)
            unet_prob[idx] = self.segmenter.predict_proba(
                db, **({} if batch_size is None else {"batch_size": batch_size}))

        unet_mask = None
        if unet_thresh is not None:
            unet_mask = np.zeros(unet_prob.shape, dtype=bool)
            if len(idx):
                unet_mask[idx] = unet_prob[idx] >= float(unet_thresh)

        return PipelineResult(gate_prob=gate_prob, gate_flag=gate_flag,
                               unet_prob=unet_prob, unet_mask=unet_mask)
