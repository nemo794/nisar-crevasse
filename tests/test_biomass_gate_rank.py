"""--gate-rank / --gate-bundle for the BIOMASS pipeline and exporter. Fake gate and U-Net, a
synthetic granule on disk; no trained model and no real data."""
import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine

from crevasse.biomass.pipeline_predict import BiomassCrevassePipeline, rank_flags
from crevasse.biomass.export_geotiff import export_geotiffs, gate_first_pass
from crevasse.biomass.run_granule import POLS, T


class FakeGate:
    """Scores each tile by its mean HH intensity, so the expected ranking is known."""
    def __init__(self):
        self.calls = 0

    def predict_proba(self, a, x_m=None, y_m=None, method="rf"):
        self.calls += 1
        return {method: np.nanmean(a[:, 0], axis=(1, 2)).astype(np.float32)}


class FakeSeg:
    def __init__(self):
        self.seen = 0

    def predict_proba(self, db, **kw):
        self.seen += len(db)
        return np.full((len(db), T, T), 0.5, np.float32)


def test_rank_flags_top_fraction_and_nan():
    p = np.array([0.1, 0.9, np.nan, 0.5, 0.3])
    f = rank_flags(p, 0.5)
    assert f.tolist() == [False, True, False, True, False]
    assert rank_flags(p, 1.0).tolist() == [True, True, False, True, True]
    assert not rank_flags(np.array([np.nan, np.nan]), 0.5).any()
    for bad in (0, 1.5, -0.1):
        with pytest.raises(ValueError):
            rank_flags(p, bad)


def test_pipeline_precomputed_flags_skip_gate_and_gate_the_unet():
    gate, seg = FakeGate(), FakeSeg()
    pipe = BiomassCrevassePipeline(gate=gate, segmenter=seg)
    a = np.ones((3, len(POLS), T, T), np.float32)
    out = pipe.run(a, gate_prob=[0.2, 0.8, 0.5], gate_flag=[False, True, True])
    assert gate.calls == 0 and seg.seen == 2
    assert np.isnan(out.unet_prob[0]).all() and (out.unet_prob[1] == 0.5).all()
    assert out.gate_flag.tolist() == [False, True, True]
    with pytest.raises(ValueError):
        pipe.run(a, gate_prob=[0.1, 0.2, 0.3])
    with pytest.raises(ValueError):
        pipe.run(a, gate_prob=[0.1, 0.2], gate_flag=[True, False])


def test_pipeline_default_path_unchanged():
    gate, seg = FakeGate(), FakeSeg()
    pipe = BiomassCrevassePipeline(gate=gate, segmenter=seg, gate_thresh=2.0)
    a = np.stack([np.full((len(POLS), T, T), v, np.float32) for v in (1.0, 3.0)])
    out = pipe.run(a)
    assert gate.calls == 1 and out.gate_flag.tolist() == [False, True] and seg.seen == 1


def test_gate_bundle_passed_to_default_gate(tmp_path):
    pipe = BiomassCrevassePipeline(segmenter=FakeSeg(), gate_bundle=str(tmp_path / "x.joblib"))
    assert pipe.gate._bundle_path == str(tmp_path / "x.joblib")


def _granule(tmp_path, n_tiles=4):
    """n_tiles tiles in a row; tile k has HH intensity k+1, so the fake gate ranks them."""
    tf = Affine(5.0, 0, 0, 0, -5.0, 0)
    w = n_tiles * T
    for p in POLS:
        data = np.ones((T, w), np.float32)
        if p == "HH":
            for k in range(n_tiles):
                data[:, k * T:(k + 1) * T] = k + 1
        with rasterio.open(tmp_path / f"G_{p}_intensity.tif", "w", driver="GTiff", width=w,
                           height=T, count=1, dtype="float32", crs="EPSG:3031",
                           transform=tf) as dst:
            dst.write(data[None])
    return {p: rasterio.open(tmp_path / f"G_{p}_intensity.tif") for p in POLS}, w


def test_first_pass_flags_top_half_of_granule(tmp_path):
    srcs, w = _granule(tmp_path)
    try:
        dec = gate_first_pass(srcs, [(0, k * T) for k in range(4)], w, T, 0.99, FakeGate(),
                              "rf", 0.5, batch_size=3)   # batches split 3 + 1
    finally:
        for s in srcs.values():
            s.close()
    assert [dec[(0, k * T)][1] for k in range(4)] == [False, False, True, True]
    assert [round(dec[(0, k * T)][0]) for k in range(4)] == [1, 2, 3, 4]


def test_export_refuses_rank_without_grounded_filter_or_with_max_tiles(tmp_path):
    with pytest.raises(ValueError, match="grounded"):
        export_geotiffs(str(tmp_path), tmp_path / "out", gate_rank=0.5)
    with pytest.raises(ValueError, match="max-tiles"):
        export_geotiffs(str(tmp_path), tmp_path / "out", gate_rank=0.5,
                        bedmap_mask="m.tif", min_grounded=0.95, max_tiles=10)
