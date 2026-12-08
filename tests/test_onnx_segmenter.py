"""`BiomassOnnxSegmenter` -- same contract as `BiomassUNetSegmenter`, and no torch at runtime.
Synthetic tiles only; uses the real shipped model + the `unet_seg.onnx` export next to it
(`python -m crevasse.biomass.bio_unet_onnx export` regenerates it)."""
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("onnxruntime")
from crevasse.biomass.bio_unet_onnx import BiomassOnnxSegmenter, DEFAULT_ONNX  # noqa: E402

pytestmark = pytest.mark.skipif(not DEFAULT_ONNX.exists(), reason="unet_seg.onnx not exported")


def _tiles(n=2, seed=0):
    return np.random.default_rng(seed).normal(-16, 9, (n, 4, 512, 512)).astype(np.float32)


def test_matches_pytorch_and_keeps_shape():
    from crevasse.biomass.bio_unet_predict import BiomassUNetSegmenter
    x = _tiles()
    x[0, :, :20, :20] = np.nan                         # nodata must go through the NaN -> 0 path
    ref = BiomassUNetSegmenter(device="cpu").predict_proba(x)
    got = BiomassOnnxSegmenter().predict_proba(x)
    assert got.shape == (2, 512, 512) and got.dtype == np.float32
    assert np.abs(ref - got).max() < 1e-3
    assert ((ref > 0.5) != (got > 0.5)).mean() < 1e-5


def test_batch_size_does_not_change_output():
    seg = BiomassOnnxSegmenter()
    x = _tiles(3, seed=1)
    assert np.allclose(seg.predict_proba(x, batch_size=1), seg.predict_proba(x, batch_size=3), atol=1e-5)


def test_single_tile_promotes_and_bad_shapes_raise():
    seg = BiomassOnnxSegmenter()
    assert seg.predict_proba(_tiles(1)[0]).shape == (1, 512, 512)
    with pytest.raises(ValueError):
        seg.predict_proba(np.zeros((1, 3, 512, 512), np.float32))     # wrong channel count
    with pytest.raises(ValueError):
        seg.predict_proba(np.zeros((1, 4, 256, 256), np.float32))     # wrong tile size


def test_missing_model_message_says_how_to_export(tmp_path):
    with pytest.raises(FileNotFoundError, match="bio_unet_onnx export"):
        BiomassOnnxSegmenter(tmp_path / "nope.onnx")


def test_runtime_path_does_not_import_torch():
    code = ("import sys, numpy as np\n"
            "from crevasse.biomass.pipeline_predict import BiomassCrevassePipeline\n"
            "p = BiomassCrevassePipeline(onnx=True)\n"
            "p.run(np.full((1, 4, 512, 512), 0.01, np.float32))\n"
            "assert 'torch' not in sys.modules, 'torch was imported on the ONNX path'\n")
    r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
