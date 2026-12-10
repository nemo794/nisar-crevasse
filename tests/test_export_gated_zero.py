"""`unet_prob.tif` write semantics in each sensor's `export_geotiff.py`: a tile the gate
scored but did not flag was classified "not crevassed" and must come out 0.0 (NaN only on
its own nodata pixels), while every tile no classification was made for -- dropped by the
valid-data check, unscoreable by the gate, never visited -- stays NaN.

Pure bookkeeping, so the pipeline is a stub keyed on a per-tile marker amplitude and
`finalize_cog` is a plain rename (no gdal_translate needed); the input granule is a small
synthetic GeoTIFF written to `tmp_path`.
"""
import numpy as np
import rasterio
from rasterio.transform import Affine

import crevasse.biomass.export_geotiff as bio_export
import crevasse.nisar.export_geotiff as nisar_export
from crevasse.nisar.pipeline_predict import PipelineResult

T = 512
TRANSFORM = Affine(5, 0, 0, 0, -5, 0)   # 5 m/px: tile_scale == 1 for NISAR
FLAGGED_P = 0.7

# marker amplitude -> (gate_prob, gate_flag) the stub pipeline returns for that tile
GATE = {1.0: (0.9, True),          # flagged -> U-Net probabilities
        2.0: (0.1, False),         # gated out, fully valid -> all 0
        3.0: (0.1, False),         # gated out, partly nodata -> 0 / NaN
        4.0: (np.nan, False)}      # gate could not score it -> NaN


class _StubPipeline:
    def __init__(self, *args, **kwargs):
        pass

    def run(self, a, *args, **kwargs):
        marker = [float(np.nanmax(t)) for t in a]
        gate_prob = np.array([GATE[m][0] for m in marker], np.float32)
        gate_flag = np.array([GATE[m][1] for m in marker], bool)
        unet_prob = np.full((len(a), T, T), np.nan, np.float32)
        unet_prob[gate_flag] = FLAGGED_P
        return PipelineResult(gate_prob, gate_flag, unet_prob, None)


def _patch(monkeypatch, module, pipeline_name):
    monkeypatch.setattr(module, pipeline_name, _StubPipeline)
    monkeypatch.setattr(module, "finalize_cog", lambda tmp, final: tmp.rename(final))


def _write(path, arr):
    with rasterio.open(path, "w", driver="GTiff", width=arr.shape[1],
                       height=arr.shape[0], count=1, dtype="float32",
                       crs="EPSG:3031", transform=TRANSFORM) as dst:
        dst.write(arr.astype(np.float32), 1)


def _tile(a, r, c):
    return a[r * T:(r + 1) * T, c * T:(c + 1) * T]


def _read(path):
    with rasterio.open(path) as src:
        return src.read(1)


def test_nisar_gated_out_tiles_are_zero(tmp_path, monkeypatch):
    """2x3 tile grid, row-major:
    (0,0) flagged | (0,1) <50% valid, dropped | (0,2) gated out
    (1,0) gated out, 30% nodata | (1,1) unscoreable | (1,2) unvisited (--max-tiles 5)"""
    amp = np.zeros((2 * T, 3 * T), np.float32)
    _tile(amp, 0, 0)[:] = 1.0
    _tile(amp, 0, 1)[:, :T // 4] = 2.0                 # 25% valid -> read_amp drops it
    _tile(amp, 0, 2)[:] = 2.0
    _tile(amp, 1, 0)[:, 154:] = 3.0                    # left 154 columns nodata
    _tile(amp, 1, 1)[:] = 4.0
    _tile(amp, 1, 2)[:] = 2.0
    granule = tmp_path / "granule.tif"
    _write(granule, amp)
    _patch(monkeypatch, nisar_export, "CrevassePipeline")

    _, unet_path = nisar_export.export_geotiffs(granule, tmp_path / "out", max_tiles=5)
    u = _read(unet_path)

    assert np.all(_tile(u, 0, 0) == FLAGGED_P)
    assert np.isnan(_tile(u, 0, 1)).all()
    assert np.all(_tile(u, 0, 2) == 0.0)
    assert np.isnan(_tile(u, 1, 0)[:, :154]).all()
    assert np.all(_tile(u, 1, 0)[:, 154:] == 0.0)
    assert np.isnan(_tile(u, 1, 1)).all()
    assert np.isnan(_tile(u, 1, 2)).all()


def test_biomass_gated_out_tiles_are_zero(tmp_path, monkeypatch):
    """2x3 tile grid, row-major:
    (0,0) flagged | (0,1) fails the fine 0.99 valid check, dropped | (0,2) gated out
    (1,0) gated out, 2 nodata rows | (1,1) unscoreable | (1,2) unvisited (--max-tiles 5)"""
    inten = np.zeros((2 * T, 3 * T), np.float32)
    _tile(inten, 0, 0)[:] = 1.0
    _tile(inten, 0, 1)[:] = 2.0
    _tile(inten, 0, 1)[:, ::32] = 0.0                  # 1/32 nodata: passes the decimated
    _tile(inten, 0, 2)[:] = 2.0                        # prescan, fails the fine check
    _tile(inten, 1, 0)[:] = 3.0
    _tile(inten, 1, 0)[:2] = 0.0                       # 0.4% nodata: kept, still scored
    _tile(inten, 1, 1)[:] = 4.0
    _tile(inten, 1, 2)[:] = 2.0
    granule = tmp_path / "granule"
    granule.mkdir()
    for pol in bio_export.POLS:
        _write(granule / f"BIO_TEST_{pol}_intensity.tif", inten)
    _patch(monkeypatch, bio_export, "BiomassCrevassePipeline")

    _, unet_path = bio_export.export_geotiffs(granule, tmp_path / "out", max_tiles=5)
    u = _read(unet_path)

    assert np.all(_tile(u, 0, 0) == FLAGGED_P)
    assert np.isnan(_tile(u, 0, 1)).all()
    assert np.all(_tile(u, 0, 2) == 0.0)
    assert np.isnan(_tile(u, 1, 0)[:2]).all()
    assert np.all(_tile(u, 1, 0)[2:] == 0.0)
    assert np.isnan(_tile(u, 1, 1)).all()
    assert np.isnan(_tile(u, 1, 2)).all()
