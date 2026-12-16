"""--edge-margin with --min-grounded in the BIOMASS exporter: the overlapping grid must be
re-filtered against Bedmap3, and a kept tile next to a dropped one must still cover its
own margin. Synthetic granule + Bedmap3-style mask on disk, no model and no inference --
only `select_positions` and `write_window`, which decide what gets scored and written."""
import numpy as np
import rasterio
from rasterio.transform import Affine

from crevasse.biomass.export_geotiff import select_positions, write_window
from crevasse.biomass.run_granule import POLS, T

CRS = "EPSG:3031"
PX = 5.0
MARGIN = 64


def _granule(tmp_path, h, w):
    """Four all-valid polarisation rasters on a 5 m grid, origin (0, 0)."""
    tf = Affine(PX, 0, 0, 0, -PX, 0)
    paths = {}
    for p in POLS:
        f = tmp_path / f"G_{p}_intensity.tif"
        with rasterio.open(f, "w", driver="GTiff", width=w, height=h, count=1,
                           dtype="float32", crs=CRS, transform=tf) as dst:
            dst.write(np.ones((1, h, w), np.float32))
        paths[p] = str(f)
    return paths, tf


def _bedmap(tmp_path, cls, tf):
    f = tmp_path / "bedmap.tif"
    with rasterio.open(f, "w", driver="GTiff", width=cls.shape[1], height=cls.shape[0],
                       count=1, dtype="int16", crs=CRS, transform=tf, nodata=-9999) as dst:
        dst.write(cls.astype(np.int16)[None])
    return str(f)


def _scored_class(positions, cls):
    """Bedmap3 class of every pixel some scored tile covers."""
    cover = np.zeros(cls.shape, bool)
    for r, c in positions:
        cover[r:r + T, c:c + T] = True
    return cls[cover]


def _layout(tmp_path):
    """3 tiles wide x 1 tall: grounded | floating | grounded. Before the fix the
    overlapping grid filled the floating middle back in."""
    h, w = T, 3 * T
    paths, tf = _granule(tmp_path, h, w)
    cls = np.full((h, w), 3, np.int16)  # 3 = floating
    cls[:, :T] = 1
    cls[:, 2 * T:] = 1
    return paths, cls, _bedmap(tmp_path, cls, tf)


def test_edge_margin_no_longer_readmits_floating_ice(tmp_path):
    paths, cls, bm = _layout(tmp_path)
    plain, *_ = select_positions(paths, 0, bm, 0.95)
    assert plain == [(0, 0), (0, 2 * T)]
    pos, stride, *_ = select_positions(paths, MARGIN, bm, 0.95)
    assert stride == T - 2 * MARGIN
    assert pos and (_scored_class(pos, cls) == 1).all()


def test_edge_margin_without_bedmap_is_unchanged(tmp_path):
    paths, cls, _ = _layout(tmp_path)
    pos, stride, r0, c0, present = select_positions(paths, MARGIN)
    expected = [(r, c) for r in range(0, T, stride) for c in range(0, 3 * T, stride)]
    assert pos == expected and present is None


def test_kept_tiles_cover_the_whole_grounded_area_without_seams(tmp_path):
    """Every grounded pixel that some kept tile reads must be written by one of them --
    the dropped floating neighbours write nothing, so kept tiles keep that margin."""
    paths, cls, bm = _layout(tmp_path)
    pos, stride, r0, c0, present = select_positions(paths, MARGIN, bm, 0.95)
    h, w = cls.shape
    written = np.zeros(cls.shape, bool)
    for r, c in pos:
        th, tw = min(T, h - r), min(T, w - c)
        (rs, cs), win = write_window(r, c, th, tw, MARGIN, r0, c0, stride, present)
        written[win.row_off:win.row_off + win.height, win.col_off:win.col_off + win.width] = True
    read = np.zeros(cls.shape, bool)
    for r, c in pos:
        read[r:r + T, c:c + T] = True
    assert written[read].all()
    assert not written[cls != 1].any()


def test_write_window_matches_old_center_crop_when_no_filter():
    """present=None must give exactly the previous behaviour."""
    from crevasse.common.geotiff_crop import center_crop
    stride = T - 2 * MARGIN
    for r, c, h, w in [(0, 0, T, T), (stride, 2 * stride, T, T), (stride, stride, 200, T)]:
        (t, l, b, rr), (orow, ocol) = center_crop(r, c, h, w, MARGIN, 0, 0)
        (rs, cs), win = write_window(r, c, h, w, MARGIN, 0, 0, stride)
        assert (rs, cs) == (slice(t, b), slice(l, rr))
        assert (win.row_off, win.col_off, win.height, win.width) == (orow, ocol, b - t, rr - l)
