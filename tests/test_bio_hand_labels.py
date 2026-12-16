"""Pure-logic tests for crevasse.biomass.bio_hand_labels, using a small synthetic raster
(rasterio, written to tmp_path) and synthetic label GeoPackages, so these run fast and
need no real data.

Grid: 2048x2048 px at 5 m (4 x 4 tiles of 512 px = 2560 m), origin (100000, -200000), so
tile (r, c) has top-left corner (100000 + 2560 c, -200000 - 2560 r)."""
import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine
from shapely.geometry import box, LineString, MultiLineString

from crevasse.biomass.bio_hand_labels import load_labels, tile_labels, pixel_rasters

CRS = "EPSG:3031"
X0, Y0, RES, T = 100000.0, -200000.0, 5.0, 2560.0  # T = tile edge in metres


def tile_box(r, c, x0=0.0, y0=0.0, x1=1.0, y1=1.0):
    """A box covering the fractional sub-rectangle (x0..x1, y0..y1) of tile (r, c),
    measured from the tile's top-left corner."""
    left, top = X0 + c * T, Y0 - r * T
    return box(left + x0 * T, top - y1 * T, left + x1 * T, top - y0 * T)


@pytest.fixture
def raster(tmp_path):
    path = tmp_path / "g_HH_intensity.tif"
    with rasterio.open(path, "w", driver="GTiff", width=2048, height=2048, count=1,
                       dtype="float32", crs=CRS, transform=Affine(RES, 0, X0, 0, -RES, Y0)) as dst:
        dst.write(np.ones((2048, 2048), np.float32), 1)
    return str(path)


def write_poly(tmp_path, items):
    """items: [(Type, geometry, Width-or-None), ...] -> poly gpkg path."""
    gdf = gpd.GeoDataFrame({"Type": [i[0] for i in items],
                            "Width": [np.nan if i[2] is None else i[2] for i in items]},
                           geometry=[i[1] for i in items], crs=CRS)
    path = tmp_path / "x_poly_lbl.gpkg"
    gdf.to_file(path, driver="GPKG")
    return str(path)


def write_lines(tmp_path, geoms):
    path = tmp_path / "x_line_lbl.gpkg"
    gpd.GeoDataFrame(geometry=geoms, crs=CRS).to_file(path, driver="GPKG")
    return str(path)


def labelled(tmp_path, raster, items, lines=None, **kw):
    lp = write_lines(tmp_path, lines) if lines is not None else None
    labels = load_labels(write_poly(tmp_path, items), lp)
    return labels, tile_labels(labels, raster, "g", **kw).set_index(["row", "col"])


def test_clean_fully_covered_tile_is_none(tmp_path, raster):
    _, df = labelled(tmp_path, raster, [("Validity Mask", tile_box(0, 0), None)])
    assert df.loc[(0, 0), "label"] == "none"
    assert df.loc[(0, 0), "label_source"] == "hand_poly"
    assert len(df) == 1  # only the tile touching the mask is listed


def test_98_percent_covered_is_ambiguous(tmp_path, raster):
    _, df = labelled(tmp_path, raster, [("Validity Mask", tile_box(0, 0, 0, 0, 1, 0.98), None)])
    assert df.loc[(0, 0), "label"] == "ambiguous"
    assert df.loc[(0, 0), "valid_frac"] == pytest.approx(0.98)


def test_1_percent_crevasse_is_ambiguous_and_3_percent_is_crevasse(tmp_path, raster):
    items = [("Validity Mask", tile_box(0, 0), None),
             ("Crevasse", tile_box(0, 0, 0, 0, 0.1, 0.1), 10.0),   # 1% of tile (0, 0)
             ("Validity Mask", tile_box(0, 1), None),
             ("Crevasse", tile_box(0, 1, 0, 0, 0.3, 0.1), 10.0)]   # 3% of tile (0, 1)
    _, df = labelled(tmp_path, raster, items)
    assert df.loc[(0, 0), "crev_frac"] == pytest.approx(0.01)
    assert df.loc[(0, 0), "label"] == "ambiguous"
    assert df.loc[(0, 512), "label"] == "crevasse"


def test_crevasse_outside_mask_still_counts(tmp_path, raster):
    """A crevasse anywhere counts: no coverage requirement. The tile is listed because
    the mask touches it, but valid_frac is tiny."""
    items = [("Validity Mask", tile_box(0, 0, 0, 0, 0.05, 1), None),
             ("Crevasse", tile_box(0, 0, 0.5, 0.5, 0.8, 0.8), 10.0)]
    _, df = labelled(tmp_path, raster, items)
    assert df.loc[(0, 0), "label"] == "crevasse"


def test_crevasse_presence_same_as_field(tmp_path, raster):
    for typ in ("Crevasse Field", "Crevasse Presence"):
        d = tmp_path / typ.replace(" ", "_")
        d.mkdir()
        labels, df = labelled(d, raster, [("Validity Mask", tile_box(0, 0), None),
                                           (typ, tile_box(0, 0, 0, 0, 0.5, 0.5), None)])
        assert not labels.field.is_empty
        assert df.loc[(0, 0), "field_frac"] == pytest.approx(0.25)
        assert df.loc[(0, 0), "label"] == "ambiguous"


def test_line_in_clean_covered_tile_is_not_none(tmp_path, raster):
    line = MultiLineString([LineString([(X0 + 100, Y0 - 100), (X0 + 900, Y0 - 900)])])
    _, df = labelled(tmp_path, raster, [("Validity Mask", tile_box(0, 0), None)], lines=[line])
    assert bool(df.loc[(0, 0), "has_line"]) is True
    assert df.loc[(0, 0), "label"] == "ambiguous"


def test_null_and_empty_lines_are_dropped(tmp_path, raster):
    line = LineString([(X0 + 100, Y0 - 100), (X0 + 900, Y0 - 900)])
    labels, df = labelled(tmp_path, raster, [("Validity Mask", tile_box(0, 0), None)],
                          lines=[line, None, LineString()])
    assert labels.lines is not None and not labels.lines.is_empty
    assert df.loc[(0, 0), "label"] == "ambiguous"


def test_lines_as_positive_marks_uncovered_tile_and_never_none(tmp_path, raster):
    line_out = LineString([(X0 + T + 100, Y0 - 100), (X0 + T + 900, Y0 - 900)])  # tile (0, 1)
    line_in = LineString([(X0 + 100, Y0 - 100), (X0 + 900, Y0 - 900)])           # tile (0, 0)
    items = [("Validity Mask", tile_box(0, 0), None)]
    _, df = labelled(tmp_path, raster, items, lines=[line_out, line_in], lines_as_positive=True)
    assert df.loc[(0, 512), "label"] == "crevasse"
    assert df.loc[(0, 512), "label_source"] == "hand_line"
    assert df.loc[(0, 512), "valid_frac"] == 0
    # fully covered tile with a line: valid_frac >= neg_cover, so the line does not promote it
    assert df.loc[(0, 0), "label"] == "ambiguous"
    assert (df["label"] != "none").all()


def test_lines_not_candidates_unless_lines_as_positive(tmp_path, raster):
    line_out = LineString([(X0 + T + 100, Y0 - 100), (X0 + T + 900, Y0 - 900)])
    _, df = labelled(tmp_path, raster, [("Validity Mask", tile_box(0, 0), None)], lines=[line_out])
    assert list(df.index) == [(0, 0)]


def test_tile_corner_is_top_left(tmp_path, raster):
    _, df = labelled(tmp_path, raster, [("Validity Mask", tile_box(2, 3), None)])
    assert df.loc[(1024, 1536), "x_m"] == X0 + 3 * T
    assert df.loc[(1024, 1536), "y_m"] == Y0 - 2 * T
    assert list(df.reset_index()[["row", "col"]].iloc[0]) == [1024, 1536]


def test_pixel_rasters_field_narrow_crevasse_and_outside_valid(tmp_path, raster):
    items = [("Validity Mask", tile_box(0, 0, 0, 0, 0.5, 1), None),            # left half valid
             ("Crevasse Field", tile_box(0, 0, 0, 0, 0.25, 0.5), None),        # top-left quarter of that
             ("Crevasse", tile_box(0, 0, 0.30, 0.60, 0.40, 0.70), 5.0),        # narrow, clean area
             ("Crevasse", tile_box(0, 0, 0.30, 0.80, 0.40, 0.90), 20.0)]       # wide, clean area
    labels = load_labels(write_poly(tmp_path, items))
    target, weight = pixel_rasters(labels, raster, 0, 0, min_width=10.0)
    assert target.shape == weight.shape == (512, 512)
    assert target.dtype == weight.dtype == np.float32

    # clean valid pixel: target 0, weight 1
    assert (target[400, 20], weight[400, 20]) == (0.0, 1.0)
    # inside field (not crevasse): unknown
    assert weight[50, 50] == 0.0 and target[50, 50] == 0.0
    # narrow crevasse (width 5 < 10): positive target, but weight 0
    assert target[333, 180] == 1.0
    assert weight[333, 180] == 0.0
    # wide crevasse: target 1, weight 1
    assert (target[435, 180], weight[435, 180]) == (1.0, 1.0)
    # outside valid
    assert (target[400, 400], weight[400, 400]) == (0.0, 0.0)

    # without min_width the narrow crevasse is a normal positive
    t2, w2 = pixel_rasters(labels, raster, 0, 0)
    assert (t2[333, 180], w2[333, 180]) == (1.0, 1.0)


def test_pixel_rasters_nan_width_is_kept(tmp_path, raster):
    items = [("Validity Mask", tile_box(0, 0), None),
             ("Crevasse", tile_box(0, 0, 0.3, 0.3, 0.4, 0.4), None)]
    labels = load_labels(write_poly(tmp_path, items))
    target, weight = pixel_rasters(labels, raster, 0, 0, min_width=10.0)
    assert (target[180, 180], weight[180, 180]) == (1.0, 1.0)
