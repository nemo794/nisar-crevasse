"""Hand-drawn crevasse labels (GeoPackages, EPSG:3031) -> labels on the gate's 512 px
tile grid, plus per-pixel (target, weight) rasters for a later U-Net step.

The labeller drew, per granule, a `*_poly_lbl.gpkg` with four kinds of polygon (column
`Type`): `Validity Mask` (the area they actually checked), `Crevasse Field` / `Crevasse
Presence` (same meaning, different sensor exports -- both are "field": a region known to
hold crevasses without every one being outlined) and `Crevasse` (individual outlined
crevasses, with an optional `Width` in metres). An optional `*_line_lbl.gpkg` holds
crevasse centrelines, which carry no attributes and are only trustworthy as "a crevasse
is here" evidence, never as "nothing is here".

The tile grid is defined by a granule raster: tile (row, col) is `Window(col, row, 512,
512)` with row/col multiples of 512 from pixel (0, 0), full tiles only. `x_m`, `y_m` are
the tile's TOP-LEFT map corner, matching the existing feature table, so rows join on
(granule, row, col).

Tile labels, checked in order:
  crevasse   crev_frac >= pos_frac. A crevasse anywhere counts; no coverage requirement.
  none       valid_frac >= neg_cover AND no field, no crevasse and no line in the tile.
  ambiguous  anything else inside the mask (partly covered, field only, a line only...).
With `lines_as_positive`, a not-yet-`crevasse` tile holding a line and not (nearly) fully
covered by the mask becomes `crevasse` (label_source "hand_line"). Lines never produce
`none`: the labeller's silence about a line says nothing about the absence of crevasses.
"""
import argparse
from dataclasses import dataclass
from typing import Optional

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio.features import rasterize
from rasterio.windows import Window, bounds as window_bounds, transform as window_transform
from shapely.geometry import box

TILE = 512
FIELD_TYPES = ("Crevasse Field", "Crevasse Presence")


@dataclass
class HandLabels:
    valid: object                # unioned Validity Mask polygons (may be empty)
    field: object                # unioned Crevasse Field / Presence polygons
    crevasse: object             # unioned individual Crevasse polygons
    crevasse_gdf: gpd.GeoDataFrame  # individual crevasses, with a `Width` column
    lines: Optional[object]      # unioned valid centrelines, or None if no line file


def _clean(gdf):
    """Drop null/empty geometries and make polygons valid (hand-drawn rings often self-touch)."""
    g = gdf[~gdf.geometry.isna() & ~gdf.geometry.is_empty].copy()
    g["geometry"] = shapely.make_valid(g.geometry.values)
    return g[~g.geometry.is_empty]


def _union(geoms):
    geoms = list(geoms)
    return shapely.union_all(geoms) if geoms else shapely.Polygon()


def load_labels(poly_path, line_path=None):
    """Read the label GeoPackages into a `HandLabels` of unioned geometries."""
    poly = _clean(gpd.read_file(poly_path))
    typ = poly["Type"].astype(str).str.strip()
    valid = _union(poly.geometry[typ == "Validity Mask"])
    field = _union(poly.geometry[typ.isin(FIELD_TYPES)])
    crev = poly[typ == "Crevasse"].copy()
    if "Width" not in crev.columns:
        crev["Width"] = np.nan
    crev = crev[["Width", "geometry"]].reset_index(drop=True)
    lines = None
    if line_path is not None:
        ln = gpd.read_file(line_path)
        ln = ln[~ln.geometry.isna() & ~ln.geometry.is_empty]
        ln = ln[ln.geometry.is_valid]  # invalid centrelines are dropped, not repaired
        lines = shapely.union_all(list(ln.geometry)) if len(ln) else shapely.LineString()
    return HandLabels(valid=valid, field=field, crevasse=_union(crev.geometry),
                      crevasse_gdf=crev, lines=lines)


def _tile_grid(raster_path):
    """(transform, n_rows, n_cols) of full 512 px tiles on the raster's grid."""
    with rasterio.open(raster_path) as src:
        return src.transform, src.height // TILE, src.width // TILE


def _tile_box(transform, row, col):
    return box(*window_bounds(Window(col, row, TILE, TILE), transform))


def _area_frac(geom, tile, tile_area):
    """area(tile ∩ geom) / tile area; 0 for an empty geom."""
    if geom is None or geom.is_empty:
        return 0.0
    return float(shapely.intersection(geom, tile).area / tile_area)


def tile_labels(labels, raster_path, granule_id, neg_cover=0.99, pos_frac=0.02,
                lines_as_positive=False):
    """One row per full 512 px tile that intersects the validity mask (or, with
    `lines_as_positive`, the mask or the lines), with its coverage fractions and label."""
    transform, n_rows, n_cols = _tile_grid(raster_path)
    rr, cc = np.meshgrid(np.arange(n_rows) * TILE, np.arange(n_cols) * TILE, indexing="ij")
    rr, cc = rr.ravel(), cc.ravel()  # pixel offsets (multiples of 512)
    tiles = np.array([_tile_box(transform, r, c) for r, c in zip(rr, cc)], dtype=object)
    tree = shapely.STRtree(tiles)

    # Candidate tiles come from the tree, not a scan of every tile.
    cand = set()
    if not labels.valid.is_empty:
        cand.update(tree.query(labels.valid, predicate="intersects").tolist())
    has_lines = labels.lines is not None and not labels.lines.is_empty
    if lines_as_positive and has_lines:
        cand.update(tree.query(labels.lines, predicate="intersects").tolist())

    tile_area = TILE * TILE * abs(transform.a * transform.e)
    rows = []
    for i in sorted(cand):
        tile = tiles[i]
        r, c = int(rr[i]), int(cc[i])
        left, _, _, top = tile.bounds
        valid_frac = _area_frac(labels.valid, tile, tile_area)
        field_frac = _area_frac(labels.field, tile, tile_area)
        crev_frac = _area_frac(labels.crevasse, tile, tile_area)
        # length > 0, not just "touches": a line grazing a tile edge is not in the tile.
        has_line = bool(has_lines and shapely.intersection(labels.lines, tile).length > 0)

        if crev_frac >= pos_frac:
            label, source = "crevasse", "hand_poly"
        elif (valid_frac >= neg_cover and field_frac == 0 and crev_frac == 0
              and not has_line):
            label, source = "none", "hand_poly"
        elif valid_frac > 0:
            label, source = "ambiguous", "hand_poly"
        else:
            label, source = None, None  # line-only tile, outside the mask
        if lines_as_positive and label != "crevasse" and has_line and valid_frac < neg_cover:
            label, source = "crevasse", "hand_line"
        if label is None:
            continue
        rows.append(dict(granule=granule_id, row=r, col=c, x_m=left, y_m=top,
                         valid_frac=valid_frac, field_frac=field_frac, crev_frac=crev_frac,
                         has_line=has_line, label=label, label_source=source))
    cols = ["granule", "row", "col", "x_m", "y_m", "valid_frac", "field_frac", "crev_frac",
            "has_line", "label", "label_source"]
    return pd.DataFrame(rows, columns=cols)


def pixel_rasters(labels, raster_path, row, col, min_width=None):
    """(target, weight) float32 512x512 arrays for one tile. Inside the mask and outside
    field/crevasse: 0 / 1. Crevasse: 1 / 1, except crevasses narrower than `min_width`
    (NaN widths are kept), which get weight 0. Inside field but not crevasse: weight 0
    (unknown, may hold unlabelled crevasses). Outside the mask: weight 0. Outlined
    crevasses are positives wherever they are, as they are for the tile label."""
    transform, _, _ = _tile_grid(raster_path)
    win = Window(col, row, TILE, TILE)
    wt = window_transform(win, transform)
    tile = box(*window_bounds(win, transform))

    def burn(geoms, value, out):
        geoms = [g for g in geoms if g is not None and not g.is_empty]
        if geoms:
            rasterize([(g, value) for g in geoms], out_shape=(TILE, TILE), transform=wt,
                      fill=0, out=out, default_value=value)

    def clip(g):
        return shapely.intersection(g, tile) if g is not None and not g.is_empty else None

    inside = np.zeros((TILE, TILE), np.uint8)
    burn([clip(labels.valid)], 1, inside)
    field = np.zeros((TILE, TILE), np.uint8)
    burn([clip(labels.field)], 1, field)

    g = labels.crevasse_gdf
    width = g["Width"].to_numpy(dtype=float)
    narrow = (width < min_width) if min_width is not None else np.zeros(len(g), bool)
    geoms = np.asarray(g.geometry.values, dtype=object)
    crev = np.zeros((TILE, TILE), np.uint8)
    burn([clip(x) for x in geoms], 1, crev)
    wide = np.zeros((TILE, TILE), np.uint8)
    burn([clip(x) for x in geoms[~narrow]], 1, wide)

    target = (crev > 0).astype(np.float32)
    weight = ((inside > 0) & (field == 0)).astype(np.float32)
    weight[wide > 0] = 1.0       # wide crevasses are certain positives
    weight[(crev > 0) & (wide == 0)] = 0.0  # crevasse only via narrow polygons: unreliable
    return target, weight


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--poly", required=True, help="*_poly_lbl.gpkg")
    ap.add_argument("--line", default=None, help="*_line_lbl.gpkg")
    ap.add_argument("--raster", required=True, help="granule *_HH_intensity.tif (defines the grid)")
    ap.add_argument("--granule", required=True)
    ap.add_argument("--lines-as-positive", action="store_true")
    ap.add_argument("--out", required=True, help="output CSV")
    a = ap.parse_args()
    labels = load_labels(a.poly, a.line)
    df = tile_labels(labels, a.raster, a.granule, lines_as_positive=a.lines_as_positive)
    df.to_csv(a.out, index=False)
    print(f"wrote {len(df)} tiles to {a.out}")
    print(df.groupby(["label", "label_source"]).size().to_string() if len(df) else "no tiles")


if __name__ == "__main__":
    main()
