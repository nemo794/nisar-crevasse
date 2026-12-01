"""Mosaic a directory of AlphaEarth/Earth Engine label GeoTIFFs into one VRT, and refuse
anything that is not on the BIOMASS grid.

    python -m crevasse.biomass.bio_build_aoi_vrt --aoi-dir <dir of *.tif> --out mosaic.vrt

Earth Engine splits a large export into tiles (`name-0000000000-0000065536.tif`). The
feature builder (`bio_tile_features.py --aoi`) reads ONE raster, so this writes a VRT over
them. It needs no GDAL command line: the VRT is plain XML written here, readable by rasterio.

WHAT IS CHECKED, and why each is fatal rather than a warning
  * every tile is EPSG:3031, 5.0 m square pixels, one Byte band -- the granule grid. A
    label raster on another grid would be silently misaligned by the integer-offset
    arithmetic the feature builder uses, and every label would be wrong with no error.
  * every tile's origin sits on a whole 5 m step of every other tile's, so the mosaic is
    one lattice (a half-pixel shift between export tiles is a seam of wrong labels).
  * values are only 0/1 (a sample is read): the feature builder counts `== 1` as crevasse
    and byte 0 as "not crevasse". A 0/255 export would make every tile negative.

WHAT IS NOT CHECKED: that the export box covers ground you trust for NEGATIVES. Byte 0
outside the box means "never evaluated", and the feature builder treats a tile as a usable
negative only if it lies inside this mosaic's BOUNDS. Export a box you actually mean.
"""
import argparse
import glob
import os
import sys
from xml.sax.saxutils import escape

import numpy as np
import rasterio
from rasterio.windows import Window

PX_M = 5.0


def build(aoi_dir, out):
    paths = sorted(glob.glob(os.path.join(aoi_dir, "*.tif")) + glob.glob(os.path.join(aoi_dir, "*.tiff")))
    if not paths:
        raise SystemExit(f"no .tif files in {aoi_dir}")
    infos = []
    for p in paths:
        with rasterio.open(p) as s:
            if s.crs is None or s.crs.to_epsg() != 3031:
                raise SystemExit(f"{p}: CRS is {s.crs}, expected EPSG:3031 "
                                 f"(export from Earth Engine with crs='EPSG:3031')")
            if abs(s.transform.a - PX_M) > 1e-6 or abs(s.transform.e + PX_M) > 1e-6 \
                    or s.transform.b or s.transform.d:
                raise SystemExit(f"{p}: pixel is {s.transform.a} x {s.transform.e} m "
                                 f"(rotation {s.transform.b},{s.transform.d}); expected "
                                 f"5 m north-up. Export with scale=5, crs transform on the grid.")
            if s.count != 1 or s.dtypes[0] != "uint8":
                raise SystemExit(f"{p}: {s.count} band(s) of {s.dtypes[0]}; expected 1 Byte band")
            sample = s.read(1, window=Window(0, 0, min(s.width, 2048), min(s.height, 2048)))
            bad = np.setdiff1d(np.unique(sample), [0, 1])
            if bad.size:
                raise SystemExit(f"{p}: values {bad[:6].tolist()} found; expected only 0 (not "
                                 f"crevasse / unevaluated) and 1 (crevasse)")
            infos.append((p, s.transform.c, s.transform.f, s.width, s.height))

    x0 = min(i[1] for i in infos)
    y0 = max(i[2] for i in infos)
    w = int(round(max(i[1] + i[3] * PX_M for i in infos) - x0) / PX_M)
    h = int(round(y0 - min(i[2] - i[4] * PX_M for i in infos)) / PX_M)
    for p, x, y, _, _ in infos:
        for v, ref, name in ((x, x0, "x"), (y, y0, "y")):
            if abs((v - ref) / PX_M - round((v - ref) / PX_M)) > 1e-4:
                raise SystemExit(f"{p}: {name} origin is not a whole 5 m step from the mosaic "
                                 f"origin; export tiles are on different pixel lattices")

    with rasterio.open(paths[0]) as s:
        wkt = s.crs.to_wkt()
    base = os.path.dirname(os.path.abspath(out))
    xml = [f'<VRTDataset rasterXSize="{w}" rasterYSize="{h}">',
           f"  <SRS>{escape(wkt)}</SRS>",
           f"  <GeoTransform>{x0!r}, {PX_M!r}, 0.0, {y0!r}, 0.0, {-PX_M!r}</GeoTransform>",
           '  <VRTRasterBand dataType="Byte" band="1">']
    for p, x, y, tw, th in infos:
        xo, yo = int(round((x - x0) / PX_M)), int(round((y0 - y) / PX_M))
        # ABSOLUTE source paths: a relative one breaks when the output dir is reached through a
        # symlink (e.g. /scratch -> /gpfs/scratch), because ".." is resolved from the real location.
        src = os.path.realpath(p)
        xml += ["    <SimpleSource>",
                f'      <SourceFilename relativeToVRT="0">{escape(src)}</SourceFilename>',
                "      <SourceBand>1</SourceBand>",
                f'      <SrcRect xOff="0" yOff="0" xSize="{tw}" ySize="{th}" />',
                f'      <DstRect xOff="{xo}" yOff="{yo}" xSize="{tw}" ySize="{th}" />',
                "    </SimpleSource>"]
    xml += ["  </VRTRasterBand>", "</VRTDataset>", ""]
    os.makedirs(base, exist_ok=True)
    # Write to a temp name, validate by reading it, and only then move it into place: a failed
    # validation must not leave a broken $out behind (aoi.slurm refuses to overwrite an existing one).
    tmp = out + ".partial"
    with open(tmp, "w") as f:
        f.write("\n".join(xml))

    try:
        with rasterio.open(tmp) as v:
            npos = int((v.read(1, window=Window(0, 0, min(w, 4096), min(h, 4096))) == 1).sum())
            bounds = tuple(round(b) for b in v.bounds)
    except Exception:
        os.remove(tmp)
        raise
    os.replace(tmp, out)
    print(f"wrote {out}: {len(infos)} tiles, {w} x {h} px, bounds {bounds}")
    print(f"  crevasse pixels in the first 4096x4096 corner: {npos}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aoi-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    build(a.aoi_dir, a.out)


if __name__ == "__main__":
    main()
