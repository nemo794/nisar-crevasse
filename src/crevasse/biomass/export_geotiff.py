"""Export a full granule gate+segmentation run to two Cloud-Optimized GeoTIFFs (COG)
registered on the source granule's own grid.

    python src/export_geotiff.py --granule <dir> --out-dir data/export_granule
    # -> data/export_granule/gate_prob.tif     one band, float32, NaN nodata, COG
    # -> data/export_granule/unet_prob.tif     one band, float32, NaN nodata, COG

Both outputs share the HH polarization file's CRS, transform, width and height EXACTLY
(all four polarizations share the same grid on a BIOMASS granule), so they open lined up
with the granule itself in QGIS / rasterio / any GIS tool -- no separate transform
bookkeeping needed on the reading side.

Written as a COG: 512px internal blocksize, DEFLATE/predictor=3 (matches a collaborator's
specified GDAL creation options -- BLOCKSIZE=512, COMPRESS=DEFLATE, LEVEL=1, PREDICTOR=3,
OVERVIEW_RESAMPLING=AVERAGE, NUM_THREADS=ALL_CPUS, BIGTIFF=YES), with overviews and
embedded per-band statistics (`gdal_translate -stats`). The COG is produced in two steps:
this script streams its windowed `write()` calls to a temporary *tiled plain GeoTIFF*,
then converts that to the COG in one `gdal_translate` pass at the end (see
`crevasse.common.cog_io`). Opening the output with the COG driver directly and writing
windows into it does NOT stream -- the COG driver buffers every written block in memory
until close, which OOM-kills a full-granule run (observed 2026-09-25: SIGKILL/exit 137
mid-scan on a 16 GB worker). An earlier revision of this file claimed the COG driver
"supports the same incremental windowed write() calls"; the calls succeed but are
buffered, not flushed, so that was wrong -- hence the temp-GeoTIFF-then-translate path.

    gate_prob.tif   each tile's SCALAR gate probability, broadcast flat over its whole
                    512x512 footprint (the gate has no notion of "where inside the
                    tile"). NaN for candidate positions that failed the fine-grained
                    valid-data check but were still inside the coarse prescan, and for
                    everywhere outside the scanned area entirely (see "NaN prefill"
                    below).
    unet_prob.tif   the U-Net's real per-pixel probability, written only for tiles the
                    gate flagged. NaN everywhere else: within the scanned area (gate said
                    no, or the tile failed the valid-data check) and outside it.

Streams tile-by-tile via windowed writes -- nothing in this script holds more than
`--batch-size` tiles in memory at once, so it runs on a laptop regardless of granule
size. The tradeoff is wall-clock time, not memory.

**THIS IS SLOW ON A FULL GRANULE** -- budget tens of minutes to hours depending on the
machine and how many tiles the gate flags. Use --max-tiles for a quick correctness check
(a handful of tiles, seconds) before ever starting a full run. `BiomassUNetSegmenter`
picks up CUDA automatically if it's there, so a GPU machine is the real fix, not a
smaller batch.

NaN prefill: unwritten GeoTIFF blocks are not guaranteed to read back as the declared
NaN nodata value -- GDAL fills a block a driver never wrote with 0 by default, which
QGIS (and most viewers) render as solid black rather than the white it uses for real
NaN nodata -- confirmed 2026-09-23 on a full, uncropped export as a black ring outside
the white NaN ring around the scanned footprint. Both outputs are prefilled with NaN
across their ENTIRE extent right after creation (`geotiff_crop.prefill_nan`), before any
real or per-position write, so no block is ever left at GDAL's 0 default -- the area
outside the scanned footprint reads back as genuine NaN, same as a gate-rejected tile.

`--crop-to-scanned` shrinks the output to the bounding box of the positions actually
processed this run (still on the source grid, so it opens lined up the same way, just
over a smaller extent). Off by default -- the full-source-extent output stays available
for callers that need exact pixel alignment with the untouched source raster.

`--edge-margin` fixes a real, separate artifact: independent non-overlapping tile
inference scores each tile with no context beyond its own edge, which shows up as a
faint but real grid of dimmer U-Net probability running along the exact tile boundaries
(confirmed 2026-09-23 on a real export). `--edge-margin N` rescores on an overlapping,
`(512 - 2*N)`-pixel-stride grid instead, and keeps only each tile's center region (the
outer N-pixel ring is discarded and covered by the *next* tile's center instead, except
at the true boundary of the scanned area, where it's kept since nothing follows it).
Costs roughly `(512 / (512 - 2*N))^2` times more U-Net forward passes -- not free, but
the seam is gone. Not currently combinable with `--crop-to-scanned`. Off by default.

`--min-grounded` (with `--bedmap-mask`) drops candidate positions before any gate/U-Net
scoring whose Bedmap3 grounded-ice fraction is below the given cut -- e.g. `0.7` keeps
only tiles that are at least 70% grounded ice, discarding floating-shelf/sea-ice/rock/
ocean tiles up front rather than letting the gate see and score them. See
`crevasse.common.grounded_filter` for why this reads each tile's own real pixel window
rather than a separate precomputed context grid. Off by default: pass `--bedmap-mask`
with no value to use the bundled `models/bedmap3_mask.tif`, a path to use your own, or
omit it entirely to skip grounded filtering. Both flags are required together.

With both `--edge-margin` and `--min-grounded`, the grounded filter is applied AGAIN to
the overlapping grid. `--edge-margin` rebuilds its grid over the bounding box of the
kept tiles, and that box takes back whatever floating ice, rock or ocean lies between
scattered grounded tiles -- measured 2026-12-11 before this fix, 28% (Brunt DU3PLT) and
40% (Larsen DU5OBE) of the scored area was not grounded, against under 1% with the
filter alone. A kept tile whose overlapping neighbour was dropped writes its own margin
on that side, so the dropped neighbour leaves no NaN seam inside grounded ground.

`--gate-rank FRAC` (with `--bedmap-mask --min-grounded`) flags the top FRAC of the
granule's grounded tiles by gate score, instead of a fixed `--gate-thresh`. The gate's
score scale shifts with track, so a fixed cut skips whole granules: the shipped gate at
0.65 flags 0% of grounded Brunt and Larsen. It runs as two passes, gate on every tile
first, then the U-Net on the flagged ones. `gate_prob.tif` still holds the raw gate score.
`--gate-bundle` selects a different RF bundle, e.g. the 20-feature gate checked at
`--gate-rank 0.5` in data/biomass/gate/reports/brunt_gate_check_plan.md. Both are off by
default, so existing commands are unchanged.
"""
import argparse
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

from crevasse.biomass.pipeline_predict import BiomassCrevassePipeline, rank_flags
from crevasse.biomass.run_granule import _granule_paths, _coarse_valid_frac, POLS, T
from crevasse.common.geotiff_crop import (crop_window, crop_transform, prefill_nan,
                                           overlap_positions, center_crop)
from crevasse.common.grounded_filter import grounded_vrt, filter_grounded, DEFAULT_BEDMAP_MASK
from crevasse.common.cog_io import open_temp_tiff, finalize_cog


def select_positions(paths, edge_margin=0, bedmap_mask=None, min_grounded=None,
                     min_valid_frac=0.99):
    """Tile anchor positions to score, before any read at native resolution.

    Returns `(positions, stride, area_row0, area_col0, present)`. `present` is the set of
    overlapping positions that survived the grounded re-filter (None unless both
    `edge_margin` and `bedmap_mask` are on); `write_window` uses it to stop a kept tile
    trimming a margin that no dropped neighbour will cover."""
    with rasterio.open(paths["HH"]) as src:
        shape_full = src.shape
        width, height = src.width, src.height
        src_transform = src.transform
        src_crs = src.crs

    def tile_wh(row, col):
        return min(T, width - col), min(T, height - row)

    vf = _coarse_valid_frac(paths, shape_full)
    cand = np.argwhere(vf >= min_valid_frac)
    positions = [(int(i) * T, int(j) * T) for i, j in cand]

    if bedmap_mask:
        with grounded_vrt(bedmap_mask, src_crs, src_transform, width, height) as gvrt:
            before = len(positions)
            positions = filter_grounded(gvrt, positions, tile_wh, width, height, min_grounded)
        print(f"--min-grounded {min_grounded}: kept {len(positions)} of {before} "
              f"candidate positions")

    stride = T
    area_row0 = area_col0 = 0
    present = None
    if edge_margin and positions:
        stride = T - 2 * edge_margin
        if stride <= 0:
            raise ValueError(f"--edge-margin {edge_margin} too large for tile size {T}")
        bb = crop_window(positions, T, width, height)
        area_row0, area_col0 = bb.row_off, bb.col_off
        positions = overlap_positions(bb.row_off, bb.row_off + bb.height,
                                       bb.col_off, bb.col_off + bb.width, stride)
        print(f"--edge-margin {edge_margin}: rescoring on a {stride}px-stride "
              f"overlapping grid ({len(positions)} positions) within the "
              f"{bb.width}x{bb.height} px valid-data bounding box")
        if bedmap_mask:
            # the bounding box re-admits whatever lies between grounded tiles, so the
            # overlapping grid gets the same per-tile test the coarse grid had
            with grounded_vrt(bedmap_mask, src_crs, src_transform, width, height) as gvrt:
                before = len(positions)
                positions = filter_grounded(gvrt, positions, tile_wh, width, height,
                                            min_grounded)
            present = set(positions)
            print(f"--min-grounded {min_grounded} on the overlapping grid: kept "
                  f"{len(positions)} of {before} positions")
    return positions, stride, area_row0, area_col0, present


def write_window(row, col, h, w_, edge_margin, area_row0, area_col0, stride,
                 present=None, row_off=0, col_off=0):
    """The (array slice, output Window) to actually write for a tile read at (row, col)
    with shape (h, w_) -- the full tile unless --edge-margin trims it to its center (see
    center_crop's own docstring for the true-boundary exception). With `present`, a side
    whose overlapping neighbour is not in `present` keeps its margin: that neighbour was
    dropped by the grounded re-filter and will never write the strip."""
    if not edge_margin:
        return (slice(0, h), slice(0, w_)), Window(col - col_off, row - row_off, w_, h)
    (top, left, bottom, right), _ = center_crop(row, col, h, w_, edge_margin,
                                                area_row0, area_col0)
    if present is not None:
        if (row - stride, col) not in present:
            top = 0
        if (row + stride, col) not in present:
            bottom = h
        if (row, col - stride) not in present:
            left = 0
        if (row, col + stride) not in present:
            right = w_
    return ((slice(top, bottom), slice(left, right)),
            Window(col + left - col_off, row + top - row_off, right - left, bottom - top))


def read_tile(srcs, row, col, width, height, min_valid_frac):
    """(4, h, w) float32 linear intensity for the tile at (row, col), nodata as NaN, or
    None if any polarisation is below `min_valid_frac` valid."""
    w = Window(col, row, min(T, width - col), min(T, height - row))
    arr = np.full((len(POLS), w.height, w.width), np.nan, dtype=np.float32)
    for pi, p in enumerate(POLS):
        a = srcs[p].read(1, window=w).astype(np.float32)
        a = np.where(a > 0, a, np.nan)
        if np.isfinite(a).mean() < min_valid_frac:
            return None
        arr[pi] = a
    return arr


def gate_first_pass(srcs, positions, width, height, min_valid_frac, gate, gate_method,
                    gate_rank, batch_size=64):
    """Score the gate on EVERY position before any U-Net call, then flag the top
    `gate_rank` fraction of the scoreable ones. Returns {(row, col): (prob, flag)}.
    Gate features need one tile read per position, so this costs minutes on a full
    granule against hours of U-Net time."""
    pos_ok, probs = [], []
    for b0 in range(0, len(positions), batch_size):
        batch, xs, ys, keep = [], [], [], []
        for row, col in positions[b0:b0 + batch_size]:
            arr = read_tile(srcs, row, col, width, height, min_valid_frac)
            if arr is None:
                continue
            pad = np.full((len(POLS), T, T), np.nan, dtype=np.float32)
            pad[:, :arr.shape[1], :arr.shape[2]] = arr
            bounds = srcs["HH"].window_bounds(Window(col, row, arr.shape[2], arr.shape[1]))
            batch.append(pad); xs.append(float(bounds[0])); ys.append(float(bounds[3]))
            keep.append((row, col))
        if batch:
            p = gate.predict_proba(np.stack(batch), np.array(xs), np.array(ys),
                                   method=gate_method)[gate_method]
            pos_ok += keep
            probs.append(np.asarray(p, np.float32))
        print(f"  gate pass: {min(b0 + batch_size, len(positions))}/{len(positions)}", end="\r")
    print()
    prob = np.concatenate(probs) if probs else np.zeros(0, np.float32)
    flag = rank_flags(prob, gate_rank)
    print(f"--gate-rank {gate_rank}: flagged {int(flag.sum())} of {int(np.isfinite(prob).sum())} "
          f"scoreable positions (cut at P = "
          f"{float(np.min(prob[flag])) if flag.any() else float('nan'):.3f})")
    return {rc: (float(p), bool(f)) for rc, p, f in zip(pos_ok, prob, flag)}


def export_geotiffs(granule_dir, out_dir, max_tiles=None, batch_size=16,
                     gate_method="rf", gate_thresh=0.65, min_valid_frac=0.99,
                     crop_to_scanned=False, edge_margin=0,
                     bedmap_mask=None, min_grounded=None, onnx=None, onnx_threads=None,
                     gate_bundle=None, gate_rank=None):
    """Stream a full (or capped) granule run to `gate_prob.tif` and `unet_prob.tif`
    under `out_dir`, both lined up with the granule's own grid. Returns the two output
    paths. See the module docstring for the write semantics, and for what
    `crop_to_scanned`/`edge_margin` change. `gate_bundle` loads a different RF bundle;
    `gate_rank` replaces `gate_thresh` with a per-granule rank cutoff (two passes)."""
    if crop_to_scanned and edge_margin:
        raise ValueError("--crop-to-scanned and --edge-margin are not supported together yet")
    if bool(bedmap_mask) != (min_grounded is not None):
        raise ValueError("--bedmap-mask and --min-grounded must be given together")
    if gate_rank is not None and not bedmap_mask:
        raise ValueError(
            "--gate-rank ranks tiles within the granule, so the population ranked must be "
            "the one it was validated on: grounded ice. Pass --bedmap-mask --min-grounded "
            "(0.95 matches gate training and the Brunt check).")
    if gate_rank is not None and max_tiles is not None:
        raise ValueError("--gate-rank ranks against the whole granule; --max-tiles would "
                         "rank a prefix of it and flag a different set. Use one or the other.")
    out_dir = Path(out_dir)
    paths = _granule_paths(granule_dir)

    with rasterio.open(paths["HH"]) as src:
        profile = src.profile
        width, height = src.width, src.height
        src_transform = src.transform

    positions, stride, area_row0, area_col0, present = select_positions(
        paths, edge_margin, bedmap_mask, min_grounded, min_valid_frac)

    if max_tiles is not None and len(positions) > max_tiles:
        positions = positions[:max_tiles]
    print(f"{len(positions)} candidate tile positions "
          f"({'capped, prefix of the scan order' if max_tiles else 'full granule'})")
    if not positions:
        print("No candidates -- writing all-NaN full-extent GeoTIFFs "
              "(--edge-margin/--crop-to-scanned have nothing to rescore or crop to).")

    row_off = col_off = 0
    if crop_to_scanned and positions:
        win = crop_window(positions, T, width, height)
        row_off, col_off = win.row_off, win.col_off
        profile = profile.copy()
        profile.update(width=win.width, height=win.height,
                        transform=crop_transform(win, src_transform))
        print(f"Cropped to the scanned area: {win.width}x{win.height} px "
              f"(was {width}x{height})")

    gate_path = out_dir / "gate_prob.tif"
    unet_path = out_dir / "unet_prob.tif"
    pipe = BiomassCrevassePipeline(gate_method=gate_method, gate_thresh=gate_thresh,
                                    onnx=onnx, onnx_threads=onnx_threads,
                                    gate_bundle=gate_bundle)

    def _write_window(row, col, h, w_):
        return write_window(row, col, h, w_, edge_margin, area_row0, area_col0, stride,
                            present, row_off, col_off)

    srcs = {p: rasterio.open(paths[p]) for p in POLS}
    decided = None
    if gate_rank is not None:
        decided = gate_first_pass(srcs, positions, width, height, min_valid_frac,
                                  pipe.gate, gate_method, gate_rank)
    n_scored = n_flagged = n_dropped = 0
    # Stream windowed writes to temporary tiled GeoTIFFs, then convert each to a COG in one
    # gdal_translate pass at the end -- see crevasse.common.cog_io for why writing the COG
    # directly (as this used to) OOMs on a full granule.
    dst_gate, gate_temp = open_temp_tiff(gate_path, profile, T)
    dst_unet, unet_temp = open_temp_tiff(unet_path, profile, T)
    try:
        with dst_gate, dst_unet:

            prefill_nan(dst_gate)
            prefill_nan(dst_unet)

            for b0 in range(0, len(positions), batch_size):
                batch_pos = positions[b0:b0 + batch_size]
                tiles, kept_pos, x_m, y_m = [], [], [], []
                for row, col in batch_pos:
                    w = Window(col, row, min(T, width - col), min(T, height - row))
                    (rs, cs), lw = _write_window(row, col, w.height, w.width)
                    arr = np.full((len(POLS), w.height, w.width), np.nan, dtype=np.float32)
                    ok = True
                    for pi, p in enumerate(POLS):
                        a = srcs[p].read(1, window=w).astype(np.float32)
                        a = np.where(a > 0, a, np.nan)
                        if np.isfinite(a).mean() < min_valid_frac:
                            ok = False
                            break
                        arr[pi] = a
                    if not ok:
                        n_dropped += 1
                        nan_block = np.full((lw.height, lw.width), np.nan, dtype=np.float32)
                        dst_gate.write(nan_block, 1, window=lw)
                        dst_unet.write(nan_block, 1, window=lw)
                        continue
                    bounds = srcs["HH"].window_bounds(w)
                    tiles.append(arr)
                    kept_pos.append((row, col))
                    x_m.append(float(bounds[0]))
                    y_m.append(float(bounds[3]))

                if tiles:
                    # pad ragged edge tiles (near the raster boundary) up to (4,T,T) so
                    # the pipeline always sees a uniform stack; written back cropped.
                    padded = np.full((len(tiles), len(POLS), T, T), np.nan, dtype=np.float32)
                    for i, t in enumerate(tiles):
                        padded[i, :, :t.shape[1], :t.shape[2]] = t
                    if decided is None:
                        out = pipe.run(padded, x_m=np.array(x_m), y_m=np.array(y_m))
                    else:
                        gp = np.array([decided.get(rc, (np.nan, False))[0] for rc in kept_pos],
                                      np.float32)
                        gf = np.array([decided.get(rc, (np.nan, False))[1] for rc in kept_pos])
                        out = pipe.run(padded, x_m=np.array(x_m), y_m=np.array(y_m),
                                       gate_prob=gp, gate_flag=gf)
                    n_scored += len(kept_pos)
                    n_flagged += int(out.gate_flag.sum())

                    for i, (row, col) in enumerate(kept_pos):
                        w = Window(col, row, min(T, width - col), min(T, height - row))
                        (rs, cs), lw = _write_window(row, col, w.height, w.width)
                        gate_block = np.full((lw.height, lw.width),
                                              out.gate_prob[i], dtype=np.float32)
                        dst_gate.write(gate_block, 1, window=lw)

                        if out.gate_flag[i]:
                            p = out.unet_prob[i, :w.height, :w.width][rs, cs].astype(np.float32)
                            dst_unet.write(p, 1, window=lw)
                        else:
                            nan_block = np.full((lw.height, lw.width), np.nan, dtype=np.float32)
                            dst_unet.write(nan_block, 1, window=lw)

                done = min(b0 + batch_size, len(positions))
                print(f"  {done}/{len(positions)} candidates  "
                      f"({n_scored} scored, {n_flagged} flagged, {n_dropped} dropped)",
                      end="\r")
    finally:
        for s in srcs.values():
            s.close()

    # Datasets are closed (temp tiled GeoTIFFs fully written); convert each to a COG,
    # embedding per-band stats via gdal_translate -stats (replaces the old in-place
    # dst.stats(approx=False) call).
    print()
    print("Converting to Cloud-Optimized GeoTIFFs...")
    finalize_cog(gate_temp, gate_path)
    finalize_cog(unet_temp, unet_path)

    print()
    print(f"Done: {n_scored} scored, {n_flagged} flagged, {n_dropped} dropped "
          f"(<{min_valid_frac} valid)")
    print(f"Wrote {gate_path}")
    print(f"Wrote {unet_path}")
    return gate_path, unet_path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--granule", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--max-tiles", type=int, default=None,
                   help="cap on candidate positions, taken as a PREFIX of the coarse "
                        "prescan order (not a random sample -- see run_granule.py for "
                        "that) so a capped run still writes a small, correctly-placed "
                        "patch of both GeoTIFFs for a quick correctness check. Omit for "
                        "the full granule -- see the module docstring for why that is "
                        "slow.")
    p.add_argument("--batch-size", type=int, default=16,
                   help="tiles per U-Net forward pass / write flush. Bounds memory use, "
                        "not accuracy -- raise it on a GPU machine.")
    p.add_argument("--gate-method", choices=["rf", "cnn"], default="rf")
    p.add_argument("--gate-thresh", type=float, default=0.65)
    p.add_argument("--crop-to-scanned", action="store_true",
                   help="Shrink the output to the bounding box of the positions actually "
                        "processed this run (still on the source grid) instead of the "
                        "full granule extent. Off by default.")
    p.add_argument("--edge-margin", type=int, default=0,
                   help="Rescore on an overlapping, (512 - 2*N)-pixel-stride grid and "
                        "keep only each tile's center region, removing the faint "
                        "dimmer-probability seam that independent non-overlapping tile "
                        "inference leaves along every tile boundary. Costs roughly "
                        "(512/(512-2*N))^2 times more U-Net forward passes. Not "
                        "combinable with --crop-to-scanned. 0 (off) by default.")
    p.add_argument("--bedmap-mask", nargs="?", const=DEFAULT_BEDMAP_MASK, default=None,
                   help="Path to a Bedmap3 grounded-ice mask GeoTIFF (class 1 = "
                        "grounded). Pass with no value to use the bundled default "
                        f"({DEFAULT_BEDMAP_MASK}); pass a path to use your own; omit "
                        "the flag entirely to disable grounded filtering. Required "
                        "together with --min-grounded.")
    p.add_argument("--min-grounded", type=float, default=None,
                   help="Drop candidate positions whose Bedmap3 grounded fraction is "
                        "below this, before any gate/U-Net scoring -- e.g. 0.7 keeps "
                        "only tiles that are at least 70%% grounded ice. Off by default. "
                        "Requires --bedmap-mask.")
    p.add_argument("--onnx", nargs="?", const=True, default=None, metavar="MODEL.onnx",
                   help="Run the U-Net with ONNX Runtime instead of PyTorch (CPU; ~1.4-2x faster, "
                        "no torch needed at inference). With no value, uses unet_seg.onnx next to "
                        "the default checkpoint; create it once with "
                        "`python -m crevasse.biomass.bio_unet_onnx export`.")
    p.add_argument("--onnx-threads", type=int, default=None,
                   help="CPU threads for --onnx (default: all cores).")
    p.add_argument("--gate-bundle", default=None, metavar="BUNDLE.joblib",
                   help="RF gate bundle to use instead of the shipped one, e.g. the "
                        "20-feature gate that passed the Brunt check: "
                        "data/biomass/gate/work/frozen/bio_gate_b2ae.joblib. RF only.")
    p.add_argument("--gate-rank", type=float, default=None, metavar="FRAC",
                   help="Flag the top FRAC of the granule's grounded tiles by gate score "
                        "instead of using --gate-thresh (e.g. 0.5). The gate is scored "
                        "on every tile first, then the U-Net runs on the flagged ones. "
                        "Requires --bedmap-mask --min-grounded; not combinable with "
                        "--max-tiles. Off by default.")
    args = p.parse_args(argv)
    if args.gate_bundle and args.gate_method != "rf":
        p.error("--gate-bundle replaces the RF bundle; use it with --gate-method rf")
    export_geotiffs(args.granule, args.out_dir, max_tiles=args.max_tiles,
                     edge_margin=args.edge_margin,
                     batch_size=args.batch_size, gate_method=args.gate_method,
                     gate_thresh=args.gate_thresh, crop_to_scanned=args.crop_to_scanned,
                     bedmap_mask=args.bedmap_mask, min_grounded=args.min_grounded,
                     onnx=args.onnx, onnx_threads=args.onnx_threads,
                     gate_bundle=args.gate_bundle, gate_rank=args.gate_rank)


if __name__ == "__main__":
    main()
