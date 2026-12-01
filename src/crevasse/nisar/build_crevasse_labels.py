"""
Build crevasse pseudo-labels for U-Net training.

Consolidates the earlier build_crevasse_map_* variants into one script:
choose the speckle filter (Lee family or PPB family) via a CLI flag. Labels
are always a dilated multiscale ridge mask (see edge_crevasse_v2.py) —
natural curved shapes, not fitted straight lines. An earlier Hough-line-based
"lines" label format existed but was removed: real crevasses are curved, and
Canny+Hough's angle discretization was found to hallucinate a false dominant
45-degree "crevasse" signal on pure speckle tiles with no real texture.
"""
import argparse
import re
import numpy as np
from pathlib import Path
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
from functools import partial

from crevasse.common.tile_utils_v2 import TileGenerator, print_raster_info
from crevasse.nisar.find_data_swath import find_data_bounds, get_valid_tile_positions
from crevasse.biomass.multiscale_labels import scale_results, scale_responses
from crevasse.nisar.soft_labels import (soft_target, multiscale_soft_target, coverage,
                                        RECT_T, SCALE_FACTORS)
from crevasse.nisar.label_io import save_labels

# Ported verbatim from the pre-merge research tree (biomass/code/build_crevasse_labels.py);
# only imports and the default gate path changed. The ridge detector it drives
# (multiscale_labels / edge_crevasse_v2 / edge_crevasse_ppb) is the SAME code BIOMASS's
# bio_build_shard_frangi.py uses, which is why it lives under crevasse.biomass.
DEFAULT_GATE_MODEL = (Path(__file__).resolve().parents[3] / "models" / "nisar" / "gate"
                      / "gate_5m_freqA_2gran.joblib")


# Per-worker cache: loading the 400-tree joblib bundle once per process, not per
# tile. Workers are separate processes, so each populates its own copy on first use.
_GATE_CACHE = {}


def _gate_bundle(model_path: str):
    bundle = _GATE_CACHE.get(model_path)
    if bundle is None:
        import joblib
        bundle = joblib.load(model_path)
        _GATE_CACHE[model_path] = bundle
    return bundle


def gate_score(tile: np.ndarray, model_path: str):
    """RF binary-gate P(crevasse) for a raw amplitude tile using the exact frozen
    gate feature pipeline (train_gate_classifier). Returns None if the tile has too
    little valid data or can't be normalized (treated as a skip upstream)."""
    from crevasse.nisar import train_gate_classifier as T

    amp = tile.astype(np.float32)
    m = amp > 0
    if m.mean() < 0.5:
        return None
    amp = amp.copy()
    amp[~m] = np.nan

    out = T.featurize(amp)
    if out is None:
        return None
    hand, ff = out

    bundle = _gate_bundle(model_path)
    hand_keys = bundle["feature_names"][:-(T.D * T.D)]
    X = np.array([[hand[k] for k in hand_keys] + list(ff)])
    return float(bundle["model"].predict_proba(X)[0, 1])


def validate_tile_has_data(position, raster_path, tile_size, min_valid_fraction):
    """Check if a tile has sufficient valid data."""
    row, col = position
    try:
        tile_gen = TileGenerator(raster_path, tile_size=tile_size)
        tile, _ = tile_gen.read_tile(row, col)
        if tile_gen.tile_has_data(tile, min_valid_fraction):
            return position
        return None
    except Exception:
        return None


def process_tile(position, raster_path, tile_size, speckle_filter,
                  dilation_iterations, detector_params,
                  gate_model_path=None, gate_thresh=0.65, soft_t=None,
                  ridge_factors=(4,), orient_rect=True):
    """
    Process a single tile and return its ridge-mask label, or None if the tile
    is gated out (RF binary gate below threshold) or no crevasse candidates were
    detected.

    `ridge_factors[0]` is the PRIMARY scale: n_lines, edges_enhanced, orient_conc,
    ridge_stats and the two coverages all come from it, so every gating decision and
    every reported statistic stays on the scale they were calibrated on. The extra
    factors only feed the soft target.
    """
    row, col = position

    try:
        tile_gen = TileGenerator(raster_path, tile_size=tile_size)
        tile, _ = tile_gen.read_tile(row, col)

        # Stage-3 RF binary gate: only tiles that pass P(crevasse) >= thresh reach
        # the expensive Frangi label generation. Complements the detector's own
        # orientation gate (RF uses GLCM/FFT texture; orient_conc catches the
        # isotropic speckle that leaks through the RF).
        gate_prob = None
        if gate_model_path is not None:
            gate_prob = gate_score(tile, gate_model_path)
            if gate_prob is None or gate_prob < gate_thresh:
                return None

        primary = ridge_factors[0]
        # Primary scale first, so a tile the primary rejects never pays for the others.
        result = scale_results(tile, [primary], speckle_filter, detector_params)[primary]

        if result["n_lines"] == 0:
            return None

        resps = {primary: result["ridge_response"]}
        if len(ridge_factors) > 1:
            resps.update(scale_responses(tile, ridge_factors[1:], speckle_filter,
                                         detector_params))

        from scipy.ndimage import binary_dilation

        binary_mask = binary_dilation(
            result["edges_enhanced"], iterations=dilation_iterations
        ).astype(np.float32)

        # `edge_mask` is the key the U-Net dataset reads, so the chosen target goes
        # there and the other form is kept alongside for comparison. The soft target
        # replaced the binary one on 2026-09-09 because the binary mask was a per-tile
        # coverage quota -- see soft_labels.py for the evidence and the controls.
        # 2026-09-10: --no-orient-rect drops rect(orient_agree, t) and averages soft()
        # over the scales instead. rect's t was fitted to f4, where ridge_response is a
        # bilinear upsample of a 128-grid so orientations agree trivially; it zeroes
        # almost all of f1. See soft_labels.multiscale_soft_target.
        if soft_t is None:
            edge_mask, alt = binary_mask, None
        elif not orient_rect:
            edge_mask = multiscale_soft_target(resps).astype(np.float32)
            alt = binary_mask
        else:
            edge_mask = soft_target(result["ridge_response"], soft_t).astype(np.float32)
            alt = binary_mask

        compact_result = {
            "row": row,
            "col": col,
            "tile_size": tile_size,
            "n_lines": result["n_lines"],
            "texture_coverage": result["texture_coverage"],
            "ridge_coverage": result["ridge_coverage"],
            "ridge_stats": result["ridge_stats"],
            "edge_mask": edge_mask,
            # Density at >0.2, the level every soft-label figure in this project quotes,
            # so --min-coverage is comparable to them. For a binary mask this is the
            # ordinary area fraction.
            "edge_coverage": coverage(edge_mask),
            "binary_mask": alt,
            "soft_rect_t": soft_t if orient_rect else None,
            "ridge_factors": tuple(ridge_factors),
            "orient_rect": orient_rect,
            "orient_conc": float(result["orient_conc"]),
            "gate_prob": gate_prob,
        }

        return compact_result

    except Exception as e:
        print(f"\nError processing tile (r{row}, c{col}): {e}")
        return None


def process_parallel(raster_path: str,
                      speckle_filter: str,
                      detector_params: dict,
                      tile_size: int = 1024,
                      dilation_iterations: int = 1,
                      max_tiles: int = None,
                      tile_offset: int = 0,
                      min_valid_fraction: float = 0.3,
                      save_dir: str = None,
                      num_workers: int = None,
                      gate_model_path: str = None,
                      gate_thresh: float = 0.65,
                      soft_t: float = None,
                      ridge_factors=(4,),
                      orient_rect: bool = True):
    """Find the data swath, validate tiles, and process them in parallel."""
    if num_workers is None:
        num_workers = max(1, cpu_count() - 1)

    print(f"\nUsing {num_workers} parallel workers")
    print(f"Speckle filter: {speckle_filter}")

    print("\nFinding data swath bounds...")
    bounds, _ = find_data_bounds(raster_path, downsample=100)

    if bounds is None:
        print("No data found!")
        return []

    all_positions = get_valid_tile_positions(bounds, tile_size)
    print(f"Data swath requires {len(all_positions)} tiles")

    print("Checking tiles for valid data...")
    validate_func = partial(
        validate_tile_has_data,
        raster_path=raster_path,
        tile_size=tile_size,
        min_valid_fraction=min_valid_fraction
    )

    with Pool(num_workers) as pool:
        valid_positions = list(tqdm(
            pool.imap(validate_func, all_positions),
            total=len(all_positions),
            desc="Validating"
        ))

    valid_positions = [pos for pos in valid_positions if pos is not None]

    if tile_offset:
        valid_positions = valid_positions[tile_offset:]
    if max_tiles:
        valid_positions = valid_positions[:max_tiles]

    print(f"Found {len(valid_positions)} tiles with sufficient data")
    print("Processing tiles...\n")

    process_func = partial(
        process_tile,
        raster_path=raster_path,
        tile_size=tile_size,
        speckle_filter=speckle_filter,
        dilation_iterations=dilation_iterations,
        detector_params=detector_params,
        gate_model_path=gate_model_path,
        gate_thresh=gate_thresh,
        soft_t=soft_t,
        ridge_factors=ridge_factors,
        orient_rect=orient_rect
    )

    with Pool(num_workers) as pool:
        results = list(tqdm(
            pool.imap(process_func, valid_positions),
            total=len(valid_positions),
            desc="Processing"
        ))

    all_results = [r for r in results if r is not None]

    print(f"\nKept {len(all_results)} tiles with crevasses")

    if save_dir and not all_results:
        print("\nNo tiles kept, so no label file was written. If this is a large "
              f"primary factor (got f{ridge_factors[0]}), note ridge_sigmas are on the "
              "DOWNSCALED grid: on a 512 px tile f8 leaves a 64 px image and finds no "
              "ridge components. Put a smaller factor first (e.g. 4,8).")
        return all_results

    if save_dir:
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        # The scale set and the target rule BOTH go in the name: two label definitions
        # that differ only in the rule must not be able to collide on one filename.
        factor = "".join(str(f) for f in ridge_factors)
        pct = detector_params.get("ridge_percentile", 90.0)
        og = detector_params.get("orient_gate_thresh")
        og_tag = f"_og{int(round(og*100)):02d}" if og else ""
        gate_tag = f"_g{int(round(gate_thresh*100)):02d}" if gate_model_path else ""
        if soft_t is None:
            soft_tag = "_bin"
        elif not orient_rect:
            soft_tag = "_meansoft"
        else:
            soft_tag = f"_soft{int(round(soft_t*100)):02d}"
        # The granule ID MUST be in the name: without it a second granule silently
        # overwrites the first, which is exactly what happened on 2026-09-09.
        gm = re.search(r"GSLC_(\d{3}_\d{3})_", Path(raster_path).name)
        gran_tag = f"_{gm.group(1)}" if gm else f"_{Path(raster_path).stem[:16]}"
        results_file = (save_path / f"crevasse_labels{gran_tag}_{speckle_filter}_ridge_"
                        f"tile{tile_size}_f{factor}_pct{int(pct)}{og_tag}{gate_tag}"
                        f"{soft_tag}.npz")
        save_labels(results_file, all_results)
        print(f"Saved labels to: {results_file}")

    return all_results


def print_summary(results: list):
    """Print summary statistics."""
    print("\n" + "=" * 80)
    print("CREVASSE LABEL GENERATION SUMMARY")
    print("=" * 80)

    if len(results) == 0:
        print("No results.")
        return

    tile_size = results[0].get("tile_size", "unknown")
    total_tiles = len(results)
    print(f"\nTile size: {tile_size}x{tile_size}")
    print(f"Tiles with crevasses: {total_tiles}")

    avg_coverage = np.mean([r["edge_coverage"] for r in results]) * 100
    avg_components = np.mean([r["n_lines"] for r in results])
    avg_response = np.mean([r["ridge_stats"]["mean_response"] for r in results])
    print(f"Average edge coverage: {avg_coverage:.2f}%")
    print(f"Average ridge components per tile: {avg_components:.1f}")
    print(f"Average mean ridge response: {avg_response:.3f}")

    top_tiles = sorted(results, key=lambda r: r["edge_coverage"], reverse=True)[:5]
    print("\nTop 5 tiles by edge coverage:")
    for i, tile in enumerate(top_tiles, 1):
        print(f"  {i}. Tile (r{tile['row']}, c{tile['col']}): {tile['edge_coverage']*100:.2f}%"
              f", {tile['n_lines']} components")

    print("\n" + "=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description="Generate crevasse pseudo-labels (multiscale ridge masks) for U-Net training"
    )
    parser.add_argument("--raster", type=str, required=True)
    parser.add_argument("--tile-size", type=int, default=512,
                         help="Tile size; 512 matches the binary-classifier gate")
    parser.add_argument("--max-tiles", type=int, default=None)
    parser.add_argument("--tile-offset", type=int, default=0,
                         help="Skip this many valid tiles (scan order) before applying "
                              "--max-tiles. For smoke tests: the first tiles in scan order are "
                              "empty ground and keep nothing, so a small --max-tiles alone "
                              "writes no label file.")
    parser.add_argument("--output-dir", type=str, default="data/crevasse_labels")
    parser.add_argument("--speckle-filter", type=str, default="ppb_fast",
                         choices=["lee", "enhanced_lee", "none", "ppb", "ppb_fast", "ppb_adaptive"])
    parser.add_argument("--dilation-iterations", type=int, default=1,
                         help="Ridge mask dilation")
    parser.add_argument("--min-ridge-size", type=float, default=200.0,
                         help="Minimum ridge connected-component area in pixels")
    parser.add_argument("--min-eccentricity", type=float, default=0.85,
                         help="Minimum eccentricity (elongation) to keep a ridge component")
    parser.add_argument("--highpass-size", type=int, default=31)
    parser.add_argument("--ridge-percentile", type=float, default=70.0,
                         help="Percentile of nonzero Frangi response used as the "
                              "per-tile ridge threshold (P1.2 @512: ~65-70 for "
                              "recall, 90 for near-zero false positives)")
    parser.add_argument("--ridge-downscale-factor", type=int, default=4,
                         help="Block-average the tile by this factor before Frangi "
                              "(P1.2 @512: 4 is the sweet spot; 8 was 1024-specific "
                              "and over-shrinks a 512 tile)")
    parser.add_argument("--ridge-factors", type=str, default=None,
                         help="Comma-separated downscale factors to run Frangi at, e.g. "
                              "'4,2,1' (any integers >= 1; the repo default set is "
                              f"{','.join(map(str, SCALE_FACTORS))}). ridge_sigmas are on the DOWNSCALED grid, so the "
                              "factor slides the ridge-WIDTH band: at 5 m pixels f4 = "
                              "40-200 m, f2 = 20-100 m, f1 = 10-50 m. The FIRST factor is "
                              "primary -- n_lines, orient_conc, the binary mask and the "
                              "gating all come from it. More than one factor requires "
                              "--no-orient-rect. Default: --ridge-downscale-factor alone.")
    parser.add_argument("--no-orient-rect", action="store_true",
                         help="Drop the rect(orient_agree, t) factor and emit the MEAN of "
                              "soft(resp) over --ridge-factors instead. t=0.7 was fitted "
                              "to f4, where ridge_response is a bilinear upsample of a "
                              "128-grid so orientations agree trivially; it zeroes all but "
                              "0.30%% of f1. Accepted cost: ~12x the labelled area on "
                              "near-empty ground. See soft_labels.py.")
    parser.add_argument("--orient-gate", type=float, default=0.12,
                         help="Tile-level directionality gate: empty the label when "
                              "orientation concentration < this (crevasses are aligned, "
                              "speckle is isotropic). On RF-gate survivors: 0.10->prec "
                              "0.955, 0.12->0.969, 0.15->0.991 (recall trades down). "
                              "Set <=0 to disable. Default 0.12.")
    parser.add_argument("--soft-rect-t", type=float, default=RECT_T,
                         help="Emit the SOFT target soft_B x rect(orient_agree, t) as "
                              "the label instead of the dilated binary mask. t is the "
                              "rectification point; see soft_labels.py. At t=0.7 the "
                              "calibration positive matches the old binary label's "
                              "density (23.74%% vs 23.72%%) while the calibration "
                              "negative falls from 11.61%% to 0.53%%. Set <0 to emit "
                              "the old binary mask instead. Default 0.7.")
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--gate-model", type=str,
                         default=str(DEFAULT_GATE_MODEL),
                         help="Frozen RF binary-gate joblib bundle. Only tiles with "
                              "P(crevasse) >= --gate-thresh reach Frangi label-gen.")
    parser.add_argument("--gate-thresh", type=float, default=0.65,
                         help="RF gate keep-threshold. Set <=0 to disable the gate "
                              "and run Frangi on all valid tiles (old behavior). "
                              "Default 0.65 (72.8%% recall / 90.5%% neg-discard OOF).")
    parser.add_argument("--no-gate", action="store_true",
                         help="Disable the RF binary gate (equivalent to --gate-thresh 0).")

    args = parser.parse_args()

    gate_enabled = (not args.no_gate) and args.gate_thresh > 0
    if gate_enabled and not Path(args.gate_model).exists():
        parser.error(f"gate model not found: {args.gate_model} "
                     f"(pass --no-gate to skip the RF gate)")
    if gate_enabled and args.tile_size != 512:
        parser.error("the RF gate is 512-tile-specific (corner-window FFT features); "
                     f"got --tile-size {args.tile_size}. Use 512 or pass --no-gate.")
    gate_model_path = args.gate_model if gate_enabled else None

    if args.ridge_factors is None:
        ridge_factors = (args.ridge_downscale_factor,)
    else:
        ridge_factors = tuple(int(x) for x in args.ridge_factors.split(",") if x.strip())
    if not ridge_factors:
        parser.error("--ridge-factors is empty")
    if len(ridge_factors) > 1 and not args.no_orient_rect:
        # rect's t is fitted to f4's upsampling smoothness; applying it per scale needs a
        # per-scale t that has not been calibrated. Refusing is better than pretending.
        parser.error("more than one --ridge-factors requires --no-orient-rect (RECT_T is "
                     "calibrated to f4 only; see soft_labels.py)")
    if args.no_orient_rect and args.soft_rect_t < 0:
        parser.error("--no-orient-rect only applies to the soft target; --soft-rect-t <0 "
                     "asks for the old binary mask")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("CREVASSE LABEL GENERATION")
    print("=" * 80)
    print(f"\nRaster: {Path(args.raster).name}")
    print(f"Tile size: {args.tile_size}x{args.tile_size}")
    print(f"Speckle filter: {args.speckle_filter}")
    print(f"Ridge: downscale x{','.join(str(f) for f in ridge_factors)}, "
          f"percentile {args.ridge_percentile}")
    print(f"Target: "
          + (f"mean soft over f{ridge_factors}, no orientation factor"
             if args.no_orient_rect and args.soft_rect_t >= 0
             else (f"soft x rect(orient_agree, {args.soft_rect_t})"
                   if args.soft_rect_t >= 0 else "binary dilated mask")))
    print(f"Orientation gate: "
          f"{args.orient_gate if args.orient_gate > 0 else 'off'}")
    print(f"RF binary gate: "
          f"{f'P>={args.gate_thresh} ({Path(gate_model_path).name})' if gate_enabled else 'off'}")
    print(f"Workers: {args.num_workers if args.num_workers else 'auto'}")
    print(f"Output: {args.output_dir}\n")

    print_raster_info(args.raster)
    print("\n" + "=" * 80 + "\n")

    detector_params = {
        "speckle_window": 9,
        "highpass_size": args.highpass_size,
        "min_texture_cov": 0.25,
        "min_ridge_size": args.min_ridge_size,
        "min_eccentricity": args.min_eccentricity,
        "ridge_percentile": args.ridge_percentile,
        # ridge_downscale_factor is deliberately absent: it is set per factor in
        # multiscale_labels.scale_results, which rejects it here.
        "orient_gate_thresh": args.orient_gate if args.orient_gate > 0 else None,
    }

    results = process_parallel(
        raster_path=args.raster,
        speckle_filter=args.speckle_filter,
        detector_params=detector_params,
        tile_size=args.tile_size,
        dilation_iterations=args.dilation_iterations,
        max_tiles=args.max_tiles,
        tile_offset=args.tile_offset,
        min_valid_fraction=0.3,
        save_dir=args.output_dir,
        num_workers=args.num_workers,
        gate_model_path=gate_model_path,
        gate_thresh=args.gate_thresh,
        soft_t=args.soft_rect_t if args.soft_rect_t >= 0 else None,
        ridge_factors=ridge_factors,
        orient_rect=not args.no_orient_rect
    )

    print_summary(results)

    print(f"\nLabels saved to: {output_dir}")


if __name__ == "__main__":
    main()
