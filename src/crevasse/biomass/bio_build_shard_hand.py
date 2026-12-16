"""Add hand labels and per-pixel loss weights to an existing BIOMASS Frangi shard.

    python -m crevasse.biomass.bio_build_shard_hand \
        --base-shard data/biomass/gate/data/train_biomass_frangi_f4_2_1.npz \
        --region pine_island:POLY:RASTER_DIR:all \
        --region larsen:POLY:RASTER_DIR:negatives --neg-weight 3 \
        --holdout larsen:-117,60 \
        --out data/biomass/gate/data/train_biomass_hand_f4_2_1_w3.npz

Writes a NEW shard: every base array, plus `weights` (N, 512, 512) float16 and the
per-row bookkeeping `label_source`, `split_role`. Nothing is modified in place.

TARGETS AND WEIGHTS, per pixel
------------------------------
Inside a region's Validity Mask the hand label REPLACES the Frangi target, it isn't added
to it. Frangi carries no crevasse signal at Larsen, and its rock tail (about 2x the clean-
ice rate at >= 0.5) is itself the error being removed (reports/unet_checks_9_10.md).

  mode "all" (labels drawn on BIOMASS, e.g. Pine Island)
      outlined crevasse          target 1, weight 1
      no crevasse, in the mask   target 0, weight 1
      field, not outlined        weight 0   (crevassed ground nobody outlined)
  mode "negatives" (labels drawn on another sensor, e.g. Larsen from NISAR)
      no crevasse, in the mask   target 0, weight --neg-weight
      crevasse / field           weight 0   (the crevasses barely show on BIOMASS)
  outside every Validity Mask    Frangi target, weight 1   (the base shard, unchanged)

A hand label reaches ONLY the granule it was drawn on, matched on (granule, row, col).
NOT every repeat pass. On Pine Island's fast ice the repeat passes are shifted from DV6GT7
by a median 91 m (DJT7YH, 3 weeks later), 803 m (DMWB5O) and 1,138 m (DNZESH), measured
2026-12-14 by phase correlation on hand-crevassed tiles. A 30-100 m crevasse polygon
copied across that lands on the wrong pixels. Pixel targets need the labelled image itself.
(The gate's tile-level labels can still use ground, because a 2.56 km tile tolerates it.)
Tiles a region needs that the base shard lacks (Larsen isn't in it) are appended, read the
way bio_tile_cache.granule_chips writes them: 4-pol native-resolution dB, float16.

Rows whose ground sits in a `--holdout` block are tagged split_role="holdout", for
bookkeeping only. What keeps them out of train and val is the frozen split file
(bio_freeze_split.py), passed to the trainer as --split-file; the trainer ignores
split_role. Brunt is refused outright.
"""
import argparse
import glob
import os

import numpy as np
import rasterio
from rasterio.windows import Window

from crevasse.biomass.bio_hand_labels import load_labels, tile_labels, pixel_rasters
from crevasse.biomass.bio_train_gate import FORBIDDEN_GRANULE_IDS

T = 512
POLS = ("HH", "HV", "VH", "VV")
BLOCK_M = 8 * T * 5.0      # 20.48 km, the retrain split's block (reports/unet_retrain_plan.md)
BUFFER_M = 4 * T * 5.0     # 10.24 km


def parse_region(s):
    name, poly, gdir, mode = s.split(":")
    if mode not in ("all", "negatives"):
        raise SystemExit(f"--region mode must be 'all' or 'negatives', got {mode!r}")
    return dict(name=name, poly=poly, gdir=gdir, mode=mode)


def parse_holdout(s):
    name, xy = s.split(":")
    bx, by = (int(v) for v in xy.split(","))
    return name, bx, by


def hand_pixels(labels, raster, row, col, mode, neg_weight):
    """(target, weight, owned) for one tile. `owned` marks pixels the hand label decides:
    the Validity Mask, plus any outlined crevasse (pixel_rasters makes those positive even
    where they spill past the mask). Everything else keeps the base shard's Frangi."""
    from rasterio.features import rasterize
    from rasterio.windows import transform as wtf
    tgt, w = pixel_rasters(labels, raster, row, col)
    with rasterio.open(raster) as s:
        wt = wtf(Window(col, row, T, T), s.transform)

    def burn(g):
        return (rasterize([(g, 1)], out_shape=(T, T), transform=wt, fill=0,
                          dtype="uint8").astype(bool)
                if g is not None and not g.is_empty else np.zeros((T, T), bool))

    owned = burn(labels.valid) | burn(labels.crevasse)
    if mode == "negatives":
        neg = (w > 0) & (tgt == 0) & burn(labels.valid)
        tgt = np.zeros_like(tgt)
        w = np.where(neg, float(neg_weight), 0.0).astype(np.float32)
    return tgt.astype(np.float32), w.astype(np.float32), owned


def read_db(gdir, row, col):
    out = np.full((len(POLS), T, T), np.nan, np.float16)
    for k, p in enumerate(POLS):
        with rasterio.open(glob.glob(os.path.join(gdir, f"*_{p}_intensity.tif"))[0]) as s:
            a = s.read(1, window=Window(col, row, T, T)).astype(np.float32)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[k] = 10 * np.log10(np.where(a > 0, a, np.nan))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base-shard", required=True)
    ap.add_argument("--region", action="append", required=True,
                    help="NAME:POLY_GPKG:GRANULE_DIR:{all,negatives}, repeatable")
    ap.add_argument("--neg-weight", type=float, default=1.0,
                    help="loss weight on no-crevasse pixels in 'negatives' regions")
    ap.add_argument("--holdout", action="append", default=[],
                    help="NAME:BX,BY -- 20.48 km block index (floor(x/BLOCK), floor(y/BLOCK)) "
                         "whose rows are evaluation-only; rows within 10.24 km are dropped")
    ap.add_argument("--min-valid", type=float, default=0.99)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.abspath(a.out) == os.path.abspath(a.base_shard):
        raise SystemExit("--out must differ from --base-shard (never overwrite the base)")

    regions = [parse_region(s) for s in a.region]
    for r in regions:
        if any(f in r["gdir"] or f in r["poly"] for f in FORBIDDEN_GRANULE_IDS):
            raise SystemExit(f"refusing a held-out granule in --region: {r['gdir']}")
    holdouts = [parse_holdout(s) for s in a.holdout]

    base = np.load(a.base_shard, allow_pickle=True, mmap_mode="r")
    n0 = len(base["x_m"])
    gran = base["granule"].astype(str)
    pos = np.asarray(base["positions"]).astype(np.int64)
    # exact (granule, row, col) keys: a pixel label only applies to the image it was drawn on
    rows_by_key = {(g, int(r), int(c)): [i] for i, (g, (r, c)) in enumerate(zip(gran, pos))}

    # ---- per region: hand-labelled tiles, by ground ------------------------------------
    plan = []   # (region, label row) for every tile a hand label touches
    for r in regions:
        raster = glob.glob(os.path.join(r["gdir"], "*_HH_intensity.tif"))[0]
        gid = os.path.basename(raster).replace("_HH_intensity.tif", "")
        labels = load_labels(r["poly"])
        df = tile_labels(labels, raster, gid)
        df = df[df.valid_frac > 0]
        r.update(labels=labels, raster=raster, gid=gid)
        print(f"{r['name']}: {len(df)} tiles touch the Validity Mask "
              f"({df.label.value_counts().to_dict()}), mode={r['mode']}")
        for _, t in df.iterrows():
            plan.append((r, t))

    # ---- new rows for tiles the base doesn't have -------------------------------------
    new = []
    for r, t in plan:
        k = (r["gid"], int(t.row), int(t.col))
        if k in rows_by_key:
            continue
        img = read_db(r["gdir"], int(t.row), int(t.col))
        if np.isfinite(img).mean() < a.min_valid:
            continue
        new.append((r, t, img))
        rows_by_key[k] = [n0 + len(new) - 1]
    n = n0 + len(new)
    print(f"base rows {n0}; appending {len(new)} new rows -> {n}")

    # ---- write the arrays (memory-mapped, so the 15 GB images never sit in RAM) ---------
    tmp = a.out + ".parts"
    os.makedirs(tmp, exist_ok=True)

    def mm(name, shape, dtype):
        return np.lib.format.open_memmap(os.path.join(tmp, name + ".npy"), mode="w+",
                                         dtype=dtype, shape=shape)

    images = mm("images", (n, 4, T, T), np.float16)
    targets = mm("targets", (n, T, T), np.float16)
    weights = mm("weights", (n, T, T), np.float16)
    for i0 in range(0, n0, 128):
        i1 = min(i0 + 128, n0)
        images[i0:i1] = base["images"][i0:i1]
        targets[i0:i1] = base["targets"][i0:i1]
        weights[i0:i1] = 1.0
    for j, (r, t, img) in enumerate(new):
        images[n0 + j] = img
        targets[n0 + j] = 0.0
        weights[n0 + j] = 0.0       # nothing known outside the mask on a new tile

    source = np.array(["frangi"] * n0 + ["new"] * len(new), dtype=object)
    for r, t in plan:
        k = (r["gid"], int(t.row), int(t.col))
        tgt, w, owned = hand_pixels(r["labels"], r["raster"], int(t.row), int(t.col),
                                    r["mode"], a.neg_weight)
        for i in rows_by_key.get(k, []):
            ti = np.asarray(targets[i], np.float32)
            wi = np.asarray(weights[i], np.float32)
            ti[owned] = tgt[owned]
            wi[owned] = w[owned]
            targets[i] = ti
            weights[i] = wi
            source[i] = f"hand_{r['name']}"

    # ---- per-row metadata ---------------------------------------------------------------
    small = {}
    for key in ("positions", "x_m", "y_m", "coverage", "gate_prob", "orient_conc",
                "n_lines", "aoi_pos", "granule"):
        small[key] = base[key]
    add = dict(positions=[(int(t.row), int(t.col)) for _, t, _ in new],
               x_m=[float(t.x_m) for _, t, _ in new], y_m=[float(t.y_m) for _, t, _ in new],
               granule=[r["gid"] for r, _, _ in new])
    small["positions"] = np.concatenate([small["positions"], np.array(add["positions"], np.int64).reshape(-1, 2)])
    small["x_m"] = np.concatenate([small["x_m"], np.array(add["x_m"])])
    small["y_m"] = np.concatenate([small["y_m"], np.array(add["y_m"])])
    small["granule"] = np.concatenate([small["granule"].astype(str), np.array(add["granule"], str)])
    for key, fill in (("coverage", 0.0), ("gate_prob", np.nan), ("orient_conc", np.nan),
                      ("n_lines", 0), ("aoi_pos", np.nan)):
        small[key] = np.concatenate([small[key], np.full(len(new), fill, small[key].dtype)])

    role = np.full(n, "split", dtype=object)
    for name, bx, by in holdouts:
        x, y = small["x_m"], small["y_m"]
        inb = (np.floor(x / BLOCK_M) == bx) & (np.floor(y / BLOCK_M) == by)
        x0, x1 = bx * BLOCK_M - BUFFER_M, (bx + 1) * BLOCK_M + BUFFER_M
        y0, y1 = by * BLOCK_M - BUFFER_M, (by + 1) * BLOCK_M + BUFFER_M
        near = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
        role[near & (role == "split")] = "holdout_buffer"
        role[inb] = f"holdout_{name}"
        print(f"holdout {name} ({bx},{by}): {int(inb.sum())} rows, buffer {int((near & ~inb).sum())}")
    if any(any(f in g for f in FORBIDDEN_GRANULE_IDS) for g in small["granule"]):
        raise SystemExit("a held-out granule reached the shard")

    images.flush(); targets.flush(); weights.flush()
    del images, targets, weights
    meta = {k: base[k] for k in base.files if k not in small and k not in
            ("images", "targets", "targets_raw")}
    for k, v in {**small, "label_source": source.astype(str), "split_role": role.astype(str),
                 "neg_weight": np.float32(a.neg_weight),
                 "hand_regions": np.array([f"{r['name']}:{r['mode']}" for r in regions])}.items():
        np.save(os.path.join(tmp, k + ".npy"), v)
    for k, v in meta.items():
        np.save(os.path.join(tmp, k + ".npy"), v)

    # store-only zip, so the trainer can memory-map members exactly like the base shard
    import zipfile
    with zipfile.ZipFile(a.out, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for f in sorted(os.listdir(tmp)):
            zf.write(os.path.join(tmp, f), arcname=f)
    for f in os.listdir(tmp):
        os.remove(os.path.join(tmp, f))
    os.rmdir(tmp)
    print(f"wrote {a.out}: {n} rows; label_source "
          + str(dict(zip(*np.unique(source.astype(str), return_counts=True))))
          + "; split_role " + str(dict(zip(*np.unique(role.astype(str), return_counts=True)))))


if __name__ == "__main__":
    main()
