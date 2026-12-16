"""Freeze one U-Net train/val split + normalisation on the BASE shard, for every run.

    python -m crevasse.biomass.bio_freeze_split \
        --base-shard data/biomass/gate/data/train_biomass_frangi_f4_2_1.npz \
        --holdout pine_island:-77,-10 --holdout larsen:-117,60 \
        --out data/biomass/gate/data/split_8x4_s42.npz

`buffered_split(8, 4, 0.2, seed=42)` on the base shard's own rows, then:
  - every row in a hold-out block, and within its buffer (default 10.24 km, per hold-out),
    is removed from train AND val
    (they're only used by the separate hand-label evaluation, never for selection);
  - mu/sd are fit on the remaining train rows.

Rows appended later (Larsen, by bio_build_shard_hand.py) come AFTER the base rows. They're
added to train here if they're outside every hold-out, and listed under `holdout_rows` if
inside, so the base rows' split never moves when a shard grows. A shard is accepted by the
trainer only if its first rows match the stored coordinates exactly.
"""
import argparse

import numpy as np

from crevasse.biomass.bio_sar_dataset import buffered_split, fit_normalization, POLS

T = 512
BLOCK_M = 8 * T * 5.0


def holdout_mask(x, y, holdouts):
    """(in_block, near_block) bool arrays over rows, for a list of (bx, by[, buffer_tiles])
    20.48 km blocks. buffer_tiles defaults to 4 (10.24 km)."""
    inb = np.zeros(len(x), bool)
    near = np.zeros(len(x), bool)
    for h in holdouts:
        bx, by = h[0], h[1]
        buf = (h[2] if len(h) > 2 else 4) * T * 5.0
        inb |= (np.floor(x / BLOCK_M) == bx) & (np.floor(y / BLOCK_M) == by)
        near |= ((x >= bx * BLOCK_M - buf) & (x <= (bx + 1) * BLOCK_M + buf)
                 & (y >= by * BLOCK_M - buf) & (y <= (by + 1) * BLOCK_M + buf))
    return inb, near


def freeze(base_shard, holdouts, extra_xy=None, seed=42):
    z = np.load(base_shard, allow_pickle=True, mmap_mode="r")
    x, y = np.asarray(z["x_m"]), np.asarray(z["y_m"])
    tr, va = buffered_split(x, y, 0.2, 8, 4, T, seed=seed)
    inb, near = holdout_mask(x, y, holdouts)
    tr = np.setdiff1d(tr, np.flatnonzero(near))
    va = np.setdiff1d(va, np.flatnonzero(near))
    held = np.flatnonzero(inb)
    mu, sd = fit_normalization(z["images"], np.sort(tr), list(range(len(POLS))))
    out = dict(x_m=x, y_m=y, train_idx=tr, val_idx=va, holdout_rows=held,
               mu=np.float64(mu), sd=np.float64(sd), holdouts=np.array(holdouts),
               block_tiles=8, buffer_tiles=4, seed=seed)
    if extra_xy is not None:
        ex, ey = extra_xy
        einb, enear = holdout_mask(ex, ey, holdouts)
        n0 = len(x)
        out["train_idx"] = np.concatenate([tr, n0 + np.flatnonzero(~enear)])
        out["holdout_rows"] = np.concatenate([held, n0 + np.flatnonzero(einb)])
        out["x_m"], out["y_m"] = np.r_[x, ex], np.r_[y, ey]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base-shard", required=True)
    ap.add_argument("--holdout", action="append", default=[],
                    help="NAME:BX,BY[:BUFFER_TILES] (buffer default 4 tiles = 10.24 km)")
    ap.add_argument("--extend-with", default=None,
                    help="a shard built ON TOP of --base-shard (bio_build_shard_hand.py); its "
                         "appended rows are assigned without moving the base rows")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    # NAME:BX,BY or NAME:BX,BY:BUFFER_TILES
    hs = [tuple(int(v) for v in s.split(":")[1].split(",")) + tuple(int(v) for v in s.split(":")[2:])
          for s in a.holdout]
    extra = None
    if a.extend_with:
        e = np.load(a.extend_with, allow_pickle=True, mmap_mode="r")
        n0 = len(np.load(a.base_shard, allow_pickle=True, mmap_mode="r")["x_m"])
        extra = (np.asarray(e["x_m"])[n0:], np.asarray(e["y_m"])[n0:])
    s = freeze(a.base_shard, hs, extra, a.seed)
    np.savez(a.out, **s)
    print(f"wrote {a.out}: train {len(s['train_idx'])}, val {len(s['val_idx'])}, "
          f"holdout rows {len(s['holdout_rows'])}, mu {float(s['mu']):.4f} sd {float(s['sd']):.4f}")


if __name__ == "__main__":
    main()
