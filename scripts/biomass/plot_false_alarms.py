"""Render the val tiles where the Frangi target is empty but the U-Net predicts crevasse.

Per tile: HV image, Frangi target, U-Net prediction, AlphaEarth label (the independent check),
and a TP/FP/FN overlay against the Frangi target. Tiles are sorted by predicted coverage.

Needs the shard, the checkpoint stem and the AOI mosaic VRT (all on the cluster):

    python scripts/biomass/plot_false_alarms.py \
        --shard $OUTPUT_DIR/data/train_biomass_frangi_f4_2_1.npz \
        --checkpoint $OUTPUT_DIR/models/bio_unet_split8/unet_best \
        --aoi $OUTPUT_DIR/data/aoi_mosaic.vrt \
        --out $OUTPUT_DIR/models/bio_unet_split8/false_alarms

Defaults match the evaluation: pred thresh 0.5, target thresh 0.2, the checkpoint's own split.
--min-cov 0.05 keeps tiles whose predicted coverage is above 5% (18 of 959 on split8).
--aoi-max / --aoi-min select by AlphaEarth aoi_pos, e.g. `--aoi-max 0.05` = AlphaEarth sees nothing.
"""
import argparse
import os

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import rasterio
from rasterio.windows import from_bounds

from crevasse.common.unet_model import UNet
from crevasse.common.ckpt_io import load_checkpoint
from crevasse.biomass.bio_sar_dataset import buffered_split, channel_indices, load_shard


def predict(model, img_db, ch_idx, mu, sd, device):
    x = (img_db[ch_idx].astype(np.float32) - mu) / sd
    x = torch.from_numpy(np.nan_to_num(x, nan=0.0))[None].to(device)
    with torch.no_grad():
        out = model(x)
        out = out[0] if isinstance(out, tuple) else out
        return torch.sigmoid(out)[0, 0].cpu().numpy()


def aoi_window(aoi, x0, y0, size, px=5.0):
    w = from_bounds(x0, y0 - size * px, x0 + size * px, y0, aoi.transform)
    return aoi.read(1, window=w, boundless=True, fill_value=255,
                    out_shape=(size, size), resampling=rasterio.enums.Resampling.nearest)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shard", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--aoi", required=True, help="AOI mosaic VRT (labels: 1 crevasse, 0 none)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--subset", default="val", choices=["val", "train", "all"])
    ap.add_argument("--min-cov", type=float, default=0.05, help="min predicted coverage (fraction)")
    ap.add_argument("--aoi-min", type=float, default=None)
    ap.add_argument("--aoi-max", type=float, default=None)
    ap.add_argument("--pred-thresh", type=float, default=0.5)
    ap.add_argument("--target-thresh", type=float, default=0.2)
    ap.add_argument("--per-page", type=int, default=4)
    ap.add_argument("--max-tiles", type=int, default=60)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = load_checkpoint(a.checkpoint)
    targs = ckpt.get("args", {})
    channels = ckpt.get("channels") or list(targs.get("channels", "HH,HV,VH,VV"))
    mu, sd = ckpt["mu"], ckpt["sd"]
    d = load_shard(a.shard)
    ch_idx = channel_indices(d["pols"], channels)
    hv = d["pols"].index("HV")

    tr, va = buffered_split(d["x_m"], d["y_m"], float(targs.get("val_frac", 0.2)),
                            int(targs.get("block_tiles", 32)), int(targs.get("buffer_tiles", 16)),
                            d["tile_size"], seed=int(targs.get("split_seed", 42)))
    sel = {"val": va, "train": tr, "all": np.arange(len(d["images"]))}[a.subset]

    model = UNet(n_channels=len(channels), n_classes=1, base_channels=int(targs.get("base_channels", 64)),
                 aux_decoder=bool(ckpt.get("aux_decoder", False))).to(device)
    model.load_state_dict(ckpt["model_state_dict"]); model.eval()

    T = d["tile_size"]
    # pass 1: cheap selection (empty Frangi target + enough predicted coverage), then render only those
    cand = []
    for i in sel:
        if (d["targets"][i].astype(np.float32) > a.target_thresh).any():
            continue
        p = predict(model, d["images"][i], ch_idx, mu, sd, device)
        cov = float((p > a.pred_thresh).mean())
        apos = float(d["aoi_pos"][i])
        if cov < a.min_cov:
            continue
        if a.aoi_min is not None and apos < a.aoi_min:
            continue
        if a.aoi_max is not None and apos > a.aoi_max:
            continue
        cand.append((cov, int(i), p))
    cand.sort(key=lambda t: -t[0])
    cand = cand[:a.max_tiles]
    print(f"{len(cand)} empty-target tiles with predicted coverage >= {a.min_cov:.0%}"
          f"{'' if a.aoi_min is None else f', aoi_pos>={a.aoi_min}'}{'' if a.aoi_max is None else f', aoi_pos<={a.aoi_max}'}")
    os.makedirs(a.out, exist_ok=True)

    aoi = rasterio.open(a.aoi)
    for pg in range(0, len(cand), a.per_page):
        chunk = cand[pg:pg + a.per_page]
        fig, ax = plt.subplots(len(chunk), 5, figsize=(19, 3.9 * len(chunk)), squeeze=False)
        for r, (cov, i, p) in enumerate(chunk):
            v = d["images"][i][hv].astype(np.float32)
            lo, hi = np.nanpercentile(v, [2, 98])
            t = d["targets"][i].astype(np.float32); pb = p > a.pred_thresh; tb = t > a.target_thresh
            lab = aoi_window(aoi, float(d["x_m"][i]), float(d["y_m"][i]), T)
            ov = np.zeros((T, T, 3)); ov[..., 0] = pb & ~tb; ov[..., 1] = pb & tb; ov[..., 2] = ~pb & tb
            row, col = d["positions"][i]
            ax[r, 0].imshow(v, cmap="gray", vmin=lo, vmax=hi)
            ax[r, 0].set_title(f"HV   shard tile {i}   (row {row}, col {col})\n{d['granule'][i]}"[:95], fontsize=8)
            ax[r, 1].imshow(t, vmin=0, vmax=1); ax[r, 1].set_title("Frangi target (empty)", fontsize=10)
            ax[r, 2].imshow(p, vmin=0, vmax=1); ax[r, 2].set_title(f"U-Net prediction   coverage {cov*100:.1f}%", fontsize=10)
            ax[r, 3].imshow(np.where(lab == 255, 0.5, lab), vmin=0, vmax=1, cmap="gray")
            ax[r, 3].set_title(f"AlphaEarth label   aoi_pos {float(d['aoi_pos'][i]):.2f}\n(white = crevasse, grey = outside the export box)", fontsize=9)
            ax[r, 4].imshow(ov); ax[r, 4].set_title("U-Net vs Frangi: red = FP", fontsize=10)
            for x in ax[r]: x.axis("off")
        fig.suptitle(f"False alarms vs Frangi, sorted by predicted coverage  (page {pg // a.per_page + 1})", fontsize=13)
        plt.tight_layout()
        f = os.path.join(a.out, f"false_alarms_{pg // a.per_page + 1:02d}.png")
        plt.savefig(f, dpi=70); plt.close(); print("wrote", f)


if __name__ == "__main__":
    main()
