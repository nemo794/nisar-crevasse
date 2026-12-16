"""bio_build_shard_hand + bio_freeze_split + the trainer's frozen-split loading, on a tiny
synthetic base shard and granule. No model, no real data."""
import subprocess
import sys

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine
from shapely.geometry import box

from crevasse.biomass.bio_sar_dataset import load_split
from crevasse.biomass.bio_freeze_split import freeze

T = 512
PY = sys.executable


def _granule(d, gid, n_tiles, x0=0.0):
    tf = Affine(5.0, 0, x0, 0, -5.0, 0)
    for p in ("HH", "HV", "VH", "VV"):
        with rasterio.open(d / f"{gid}_{p}_intensity.tif", "w", driver="GTiff",
                           width=n_tiles * T, height=T, count=1, dtype="float32",
                           crs="EPSG:3031", transform=tf) as dst:
            dst.write(np.full((1, T, n_tiles * T), 0.01, np.float32))
    return tf


def _base_shard(path, gid, n_tiles):
    s = 2560.0
    np.savez(path,
             images=np.full((n_tiles, 4, T, T), -20, np.float16),
             targets=np.full((n_tiles, T, T), 0.3, np.float16),
             targets_raw=np.zeros((n_tiles, T, T), np.float16),
             positions=np.array([[0, k * T] for k in range(n_tiles)], np.int64),
             x_m=np.arange(n_tiles) * s, y_m=np.zeros(n_tiles),
             coverage=np.ones(n_tiles), gate_prob=np.ones(n_tiles, np.float32),
             orient_conc=np.ones(n_tiles, np.float32), n_lines=np.ones(n_tiles, np.int32),
             aoi_pos=np.zeros(n_tiles, np.float32), granule=np.array([gid] * n_tiles),
             pols=np.array(["HH", "HV", "VH", "VV"]), tile_size=np.int32(T),
             ridge_factors=np.array([4, 2, 1], np.int32))


def _poly(path, valid, crev=None, field=None, width=75.0):
    rows = [dict(Type="Validity Mask", Width=np.nan, geometry=valid)]
    if field is not None:
        rows.append(dict(Type="Crevasse Field", Width=np.nan, geometry=field))
    if crev is not None:
        rows.append(dict(Type="Crevasse", Width=width, geometry=crev))
    gpd.GeoDataFrame(rows, crs="EPSG:3031").to_file(path)


def _run(*args):
    r = subprocess.run([PY, "-m", "crevasse.biomass.bio_build_shard_hand", *map(str, args)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout


def test_targets_replaced_only_inside_mask_and_on_labelled_granule(tmp_path):
    gid, other = "BIO_S1_SCS__1S_X_M01_A", "BIO_S2_SCS__1S_X_M01_B"
    g = tmp_path / "g"; g.mkdir()
    _granule(g, gid, 2)
    _base_shard(tmp_path / "base.npz", gid, 2)
    # add a repeat pass of tile 0 under another granule id: must NOT get the hand label
    z = dict(np.load(tmp_path / "base.npz", allow_pickle=True))
    for k in ("images", "targets", "targets_raw", "positions", "x_m", "y_m", "coverage",
              "gate_prob", "orient_conc", "n_lines", "aoi_pos"):
        z[k] = np.concatenate([z[k], z[k][:1]])
    z["granule"] = np.array([gid, gid, other])
    np.savez(tmp_path / "base.npz", **z)
    # validity = left half of tile 0; crevasse = a strip inside it
    _poly(tmp_path / "p.gpkg", valid=box(0, -2560, 1280, 0), crev=box(100, -2560, 200, 0))
    _run("--base-shard", tmp_path / "base.npz", "--region", f"pi:{tmp_path / 'p.gpkg'}:{g}:all",
         "--out", tmp_path / "out.npz")
    o = np.load(tmp_path / "out.npz", allow_pickle=True)
    t, w = o["targets"].astype(np.float32), o["weights"].astype(np.float32)
    assert t.shape == (3, T, T) and np.allclose(w[1], 1) and np.allclose(t[1], 0.3, atol=1e-3)
    assert np.allclose(t[2], 0.3, atol=1e-3) and np.allclose(w[2], 1)          # other granule untouched
    assert np.allclose(t[0][:, 20:40], 1) and np.allclose(w[0][:, 20:40], 1)   # crevasse
    assert np.allclose(t[0][:, 100:200], 0) and np.allclose(w[0][:, 100:200], 1)  # clean, in mask
    assert np.allclose(t[0][:, 300:], 0.3, atol=1e-3) and np.allclose(w[0][:, 300:], 1)   # outside: Frangi
    assert str(o["label_source"][0]) == "hand_pi" and str(o["label_source"][2]) == "frangi"


def test_negatives_mode_appends_rows_with_weighted_negatives_only(tmp_path):
    gid = "BIO_S1_SCS__1S_X_M01_A"; lid = "BIO_S1_SCS__1S_Y_M04_L"
    g = tmp_path / "g"; g.mkdir(); lg = tmp_path / "lg"; lg.mkdir()
    _granule(g, gid, 1); _granule(lg, lid, 2, x0=100 * 2560.0)
    _base_shard(tmp_path / "base.npz", gid, 1)
    x0 = 100 * 2560.0
    _poly(tmp_path / "l.gpkg", valid=box(x0, -2560, x0 + 2560, 0),
          field=box(x0, -2560, x0 + 500, 0), crev=box(x0 + 100, -2560, x0 + 150, 0), width=40)
    _run("--base-shard", tmp_path / "base.npz", "--region", f"lar:{tmp_path / 'l.gpkg'}:{lg}:negatives",
         "--neg-weight", 3, "--out", tmp_path / "out.npz")
    o = np.load(tmp_path / "out.npz", allow_pickle=True)
    assert len(o["x_m"]) == 2 and str(o["granule"][1]) == lid
    t, w = o["targets"][1].astype(np.float32), o["weights"][1].astype(np.float32)
    assert (t == 0).all()
    assert np.allclose(w[:, 0:100], 0)          # field / crevasse: unknown
    assert np.allclose(w[:, 200:], 3)           # clean ice in the mask: weighted negative


def test_refuses_brunt_and_overwriting_base(tmp_path):
    _base_shard(tmp_path / "base.npz", "G", 1)
    for args in (["--region", "b:x.gpkg:data/brunt/BIO_..._DU3PLT:all", "--out", tmp_path / "o.npz"],
                 ["--region", f"a:x.gpkg:{tmp_path}:all", "--out", tmp_path / "base.npz"]):
        r = subprocess.run([PY, "-m", "crevasse.biomass.bio_build_shard_hand",
                            "--base-shard", str(tmp_path / "base.npz"), *map(str, args)],
                           capture_output=True, text=True)
        assert r.returncode != 0


def test_frozen_split_excludes_holdout_and_rejects_other_shard(tmp_path):
    _base_shard(tmp_path / "base.npz", "G", 40)
    s = freeze(str(tmp_path / "base.npz"), [(0, 0)])
    tr, va, ho = s["train_idx"], s["val_idx"], s["holdout_rows"]
    assert len(np.intersect1d(tr, ho)) == 0 and len(np.intersect1d(va, ho)) == 0
    assert len(ho) == 8                         # tiles 0-7 sit in block (0, 0)
    np.savez(tmp_path / "split.npz", **s)
    z = np.load(tmp_path / "base.npz")
    tr2, va2, mu, sd = load_split(tmp_path / "split.npz", z["x_m"], z["y_m"])
    assert np.array_equal(tr2, tr) and mu == pytest.approx(-20, abs=0.1)
    with pytest.raises(ValueError):
        load_split(tmp_path / "split.npz", z["x_m"][::-1], z["y_m"])
