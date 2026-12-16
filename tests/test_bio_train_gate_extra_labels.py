"""Pure-logic tests for bio_train_gate's --feature-set and --extra-labels merging, on a tiny
synthetic feature table (no real data, no forest training)."""
import numpy as np
import pandas as pd
import pytest

from crevasse.biomass.bio_train_gate import (apply_extra_labels, ground_key, select_features,
                                             FEATURE_SETS)

S = 2560.0  # one 512 px tile at 5 m
NAMES = ["HH_dB", "ratio_dB", "cross_dB", "acf45_HH", "grad135_cross", "gradaniso_ratio"]


def _table(n=6):
    """Tiles 0..n-1 in a row on granule A; tiles 0..2 repeated on granule B (repeat pass)."""
    xs = np.r_[np.arange(n) * S, np.arange(3) * S]
    return dict(
        x_m=xs, y_m=np.zeros(len(xs)),
        row=np.zeros(len(xs), int), col=np.r_[np.arange(n), np.arange(3)].astype(int) * 512,
        granule=np.array(["GRAN_A"] * n + ["GRAN_B"] * 3),
        X=np.ones((len(xs), len(NAMES)), np.float32),
    )


def _hand(tmp_path, rows):
    p = tmp_path / "hand.csv"
    pd.DataFrame(rows, columns=["granule", "row", "col", "x_m", "y_m", "label",
                                "label_source"]).to_csv(p, index=False)
    return [str(p)]


def _row(tile, label, source="hand_poly", granule="GRAN_A"):
    return [granule, 0, tile * 512, tile * S, 0.0, label, source]


def test_feature_sets():
    assert select_features(NAMES, "all38") == list(range(len(NAMES)))
    assert [NAMES[i] for i in select_features(NAMES, "radiometry20")] == ["HH_dB", "ratio_dB",
                                                                          "cross_dB"]
    assert select_features(NAMES, "ratio_only") == [1]
    assert set(FEATURE_SETS) == {"all38", "radiometry20", "ratio_only"}
    with pytest.raises(ValueError):
        select_features(NAMES, "nope")


def test_ground_key_shared_by_repeat_passes():
    d = _table()
    k = ground_key(d["x_m"], d["y_m"])
    assert k[0] == k[6] and k[2] == k[8] and k[0] != k[1]


def test_poly_overrides_and_ambiguous_handling(tmp_path):
    d = _table()
    keep = np.array([True, True, True, False, True, True, True, True, True])
    y_all = np.array([0, 1, 0, 0, 0, 1, 0, 1, 0], bool)  # AlphaEarth labels, tile 3 ambiguous
    csv = _hand(tmp_path, [_row(0, "crevasse"),   # AE neg -> pos, also on GRAN_B tile 0
                           _row(1, "none"),       # AE pos -> neg
                           _row(3, "crevasse"),   # AE ambiguous -> added
                           _row(4, "ambiguous")]) # kept AE tile -> dropped
    y, k, src, rep = apply_extra_labels(y_all[keep], keep, d, csv)
    yy = np.zeros(len(keep), bool)
    yy[k] = y
    assert yy[0] and yy[6]          # repeat pass relabelled too
    assert k[1] and not yy[1]
    assert k[3] and yy[3] and src[3] == "hand_poly"
    assert not k[4]
    # tile 0 -> GRAN_A 0 and GRAN_B 0 (both AE neg); tile 1 -> GRAN_A 1 and GRAN_B 1
    # (both AE pos), so every flip happens once per pass over the ground
    assert rep["flipped_neg_to_pos"] == 2 and rep["flipped_pos_to_neg"] == 2
    assert rep["added_from_ambiguous"] == 1 and rep["dropped_ambiguous"] == 1


def test_exact_mode_does_not_touch_repeat_pass(tmp_path):
    d = _table()
    keep = np.ones(9, bool)
    y_all = np.zeros(9, bool)
    csv = _hand(tmp_path, [_row(0, "crevasse")])
    y, k, _, _ = apply_extra_labels(y_all[keep], keep, d, csv, by_ground=False)
    assert y[0] and not y[6]


def test_lines_never_override_alphaearth_positive_and_never_make_negatives(tmp_path):
    d = _table()
    keep = np.ones(9, bool)
    y_all = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0], bool)
    csv = _hand(tmp_path, [_row(0, "crevasse", "hand_line"), _row(1, "crevasse", "hand_line")])
    y, k, src, rep = apply_extra_labels(y_all[keep], keep, d, csv)
    assert src[0] == "alphaearth" and src[1] == "hand_line" and y[1]
    assert rep["line_skipped_alphaearth_pos"] == 1


def test_conflicting_hand_labels_drop_the_tile(tmp_path):
    d = _table()
    keep = np.ones(9, bool)
    csv = _hand(tmp_path, [_row(2, "crevasse"), _row(2, "none", granule="GRAN_B")])
    _, k, _, rep = apply_extra_labels(np.zeros(9, bool), keep, d, csv)
    assert not k[2] and not k[8] and rep["hand_conflicts"] == 1


def test_refuses_held_out_granule(tmp_path):
    d = _table()
    csv = _hand(tmp_path, [_row(0, "none", granule="BIO_S1_..._DU3PLT")])
    with pytest.raises(SystemExit):
        apply_extra_labels(np.zeros(9, bool), np.ones(9, bool), d, csv)
