"""Per-pixel loss weights for the BIOMASS U-Net (task #12): unweighted behaviour unchanged,
weight-0 pixels ignored, and target/weight kept aligned under augmentation. Tiny tensors;
no model training."""
import numpy as np
import pytest
import torch
import torch.nn as nn

from crevasse.biomass.bio_train_unet_supervised import DiceLoss, weighted_bce
from crevasse.biomass.bio_sar_dataset import ShardMultiPolDataset, get_train_transforms

torch.manual_seed(0)


def _pair(shape=(2, 1, 16, 16)):
    return torch.randn(shape), (torch.rand(shape) > 0.7).float()


def test_none_weight_matches_old_losses_exactly():
    logits, tgt = _pair()
    assert torch.equal(weighted_bce(logits, tgt), nn.BCEWithLogitsLoss()(logits, tgt))
    old = DiceLoss()
    assert torch.equal(old(logits, tgt), old(logits, tgt, None))


def test_unit_weight_matches_unweighted():
    logits, tgt = _pair()
    w = torch.ones_like(tgt)
    assert torch.allclose(weighted_bce(logits, tgt, w), weighted_bce(logits, tgt))
    assert torch.allclose(DiceLoss()(logits, tgt, w), DiceLoss()(logits, tgt))


def test_weight_zero_pixels_do_not_affect_loss():
    logits, tgt = _pair()
    w = torch.ones_like(tgt)
    w[..., :8] = 0
    logits2 = logits.clone()
    logits2[..., :8] = 50.0     # wildly wrong predictions on ignored pixels
    assert torch.allclose(weighted_bce(logits, tgt, w), weighted_bce(logits2, tgt, w))
    assert torch.allclose(DiceLoss()(logits, tgt, w), DiceLoss()(logits2, tgt, w))


def test_upweighting_negatives_raises_false_positive_cost():
    logits = torch.full((1, 1, 4, 4), 3.0)              # confident "crevasse" everywhere
    tgt = torch.zeros_like(logits)
    tgt[..., 0, 0] = 1
    w1 = torch.ones_like(tgt)
    w5 = torch.where(tgt == 0, torch.tensor(5.0), torch.tensor(1.0))
    # normalised by total weight, so the cost of the negatives' share goes up
    assert weighted_bce(logits, tgt, w5) > weighted_bce(logits, tgt, w1)


def _ds(weights, transform):
    H = 64
    img = np.random.default_rng(0).normal(-15, 3, (1, 4, H, H)).astype(np.float16)
    tgt = np.zeros((1, H, H), np.float16)
    tgt[0, :, :8] = 1          # left strip = crevasse
    return ShardMultiPolDataset(img, tgt, np.array([[0, 0]]), [0, 1, 2, 3], -15.0, 3.0,
                                transform=transform, weights=weights)


def test_dataset_without_weights_has_no_weight_key():
    item = _ds(None, None)[0]
    assert "weight" not in item and item["mask"].shape == (1, 64, 64)


def test_weight_follows_target_under_augmentation():
    H = 64
    w = np.ones((1, H, H), np.float16)
    w[0, :, :8] = 2.0          # weight 2 exactly where the target is 1
    ds = _ds(w, get_train_transforms())
    for _ in range(20):
        it = ds[0]
        m, wt = it["mask"][0].numpy(), it["weight"][0].numpy()
        assert it["image"].shape == (4, H, H) and m.shape == wt.shape == (H, H)
        # any pixel the augmentation kept as crevasse carries the crevasse weight
        on = m > 0.5
        if on.any():
            assert np.allclose(wt[on], 2.0, atol=1e-2)
