"""Tests for multi-label encoding, leakage checks, and model inputs."""

import numpy as np
import pandas as pd
import pytest
import torch

from src.data.ptbxl import CACHE_DIR, lead_statistics, read_manifest, superclass_labels, verify_folds
from src.models.baselines import baseline_logits, signal_features
from src.models.networks import NETWORKS


def test_multihot_can_include_cooccurring_labels() -> None:
    mapping = {"NORM": "NORM", "IMI": "MI", "LVH": "HYP"}
    np.testing.assert_array_equal(superclass_labels("{'IMI': 15, 'LVH': 100, 'SR': 0}", mapping),
                                  [0, 1, 0, 0, 1])
    assert not superclass_labels("{'SR': 0}", mapping).any()


def test_rejects_cross_fold_patient() -> None:
    frame = pd.DataFrame({"ecg_id": range(10), "patient_id": range(10), "strat_fold": range(1, 11),
                          "filename_lr": [str(index) for index in range(10)]})
    verify_folds(frame)
    frame.loc[9, "patient_id"] = 0
    with pytest.raises(ValueError, match="Patient overlap"):
        verify_folds(frame)


def test_training_only_normalization_and_baseline() -> None:
    train = np.arange(3 * 12 * 1000, dtype=np.float32).reshape(3, 12, 1000)
    val = np.full_like(train, fill_value=1e6)
    mean, std = lead_statistics(train)
    np.testing.assert_allclose(mean, train.mean(axis=(0, 2)))
    np.testing.assert_allclose(std, train.std(axis=(0, 2)), rtol=1e-6)
    assert ((val - mean[None, :, None]) / std[None, :, None]).mean() > 10
    assert signal_features(train).shape == (3, 132)
    logits = baseline_logits("prevalence", np.full(5, 0.25), val)
    assert logits.shape == (3, 5)
    np.testing.assert_allclose(logits, np.log(1 / 3))


@pytest.mark.parametrize("name", NETWORKS)
def test_network_accepts_two_labels_per_row(name: str) -> None:
    torch.set_num_threads(2)
    model = NETWORKS[name]()
    logits = model(torch.ones(2, 12, 1000))
    labels = torch.tensor([[1.0, 0, 0, 1, 0], [0, 1, 0, 0, 1]])
    assert logits.shape == labels.shape
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
    assert loss.isfinite()
    loss.backward()


@pytest.mark.skipif(not CACHE_DIR.exists(), reason="Prepare the published PTB-XL data first")
def test_official_cache_has_no_patient_or_signal_overlap() -> None:
    with np.load(CACHE_DIR / "train.npz") as train, np.load(CACHE_DIR / "val.npz") as val, \
            np.load(CACHE_DIR / "test.npz") as test:
        groups = [set(split["patient"]) for split in (train, val, test)]
        assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
        assert all(np.all(split["labels"].sum(axis=1) >= 1) for split in (train, val, test))
    manifest = read_manifest(CACHE_DIR)
    assert manifest["cross_split_exact_waveform_overlap"] == 0
    assert manifest["normalization"]["source_split"] == "train"
