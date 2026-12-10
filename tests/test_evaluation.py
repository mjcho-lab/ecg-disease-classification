"""Check score definitions, calibration invariants, and clustered resampling."""

import numpy as np
from scipy.special import expit

from src.calibration.scaling import binary_loss, fit_calibrators, transform
from src.evaluation.metrics import bootstrap, ece, patient_resamples, reliability, scores


def test_brier_ece_and_reliability_at_bin_boundaries() -> None:
    evidence = reliability(np.array([0, 1, 1]), np.array([0., .5, 1.]), 2)
    np.testing.assert_array_equal(evidence["count"], [1, 2])
    np.testing.assert_allclose(evidence["confidence"], [0., .75])
    np.testing.assert_allclose(ece(np.array([0, 1, 1]), np.array([0., .5, 1.]), 2), 1 / 6)
    y = np.tile([[0.], [1.]], (1, 5))
    result = scores(y, np.zeros_like(y), .5, 2)
    assert result["macro"]["auroc"] == .5
    assert result["micro"]["auprc"] == .5
    assert result["macro"]["brier"] == .25
    assert result["macro"]["ece"] == 0
    assert result["per_label"]["HYP"]["sensitivity"] == 1
    assert result["per_label"]["HYP"]["specificity"] == 0


def test_monotone_calibration_improves_validation_objective() -> None:
    rng = np.random.default_rng(42)
    z = rng.normal(size=(800, 5))
    y = rng.binomial(1, expit(z))
    inflated = 4 * z
    variants = transform(inflated, fit_calibrators(y, inflated))
    baseline = binary_loss(y, inflated).mean()
    for calibrator in ("temperature", "platt"):
        calibrated = variants[calibrator]
        assert binary_loss(y, calibrated).mean() < baseline
        np.testing.assert_array_equal(np.argsort(inflated, axis=0), np.argsort(calibrated, axis=0))
    np.testing.assert_array_equal(variants["temperature"] >= 0, inflated >= 0)


def test_bootstrap_samples_full_patient_clusters_and_pairs() -> None:
    patients = np.repeat(np.arange(6), 2)
    for ix in patient_resamples(patients, 12, 3):
        count = np.bincount(ix, minlength=len(patients))
        np.testing.assert_array_equal(count[::2], count[1::2])
    labels = np.tile(([0], [1]), (6, 5))
    logits = labels * 2 - 1
    ci, paired = bootstrap(labels, {"cnn/raw": logits, "cnn/temperature": logits / 2},
                           patients, 12, 3, 10)
    assert len(ci) == 10
    assert paired[0]["valid_draws"] == 12
    assert paired[0]["lower_95"] == paired[0]["upper_95"] == 0
