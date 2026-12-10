"""Multi-label discrimination, reliability, and patient-cluster uncertainty."""

from collections.abc import Iterator

import numpy as np
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score

from src.calibration.scaling import binary_loss
from src.data.ptbxl import LABELS


def reliability(labels: np.ndarray, probabilities: np.ndarray, bins: int) -> dict[str, np.ndarray]:
    """Use equal-width bins; include probability 1 in the last bin."""
    indices = np.minimum((probabilities * bins).astype(int), bins - 1)
    count = np.bincount(indices, minlength=bins)
    divisor = np.maximum(count, 1)
    return {
        "count": count,
        "confidence": np.bincount(indices, weights=probabilities, minlength=bins) / divisor,
        "frequency": np.bincount(indices, weights=labels, minlength=bins) / divisor,
    }


def ece(labels: np.ndarray, probabilities: np.ndarray, bins: int) -> float:
    curve = reliability(labels, probabilities, bins)
    return float(np.dot(curve["count"], np.abs(curve["confidence"] - curve["frequency"])) / len(labels))


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def scores(labels: np.ndarray, logits: np.ndarray, threshold: float, bins: int) -> dict:
    """Report labelwise, equal-label macro, and pooled micro scores."""
    if labels.shape != logits.shape or not np.isfinite(logits).all():
        raise ValueError("Scores require aligned labels and finite logits")
    probabilities = expit(logits)
    binary = probabilities >= threshold
    losses = binary_loss(labels, logits)

    def summarize(y: np.ndarray, z: np.ndarray, p: np.ndarray, pred: np.ndarray, loss: np.ndarray) -> dict:
        positive = y == 1
        tp, fp = int((positive & pred).sum()), int((~positive & pred).sum())
        fn, tn = int((positive & ~pred).sum()), int((~positive & ~pred).sum())
        both_outcomes = (tp + fn) > 0 and (tn + fp) > 0
        return {
            "auroc": float(roc_auc_score(y, z)) if both_outcomes else None,
            "auprc": float(average_precision_score(y, z)) if both_outcomes else None,
            "f1": ratio(2 * tp, 2 * tp + fp + fn), "sensitivity": ratio(tp, tp + fn),
            "specificity": ratio(tn, tn + fp), "brier": float(np.mean((p - y) ** 2)),
            "log_loss": float(loss.mean()), "ece": ece(y, p, bins),
            "positives": tp + fn, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        }

    per_label = {name: summarize(labels[:, j], logits[:, j], probabilities[:, j], binary[:, j], losses[:, j])
                 for j, name in enumerate(LABELS)}
    metric_names = ("auroc", "auprc", "f1", "sensitivity", "specificity", "brier", "log_loss", "ece")
    macro = {}
    for key in metric_names:
        values = [row[key] for row in per_label.values() if row[key] is not None]
        macro[key] = float(np.mean(values)) if values else None
    micro = summarize(labels.ravel(), logits.ravel(), probabilities.ravel(), binary.ravel(), losses.ravel())
    return {"macro": macro, "micro": micro, "per_label": per_label}


def patient_resamples(patients: np.ndarray, iterations: int, seed: int) -> Iterator[np.ndarray]:
    """Draw patient clusters with replacement, carrying every ECG each time a cluster is drawn."""
    _, inverse = np.unique(patients, return_inverse=True)
    counts = np.bincount(inverse)
    members = np.split(np.argsort(inverse, kind="stable"), np.cumsum(counts)[:-1])
    rng = np.random.default_rng(seed)
    for _ in range(iterations):
        yield np.concatenate([members[index] for index in rng.integers(len(members), size=len(members))])


def bootstrap(labels: np.ndarray, variants: dict[str, np.ndarray], patients: np.ndarray,
              iterations: int, seed: int, bins: int) -> tuple[list[dict], list[dict]]:
    """Compute percentile intervals on paired patient draws for each variant and calibration delta."""
    keys = ("auroc", "auprc", "brier", "log_loss", "ece")
    series = {key: np.empty((iterations, len(keys))) for key in variants}
    probabilities = {key: expit(values) for key, values in variants.items()}
    losses = {key: binary_loss(labels, values) for key, values in variants.items()}
    valid = 0
    for ix in patient_resamples(patients, iterations, seed):
        y = labels[ix]
        if np.any(np.ptp(y, axis=0) == 0):
            continue
        for name, values in variants.items():
            z, p = values[ix], probabilities[name][ix]
            series[name][valid] = (
                roc_auc_score(y, z, average="macro"),
                average_precision_score(y, z, average="macro"),
                np.mean((p - y) ** 2), losses[name][ix].mean(),
                np.mean([ece(y[:, j], p[:, j], bins) for j in range(len(LABELS))]),
            )
        valid += 1
    if not valid:
        return [], []

    def intervals(values: np.ndarray) -> list[dict]:
        lower, upper = np.quantile(values[:valid], [0.025, 0.975], axis=0)
        return [{"metric": metric, "lower_95": low, "upper_95": high,
                 "valid_draws": valid, "requested_draws": iterations}
                for metric, low, high in zip(keys, lower, upper)]

    model_ci = [dict(model=name, **row) for name, values in series.items() for row in intervals(values)]
    paired_ci = []
    for name, values in series.items():
        model, method = name.rsplit("/", 1)
        if method != "raw":
            raw = f"{model}/raw"
            paired_ci.extend(dict(model=name, reference=raw, **row)
                             for row in intervals(values - series[raw]))
    return model_ci, paired_ci
