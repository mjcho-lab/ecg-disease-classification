"""Monotone sigmoid calibrators for independent binary labels."""

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit

MIN_SCALE, MAX_SCALE = 1e-4, 100.0


def binary_loss(targets: np.ndarray, logits: np.ndarray) -> np.ndarray:
    """Stable elementwise binary negative log-likelihood."""
    return np.logaddexp(0.0, np.where(targets == 1, -logits, logits))


def fit_calibrators(labels: np.ndarray, logits: np.ndarray) -> dict:
    """Fit one shared inverse temperature and one positive-slope affine map per label."""
    logits = np.asarray(logits, dtype=np.float64)
    if labels.shape != logits.shape or not np.isfinite(logits).all():
        raise ValueError("Validation labels and finite logits must align")
    if not np.isin(labels, [0, 1]).all() or np.any(np.ptp(labels, axis=0) == 0):
        raise ValueError("Each validation superclass needs positive and negative examples")
    temperature = minimize_scalar(lambda slope: binary_loss(labels, slope * logits).mean(),
                                  bounds=(MIN_SCALE, MAX_SCALE), method="bounded",
                                  options={"xatol": 1e-10})
    if not temperature.success:
        raise RuntimeError(temperature.message)

    def platt_objective(
        parameters: np.ndarray, x: np.ndarray, y: np.ndarray
    ) -> tuple[float, np.ndarray]:
        z = parameters[0] * x + parameters[1]
        residual = expit(z) - y
        return float(binary_loss(y, z).mean()), np.array([(residual * x).mean(), residual.mean()])

    slopes, intercepts = [], []
    for x, y in zip(logits.T, labels.T):
        platt = minimize(platt_objective, x0=[1.0, 0.0], args=(x, y), jac=True, method="L-BFGS-B",
                         bounds=[(MIN_SCALE, MAX_SCALE), (None, None)], options={"ftol": 1e-12})
        if not platt.success:
            raise RuntimeError(platt.message)
        slopes.append(float(platt.x[0]))
        intercepts.append(float(platt.x[1]))
    return {"temperature": float(1 / temperature.x), "platt_slopes": slopes,
            "platt_intercepts": intercepts}


def transform(logits: np.ndarray, params: dict | None) -> dict[str, np.ndarray]:
    """Return named logit arrays, retaining raw margins for exact ranking comparisons."""
    scores = {"raw": np.asarray(logits, dtype=np.float64)}
    if params is not None:
        scores["temperature"] = scores["raw"] / params["temperature"]
        scores["platt"] = scores["raw"] * params["platt_slopes"] + params["platt_intercepts"]
    return scores
