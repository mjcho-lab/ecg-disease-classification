"""Training prevalence and independent logistic models on ECG summaries."""

import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data.ptbxl import FS


def signal_features(signals: np.ndarray) -> np.ndarray:
    """Extract 11 features per lead from physical mV waveforms in bounded batches."""
    batches = []
    frequencies = np.fft.rfftfreq(signals.shape[-1], d=1 / FS)
    bands = [(0.5, 5), (5, 15), (15, 40)]
    window = np.hanning(signals.shape[-1])
    for start in range(0, len(signals), 128):
        x = np.asarray(signals[start:start + 128], dtype=np.float64)
        mean = x.mean(axis=-1)
        power = np.abs(np.fft.rfft((x - mean[..., None]) * window)) ** 2
        power /= np.square(window).sum()
        p05, p25, p75, p95 = np.quantile(x, [0.05, 0.25, 0.75, 0.95], axis=-1)
        summaries = [mean, x.std(axis=-1), np.sqrt(np.square(x).mean(axis=-1)),
                     p05, p95, p75 - p25, np.abs(np.diff(x, axis=-1)).mean(axis=-1),
                     np.ptp(x, axis=-1)]
        summaries.extend(
            np.log1p(power[..., (frequencies >= low) & (frequencies < high)].sum(axis=-1))
            for low, high in bands
        )
        batches.append(np.stack(summaries, axis=-1).reshape(len(x), -1))
    return np.concatenate(batches)


def fit_logistic(signals: np.ndarray, labels: np.ndarray, c: float, seed: int) -> Pipeline:
    """Fit feature scaling and the one-vs-rest heads on the supplied train split."""
    pipeline = make_pipeline(
        StandardScaler(),
        MultiOutputClassifier(LogisticRegression(C=c, max_iter=1000, random_state=seed)),
    )
    return pipeline.fit(signal_features(signals), labels)


def baseline_logits(model_name: str, fitted: np.ndarray | Pipeline, signals: np.ndarray) -> np.ndarray:
    """Return raw logistic margins or broadcast the fitted training prevalence."""
    if model_name == "prevalence":
        return np.broadcast_to(logit(fitted), (len(signals), len(fitted))).copy()
    features = fitted["standardscaler"].transform(signal_features(signals))
    return np.column_stack(
        [head.decision_function(features) for head in fitted["multioutputclassifier"].estimators_]
    )
