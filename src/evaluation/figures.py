"""Create consistent, publication-style PNGs from the executed experiment."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import expit
from sklearn.metrics import precision_recall_curve, roc_curve

from src.data.ptbxl import FS, LABELS, LEADS, Split
from src.evaluation.metrics import reliability

MODEL_COLORS = {"prevalence": "#68727d", "logistic": "#0072b2", "cnn": "#009e73", "resnet": "#d55e00"}
METHOD_COLORS = {"raw": "#586775", "temperature": "#0072b2", "platt": "#d55e00"}
METHOD_NAMES = {"raw": "Uncalibrated", "temperature": "Temperature", "platt": "Platt"}
MODEL_LABELS = {"prevalence": "Prevalence", "logistic": "Logistic regression", "cnn": "CNN", "resnet": "ResNet"}


def save(fig: plt.Figure, directory: Path, name: str) -> None:
    fig.savefig(directory / f"{name}.png", dpi=210, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def waveform_plot(directory: Path, train: Split) -> None:
    fig, axes = plt.subplots(12, 2, figsize=(10, 9.3), sharex=True, sharey=True, layout="constrained")
    norms = np.flatnonzero((train.labels[:, 0] == 1) & (train.labels.sum(axis=1) == 1))
    diseased = np.flatnonzero((train.labels[:, 1] == 1) & (train.labels[:, 2] == 1))
    time = np.arange(train.signals.shape[-1]) / FS
    for column, index in enumerate((norms[0], diseased[0])):
        active = ", ".join(np.array(LABELS)[train.labels[index] == 1])
        axes[0, column].set_title(f"Training example · {active}", loc="left")
        for j, lead in enumerate(LEADS):
            ax = axes[j, column]
            ax.plot(time, train.signals[index, j], color=MODEL_COLORS["logistic"], linewidth=0.7)
            ax.axhline(0, color="#a3adb6", linewidth=0.55)
            if column == 0:
                ax.set_ylabel(lead, rotation=0, labelpad=15)
    fig.supxlabel("Time (s) · Shared amplitude scale (mV)")
    fig.suptitle("Twelve-lead ECG examples at 100 Hz", fontweight="bold")
    save(fig, directory, "ecg_waveforms")


def distribution_plot(directory: Path, manifest: dict) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.7), layout="constrained")
    for j, (name, split) in enumerate(manifest["splits"].items()):
        rates = [100 * split["positives"][label] / split["records"] for label in LABELS]
        ax.bar(np.arange(len(LABELS)) + (j - 1) * .24, rates, width=.22,
               color=list(MODEL_COLORS.values())[j + 1], label=name.capitalize())
    ax.set(xticks=np.arange(len(LABELS)), xticklabels=LABELS, ylabel="Positive ECGs (%)",
           title="Diagnostic superclass prevalence by fold partition")
    ax.legend(frameon=False, ncol=3)
    save(fig, directory, "label_distribution")


def learning_plot(directory: Path, histories: dict[str, dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True, layout="constrained")
    for ax, name in zip(axes, ("cnn", "resnet")):
        summary = histories[name]
        history = pd.DataFrame(summary["history"])
        ax.plot(history.epoch, history.train_bce, color="#0072b2", marker="o", markersize=3, label="Train")
        ax.plot(history.epoch, history.val_bce, color="#d55e00", marker="o", markersize=3, label="Validation")
        ax.axvline(summary["selected_epoch"], color="#68727d", linestyle=":", label="Selected by AUROC")
        ax.set(title=MODEL_LABELS[name], xlabel="Epoch", xticks=history.epoch[::2])
    axes[0].set_ylabel("Mean binary cross-entropy")
    axes[0].legend(frameon=False, fontsize=8)
    save(fig, directory, "training_curves")


def ranking_plots(directory: Path, labels: np.ndarray, variants: dict, metrics: dict) -> None:
    for kind in ("roc", "pr"):
        fig, axes = plt.subplots(2, 3, figsize=(11, 6.9), sharex=True, sharey=True, layout="constrained")
        for j, (ax, label) in enumerate(zip(axes.flat, (*LABELS, "Pooled micro"))):
            y = labels[:, j] if j < len(LABELS) else labels.ravel()
            for model, color in MODEL_COLORS.items():
                key = f"{model}/raw"
                logits = variants[key]
                z = logits[:, j] if j < len(LABELS) else logits.ravel()
                row = metrics[key]["per_label"][label] if j < len(LABELS) else metrics[key]["micro"]
                if kind == "roc":
                    x, v, _ = roc_curve(y, z)
                    ax.plot(x, v, color=color, label=f"{MODEL_LABELS[model]}  {row['auroc']:.3f}")
                else:
                    v, x, _ = precision_recall_curve(y, z)
                    ax.step(x, v, where="post", color=color, label=f"{MODEL_LABELS[model]}  {row['auprc']:.3f}")
            if kind == "roc":
                ax.plot([0, 1], [0, 1], color="#a3adb6", linestyle="--", linewidth=0.8)
            else:
                ax.axhline(y.mean(), color="#a3adb6", linestyle="--", linewidth=0.8)
            ax.set(title=label, xlim=(0, 1.02), ylim=(0, 1.02))
            ax.legend(frameon=False, fontsize=7.2, loc="lower right" if kind == "roc" else "lower left")
        fig.supxlabel("False-positive rate" if kind == "roc" else "Recall")
        fig.supylabel("Sensitivity" if kind == "roc" else "Precision")
        save(fig, directory, f"{kind}_curves")


def class_plot(directory: Path, metrics: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True, layout="constrained")
    positions = np.arange(len(LABELS))
    for ax, (key, title) in zip(axes, (("auroc", "AUROC"), ("auprc", "Average precision"))):
        for j, (name, color) in enumerate(MODEL_COLORS.items()):
            vals = [metrics[f"{name}/raw"]["per_label"][label][key] for label in LABELS]
            ax.scatter(vals, positions + (j - 1.5) * .14, color=color, label=MODEL_LABELS[name])
        ax.set(xlim=(0, 1), xlabel=title, yticks=positions, yticklabels=LABELS)
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Class-wise ranking on fold 10", fontweight="bold")
    save(fig, directory, "classwise_performance")


def reliability_plot(directory: Path, labels: np.ndarray, variants: dict, primary: str, bins: int) -> list[dict]:
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.7), sharex=True, sharey=True, layout="constrained")
    rows = []
    for j, (ax, label) in enumerate(zip(axes.flat, (*LABELS, "Pooled micro"))):
        y = labels[:, j] if j < len(LABELS) else labels.ravel()
        ax.plot([0, 1], [0, 1], color="#a3adb6", linestyle="--", linewidth=.9)
        for variant, logits in variants.items():
            model, method = variant.split("/")
            z = logits[:, j] if j < len(LABELS) else logits.ravel()
            curve = reliability(y, expit(z), bins)
            for k, n in enumerate(curve["count"]):
                if n:
                    rows.append({"model": variant, "label": label, "bin": k, "count": n,
                                 "mean_probability": curve["confidence"][k],
                                 "observed_frequency": curve["frequency"][k]})
            if model == primary:
                mask = curve["count"] > 0
                x, v = curve["confidence"][mask], curve["frequency"][mask]
                ax.plot(x, v, color=METHOD_COLORS[method], alpha=.8, label=METHOD_NAMES[method])
                ax.scatter(x, v, s=8 + 105 * np.sqrt(curve["count"][mask] / len(y)),
                           color=METHOD_COLORS[method], alpha=.75)
        ax.set(title=label, xlim=(0, 1.02), ylim=(0, 1.02))
    axes[0, 0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(f"{MODEL_LABELS[primary]} reliability by superclass and pooled", fontweight="bold")
    fig.supxlabel("Mean predicted probability in bin · Marker size increases with count")
    fig.supylabel("Observed positive fraction in bin")
    save(fig, directory, "reliability")
    return rows


def calibration_plot(directory: Path, metrics: dict, ci: list[dict]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2), sharey=True, layout="constrained")
    bounds = {(row["model"], row["metric"]): (row["lower_95"], row["upper_95"]) for row in ci}
    for ax, (key, title) in zip(axes, (("brier", "Brier score"), ("log_loss", "Log loss"), ("ece", "Macro ECE"))):
        coords, labels = [], []
        for j, model in enumerate(("cnn", "resnet")):
            for k, (method, color) in enumerate(METHOD_COLORS.items()):
                name = f"{model}/{method}"
                point = metrics[name]["macro"][key]
                y = j * 4 + k
                if (name, key) in bounds:
                    ax.hlines(y, *bounds[name, key], color=color, linewidth=1.4)
                ax.scatter(point, y, color=color, zorder=3)
                coords.append(y)
                labels.append(f"{MODEL_LABELS[model]} · {METHOD_NAMES[method]}")
        ax.set(xlabel=title, yticks=coords, yticklabels=labels)
    axes[0].invert_yaxis()
    fig.suptitle("Probability error · 95% patient-bootstrap intervals", fontweight="bold")
    save(fig, directory, "calibration_comparison")


def confusion_plot(directory: Path, metrics: dict, primary: str, threshold: float) -> None:
    fig, axes = plt.subplots(3, 5, figsize=(10.6, 6.2), layout="constrained")
    for i, method in enumerate(METHOD_COLORS):
        for j, label in enumerate(LABELS):
            ax = axes[i, j]
            row = metrics[f"{primary}/{method}"]["per_label"][label]
            counts = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])
            totals = counts.sum(axis=1, keepdims=True)
            rates = np.divide(counts, totals, out=np.zeros_like(counts, dtype=float), where=totals > 0)
            ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
            for u in range(2):
                for v in range(2):
                    ax.text(v, u, str(counts[u, v]), ha="center", va="center",
                            color="white" if rates[u, v] > .55 else "#18232c", fontsize=9)
            ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["−", "+"], yticklabels=["−", "+"])
            if i == 0:
                ax.set_title(label)
            if j == 0:
                ax.set_ylabel(METHOD_NAMES[method])
    fig.suptitle(f"{MODEL_LABELS[primary]} confusion counts at p ≥ {threshold:g}", fontweight="bold")
    fig.supxlabel("Predicted label")
    fig.supylabel("Observed label · Color is proportion within each row")
    save(fig, directory, "confusion_matrices")


def error_plots(directory: Path, errors: list[dict], subgroups: list[dict]) -> None:
    frame = pd.DataFrame(errors)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.1), layout="constrained")
    for ax, (key, title) in zip(axes, (("fnr", "False-negative rate"), ("fpr", "False-positive rate"))):
        for index, color in enumerate(("#0072b2", "#d55e00")):
            subset = frame[frame.other_label_present == bool(index)]
            ax.scatter(subset[key], np.arange(len(LABELS)) + (index - .5) * .22, color=color,
                       label="Another superclass present" if index else "No other superclass")
        ax.set(yticks=np.arange(len(LABELS)), yticklabels=LABELS, xlim=(0, 1), xlabel=title)
        ax.invert_yaxis()
    axes[0].legend(frameon=False, loc="lower right", fontsize=8)
    fig.suptitle("Uncalibrated errors by label co-occurrence", fontweight="bold")
    save(fig, directory, "error_analysis")

    frame = pd.DataFrame(subgroups).dropna(subset=["macro_auroc"])
    fig, ax = plt.subplots(figsize=(7.2, 4.1), layout="constrained")
    y = np.arange(len(frame))
    colors = ["#0072b2" if group == "age" else "#d55e00" for group in frame.attribute]
    labels = [f"{row.group}  (n={row.records}, k={row.eligible_labels})" for row in frame.itertuples()]
    ax.scatter(frame.macro_auroc, y, color=colors)
    ax.set(xlim=(.5, 1.01), yticks=y, yticklabels=labels, xlabel="Macro AUROC over eligible labels",
           title="Exploratory subgroup performance")
    ax.invert_yaxis()
    save(fig, directory, "subgroups")


def make_figures(directory: Path, train: Split, test: Split, manifest: dict, histories: dict,
                 variants: dict, metrics: dict, primary: str, protocol: dict, ci: list[dict],
                 errors: list[dict], subgroups: list[dict]) -> list[dict]:
    """Generate figures and return non-empty reliability-bin summaries."""
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "medium", "axes.grid": True, "grid.alpha": .22,
                         "axes.axisbelow": True, "axes.labelcolor": "#19232c",
                         "text.color": "#19232c", "lines.linewidth": 1.45})
    waveform_plot(directory, train)
    distribution_plot(directory, manifest)
    learning_plot(directory, histories)
    ranking_plots(directory, test.labels, variants, metrics)
    class_plot(directory, metrics)
    rows = reliability_plot(directory, test.labels, variants, primary, protocol["reliability_bins"])
    calibration_plot(directory, metrics, ci)
    confusion_plot(directory, metrics, primary, protocol["threshold"])
    error_plots(directory, errors, subgroups)
    return rows
