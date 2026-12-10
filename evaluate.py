"""Evaluate the locked experiment on fold 10 and publish aggregate study artifacts."""

import argparse
import json
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from calibrate import read_training
from src.calibration.scaling import transform
from src.data.ptbxl import CACHE_DIR, LABELS, Split, load_split, read_manifest
from src.evaluation.figures import make_figures
from src.evaluation.metrics import bootstrap, ratio, scores
from src.models.baselines import baseline_logits
from src.models.networks import NETWORKS
from src.training.engine import MODEL_NAMES, artifact_digest, predict_network, set_up


def describe_errors(test: Split, logits: np.ndarray, threshold: float) -> tuple[list[dict], list[dict]]:
    """Measure misses/false alarms by other labels recorded in the same ECG."""
    truth = test.labels.astype(bool)
    predicted = expit(logits) >= threshold
    by_presence, by_label = [], []
    for j, label in enumerate(LABELS):
        other = np.delete(truth, j, axis=1).any(axis=1)
        for group in (False, True):
            mask = other == group
            positive = truth[:, j] & mask
            negative = ~truth[:, j] & mask
            positives, negatives = int(positive.sum()), int(negative.sum())
            fn = int((positive & ~predicted[:, j]).sum())
            fp = int((negative & predicted[:, j]).sum())
            by_presence.append({"label": label, "other_label_present": group, "records": int(mask.sum()),
                                "positives": positives, "negatives": negatives, "fn": fn, "fp": fp,
                                "fnr": ratio(fn, positives), "fpr": ratio(fp, negatives)})
        for k, co_label in enumerate(LABELS):
            if j == k:
                continue
            mask = truth[:, k]
            positive, negative = truth[:, j] & mask, ~truth[:, j] & mask
            fn = int((positive & ~predicted[:, j]).sum())
            fp = int((negative & predicted[:, j]).sum())
            by_label.append({"target_label": label, "co_label": co_label, "positives": int(positive.sum()),
                             "negatives": int(negative.sum()), "fn": fn, "fp": fp,
                             "fnr": ratio(fn, int(positive.sum())), "fpr": ratio(fp, int(negative.sum()))})
    return by_presence, by_label


def subgroup_results(test: Split, logits: np.ndarray, protocol: dict) -> tuple[list[dict], list[dict]]:
    """Show sample support and suppress per-class subgroup estimates below the locked minimum."""
    age = test.age
    groups = [
        ("age", "<40", (age >= 0) & (age < 40)),
        ("age", "40–59", (age >= 40) & (age < 60)),
        ("age", "60–79", (age >= 60) & (age < 80)),
        ("age", "80–89", (age >= 80) & (age <= 89)),
        ("age", "90+ (coded 300)", age == 300),
        ("age", "Unknown age", ~(((age >= 0) & (age <= 89)) | (age == 300))),
        ("recorded_sex", "Sex code 0", test.sex == 0),
        ("recorded_sex", "Sex code 1", test.sex == 1),
        ("recorded_sex", "Unknown sex", ~np.isin(test.sex, [0, 1])),
    ]
    minimum = protocol["minimum_subgroup_label_count"]
    overall, details = [], []
    for attribute, group, mask in groups:
        count = int(mask.sum())
        support = {"attribute": attribute, "group": group, "records": count,
                   "patients": len(np.unique(test.patient[mask]))}
        if not count:
            overall.append(dict(support, eligible_labels=0, macro_auroc=None,
                                macro_auprc=None, macro_brier=None))
            continue
        metrics = scores(test.labels[mask], logits[mask], protocol["threshold"], protocol["reliability_bins"])
        eligible = []
        for label, row in metrics["per_label"].items():
            supported = min(row["positives"], count - row["positives"]) >= minimum
            details.append(dict(support, label=label, positives=row["positives"],
                                negatives=count - row["positives"], eligible=supported,
                                auroc=row["auroc"] if supported else None,
                                auprc=row["auprc"] if supported else None,
                                brier=row["brier"] if supported else None))
            if supported:
                eligible.append(row)
        overall.append(dict(support, eligible_labels=len(eligible), **{
            f"macro_{key}": float(np.mean([row[key] for row in eligible])) if eligible else None
            for key in ("auroc", "auprc", "brier")
        }))
    return overall, details


def evaluate(run: Path, cache: Path, output: Path, requested_device: str) -> None:
    """Check frozen artifacts, then open held-out data and evaluate every prespecified variant."""
    if output.exists():
        raise FileExistsError(f"{output} exists; use a fresh output path to reproduce.")
    manifest = read_manifest(cache)
    fingerprint = manifest["cache_fingerprint"]
    lock = json.loads((run / "evaluation_lock.json").read_text())
    if lock["cache_fingerprint"] != fingerprint or (lock["validation_fold"], lock["test_fold"]) != (9, 10):
        raise ValueError("Evaluation lock does not match this cohort or the held-out fold")
    summaries = {}
    for name in MODEL_NAMES:
        if artifact_digest(run / name / "training.json") != lock["training_summaries_sha256"][name]:
            raise ValueError(f"{name} summary changed after calibration")
        summaries[name] = read_training(run, name, fingerprint)

    test = load_split(cache, "test")
    protocol = lock["protocol"]
    primary = lock["primary_model"]
    threshold, bins = protocol["threshold"], protocol["reliability_bins"]
    variants, devices = {}, {}
    for name, summary in summaries.items():
        checkpoint = run / name / summary["checkpoint"]
        config = summary["config"]
        if name in NETWORKS:
            device = set_up(config["seed"], requested_device, config["threads"])
            devices[name] = device.type
            logits = predict_network(name, checkpoint, test, manifest["normalization"], config, device)
        else:
            devices[name] = "cpu"
            with threadpool_limits(config["threads"]):
                logits = baseline_logits(name, joblib.load(checkpoint), test.signals)
        variants.update({f"{name}/{method}": value
                         for method, value in transform(logits, lock["calibration"].get(name)).items()})
    metrics = {name: scores(test.labels, values, threshold, bins) for name, values in variants.items()}
    print(f"Evaluated {len(test.labels):,} test ECGs. Computing patient-bootstrap intervals.", flush=True)
    ci, paired = bootstrap(test.labels, variants, test.patient, protocol["bootstrap_iterations"],
                           protocol["bootstrap_seed"], bins)
    primary_logits = variants[f"{primary}/raw"]
    errors, paired_errors = describe_errors(test, primary_logits, threshold)
    subgroups, subgroup_labels = subgroup_results(test, primary_logits, protocol)

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / output.name
        for name in ("figures", "tables", "metrics"):
            (stage / name).mkdir(parents=True)
        bins_table = make_figures(stage / "figures", load_split(cache, "train"), test, manifest,
                                  summaries, variants, metrics, primary, protocol, ci, errors, subgroups)
        fields = ("auroc", "auprc", "f1", "sensitivity", "specificity", "brier", "log_loss", "ece")
        overall = [{"model": name, "average": average, **{key: stats[average][key] for key in fields}}
                   for name, stats in metrics.items() for average in ("macro", "micro")]
        per_label = [dict(model=name, label=label, **row)
                     for name, stats in metrics.items() for label, row in stats["per_label"].items()]
        histories = [dict(model=name, **row) for name, summary in summaries.items() for row in summary["history"]]
        tables = {"overall": overall, "per_label": per_label, "bootstrap_ci": ci,
                  "calibration_paired_ci": paired, "training_history": histories, "reliability_bins": bins_table,
                  "errors_by_cooccurrence": errors, "errors_by_label_pair": paired_errors,
                  "subgroups": subgroups, "subgroups_per_label": subgroup_labels}
        for name, rows in tables.items():
            pd.DataFrame(rows).to_csv(stage / "tables" / f"{name}.csv", index=False, float_format="%.10g")
        metadata = {"dataset": manifest, "lock": lock, "training": summaries,
                    "test_inference_device": devices, "test_metrics": metrics}
        (stage / "metrics" / "experiment.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
        stage.rename(output)
    print(f"Saved aggregate metrics, tables, and figures to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE_DIR)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    args = parser.parse_args()
    evaluate(args.run, args.cache, args.output, args.device)
