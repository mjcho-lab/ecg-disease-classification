"""Fit post-hoc calibrators on fold 9 and freeze the evaluation protocol."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import yaml

from src.calibration.scaling import fit_calibrators
from src.data.ptbxl import CACHE_DIR, load_split, read_manifest
from src.models.networks import NETWORKS
from src.training.engine import MODEL_NAMES, artifact_digest


def read_training(run: Path, name: str, fingerprint: str) -> dict:
    """Reject artifacts from a different cohort or an inconsistent checkpoint."""
    location = run / name
    summary = json.loads((location / "training.json").read_text())
    if summary["model"] != name or summary["cache_fingerprint"] != fingerprint:
        raise ValueError(f"{name} training artifacts do not match this experiment")
    for filename, key in ((summary["checkpoint"], "checkpoint_sha256"),
                          ("val_logits.npy", "validation_logits_sha256")):
        if artifact_digest(location / filename) != summary[key]:
            raise ValueError(f"{name} artifact changed: {filename}")
    return summary


def freeze(run: Path, cache: Path, protocol: dict) -> None:
    """Read only validation arrays, fit calibrators, and save the test-time decisions."""
    output = run / "evaluation_lock.json"
    if output.exists():
        raise FileExistsError("An evaluation lock already exists; use a fresh run for new decisions.")
    if (not 0 < protocol["threshold"] < 1 or protocol["reliability_bins"] < 2
            or protocol["bootstrap_iterations"] < 0 or protocol["minimum_subgroup_label_count"] < 1):
        raise ValueError("Invalid evaluation protocol")
    fingerprint = read_manifest(cache)["cache_fingerprint"]
    val = load_split(cache, "val")
    summaries = {name: read_training(run, name, fingerprint) for name in MODEL_NAMES}
    primary = max(NETWORKS, key=lambda name: summaries[name]["validation_macro_auroc"])
    calibration = {
        name: fit_calibrators(val.labels, np.load(run / name / "val_logits.npy", allow_pickle=False))
        for name in NETWORKS
    }
    lock = {
        "cache_fingerprint": fingerprint, "validation_fold": 9, "test_fold": 10,
        "primary_model": primary, "protocol": protocol, "calibration": calibration,
        "training_summaries_sha256": {
            name: artifact_digest(run / name / "training.json") for name in MODEL_NAMES
        },
    }
    with tempfile.TemporaryDirectory(dir=run) as temporary:
        candidate = Path(temporary) / output.name
        candidate.write_text(json.dumps(lock, indent=2) + "\n")
        output.hardlink_to(candidate)
    print(f"Locked evaluation protocol. Primary model by validation AUROC: {primary}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/evaluation.yaml"))
    parser.add_argument("--cache", type=Path, default=CACHE_DIR)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    freeze(args.run, args.cache, yaml.safe_load(args.config.read_text()))
