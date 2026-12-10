"""Train the models in one YAML configuration, with validation-only selection."""

import argparse
import json
import platform
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
import torch
import yaml
from threadpoolctl import threadpool_limits

from src.data.ptbxl import CACHE_DIR, load_split, read_manifest
from src.models.baselines import baseline_logits, fit_logistic
from src.training.engine import (
    MODEL_NAMES, artifact_digest, fit_network, macro_auroc, predict_network, set_up,
)


def train_models(config: dict, cache: Path, run: Path, requested_device: str) -> None:
    models = config["models"]
    if len(models) != len(set(models)) or not set(models) <= set(MODEL_NAMES):
        raise ValueError(f"Invalid model list: {models}")
    manifest = read_manifest(cache)
    train_split, val_split = load_split(cache, "train"), load_split(cache, "val")
    run.mkdir(parents=True, exist_ok=True)
    for name in models:
        destination = run / name
        if destination.exists():
            raise FileExistsError(f"{destination} already exists; choose a fresh run directory.")
        device = set_up(config["seed"], "cpu" if name in MODEL_NAMES[:2] else requested_device,
                        config["threads"])
        start = time.monotonic()
        with tempfile.TemporaryDirectory(dir=run) as temporary:
            stage = Path(temporary) / name
            stage.mkdir()
            history = []
            if name in MODEL_NAMES[:2]:
                with threadpool_limits(config["threads"]):
                    fitted = (train_split.labels.mean(axis=0) if name == "prevalence" else
                              fit_logistic(train_split.signals, train_split.labels,
                                           config["logistic_c"], config["seed"]))
                    logits = baseline_logits(name, fitted, val_split.signals)
                checkpoint = stage / "model.joblib"
                joblib.dump(fitted, checkpoint)
            else:
                checkpoint = stage / "model.pt"
                history = fit_network(name, train_split, val_split, manifest["normalization"],
                                      config, device, checkpoint)
                logits = predict_network(name, checkpoint, val_split, manifest["normalization"],
                                         config, device)
            validation = stage / "val_logits.npy"
            np.save(validation, logits, allow_pickle=False)
            summary = {
                "model": name, "config": config, "cache_fingerprint": manifest["cache_fingerprint"],
                "checkpoint": checkpoint.name, "checkpoint_sha256": artifact_digest(checkpoint),
                "validation_logits_sha256": artifact_digest(validation),
                "validation_macro_auroc": macro_auroc(val_split.labels, logits),
                "history": history, "device": device.type,
                "elapsed_seconds": round(time.monotonic() - start, 2),
                "python": platform.python_version(), "torch": str(torch.__version__),
            }
            if history:
                summary["selected_epoch"] = max(history, key=lambda row: row["val_macro_auroc"])["epoch"]
            (stage / "training.json").write_text(json.dumps(summary, indent=2) + "\n")
            stage.rename(destination)
            print(f"{name}: validation macro AUROC {summary['validation_macro_auroc']:.4f} "
                  f"({summary['elapsed_seconds']:.1f} s)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=CACHE_DIR)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    args = parser.parse_args()
    train_models(yaml.safe_load(args.config.read_text()), args.cache, args.run, args.device)
