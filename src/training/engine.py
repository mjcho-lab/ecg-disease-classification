"""Fit models with the training partition and select epochs using validation AUROC."""

import hashlib
import random
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.data.ptbxl import Split
from src.models.networks import NETWORKS

MODEL_NAMES = ("prevalence", "logistic", "cnn", "resnet")


class WaveformDataset(Dataset):
    """Convert each mV trace to float32 using training-only lead statistics."""

    def __init__(self, split: Split, normalization: dict) -> None:
        self.split = split
        self.mean = np.asarray(normalization["mean"], dtype=np.float32)[:, None]
        self.std = np.asarray(normalization["std"], dtype=np.float32)[:, None]

    def __len__(self) -> int:
        return len(self.split.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        signal = (self.split.signals[index] - self.mean) / self.std
        return torch.from_numpy(signal), torch.from_numpy(self.split.labels[index])


def set_up(seed: int, requested: str, threads: int) -> torch.device:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu"
        )
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS requested but unavailable")
    return torch.device(requested)


def loader(dataset: WaveformDataset, config: dict, shuffle: bool = False) -> DataLoader:
    rng = torch.Generator().manual_seed(config["seed"])
    return DataLoader(dataset, batch_size=config["batch_size"], shuffle=shuffle,
                      num_workers=0, generator=rng)


@torch.inference_mode()
def infer(model: nn.Module, batches: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    return np.concatenate([model(x.to(device)).cpu().numpy() for x, _ in batches])


def macro_auroc(labels: np.ndarray, logits: np.ndarray) -> float:
    return float(roc_auc_score(labels, logits, average="macro"))


def fit_network(name: str, train: Split, val: Split, normalization: dict,
                config: dict, device: torch.device, checkpoint: Path) -> list[dict]:
    """Save the earliest checkpoint achieving the best validation macro AUROC."""
    model = NETWORKS[name]().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    criterion = nn.BCEWithLogitsLoss()
    train_batches = loader(WaveformDataset(train, normalization), config, shuffle=True)
    val_batches = loader(WaveformDataset(val, normalization), config)
    history = []
    best = -np.inf
    best_epoch = 0
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        total_loss = torch.zeros((), device=device)
        for signals, targets in train_batches:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(signals.to(device)), targets.to(device))
            loss.backward()
            optimizer.step()
            total_loss += loss.detach() * len(targets)
        val_logits = infer(model, val_batches, device)
        val_loss = np.mean(np.logaddexp(0, val_logits) - val.labels * val_logits)
        score = macro_auroc(val.labels, val_logits)
        row = {"epoch": epoch, "train_bce": total_loss.item() / len(train.labels),
               "val_bce": float(val_loss), "val_macro_auroc": score}
        if not np.isfinite(list(row.values())).all():
            raise ValueError(f"Non-finite training history at epoch {epoch}")
        history.append(row)
        if score > best:
            best, best_epoch = score, epoch
            torch.save({key: value.cpu() for key, value in model.state_dict().items()}, checkpoint)
        print(f"{name} epoch {epoch:02}: train BCE {row['train_bce']:.4f}, "
              f"val BCE {val_loss:.4f}, val macro AUROC {score:.4f}", flush=True)
        if epoch - best_epoch >= config["patience"]:
            break
    return history


def predict_network(model: str, checkpoint: Path, split: Split, normalization: dict,
                    config: dict, device: torch.device) -> np.ndarray:
    net = NETWORKS[model]()
    net.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    return infer(net.to(device), loader(WaveformDataset(split, normalization), config), device)


def artifact_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def raw_probabilities(logits: np.ndarray) -> np.ndarray:
    return expit(np.asarray(logits, dtype=np.float64))
