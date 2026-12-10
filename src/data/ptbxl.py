"""Build a patient-disjoint, auditable PTB-XL 100 Hz cache."""

import argparse
import ast
import hashlib
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

LABELS = ("NORM", "MI", "STTC", "CD", "HYP")
LEADS = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")
FOLDS = {"train": tuple(range(1, 9)), "val": (9,), "test": (10,)}
FS, SAMPLES = 100, 1000
DATA_DIR = Path("data/raw/ptb-xl-1.0.3")
CACHE_DIR = Path("data/cache/ptb-xl-100hz")


@dataclass(frozen=True)
class Split:
    """Signals and aligned labels plus metadata for a single partition."""

    signals: np.ndarray
    labels: np.ndarray
    patient: np.ndarray
    age: np.ndarray
    sex: np.ndarray


def read_manifest(cache: Path) -> dict:
    return json.loads((cache / "manifest.json").read_text())


def load_split(cache: Path, split: str) -> Split:
    if split not in FOLDS:
        raise ValueError(f"Unknown split: {split}")
    with np.load(cache / f"{split}.npz", allow_pickle=False) as metadata:
        return Split(np.load(cache / f"{split}.npy", mmap_mode="r"), **metadata)


def superclass_labels(codes: str, mapping: dict[str, str]) -> np.ndarray:
    """Map present diagnostic codes to a multi-hot vector, ignoring likelihood values."""
    classes = {mapping[code] for code in ast.literal_eval(codes) if code in mapping}
    return np.array([label in classes for label in LABELS], dtype=np.float32)


def verify_folds(frame: pd.DataFrame) -> None:
    """Reject invalid folds, repeated record IDs, and patients assigned to multiple folds."""
    if frame[["ecg_id", "patient_id", "strat_fold"]].isna().any().any():
        raise ValueError("Missing ECG, patient, or fold identifier")
    if frame.ecg_id.duplicated().any() or frame.filename_lr.duplicated().any():
        raise ValueError("Repeated ECG identifier or low-resolution file path")
    if set(frame.strat_fold) != set(range(1, 11)):
        raise ValueError("Expected exactly official folds 1 through 10")
    if (frame.groupby("patient_id").strat_fold.nunique() != 1).any():
        raise ValueError("Patient overlap across official folds")


def read_signal(path: Path) -> np.ndarray:
    """Read physical mV values and return a contiguous (12, 1000) array."""
    record = wfdb.rdrecord(str(path))
    if record.fs != FS or record.p_signal.shape != (SAMPLES, len(LEADS)):
        raise ValueError(f"Unexpected sampling rate or signal dimensions: {path}")
    if tuple(record.units) != ("mV",) * len(LEADS) or set(record.sig_name) != set(LEADS):
        raise ValueError(f"Unexpected lead set or units: {path}")
    values = np.ascontiguousarray(record.p_signal[:, [record.sig_name.index(lead) for lead in LEADS]].T,
                                  dtype="<f4")
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite ECG values: {path}")
    return values


def lead_statistics(signals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Calculate population mean and SD per lead over training ECGs and timepoints."""
    total = np.zeros(len(LEADS))
    squares = np.zeros(len(LEADS))
    for start in range(0, len(signals), 128):
        batch = np.asarray(signals[start:start + 128], dtype=np.float64)
        total += batch.sum(axis=(0, 2))
        squares += np.square(batch).sum(axis=(0, 2))
    count = len(signals) * signals.shape[2]
    mean = total / count
    std = np.sqrt(np.maximum(squares / count - np.square(mean), 1e-12))
    return mean, std


def prepare(data_dir: Path, cache: Path) -> dict:
    """Validate the whole release, then atomically write separate split arrays."""
    if cache.exists():
        raise FileExistsError(f"{cache} exists; choose a fresh cache directory to rebuild.")
    database = data_dir / "ptbxl_database.csv"
    statements = data_dir / "scp_statements.csv"
    frame = pd.read_csv(database).sort_values("ecg_id").reset_index(drop=True)
    verify_folds(frame)
    codes = pd.read_csv(statements, index_col=0)
    mapping = codes.loc[codes.diagnostic.eq(1), "diagnostic_class"].dropna().to_dict()
    labels = np.stack([superclass_labels(value, mapping) for value in frame.scp_codes])
    included = labels.any(axis=1)

    cache.parent.mkdir(parents=True, exist_ok=True)
    audit = {
        "dataset_version": "1.0.3",
        "sample_rate_hz": FS,
        "samples": SAMPLES,
        "leads": LEADS,
        "labels": LABELS,
        "source_records": len(frame),
        "source_patients": int(frame.patient_id.nunique()),
        "patient_fold_overlap": 0,
        "cross_split_exact_waveform_overlap": 0,
        "cross_fold_exact_waveform_overlap": 0,
        "source_file_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in (database, statements, data_dir / "SHA256SUMS.txt")},
        "splits": {},
    }
    seen: dict[bytes, tuple[str, int]] = {}
    signal_digest = hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=cache.parent) as temporary:
        stage = Path(temporary) / "cache"
        stage.mkdir()
        for name, folds in FOLDS.items():
            rows = frame.loc[frame.strat_fold.isin(folds)]
            cohort = rows.loc[included[rows.index]]
            filename = stage / f"{name}.npy"
            signals = np.lib.format.open_memmap(
                filename, mode="w+", dtype="float32", shape=(len(cohort), len(LEADS), SAMPLES)
            )
            position = 0
            for row in rows.itertuples():
                values = read_signal(data_dir / row.filename_lr)
                digest = hashlib.sha256(values).digest()
                signal_digest.update(digest)
                other_split, other_fold = seen.setdefault(digest, (name, row.strat_fold))
                if other_split != name:
                    raise ValueError(f"Exact waveform overlap across splits at ECG {row.ecg_id}")
                if other_fold != row.strat_fold:
                    audit["cross_fold_exact_waveform_overlap"] += 1
                if included[row.Index]:
                    signals[position] = values
                    position += 1
            signals.flush()
            if name == "train":
                mean, std = lead_statistics(signals)
                audit["normalization"] = {"source_split": "train", "mean": mean.tolist(), "std": std.tolist()}
            del signals
            np.savez(stage / f"{name}.npz", labels=labels[cohort.index],
                     patient=cohort.patient_id.to_numpy(dtype=np.int64),
                     age=cohort.age.to_numpy(dtype=np.float32),
                     sex=cohort.sex.to_numpy(dtype=np.float32))
            audit["splits"][name] = {
                "folds": folds, "source_records": len(rows), "records": len(cohort),
                "patients": int(cohort.patient_id.nunique()), "excluded": len(rows) - len(cohort),
                "positives": dict(zip(LABELS, labels[cohort.index].sum(axis=0).astype(int).tolist())),
            }
            print(f"{name}: {len(cohort):,} modeled ECGs, {len(rows) - len(cohort):,} excluded", flush=True)
        audit["waveforms_sha256"] = signal_digest.hexdigest()
        audit["cache_fingerprint"] = hashlib.sha256(json.dumps(audit, sort_keys=True).encode()).hexdigest()
        (stage / "manifest.json").write_text(json.dumps(audit, indent=2) + "\n")
        stage.rename(cache)
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--cache", type=Path, default=CACHE_DIR)
    args = parser.parse_args()
    prepare(args.data_dir, args.cache)
