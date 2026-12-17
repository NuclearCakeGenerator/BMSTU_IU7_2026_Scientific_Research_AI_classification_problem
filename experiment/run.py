"""Compare the five classifiers and publish the report inputs."""

import argparse
import hashlib
import json
import os
import platform
import tempfile
import warnings
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from ctgan import CTGAN, TVAE
from imblearn.ensemble import BalancedRandomForestClassifier
from imblearn.over_sampling import ADASYN, RandomOverSampler, SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    auc,
    average_precision_score,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_info, threadpool_limits

from render import export_results


ROOT = Path(__file__).resolve().parents[1]
SEED = 42
TIMING_REPEATS = 5
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
MODELS = ("К0", "К1", "К2", "К3", "К4", "К5", "К6", "К7", "К8")
MODEL_SEEDS = (SEED, 43, 44)


@dataclass
class Partition:
    x: np.ndarray
    y: np.ndarray


def load_partitions(path):
    data = pd.read_csv(path, usecols=FEATURES + ["Class"], float_precision="round_trip")
    x = data[FEATURES].to_numpy(dtype=np.float64)
    y = data["Class"].to_numpy()
    if (
        len(y) != 284_807
        or not np.isin(y, [0, 1]).all()
        or np.count_nonzero(y) != 492
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected the full ULB dataset with 492 positives and finite features.")

    _, groups = np.unique(x, axis=0, return_inverse=True)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = [
        held_out
        for _, held_out in splitter.split(x, y, groups)
    ]
    # Preserve the original order of the CSV in each partition.
    indices = {
        "train": np.sort(np.concatenate(folds[2:])),
        "validation": folds[1],
        "test": folds[0],
    }
    if len(np.unique(np.concatenate(folds))) != len(y):
        raise RuntimeError("The folds do not partition the dataset.")
    partitions = {}
    counts = {}
    for name, rows in indices.items():
        partitions[name] = Partition(x[rows], y[rows])
        positive = int(np.count_nonzero(y[rows]))
        if positive < 6 or len(rows) == positive:
            raise RuntimeError(f"Insufficient support for both classes in {name}.")
        counts[name] = {
            "negative": len(rows) - positive,
            "positive": positive,
            "index_sha256": hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest(),
        }
    group_sets = [set(groups[rows]) for rows in indices.values()]
    if sum(map(len, group_sets)) != len(set.union(*group_sets)):
        raise RuntimeError("An identical feature vector occurs in multiple partitions.")
    return partitions, counts


def fit_model(code, train, seed=SEED):
    scaler = None
    x, y = train.x, train.y
    preparation_seconds = 0.0
    if code == "К4":
        model = BalancedRandomForestClassifier(
            n_estimators=100,
            max_features="sqrt",
            min_samples_leaf=2,
            sampling_strategy="all",
            replacement=True,
            bootstrap=False,
            n_jobs=1,
            random_state=seed,
        )
    else:
        start = perf_counter()
        scaler = StandardScaler()
        x = scaler.fit_transform(x)
        if code == "К1":
            x, y = RandomUnderSampler(sampling_strategy=0.10, random_state=seed).fit_resample(x, y)
        elif code == "К2":
            x, y = SMOTE(sampling_strategy=0.10, k_neighbors=5, random_state=seed).fit_resample(x, y)
        elif code == "К5":
            x, y = ADASYN(sampling_strategy=0.10, n_neighbors=5, random_state=seed).fit_resample(x, y)
        elif code == "К6":
            x, y = RandomOverSampler(sampling_strategy=0.10, random_state=seed).fit_resample(x, y)
        elif code in ("К7", "К8"):
            synthesizer_class = CTGAN if code == "К7" else TVAE
            synthesizer = synthesizer_class(epochs=100, batch_size=100, enable_gpu=False)
            synthesizer.set_random_state(seed)
            minority = train.x[y == 1]
            synthesizer.fit(minority)
            sample_count = int(np.count_nonzero(y == 0) * 0.10) - len(minority)
            synthetic = synthesizer.sample(sample_count)
            synthetic[:, -1] = np.maximum(synthetic[:, -1], 0)  # Amount
            x = np.concatenate((x, scaler.transform(synthetic)))
            y = np.concatenate((y, np.ones(sample_count, dtype=y.dtype)))
        preparation_seconds = perf_counter() - start
        model = LogisticRegression(
            solver="lbfgs",
            C=1,
            max_iter=1000,
            class_weight="balanced" if code == "К3" else None,
            random_state=seed,
        )

    start = perf_counter()
    model.fit(x, y)
    fit_seconds = perf_counter() - start
    positive = int(np.count_nonzero(y))
    return model, scaler, (len(y) - positive, positive), {
        "preparation": preparation_seconds,
        "fit": fit_seconds,
        "total": preparation_seconds + fit_seconds,
    }


def best_threshold(labels, scores):
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    precision, recall = precision[:-1], recall[:-1]
    sums = precision + recall
    f1 = np.divide(2 * precision * recall, sums, out=np.zeros_like(sums), where=sums > 0)
    # lexsort uses the last key first. The curve's final sentinel has no threshold.
    selected = np.lexsort((thresholds, precision, f1))[-1]
    return float(thresholds[selected])


def evaluate_model(code, partitions):
    train = partitions["train"]
    print(f"{code} - warm-up and {TIMING_REPEATS} timing repeats", flush=True)
    fit_model(code, train)
    timings = []
    for _ in range(TIMING_REPEATS):
        model, scaler, train_counts, timing = fit_model(code, train)
        timings.append(timing)

    result = score_model(code, partitions, model, scaler, train_counts)
    result["timings"] = timings
    result["medians"] = {
        key: float(np.median([row[key] for row in timings])) for key in timings[0]
    }
    print(f"{code} - sensitivity to seeds {MODEL_SEEDS[1:]}", flush=True)
    metrics = ("precision", "recall", "f1", "pr_auc", "ap", "fpr", "mcc", "roc_auc")
    result["seed_checks"] = {str(SEED): {metric: result[metric] for metric in metrics}}
    for seed in MODEL_SEEDS[1:]:
        other_model, other_scaler, other_counts, _ = fit_model(code, train, seed)
        other = score_model(code, partitions, other_model, other_scaler, other_counts)
        result["seed_checks"][str(seed)] = {metric: other[metric] for metric in metrics}
    return result


def score_model(code, partitions, model, scaler, train_counts):
    train = partitions["train"]
    scores = {}
    for name, partition in partitions.items():
        features = partition.x if scaler is None else scaler.transform(partition.x)
        scores[name] = model.predict_proba(features)[:, 1]
    threshold = best_threshold(partitions["validation"].y, scores["validation"])
    labels = partitions["test"].y
    predictions = scores["test"] >= threshold
    tn, fp, fn, tp = map(int, confusion_matrix(labels, predictions, labels=[0, 1]).ravel())
    precision, recall, _ = precision_recall_curve(labels, scores["test"])
    # Keep both endpoints of each vertical segment. This preserves the area and
    # makes the exported curve proportional to the number of positive cases.
    changes = np.flatnonzero(np.diff(recall))
    vertices = np.unique(np.r_[0, changes, changes + 1, len(recall) - 1])
    ap_train = float(average_precision_score(train.y, scores["train"]))
    ap_validation = float(average_precision_score(partitions["validation"].y, scores["validation"]))

    if code == "К4":
        sampled_indices = model.samplers_[0].sample_indices_
        sampled_positive = int(np.count_nonzero(train.y[sampled_indices]))
        train_counts = (len(sampled_indices) - sampled_positive, sampled_positive)

    return {
        "code": code,
        "training_negative": train_counts[0],
        "training_positive": train_counts[1],
        "threshold": threshold,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "pr_auc": float(auc(recall, precision)),
        "ap": float(average_precision_score(labels, scores["test"])),
        "fpr": fp / (fp + tn),
        "mcc": float(matthews_corrcoef(labels, predictions)),
        "roc_auc": float(roc_auc_score(labels, scores["test"])),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "ap_train": ap_train,
        "ap_validation": ap_validation,
        "ap_gap": ap_train - ap_validation,
        "pr_curve": [[float(recall[i]), float(precision[i])] for i in vertices],
    }


def environment_info():
    cpu = platform.processor() or platform.machine()
    if platform.system() == "Windows":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return {
        "cpu": cpu,
        "os": "Windows 11",
        "python": platform.python_version(),
        "libraries": {
            library: version(library)
            for library in ("numpy", "scipy", "pandas", "scikit-learn", "imbalanced-learn",
                            "threadpoolctl", "ctgan", "torch")
        },
        "threadpools": [
            {key: pool[key] for key in ("internal_api", "version", "num_threads")}
            for pool in threadpool_info()
        ],
    }


def publish(report, *, save_report=True):
    generated = ROOT / "document" / "generated"
    generated.mkdir(exist_ok=True)
    outputs = export_results(report)
    if save_report:
        serialized = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
        outputs["results.json"] = (serialized + "\n").encode("utf-8")
    staged = {}
    try:
        # Stage in the destination directory so Windows files inherit its permissions.
        for name, content in outputs.items():
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=generated, delete=False,
            ) as temporary:
                staged[name] = Path(temporary.name)
                temporary.write(content)
        for name, path in staged.items():
            path.replace(generated / name)
    finally:
        for path in staged.values():
            path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "creditcard.csv")
    parser.add_argument("--export-only", action="store_true", help="Export the saved results without training.")
    args = parser.parse_args()
    if args.export_only:
        saved = ROOT / "document" / "generated" / "results.json"
        if not saved.is_file():
            parser.error(f"Saved experiment results are missing: {saved}")
        publish(json.loads(saved.read_text(encoding="utf-8")), save_report=False)
        print("Updated CSV tables and vector figures in document/generated", flush=True)
        return
    if not args.data.is_file():
        parser.error(f"Dataset missing: {args.data}. See README.md for the download link.")

    with args.data.open("rb") as data_file:
        checksum = hashlib.file_digest(data_file, "sha256").hexdigest()
    partitions, counts = load_partitions(args.data)
    os.environ["LOKY_MAX_CPU_COUNT"] = "1"
    torch.set_num_threads(1)
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.filterwarnings("error", category=ConvergenceWarning)
        environment = environment_info()
        results = [evaluate_model(code, partitions) for code in MODELS]
    publish({
        "dataset_sha256": checksum,
        "seed": SEED,
        "timing_repeats": TIMING_REPEATS,
        "environment": environment,
        "partitions": counts,
        "results": results,
    })
    print("Updated results.json, CSV tables and vector figures in document/generated", flush=True)


if __name__ == "__main__":
    main()
