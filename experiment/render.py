"""Export tabular data and vector figures for the experiment report."""

import csv
from io import BytesIO, StringIO

from matplotlib.figure import Figure


def csv_data(headers, rows, delimiter=","):
    buffer = StringIO(newline="")
    writer = csv.writer(buffer, delimiter=delimiter, lineterminator="\n")
    writer.writerow(headers)
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def summary_values(report):
    rows = {row["code"]: row for row in report["results"]}
    best_f1 = max(rows.values(), key=lambda row: row["f1"])
    best_ap = max(rows.values(), key=lambda row: row["ap"])
    best_pr_auc = max(rows.values(), key=lambda row: row["pr_auc"])
    best_recall = max(rows.values(), key=lambda row: (row["recall"], row["precision"]))
    best_precision = max(rows.values(), key=lambda row: row["precision"])
    fastest = min(rows.values(), key=lambda row: row["medians"]["total"])
    widest_gap = max(rows.values(), key=lambda row: row["ap_gap"])
    environment = report["environment"]
    positive = report["partitions"]["test"]["positive"]
    values = {
        "cpu": environment["cpu"],
        "os": environment["os"],
        "python": environment["python"],
        "libraries": ", ".join(f"{key} {value}" for key, value in environment["libraries"].items()),
        "seed": report["seed"],
        "test_positive": positive,
        "recall_step": 100 / positive,
        "fastest": fastest["code"],
        "fastest_time": fastest["medians"]["total"],
        "dataset_hash_first": report["dataset_sha256"][:32],
        "dataset_hash_last": report["dataset_sha256"][32:],
    }
    for name, row, keys in (
        ("best_f1", best_f1, ("code", "f1")),
        ("best_ap", best_ap, ("code", "ap")),
        ("best_pr_auc", best_pr_auc, ("code", "pr_auc")),
        ("best_recall", best_recall, ("code", "tp", "fp")),
        ("best_precision", best_precision, ("code", "precision", "fp")),
        ("widest_gap", widest_gap, ("code", "ap_gap")),
        ("baseline", rows["К0"], ("tp", "fp", "f1", "ap")),
        ("smote", rows["К2"], ("precision", "recall", "f1", "ap", "fp")),
        ("adasyn", rows["К5"], ("precision", "recall", "f1", "fp")),
    ):
        values.update({f"{name}_{key}": row[key] for key in keys})
    for name, code in (("rus", "К1"), ("smote", "К2")):
        values[f"{name}_size"] = rows[code]["training_negative"] + rows[code]["training_positive"]
    for name, code in (("ros", "К6"), ("ctgan", "К7"), ("tvae", "К8")):
        values[f"{name}_f1"] = rows[code]["f1"]
        values[f"{name}_preparation"] = rows[code]["medians"]["preparation"]
    return values


def pr_figure(results, prevalence):
    styles = [
        ("#2455a4", "-", "o"), ("#b32626", "--", "s"), ("#00796b", "-.", "^"),
        ("#804da4", ":", "D"), ("#c26800", "-", "o"), ("#874b36", ":", "s"),
        ("#00758a", "--", "^"), ("#ae1675", "-", "x"), ("#222222", "-.", "+"),
    ]
    figure = Figure(figsize=(6.3, 3.2), layout="constrained")
    axis = figure.subplots()
    for row, (color, line, marker) in zip(results, styles, strict=True):
        recall, precision = zip(*row["pr_curve"])
        axis.plot(
            recall, precision, color=color, linestyle=line, marker=marker,
            markersize=3, markevery=max(1, len(recall) // 15), linewidth=1,
            label=row["code"],
        )
    axis.axhline(prevalence, color="black", linestyle="--", linewidth=0.8, label="Доля класса 1")
    axis.set(xlabel="Полнота", ylabel="Точность", xlim=(0, 1), ylim=(0, 1.02))
    axis.grid(alpha=0.3)
    axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=4, frameon=False, fontsize=8)
    return figure


def time_figure(results):
    figure = Figure(figsize=(5.2, 2.2), layout="constrained")
    axis = figure.subplots()
    axis.plot(
        [row["code"] for row in results],
        [row["medians"]["total"] for row in results],
        color="#00796b", marker="o", linestyle="none", markersize=4,
    )
    axis.set(xlabel="Конфигурация", ylabel="Суммарное время, с", yscale="log")
    axis.grid(alpha=0.3)
    return figure


def export_results(report):
    results = report["results"]
    partitions = report["partitions"]
    split_rows = []
    for key, label in (("train", "Обучение"), ("validation", "Валидация"), ("test", "Тест")):
        negative = partitions[key]["negative"]
        positive = partitions[key]["positive"]
        total = negative + positive
        split_rows.append((label, negative, positive, total, 100 * positive / total))

    outputs = {"split.csv": csv_data(("split", "negative", "positive", "total", "positive_pct"), split_rows)}
    for file_name, keys in (
        ("quality", ("threshold", "precision", "recall", "f1", "pr_auc", "ap")),
        ("errors", ("tp", "fp", "fn", "tn")),
        ("training", ("training_negative", "training_positive")),
    ):
        columns = ("code", *keys)
        outputs[f"{file_name}.csv"] = csv_data(columns, ([row[key] for key in columns] for row in results))
    outputs["extra.csv"] = csv_data(
        ("code", "fpr_pct", "mcc", "roc_auc"),
        ((row["code"], 100 * row["fpr"], row["mcc"], row["roc_auc"]) for row in results),
    )
    stages = ("preparation", "fit", "total")
    outputs["timing.csv"] = csv_data(
        ("code", *stages), ([row["code"]] + [row["medians"][key] for key in stages] for row in results),
    )
    gap_keys = ("ap_train", "ap_validation", "ap_gap")
    outputs["stability.csv"] = csv_data(
        ("code", *gap_keys, "f1_seed43", "f1_seed44"),
        ([row["code"]] + [row[key] for key in gap_keys]
         + [row["seed_checks"][seed]["f1"] for seed in ("43", "44")] for row in results),
    )
    outputs["summary.csv"] = csv_data(("key", "value"), summary_values(report).items(), delimiter=";")

    test = partitions["test"]
    prevalence = test["positive"] / (test["positive"] + test["negative"])
    for name, figure in (("pr-curve", pr_figure(results, prevalence)), ("timing", time_figure(results))):
        # Both files come from the same figure. pdfLaTeX embeds the vector PDF.
        for file_format in ("svg", "pdf"):
            with BytesIO() as buffer:
                figure.savefig(buffer, format=file_format)
                outputs[f"{name}.{file_format}"] = buffer.getvalue()
    return outputs
