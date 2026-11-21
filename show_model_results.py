
import json
import csv
from pathlib import Path

# Project root = folder where this script is located
ROOT = Path(__file__).resolve().parent

SKIP_DIRS = {
    ".git", "node_modules", "venv", ".venv",
    "__pycache__", "dataset"
}

# Find metric-related JSON files
json_files = []

for path in ROOT.rglob("*.json"):
    if any(part in SKIP_DIRS for part in path.parts):
        continue

    name = path.name.lower()

    if any(word in name for word in [
        "metric", "result", "metadata", "comparison"
    ]):
        json_files.append(path)


def get_number(data, keys):
    for key in keys:
        value = data.get(key)

        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return value

    return None


def percentage(value):
    if value is None:
        return "-"

    if 0 <= value <= 1.5:
        value *= 100

    return round(value, 2)


def extract_metrics(data):
    if not isinstance(data, dict):
        return None

    # Support classification_report structure
    report = data.get("classification_report")

    if isinstance(report, dict):
        macro = report.get("macro avg", {})
        weighted = report.get("weighted avg", {})

        return {
            "accuracy": get_number(report, ["accuracy"]),
            "precision": get_number(macro, ["precision"]),
            "recall": get_number(macro, ["recall"]),
            "f1": get_number(macro, ["f1-score", "f1_score"]),
            "balanced_accuracy": get_number(
                data, ["balanced_accuracy", "balanced_acc"]
            ),
            "roc_auc": get_number(
                data, ["roc_auc", "roc_auc_score", "auc"]
            )
        }

    # Support direct evaluation metric structures
    accuracy = get_number(data, [
        "accuracy", "test_accuracy", "test_acc"
    ])

    precision = get_number(data, [
        "macro_precision", "precision_macro", "precision"
    ])

    recall = get_number(data, [
        "macro_recall", "recall_macro", "recall"
    ])

    f1 = get_number(data, [
        "macro_f1", "macro_f1_score",
        "f1_score", "f1", "f1-score"
    ])

    balanced = get_number(data, [
        "balanced_accuracy", "balanced_acc"
    ])

    auc = get_number(data, [
        "roc_auc", "roc_auc_score", "auc"
    ])

    if all(v is None for v in [
        accuracy, precision, recall, f1, balanced, auc
    ]):
        return None

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "balanced_accuracy": balanced,
        "roc_auc": auc
    }


def walk_json(data, file_name, path_parts, rows):
    if isinstance(data, dict):

        metrics = extract_metrics(data)

        if metrics:
            ignored = {
                "metrics", "test_metrics", "classification_report",
                "results", "models", "model_comparison"
            }

            names = [
                str(part) for part in path_parts
                if str(part).lower() not in ignored
            ]

            model_name = names[-1] if names else file_name

            # Ignore generic metric containers as model names
            if model_name.lower() in ignored:
                model_name = file_name

            rows.append({
                "Model": model_name,
                **metrics,
                "Source": file_name
            })

        for key, value in data.items():
            if isinstance(value, (dict, list)):
                walk_json(value, file_name, path_parts + [key], rows)

    elif isinstance(data, list):
        for index, value in enumerate(data):
            if isinstance(value, (dict, list)):
                walk_json(
                    value, file_name, path_parts + [str(index)], rows
                )


rows = []

for file in json_files:
    try:
        with open(file, "r", encoding="utf-8") as f:
            data = json.load(f)

        walk_json(data, file.name, [], rows)

    except Exception as error:
        print(f"Could not read {file.name}: {error}")


# Remove exact duplicate records
unique_rows = []
seen = set()

for row in rows:
    key = tuple(str(row.get(k)) for k in [
        "Model", "accuracy", "precision", "recall",
        "f1", "balanced_accuracy", "roc_auc", "Source"
    ])

    if key not in seen:
        seen.add(key)
        unique_rows.append(row)


columns = [
    "Model", "accuracy", "precision", "recall",
    "f1", "balanced_accuracy", "roc_auc", "Source"
]

# Display formatted table
print("\nMODEL PERFORMANCE COMPARISON")
print("=" * 125)

header = (
    f"{'Model':<30}"
    f"{'Accuracy':>12}"
    f"{'Precision':>12}"
    f"{'Recall':>12}"
    f"{'F1 Score':>12}"
    f"{'Balanced Acc':>14}"
    f"{'ROC-AUC':>12}"
)

print(header)
print("-" * 125)

for row in unique_rows:
    values = [
        percentage(row.get("accuracy")),
        percentage(row.get("precision")),
        percentage(row.get("recall")),
        percentage(row.get("f1")),
        percentage(row.get("balanced_accuracy")),
        percentage(row.get("roc_auc"))
    ]

    print(
        f"{row['Model']:<30}"
        f"{values[0]:>12}"
        f"{values[1]:>12}"
        f"{values[2]:>12}"
        f"{values[3]:>12}"
        f"{values[4]:>14}"
        f"{values[5]:>12}"
    )

print("=" * 125)
print(f"\nTotal metric records found: {len(unique_rows)}")

# Save results to CSV
output_file = ROOT / "model_performance_comparison.csv"

with open(output_file, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()

    for row in unique_rows:
        formatted = row.copy()

        for key in [
            "accuracy", "precision", "recall", "f1",
            "balanced_accuracy", "roc_auc"
        ]:
            formatted[key] = percentage(row.get(key))

        writer.writerow(formatted)

print(f"CSV saved at: {output_file}")
