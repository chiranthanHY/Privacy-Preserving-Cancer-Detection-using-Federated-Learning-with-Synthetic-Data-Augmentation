"""
ml/plot_results.py
Shree Gowda — Comparison Charts

Reads results/all_metrics.json (from evaluate.py) and generates:
  1. comparison.png         — accuracy/precision/recall/F1 grouped bar chart (3 models)
  2. f1_per_class.png       — per-class F1 grouped bar chart
  3. confusion_matrices.png — confusion matrix heatmap for each model
  4. fl_rounds.png          — FL accuracy-per-round line chart vs centralized baseline
"""
import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

_ML_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_ML_DIR)
DATA_DIR = os.path.join(_ROOT, "data")
RESULTS_DIR = os.path.join(_ROOT, "results")

MODEL_LABELS = {
    "centralized": "Centralized",
    "federated": "Federated (Plain)",
    "federated_augmented": "Federated + Augmented",
}

# Set global seaborn styling for premium look
sns.set_theme(style="whitegrid")
plt.rcParams.update({"font.size": 12, "axes.titlesize": 16, "axes.labelsize": 14})


def load_metrics():
    path = os.path.join(RESULTS_DIR, "all_metrics.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found — run ml/evaluate.py first")
    with open(path) as f:
        return json.load(f)


def load_class_names():
    with open(os.path.join(DATA_DIR, "class_map.json")) as f:
        class_map = json.load(f)
    return [class_map[str(i)].replace(".", " ").title() for i in range(len(class_map))]


def plot_comparison(all_metrics):
    models = list(all_metrics.keys())
    metric_keys = ["accuracy", "precision", "recall", "f1"]

    x = np.arange(len(metric_keys))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = sns.color_palette("Set2", len(models))
    
    for i, model in enumerate(models):
        values = [all_metrics[model][k] for k in metric_keys]
        offset = (i - len(models)/2 + 0.5) * width
        bars = ax.bar(x + offset, values, width, label=MODEL_LABELS.get(model, model), color=colors[i])
        ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=10)

    ax.set_xticks(x)
    ax.set_xticklabels([k.capitalize() for k in metric_keys], fontweight='bold')
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title("Final Model Comparison", pad=15, fontweight='bold')
    ax.legend(loc='upper right', bbox_to_anchor=(1, 1.05))
    
    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "comparison.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  ✓ {out}")


def plot_f1_per_class(all_metrics, class_names):
    models = list(all_metrics.keys())
    x = np.arange(len(class_names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = sns.color_palette("Set2", len(models))

    for i, model in enumerate(models):
        values = [all_metrics[model]["per_class"][c.lower().replace(" ", ".")]['f1'] if c.lower().replace(" ", ".") in all_metrics[model]["per_class"] else all_metrics[model]["per_class"][list(all_metrics[model]["per_class"].keys())[idx]]["f1"] for idx, c in enumerate(class_names)]
        offset = (i - len(models)/2 + 0.5) * width
        bars = ax.bar(x + offset, values, width, label=MODEL_LABELS.get(model, model), color=colors[i])
        ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=10)

    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=15, ha="right", fontweight='bold')
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("F1 Score")
    ax.set_title("Per-Class F1 Score (Minority Class Performance)", pad=15, fontweight='bold')
    ax.legend(loc='upper right', bbox_to_anchor=(1, 1.05))
    
    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "f1_per_class.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  ✓ {out}")


def plot_confusion_matrices(all_metrics, class_names):
    models = list(all_metrics.keys())
    fig, axes = plt.subplots(1, len(models), figsize=(7 * len(models), 6))
    if len(models) == 1:
        axes = [axes]

    for ax, model in zip(axes, models):
        cm = np.array(all_metrics[model]["confusion_matrix"])
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=class_names, yticklabels=class_names, ax=ax,
            annot_kws={"size": 14, "weight": "bold"}
        )
        ax.set_title(MODEL_LABELS.get(model, model), pad=15, fontweight='bold')
        ax.set_xlabel("Predicted Class", fontweight='bold')
        ax.set_ylabel("Actual Class", fontweight='bold')
        ax.tick_params(axis="x", rotation=25)
        ax.tick_params(axis="y", rotation=0)

    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "confusion_matrices.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  ✓ {out}")


def _extract_round_accuracies(fl_data):
    evaluate_metrics = fl_data.get("evaluate_metrics")
    if isinstance(evaluate_metrics, dict) and evaluate_metrics:
        pairs = []
        for round_str, vals in evaluate_metrics.items():
            if isinstance(vals, dict) and "eval_acc" in vals:
                try:
                    pairs.append((int(round_str), float(vals["eval_acc"])))
                except (ValueError, TypeError):
                    continue
        pairs.sort(key=lambda p: p[0])
        if pairs:
            return pairs

    round_metrics = fl_data.get("round_metrics")
    if isinstance(round_metrics, list) and round_metrics:
        pairs = []
        for item in round_metrics:
            if isinstance(item, dict):
                r = item.get("round")
                acc = item.get("test_accuracy", item.get("eval_acc", item.get("accuracy")))
                if r is not None and acc is not None:
                    try:
                        pairs.append((int(r), float(acc)))
                    except (ValueError, TypeError):
                        continue
        pairs.sort(key=lambda p: p[0])
        if pairs:
            return pairs

    legacy = fl_data.get("final_metrics", {}).get("evaluate", {}).get("eval_acc")
    if isinstance(legacy, list) and legacy:
        if isinstance(legacy[0], (list, tuple)):
            return [(int(r), float(v)) for r, v in legacy]
        return list(enumerate(legacy, start=1))
    return []


def plot_fl_rounds(all_metrics):
    """Line chart of FL accuracy per round, with baselines as horizontal lines."""
    fig, ax = plt.subplots(figsize=(10, 6))

    centralized_acc = all_metrics.get("centralized", {}).get("accuracy")
    if centralized_acc is not None:
        ax.axhline(centralized_acc, color="#e74c3c", linestyle="--", linewidth=2,
                    label=f"Centralized Ceiling ({centralized_acc:.2%})")

    federated_plain_acc = all_metrics.get("federated", {}).get("accuracy")
    if federated_plain_acc is not None:
        ax.axhline(federated_plain_acc, color="#95a5a6", linestyle="--", linewidth=2,
                    label=f"Plain FL Baseline ({federated_plain_acc:.2%})")

    path = os.path.join(RESULTS_DIR, "fl_augmented_metrics.json")
    if os.path.exists(path):
        with open(path) as f:
            fl_data = json.load(f)
        pairs = _extract_round_accuracies(fl_data)
        if pairs:
            rounds = [r for r, _ in pairs]
            values = [v for _, v in pairs]
            ax.plot(rounds, values, marker="o", markersize=8, linewidth=3, 
                    color="#2980b9", label=f"Federated + Augmented (Ends at {values[-1]:.2%})")
            print(f"  ✓ fl_rounds: plotted {len(pairs)} rounds for Augmented model")

    ax.set_xlabel("Federated Learning Round", fontweight='bold')
    ax.set_ylabel("Evaluation Accuracy", fontweight='bold')
    ax.set_title("Augmented Federated Learning Curve vs Baselines", pad=15, fontweight='bold')
    ax.legend(loc="lower right", frameon=True, framealpha=0.9, shadow=True)
    
    # Improve grid
    ax.grid(True, linestyle=":", alpha=0.6)
    
    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "fl_rounds.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  ✓ {out}")


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    all_metrics = load_metrics()
    class_names = load_class_names()

    print("Generating beautifully formatted charts...")
    plot_comparison(all_metrics)
    plot_f1_per_class(all_metrics, class_names)
    plot_confusion_matrices(all_metrics, class_names)
    plot_fl_rounds(all_metrics)
    print("\n✅  plot_results.py finished. Charts saved to results/")


if __name__ == "__main__":
    main()

