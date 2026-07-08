"""
Project 2: Data Classification Using AI
DecodeLabs Industrial Training Kit - AI Track

Goal
----
Build a basic supervised-learning classification model on a small,
well-known dataset (Iris) using the IPO (Input -> Process -> Output)
framework covered in the training deck:

    INPUT   : Load the Iris dataset, inspect it, scale the features.
    PROCESS : Shuffle + train/test split, train a K-Nearest Neighbors
              classifier, and sweep K to find the "elbow" (optimal K).
    OUTPUT  : Confusion matrix, accuracy, precision, recall, F1-score,
              and a couple of explanatory plots.

This single script reproduces every stage shown in the slides:
  - "The Master Blueprint: IPO Framework"
  - "The Gatekeeper Rule: Scaling"
  - "Structural Integrity: The Split"
  - "The Algorithm: K-Nearest Neighbors"
  - "Tuning the Engine: Choosing K"
  - "The Workflow: scikit-learn" (instantiate -> fit -> predict)
  - "Output Validation" / "The Diagnostic Tool: Confusion Matrix"
  - "Strategic Trade-offs" (Precision vs Recall vs F1)

Usage
-----
    python iris_classifier.py                 # run with sensible defaults
    python iris_classifier.py --k 5            # force a specific K
    python iris_classifier.py --test-size 0.3   # change the split ratio
    python iris_classifier.py --no-plots        # skip saving PNGs

Author: Saroop (DecodeLabs AI Track - Project 2)
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")  # headless-safe backend for saving PNGs
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

OUTPUT_DIR = Path(__file__).parent / "outputs"


@dataclass
class PipelineResult:
    """Container for everything the pipeline produces, so it's easy to
    inspect programmatically (e.g. from a notebook or a test file)."""

    best_k: int
    accuracy: float
    precision: float
    recall: float
    f1: float
    confusion: np.ndarray
    report: str
    k_sweep: dict[int, float] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# INPUT: load + understand the dataset
# --------------------------------------------------------------------------- #
def load_dataset():
    """Load the Iris benchmark dataset (150 samples, 4 features, 3 classes)."""
    iris = load_iris()
    X, y = iris.data, iris.target
    feature_names = iris.feature_names
    target_names = iris.target_names
    return X, y, feature_names, target_names


def describe_dataset(X, y, feature_names, target_names) -> str:
    """Human-readable summary, mirroring the 'Raw Material' slide."""
    lines = [
        "Dataset: Iris",
        f"Samples: {X.shape[0]}",
        f"Features ({X.shape[1]}): {', '.join(feature_names)}",
        f"Classes ({len(target_names)}): {', '.join(target_names)}",
        f"Class balance: {np.bincount(y).tolist()} (samples per class)",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# PROCESS: split, scale, train, tune K
# --------------------------------------------------------------------------- #
def split_and_scale(X, y, test_size: float = 0.2, random_state: int = 42):
    """Shuffle + split into train/test, then apply StandardScaler.

    The scaler is fit ONLY on the training data and then used to
    transform both train and test sets -- this avoids leaking test-set
    statistics into training, per the 'Gatekeeper Rule' slide.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, shuffle=True, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def find_optimal_k(X_train, y_train, X_test, y_test, k_max: int = 20) -> dict[int, float]:
    """Sweep K from 1..k_max and record the error rate at each K, to find
    the 'elbow' point, exactly like the 'Tuning the Engine' slide."""
    errors: dict[int, float] = {}
    for k in range(1, k_max + 1):
        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        errors[k] = 1.0 - accuracy_score(y_test, preds)
    return errors


def train_knn(X_train, y_train, k: int) -> KNeighborsClassifier:
    """INSTANTIATE -> FIT, the scikit-learn workflow from the slides."""
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    return model


# --------------------------------------------------------------------------- #
# OUTPUT: predict + validate
# --------------------------------------------------------------------------- #
def evaluate(model: KNeighborsClassifier, X_test, y_test, target_names) -> dict:
    """PREDICT -> score with the full diagnostic toolkit: confusion
    matrix, accuracy, precision, recall, F1 (macro-averaged, since we
    have 3 balanced classes)."""
    preds = model.predict(X_test)

    return {
        "predictions": preds,
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds, average="macro"),
        "recall": recall_score(y_test, preds, average="macro"),
        "f1": f1_score(y_test, preds, average="macro"),
        "confusion": confusion_matrix(y_test, preds),
        "report": classification_report(y_test, preds, target_names=target_names),
    }


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def plot_elbow(k_sweep: dict[int, float], best_k: int, out_path: Path) -> None:
    ks = list(k_sweep.keys())
    errors = list(k_sweep.values())

    plt.figure(figsize=(8, 5))
    plt.plot(ks, errors, marker="o", linewidth=1.5)
    plt.axvline(best_k, color="orange", linestyle="--", label=f"Chosen K = {best_k}")
    plt.title("Tuning the Engine: Error Rate vs K")
    plt.xlabel("K value")
    plt.ylabel("Error rate (1 - accuracy)")
    plt.xticks(ks)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_confusion_matrix(cm: np.ndarray, target_names, out_path: Path) -> None:
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.colorbar()
    ticks = np.arange(len(target_names))
    plt.xticks(ticks, target_names, rotation=45)
    plt.yticks(ticks, target_names)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_feature_scatter(X, y, feature_names, target_names, out_path: Path) -> None:
    """Sepal length vs petal width scatter, echoing the 'Architectural
    Paradigms' slide (feature_01 / feature_02 data points)."""
    plt.figure(figsize=(7, 5))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for class_idx, name in enumerate(target_names):
        mask = y == class_idx
        plt.scatter(
            X[mask, 0], X[mask, 3], label=name, color=colors[class_idx], alpha=0.7, edgecolor="k"
        )
    plt.xlabel(feature_names[0])
    plt.ylabel(feature_names[3])
    plt.title("Iris Feature Space (Sepal Length vs Petal Width)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run_pipeline(
    test_size: float = 0.2,
    k: int | None = None,
    k_max: int = 20,
    random_state: int = 42,
    make_plots: bool = True,
    output_dir: Path = OUTPUT_DIR,
) -> PipelineResult:
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---- INPUT ----
    X, y, feature_names, target_names = load_dataset()
    summary = describe_dataset(X, y, feature_names, target_names)
    print("=" * 60)
    print("INPUT: Dataset Overview")
    print("=" * 60)
    print(summary)

    X_train, X_test, y_train, y_test, scaler = split_and_scale(
        X, y, test_size=test_size, random_state=random_state
    )
    print(f"\nTrain samples: {X_train.shape[0]} | Test samples: {X_test.shape[0]}")

    # ---- PROCESS ----
    print("\n" + "=" * 60)
    print("PROCESS: Tuning K (elbow search)")
    print("=" * 60)
    k_sweep = find_optimal_k(X_train, y_train, X_test, y_test, k_max=k_max)
    if k is not None:
        best_k = k
    else:
        # As the slides note, K=1 tends to overfit to noise, so when
        # picking automatically we prefer the smallest K >= 3 that
        # achieves the lowest error rate, breaking ties toward stability.
        candidates = {kk: err for kk, err in k_sweep.items() if kk >= 3} or k_sweep
        best_k = min(candidates, key=candidates.get)
    print(f"Optimal K selected: {best_k}  (error rate={k_sweep[best_k]:.4f})")

    model = train_knn(X_train, y_train, best_k)

    # ---- OUTPUT ----
    print("\n" + "=" * 60)
    print("OUTPUT: Validation")
    print("=" * 60)
    results = evaluate(model, X_test, y_test, target_names)

    print(f"Accuracy : {results['accuracy']:.4f}")
    print(f"Precision: {results['precision']:.4f}  (macro-avg)")
    print(f"Recall   : {results['recall']:.4f}  (macro-avg)")
    print(f"F1 Score : {results['f1']:.4f}  (macro-avg)")
    print("\nConfusion Matrix:")
    print(results["confusion"])
    print("\nFull classification report:")
    print(results["report"])

    if make_plots:
        plot_elbow(k_sweep, best_k, output_dir / "elbow_curve.png")
        plot_confusion_matrix(results["confusion"], target_names, output_dir / "confusion_matrix.png")
        plot_feature_scatter(X, y, feature_names, target_names, output_dir / "feature_scatter.png")
        print(f"\nPlots saved to: {output_dir.resolve()}")

    # Save a machine-readable results file too
    metrics_path = output_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(
            {
                "best_k": best_k,
                "accuracy": results["accuracy"],
                "precision": results["precision"],
                "recall": results["recall"],
                "f1": results["f1"],
                "confusion_matrix": results["confusion"].tolist(),
                "k_sweep_error_rates": k_sweep,
            },
            f,
            indent=2,
        )
    print(f"Metrics saved to: {metrics_path.resolve()}")

    return PipelineResult(
        best_k=best_k,
        accuracy=results["accuracy"],
        precision=results["precision"],
        recall=results["recall"],
        f1=results["f1"],
        confusion=results["confusion"],
        report=results["report"],
        k_sweep=k_sweep,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Project 2: Data Classification Using AI (KNN on Iris)")
    parser.add_argument("--test-size", type=float, default=0.2, help="Fraction of data held out for testing (default: 0.2)")
    parser.add_argument("--k", type=int, default=None, help="Force a specific K instead of auto-selecting the elbow")
    parser.add_argument("--k-max", type=int, default=20, help="Max K to sweep when searching for the elbow (default: 20)")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed for reproducibility (default: 42)")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating PNG plots")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(
        test_size=args.test_size,
        k=args.k,
        k_max=args.k_max,
        random_state=args.random_state,
        make_plots=not args.no_plots,
    )
