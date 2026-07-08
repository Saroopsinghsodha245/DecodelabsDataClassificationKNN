# Project 2: Data Classification Using AI
**DecodeLabs Industrial Training Kit — AI Track (Batch 2026)**

## Goal
Build a basic classification model using a small dataset, proving the
ability to load data, split it into train/test sets, and apply a
supervised classification algorithm — the core skills required before
moving on to neural networks.

## Approach: the IPO Framework
This project follows the exact pipeline outlined in the training deck:

| Stage | What happens |
|---|---|
| **Input** | Load the Iris dataset (150 samples, 4 features, 3 balanced classes) and scale features with `StandardScaler` (mean = 0, variance = 1) |
| **Process** | Shuffle + split into train/test sets, sweep K to find the "elbow", then train a `KNeighborsClassifier` |
| **Output** | Confusion matrix, accuracy, precision, recall, and F1-score (macro-averaged) |

## Why Iris + KNN?
- **Iris** is the standard benchmark dataset for classification: 150
  samples, 4 numeric features (sepal/petal length & width), 3 flower
  species (setosa, versicolor, virginica), perfectly balanced (50 per
  class).
- **K-Nearest Neighbors (KNN)** is the simplest supervised classifier
  to reason about — the "Proximity Principle": similar things exist
  close together in feature space. It requires no complex training,
  just memorizing the scaled training points and voting among the K
  closest neighbors at prediction time.

## Project Structure
```
DataClassification_KNN/
├── iris_classifier.py      # Full pipeline (run this)
├── notebook.ipynb          # Same pipeline, notebook format
├── requirements.txt        # pip dependencies
├── README.md                # This file
└── outputs/                 # Generated on each run
    ├── elbow_curve.png       # Error rate vs K (finding the optimal K)
    ├── confusion_matrix.png  # TP/FP/FN/TN breakdown
    ├── feature_scatter.png   # Iris feature space visualization
    └── metrics.json          # All metrics in machine-readable form
```

## How to Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the pipeline with defaults (80/20 split, auto-selected K):
   ```bash
   python iris_classifier.py
   ```

3. Optional flags:
   ```bash
   python iris_classifier.py --k 5              # force a specific K
   python iris_classifier.py --test-size 0.3     # change split ratio
   python iris_classifier.py --k-max 15          # narrower K sweep
   python iris_classifier.py --no-plots           # skip PNG generation
   ```

Or open `notebook.ipynb` in Jupyter for a cell-by-cell walkthrough with
inline plots.

## Key Design Decisions

- **Stratified split**: `train_test_split(..., stratify=y)` keeps the
  3 classes balanced in both the train and test sets, avoiding the
  "accuracy mirage" problem the deck warns about with imbalanced data.
- **Scale AFTER splitting**: `StandardScaler` is `fit` only on the
  training data, then applied to both train and test — this prevents
  test-set information from leaking into training (the "Gatekeeper
  Rule").
- **K selection avoids K=1**: sweeping K from 1–20 almost always shows
  K=1 with the lowest *training-adjacent* error, but the deck itself
  flags K=1 as prone to overfitting on noise. This project auto-selects
  the best K from K≥3 by default (still overridable with `--k`).
- **Macro-averaged metrics**: since all 3 Iris classes are balanced,
  macro-averaging precision/recall/F1 gives each class equal weight,
  matching the "Strategic Trade-offs" slide's precision/recall
  discussion.

## Sample Results (K=7, 80/20 split, seed=42)

| Metric | Score |
|---|---|
| Accuracy | 0.9667 |
| Precision (macro) | 0.9697 |
| Recall (macro) | 0.9667 |
| F1-score (macro) | 0.9666 |

Confusion matrix:
```
              Predicted
              setosa  versicolor  virginica
Actual setosa    10        0          0
       versicolor 0       10          0
       virginica  0        1          9
```

Only one virginica sample was misclassified as versicolor — the two
most visually similar species in the dataset, which is exactly what
you'd expect from a well-behaved KNN model.

## Next Steps (per the deck's "Emerging Horizons")
This tabular-data pipeline is the foundation. From here, the natural
progression is toward deep learning and CNNs for unstructured data
like images.
