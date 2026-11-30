"""Run the car evaluation and handwritten digits experiments and export report tables."""

import argparse
from html import escape
import re
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_digits
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, classification_report, cohen_kappa_score, confusion_matrix,
    f1_score, precision_score, recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import CategoricalNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from threadpoolctl import threadpool_limits

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Categories run from lowest to highest for each column.
CATEGORY_ORDER = {
    "feat1": ["low", "med", "high", "vhigh"],
    "feat2": ["low", "med", "high", "vhigh"],
    "feat3": ["2", "3", "4", "5more"],
    "feat4": ["2", "4", "more"],
    "feat5": ["small", "med", "big"],
    "feat6": ["low", "med", "high"],
    "class": ["unacc", "acc", "good", "vgood"],
}


def preprocess(csv_path):
    data = pd.read_csv(csv_path, dtype="string")
    data.columns = data.columns.str.strip().str.lower()
    data = data[list(CATEGORY_ORDER)].copy()
    original_rows = len(data)

    for column, categories in CATEGORY_ORDER.items():
        values = data[column].str.strip().str.lower().replace("", pd.NA)
        unexpected = values[values.notna() & ~values.isin(categories)].unique()
        if len(unexpected):
            raise ValueError(f"Unexpected values in {column}: {list(unexpected)}")
        data[column] = pd.Categorical(values, categories=categories, ordered=True)

    data = data.dropna().drop_duplicates()
    if data.empty:
        raise ValueError("No complete rows remain after preprocessing.")
    print(f"Kept {len(data):,} of {original_rows:,} rows.")
    return data


def plot_histograms(data, output_dir):
    # For categorical data, use one bar per category rather than numeric bins.
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), layout="constrained")
    for column, ax in zip(data.columns, axes.flat):
        counts = data[column].value_counts(sort=False)
        bars = ax.bar(counts.index, counts.values, color="#367D87")
        ax.bar_label(bars, padding=3, fontsize=9)
        ax.set(title=column, ylabel="Count")
        ax.margins(y=0.18)
    axes.flat[-1].axis("off")
    fig.suptitle("Category frequencies after preprocessing", fontsize=16)
    fig.savefig(output_dir / "histograms.png", dpi=180)
    plt.close(fig)


def plot_correlations(data, output_dir):
    # Encode category order for Spearman rank correlation.
    codes = pd.DataFrame({column: data[column].cat.codes for column in data})
    correlation = codes.corr(method="spearman")

    fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
    sns.heatmap(
        correlation, annot=True, fmt=".2f", cmap="vlag", center=0,
        vmin=-1, vmax=1, square=True, linewidths=0.5,
        cbar_kws={"label": "Spearman rank correlation"}, ax=ax,
    )
    ax.set_title("Spearman correlation matrix")
    fig.savefig(output_dir / "correlation_matrix.png", dpi=180)
    plt.close(fig)


def classification_metrics(y_true, y_pred):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Macro precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Macro recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "Macro F1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "Cohen's kappa": cohen_kappa_score(y_true, y_pred),
    }


def plot_results(results, matrices, labels, output_path):
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), layout="constrained")
    grid = axes[0, 0].get_gridspec()
    for ax in axes[0]:
        ax.remove()
    scores_ax = fig.add_subplot(grid[0, :])
    results.T.plot.bar(
        ax=scores_ax, rot=0, color=["#167D8D", "#D08C37", "#7166A8"],
    )
    scores_ax.set(ylim=(0, 1.05), ylabel="Score", title="Out-of-fold classification metrics")
    scores_ax.legend(loc="lower right")
    scores_ax.grid(axis="y", alpha=0.2)
    for ax, (name, counts) in zip(axes[1], matrices.items()):
        proportions = counts / counts.sum(axis=1, keepdims=True)
        sns.heatmap(
            proportions, annot=counts, fmt="d", cmap="Blues", vmin=0, vmax=1,
            xticklabels=labels, yticklabels=labels, square=True, cbar=False, ax=ax,
        )
        ax.set(title=name, xlabel="Predicted class", ylabel="Actual class")
        ax.tick_params(axis="y", labelrotation=0)
    fig.suptitle("Classifier comparison", fontsize=16)
    fig.supxlabel("Confusion matrices show counts. Color indicates the share of each actual class.")
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def evaluate_cars(csv_path, output, tables):
    data = preprocess(csv_path)
    plot_histograms(data, output)
    plot_correlations(data, output)
    tables["Car category order"] = pd.DataFrame([
        (column, ", ".join(categories)) for column, categories in CATEGORY_ORDER.items()
    ], columns=["Column", "Category order"]).set_index("Column")
    y = data.pop("class")
    X = data.apply(lambda column: column.cat.codes)
    labels = CATEGORY_ORDER["class"]
    tables["Car class distribution"] = pd.DataFrame({
        "Count": y.value_counts(sort=False),
        "Percent": y.value_counts(sort=False, normalize=True) * 100,
    })

    inner_cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=41)
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    candidates = {
        "KNN": (KNeighborsClassifier(), {
            "n_neighbors": [3, 5, 7, 9, 11],
            "weights": ["uniform", "distance"], "p": [1, 2],
        }),
        "Linear discriminant analysis": (
            make_pipeline(OneHotEncoder(drop="first", sparse_output=False),
                          LinearDiscriminantAnalysis()),
            {"lineardiscriminantanalysis__solver": ["svd", "lsqr"]},
        ),
        "Categorical Naive Bayes": (CategoricalNB(), {"alpha": [0.1, 0.5, 1, 2]}),
    }

    pooled_scores = {}
    matrices = {}
    for name, (estimator, parameters) in candidates.items():
        search = GridSearchCV(estimator, parameters, scoring="f1_macro", cv=inner_cv)
        predictions = np.empty(len(y), dtype=object)
        fold_scores = []
        for train, test in outer_cv.split(X, y):
            search.fit(X.iloc[train], y.iloc[train])
            predictions[test] = search.predict(X.iloc[test])
            fold_scores.append(classification_metrics(y.iloc[test], predictions[test]))

        pooled_scores[name] = classification_metrics(y, predictions)
        matrices[name] = confusion_matrix(y, predictions, labels=labels)
        add_evaluation_tables(tables, name, y, predictions, labels, fold_scores)
        search.fit(X, y)
        settings = pd.Series(search.best_params_, name="Selected value")
        tables[f"{name} final settings"] = settings.to_frame()
        print(f"Finished {name}: {search.best_params_}", flush=True)

    results = pd.DataFrame.from_dict(pooled_scores, orient="index")
    tables["Car classifier comparison"] = results
    plot_results(results, matrices, labels, output / "classifier_evaluation.png")
    tables["Car regression comparison"] = evaluate_regressors(
        X, y.cat.codes, inner_cv, outer_cv, candidates["KNN"][1]
    )


def explore(digits, output, tables):
    X, y = digits.data, digits.target
    tables["Digits class distribution"] = pd.DataFrame({"Count": np.bincount(y)})
    tables["Digits pixel intensity statistics"] = pd.Series(
        X.ravel(), name="Intensity"
    ).describe().to_frame()
    print(f"Loaded {len(y)} images with {X.shape[1]} pixels each. Missing pixels: {np.isnan(X).sum()}")

    fig = plt.figure(figsize=(12, 6), layout="constrained")
    grid = fig.add_gridspec(3, 10)
    for digit in range(10):
        ax = fig.add_subplot(grid[0, digit])
        ax.imshow(digits.images[np.flatnonzero(y == digit)[0]], cmap="gray_r", vmin=0, vmax=16)
        ax.set_title(str(digit))
        ax.axis("off")
    counts = fig.add_subplot(grid[1:, :5])
    counts.bar(range(10), np.bincount(y), color="#1a7183")
    counts.set(title="Images per class", xlabel="Digit", ylabel="Images", xticks=range(10))
    pixels = fig.add_subplot(grid[1:, 5:])
    pixels.hist(X.ravel(), bins=np.arange(-0.5, 17), color="#77539a")
    pixels.set(title="Pixel intensity distribution", xlabel="Intensity", ylabel="Pixel count")
    fig.suptitle("Exploring the handwritten digits dataset", fontsize=16)
    fig.savefig(output / "digits_exploration.png", dpi=160)
    plt.close(fig)


def plot_evaluation(results, predictions, actual, output):
    fig = plt.figure(figsize=(12, 9), layout="constrained")
    grid = fig.add_gridspec(3, 2)
    ax = fig.add_subplot(grid[0, :])
    results.T.plot.bar(ax=ax, rot=0, color=["#6484a1", "#8447a7"])
    ax.set(title="Metrics from pooled held-out predictions", ylabel="Score", ylim=(0, 1.12))
    ax.legend(loc="lower right")

    for index, (name, predicted) in enumerate(predictions.items()):
        ax = fig.add_subplot(grid[1:, index])
        ConfusionMatrixDisplay.from_predictions(
            actual, predicted, labels=np.arange(10), values_format="d",
            cmap="Blues", colorbar=False, im_kw={"vmin": 0, "vmax": 185}, ax=ax,
        )
        ax.set_title(name)
    fig.savefig(output / "digits_evaluation.png", dpi=160)
    plt.close(fig)


def evaluate_digits(output, tables):
    digits = load_digits()
    explore(digits, output, tables)
    X, y = digits.data, digits.target

    baseline = make_pipeline(StandardScaler(), MLPClassifier(random_state=42))
    # Pair network size, batch size, and epoch budget to keep the search compact.
    # Try both activations for each network and all applicable solver settings.
    grid = []
    for layers, batch, epochs in [((64,), 32, 200), ((64, 32), 64, 350)]:
        architecture = {
            "mlpclassifier__hidden_layer_sizes": [layers],
            "mlpclassifier__activation": ["relu", "tanh"],
            "mlpclassifier__max_iter": [epochs],
            "mlpclassifier__batch_size": [batch],
        }
        grid.extend([
            {**architecture, "mlpclassifier__solver": ["adam"],
             "mlpclassifier__learning_rate_init": [0.001, 0.005]},
            {**architecture, "mlpclassifier__solver": ["sgd"],
             "mlpclassifier__learning_rate": ["constant", "adaptive"],
             "mlpclassifier__learning_rate_init": [0.01]},
        ])
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=41)
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    search = GridSearchCV(baseline, grid, scoring="f1_macro", cv=inner, error_score="raise")
    predictions = {name: np.empty_like(y) for name in ("Baseline MLP", "Tuned MLP")}
    fold_metrics = {name: [] for name in predictions}
    for fold, (train, test) in enumerate(outer.split(X, y), start=1):
        for name, estimator in zip(predictions, (baseline, search)):
            estimator.fit(X[train], y[train])
            predicted = estimator.predict(X[test])
            predictions[name][test] = predicted
            fold_metrics[name].append(classification_metrics(y[test], predicted))
        print(f"Finished outer fold {fold}", flush=True)

    search.fit(X, y)
    model = search.best_estimator_.named_steps["mlpclassifier"]
    parameters = (
        "hidden_layer_sizes", "activation", "solver", "learning_rate",
        "learning_rate_init", "max_iter", "batch_size",
    )
    initial = baseline.named_steps["mlpclassifier"]
    tables["Digits MLP hyperparameters"] = pd.DataFrame({
        "Initial baseline": [getattr(initial, key) for key in parameters],
        "Selected final model": [getattr(model, key) for key in parameters],
    }, index=parameters)
    tables["Digits final refit"] = pd.Series({
        "Search mean validation macro F1": search.best_score_,
        "Refit epochs": model.n_iter_,
    }, name="Value").to_frame()

    results = pd.DataFrame({
        name: classification_metrics(y, pred) for name, pred in predictions.items()
    }).T
    tables["Digits model comparison"] = results
    for name, predicted in predictions.items():
        add_evaluation_tables(tables, name, y, predicted, np.arange(10), fold_metrics[name])
    plot_evaluation(results, predictions, y, output)


def add_evaluation_tables(tables, name, actual, predicted, labels, fold_scores):
    report = classification_report(
        actual, predicted, labels=labels, output_dict=True, zero_division=0
    )
    report.pop("accuracy", None)
    tables[f"{name} per-class metrics"] = pd.DataFrame(report).T
    tables[f"{name} confusion matrix"] = pd.DataFrame(
        confusion_matrix(actual, predicted, labels=labels),
        index=pd.Index(labels, name="Actual / Predicted"),
        columns=labels,
    )
    tables[f"{name} fold statistics"] = pd.DataFrame(fold_scores).agg(
        ["mean", "std", "median", "min", "max"]
    ).T


def rounded_class_predictions(estimator, X, class_count):
    return np.rint(estimator.predict(X)).clip(0, class_count - 1).astype(int)


def evaluate_regressors(X, y, inner_cv, outer_cv, knn_grid):
    class_count = len(CATEGORY_ORDER["class"])

    def macro_f1(estimator, design, actual):
        predicted = rounded_class_predictions(estimator, design, class_count)
        return f1_score(actual, predicted, average="macro", zero_division=0)

    models = {
        "Multiple linear regression": make_pipeline(
            OneHotEncoder(drop="first"), LinearRegression()
        ),
        "KNN regression": GridSearchCV(
            KNeighborsRegressor(), knn_grid, scoring=macro_f1, cv=inner_cv
        ),
    }
    comparison = {}
    for name, estimator in models.items():
        scores = []
        for train, test in outer_cv.split(X, y):
            estimator.fit(X.iloc[train], y.iloc[train])
            predicted = rounded_class_predictions(estimator, X.iloc[test], class_count)
            scores.append(classification_metrics(y.iloc[test], predicted))
        comparison[name] = pd.DataFrame(scores).mean()
    return pd.DataFrame(comparison).T


def write_tables(tables, output):
    """Write a browser-ready report and one CSV per table."""
    csv_dir = output / "tables"
    csv_dir.mkdir(exist_ok=True)
    sections = []
    for title, frame in tables.items():
        csv_name = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_") + ".csv"
        frame.to_csv(csv_dir / csv_name, float_format="%.6f")
        sections.append(
            f"<h2>{escape(title)}</h2>"
            + frame.to_html(float_format=lambda value: f"{value:.4f}", border=0)
        )

    report = """<!doctype html>
<html lang="en"><meta charset="utf-8"><title>Machine learning report tables</title>
<style>
body { font: 16px system-ui, sans-serif; color: #172c3b; margin: 2rem auto;
       max-width: 72rem; padding: 0 1rem; }
table { border-collapse: collapse; margin-bottom: 2rem; }
th, td { padding: .35rem .75rem; border-bottom: 1px solid #d8e3e8; }
thead { background: #e2eef2; }
tbody tr:nth-child(even) { background: #f5f8fa; }
</style><h1>Machine learning report tables</h1>
<p>Classifier comparisons pool held-out predictions. Fold statistics and the regression
comparison summarize the five outer folds. Confusion matrix rows are actual classes.</p>
"""
    (output / "report_tables.html").write_text(
        report + "\n".join(sections) + "\n</html>\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("car_csv", type=Path, help="Path to the car evaluation CSV")
    parser.add_argument("--output-dir", type=Path, default=Path("ml_results"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tables = {}
    with threadpool_limits(limits=1):
        evaluate_cars(args.car_csv, args.output_dir, tables)
        evaluate_digits(args.output_dir, tables)
    write_tables(tables, args.output_dir)
    print(f"Saved tables and plots to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
