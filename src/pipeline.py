from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier,
    VotingClassifier,
)
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    classification_report,
    ConfusionMatrixDisplay,
    f1_score,
)


class WeatherFeatureEngineer(BaseEstimator, TransformerMixin):
    """Очищення фізичних суперечностей та генерація метеорологічних і циклічних ознак."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()

        # 1. Виправлення синтетичних фізичних аномалій
        df["maxtemp"] = np.maximum(df["maxtemp"], df["temp"])
        df["mintemp"] = np.minimum(df["mintemp"], df["temp"])
        df["dewpoint"] = np.minimum(df["dewpoint"], df["temp"])

        # 2. Циклічне кодування дня року
        df["day_sin"] = np.sin(2 * np.pi * df["day"] / 365.0)
        df["day_cos"] = np.cos(2 * np.pi * df["day"] / 365.0)

        # 3. Фізичні (доменні) ознаки
        df["dewpoint_deficit"] = df["temp"] - df["dewpoint"]
        df["temp_range"] = df["maxtemp"] - df["mintemp"]
        df["humidity_cloud"] = (df["humidity"] * df["cloud"]) / 100.0

        return df.drop(columns=["id", "day"], errors="ignore")


def make_model_pipeline(estimator, scale=False):
    steps = [
        ("features", WeatherFeatureEngineer()),
        ("imputer", SimpleImputer(strategy="median").set_output(transform="pandas")),
    ]
    if scale:
        steps.append(("scaler", StandardScaler().set_output(transform="pandas")))
    steps.append(("model", estimator))
    return Pipeline(steps)


def main():
    sns.set_theme(style="whitegrid", palette="muted")

    # Налаштування шляхів проєкту
    project_root = Path(__file__).resolve().parent.parent
    data_dir = (
        project_root / "data"
        if (project_root / "data" / "train.csv").exists()
        else project_root
    )
    images_dir = project_root / "images"
    outputs_dir = project_root / "outputs"
    images_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # Завантаження даних
    train_df = pd.read_csv(data_dir / "train.csv").rename(columns={"temparature": "temp"})
    test_df = pd.read_csv(data_dir / "test.csv").rename(columns={"temparature": "temp"})

    print(f"Train shape: {train_df.shape} | Test shape: {test_df.shape}")
    print(f"Rain share (target=1): {train_df['rainfall'].mean():.2%}")
    print(f"Missing values in train: {train_df.isna().sum().sum()}")
    print(f"Missing values in test:\n{test_df.isna().sum()[test_df.isna().sum() > 0]}")

    anomalies = {
        "maxtemp < temp": int((train_df["maxtemp"] < train_df["temp"]).sum()),
        "temp < mintemp": int((train_df["temp"] < train_df["mintemp"]).sum()),
        "dewpoint > temp": int((train_df["dewpoint"] > train_df["temp"]).sum()),
    }
    print("Physical anomalies in train:", anomalies)

    # EDA-візуалізація -> images/eda_plots.png
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    corr = train_df.drop(columns=["id"]).corr()
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        cbar=False,
        ax=axes[0],
        annot_kws={"size": 8},
    )
    axes[0].set_title("Матриця кореляцій метеорологічних ознак")

    melted = train_df.melt(
        id_vars="rainfall",
        value_vars=["cloud", "sunshine", "humidity"],
        var_name="feature",
        value_name="value",
    )
    sns.boxplot(data=melted, x="feature", y="value", hue="rainfall", ax=axes[1])
    axes[1].set_title("Розподіл cloud, sunshine та humidity за наявністю опадів")

    plt.tight_layout()
    plt.savefig(images_dir / "eda_plots.png", dpi=150)
    plt.close(fig)

    # Крос-валідація моделей
    X = train_df.drop(columns=["rainfall"])
    y = train_df["rainfall"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    pipe_lr = make_model_pipeline(
        LogisticRegression(C=0.5, max_iter=1000, random_state=42), scale=True
    )
    pipe_rf = make_model_pipeline(
        RandomForestClassifier(
            n_estimators=300, max_depth=7, min_samples_leaf=5, random_state=42
        ),
        scale=False,
    )
    pipe_hgb = make_model_pipeline(
        HistGradientBoostingClassifier(
            max_depth=4, learning_rate=0.05, max_iter=150, l2_regularization=1.0, random_state=42
        ),
        scale=False,
    )
    pipe_voting = VotingClassifier(
        estimators=[("lr", pipe_lr), ("rf", pipe_rf), ("hgb", pipe_hgb)],
        voting="soft",
        weights=[2, 1, 1],
    )

    models = {
        "Logistic Regression (L2)": pipe_lr,
        "Random Forest (tuned)": pipe_rf,
        "HistGradientBoosting": pipe_hgb,
        "Soft Voting Ensemble": pipe_voting,
    }

    results = []
    for name, pipe in models.items():
        scores = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc")
        results.append({"Model": name, "Mean ROC-AUC": scores.mean(), "Std": scores.std()})

    results_df = pd.DataFrame(results).sort_values(by="Mean ROC-AUC", ascending=False)
    print("\n5-Fold Stratified CV Results:")
    print(results_df.to_string(index=False))

    # Out-of-Fold оцінка найкращої моделі -> images/evaluation_plots.png
    best_model_name = results_df.iloc[0]["Model"]
    best_pipe = models[best_model_name]

    oof_probs = cross_val_predict(best_pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    oof_auc = roc_auc_score(y, oof_probs)

    thresholds = np.linspace(0.3, 0.7, 41)
    f1_scores = [f1_score(y, (oof_probs >= t).astype(int)) for t in thresholds]
    best_thresh = thresholds[np.argmax(f1_scores)]

    print(f"\nBest model: {best_model_name} | OOF ROC-AUC: {oof_auc:.4f}")
    print(f"Optimal threshold (max F1): {best_thresh:.2f}")
    print(classification_report(y, (oof_probs >= best_thresh).astype(int)))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fpr, tpr, _ = roc_curve(y, oof_probs)
    axes[0].plot(fpr, tpr, label=f"{best_model_name} (AUC = {oof_auc:.4f})", lw=2)
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("Out-of-Fold ROC-крива")
    axes[0].legend()

    ConfusionMatrixDisplay.from_predictions(
        y,
        (oof_probs >= best_thresh).astype(int),
        display_labels=["Без опадів (0)", "Дощ (1)"],
        cmap="Blues",
        ax=axes[1],
    )
    axes[1].set_title(f"Матриця помилок (поріг = {best_thresh:.2f})")

    plt.tight_layout()
    plt.savefig(images_dir / "evaluation_plots.png", dpi=150)
    plt.close(fig)

    # Фінальне навчання на всіх даних -> outputs/submission.csv
    best_pipe.fit(X, y)
    test_probs = best_pipe.predict_proba(test_df)[:, 1]

    submission = pd.DataFrame({
        "id": test_df["id"],
        "rainfall": test_probs,
    })
    submission.to_csv(outputs_dir / "submission.csv", index=False)
    print(f"\nSaved submission to: {outputs_dir / 'submission.csv'}")
    print(submission.head())


if __name__ == "__main__":
    main()