from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, roc_curve

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "train.csv"
IMAGES_DIR = BASE_DIR / "images"

IMAGES_DIR.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")


def load_and_clean_data(filepath: Path) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    initial_shape = df.shape

    if "id" in df.columns:
        df = df.drop(columns=["id"])

    df = df.rename(columns={"temparature": "temperature"})
    df = df.drop_duplicates().copy()

    for col in df.columns:
        if df[col].isna().sum() > 0:
            df[col] = df[col].fillna(df[col].median())

    df["temp_range"] = df["maxtemp"] - df["mintemp"]
    df["dewpoint_spread"] = df["temperature"] - df["dewpoint"]
    df["day_sin"] = np.sin(2 * np.pi * df["day"] / 365.0)
    df["day_cos"] = np.cos(2 * np.pi * df["day"] / 365.0)

    print(f"Initial shape: {initial_shape} -> Cleaned shape: {df.shape}")
    print(f"Rainy days share (target=1): {df['rainfall'].mean():.2%}\n")
    return df


def generate_visualizations(df: pd.DataFrame) -> None:
    # 1. Баланс класів
    plt.figure(figsize=(6, 4))
    ax = sns.countplot(data=df, x="rainfall", palette=["#4C72B0", "#DD8452"])
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["No Rain (0)", "Rain (1)"])
    plt.title("Target Distribution: Dry vs. Rainy Days", fontweight="bold")
    plt.xlabel("")
    plt.ylabel("Number of Days")
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "1_target_distribution.png", dpi=300)
    plt.close()

    # 2. Вплив хмарності, сонця та вологості на опади
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    features = [
        ("cloud", "Cloud Cover (%)"),
        ("sunshine", "Sunshine Duration (hrs)"),
        ("humidity", "Relative Humidity (%)"),
    ]
    for ax, (col, label) in zip(axes, features):
        sns.boxplot(data=df, x="rainfall", y=col, ax=ax, palette=["#4C72B0", "#DD8452"])
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["No Rain", "Rain"])
        ax.set_xlabel("")
        ax.set_ylabel(label)
        ax.set_title(label, fontweight="bold")

    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "2_weather_drivers.png", dpi=300)
    plt.close()


def train_and_evaluate(df: pd.DataFrame) -> None:
    X = df.drop(columns=["rainfall"])
    y = df["rainfall"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Baseline: Logistic Regression
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train_scaled, y_train)
    lr_probs = lr.predict_proba(X_test_scaled)[:, 1]
    lr_auc = roc_auc_score(y_test, lr_probs)

    # Main Model: Random Forest
    rf = RandomForestClassifier(n_estimators=300, max_depth=10, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_preds = rf.predict(X_test)
    rf_probs = rf.predict_proba(X_test)[:, 1]
    rf_auc = roc_auc_score(y_test, rf_probs)

    print(f"Logistic Regression ROC-AUC: {lr_auc:.4f}")
    print(f"Random Forest ROC-AUC:       {rf_auc:.4f}\n")
    print("Random Forest Classification Report:")
    print(classification_report(y_test, rf_preds))

    # 3. ROC-крива порівняння моделей
    fpr_lr, tpr_lr, _ = roc_curve(y_test, lr_probs)
    fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_probs)

    plt.figure(figsize=(7, 5))
    plt.plot(fpr_lr, tpr_lr, label=f"Logistic Regression (AUC = {lr_auc:.3f})", linestyle="--")
    plt.plot(fpr_rf, tpr_rf, label=f"Random Forest (AUC = {rf_auc:.3f})", linewidth=2)
    plt.plot([0, 1], [0, 1], "k:", alpha=0.5)
    plt.title("Model Comparison (ROC Curve)", fontweight="bold")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "3_roc_comparison.png", dpi=300)
    plt.close()

    # 4. Важливість ознак (Feature Importance)
    importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False).head(10)
    plt.figure(figsize=(9, 5))
    sns.barplot(x=importances.values, y=importances.index, palette="viridis")
    plt.title("Top 10 Weather Factors Driving Rainfall Prediction", fontweight="bold")
    plt.xlabel("Relative Importance")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "4_feature_importance.png", dpi=300)
    plt.close()


if __name__ == "__main__":
    clean_df = load_and_clean_data(DATA_PATH)
    generate_visualizations(clean_df)
    train_and_evaluate(clean_df)
    print(f"All plots saved to {IMAGES_DIR}")