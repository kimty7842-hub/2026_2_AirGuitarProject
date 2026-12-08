"""2단계: 수집 CSV로 SVM을 학습/평가하고 모델 파일을 저장합니다."""
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.decomposition import PCA

from air_guitar_common import (
    DATASET_DIR, CSV_PATH, SVM_MODEL_PATH, FEATURE_COLUMNS,
)

RANDOM_STATE = 42
TEST_SIZE = 0.2
SHOW_PLOTS = True


def load_dataset():
    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"데이터 파일이 없습니다: {CSV_PATH}\n먼저 1_collect_data.py를 실행하세요."
        )
    df = pd.read_csv(CSV_PATH)
    required = {"label", *FEATURE_COLUMNS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV에 필요한 컬럼이 없습니다: {sorted(missing)}")

    df = df.dropna(subset=["label"]).copy()
    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["label"])
    counts = df["label"].value_counts()
    print("\n데이터 수:", len(df))
    print("코드별 데이터 수:\n", counts)
    if len(counts) < 2:
        raise ValueError("학습하려면 최소 2개 코드의 데이터가 필요합니다.")
    too_small = counts[counts < 2]
    if not too_small.empty:
        raise ValueError(f"각 코드에 최소 2개 샘플이 필요합니다: {too_small.to_dict()}")
    return df


def split_data(df):
    X = df[FEATURE_COLUMNS]
    y = df["label"].astype(str)
    if "session_id" in df.columns and df["session_id"].nunique() >= 2:
        splitter = GroupShuffleSplit(
            n_splits=30, test_size=TEST_SIZE, random_state=RANDOM_STATE
        )
        groups = df["session_id"].fillna("unknown").astype(str)
        all_classes = set(y.unique())
        for train_idx, test_idx in splitter.split(X, y, groups):
            if set(y.iloc[train_idx].unique()) == all_classes and set(y.iloc[test_idx].unique()) == all_classes:
                print("평가 방식: 촬영 세션 단위 분리")
                return X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx]
        print("모든 코드가 포함된 세션 분할을 찾지 못해 층화 분할을 사용합니다.")
    print("평가 방식: 샘플 단위 층화 분할 (같은 세션 데이터가 양쪽에 포함될 수 있음)")
    return train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )


def create_model():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf", C=10, gamma="scale",
            class_weight="balanced", probability=True,
            random_state=RANDOM_STATE,
        )),
    ])


def save_diagnostics(model, X_test, y_test, predictions, labels, X_all, y_all):
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_test, predictions, labels=labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(cmap="Blues", xticks_rotation=45)
    plt.tight_layout()
    plt.savefig(DATASET_DIR / "confusion_matrix.png", dpi=150)
    if SHOW_PLOTS:
        plt.show()
    plt.close()

    # Pipeline의 전처리 결과를 PCA로 2차원 투영
    transformed = model.named_steps["scaler"].transform(
        model.named_steps["imputer"].transform(X_all)
    )
    if len(transformed) >= 2:
        coords = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(transformed)
        plt.figure(figsize=(8, 6))
        for label in labels:
            mask = (y_all.to_numpy() == label)
            plt.scatter(coords[mask, 0], coords[mask, 1], label=label, alpha=.65)
        plt.title("Air Guitar Feature PCA")
        plt.xlabel("PC1")
        plt.ylabel("PC2")
        plt.legend()
        plt.tight_layout()
        plt.savefig(DATASET_DIR / "pca_visualization.png", dpi=150)
        if SHOW_PLOTS:
            plt.show()
        plt.close()


def train():
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataset()
    X_train, X_test, y_train, y_test = split_data(df)

    model = create_model()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    labels = sorted(y_train.unique())

    print("\n===== 평가 결과 =====")
    print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(classification_report(y_test, predictions, labels=labels, zero_division=0))

    class_names = list(model.named_steps["classifier"].classes_)
    saved = {
        "model": model,
        "feature_columns": FEATURE_COLUMNS,
        "class_names": class_names,
        "model_version": 1,
        "feature_count": len(FEATURE_COLUMNS),
        "sklearn_version": __import__("sklearn").__version__,
    }
    with SVM_MODEL_PATH.open("wb") as f:
        pickle.dump(saved, f, protocol=pickle.HIGHEST_PROTOCOL)

    metadata = {
        "model_type": "SVM-RBF",
        "model_version": 1,
        "feature_count": len(FEATURE_COLUMNS),
        "class_names": class_names,
        "csv_path": str(CSV_PATH),
        "accuracy": float(accuracy),
    }
    (DATASET_DIR / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("모델 저장:", SVM_MODEL_PATH)
    save_diagnostics(model, X_test, y_test, predictions, labels, df[FEATURE_COLUMNS], df["label"].astype(str))
    print("학습 완료")


if __name__ == "__main__":
    train()
