from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from catboost.utils import get_gpu_device_count
from sklearn.model_selection import train_test_split
from IPython.display import display

seed = 42
parser = argparse.ArgumentParser(description="B5: CatBoost on cached QA features")
parser.add_argument("--data-dir", type=Path, default=Path("cache/b5_ready"))
parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
parser.add_argument("--device", choices=["cpu", "gpu", "auto"], default="cpu")
args = parser.parse_args()
DATA = args.data_dir
OUTPUT = args.output_dir
OUTPUT.mkdir(parents=True, exist_ok=True)
B5_FEATURES = json.loads((DATA / "feature_names.json").read_text())
B5_CAT_FEATURES = ["vertical"]
def load_features(split):
    numeric_cols = [c for c in B5_FEATURES if c != "vertical"] + ["source_qa", "label"]
    return pd.read_csv(DATA / f"{split}_features.csv",
        dtype={"chat_id": str, "candidate": str, "vertical": str},
        keep_default_na=False, na_values={c: [""] for c in numeric_cols},
        float_precision="round_trip")
b5_val_features = load_features("val")
b5_test_features = load_features("test")
val = pd.read_csv(DATA / "val.csv", dtype=str, keep_default_na=False)
test = pd.read_csv(DATA / "test.csv", dtype=str, keep_default_na=False)
assert len(test) == 3349 and test.chat_id.is_unique
assert b5_val_features.shape == (36571, 83)
assert b5_test_features.shape == (34665, 82)
assert len(B5_FEATURES) == 79
assert b5_val_features["label"].sum() == 1243
print("Восстановлены готовые признаки B5. RuBERT не загружается.")

b5_split_df = val[
    ["chat_id", "vertical", "target"]
].copy()

b5_split_df["chat_id"] = (
    b5_split_df["chat_id"].astype(str)
)

b5_split_df["has_price"] = (
    b5_split_df["target"] != "NONE"
).astype(int)

b5_split_df["stratum"] = (
    b5_split_df["vertical"] + "_" +
    b5_split_df["has_price"].astype(str)
)

b5_fit, b5_remaining = train_test_split(
    b5_split_df,
    test_size=0.5,
    random_state=seed,
    stratify=b5_split_df["stratum"]
)

b5_calibration, b5_holdout = train_test_split(
    b5_remaining,
    test_size=0.5,
    random_state=seed,
    stratify=b5_remaining["stratum"]
)

fit_ids = set(b5_fit["chat_id"])
calibration_ids = set(b5_calibration["chat_id"])
holdout_ids = set(b5_holdout["chat_id"])

assert fit_ids.isdisjoint(calibration_ids)
assert fit_ids.isdisjoint(holdout_ids)
assert calibration_ids.isdisjoint(holdout_ids)

for name, df in [
    ("Fit", b5_fit),
    ("Calibration", b5_calibration),
    ("Holdout", b5_holdout)
]:
    print(f"\n{name}: {len(df)} диалогов")

    display(
        df.groupby("vertical")["has_price"]
        .agg(["count", "sum"])
    )
from catboost import Pool

b5_train_df = b5_val_features[
    b5_val_features["chat_id"].isin(fit_ids)
].copy()

b5_cal_df = b5_val_features[
    b5_val_features["chat_id"].isin(calibration_ids)
].copy()

b5_holdout_df = b5_val_features[
    b5_val_features["chat_id"].isin(holdout_ids)
].copy()

train_pool_b5 = Pool(
    data=b5_train_df[B5_FEATURES],
    label=b5_train_df["label"],
    cat_features=B5_CAT_FEATURES
)

cal_pool_b5 = Pool(
    data=b5_cal_df[B5_FEATURES],
    label=b5_cal_df["label"],
    cat_features=B5_CAT_FEATURES
)

print("Train candidates:", len(b5_train_df))
print("Calibration candidates:", len(b5_cal_df))
print("Holdout candidates:", len(b5_holdout_df))

print("\nTrain positives:", b5_train_df["label"].sum())
print("Calibration positives:", b5_cal_df["label"].sum())
print("Holdout positives:", b5_holdout_df["label"].sum())

from catboost.utils import get_gpu_device_count

use_gpu = args.device == "gpu" or (args.device == "auto" and get_gpu_device_count() > 0)
print("CatBoost:", "GPU" if use_gpu else "CPU")

model_b5 = CatBoostClassifier(
    iterations=1000,
    depth=6,
    learning_rate=0.03,

    loss_function="Logloss",
    eval_metric="PRAUC:type=Classic",

    auto_class_weights="SqrtBalanced",

    l2_leaf_reg=5,

    task_type="GPU" if use_gpu else "CPU",
    **({"devices": "0"} if use_gpu else {"thread_count": 4}),
    allow_writing_files=False,

    random_seed=seed,

    early_stopping_rounds=100,
    use_best_model=True,

    verbose=100
)

model_b5.fit(
    train_pool_b5,
    eval_set=cal_pool_b5
)

print("\nBest iteration:")
print(model_b5.get_best_iteration())

print("\nBest scores:")
print(model_b5.get_best_score())
def predict_b5_candidates(features):

    result = features.copy()

    result["probability"] = model_b5.predict_proba(
        result[B5_FEATURES]
    )[:, 1]

    best = (
        result.sort_values(
            ["probability", "qa_score"],
            ascending=False
        )
        .drop_duplicates("chat_id")
        .reset_index(drop=True)
    )

    return best


b5_cal_best = predict_b5_candidates(
    b5_cal_df
)

b5_holdout_best = predict_b5_candidates(
    b5_holdout_df
)

b5_test_best = predict_b5_candidates(
    b5_test_features
)

print("Calibration:", len(b5_cal_best))
print("Holdout:", len(b5_holdout_best))
print("Test:", len(b5_test_best))
def evaluate_b5(df, predictions):

    result = df[
        ["chat_id", "vertical", "target"]
    ].copy()

    result["prediction"] = list(predictions)

    rows = []

    for vertical, group in result.groupby("vertical"):

        C = (
            (group["prediction"] == group["target"]) &
            (group["target"] != "NONE")
        ).sum()

        P = (group["prediction"] != "NONE").sum()
        T = (group["target"] != "NONE").sum()

        rows.append({
            "vertical": vertical,
            "C": C,
            "P": P,
            "T": T,
            "precision": C / P if P else 0,
            "recall": C / T if T else 0,
            "f1": 2 * C / (P + T) if P + T else 0
        })

    report = pd.DataFrame(rows).set_index("vertical")

    return report["f1"].mean(), report


def apply_b5_thresholds(df, best, thresholds):

    lookup = best.set_index("chat_id").to_dict("index")

    predictions = []

    for row in df.itertuples(index=False):

        item = lookup.get(str(row.chat_id))

        if (
            item is not None
            and item["probability"] >= thresholds[row.vertical]
        ):
            predictions.append(item["candidate"])
        else:
            predictions.append("NONE")

    return predictions

default_thresholds_b5 = {
    vertical: 0.5
    for vertical in val["vertical"].unique()
}

b5_cal_predictions = apply_b5_thresholds(
    b5_calibration,
    b5_cal_best,
    default_thresholds_b5
)

b5_cal_score, b5_cal_report = evaluate_b5(
    b5_calibration,
    b5_cal_predictions
)

display(b5_cal_report.round(4))

print(f"B5 Macro-F1: {b5_cal_score:.4f}")

b5_thresholds = {}

threshold_grid = np.linspace(0, 1, 201)

for vertical in sorted(val["vertical"].unique()):

    subset = b5_calibration[
        b5_calibration["vertical"] == vertical
    ]

    best_score = -1
    best_threshold = 0.5

    for threshold in threshold_grid:

        predictions = apply_b5_thresholds(
            subset,
            b5_cal_best,
            {vertical: threshold}
        )

        score, _ = evaluate_b5(
            subset,
            predictions
        )

        if score > best_score or (
            np.isclose(score, best_score)
            and abs(threshold - 0.5) <
            abs(best_threshold - 0.5)
        ):
            best_score = score
            best_threshold = threshold

    b5_thresholds[vertical] = float(best_threshold)

    print(
        f"{vertical}: "
        f"threshold={best_threshold:.3f}, "
        f"F1={best_score:.4f}"
    )


b5_cal_tuned_predictions = apply_b5_thresholds(
    b5_calibration,
    b5_cal_best,
    b5_thresholds
)

b5_cal_tuned_score, b5_cal_tuned_report = evaluate_b5(
    b5_calibration,
    b5_cal_tuned_predictions
)

display(b5_cal_tuned_report.round(4))

print(f"B5 before tuning: {b5_cal_score:.4f}")
print(f"B5 after tuning:  {b5_cal_tuned_score:.4f}")
holdout_pred = apply_b5_thresholds(b5_holdout, b5_holdout_best, b5_thresholds)
holdout_score, holdout_report = evaluate_b5(b5_holdout, holdout_pred)
print(f"Holdout Macro-F1 B5: {holdout_score:.4f}")
display(holdout_report.round(4))

test_pred = apply_b5_thresholds(test, b5_test_best, b5_thresholds)
answer_b5 = pd.DataFrame({"chat_id": test["chat_id"], "target_price": test_pred})
assert len(answer_b5) == 3349
assert answer_b5["chat_id"].is_unique
assert answer_b5["target_price"].str.strip().ne("").all()
assert answer_b5["target_price"].notna().all()
answer_b5.to_csv(OUTPUT / "answer.csv", index=False, encoding="utf-8")
model_b5.save_model(str(OUTPUT / "b5_model.cbm"))
with open(OUTPUT / "b5_thresholds.json", "w", encoding="utf-8") as f:
    json.dump(b5_thresholds, f)
print("Готово:", OUTPUT / "answer.csv", answer_b5.shape)
