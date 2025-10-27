#!/usr/bin/env python
import json
import warnings
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# Optional imports
try:
    from sklearn.ensemble import RandomForestRegressor
except Exception:
    RandomForestRegressor = None

try:
    from xgboost import XGBRegressor
except Exception:
    XGBRegressor = None

try:
    from lightgbm import LGBMRegressor
except Exception:
    LGBMRegressor = None


def compute_rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def compute_pearson(y_true, y_pred):
    if np.std(y_pred) == 0 or np.std(y_true) == 0:
        return float("nan")
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def build_preprocessor(numeric_features: List[str], scaling: str = "standard") -> ColumnTransformer:
    steps = []
    steps.append(("imputer", SimpleImputer(strategy="median")))
    if scaling == "standard":
        steps.append(("scaler", StandardScaler()))
    preproc = Pipeline(steps)
    return ColumnTransformer([
        ("num", preproc, numeric_features)
    ])


def build_model(name: str, params: Dict):
    if name == "linear":
        return LinearRegression()
    if name == "ridge":
        alpha = float(params.get("alpha", 1.0))
        return Ridge(alpha=alpha, random_state=42)
    if name == "random_forest":
        if RandomForestRegressor is None:
            return None
        return RandomForestRegressor(
            n_estimators=int(params.get("n_estimators", 500)),
            max_depth=params.get("max_depth", None),
            random_state=42,
            n_jobs=-1
        )
    if name == "xgboost":
        if XGBRegressor is None:
            return None
        return XGBRegressor(
            n_estimators=int(params.get("n_estimators", 800)),
            learning_rate=float(params.get("learning_rate", 0.05)),
            max_depth=int(params.get("max_depth", 8)),
            subsample=float(params.get("subsample", 0.8)),
            colsample_bytree=float(params.get("colsample_bytree", 0.8)),
            random_state=42,
            n_jobs=-1,
            tree_method="hist"
        )
    if name == "lightgbm":
        if LGBMRegressor is None:
            return None
        return LGBMRegressor(
            n_estimators=int(params.get("n_estimators", 1000)),
            learning_rate=float(params.get("learning_rate", 0.05)),
            num_leaves=int(params.get("num_leaves", 63)),
            feature_fraction=float(params.get("feature_fraction", 0.8)),
            bagging_fraction=float(params.get("bagging_fraction", 0.8)),
            reg_lambda=float(params.get("lambda_l2", 1.0)),
            random_state=42,
            n_jobs=-1
        )
    return None


def main():
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load(open(root / "configs/baseline.yaml"))

    train_path = root / cfg["dataset"]["train_path"]
    test_path = root / cfg["dataset"]["test_path"]
    target_col = cfg["dataset"]["target_column"]
    id_col = cfg["dataset"]["id_column"]

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    # 使用训练-测试列交集，避免测试集缺失列导致报错
    common_cols = sorted(list((set(train.columns) & set(test.columns)) - {id_col}))
    # 目标列通常不在测试集中，这里从特征中排除
    features = [c for c in common_cols if c != target_col]

    numeric_features = [c for c in features if np.issubdtype(train[c].dtype, np.number)]

    preproc = build_preprocessor(numeric_features, scaling=cfg["preprocess"].get("scaling", "standard"))

    X = train[features]
    y = train[target_col].astype(float).values

    seeds: List[int] = cfg["cv"].get("seeds", [42])
    n_splits = int(cfg["cv"].get("n_splits", 5))
    shuffle = bool(cfg["cv"].get("shuffle", True))

    models_cfg: Dict = cfg.get("models", {})
    enabled_models = [m for m, p in models_cfg.items() if p.get("enabled", False)]

    outputs_dir = root / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    summaries = {}
    oof_frame = pd.DataFrame({id_col: train[id_col]})

    for model_name in enabled_models:
        params = models_cfg[model_name]
        estimator = build_model(model_name, params)
        if estimator is None:
            print(f"[warn] 跳过 {model_name}（对应库未安装）")
            continue

        rmse_list, mae_list, r2_list, corr_list = [], [], [], []
        oof_pred = np.zeros(len(train), dtype=float)

        for seed in seeds:
            kf = KFold(n_splits=n_splits, shuffle=shuffle, random_state=seed)
            for fold, (tr_idx, val_idx) in enumerate(kf.split(X, y)):
                X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
                y_tr, y_val = y[tr_idx], y[val_idx]

                pipe = Pipeline([
                    ("preproc", preproc),
                    ("model", estimator)
                ])
                pipe.fit(X_tr, y_tr)
                pred = pipe.predict(X_val)

                rmse_list.append(compute_rmse(y_val, pred))
                mae_list.append(float(mean_absolute_error(y_val, pred)))
                r2_list.append(float(r2_score(y_val, pred)))
                corr_list.append(compute_pearson(y_val, pred))

                # 累积OOF（不同随机种子重复时求平均）
                oof_pred[val_idx] += pred

        # 对OOF进行平均（按总重复次数）
        repeats = len(seeds)
        oof_pred /= repeats
        oof_frame[f"oof_{model_name}"] = oof_pred

        summaries[model_name] = {
            "cv_folds": n_splits,
            "seeds": seeds,
            "rmse_mean": float(np.mean(rmse_list)),
            "rmse_std": float(np.std(rmse_list)),
            "mae_mean": float(np.mean(mae_list)),
            "mae_std": float(np.std(mae_list)),
            "r2_mean": float(np.mean(r2_list)),
            "r2_std": float(np.std(r2_list)),
            "pearson_mean": float(np.nanmean(corr_list)),
            "pearson_std": float(np.nanstd(corr_list)),
        }
        print(model_name, summaries[model_name])

    # 最终选择一个模型在全训练集拟合并对测试集预测（以 pearson_mean 最大为准）
    if summaries:
        best_model = max(summaries.items(), key=lambda kv: (kv[1]["pearson_mean"]))[0]
        print(f"[info] best by pearson: {best_model}")
        estimator = build_model(best_model, models_cfg[best_model])
        pipe = Pipeline([
            ("preproc", preproc),
            ("model", estimator)
        ])
        pipe.fit(X, y)
        test_pred = pipe.predict(test[features])
        pred_df = pd.DataFrame({id_col: test[id_col], target_col: test_pred})
        submission = pred_df
        if "is_scored" in test.columns:
            submission = pred_df[test["is_scored"] == True]
        submission.to_csv(outputs_dir / "submission.csv", index=False)
        pred_df.to_csv(outputs_dir / "test_pred.csv", index=False)

    # 输出OOF与汇总
    oof_frame[target_col] = y
    oof_frame.to_csv(outputs_dir / "oof.csv", index=False)
    with open(outputs_dir / "summary.json", "w") as f:
        json.dump(summaries, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
