import argparse, json, yaml, numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
import lightgbm as lgb


def compute_metrics(y_true, y_pred):
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    return {"rmse": rmse, "mae": mae}


def time_series_cv_splits(n_samples: int, n_splits: int):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    for tr_idx, va_idx in tscv.split(np.arange(n_samples)):
        yield tr_idx, va_idx


def main(cfg_path: str):
    cfg = yaml.safe_load(open(cfg_path))
    train_path = cfg['dataset']['train_path']
    test_path = cfg['dataset']['test_path']
    target_col = cfg['dataset']['target_column']
    id_col = cfg['dataset']['id_column']

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    features = [c for c in train.columns if c not in [target_col]]
    X = train[features].copy()
    y = train[target_col].values
    X_test = test[features].copy()

    # 简单填充
    X = X.fillna(X.median(numeric_only=True))
    X_test = X_test.fillna(X.median(numeric_only=True))

    n_splits = int(cfg['cv']['n_splits'])

    oof = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))
    fold_metrics = []

    for fold, (tr_idx, va_idx) in enumerate(time_series_cv_splits(len(X), n_splits)):
        X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
        X_va, y_va = X.iloc[va_idx], y[va_idx]

        preds_fold = []

        if cfg['models'].get('ridge', {}).get('enabled', False):
            model = Ridge(alpha=float(cfg['models']['ridge'].get('alpha', 1.0)))
            model.fit(X_tr, y_tr)
            p_va = model.predict(X_va)
            preds_fold.append(p_va)
            test_preds += model.predict(X_test) / n_splits

        if cfg['models'].get('random_forest', {}).get('enabled', False):
            mcfg = cfg['models']['random_forest']
            model = RandomForestRegressor(
                n_estimators=int(mcfg.get('n_estimators', 400)),
                max_depth=mcfg.get('max_depth', None),
                n_jobs=-1,
                random_state=42
            )
            model.fit(X_tr, y_tr)
            p_va = model.predict(X_va)
            preds_fold.append(p_va)
            test_preds += model.predict(X_test) / n_splits

        if cfg['models'].get('lightgbm', {}).get('enabled', False):
            mcfg = cfg['models']['lightgbm']
            model = lgb.LGBMRegressor(
                n_estimators=int(mcfg.get('n_estimators', 1000)),
                learning_rate=float(mcfg.get('learning_rate', 0.05)),
                num_leaves=int(mcfg.get('num_leaves', 63)),
                feature_fraction=float(mcfg.get('feature_fraction', 0.8)),
                bagging_fraction=float(mcfg.get('bagging_fraction', 0.8)),
                reg_lambda=float(mcfg.get('lambda_l2', 1.0)),
                random_state=42,
                n_jobs=-1
            )
            model.fit(X_tr, y_tr)
            p_va = model.predict(X_va)
            preds_fold.append(p_va)
            test_preds += model.predict(X_test) / n_splits

        if not preds_fold:
            raise ValueError('No model enabled in config')

        p_va_mean = np.mean(preds_fold, axis=0)
        oof[va_idx] = p_va_mean
        m = compute_metrics(y_va, p_va_mean)
        fold_metrics.append(m)
        print(f"Fold {fold}: {m}")

    metrics = compute_metrics(y, oof)
    print('OOF:', metrics)

    outdir = Path(cfg['output']['oof_predictions']).parent
    outdir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame({id_col: train[id_col], 'oof': oof}).to_csv(cfg['output']['oof_predictions'], index=False)
    pd.DataFrame({id_col: test[id_col], 'market_forward_excess_returns': test_preds}).to_csv(cfg['output']['test_predictions'], index=False)
    Path(cfg['output']['model_summary']).write_text(json.dumps({'folds': fold_metrics, 'oof': metrics}, indent=2))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/baseline.yaml')
    args = parser.parse_args()
    main(args.config)
