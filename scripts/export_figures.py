#!/usr/bin/env python
import json, yaml, pandas as pd, numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


try:
    plt.style.use('seaborn-v0_8-colorblind')
except Exception:
    try:
        plt.style.use('seaborn-colorblind')
    except Exception:
        pass


root = Path(__file__).resolve().parents[1]
fig_dir = root / 'reports' / 'figures'
fig_dir.mkdir(parents=True, exist_ok=True)

cfg = yaml.safe_load(open(root / 'configs/baseline.yaml'))
summary_path = root / 'outputs/summary.json'
oof_path = root / 'outputs/oof.csv'
train_path = root / cfg['dataset']['train_path']

summary = json.load(open(summary_path)) if summary_path.exists() else {}
oof = pd.read_csv(oof_path) if oof_path.exists() else None
train = pd.read_csv(train_path)

# 1) 指标表图（条形图展示多模型RMSE/Pearson）
if summary:
    df = pd.DataFrame(summary).T.reset_index().rename(columns={'index':'model'})
    for metric in ['rmse_mean','pearson_mean']:
        plt.figure(figsize=(7,4))
        order = df.sort_values(metric)['model'] if metric=='rmse_mean' else df.sort_values(metric, ascending=False)['model']
        sns.barplot(data=df, x='model', y=metric, order=order)
        plt.xticks(rotation=45, ha='right')
        plt.title(f'Model comparison: {metric}')
        plt.tight_layout()
        plt.savefig(fig_dir / f'model_{metric}.png', dpi=200)
        plt.close()

# 2) 残差直方图与KDE、真实vs预测散点
if oof is not None:
    target = cfg['dataset']['target_column']
    pred_cols = [c for c in oof.columns if c.startswith('oof_')]
    if pred_cols:
        pc = pred_cols[0]
        res = (oof[target] - oof[pc]).rename('residual')
        plt.figure(figsize=(7,4))
        plt.hist(res.to_numpy(), bins=60, alpha=0.7);
        try:
            sns.kdeplot(res.to_numpy())
        except Exception as e:
            pass
        plt.title('Residuals (hist + KDE)')
        plt.tight_layout(); plt.savefig(fig_dir / 'residuals.png', dpi=200); plt.close()

        plt.figure(figsize=(5,5))
        sns.scatterplot(x=oof[pc], y=oof[target], s=6, alpha=0.5)
        lim = [min(oof[pc].min(), oof[target].min()), max(oof[pc].max(), oof[target].max())]
        plt.plot(lim, lim, 'r--', linewidth=1)
        plt.xlabel('Predicted'); plt.ylabel('True')
        plt.title('Predicted vs True')
        plt.tight_layout(); plt.savefig(fig_dir / 'pred_vs_true.png', dpi=200); plt.close()

# 3) 目标相关性Top10条形图
num_cols = [c for c in train.columns if np.issubdtype(train[c].dtype, np.number)]
if cfg['dataset']['target_column'] in num_cols:
    corr = train[num_cols].corr(numeric_only=True)[cfg['dataset']['target_column']].drop(cfg['dataset']['target_column']).sort_values(ascending=False)
    top = corr.head(10)
    plt.figure(figsize=(6,4))
    sns.barplot(x=top.values, y=top.index)
    plt.title('Top10 correlations with target')
    plt.tight_layout(); plt.savefig(fig_dir / 'corr_top10.png', dpi=200); plt.close()

# 4) SHAP（若可用且有OOF对应模型可重训）——简化：对线性模型做KernelExplainer
try:
    import shap
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    FEATURES = [c for c in train.columns if c not in [cfg['dataset']['id_column'], cfg['dataset']['target_column']]]
    NUM_COLS = [c for c in FEATURES if np.issubdtype(train[c].dtype, np.number)]
    pre = ColumnTransformer([('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('scaler', StandardScaler())]), NUM_COLS)])
    pipe = Pipeline([('pre', pre), ('model', LinearRegression())])
    pipe.fit(train[FEATURES], train[cfg['dataset']['target_column']])
    Xs = train[FEATURES].sample(n=min(1000, len(train)), random_state=42)
    explainer = shap.Explainer(lambda z: pipe.predict(pd.DataFrame(z, columns=FEATURES)), Xs, feature_names=FEATURES)
    vals = explainer(Xs)
    shap.plots.beeswarm(vals, max_display=20, show=False)
    plt.tight_layout(); plt.savefig(fig_dir / 'shap_beeswarm.png', dpi=200); plt.close()
except Exception as e:
    print('skip shap:', e)

print('figures exported to', fig_dir)
