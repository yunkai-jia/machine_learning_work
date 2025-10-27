#!/usr/bin/env python
import json, yaml, pandas as pd, numpy as np
from pathlib import Path

def main():
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load(open(root / 'configs/baseline.yaml'))
    summary_path = root / 'outputs/summary.json'
    oof_path = root / 'outputs/oof.csv'

    summary = json.load(open(summary_path)) if summary_path.exists() else {}
    oof = pd.read_csv(oof_path) if oof_path.exists() else None
    train = pd.read_csv(root / cfg['dataset']['train_path'])

    lines = []
    if summary:
        lines.append('### 传统ML交叉验证指标汇总')
        lines.append('| 模型 | RMSE(mean±std) | MAE(mean±std) | R2(mean±std) | Pearson(mean±std) |')
        lines.append('|---|---|---|---|---|')
        for name, m in summary.items():
            lines.append(f"| {name} | {m['rmse_mean']:.5f}±{m['rmse_std']:.5f} | {m['mae_mean']:.5f}±{m['mae_std']:.5f} | {m['r2_mean']:.5f}±{m['r2_std']:.5f} | {m['pearson_mean']:.5f}±{m['pearson_std']:.5f} |")

    if oof is not None:
        target = cfg['dataset']['target_column']
        pred_cols = [c for c in oof.columns if c.startswith('oof_')]
        if pred_cols:
            pc = pred_cols[0]
            res = (oof[target] - oof[pc]).rename('residual')
            lines.append('')
            lines.append('### 残差统计')
            lines.append(f"- 均值: {res.mean():.6f}, 中位数: {res.median():.6f}, 标准差: {res.std():.6f}, P95: {res.quantile(0.95):.6f}")

    num_cols = [c for c in train.columns if np.issubdtype(train[c].dtype, np.number)]
    if cfg['dataset']['target_column'] in num_cols:
        corr = train[num_cols].corr(numeric_only=True)[cfg['dataset']['target_column']].drop(cfg['dataset']['target_column']).sort_values(ascending=False)
        lines.append('')
        lines.append('### 与目标最相关的特征（Top 10）')
        for k, v in corr.head(10).items():
            lines.append(f"- {k}: {v:.4f}")

    for rel in ['reports/期中PPT大纲.md', 'reports/期末论文大纲.md']:
        p = root / rel
        txt = p.read_text(encoding='utf-8') if p.exists() else ''
        txt += '\n\n' + '\n'.join(lines) + '\n'
        p.write_text(txt, encoding='utf-8')
    print('reports updated')

if __name__ == '__main__':
    main()
