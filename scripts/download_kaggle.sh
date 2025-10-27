#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RAW_DIR="$ROOT/data/raw"
WORK_DIR="$ROOT/data"
COMP="hull-tactical-market-prediction"

echo "[info] Kaggle competition: $COMP"

if ! command -v kaggle >/dev/null 2>&1; then
  echo "[error] 未检测到 kaggle CLI。请先安装并配置："
  echo "  pip install kaggle && mkdir -p ~/.kaggle && cp kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json"
  exit 1
fi

if [ ! -f "$HOME/.kaggle/kaggle.json" ]; then
  echo "[error] 未找到 ~/.kaggle/kaggle.json，请在 Kaggle 账户页面生成 API Token 并放置该文件（权限 600）。"
  exit 1
fi

mkdir -p "$RAW_DIR" "$WORK_DIR"

echo "[info] 正在下载数据到 $RAW_DIR ..."
kaggle competitions download -c "$COMP" -p "$RAW_DIR" --force

ZIP_FILE=$(ls -t "$RAW_DIR"/*.zip | head -n1 || true)
if [ -z "${ZIP_FILE:-}" ]; then
  echo "[error] 未找到下载的zip文件"
  exit 1
fi

echo "[info] 解压数据到 $WORK_DIR ..."
unzip -o "$ZIP_FILE" -d "$WORK_DIR" >/dev/null

if [ -f "$WORK_DIR/train.csv" ] && [ -f "$WORK_DIR/test.csv" ]; then
  echo "[ok] 已就绪：$WORK_DIR/train.csv 与 $WORK_DIR/test.csv"
else
  echo "[warn] 未发现标准命名文件，请检查解压内容：$WORK_DIR"
fi

echo "[done] Kaggle 数据已准备完成。"
