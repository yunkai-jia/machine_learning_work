# scripts 使用说明

- 训练/评测主要在 notebooks 中进行；后续如需要脚本化，可新增：
  - `train_ml.py`: 读取 `configs/baseline.yaml`，运行CV并输出指标
  - `predict.py`: 生成提交文件
- 常用命令：

```bash
source .venv/bin/activate
python --version
jupyter notebook
```

