# V2 架构说明

## 信号链

已收盘历史 → 特征(t及以前) → LightGBM P(UP/DOWN/NEUTRAL)
  → conf > 0.50 → 预期幅度 ≥ 成本×1.25 → 限价 + TP/SL

## 无未来函数

- 标签用 shift(-1)，仅训练时使用；特征绝不用未来 OHLC
- 回测 signal_lag=1：t 收盘决策，t+1 open 近似成交

## 模型

默认单 LightGBM。Optuna 可后续加在 train 脚本；优化分类损失，勿用全样本夏普搜参。
