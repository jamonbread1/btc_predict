# BTC 5m 终端 · 架构 V2（非 Streamlit）

## 调研结论（2024–2026）

短周期（5m）BTC 预测文献与实践要点：

1. **模型不是越多越好**：5m 噪声大，三模型硬投票常不稳。表格特征上 **单模型 LightGBM** 往往更稳、更快。
2. **方向分类 + 置信度门槛** 优于盲目点价；仅在高置信度时交易。
3. **标签与交易一致**：预测下一根 5m 时 `forward_periods=1`，止盈止损与回测同一套。
4. **调参**：Optuna + Purged/Walk-Forward；优化分类损失，勿用全样本夏普搜参。
5. **严格时序**：仅用已收盘数据，禁止未来函数。

## 统一交易逻辑

已收盘历史 → P(UP/DOWN/NEUTRAL) → conf>50% → 覆盖手续费/滑点/资金费 → 限价+止盈止损

`src/core/signal_engine.py` 实盘与回测共用。

## 启动

```bash
pip install -r requirements.txt
uvicorn src.web.app:app --host 0.0.0.0 --port 8501
```

浏览器：http://localhost:8501
