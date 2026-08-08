# BTC 5m 量化终端 V2

干净架构分支：`v2-clean`。旧分支 `arena/019fdbc3-btc-predict` 可归档，仅作参考。

## 设计原则

- **不用 Streamlit**（避免每次改参数全页重跑）
- **单模型 LightGBM**（不做强制多模型堆叠）
- **统一 SignalEngine**：置信度 > 50% → 覆盖手续费/滑点/资金费 → 限价 + 止盈止损
- **实盘与回测同一决策链**，禁止未来函数
- **数据库结构兼容旧版**：`ohlcv(symbol, bar, ts, open, high, low, close, vol, ...)` + `meta`
- **主周期固定 5m**，预测下一根（`forward_periods: 1`）
- **中文界面**

## 启动

```bash
pip install -r requirements.txt
uvicorn src.web.app:app --host 0.0.0.0 --port 8501
```

打开 http://localhost:8501

## 目录

```
config/config.yaml
src/core/signal_engine.py
src/data/live_fetcher.py
src/data/loader.py
src/features/
src/models/lightgbm_model.py
src/backtest/engine.py
src/trading/okx_trader.py
src/web/
```

## 从旧项目延续

| 保留 | 抛弃 |
|------|------|
| 5m + SQLite ohlcv/meta | Streamlit 全套 UI |
| gap 填充思路 | 强制三模型 ensemble |
| OKX posSide 修复 | 占位符/损坏文件历史 |
| 成本覆盖 + 置信度门槛 | 杂乱 session 重跑 |
| 限价 + TP/SL | 未对齐的多套阈值 |
