# btc_predict

BTC 短周期方向预测：单根 K 线、双引擎、自动因子库（计划 C）、中文 Web。

## 启动

```bash
pip install -r requirements.txt
uvicorn btc_predict.web.app:app --host 0.0.0.0 --port 8000

# 命令行挖掘
python -m btc_predict.factors.miner --limit 500 --min-ic 0.025 --min-oos 0.015
```

## Web 线程优化

- `/api/predict` 的阻塞 IO 在 `asyncio.to_thread` 中执行，不堵事件循环
- 后台 daemon 线程轮询刷新 5m/15m/1h 缓存（约 4s 一轮）
- 请求命中 8s 内缓存则直接返回（`cached=true`）
- 因子挖掘在独立线程；`POST /api/factors/mine` 启动，`GET /api/factors/status` 查进度

## 计划 C（可落地）

| 能力 | 说明 |
|------|------|
| 更多历史 | candles + history-candles 翻页 |
| 候选 | 原子、rank60、delay3、二元 sub/add/mul |
| 评估 | Rank IC + 滚动 IR + **OOS Rank IC**（时间切分） |
| 过滤 | 相关过滤（\|ρ\|>0.85 去重） |
| 启用 | 全样本与 OOS 同时过阈值且同号 |
| 接入 | FactorEngine 读 registry，与内置 0.7/0.3 混合 |
| Web | 一键挖掘 + 因子库状态展示 |

## API

- `GET /api/predict?period=15m&force=0`
- `POST /api/factors/mine?limit=400`
- `GET /api/factors/status`
- `GET /api/factors`

免责声明：仅供研究学习，不构成投资建议。
