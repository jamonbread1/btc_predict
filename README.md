# btc_predict

BTC 短周期方向预测：**只预测下一根 K 线**，双引擎实时概率，中文界面。

设计参考 [bocaiji.cc](https://bocaiji.cc/)：因子引擎 + 统计引擎并行、多周期展示、约 10 秒刷新。

K 线使用 **TradingView Lightweight Charts**：历史官方 5 分钟 K 线 + 由 1 分钟实时合成的当前 5 分钟 K 线。

---

## 一、核心设计原则

1. **单根目标**  
   只输出「下一根方向 + 概率」，不做多根路径预测，避免方向锁死。

2. **双引擎**  
   - **因子引擎**：多因子打分 → 概率  
   - **统计引擎**：`current_return_z` 分桶经验概率  

3. **实时 K 线**  
   - 历史：OKX 官方 `bar=5m` 已收盘 K 线  
   - 最新一根：用 1m K 线按 UTC 5 分钟边界聚合成「未完成 5m」，每次刷新更新 OHLC  
   - 图表库：TradingView Lightweight Charts

4. **展示周期与预测解耦**  
   顶部 5m/15m/1h 只影响状态栏；预测与 K 线数据仍基于 1m / 5m。

---

## 二、技术架构

```
OKX REST
  ├─ 1m candles  → 因子 / 统计引擎 + 合成当前 5m
  └─ 5m candles  → 历史已收盘 K 线
        │
        ▼
 DualEngineService → /api/predict
        │
        ▼
 FastAPI + 中文页
  · 双引擎卡片
  · TradingView Lightweight Charts（5m）
```

### 目录

```
btc_predict/
  okx/                 # OKX 客户端
  data/live_fetcher.py
  predict/
    factor_engine.py
    stat_engine.py
    dual_engine.py     # 含 5m K 线组装
  web/
    app.py
    templates/index.html
```

---

## 三、5 分钟 K 线逻辑

| 部分 | 来源 | 说明 |
|------|------|------|
| 历史柱 | `GET /api/v5/market/candles?bar=5m` | 去掉未确认的最后一根，只保留已收盘 |
| 当前柱 | 1m 在「本 5m 周期」内聚合 | open=周期第一根 open；high/low=区间极值；close=最新 1m close |
| 时间对齐 | UTC | `epoch - epoch % 300` |
| 前端 | Lightweight Charts | 首次 `setData`，之后对最后一根 `update` |

合并规则：若官方历史最后一根的 `time` 与当前 5m 起点相同，则用 1m 合成结果覆盖；否则追加为最新一根。

---

## 四、OKX 数据层

正确路径：

- Taker：`/api/v5/rubik/stat/taker-volume`
- 合约 Taker：`/api/v5/rubik/stat/taker-volume-contract`
- K 线：`/api/v5/market/candles`（`bar=1m` / `5m`）

稳定性：Session + Retry、host 故障转移、Taker 失败不阻断 K 线。

---

## 五、预测输出

统一 `PredictionResult`：`direction` / `prob_up` / `prob_down` / `confidence` / `signal_strength` / `expected_accuracy` / `meta`。

- 因子引擎：ret_z、动量、RSI、波动、区间位置  
- 统计引擎：z 分桶经验 P(下一根上涨)

---

## 六、启动

```bash
pip install -r requirements.txt
uvicorn btc_predict.web.app:app --host 0.0.0.0 --port 8000
```

打开：`http://127.0.0.1:8000`

命令行：`python -m btc_predict.demo_live`

---

## 七、免责声明

仅供研究学习，不构成投资建议。
