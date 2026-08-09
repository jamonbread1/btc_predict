# btc_predict

BTC 短周期预测工作台（FastAPI + 原生前端）。

**因子引擎 · 统计分桶 · Ensemble · 宏观/Polymarket · 可训练共识权重**

---

## 启动

```bash
pip install -r requirements.txt
# 建议仓库根目录执行
uvicorn web.app:app --host 0.0.0.0 --port 8000
```

浏览器打开：http://127.0.0.1:8000 （局域网设备可用主机 IP）

---

## 界面页签

| 页签 | 作用 |
|------|------|
| **实时预测** | 三路模型 + 共识 + 宏观/Polymarket + 下一根区间 + 5m K 线 |
| **因子库** | 挖掘 / 验证 / 启用列表（RankIC、OOS、质量分） |
| **模型训练** | Logistic + RF（+可选 LGBM）Ensemble，接入挖掘因子 |
| **数据管理** | 同步 OKX 5m 到本地 `okx_history/bars.db` |
| **权重训练** | 用**真实** Factor/Stat/Ensemble 滚动打分搜共识权重 |

推荐流程：

```text
数据管理 → 同步 5m
  → 因子库 → 挖掘 → 验证
  → 模型训练
  → 权重训练
  → 实时预测看共识
```

---

## 数据与联通

| 路径 | 说明 |
|------|------|
| `okx_history/bars.db` | 本地 K 线（与 arena 兼容）；训练/图表优先读这里 |
| 实时 1m | OKX API 尾部 **+ 本地库拼接**（最多约 2000 根），统计 lookback 才能生效 |
| 因子库 | `factors/data/registry.json`，并镜像 `runtime_cache/factor_registry.json` |
| Ensemble | `runtime_cache/models/ensemble.joblib` |
| 权重 | `runtime_cache/engine_weights.json` |
| 校准 | `runtime_cache/calibration_state.json` |

品种默认：现货 `BTC-USDT` 拉实时，合约 `BTC-USDT-SWAP` 写历史库（读写有别名兜底）。

---

## 宏观与 Polymarket

- OKX：多空比、资金费率、持仓量、量价动量  
- Polymarket（Gamma 公开 API）：BTC 价格阶梯、Fed/宏观、加密政策、地缘  
- 进入共识的 **macro** 通道；主题信号会参与 `WeightStore.macro_score`

---

## API 速查

```text
GET  /api/predict?period=15m
POST /api/factors/mine?limit=2000
POST /api/factors/validate
POST /api/model/train?limit=5000
POST /api/data/sync5m?pages=8
POST /api/weights/train?limit=3000
GET  /api/macro
GET  /health
```

权重训练会滚动调用真实引擎（降采样约 150 个点），可能需 **数分钟**，属正常。

---

## 目录

```text
.
├── data/          # live_fetcher / history_store / sync_5m / macro / polymarket
├── okx/           # 公共 REST
├── predict/       # dual_engine / factor / stat / calibration
├── factors/       # atoms / miner / registry / evaluate
├── models/        # ensemble / weights
├── web/           # FastAPI + templates
├── runtime_cache/ # 模型、权重、校准、因子镜像
└── runtime_logs/
```

---

免责声明：仅供研究学习，不构成投资建议。
