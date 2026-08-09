# btc_predict

BTC 短周期（**下一根 5 分钟 K 线涨跌**）预测工作台。

**技术栈**：FastAPI + Jinja2/原生 JS · OKX 公共行情 · SQLite 历史库 · 因子挖掘 · 统计分桶 · Sklearn/LightGBM Ensemble · Polymarket 5m 盘口 · 可训练共识权重

> **仅供研究学习，不构成投资建议。** 预测市场与加密货币交易均有亏损风险。

---

## 目录

1. [快速开始](#1-快速开始-quick-start--build-up)
2. [系统架构](#2-系统架构)
3. [数据层](#3-数据层)
4. [算法与原理](#4-算法与原理)
5. [网页工作流](#5-网页工作流)
6. [HTTP API 手册](#6-http-api-手册)
7. [开发手册](#7-开发手册)
8. [目录结构](#8-目录结构与运行时产物)
9. [后续开发建议](#9-后续开发建议-roadmap)
10. [常见问题](#10-常见问题)

---

## 1. 快速开始（Quick Start & Build Up）

### 1.1 环境

- Python **3.10+**（推荐 3.11 / 3.12）
- 可访问外网：OKX REST、Polymarket Gamma API
- 可选：`lightgbm` 编译环境（Windows 一般有预编译轮子）

```bash
git clone https://github.com/jamonbread1/btc_predict.git
cd btc_predict

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

依赖摘要（见 `requirements.txt`）：

| 包 | 用途 |
|----|------|
| fastapi / uvicorn / jinja2 | Web 服务与模板 |
| pandas / numpy | 时序与矩阵 |
| scikit-learn / joblib | Logistic、RF、校准、序列化 |
| lightgbm | 梯度提升基学习器 |
| optuna | 超参搜索 |
| requests / httpx | OKX / Polymarket HTTP |

### 1.2 启动

**务必在仓库根目录执行**（保证相对路径 `okx_history/`、`runtime_cache/` 正确）：

```bash
uvicorn web.app:app --host 0.0.0.0 --port 8000
```

| 访问方式 | URL |
|----------|-----|
| 本机 | http://127.0.0.1:8000 |
| 局域网 | http://<本机局域网IP>:8000 |

健康检查：

```bash
curl http://127.0.0.1:8000/health
# {"status":"ok","bg_alive":true}
```

### 1.3 推荐冷启动顺序（网页）

```text
① 数据管理 → 同步 5m（pages≥8，有历史库可跳过）
② 因子库 → 挖掘 → 等待完成 → 验证
③ 模型训练 → 开启 tune（Optuna）→ 等待完成
④ 权重训练 → 真实引擎滚动打分（可能数分钟）
⑤ 实时预测 → 切换 5m / 15m / 1h 看共识与分引擎
```

### 1.4 冒烟测试（Quick Test）

```bash
# 健康
curl -s http://127.0.0.1:8000/health

# 实时预测（可 force=1 绕过 8s 内存缓存）
curl -s "http://127.0.0.1:8000/api/predict?period=5m&force=1" | head -c 400

# 数据状态
curl -s http://127.0.0.1:8000/api/data/status

# 宏观 + Polymarket（含 BTC 5m 盘）
curl -s http://127.0.0.1:8000/api/macro

# 因子状态
curl -s http://127.0.0.1:8000/api/factors/status

# 模型状态
curl -s http://127.0.0.1:8000/api/model/status

# 权重
curl -s http://127.0.0.1:8000/api/weights
```

异步任务触发示例：

```bash
# 同步 5m（后台线程）
curl -X POST "http://127.0.0.1:8000/api/data/sync5m?pages=8"

# 因子挖掘（默认 5m、mine_ratio=0.75、Polymarket on）
curl -X POST "http://127.0.0.1:8000/api/factors/mine?limit=8000"

# 轮询挖掘状态
curl -s http://127.0.0.1:8000/api/factors/status

# Ensemble 训练（tune=1 启用 Optuna）
curl -X POST "http://127.0.0.1:8000/api/model/train?limit=5000&tune=1"

# 权重训练（真实 Factor/Stat/Ensemble 滚动）
curl -X POST "http://127.0.0.1:8000/api/weights/train?limit=3000"
```

Python 侧最小自检（仓库根目录）：

```python
from data.history_store import db_status, load_ohlcv
from data.polymarket import fetch_btc_5m_current_and_neighbors
from factors.atoms import compute_atom_matrix
from factors.miner import FactorMiner

print(db_status())
df = load_ohlcv(symbol="BTC-USDT-SWAP", bar="5m", limit=500)
print("bars", None if df is None else len(df))
if df is not None and len(df) > 100:
    mat = compute_atom_matrix(df.rename(columns={"ts": "timestamp"}) if "timestamp" not in df.columns else df)
    print("atoms", list(mat.columns)[:8], "nans", mat.isna().mean().mean())
print(fetch_btc_5m_current_and_neighbors())
```

---

## 2. 系统架构

```text
                    ┌─────────────────────────────────────┐
                    │           浏览器 SPA 页签            │
                    │ 实时预测 │ 因子库 │ 训练 │ 数据 │ 权重 │
                    └──────────────────┬──────────────────┘
                                       │ HTTP JSON
                    ┌──────────────────▼──────────────────┐
                    │         FastAPI  web/app.py          │
                    │  内存缓存 TTL≈8s · 后台 5s 轮询预热   │
                    │  挖掘/训练/同步/权重 → 后台线程      │
                    └──────────────────┬──────────────────┘
                                       │
          ┌────────────────────────────┼────────────────────────────┐
          ▼                            ▼                            ▼
   DualEngineService            FactorMiner / Validate        EnsembleTrainer
   predict/dual_engine.py       factors/miner.py             models/ensemble.py
          │                            │                            │
   ┌──────┼──────────┐                 │                            │
   ▼      ▼          ▼                 ▼                            ▼
 Factor  Stat    Macro+PM         atoms + WF IC              Purged CV + Optuna
 Engine  Engine  + Ensemble       registry.json              ensemble.joblib
          │
          ▼
   WeightStore.blend_probs  →  共识 P(up) + 校准 + 区间
```

### 2.1 预测共识管线（实时）

1. **LiveCandleFetcher**：OKX 近端 K 线 + 本地 `bars.db` 拼接（约 2000 根量级），保证 lookback 够用。  
2. **FactorEngine**：注册表启用因子 → 原子/变换 → 加权信号 → `prob_up`。  
3. **StatBucketEngine**：收益/波动分桶条件概率。  
4. **EnsembleModel**（若已训练）：特征矩阵 + 基学习器 OOF 堆叠 → `prob_up`。  
5. **Macro bundle**：动量、量能、多空比、资金费率 + **Polymarket（主：BTC 5m Up/Down）**。  
6. **WeightStore.blend_probs**：引擎权重线性融合 → 可选温度/偏置校准 → 方向与下一根区间估计。

### 2.2 设计原则

| 原则 | 落地 |
|------|------|
| 无未来函数 | 特征仅 rolling/expanding；标签用 `shift(-1)` 只在 y 上 |
| 时间隔离 | 因子挖掘只用前 `mine_ratio`（默认 75%）历史；模型留最终 20% holdout |
| 防过拟合 | 候选≤30、Walk-Forward OOS、Bonferroni、信号相关过滤、Purged CV、Optuna 小 trial |
| 可落地 | 网页触发长任务；状态可轮询；路径双写 registry |
| 同频信号 | 预测目标 = 下一根 5m；Polymarket 主源 = `btc-updown-5m-{ts}` |

---

## 3. 数据层

### 3.1 本地库 `okx_history/bars.db`

- SQLite，兼容历史 arena 路径；`data/history_store.py` 负责查找、损坏恢复、读写。  
- 默认合约符号：`BTC-USDT-SWAP`；实时现货拉取可能用 `BTC-USDT`（内部有别名兜底）。  
- **训练 / 挖掘 / 图表优先读 5m**；不足再回退 1m 或 OKX API。

### 3.2 同步

- `data/sync_5m.py` + `POST /api/data/sync5m?pages=N`  
- OKX `history-candles`，`bar=5m`，`after=oldest_ts-1` 避免边界重复  
- 剔除 `confirm==0` 未收盘 K 线；时间索引单调去重  

### 3.3 实时拼接

- `data/live_fetcher.py`：远端尾部 + 本地历史 merge，避免「只有 300 根 API 条」导致统计引擎失效。

### 3.4 Polymarket

- **主信号**：官方系列 [BTC 5 分钟涨跌](https://polymarket.com/zh/event/btc-updown-5m-1786265700)  
  - Slug：`btc-updown-5m-{window_unix}`（5 分钟对齐）  
  - Gamma：`GET https://gamma-api.polymarket.com/events?slug=...`  
  - `outcomePrices[0]` ≈ P(Up)；可用 bestBid/Ask 中间价  
  - 结算参考 Chainlink BTC/USD TWAP  
- **辅信号**：Bitcoin/Crypto 标签下长周期主题（价格阶梯、政策、Fed、地缘），权重较低。  
- 综合：5m 盘约 70% + 主题约 30% → `collect_polymarket_factors()`。

### 3.5 宏观

- `data/macro_signals.py`：价格动量、量能变化、OKX 多空比、资金费率等，合成 `composite_score` 与分项 `signal ∈ [-1,1]`。

---

## 4. 算法与原理

### 4.1 预测目标

二进制标签（因果上只用于训练/评估，**不进特征**）：

```text
y_t = 1{ close_{t+1} > close_t }   # 下一根 5m 收涨
```

实时输出：`prob_up`、方向、置信度、分引擎贡献、宏观/PM、下一根价格区间。

### 4.2 原子因子（`factors/atoms.py`）

全部 **5 分钟标度**，禁止全局 mean/std 与特征侧 `shift(-k)`：

| 类别 | 示例 | 含义 |
|------|------|------|
| 收益 | `ret_1/4/8/12` | 1～12 根收益率 |
| 量能 | `vol_chg_4/12`, `vol_ratio_4_12` | 相对滚动均量 |
| 波动 | `rv_4/12` | 高低价差滚动均值 |
| 位置 | `ma_dev_*`, `range_pos_*`, `vwap_dev_20` | 均线/区间/滚动 VWAP 偏离 |
| 动量振荡 | `rsi_dev_6/14` | RSI 相对中性 |
| 标准化收益 | `ret_z_12/48` | **rolling** z-score（`safe_zscore`） |
| PM（live） | `pm_prob_dir/chg/mom` | 盘口概率衍生 |

`safe_zscore`：expanding 或 rolling 均值方差，**从不**用全样本统计。

### 4.3 因子挖掘（`factors/miner.py`）

```text
历史 5m → 前 mine_ratio 切分
  → compute_atom_matrix
  → 候选：原始原子 + rank12 + delay1 + 反向原子差（≤30）
  → 每候选 Walk-Forward Rank IC
  → Bonferroni p_adj
  → 按「预测信号」Spearman 相关过滤（非原始水平相关）
  → 平均两两相关 < 0.25
  → quality / weight / enable 写入 registry
```

**Walk-Forward**：时间顺序非重叠 train/test 窗，汇总 OOS Rank IC、同号窗比例（stability / same_sign_ratio）。

**质量分（示意）**：

```text
quality ≈ |oos_ic| * stability * (1 - 0.1 * n_atoms_used) 再结合 IR/同号率
weight  ∈ [0.2, 1.5]，live_pm 上限更低
```

**启用门槛（摘要）**：

- `|rank_ic|`、`|oos_rank_ic|` 过阈且同号  
- `oos/is` 比值约在 [0.3, 3]  
- 稳定性 / 同号率足够  
- 校正后 p 不过分宽松  

### 4.4 因子引擎（`predict/factor_engine.py`）

读取 `FactorRegistry` 启用项，现场算原子与 rank/delay 变换，按权重合成信号并映射到 `prob_up`。

### 4.5 统计分桶引擎（`predict/stat_engine.py`）

在历史 lookback 上对特征分箱，估计「当前状态」下下一根上涨的经验频率（小样本箱有下限保护）。

### 4.6 Ensemble（`models/ensemble.py` + `models/cv.py`）

- **特征**：与挖掘一致的原子 + 启用因子列；**DataFrame 带列名** 喂给 LGBM，避免 feature names 警告与训练/推理不一致。  
- **基学习器**：LogisticRegression、RandomForest、LightGBM（可选）。  
- **堆叠**：Out-of-fold 预测作二层输入，减少信息泄漏。  
- **PurgedTimeSeriesSplit**：时间序列切分 + embargo，降低标签重叠导致的泄漏。  
- **Optuna**：对 LGBM/RF 做有限 trial 的超参搜索（网页 `tune=1`）。  
- **Holdout**：最终约 20% 时间段只用于报告，不参与选参。  
- 产物：`runtime_cache/models/ensemble.joblib`。

### 4.7 概率校准（`predict/calibration.py`）

温度 / 偏置等对共识概率做轻量校准；支持滚动子样本，避免全历史卡死。状态：`runtime_cache/calibration_state.json`。

### 4.8 权重学习（`models/weights.py`）

在历史路径上 **真实调用** Factor / Stat / Ensemble（降采样点数，默认量级 ~150）：

```text
目标 ≈ 时间衰减准确率 - λ * Brier + 小熵奖励
约束：单引擎权重 ≤ 0.50 后归一化
搜索：AUC-softmax 先验邻域扰动 + Dirichlet 随机
宏观子权重：momentum / volume / long_short / funding / polymarket
```

产物：`runtime_cache/engine_weights.json`。

### 4.9 区间预测（`predict/price_range.py`）

结合波动与方向概率，给出下一根（或所选周期）价格区间的启发式估计，供 UI 展示。

---

## 5. 网页工作流

| 页签 | 作用 |
|------|------|
| **实时预测** | 共识方向/概率、三路+宏观、K 线、下一根区间；周期 5m/15m/1h |
| **因子库** | 触发挖掘/验证、查看 RankIC、OOS、权重、启用列表 |
| **模型训练** | Ensemble 训练（可 Optuna）与状态 |
| **数据管理** | 5m 同步进度与 `bars.db` 状态 |
| **权重训练** | 真实引擎滚动打分 + 自动权重；也可手动 POST 权重 |

后台线程任务互斥：同类任务 running 时返回 **409**。

---

## 6. HTTP API 手册

Base：`http://127.0.0.1:8000`

### 6.1 系统

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/` | 工作台 HTML |
| GET | `/health` | `status`、`bg_alive` |

### 6.2 预测

| 方法 | 路径 | 参数 | 说明 |
|------|------|------|------|
| GET | `/api/predict` | `period=5m\|15m\|1h`，`force=0\|1` | 共识预测；默认 8s 内存缓存 |

### 6.3 因子

| 方法 | 路径 | 参数 | 说明 |
|------|------|------|------|
| POST | `/api/factors/mine` | `limit`（默认 8000），`min_ic`，`min_oos` | 异步挖掘 5m |
| POST | `/api/factors/validate` | `limit` | 异步验证 registry |
| GET | `/api/factors/status` | — | mine/validate 状态 + 启用列表 |

### 6.4 模型

| 方法 | 路径 | 参数 | 说明 |
|------|------|------|------|
| POST | `/api/model/train` | `limit`，`tune=0\|1` | 异步 Ensemble 训练 |
| GET | `/api/model/status` | — | ready、meta、train 状态 |

### 6.5 数据

| 方法 | 路径 | 参数 | 说明 |
|------|------|------|------|
| POST | `/api/data/sync5m` | `pages=1..50` | 异步拉 5m 入 `bars.db` |
| GET | `/api/data/status` | — | DB 路径、条数、同步状态 |
| GET | `/api/history/status` | — | 同上别名 |

### 6.6 宏观与权重

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/macro` | 宏观 + Polymarket 包 |
| GET | `/api/weights` | 当前引擎/宏观权重 |
| POST | `/api/weights` | Body JSON 手动设置 `engine` / `macro` |
| POST | `/api/weights/train` | `limit`，异步真实打分训练 |
| GET | `/api/weights/status` | 训练状态 + 当前权重 |

### 6.7 响应约定

- 成功：`{"ok": true, ...}`  
- 失败：`{"ok": false, "error": "..."}`，HTTP 4xx/5xx  
- 长任务：立即 `ok: true` 表示**已入队**；用对应 `*/status` 查 `running` / `last_error` / `last_result`

---

## 7. 开发手册

### 7.1 本地开发

```bash
# 热重载（开发）
uvicorn web.app:app --host 127.0.0.1 --port 8000 --reload

# 日志目录
# runtime_logs/  （util/logging_setup.py）
```

修改后关注：

1. 特征是否仍无全局统计、无特征 `shift(-1)`  
2. 训练与推理是否同一套列名 / 同一 bar 频率  
3. 注册表路径：`factors/data/registry.json` 与 `runtime_cache/factor_registry.json` 镜像  
4. 网页长任务是否仍只通过 API 触发（不依赖 CLI）

### 7.2 扩展因子

1. 在 `factors/atoms.py` 增加 **因果** 序列  
2. 将名字加入 `ATOM_NAMES` / miner `CORE_ATOMS`  
3. 网页重新「挖掘」；检查 WF 日志中的 oos / p_adj / ssr  
4. `FactorEngine` 需能识别对应 `type`（atom / rank12 / delay1 / expr / live_pm）

### 7.3 扩展引擎

1. 实现 `predict(df) ->` 带 `prob_up` 的结构  
2. 接入 `DualEngineService.run`  
3. 在 `WeightStore` 默认权重与 `score_engines_on_history` 中增加一路  
4. UI 展示对应卡片

### 7.4 测试清单（开发自测）

| 项 | 方法 |
|----|------|
| 原子无未来 | 对 `ret_z_12` 等，改动 t 之后的 close，断言 t 处值不变 |
| 标签隔离 | 特征矩阵中不出现 `shift(-1)` 价格 |
| PM 时间 | `window_ts` 与当前 5m 对齐；slug 可打开网页核对 P(Up) |
| 挖掘隔离 | `mine_bars/full_bars ≈ mine_ratio` |
| 特征名 | 训练日志无 sklearn feature names 警告 |
| 权重 | `sum(engine values)≈1`，单项 ≤0.5 |
| 缓存 | `force=1` 与默认结果在无行情变动时应一致逻辑 |

### 7.5 配置与路径约定

| 路径 | 用途 |
|------|------|
| `okx_history/bars.db` | K 线主库 |
| `factors/data/registry.json` | 因子注册主文件 |
| `runtime_cache/factor_registry.json` | 镜像 |
| `runtime_cache/models/ensemble.joblib` | Ensemble |
| `runtime_cache/engine_weights.json` | 共识权重 |
| `runtime_cache/calibration_state.json` | 校准 |
| `runtime_logs/` | 运行日志 |

---

## 8. 目录结构与运行时产物

```text
btc_predict/
├── README.md
├── requirements.txt
├── data/
│   ├── history_store.py    # SQLite 读写 / 恢复
│   ├── live_fetcher.py     # 实时 + 历史 merge
│   ├── sync_5m.py          # 5m 回填
│   ├── macro_signals.py    # 量价与持仓类宏观
│   └── polymarket.py       # BTC 5m 盘 + 主题
├── okx/
│   ├── client.py
│   └── endpoints.py
├── factors/
│   ├── atoms.py            # 因果原子
│   ├── evaluate.py         # Rank IC、WF、相关过滤
│   ├── miner.py            # 挖掘主流程
│   ├── registry.py
│   ├── validate.py
│   └── data/               # registry.json
├── models/
│   ├── ensemble.py         # 训练 / 推理
│   ├── cv.py               # PurgedTimeSeriesSplit
│   └── weights.py          # 引擎权重
├── predict/
│   ├── dual_engine.py      # 共识编排
│   ├── factor_engine.py
│   ├── stat_engine.py
│   ├── calibration.py
│   ├── price_range.py
│   └── single_bar.py
├── web/
│   ├── app.py              # 全部 HTTP API
│   └── templates/index.html
├── util/
│   ├── cache.py
│   └── logging_setup.py
├── runtime_cache/          # 模型与权重（本地生成）
└── runtime_logs/
```

---

## 9. 后续开发建议（Roadmap）

### P0 — 稳健性与可观测

1. **PM 概率时序落库**：每 5 分钟写入 `prob_up`，挖掘端可对 `pm_*` 做真 IC，而非仅 live 快照。  
2. **统一 job 队列**：挖掘/训练/同步改为带进度百分比与可取消的任务表（SQLite/Redis）。  
3. **结构化 metrics**：Prometheus 或简单 `/api/metrics`（延迟、缓存命中、各引擎失败率）。  
4. **回测事件时间轴**：成交价、手续费、资金费结算点、禁止未来 bar 的严格 simulator（若恢复模拟盘页签）。

### P1 — 模型

1. **在线衰减**：注册表按最近 N 根滚动 IC，跌破阈值自动降权（接口已有 decay 占位）。  
2. **多周期标签**：同时评估 5m/15m，避免只拟合单一噪声。  
3. **校准与决策分离**：概率校准用 holdout；交易阈值单独网格，防用同一段数据既调阈值又报准确率。  
4. **特征存储**：parquet 因子矩阵缓存，加速重复挖掘/训练。

### P2 — 产品

1. 模拟盘下单页（只读密钥、本地审计日志）。  
2. 移动端布局与弱网：预测接口字段精简模式。  
3. 告警：引擎分歧过大、PM 与因子方向持续背离时 UI 提示。

### 不建议

- 用全样本标准化或全历史 IC 一次性选因子再在同一段上训练并报「准确率」。  
- 把 Polymarket **未实现** 的历史成交回放当成无偏标签。  
- 无 purge/embargo 的随机 K-fold 做时序金融验证。

---

## 10. 常见问题

**Q: 页面全是 `--`？**  
A: 用 `http://127.0.0.1:8000` 而非仅 `0.0.0.0`；开 DevTools 看 `/api/predict` 是否挂起；确认 `/health` 的 `bg_alive`；关闭干扰扩展（如阅读模式）。

**Q: sklearn feature names 警告？**  
A: 当前 Ensemble 训练/推理应统一 `DataFrame` 列名；若仍出现，检查是否有路径仍传入裸 `ndarray`。

**Q: 权重训练很慢？**  
A: 正常——对历史降采样点真实跑 Factor/Stat/Ensemble。可减小 `limit` 或增大内部 `step`。

**Q: 挖掘没用上我的库？**  
A: 确认 `okx_history/bars.db` 存在且 `api/data/status` 显示 found；挖掘日志应出现 `source=okx_history` 或 status 里的 bars 来源。

**Q: Polymarket 和网页不一致？**  
A: 对照 slug `btc-updown-5m-{ts}` 打开 [Polymarket 5m 系列](https://polymarket.com/zh/event/btc-updown-5m-1786265700)；换窗前后几十秒可能短暂 404，实现会试邻近窗。

---

## 版本与分支

- 主开发分支：`main`  
- Web 入口：`uvicorn web.app:app --port 8000`  
- 应用版本号：`web.app` 中 FastAPI `version` 字段  

欢迎在 Issues 中记录回测协议与实盘差异；合并前请跑通第 1.4 节冒烟测试。
