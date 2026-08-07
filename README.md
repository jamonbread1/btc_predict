# btc_predict

**BTC-USDT-SWAP · 5 分钟周期 · 机器学习方向预测 · OKX 模拟盘**

短周期 BTC 永续合约研究终端：三重壁垒标签、Purged 时序交叉验证、基差/订单流防护、在线残差校准，以及 OKX 模拟交易（`x-simulated-trading: 1`）。

> **推荐使用方式**：在电脑上启动 Web UI，局域网内手机/平板用浏览器访问同一地址。无需命令行完成日常训练、回测与监控。

---

## 快速开始

```bash
git clone -b arena/019fdbc3-btc-predict https://github.com/jamonbread1/btc_predict.git
cd btc_predict
pip install -r requirements.txt

# 启动 Web（局域网可访问）
streamlit run app.py --server.port 8501 --server.address 0.0.0.0
```

本机浏览器打开：`http://localhost:8501`  
手机/其他设备（同一 Wi‑Fi）：`http://电脑局域网IP:8501`

查电脑 IP：

- Windows：`ipconfig`
- macOS / Linux：`ifconfig` 或 `ip addr`

若无法访问，请在系统防火墙中放行 **8501** 端口。

---

## 系统架构

```text
┌─────────────────────────────────────────────────────────────┐
│  展示层                                                      │
│  Streamlit 网页终端 (src/ui)  ·  CLI (cli.py，可选)            │
└──────────────────────────┬──────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────┐
│  编排层                                                      │
│  LiveDaemon（约 6 分钟一轮）· PipelineRunner · Evaluator      │
└──────┬───────────────────────────────┬──────────────────────┘
       │                               │
┌──────▼──────────────┐    ┌───────────▼──────────────────────┐
│  决策 / 交易         │    │  模型层                            │
│  FuturePredictor    │    │  LightGBM · XGBoost · CatBoost    │
│  OnlineSelfTuner    │    │  WeightedEnsemble · Optuna 调参    │
│  OKXPaperTrader     │    │  PurgedTimeSeriesCV               │
└──────┬──────────────┘    └───────────┬──────────────────────┘
       │                               │
┌──────▼───────────────────────────────▼──────────────────────┐
│  特征层                                                      │
│  技术指标 · 三重壁垒标签 · FeaturePipeline · FeatureAuditor   │
└──────────────────────────┬──────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────┐
│  数据层                                                      │
│  OKX 公开 REST · SQLite bars.db · Chainlink 基差近似          │
└─────────────────────────────────────────────────────────────┘
```

### 设计原则

| 原则 | 实现 |
|------|------|
| 单一数据源 | `okx_history/bars.db`（ohlcv / meta / funding / 预言机 / 预测审计 / 模拟订单） |
| 无未来函数 | 时间切分 + Purged CV 禁运期 |
| 研究路径用公开行情 | K 线无需密钥；交易走模拟盘 Header |
| 诱多/深跌可熔断 | 基差、CVD、规则可将方向改为 NEUTRAL 或反向 |
| 可观测 | `logs/` 本地日志 + `data/processed/` 审计导出 |

### 目录说明

| 路径 | 职责 |
|------|------|
| `src/data/` | OKX 拉取、库读写、预言机基差 |
| `src/features/` | 指标、标签、特征矩阵 |
| `src/models/` | 树模型、集成、CV、Optuna 调参 |
| `src/pipeline/` | 训练回测、实时循环、未来 K 线、在线微调 |
| `src/trading/` | OKX v5 模拟盘下单 |
| `src/ui/` | Streamlit 终端（主盘 / 训练 / 数据 / 回测） |
| `src/utils/` | 日志、图表 |
| `config/config.yaml` | 品种、壁垒、手续费、训练默认值 |

---

## Web 界面（推荐）

四个页签：

| 页签 | 功能 |
|------|------|
| **主盘** | 实时行情、AI 方向、未来 K 线、模拟盘总闸、对账记录 |
| **训练验证** | 本地训练、Optuna 子模型超参、train/val/test 准确率与混淆矩阵 |
| **数据系统** | OKX 接口冒烟、一键回填至约 2019、手动 6 分钟同步、库表查看 |
| **回测** | 扣费回测、权益曲线、特征重要度 |

侧边栏（手机默认收起，点左上角展开）：预测根数、OKX 模拟密钥、自动同步开关。

**建议首次流程**

1. 数据系统 → 接口冒烟测试  
2. 数据系统 → 一键回填到 2019（耗时较长，保持页面打开）  
3. 训练验证 → 可选「合成样本」快速试跑，或用真实 DB  
4. 主盘观察方向；需要时再开模拟盘总闸  
5. 回测页查看手续费后绩效  

---

## OKX 历史数据

已对公开接口做过核对：

- `GET /api/v5/market/candles`：近期 K 线  
- `GET /api/v5/market/history-candles`：深历史（每页最多 100 根）  
- 分页由交易所要求：`after` 表示取该时间戳**更早**的数据  
- `BTC-USDT-SWAP` 约 2019-11 上线，USDT 永续可交易区间约自 **2019-12-16 UTC**  

日常无需手写分页。Web「一键回填到 2019」或：

```bash
python cli.py ensure-history
```

会自动循环拉取并写入 `bars.db`，直至触及上市边界。

```bash
python cli.py smoke          # 公开接口连通性
python cli.py live-daemon    # 约 6 分钟一轮：拉数 → 对账 → 预测 → 按需重训
```

日志：`logs/btc_predict_YYYYMMDD.log`、`logs/okx_api.log`。

---

## 模型与调优

### 标签

默认 **波动率自适应三重壁垒**（Lopez de Prado 风格）：

- 类别：`0=DOWN` · `1=NEUTRAL` · `2=UP`  
- 止盈 / 止损 / 最大持有根数见 `config/config.yaml` → `target.triple_barrier`

### 集成与权重

`WeightedEnsemble` = LightGBM + XGBoost + CatBoost。  
Purged 时序 CV 上最小化调整后 log-loss（含单边预测惩罚），再归一化为权重。

### 子模型超参（Optuna）

`config.yaml`：

```yaml
training:
  tune_hyperparams: true
  optuna_trials: 12          # 每个子模型的 trial 数
```

Web「训练验证」页或：

```bash
python cli.py evaluate --model lightgbm --max-bars 8000 --trials 8
```

输出：`data/processed/train_validate_report.json`、测试集预测明细 CSV、模型 `models_saved/`。

### 在线更新

`LiveDaemon` / 主盘自动同步约每 6 分钟：

1. 拉最新 K 线  
2. 对账 `prediction_history`  
3. 满足条数时 `OnlineSelfTuner.fine_tune_model` 重训并覆盖 joblib  
4. 残差均值用于价格纠偏  

---

## CLI（可选）

多数能力已进 Web；命令行仍可用：

```bash
python cli.py smoke
python cli.py ensure-history
python cli.py evaluate --model ensemble --trials 10
python cli.py backtest --model lightgbm
python cli.py live-daemon --no-backfill
python cli.py ui --port 8501
python cli.py generate-data --periods 8000   # 合成数据离线试跑
```

---

## 配置摘要

`config/config.yaml` 主要段落：

| 段 | 内容 |
|----|------|
| `data` | 品种、周期、DB 路径 |
| `features` | 均线/RSI/MACD、多周期、CVD、资金费率开关 |
| `target` | 分类/回归、三重壁垒参数 |
| `training` | 模型类型、切分比例、是否 Optuna、trials |
| `backtest` | 本金、手续费、滑点、杠杆、仓位、止盈止损 |

---

## 依赖

见 `requirements.txt`。核心：`pandas` · `lightgbm` · `xgboost` · `catboost` · `optuna` · `streamlit` · `plotly` · `requests`。  
LSTM 路径需要 `torch`（可选）。

---

## 重要说明

1. **模拟盘 ≠ 实盘**。密钥仅用于 OKX 模拟环境 Header。  
2. 合成数据上的夏普/准确率会虚高，请以真实 `bars.db` 的 test 指标为准。  
3. 全量回填至 2019 耗时与磁盘占用都较大，可先用「有限页回填」或 `--max-bars` 试跑。  
4. Chainlink 预言机为研究用基差近似，并非链上权威喂价。  
5. 量化预测有风险，本项目仅供研究，不构成投资建议。

---

## 分支

当前开发分支：`arena/019fdbc3-btc-predict`。
