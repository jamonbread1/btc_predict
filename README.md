# btc_predict

BTC 短周期方向预测：**只预测下一根 K 线**，双引擎实时概率，中文界面。

设计参考 [bocaiji.cc](https://bocaiji.cc/)：因子引擎 + 统计引擎并行、多周期展示、约 10 秒刷新、方向/概率/信号强度/分位/预期准确率一体呈现。

---

## 一、核心设计原则

1. **单根目标**  
   不再预测「未来 N 根路径」。只输出「下一根 1m（或聚合后的展示周期）相对当前的涨跌方向 + 概率」。  
   这样可以避免「一旦给出 UP 就连续多根锁死」的问题，概率会随新 K 线自然波动。

2. **双引擎**  
   - **因子引擎**：多因子打分 → 逻辑映射概率（可替换为 LGBM / 自动挖掘因子）。  
   - **统计引擎**：`current_return_z` 分桶经验概率（纯统计，可解释、可做 baseline）。  
   两者独立计算，前端并排展示，便于互相校验。

3. **实时**  
   数据源为 OKX 现货 1m K 线；Web 每约 10 秒请求一次 `/api/predict`，更新方向、概率与曲线。

4. **展示周期与预测解耦**  
   预测始终基于 1m 序列（更灵敏）。  
   顶部「5m / 15m / 1h」只影响「当前周期开盘价、本周期涨跌幅、剩余时间」等状态栏，不改变引擎内部目标。

---

## 二、技术架构

```
OKX REST (1m candles)
        │
        ▼
 LiveFetcher  ──►  DualEngineService
                      ├─ FactorEngine   → PredictionResult
                      └─ StatBucketEngine → PredictionResult
        │
        ▼
 FastAPI  /api/predict  +  中文单页 (templates/index.html)
        │
        ▼
 浏览器轮询 (~10s)  更新双引擎卡片 + 概率曲线
```

### 目录结构

```
btc_predict/
  okx/                 # OKX 客户端（正确 endpoint + 重试 + host 故障转移）
  data/
    live_fetcher.py    # 拉取 1m K 线等
  predict/
    single_bar.py      # 通用 PredictionResult
    factor_engine.py   # 因子引擎
    stat_engine.py     # 统计引擎（z 分桶）
    dual_engine.py     # 双引擎编排 + 周期状态
  web/
    app.py             # FastAPI
    templates/
      index.html       # 中文实时界面
  demo_live.py         # 命令行快速验证
```

---

## 三、OKX 数据层（稳定性）

### 正确路径（已修复）

| 用途 | 路径 | 主要参数 |
|------|------|----------|
| Taker 成交量 | `/api/v5/rubik/stat/taker-volume` | `ccy`, `instType=SPOT\|CONTRACTS`, `period` |
| 合约 Taker | `/api/v5/rubik/stat/taker-volume-contract` | `instId`（如 BTC-USDT-SWAP） |
| K 线 | `/api/v5/market/candles` | `instId`, `bar=1m` |

旧错误路径 `/api/v5/rubik/stat/contracts/taker-volume` 会直接 404，已废弃。

### 稳定性手段

- `requests.Session` + `urllib3.Retry`（429/5xx、指数退避、尊重 Retry-After）
- Host 故障转移：`www.okx.com` ↔ `aws.okx.com`
- SSL / 连接错误单独捕获并短暂休眠后换 host
- Taker 失败不阻断核心 K 线（graceful degradation）

实现见 `btc_predict/okx/client.py`、`endpoints.py`。

---

## 四、预测引擎说明

### 4.1 统一输出 `PredictionResult`

| 字段 | 含义 |
|------|------|
| `direction` | `UP` / `DOWN` / `NEUTRAL` |
| `prob_up` / `prob_down` | 下一根上涨/下跌概率 |
| `confidence` | 置信度 0~1 |
| `signal_strength` | 原始信号强度（可正可负） |
| `expected_accuracy` | 粗略预期准确率（可后续用真实校准替换） |
| `meta` | 引擎私有诊断信息（z、分桶样本数、特征等） |

### 4.2 因子引擎（`FactorEngine`）

当前为**可解释的多因子线性组合**，不是黑盒 LGBM（方便先跑通链路，后续可替换）：

- `ret_z`：短期收益 z-score  
- `mom_5`：近 5 根收益和  
- `rsi_dev`：RSI(14) 相对 50 的偏离  
- `vol_ratio`：短/长波动率比  
- `range_pos`：价格在近期高低区间中的位置  

打分后经 logistic 映射为 `prob_up`。  
低 edge 时强制 `NEUTRAL`，避免噪声方向。

### 4.3 统计引擎（`StatBucketEngine`）

对齐 bocaiji 的「current_return_z 分桶」思路：

1. 在历史 1m 上计算滚动 z-score；  
2. 对有效样本做等频分桶（`qcut`）；  
3. 每个桶统计「下一根上涨」的经验频率；  
4. 当前 z 落入最近桶 → 得到 `prob_up`；  
5. 输出信号强度、历史强度分位、分桶样本数。

无需模型文件，冷启动即可用，适合作为 baseline 与因子引擎对照。

### 4.4 双引擎服务（`DualEngineService`）

- 一次拉取 1m 数据；  
- 并行调用因子 + 统计；  
- 计算展示周期的 open / 涨跌幅 / 剩余秒数 / offset；  
- 维护最近约 60 个概率点，供前端画「实时概率曲线」。

---

## 五、实时界面

### 启动

```bash
pip install -r requirements.txt
uvicorn btc_predict.web.app:app --host 0.0.0.0 --port 8000
```

浏览器打开：`http://127.0.0.1:8000`

### 界面要素（中文）

- 顶部周期切换：5m / 15m / 1h  
- 状态栏：周期开盘价、最新价、本周期涨跌、offset、剩余时间、服务器时间  
- 左卡 **因子引擎**：方向、涨跌概率、进度条、信号强度、历史强度分位、预期准确率、置信度  
- 右卡 **统计引擎**：同上 + 分桶样本数  
- 底部 **实时概率曲线**：因子（蓝）与统计（橙）的 `prob_up` 时间序列  
- 约 10 秒自动刷新  

命令行验证（无 Web）：

```bash
python -m btc_predict.demo_live
```

---

## 六、与 bocaiji 的对应关系

| bocaiji | 本仓库 |
|---------|--------|
| 因子引擎（LGBM offset） | `FactorEngine`（当前多因子；可换 LGBM） |
| 统计引擎（current_return_z 分桶） | `StatBucketEngine` |
| 多周期 5m/15m/1h | 展示周期切换 + 状态栏 |
| 涨跌概率 / 信号强度 / 分位 / 预期准确率 | `PredictionResult` 全字段 |
| 实时概率曲线（约 10s） | `/api/predict` + 前端 canvas |
| 基于 1m K 线 | OKX 现货 1m |

差异说明：bocaiji 使用 Binance + 可能更重的 LGBM；本仓库优先 **链路正确、可解释、易替换**，因子侧先用显式因子，便于后续接自动挖掘（计划 C）。

---

## 七、后续：计划 C 自动因子挖掘（概要）

目标：从 1m 特征中自动搜索有效因子 → 写入因子库 → 定期评估衰减 → 供因子引擎加载。  
详细实施步骤见对话中的说明；代码骨架将单独迭代，不阻塞当前双引擎界面使用。

---

## 八、免责声明

本项目仅供研究与学习，不构成任何投资建议。数字资产波动极大，请自行承担风险。
