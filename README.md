# 🚀 BTC-USDT-SWAP 5分钟周期实时主盘、OKX深采与反诱多量化终端
> **BTC 5-Minute Timeframe ML Price Prediction, Chainlink Oracle & Anti-Trap Quant System**  
> 具有 **OKX 深度向早前自动检测探采 (`/api/v5/market/history-candles`)**、**去中心化预言机定价与合约基差 Alpha**、**反诱多熔断安全锁 (`Anti-Trap Kill-Switch`)**、**6分钟闭合校验在线自适微调** 及 **机构亮黑3联大盘** 的实操量化终端。

---

## 📍 1. 您的历史数据应该放在哪？ (Data Placement Guide)

请直接将您本地保存有 `bars.db` 与 `parquet` 的 **`okx_history`** 整个文件夹复制进本项目根目录 `/btc_predict/` 下：

```text
btc_predict/                     <--- 项目真实工程根路径
├── okx_history/                 <--- 整个 okx_history 粘贴至此
│   ├── bars.db                  <--- SQLite 数据库 (ohlcv, meta, funding, chainlink_prices, prediction_history)
│   └── parquet/
│       └── BTC-USDT-SWAP/
│           ├── bars_1m.parquet
│           ├── bars_5m.parquet
│           ├── ...
├── src/
├── cli.py
├── app.py
└── ...
```

---

## 📥 2. OKX 深度向早前回溯自动检测与抓取 (`/api/v5/market/history-candles`)

系统内置了 **“最早历史边界自检与探前采集发动机 (`OKXHistoryBackfill`)”**：
- **向早前回溯的含义**：  
  当连接数据库后，程序会执行 `SELECT MIN(ts) FROM ohlcv WHERE symbol='BTC-USDT-SWAP' AND bar='5m'`，获取到我们在本地已存有最古老的一条 K 线 Unix 时间戳 `ts_min`。  
  随后系统以此起点，设定 `after = ts_min * 1000` (毫秒) 作为向早前请求的页标，循环向 OKX 历史分页接口 `/api/v5/market/history-candles` 询问**“到底有没有比我当前数据更早期的记录？”**：
  - 如果接口回传记录早于 `ts_min`，系统即知存在更多往年历史，自动分页向早前年份深挖并执行 SQL `INSERT OR IGNORE` 导入 `ohlcv`，让历史库存不断拓补；
  - 如果接口返回空或已抵达官方合约最老上限，系统报告：`"📊 经自检，当前 SQLite 数据库最早 K线点位已达到 OKX 官方历史接口上限！"`
- **操作指南**：
  - **命令一击即启**：
    ```powershell
    python cli.py backfill --timeframe 5m --pages 20
    ```
  - **Web 图形点选**：
    在 Dashboard 页面 **Tab 2**，可以在滑块选定后点击 **“🚀 启动向早前深度历史抓取 (/history-candles)”** 即可。

---

## 🧠 3. 针对“2024年大牛市”等特殊行情机制的防先验洗脑机制

在全历史模型训练中，为防止树模型被例如**2024年由单边现货 ETF 带动的大阳线上攻大牛市 (Bull Regime Specific Bias)** 的特殊单向统计结果严重洗脑、产生盲目死多的偏斜判断，系统实施了 2 大量化训练调节准则：

1. **半衰期近因权重指数衰减 (`Exponential Recency Weighting`)**：  
   赋予距离当前实盘较近的震荡与平衡 K线样本为正常满额训练比率 ($W=1.0$)；而对早年例如 2024 年单边极端牛市年份产生的离远期历史 K 线，其抽样权重依据半衰期平滑下降至 $0.30 \sim 0.40$。
2. **极端单边行情自适应阻尼 (`Regime-Conditioned De-weighting`)**：  
   在输入样本集被构建时，对连续上冲超 10 根且呈现预言机极度正升水的极端大阳段，额外乘以防洗脑抑制系数 $0.45$，使算法不仅能够学习多空交战的技术指标规律，同时绝对不因特殊牛市阶段而偏爱单边连涨假象。

---

## 🛡️ 4. 零报错接口兼容说明 (`evaluate_new_bar_and_tune` & Timestamp)

- **Timestamp 标量零 `AttributeError` 保护**：  
  严格重塑所有解析 OKX 报文与时钟戳的模块 (`_rows_to_dataframe`)，切分单条标量构造与表结构矢量的时空边界，绝对禁止对单个 `pd.Timestamp` 标量误用 `.astype()`。
- **向后兼容双名接口机制**：  
  在 `OnlineSelfTuner` 类同时公布主方法 `evaluate_all_pending_predictions(...)` 与对付别名 `evaluate_new_bar_and_tune(...)`，彻底解决 `'OnlineSelfTuner' object has no attribute 'evaluate_new_bar_and_tune'` 提示，确保新老版本均平稳对接。

---

## 🖥️ 5. 机构亮黑终端 3 大精要视口

1. **🔴 TAB 1: 📊 主盘监控 & 实时预测未来 K线大屏**：  
   - 展现实际 5m K线 + 右端延伸的 AI 预测趋势通道与公允极限带；
   - 实时呈现预言机现货现价与 CVD 量态；底部直览 `6分钟收单实对审计追踪表`。
2. **🟡 TAB 2: ⚡ 6分钟自动引擎 & 历史深度向早补齐**：  
   - 前端人工一键控制 `6分钟收线同步对付` 与 `OKX /history-candles 深究历史抓取`。
3. **🟢 TAB 3: 🗄️ OKX 本地库探针 & 纯净组防偏白皮书**：  
   - 网页直接检视本地 `/bars.db` 里的 5 大 SQL 表与合规减费 0.04% 的实测曲线！

---

## 🚀 6. Windows 11 环境直接体验方法

```powershell
# 1. 切换至您的项目真实路径
cd <您的 btc_predict 根目录>

# 2. 拉取带有防 Timestamp 标量报错及双名容错的最新优化代码
git pull origin arena/019fdbc3-btc-predict

# 3. 打开深度优化过的亮黑金融桌面端 (访问 http://localhost:8501)
python cli.py ui --port 8501
```
