# 🚀 BTC-USDT-SWAP 5分钟周期实时主盘、预言机与 OKX 模拟交易终端
> **BTC 5-Minute Timeframe ML Price Prediction, Chainlink Oracle & OKX Paper Trading System**  
> 内置 **OKX `/api/v5/market/history-candles` 深度向早前探采**、**Chainlink 去中心化预言机基差 Alpha**、**反诱多熔断安全锁 (`Anti-Trap Kill-Switch`)**、**6分钟闭合自对微调** 及 **OKX v5 模拟盘 5分钟高频限价挂单 (`x-simulated-trading: 1`)** 的全栈实操终端。

---

## 📍 1. 您的历史数据应该放在哪？ (Data Placement Guide)

请直接将您本地拥有的 `okx_history` 整个文件夹复制进本项目根目录 `/btc_predict/` 下：

```text
btc_predict/                     <--- 项目工程路径
├── okx_history/                 <--- 整个 okx_history 目录复制到这里
│   ├── bars.db                  <--- SQLite 主数据库 (ohlcv, meta, funding, chainlink_prices, prediction_history)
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

## 🎮 2. [新增重磅] OKX v5 模拟盘 5m 高频限价交易下单中心 (`OKXPaperTrader`)

系统已在前端与内核提供专对于 OKX 永续合约模拟实操的全量交易交互协议：
- **核心安全保障 (`x-simulated-trading: 1`)**：  
  发送的每一个 HTTP API Header 中，强制附加 OKX 官方认定的模拟盘请求头部 `"x-simulated-trading": "1"`，零真金实金风险，放心开展自动高频开建仓策略测试。
- **智能 Maker 限价挂单与同单止盈止损**：
  - 依据刚闭合的 5m AI 预测方向 (`UP` / `DOWN`)，为下单单价计算最优 Maker 挂单限价 (`last_close * 0.9998 / 1.0002`)；
  - 运用 OKX v5 `attachAlgoOrds` 协议，在提交限价开仓单时，同步捆绑 **止盈触发委托 (`tpTriggerPx`, 默认 +0.6%)** 与 **止损触发委托 (`slTriggerPx`, 默认 -0.3%)**；
- **如果在界面没有填入 Key 会怎样？**  
  系统内置了内存级仿真记录单，即时不填凭据也可以在界面点击【🚀 立即发送一笔限价挂单】来验证发单规则、价格与止盈止损挂盘日志！

---

## 📥 3. OKX 深度向早前回溯自动检测与抓取 (`/api/v5/market/history-candles`)

- **向早前回溯的含义**：  
  当连接数据库后，程序自动定位 `ohlcv` 表**已存有的最早一条 K 线 Unix 时间戳 (`ts_min`)**，以此作为 `after = ts_min * 1000` (毫秒) 翻页参数，向 OKX 历史分页接口 `/api/v5/market/history-candles` 无尽开采早年历史 K 线，自动将其写入 SQLite 并实时刷新 `meta` 表！
- **如何追抓早年行情**：
  ```powershell
  python cli.py backfill --timeframe 5m --pages 20
  ```
  *(也可进入 Dashboard 页面 **Tab 3** 点击按钮操作)*

---

## 🛡️ 4. 彻底反诱多/诱空与自然金融波浪预测引擎

1. **🚨 反诱多/反诱空安全卫士 (`Anti-Trap Kill-Switch`)**：
   - 每次推导时，一旦发现 **合约相对于 Chainlink 现货超过 `+1.2 bps` 升水**，或 **出现主动卖盘打压 (`sell_vol`)**，程序强制打断看涨预测！触发 `is_bull_trap = True`，转为**看空回抽防洗单判断**！
2. **🌊 阻尼正弦金融波浪发生器 (`Wave-Reverting Trajectory`)**：
   - 给未来 K线注入自回归阻尼正弦波动与预言机中线拉引方程，彻底根除“在暴跌阴线前依然往右上角倾斜画直涨”的误区。

---

## 🖥️ 5. 机构暗黑工作台 4 大专精功能页签

1. **🔴 TAB 1: 📊 主盘监控 & 实时预测未来 K线大屏**：  
   - 实盘 K线 + EMA均线 + 未来的预测趋势 K线通道及置信带；内嵌 `6分钟实盘收盘对标日志`。
2. **🎮 TAB 2: ⚡ OKX 模拟盘 5m 高频限价下单终端 (Paper Trading)**：  
   - 输入并联通 OKX 模拟盘凭据，按 5m 最新建议自动计算并下限价 Maker 挂单与止盈止损。
3. **🟡 TAB 3: 🛠️ 6分钟自动引擎 & 历史深度向早补齐**：  
   - 6分钟周期抓取与残差微调；支持自动从 `/api/v5/market/history-candles` 回抓旧线。
4. **🟢 TAB 4: 🗄️ OKX 数据库 5 表探针 & 全盘量化回测**：  
   - 内视 `/bars.db` 里的 5 大 SQL 表与带 0.04% 手续费扣去条件后的回测业绩。

---

## 🚀 6. Windows 11 环境直接运行方法

```powershell
# 1. 切换进入真实的工程目录
cd <您的 btc_predict 文件夹路径>

# 2. 激活虚拟环境
.\.venv\Scripts\Activate.ps1

# 3. 拉取最新的 OKX 模拟下单与自动化代码
git pull origin arena/019fdbc3-btc-predict

# 4. 开启机构级暗黑控制台 (访问 http://localhost:8501)
python cli.py ui --port 8501
```
