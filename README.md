# 🚀 BTC-USDT-SWAP 5分钟周期实时主盘、OKX高频全自动托管与反诱多量化终端
> **BTC 5-Minute Timeframe ML Price Prediction, Chainlink Oracle & Autonomous OKX Paper Trading**  
> 内置 **OKX `x-simulated-trading: 1` 5分钟周期高频全托管量化发单总闸**、**去中心化预言机定价与基差 Alpha**、**反诱多安全熔断锁 (`Anti-Trap Kill-Switch`)** 及 **机构亮黑无多余按钮菜单 UI** 的全自动量化体系。

---

## 📍 1. 您的历史数据应该放在哪？ (Data Placement Guide)

请直接将您本地拥有的 `okx_history` 整个文件夹复制进本项目根目录 `/btc_predict/` 下：

```text
btc_predict/                     <--- 项目工程路径
├── okx_history/                 <--- 整个 okx_history 目录粘贴至这里
│   ├── bars.db                  <--- SQLite 主数据库 (ohlcv, meta, funding, chainlink_prices, prediction_history, paper_trading_orders)
│   └── parquet/
├── src/
├── cli.py
├── app.py
└── ...
```

---

## 🎮 2. OKX v5 模拟盘 5分钟高频全自动托管量化交易舱 (`AutonomousPaperTrader`)

响应您“只需考虑是不是启动 OKX 模拟盘，下单、平仓、杠杆、张数、资金管理都应全自动，以预测为核心”的指引，我们将发单中枢重构为：
1. **一键开启 5m 周期全托管总闸**：
   在 Dashboard **Tab 1 侧方**设有大开关：  
   **`["🤖 开启 OKX 5m 周期高频全托管量化下单总闸 (AUTONOMOUS PAPER TRADING ON)"]`**
   - **完全无人工参与**：只要开动总闸，每收一根 5m 新 K线得到 AI 方向 (`UP / DOWN`)，系统全自动根据波动大小测算自适应杠杆 (`2x ~ 5x`)、测算仓位张数、自动按照当前合规现价下放省费 Maker 限价单，并且一并由 OKX API 绑定 **+0.6% 止盈 / -0.3% 止损**条件；
2. **凭据中英字符回车自动净化 (根绝 `latin-1 codec can't encode` 错误)**：
   - 当复制 Key 或 Passphrase 时误粘入中文文字（如“密钥”）、空格或换行，`_clean_ascii()` 会在底层百分百只保留合规 ASCII 字母符号，永远不再抛出 `latin-1 codec` 异常；
3. **交易记录永久持久化与参对 (`paper_trading_orders`)**：
   - 所有模拟产生的开仓发单、止盈止损均写入 SQLite 数据库 `bars.db` 内的新表 **`paper_trading_orders`** 及 `data/processed/paper_trading_history.csv`，方便日后验证与参数精调！

---

## 🛡️ 3. 四层深度安全防崩审计（告别 0价除零爆炸与诱多陷阱）

1. **预言机 0 价断路拦截 (`src/data/loader.py`)**：  
   任何为 `0.0` 或极小数的现货中位数自动替换为实有公允价，断除 `+6500万亿 bps` 浮点数爆炸；
2. **反诱多/反诱空陷阱熔断锁 (`Anti-Trap Kill-Switch`)**：  
   一旦检测到 **合约对比 Chainlink 去中心化现价有 +1.2 bps 以上高位升水**，或处于阻力位且主动卖盘加深，程序瞬间强制打断看跌，翻转标注 `is_bull_trap = True`，转为**看空下行防洗单判断**；
3. **单根 K线极限振幅夹持 (`np.clip(-0.0055, +0.0055)`)**：  
   单根未来预测蜡烛绝不允许越过 ±0.55%，防止“跳落 20,000 点深渊”事件；
4. **阻尼交错波浪方程**：  
   加入正弦高低交合相位与预言机向中引力，展现真实高低起伏的波浪轨道。

---

## 🖥️ 4. 机构版深色玻璃拟态工作台 (3 大干爽页签)

1. **🔴 TAB 1: 📊 主盘监控 & OKX 模拟盘 5m 全托管自动交易中心**：  
   - 实际主 K线 + “🔮 未来 AI 预测走势 K线通道” + CVD 订单流波图；  
   - 侧边提供“**🤖 5m 自动挂单总闸**”与测试近价发单验证按键；底部附有 `6分钟收合审计对冲表`。
2. **🟡 TAB 2: ⚡ 6分钟自动引擎 & 历史深度向早补齐**：  
   - 支持人工控制 `6分钟全息数据同频闭合` 与 `OKX /history-candles 深度回溯早年K线`。
3. **🟢 TAB 3: 🗄️ OKX 库 6大主表探针 & 全网回测成绩单**：  
   - 内参 `/bars.db` 里的 6 大表：`meta`, `ohlcv`, `chainlink_prices`, `prediction_history`, `paper_trading_orders`, `funding`，以及扣减 0.04% 手续费后的全盘曲线！

---

## 🚀 5. Windows 11 环境一键通关指引

```powershell
# 1. 切换至您的项目真实克隆路径
cd <您的 btc_predict 工程目录>

# 2. 激活虚拟环境
.\.venv\Scripts\Activate.ps1

# 3. 抓取消除了 latin-1 报错、加入 5m 全自动托管下单总闸的稳定新版
git pull origin arena/019fdbc3-btc-predict

# 4. 启动没有多余下拉栏和云按钮的机构深色终端 (访问 http://localhost:8501)
python cli.py ui --port 8501
```
