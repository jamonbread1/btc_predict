# 🚀 BTC-USDT-SWAP 5分钟周期实时主盘、预言机对准与反诱多量化终端
> **BTC 5-Minute Timeframe ML Price Prediction, Chainlink Oracle & Anti-Trap Quant System**  
> 具备 **OKX `bars.db` SQLite 数据库自动同步**、**Chainlink 去中心化预言机定价基差 Alpha**、**反诱多安全锁 (`Anti-Trap Kill-Switch`)**、**自适应波动率三重壁垒** 及 **3联动机构深色大图** 的现代实操量化终端。

---

## 📍 1. 您的历史数据应该放在哪？ (Data Placement Guide)

为了在 Windows 11 PC 上让程序瞬间加载您的 `BTC-USDT-SWAP` 历史行情，**请直接将整个 `okx_history` 文件夹放入本项目的根目录 `/btc_predict/` 下**：

```text
btc_predict/                     <--- 您的 btc_predict 项目根目录
├── okx_history/                 <--- 整个 okx_history 目录复制到这里
│   ├── bars.db                  <--- SQLite 主数据库 (ohlcv, meta, funding, chainlink_prices, prediction_history)
│   └── parquet/                 <--- Parquet 格式后备存储
│       └── BTC-USDT-SWAP/
│           ├── bars_1m.parquet
│           ├── bars_5m.parquet
│           ├── bars_15m.parquet
│           ├── bars_1H.parquet
│           ├── ...
├── src/
├── cli.py
├── app.py
└── ...
```

---

## 🛡️ 2. 为什么暴跌阴线到来前不会再“生硬看涨”？（反诱多防线）

1. **🚨 反诱多/反诱空陷阱熔断锁 (`Anti-Trap Kill-Switch`)**：
   - 每次计算未来预测 K线时，系统实时扫描：只要检测到 **合约对比 Chainlink 去中心化现货超过 `+1.2 bps` 升水**（出现多头高位升水假阳突破），或 **处于阻力区但主动卖盘显著大过主买盘**，程序将立刻锁死看多推理！强制反向标注为 **`DOWN (向下回撤)`** 并激活警报卡：  
     `"🚨 做多陷阱预警 (BULL TRAP ALERT): 现货预言机呈现 +1.8 bps 升水且主动卖压升温，严禁追多！"`
2. **🌊 双向交错的金融阻尼波浪发生器 (`Wave-Reverting Trajectory`)**：
   - 为未来 $1 \dots K$ 根 K 线计算开高低收时，内嵌带有阻尼和现货引力的自然交错波动方程，呈现为兼具最高阻力带与探底回拔的**交错波动通道**，彻底替代盲目的一根连阳斜线。

---

## ⚡ 3. 6分钟自动拉取、预言机基差与在线自整对冲 (`LiveDaemon`)

- **6 分钟 (360秒) 闭线更新**：自动抓取刚刚收盘的 5m 闭合 K线；
- **预言机基差 (`oracle_premium`)**：获取 Chainlink 中位数基准价，度量杠杆合约定价与去中心化现货价格间升贴水溢价比；
- **在线收线对撞**：将最新闭平真价填入 `prediction_history`，核对此前的预测正确与否，依据对数损失对集成模型权值弹性精调。

---

## 🖥️ 4. 机构版深色玻璃拟态量化终端（5 大页面视图）

1. **🔴 📊 主盘监控 & 实时预测未来 K线大屏**：历史5m主行情 + EMA 均线 + 未来的预测趋势 K线通道及极差带；实时显示预言机现价与 CVD 量差；内嵌 `6分钟实际对仗审计表`。
2. **🟡 ⚙️ 6分钟自动引擎 & 预言机策略大厅**：手动唤起 6分钟周期抓取与残差微调；支持自调拓展未来预测根数；一键模型自校准重构。
3. **🟢 🧠 算法白盒与防过拟合自检矩阵**：查看 max_depth=5 树深硬约束、最小叶节点 50 与共线性排除列自检白皮书。
4. **🗄️ SQLite 数据库 5 表探针 (Data Explorer)**：在网页内查询本地 SQLite `bars.db` 里的 5 大表：`meta`, `ohlcv`, `chainlink_prices`, `prediction_history`, `funding`。
5. **📈 永续合约实操回测报告**：展示合规手续费 0.04% 约束下的胜率、盈亏比与净值斜率图。

---

## 💡 5. 常见路径故障与命令排查手册 (Troubleshooting)

### Q: 为什么命令行会报错 `can't open file 'cli.py': [Errno 2] No such file or directory`？
- **故障原因**：您当前终端提示符所在的路径（例如 `C:\Users\...\okx-arena-019fd11a-okx`）并不是我们当前这个 `btc_predict` 项目的文件夹所在路径！
- **正确排错步骤**：
  1. 请用 `cd` 命令切换进本项目真实的克隆文件夹：
     ```powershell
     cd C:\Users\k6668\Downloads\btc_predict-arena-019fdbc3-btc-predict
     # 或者您保存项目的对应路径名
     ```
  2. 运行 `dir` 或 `ls` 确认当前屏幕列出的文件包含 **`cli.py`**, **`app.py`**, **`src`** 与 **`okx_history`**。
  3. 然后再次执行页面或训练命令：
     ```powershell
     python cli.py ui --port 8501
     ```

---

## 🚀 6. Windows 11 环境一键启动命令

```powershell
# 1. 切换到正确的项目路径
cd <您的 btc_predict 文件夹路径>

# 2. 激活虚拟环境
.\.venv\Scripts\Activate.ps1

# 3. 拉取最新的反诱多与零报错修正
git pull origin arena/019fdbc3-btc-predict

# 4. 启动机构深色专业看盘大屏 (访问 http://localhost:8501)
python cli.py ui --port 8501
```
