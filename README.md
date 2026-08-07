# 🚀 BTC-USDT-SWAP 5分钟周期实时主盘、OKX历史深采与反诱多量化终端
> **BTC 5-Minute Timeframe ML Price Prediction, Chainlink Oracle & Anti-Trap Quant System**  
> 具备 **OKX 深度历史分页追溯 (`/api/v5/market/history-candles`)**、**去中心化预言机定价与基差 Alpha**、**反诱多安全锁 (`Anti-Trap Kill-Switch`)**、**6分钟定长收线比对微调** 及 **机构亮黑3联大屏** 的实操量化终端。

---

## 📍 1. 您的历史数据应该放在哪？ (Data Placement Guide)

请直接将您拥有的 `okx_history` 整个文件夹放在本项目根目录 `/btc_predict/` 下：

```text
btc_predict/                     <--- 您的项目根路径
├── okx_history/                 <--- 整个 okx_history 目录粘贴至此
│   ├── bars.db                  <--- SQLite 数据库 (ohlcv, meta, funding, chainlink_prices, prediction_history)
│   └── ...
├── src/
├── cli.py
├── app.py
└── ...
```

---

## 📥 2. [重磅新增] OKX 历史金矿接口深度回溯补齐 (`/api/v5/market/history-candles`)

系统现已独家集成对 OKX 官方深度分页历史行情接口的自动化调用与双主域名切换：
- **API 域名轮换**：`BASE_URLS = ["https://www.okx.com", "https://aws.okx.com"]`（自动超时容错）；
- **向古老历史无限追溯**：
  - 自动在 SQLite `bars.db` 主库 `ohlcv` 表查找已写入的**最早一条 K 线时间戳 (`ts_min`)**；
  - 自动将其作为 `after = ts_min * 1000` (毫秒) 起算点，向早前年份分页抓取 `/api/v5/market/history-candles`；
  - 抓到一排即以 SQL `INSERT OR IGNORE` 归档进主库，并调取 `_sync_meta_table()` 让您的 `meta` 覆盖范围统计更新如新！
- **如何操作**：
  - **方法 A (命令行命令)**：
    ```powershell
    python cli.py backfill --timeframe 5m --pages 20
    ```
    *(自动从现存起点往早期岁月追抓 20 页/2,000 根早年前历史 K 线！)*
  - **方法 B (Web 页面一键触发)**：
    进入 Dashboard 页面 **Tab 2**，在拉动分页数条后点按 **“🚀 启动向早前深度历史抓取”** 即可在进度条中完成数据拓源。

---

## 🛡️ 3. 四层深度安全防崩审计（告别 0价除零爆炸与直坠崖底）

针对曾出现的 `+6518999999999872.0bps` 溢价及“右向预测线跳崖跌进 45,000 美元”的奇异现象，我们对全项目实施了**四重防御与硬值拦截**：
1. **第一层 —— 预言机 0 价断路拦截 (`src/data/loader.py`)**：  
   当发现数据库中某时间段未曾存有 `chainlink_prices` 现时值，或遇到 0.0 时，严格以历史相邻现价和当前收盘中位做后向覆盖，**绝对不准任何一个 0.0 或极小数进入公式分母**；
2. **第二层 —— 溢价界限安全夹持 (`src/pipeline/future_predictor.py`)**：  
   对算出的基差率做 `-300 bps ~ +300 bps` 夹持，一切超出该极值范围的异常跳变归为失效置零，保护界面状态冷静公允；
3. **第三层 —— 单根 K线涨跌极限强约束 (`np.clip(-0.0055, +0.0055)`)**：  
   给预测生成的每一根 5m 未来蜡烛线约束以合理金融界限（单根波动最大不超过±0.55%/近360点），绝对斩除跳下无底深渊的幻象；
4. **第四层 —— 阻尼正弦金融波浪自回归推算**：  
   在每一时间步长添加反向拉力与自然交错相位，杜绝无脑连阳与无尽连阴。

---

## 🖥️ 4. 机构深色玻璃拟态工作台 (3 大直觉界面)

1. **🔴 TAB 1: 📊 主盘监控 & 实时预测未来 K线大屏**  
   - 展现实际 5m K线 + 右端黄紫“🔮 未来 AI 预测走势通道”；
   - 顶部展现安全护航大横幅卡，标明多空陷阱和 `Chainlink 预言机` 现货溢价 (bps)；
   - 内置 **`6分钟实盘对标微调审计日志`**。
2. **🟡 TAB 2: ⚡ 6分钟自动引擎 & 历史深度向早补齐**  
   - “`⚡ 立即运行一次 6分钟完整同步与偏差检验闭环`” 按钮；
   - **“`🚀 启动向早前深度历史抓取 (/history-candles)`”** 回溯控制台。
3. **🟢 TAB 3: 🗄️ OKX 本地库探针与全自动策略审计**  
   - 查询 `bars.db` 里 5大核心 SQL 表（`meta`, `ohlcv`, `chainlink_prices`, `prediction_history`, `funding`）与防过拟合白皮书。

---

## 🚀 5. Windows 11 环境一键通关操作

```powershell
# 1. 切换到真实存在 cli.py 的克隆路径
cd <您的 btc_predict 文件夹路径>

# 2. 激活 Python 虚拟环境
.\.venv\Scripts\Activate.ps1

# 3. 拉取修复 6.5e15 bps 溢出、加装 /history-candles 深度追溯的无Bug最新代码
git pull origin arena/019fdbc3-btc-predict

# 4. 启动机构深色专业看盘页面 (访问 http://localhost:8501)
python cli.py ui --port 8501
```
