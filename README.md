# 🚀 BTC-USDT-SWAP 5分钟周期实时主盘、预言机对齐与微调自适应量化终端
> **BTC 5-Minute Timeframe ML Price Prediction, Chainlink Oracle & Self-Tuning System**  
> 内置 **OKX `bars.db` SQLite 与 Parquet 自动识别**、**Chainlink 去中心化预言机定价对准**、**6 分钟定时自动同步与实对微调 (`OnlineSelfTuner`)**、**自适应对数损失加权集成 (`AdaptiveEnsemble`)** 与 **3联动深色金融大幕** 的实战量化系统。

---

## 📍 1. 您的历史数据应该放在哪？ (Data Placement Guide)

为了在 Windows 11 PC 上让程序一秒读取您的 `BTC-USDT-SWAP` 历史行情，**请直接将整个 `okx_history` 文件夹放入本项目的根目录 `/btc_predict/` 下**：

```text
btc_predict/                     <--- 您的项目根目录
├── okx_history/                 <--- 整个 okx_history 目录粘贴至此
│   ├── bars.db                  <--- SQLite 数据库 (ohlcv, meta, funding, chainlink_prices, prediction_history)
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

## ⚡ 2. 6分钟自动同步循环、预言机现货基差与“预测收盘对账微调器 (`OnlineSelfTuner`)”

### (1) 为什么选择 6 分钟 (360秒) 定期轮询？
- `BTC-USDT-SWAP` 5分钟 K线每 5 分钟闭合一根。设定 **每 6 分钟 (360秒)** 轮询调度一次，能够优雅稳步地截获刚完美收盘闭合的一笔全新 K 线，并且兼顾 Chainlink 预言机在去中心化网络上的中位数同步延迟。

### (2) 去中心化预言机表 `chainlink_prices` & 合约基差 (`oracle_premium`)
- 数据库自动创建并维护表 `chainlink_prices`（存储去中心化基准定价）；
- 计算核心指标 **`oracle_premium`**：
  $$\text{Oracle Premium} = \frac{\text{Swap Close} - \text{Chainlink Price}}{\text{Chainlink Price}}$$
  - 当基差大幅为正，反映合约杠杆情绪化升水；大幅为负表明空头砸盘超跌。模型据此捕捉套利均值回归因子。

### (3) 实战预测记录表 `prediction_history` & 在线自适应调重 (`OnlineSelfTuner`)
- 每次生成预测，系统将推演收盘价及方向写入表 `prediction_history`；
- **真实检验闭环**：每隔 6 分钟收到新的闭合 5m 收盘价 `actual_close`，自动对比此前预测，填入 `is_correct` (1=准, 0=偏) 与 `residual` (实际-预测误差)；
- **在线精调建树**：如遇收敛偏离，触发 `tuner.fine_tune_model()`，基于独立验证集对 `LightGBM` + `XGBoost` + `CatBoost` 的权重比动态自适应优化！

---

## 🖥️ 3. 深色玻璃拟态量化工作台（5 大页面视图）

1. **📊 实盘 K线、预言机基差与走势大幕**  
   - 展现含 **Chainlink 现货预言机基点溢价 (bps)** 与 **CVD 主买卖量差** 的 3联主图；
   - 末端无缝绘制向右伸展的 **"AI 未来预测蜡烛图 (Predicted Trajectory)"**；
   - 底部内置 **“🎯 在线预测比对与新K线收盘微调跟踪日志”**，每 6 分钟直视此前预测实战准确命中！
2. **⚙️ 6分钟爬取 & 在线微调监控中心**  
   - 支持前端一键拉起“`⚡ 手工执行一次 6分钟同步与残差检核循环`”；可自调未来图表蜡烛数；支持触发精建树。
3. **🧠 算法白盒与防过拟合自检矩阵**  
   - 展示过拟合自控规范 (`max_depth=5`, 最小样本数 `50`, `L1/L2` 强惩罚) 与共线性剪枝列表 (`r>0.95` 消融)。
4. **🗄️ SQLite 数据库与预言机表探针 (Data Explorer)**  
   - 内观 `bars.db` 里5大标准表：`meta`, `ohlcv` (K线), **`chainlink_prices`** (去中心化预言机), **`prediction_history`** (对战实归记录), `funding`。
5. **📈 永续合约回测与交易单据审计**  
   - 独立测试区段内加入 0.04% 手续费后的净值表现、夏普比率、最大回撤及每笔订单审计。

---

## 🚀 4. Windows 11 环境启动实操

```powershell
# 1. 激活虚拟环境
.\.venv\Scripts\Activate.ps1

# 2. 启动亮黑金融量化终端 Web App (默认端口 8501)
python cli.py ui --port 8501

# 3. 在命令行开启 24/7 的 6分钟在线同步、预言机抓取与闭盘比对精进守护进程
python cli.py live-daemon --interval 360

# 4. 在命令行测试自适应对数集成算法在合规手续费条件下的策略战绩
python cli.py backtest --model ensemble
```
