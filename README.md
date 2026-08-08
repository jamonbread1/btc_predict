# btc_predict

BTC-USDT-SWAP 5 分钟周期机器学习方向预测研究终端（OKX 模拟盘）。

## 快速开始

```bash
pip install -r requirements.txt

# 启动 Web 终端（局域网可访问）
python app.py --port 8501
```

浏览器打开 `http://localhost:8501`；同一 Wi-Fi 下手机访问 `http://<电脑局域网IP>:8501`。

## 架构

```
浏览器单页（原生 JS，本地参数存 localStorage，改动不刷新页面）
   │  REST / JSON 轮询
FastAPI (src/web)  ── 后台任务系统 (src/core/jobs.py)
   │                     训练/回测排队互斥，回填可并行，全部可取消
src/core/
   ├─ market_loop.py   唯一行情循环线程：同步→对账→按间隔重训→预测落库
   ├─ settings.py      参数本地持久化 config/user_settings.json
   ├─ services.py      模型注册中心（原子 joblib + 热重载）与服务单例
   └─ signal_engine.py 统一信号：实盘与回测同一套概率→方向逻辑
src/models/  LightGBM · XGBoost · CatBoost · WeightedEnsemble · Optuna(Purged-CV)
src/data/    OKX 公开 REST · SQLite bars.db (WAL + busy_timeout 统一网关)
src/trading/ OKX v5 模拟盘下单 (x-simulated-trading: 1)
```

并发约定：SQLite 连接一律走 `src/utils/db.connect`（busy_timeout 30s + WAL）；
模型文件一律 `BaseModel.save` 原子写；行情同步只有 market_loop 一个拥有者。

## 使用

Web 页签：主盘实况 / 数据系统 / 训练评估 / 策略回测 / 模拟盘 / 设置。
训练、回测、历史回填都在服务端后台执行，页面只轮询状态，长时间任务可切页。

建议首次流程：数据系统 → 冒烟自检 → 回填历史；训练评估 → 合成样本试跑；
主盘观察方向；模拟盘配密钥后手动测试单，再考虑开自动发单总闸。

CLI 仍可用：

```bash
python cli.py smoke              # OKX 公开接口自检
python cli.py ensure-history     # 回填 5m 历史至约 2019-12
python cli.py evaluate --model ensemble --trials 8
python cli.py backtest --model lightgbm
python cli.py live-daemon        # 独立 6 分钟循环（不启 Web 时）
```

## 模型与调优

- 标签：波动率自适应三重壁垒（0=DOWN / 1=NEUTRAL / 2=UP），参数见 `config/config.yaml`。
- 超参：Optuna + purged walk-forward CV（折间禁运期），目标为 log-loss + 防塌缩惩罚，
  结果写入 `models_saved/tuned_hyperparams.json`（唯一来源，live/在线重训复用）。
- 集成权重：子模型各训一次后，在验证集概率上于单纯形内最小化 log-loss（SLSQP）。
- **在线迭代：默认手动**。在「训练评估」页点「迭代一次」（或 `POST /api/jobs {"kind":"retrain"}`），
  用最近 6000 根重训 live 模型并热替换；设置页可打开 `自动在线迭代`（按间隔触发）。
- 行情循环双频：高频轻量拉取（默认 15s，只拉最新几根 + 对账刷新偏差），
  完整周期（默认 90s，预言机/预测/落库）均可在设置页调整。

## 因子引擎与双引擎预测

因子引擎（`src/features/factor_engine.py`）按组登记产出因子，外部数据缺失的组置中性 0，
特征审计器会自动剪掉常量列：

| 组 | 内容 | 数据源 |
|----|------|--------|
| 量价与技术 | 波动率/Hurst/EMA/RSI/MACD/布林/ATR/VWAP 等 | K 线（已有 indicators） |
| K线微观结构 | 收盘位置、上下影线占比、区间/量能 z、短期自相关 | K 线代理 |
| 衍生品 | 资金费率 z、OI 变化与 z、多空持仓比、主动买卖失衡 | `derivatives` 表（行情循环每周期快照同步） |
| 对账偏差 | 预测偏差滚动均值/波动/命中率/偏差 z/新鲜度 | `reconciliation` 对账表 |
| 情绪 | Fear & Greed 指数归一与变化、RSS 新闻情绪（关键词词典）及均线、综合分 | `sentiment` 表（行情循环节流 30min 同步，免密钥） |
| 挖掘因子 | 自动挖掘激活的因子 `mf_<id>`（方向归一：值大=看多下一根） | `factor_library` 表（训练页手动挖掘） |

情绪组是轻量弱因子：F&G 取之 alternative.me 免费 API，新闻情绪是标题关键词打分（可解释，
不是 NLP 模型）。只参与因子与观察，不单独决定交易。

双引擎（主盘卡片，`/api/market/engines`）：
- **LGBM offset 因子模型**：回归预测未来 N 根收益率 → val 集 Platt 校准映射涨跌概率；
- **统计引擎**：`current_return_z` 分桶概率模型（Beta 平滑，纯直方图统计）；
- 融合权重 = 各自测试集样本外方向准确率相对 50% 的边际；卡片上的「预期准确率 / 样本 / 命中」
  均为样本外真实统计，不是收益保证，也不承诺超额（真实 5m 方向命中率通常只有 50% 出头）。

## 固定单根预测与盘中实时信号

- **固定单根**：只预测下一根 5m K 线方向（`target.forward_periods: 1`）。多步外推已弃用——
  多根未来路径本质是到目标价的单调插值，无任何信息量。三重壁垒标签随之禁用
  （它描述"未来 N 根内先触碰 TP/SL"，与单根方向目标不一致；其 O(n×12) Python 循环也一并省掉），
  微噪声阈值同步降到 0.0004（≈0.5×单根 σ；旧值 0.0015 配单根会让 ~94% 样本落入 NEUTRAL）。
  对账每根结算，偏差面板样本量 ×3。
- **盘中实时信号**（`/api/market/live`，前端每 10s 刷新，参考 bocaiji.cc 的交互）：
  统计量锚定当前周期 open，z 随周期推进从 0 长到完整单根 z，概率自然从 50% 收敛到引擎的正式预测；
  展示周期 open/现价/本周期涨跌/剩余倒计时 + 双引擎实时概率 + 迷你概率曲线。
  盘中概率用的是不完整信息，准确率口径仍以收盘后结算为准。
- **自动因子挖掘**（训练页按钮 → `factor_library` 表）：约 53 个候选算子×窗口，
  对下一根收益率计算 RankIC（前 70% 训练段 / 后 30% OOS 段）；
  `|IC_oos| ≥ 0.015` 且两段子样同号即激活，最多 10 个自动注入特征矩阵（`config.mining` 可调）。
  挖与用共享同一份算子实现，所见即所得。

## 对账表（reconciliation）

每次预测到期结算时，除审计表外同步落一行到 `reconciliation` 表
（target_ts, engine, 预测/实际价、残差、bps、命中、结算时间）。它是偏差面板的同源数据，
也是因子引擎「对账偏差」组的数据源——偏差本身被当作因子反馈进训练。
库表预览（数据系统页）可直接查看。

## 模拟盘风控护栏

在原有置信度/确认/冷却/限频/成本过滤之外，新增三道闸（`config.yaml paper_trading`）：
- **日内亏损熔断**（max_daily_loss_pct）：当日估算亏损超本金比例 → 跳过新开仓；
- **总回撤停机**（max_total_drawdown_pct）：估算权益回撤超阈值 → 停机并持久化，
  只能在模拟盘页手动「解除停机」；
- **震荡市过滤**（ranging_filter）：均线走平 + 波动收缩（绝对地板或压缩基线）时不开仓。

估算口径：订单按 TP/SL 在历史 K 线上本地模拟了结（同根双触发取最坏、超期按收盘平），
扣近似费用——是本地估算值，与交易所账单可能有出入。

## 预测偏差（残差）目标

主盘「预测偏差」面板展示已结算预测的残差（实际收盘 − 预测收盘）：逐条柱子、10 点滚动均值、
均值/std/命中率与当前纠偏量。第一阶段目标：偏差均值贴近 0 且波动稳定（|mean| ≤ 110 即视为合格区间）。
纠偏策略读 `config.yaml online.bias`（window/shrink/clip_usd），作用于未来 K 线预测的价格端。

## 1m K 线合成 5m（结论）

OKX 的 1m 与 5m 同源，**已收盘历史两者聚合结果一致，不会变更准**；合成的价值在近端：
当前未收盘 5m bar 的内部结构与近端缺口的高分辨率补齐。用法：

- 数据系统页点「1m → 5m 合成近端」（最近 ~36 根 REPLACE 刷新，更早历史只增不改）
- 或设置页打开「用 1m K 线合成近端 5m」，完整周期内自动执行

## 参数与配置（全部生效，无硬编码）

| 位置 | 控制内容 |
|------|----------|
| 设置页 / `config/user_settings.json` | UI 参数：预测根数、同步/高频间隔、自动循环、自动迭代开关、1m 合成开关 |
| `config/config.yaml signal` | 方向信号门槛（min_class_prob / min_prob_gap / min_confidence）与陷阱防护阈值 |
| `config/config.yaml online.bias` | 偏差纠偏窗口、收缩系数、限幅 |
| `config/config.yaml paper_trading` | 模拟盘执行：置信度/冷却/小时限频/连续确认/杠杆/仓位/TP-SL/限价偏移 |
| `config/config.yaml training` | 切分比例、是否调参、Optuna trials、CV 折数与禁运期 |
| `config/config.yaml backtest` | 本金、费率、滑点、杠杆、信号滞后、冷却等回测全参数 |

## 数据

- `okx_history/bars.db`：ohlcv / meta / funding / derivatives / sentiment / chainlink_prices / prediction_history / reconciliation / paper_trading_orders / factor_library。
- OKX `BTC-USDT-SWAP` 5m 可回填至约 2019-12-16；衍生品主动买卖量走现行端点
  `/api/v5/rubik/stat/taker-volume`（旧 `contracts/taker-volume` 已 404 下线，
  抓取层对 404 端点自动熔断停用进程内重试）。
- 预言机为研究用基差近似，非链上权威喂价。

## 说明

1. 模拟盘 ≠ 实盘；密钥仅存本机 `.secrets/okx_paper.json`（已 gitignore）。
2. 合成数据指标虚高，以真实库 test 指标为准。
3. 本项目仅供研究，不构成投资建议。
