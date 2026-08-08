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
- 在线更新：market_loop 每 `retrain_every_bars` 根新 K 线重训并原子替换模型。

## 数据

- `okx_history/bars.db`：ohlcv / meta / funding / chainlink_prices / prediction_history / paper_trading_orders。
- OKX `BTC-USDT-SWAP` 5m 可回填至约 2019-12-16。
- 预言机为研究用基差近似，非链上权威喂价。

## 说明

1. 模拟盘 ≠ 实盘；密钥仅存本机 `.secrets/okx_paper.json`（已 gitignore）。
2. 合成数据指标虚高，以真实库 test 指标为准。
3. 本项目仅供研究，不构成投资建议。
