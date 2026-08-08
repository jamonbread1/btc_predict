# BTC 5m 终端 · 架构 V2（已实现）

V2 用 FastAPI + 原生 JS 单页替代 Streamlit。原因：Streamlit 任何控件改动都会整脚本重跑，
主盘重跑会内联同步行情/全表读库/可能触发模型重训，导致改任意参数都卡顿数秒到数分钟。

## 分层

| 层 | 位置 | 职责 |
|----|------|------|
| 前端 | `src/web/static/` | 单页（无框架），Plotly 本地加载；参数写 localStorage + PUT /api/settings，改动零刷新 |
| API | `src/web/api.py` | 只读快照 / 登记后台任务，不在请求内做重计算 |
| 任务 | `src/core/jobs.py` | train/backtest 共用计算锁互斥排队；backfill/funding/smoke 并行；统一 cancel_event |
| 循环 | `src/core/market_loop.py` | 唯一行情线程：拉数→预言机→对账→按根数重训→预测落库→（可选）自动发单 |
| 服务 | `src/core/services.py` | fetcher/tuner/trader/predictor 单例 + ModelRegistry（原子替换 + mtime 热重载） |
| 信号 | `src/core/signal_engine.py` | 概率→方向/置信度，实盘与回测共用 |
| 因子 | `src/features/factor_engine.py` | 登记式因子组（微观结构/衍生品/对账偏差/情绪），asof 合并且无前视 |
| 情绪 | `src/data/sentiment_fetcher.py` | F&G + RSS 关键词情绪 → sentiment 表，节流同步、离线降级 |
| 双引擎 | `src/models/stat_engine.py` `src/models/offset_engine.py` | 分桶统计引擎 + LGBM offset 回归头，样本外指标随产物保存，融合权重=OOS 准确率边际 |
| 风控 | `src/trading/okx_trader.py` | 过滤链 + 本地 PnL 估算护栏：日内熔断 / 总回撤停机（持久化）/ 震荡过滤 |
| 设置 | `src/core/settings.py` | config/user_settings.json 原子写，服务端/浏览器双端持久化 |
| 存储 | `src/utils/db.py` | SQLite 统一网关：busy_timeout=30s、WAL、结构变更写锁 |

## 关键不变量

1. 行情写库只有一个拥有者（market_loop）；手动同步复用同一把重入锁。
2. 模型 joblib 只经 `BaseModel.save`（tmp + os.replace）写入；预测经 ModelRegistry 读取。
3. 训练/回测同时最多一个跑（COMPUTE_LOCK），防止并发训练打爆内存。
4. 前端参数改动不得触发页面刷新或后端重算；重计算只能由任务或循环发起。
5. 训练/推理同尺度：拟合的 RobustScaler 经 `model.set_feature_scaler` 绑进模型对象随其保存，
   推理侧一律 `model.scale_input_features` 后再 predict（此前实盘用原始尺度配缩放阈值，属错位）。
6. 特征列名训练/推理必须一致：多周期特征缺数据时补中性 0 列，不掉列（loader 兜底）。

## 启动

```bash
pip install -r requirements.txt
python app.py --port 8501        # 或 uvicorn src.web.app:app --host 0.0.0.0 --port 8501
```
