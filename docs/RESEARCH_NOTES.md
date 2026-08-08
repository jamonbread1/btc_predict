# 5m BTC 方向预测 — 开源与研究对照（2024–2026）

## 结论（对当前项目）

1. **单根 5m 方向分类在成本后几乎不可用**  
   多份独立结果（HuggingFace 15m classifier ~53% accuracy；学术 15m DA≈50–51%）表明短周期方向接近随机游走。你回测 0% 胜率、仅 3 笔、全亏，与此一致。

2. **个人 GitHub 里真正在用的路线**  
   | 项目 | 周期 | 算法 | 要点 |
   |------|------|------|------|
   | satish05112003/btc-predictor | 5m/15m | LightGBM 集成 | 60+ 特征、**多周期注入**、二元 UP/DOWN |
   | Bh0ap/btc-trend-predictor | 15m | XGBoost / LGB | 高置信门槛 0.55–0.70；高 conf 常被 NEUTRAL 主导 |
   | rdvnszn1/XGBoost-For-BTC | 1m 聚合 | XGBoost | 多周期 OHLC 滞后 + log return，宣称 ~65%（需审慎） |
   | bitpredict (cbyn) | 秒级盘口 | Gradient Boosting | **微观结构**特征，目标 30s 中点价 |
   | Informer+GMADL 论文 | 5/15/30m | Informer | 方向损失 GMADL，交易回测优于 Buy&Hold（研究环境） |

3. **可落地的工程共识**  
   - 表格模型优先：**LightGBM / XGBoost**（快、可解释），不是先上 LSTM。  
   - **多时间框架特征**（5m 行注入 15m/1h as-of 特征）比单纯加深树更有效。  
   - 标签：**未来 N 根收益方向**（N≥3），或二元 UP/DOWN 丢掉 NEUTRAL。  
   - 执行：高置信门槛 + 成本覆盖；walk-forward，禁止随机切分。  
   - 15m 比 5m 更容易出可交易边。

4. **本仓库已改**  
   - 预测 horizon **最少 3 根**（15m），图上 `setMarkers` 标注路径。  
   - 训练默认 `forward_periods: 3`，与界面对齐。  
   - 旧「单根 + 过高 NEUTRAL 阈值」模型需**删除重训**。

## 下一步建议（按性价比）

1. 重训：`forward_periods=3`，threshold≈8bps，max_depth 5–7，样本 5–10 万。  
2. 特征：加 15m/1h 聚合 as-of 特征（不引入未来）。  
3. 信号：min_confidence 提到 0.55–0.60，观察交易数是否仍过少。  
4. 若仍无边：把主周期改为 15m 再评估，而不是继续堆 5m 单根模型。
