# btc_predict

BTC 短周期方向预测：**只预测下一根 K 线**，双引擎 + 因子库（计划 C），中文界面。

---

## 快速启动

```bash
pip install -r requirements.txt

# Web 界面
uvicorn btc_predict.web.app:app --host 0.0.0.0 --port 8000

# 挖掘因子（计划 C）
python -m btc_predict.factors.miner
```

---

## 双引擎优化要点

| 项 | 说明 |
|----|------|
| 已收盘 K 线 | 预测时去掉 `confirm=0` 的未完成 1m，降低噪声 |
| 因子引擎 | 趋势项与均值回归项分离，高波动时压低动量权重 |
| 统计引擎 | Laplace 平滑 + 小样本向 0.5 收缩 + 按区间 digitize 入桶 |
| 共识 | 两引擎同向才给方向，分歧则 NEUTRAL |
| 共享 Client | LiveFetcher 与 5m 拉取共用一个 OKXClient |
| 5m 缓存 | 官方 5m 历史缓存约 45s，减少限流 |

K 线：TradingView Lightweight Charts = 官方已收盘 5m + 1m 合成当前 5m。

---

## 计划 C：自动因子挖掘

```
btc_predict/factors/
  atoms.py      # 原子特征（ret_z / rsi / ma_dev / vol ...）
  evaluate.py   # IC / Rank IC / IR
  miner.py      # 评估原子 + 简单二元组合，写入 registry
  registry.py   # 因子库 JSON，启用/衰减
  data/registry.json  # 运行 miner 后生成
```

流程：

1. `python -m btc_predict.factors.miner` 拉 1m 历史 → 算原子与 expr → 按 \|Rank IC\| 排序  
2. 超过阈值的因子 `enabled=true` 写入 `registry.json`  
3. `FactorEngine` 启动时加载 enabled 因子；与内置分数 0.7/0.3 混合  
4. `disable_decayed` 淘汰 \|IC\| 过低的因子  

后续可扩展：遗传编程、更多算子、滚动再挖掘、LGBM 接 registry 特征。

---

## 目录

```
btc_predict/
  okx/  data/  predict/  factors/  web/
```

免责声明：仅供研究学习，不构成投资建议。
