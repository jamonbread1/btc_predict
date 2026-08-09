# btc_predict

BTC 短周期预测：双引擎 + 计划 C 因子库 + 概率校准 + 下一根价格区间。

## 启动

```bash
pip install -r requirements.txt
uvicorn btc_predict.web.app:app --host 0.0.0.0 --port 8000
python -m btc_predict.factors.miner --limit 500
```

## 缓存与日志

| 位置 | 用途 |
|------|------|
| `btc_predict/runtime_cache/` | K 线、预测结果、校准参数落盘 |
| `btc_predict/runtime_logs/btc_predict.log` | 滚动应用日志 |
| `btc_predict/runtime_logs/predictions.log` | 预测审计（方向/区间/T/bias） |

- 1m / 5m K 线 TTL 内存+磁盘缓存  
- Web 内存缓存 8s + 磁盘预测缓存 30s  
- 后台线程轮询刷新  

## 偏差调优（校准）

`ProbabilityCalibrator`：温度缩放 + bias，按历史 (原始概率 → 事后涨跌) 网格搜索最小化 Brier，约 5 分钟自动重拟合一次。界面显示 T / bias，以及原始 vs 校准后 P(up)。

## 下一根 K 线区间

基于共识概率与历史波动 σ：

- 预期 open ≈ 当前 close  
- close 点估计与约 60% 区间  
- 粗估 high / low  

## 计划 C

OOS Rank IC、相关过滤、history 翻页、Web 一键挖掘。详见 `btc_predict/factors/`。

免责声明：仅供研究学习，不构成投资建议。
