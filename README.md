# btc_predict

BTC 短周期预测：双引擎 + 计划 C 因子库 + 概率校准 + 下一根价格区间。

## 目录（扁平，无嵌套包名文件夹）

```
.
├── data/           # 行情拉取
├── okx/            # OKX 客户端
├── predict/        # 双引擎 / 校准 / 区间
├── factors/        # 因子挖掘
├── util/           # 缓存与日志
├── web/            # FastAPI 界面
├── runtime_cache/
├── runtime_logs/
└── requirements.txt
```

## 启动

```bash
pip install -r requirements.txt
# 在仓库根目录执行
uvicorn web.app:app --host 0.0.0.0 --port 8000
python -m factors.miner --limit 500
```

浏览器打开 http://127.0.0.1:8000

## 缓存与日志

| 位置 | 用途 |
|------|------|
| `runtime_cache/` | K 线、预测结果、校准参数 |
| `runtime_logs/btc_predict.log` | 应用日志 |
| `runtime_logs/predictions.log` | 预测审计 |

免责声明：仅供研究学习，不构成投资建议。
