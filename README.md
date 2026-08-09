# btc_predict

BTC 短周期预测工作台：因子引擎 + 统计引擎 + **Ensemble** + 因子挖掘/验证 + 模型训练。

## 目录（扁平）

```
.
├── data/ okx/ predict/ factors/ models/ util/ web/
├── runtime_cache/   # 校准、因子 registry、ensemble 模型
├── runtime_logs/
└── requirements.txt
```

## 启动

```bash
pip install -r requirements.txt
uvicorn web.app:app --host 0.0.0.0 --port 8000
```

打开 http://127.0.0.1:8000

界面三个页签：

1. **实时预测** — 因子 / 统计 / Ensemble 三路 + 共识 + 下一根区间  
2. **因子库** — 挖掘、验证、启用列表（RankIC / OOS）  
3. **模型训练** — Logistic + RandomForest Ensemble，训练后自动接入共识  

推荐流程：

```text
因子库 → 运行因子挖掘 → 验证因子库 → 模型训练 → 回到实时看共识
```

CLI 也可：

```bash
python -m factors.miner --limit 700
```

免责声明：仅供研究学习，不构成投资建议。
