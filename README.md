# btc_predict (arena)

BTC short-term direction prediction focused on **single next bar** + real-time dynamic probability.

## Key changes (2026-08-08)

### A. OKX data fetch fixed
- Correct endpoints:
  - Taker volume: `/api/v5/rubik/stat/taker-volume`
  - Contract taker volume: `/api/v5/rubik/stat/taker-volume-contract`
- Robust client: Session + urllib3 Retry + exponential backoff + SSL-safe timeout + host failover
- Graceful degradation when one endpoint fails

### B. Prediction redesign
- **Only predict next single K-line direction** (no multi-bar path locking)
- Output: direction + probability + confidence, refreshed frequently
- Dual baseline ready: simple statistical engine + placeholder for factor/LGBM model

## Quick start

```bash
pip install -r requirements.txt
python -m btc_predict.demo_live
```

## Structure

```
btc_predict/
  okx/          # fixed client & endpoints
  data/         # live_fetcher
  predict/      # single-bar predictor
  demo_live.py  # quick demo
```
