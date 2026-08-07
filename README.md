# btc_predict

**BTC-USDT-SWAP · 5-minute horizon · ML direction prediction · OKX paper trading**

Institutional-style research terminal for short-horizon BTC perpetual prediction, with purged time-series CV, Chainlink-style basis guardrails, online residual calibration, and OKX simulated trading (`x-simulated-trading: 1`).

---

## Architecture

Layered pipeline (data → features → models → decision → execution → feedback):

```text
┌──────────────────────────────────────────────────────────────────────────┐
│                         Presentation / Control                             │
│   Streamlit Dashboard (src/ui)          CLI (cli.py)                        │
└────────────────────────────┬─────────────────────────────────────────────┘
                             │
┌────────────────────────────▼─────────────────────────────────────────────┐
│                         Orchestration                                      │
│   LiveDaemon (6-min loop)   PipelineRunner (train/backtest)                │
│   FutureTrendPredictor      OnlineSelfTuner (settle + residual bias)       │
└───────────────┬────────────────────────────┬─────────────────────────────┘
                │                            │
┌───────────────▼──────────────┐  ┌──────────▼─────────────────────────────┐
│  Decision / Execution         │  │  Modeling                                │
│  OKXPaperTrader (sim only)    │  │  WeightedEnsemble (LGBM+XGB+CatBoost)    │
│  Anti-trap / confidence gate  │  │  PurgedTimeSeriesCV                      │
└───────────────┬──────────────┘  │  Tree / optional LSTM                     │
                │                  └──────────┬───────────────────────────────┘
┌───────────────▼─────────────────────────────▼───────────────────────────────┐
│                         Feature Layer                                        │
│   TechnicalIndicators · TargetEngineer (triple barrier) · FeaturePipeline    │
└──────────────────────────────────┬──────────────────────────────────────────┘
                                   │
┌──────────────────────────────────▼──────────────────────────────────────────┐
│                         Data Layer                                           │
│   LiveCandleFetcher (OKX public REST)   ChainlinkOracleFetcher (basis)       │
│   DataLoader (SQLite / Parquet / CSV)   okx_history/bars.db                  │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Design principles

| Principle | Implementation |
|-----------|----------------|
| **Single source of truth** | SQLite `okx_history/bars.db` (`ohlcv`, `meta`, `funding`, `chainlink_prices`, `prediction_history`, `paper_trading_orders`) |
| **No look-ahead** | Time-ordered splits + purged CV embargo |
| **Public market data only for research path** | Candles/history via unauthenticated OKX REST; trading uses simulated headers |
| **Fail closed on traps** | Basis / CVD / RSI rules can force NEUTRAL or reverse |
| **Observable** | File logs under `logs/` + audit CSV under `data/processed/` |

### Module map

| Path | Role |
|------|------|
| `src/data/` | OKX fetch, DB load/merge, oracle basis |
| `src/features/` | Indicators, targets, dataset build/scale |
| `src/models/` | Base API, trees, ensemble, purged CV |
| `src/pipeline/` | Train/backtest runner, live daemon, future bars, online tuner |
| `src/trading/` | OKX v5 simulated REST trader |
| `src/ui/` | Streamlit terminal |
| `src/utils/` | Logging, plots |
| `config/config.yaml` | Symbols, barriers, fees, model defaults |

---

## OKX data & history (2019+)

**Facts verified against live API (2026-08-07):**

- `GET /api/v5/market/candles` — recent bars (limit ≤ 300).
- `GET /api/v5/market/history-candles` — deep history (limit ≤ 100 per call).
- Pagination is **required by the exchange**: `after` returns bars **older than** that timestamp (ms).
- `BTC-USDT-SWAP` listed ~2019-11; USDT perpetual trading from **2019-12-16 UTC**.
- History endpoint successfully returns bars around **2019-12-31** in smoke tests.

You do **not** manage pages in normal operation. Call:

```bash
python cli.py ensure-history
```

This runs `LiveCandleFetcher.ensure_history()` which loops until `ts_min ≤ 2019-12-16` or the API returns empty.  
`live-daemon` also runs this **once automatically** on first cycle (`--no-backfill` to skip).

Approximate size for 5m bars 2019-12 → 2026-08: ~6–7e5 rows (~7k API pages). Rate limiting uses ~0.12s between pages (~15–20 min full cold start).

---

## Logging

| Location | Content |
|----------|---------|
| `logs/btc_predict_YYYYMMDD.log` | Application DEBUG+ (rotating, 14 days) |
| `logs/okx_api.log` | HTTP status, params, latency |
| stdout | INFO+ |

Use logs when debugging fetch gaps, settlement, or order placement.

---

## Quick start

```bash
# 1. deps
pip install -r requirements.txt

# 2. optional: place existing DB
#    okx_history/bars.db  (and parquet/ if any)

# 3. smoke-test OKX public endpoints
python cli.py smoke

# 4. auto-fill history to 2019 (no manual paging)
python cli.py ensure-history

# 5. online 6-minute loop (auto history on first run)
python cli.py live-daemon

# 6. UI
python cli.py ui --port 8501

# 7. offline train + fee-aware backtest
python cli.py backtest --model ensemble
```

### CLI reference

| Command | Purpose |
|---------|---------|
| `smoke` | Public OKX candles / history / instruments checks |
| `ensure-history` | Auto backfill to 2019 |
| `live-daemon` | 6-min sync → settle → predict → log |
| `backfill --pages N` | Legacy limited-page pull |
| `train` / `backtest` | Offline pipeline |
| `ui` | Streamlit terminal |
| `generate-data` | Synthetic OHLCV for offline CI |

---

## Runtime flows

**Online (LiveDaemon)**  
`ensure_history (once)` → fetch latest candles → oracle sync → settle `prediction_history` → optional fine-tune → `predict_future_candles` → log predictions.

**UI Tab 1**  
Live chart + future channel, trap banners, optional autonomous paper orders (Maker + TP/SL), audit download.

**Offline**  
`DataLoader` → `FeaturePipeline` → `WeightedEnsemble.fit` → `BacktestEngine` (fee 0.04%, slippage, leverage).

---

## Safety notes

- Paper trading only when `x-simulated-trading: 1` is set on OKX requests.
- API keys are ASCII-cleaned to avoid encoding errors; never commit secrets.
- Directional confidence gates and basis traps reduce chase risk; they are heuristics, not guarantees.
- Past performance / backtests are not predictive of future results.

---

## Configuration

See `config/config.yaml` for symbol, barriers (`take_profit` / `stop_loss` / holding bars), feature windows, and backtest costs.

---

## License / research use

Research and simulated trading tooling. Exchange ToS and local regulations apply to any live trading you wire yourself.
