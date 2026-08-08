"""OKX official public endpoints (corrected 2026-08)."""

# Base hosts (try in order if one fails)
BASE_URLS = [
    "https://www.okx.com",
    "https://aws.okx.com",
]

# Market data
CANDLES = "/api/v5/market/candles"
HISTORY_CANDLES = "/api/v5/market/history-candles"
TICKER = "/api/v5/market/ticker"

# Rubik trading statistics (CORRECT paths)
# https://www.okx.com/docs-v5/en/#trading-statistics
TAKER_VOLUME = "/api/v5/rubik/stat/taker-volume"
# For contracts use this one with instId (e.g. BTC-USDT-SWAP)
TAKER_VOLUME_CONTRACT = "/api/v5/rubik/stat/taker-volume-contract"

LONG_SHORT_RATIO = "/api/v5/rubik/stat/contracts/long-short-account-ratio"
OPEN_INTEREST_HISTORY = "/api/v5/rubik/stat/contracts/open-interest-history"

# Public time (for clock sync)
PUBLIC_TIME = "/api/v5/public/time"
