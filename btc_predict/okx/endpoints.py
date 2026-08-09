"""OKX official public endpoints (corrected 2026-08)."""

BASE_URLS = [
    "https://www.okx.com",
    "https://aws.okx.com",
]

CANDLES = "/api/v5/market/candles"
HISTORY_CANDLES = "/api/v5/market/history-candles"
TICKER = "/api/v5/market/ticker"

TAKER_VOLUME = "/api/v5/rubik/stat/taker-volume"
TAKER_VOLUME_CONTRACT = "/api/v5/rubik/stat/taker-volume-contract"

LONG_SHORT_RATIO = "/api/v5/rubik/stat/contracts/long-short-account-ratio"
OPEN_INTEREST_HISTORY = "/api/v5/rubik/stat/contracts/open-interest-history"

PUBLIC_TIME = "/api/v5/public/time"
