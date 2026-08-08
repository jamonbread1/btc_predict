import os
import sqlite3
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Union
from src.config import get_config
from src.utils.db import connect as db_connect
from src.utils.time_utils import to_naive_utc


class DataLoader:
    def __init__(self, config=None):
        self.config = config or get_config()
        self.data_cfg = self.config.get_section("data")
        self.db_path = Path(self.data_cfg.get("db_path", "okx_history/bars.db"))
        self.parquet_dir = Path(self.data_cfg.get("parquet_dir", "okx_history/parquet"))
        self.raw_dir = Path(self.data_cfg.get("raw_data_dir", "data/raw"))
        self.main_tf = self.data_cfg.get("main_timeframe", "5m")
        self.aux_tfs = self.data_cfg.get("aux_timeframes", ["1m", "15m", "1H", "4H", "1D"])

    def _table_exists(self, conn: sqlite3.Connection, table_name: str) -> bool:
        try:
            c = conn.cursor()
            c.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table_name,))
            return c.fetchone() is not None
        except Exception:
            return False

    def load_from_db(self, symbol: str = "BTC-USDT-SWAP", bar: str = "5m") -> Optional[pd.DataFrame]:
        if not self.db_path.exists():
            return None
        query = """
        SELECT ts, open, high, low, close, vol AS volume, buy_vol, sell_vol, cvd
        FROM ohlcv WHERE symbol = ? AND bar = ? ORDER BY ts ASC
        """
        try:
            with db_connect(self.db_path, timeout=10.0) as conn:
                if not self._table_exists(conn, "ohlcv"):
                    return None
                df = pd.read_sql_query(query, conn, params=(symbol, bar))
            if not df.empty:
                if pd.api.types.is_numeric_dtype(df["ts"]):
                    df["timestamp"] = to_naive_utc(pd.to_datetime(df["ts"], unit="s", utc=True))
                else:
                    df["timestamp"] = to_naive_utc(pd.to_datetime(df["ts"], utc=True))
                df = df.drop(columns=["ts"], errors="ignore")
                df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"]).reset_index(drop=True)
                return df
        except Exception:
            pass
        return None

    def load_from_parquet(self, symbol: str = "BTC-USDT-SWAP", bar: str = "5m") -> Optional[pd.DataFrame]:
        possible_paths = [
            self.parquet_dir / symbol / f"bars_{bar}.parquet",
            Path("okx_history/parquet") / symbol / f"bars_{bar}.parquet",
            self.raw_dir / f"{symbol}_{bar}.parquet",
        ]
        for path in possible_paths:
            if path.exists():
                try:
                    return self._standardize_columns(pd.read_parquet(path))
                except Exception:
                    continue
        return None

    def load_funding_rate_from_db(self, symbol: str = "BTC-USDT-SWAP") -> Optional[pd.DataFrame]:
        if not self.db_path.exists():
            return None
        try:
            with db_connect(self.db_path, timeout=10.0) as conn:
                if not self._table_exists(conn, "funding"):
                    return None
                cols = [r[1] for r in conn.execute("PRAGMA table_info(funding)").fetchall()]
                if not cols:
                    return None
                ts_col = "ts" if "ts" in cols else ("timestamp" if "timestamp" in cols else None)
                rate_col = "rate" if "rate" in cols else ("funding_rate" if "funding_rate" in cols else None)
                if ts_col is None or rate_col is None:
                    return None
                if "symbol" in cols:
                    df = pd.read_sql_query(
                        f"SELECT {ts_col} AS ts, {rate_col} AS funding_rate FROM funding WHERE symbol = ? ORDER BY {ts_col} ASC",
                        conn, params=(symbol,),
                    )
                else:
                    df = pd.read_sql_query(
                        f"SELECT {ts_col} AS ts, {rate_col} AS funding_rate FROM funding ORDER BY {ts_col} ASC",
                        conn,
                    )
            if not df.empty:
                if pd.api.types.is_numeric_dtype(df["ts"]):
                    unit = "ms" if float(df["ts"].max()) > 2e12 else "s"
                    df["timestamp"] = to_naive_utc(pd.to_datetime(df["ts"], unit=unit, utc=True))
                else:
                    df["timestamp"] = to_naive_utc(pd.to_datetime(df["ts"], utc=True))
                return df[["timestamp", "funding_rate"]].sort_values("timestamp").drop_duplicates("timestamp")
        except Exception:
            pass
        return None

    def load_single_file(self, file_path: Union[str, Path]) -> pd.DataFrame:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"未找到数据文件: {path}")
        df = pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)
        return self._standardize_columns(df)

    def _standardize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df.columns = [str(c).strip().lower() for c in df.columns]
        # 时间/价格主列名读 config data 段（此前 time_column/price_columns 配置未生效）
        time_col_cfg = str(self.data_cfg.get("time_column", "timestamp"))
        price_cols = list(self.data_cfg.get("price_columns", ["open", "high", "low", "close", "volume"]))
        time_cols = [time_col_cfg, "timestamp", "ts", "datetime", "date", "time"]
        time_cols = list(dict.fromkeys(time_cols))
        matched_time = next((tc for tc in time_cols if tc in df.columns), None)
        if not matched_time:
            raise ValueError(f"无法在表中匹配时间字段! 表列: {df.columns.tolist()}")
        if matched_time != "timestamp":
            df = df.rename(columns={matched_time: "timestamp"})
        if pd.api.types.is_numeric_dtype(df["timestamp"]):
            unit = "ms" if df["timestamp"].max() > 2e10 else "s"
            df["timestamp"] = to_naive_utc(pd.to_datetime(df["timestamp"], unit=unit, utc=True))
        else:
            df["timestamp"] = to_naive_utc(pd.to_datetime(df["timestamp"], utc=True))
        if "vol" in df.columns and "volume" not in df.columns:
            df = df.rename(columns={"vol": "volume"})
        df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"]).reset_index(drop=True)
        for col in price_cols + ["buy_vol", "sell_vol", "cvd"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        for p_col in ["open", "high", "low", "close"]:
            if p_col in df.columns:
                df[p_col] = df[p_col].replace(0.0, np.nan).ffill().bfill()
                # 修复：不再用硬编码 58000 覆盖异常低价，改为视为缺失并插值
                df[p_col] = df[p_col].mask(df[p_col] <= 10.0).ffill().bfill()
        return df

    def find_file_for_timeframe(self, tf: str, symbol: str = "BTC-USDT-SWAP") -> Optional[Path]:
        if not self.raw_dir.exists():
            return None
        for pat in [f"*{symbol}*{tf}*.csv", f"*{symbol}*{tf}*.parquet", f"*{tf}*.csv"]:
            matches = list(self.raw_dir.glob(pat))
            if matches:
                return matches[0]
        return None

    def load_main_timeframe(self, file_path: Optional[str] = None) -> pd.DataFrame:
        if file_path:
            return self.load_single_file(file_path)
        symbol = self.data_cfg.get("target_symbol", "BTC-USDT-SWAP")
        df_db = self.load_from_db(symbol, self.main_tf)
        if df_db is not None and not df_db.empty:
            return self._standardize_columns(df_db)
        df_pq = self.load_from_parquet(symbol, self.main_tf)
        if df_pq is not None and not df_pq.empty:
            return df_pq
        found_file = self.find_file_for_timeframe(self.main_tf, symbol)
        if found_file:
            return self.load_single_file(found_file)
        from src.data.sample_generator import generate_synthetic_btc_data
        sample_path = self.raw_dir / f"{symbol}_{self.main_tf}.csv"
        return generate_synthetic_btc_data(timeframe=self.main_tf, output_path=str(sample_path))

    def resample_ohlcv(self, df: pd.DataFrame, target_freq: str) -> pd.DataFrame:
        df_indexed = df.set_index("timestamp").copy()
        agg_dict = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
        for opt_col in ["buy_vol", "sell_vol", "cvd"]:
            if opt_col in df_indexed.columns:
                agg_dict[opt_col] = "sum" if opt_col != "cvd" else "last"
        resampled = df_indexed.resample(target_freq).agg(agg_dict).dropna().reset_index()
        resampled["timestamp"] = to_naive_utc(pd.to_datetime(resampled["timestamp"], utc=True))
        return resampled

    def merge_multi_timeframe_features(
        self, main_df: pd.DataFrame, aux_dfs: Optional[Dict[str, pd.DataFrame]] = None
    ) -> pd.DataFrame:
        df = main_df.copy()
        df["timestamp"] = to_naive_utc(pd.to_datetime(df["timestamp"], utc=True))
        df = df.sort_values("timestamp").reset_index(drop=True)
        symbol = self.data_cfg.get("target_symbol", "BTC-USDT-SWAP")
        aux_tfs_map = {"15m": "15min", "1H": "1h", "4H": "4h", "1D": "1D"}

        for tf_label, pandas_freq in aux_tfs_map.items():
            aux_df = None
            if aux_dfs and tf_label in aux_dfs:
                aux_df = aux_dfs[tf_label]
            else:
                aux_df = self.load_from_db(symbol, tf_label)
                if aux_df is None or aux_df.empty:
                    aux_df = self.load_from_parquet(symbol, tf_label)
                if aux_df is None or aux_df.empty:
                    try:
                        aux_df = self.resample_ohlcv(main_df, pandas_freq)
                    except Exception:
                        continue
            if aux_df is None or aux_df.empty:
                continue
            aux_df = aux_df.sort_values("timestamp").reset_index(drop=True)
            aux_df[f"ema10_{tf_label}"] = aux_df["close"].ewm(span=10, adjust=False).mean()
            aux_df[f"ema30_{tf_label}"] = aux_df["close"].ewm(span=30, adjust=False).mean()
            aux_df[f"trend_dir_{tf_label}"] = (aux_df[f"ema10_{tf_label}"] - aux_df[f"ema30_{tf_label}"]) / (aux_df["close"] + 1e-9)
            aux_df[f"ret_last_{tf_label}"] = aux_df["close"].pct_change()
            aux_df[f"trend_dir_{tf_label}"] = aux_df[f"trend_dir_{tf_label}"].shift(1)
            aux_df[f"ret_last_{tf_label}"] = aux_df[f"ret_last_{tf_label}"].shift(1)
            merge_cols = ["timestamp", f"trend_dir_{tf_label}", f"ret_last_{tf_label}"]
            sub_aux = aux_df[merge_cols].dropna().copy()
            sub_aux["timestamp"] = to_naive_utc(pd.to_datetime(sub_aux["timestamp"], utc=True))
            if sub_aux.empty:
                # 数据不足以产生该周期特征：列名必须稳定存在（中性 0），
                # 否则线上短窗口 build_dataset 缺列，模型 predict 直接报 missing
                df[f"trend_dir_{tf_label}"] = 0.0
                df[f"ret_last_{tf_label}"] = 0.0
                continue
            df = pd.merge_asof(df, sub_aux, on="timestamp", direction="backward")

        df_funding = self.load_funding_rate_from_db(symbol)
        if df_funding is not None and not df_funding.empty:
            df_funding["timestamp"] = to_naive_utc(pd.to_datetime(df_funding["timestamp"], utc=True))
            df = pd.merge_asof(df, df_funding, on="timestamp", direction="backward")
            df["funding_rate"] = df["funding_rate"].ffill().fillna(0.0)

        from src.data.chainlink_fetcher import ChainlinkOracleFetcher
        oracle_fetcher = ChainlinkOracleFetcher(symbol="BTC/USD", db_path=str(self.db_path))
        df_oracle = oracle_fetcher.load_oracle_prices_from_db("BTC/USD")
        if df_oracle is not None and not df_oracle.empty:
            df_oracle["timestamp"] = to_naive_utc(pd.to_datetime(df_oracle["timestamp"], utc=True))
            df = pd.merge_asof(df, df_oracle, on="timestamp", direction="backward")
            df["chainlink_price"] = df["chainlink_price"].replace(0.0, np.nan).ffill().bfill()
        else:
            df["chainlink_price"] = df["close"] * 0.9998

        bad = (df["chainlink_price"] <= 100.0) | df["chainlink_price"].isna()
        df.loc[bad, "chainlink_price"] = df.loc[bad, "close"]
        # 兜底：任何多周期特征列缺失一律补中性 0，保证训练/推理列名一致
        for tf_label in ("15m", "1H", "4H", "1D"):
            for c in (f"trend_dir_{tf_label}", f"ret_last_{tf_label}"):
                if c not in df.columns:
                    df[c] = 0.0
        return df.ffill().bfill()
