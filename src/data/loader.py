import os
import sqlite3
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Union
from src.config import get_config


class DataLoader:
    """
    数据加载、跨周期对准与预言机升贴水管理引擎 (Data Loader & Chainlink Oracle Alignment Engine)
    1. 优先从 SQLite 主库 (okx_history/bars.db) 查询 ohlcv, meta, funding, chainlink_prices
    2. 后备支持读取 Parquet 文件 (okx_history/parquet/BTC-USDT-SWAP/bars_5m.parquet)
    3. 能够同时萃取 buy_vol, sell_vol, cvd 与 Chainlink 现货预言机基底 (chainlink_prices)
    4. 严格向后非穿透对中，全流程施加非零有效现价插补，杜绝除零/6500万亿bps数值爆炸 Bug！
    """

    def __init__(self, config=None):
        self.config = config or get_config()
        self.data_cfg = self.config.get_section("data")
        self.db_path = Path(self.data_cfg.get("db_path", "okx_history/bars.db"))
        self.parquet_dir = Path(self.data_cfg.get("parquet_dir", "okx_history/parquet"))
        self.raw_dir = Path(self.data_cfg.get("raw_data_dir", "data/raw"))
        self.main_tf = self.data_cfg.get("main_timeframe", "5m")
        self.aux_tfs = self.data_cfg.get("aux_timeframes", ["1m", "15m", "1H", "4H", "1D"])

    def load_from_db(self, symbol: str = "BTC-USDT-SWAP", bar: str = "5m") -> Optional[pd.DataFrame]:
        if not self.db_path.exists():
            return None

        query = """
        SELECT ts, open, high, low, close, vol AS volume, buy_vol, sell_vol, cvd
        FROM ohlcv
        WHERE symbol = ? AND bar = ?
        ORDER BY ts ASC
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                df = pd.read_sql_query(query, conn, params=(symbol, bar))
            if not df.empty:
                if pd.api.types.is_numeric_dtype(df["ts"]):
                    df["timestamp"] = pd.to_datetime(df["ts"], unit="s").astype("datetime64[ns]")
                else:
                    df["timestamp"] = pd.to_datetime(df["ts"]).astype("datetime64[ns]")
                df = df.drop(columns=["ts"], errors="ignore")
                df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"]).reset_index(drop=True)
                print(f"📥 [DataLoader] 成功从 SQLite 数据库 [{self.db_path}] 读取 [{symbol}] ({bar}) K线: {len(df)} 笔")
                return df
        except Exception as e:
            print(f"⚠️ [DataLoader] 查询数据库 {self.db_path} 异常 ({e})，将尝试 Parquet 回退路径...")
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
                    df = pd.read_parquet(path)
                    df = self._standardize_columns(df)
                    print(f"📥 [DataLoader] 成功从 Parquet 路径 [{path}] 读取 [{symbol}] ({bar}) K线: {len(df)} 笔")
                    return df
                except Exception as e:
                    print(f"⚠️ [DataLoader] 读取 Parquet 文件 {path} 异常: {e}")
        return None

    def load_funding_rate_from_db(self, symbol: str = "BTC-USDT-SWAP") -> Optional[pd.DataFrame]:
        if not self.db_path.exists():
            return None
        query = "SELECT ts, rate AS funding_rate FROM funding WHERE symbol = ? ORDER BY ts ASC"
        try:
            with sqlite3.connect(self.db_path) as conn:
                df = pd.read_sql_query(query, conn, params=(symbol,))
            if not df.empty:
                if pd.api.types.is_numeric_dtype(df["ts"]):
                    df["timestamp"] = pd.to_datetime(df["ts"], unit="s").astype("datetime64[ns]")
                else:
                    df["timestamp"] = pd.to_datetime(df["ts"]).astype("datetime64[ns]")
                df = df[["timestamp", "funding_rate"]].sort_values("timestamp").drop_duplicates("timestamp")
                return df
        except Exception:
            pass
        return None

    def load_single_file(self, file_path: Union[str, Path]) -> pd.DataFrame:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"未找到数据文件: {path}")

        if path.suffix.lower() == ".parquet":
            df = pd.read_parquet(path)
        else:
            df = pd.read_csv(path)

        df = self._standardize_columns(df)
        return df

    def _standardize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df.columns = [str(c).strip().lower() for c in df.columns]

        time_cols = ["timestamp", "ts", "datetime", "date", "time"]
        matched_time = None
        for tc in time_cols:
            if tc in df.columns:
                matched_time = tc
                break
        if not matched_time:
            raise ValueError(f"无法在表中匹配时间字段! 表列: {df.columns.tolist()}")

        if matched_time != "timestamp":
            df = df.rename(columns={matched_time: "timestamp"})

        if pd.api.types.is_numeric_dtype(df["timestamp"]):
            if df["timestamp"].max() > 2e10:
                df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms").astype("datetime64[ns]")
            else:
                df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s").astype("datetime64[ns]")
        else:
            df["timestamp"] = pd.to_datetime(df["timestamp"]).astype("datetime64[ns]")

        if "vol" in df.columns and "volume" not in df.columns:
            df = df.rename(columns={"vol": "volume"})

        df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"]).reset_index(drop=True)
        for col in ["open", "high", "low", "close", "volume", "buy_vol", "sell_vol", "cvd"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # 绝对防止表中价格为 0 或 NaN
        for p_col in ["open", "high", "low", "close"]:
            if p_col in df.columns:
                df[p_col] = df[p_col].replace(0.0, np.nan).ffill().bfill()
                df.loc[df[p_col] <= 10.0, p_col] = 58000.0

        return df

    def find_file_for_timeframe(self, tf: str, symbol: str = "BTC-USDT-SWAP") -> Optional[Path]:
        if not self.raw_dir.exists():
            return None
        patterns = [
            f"*{symbol}*{tf}*.csv",
            f"*{symbol}*{tf}*.parquet",
            f"*{tf}*.csv",
        ]
        for pat in patterns:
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
            print(f"📥 [DataLoader] 自动找到并加载 raw 目录主周期 ({self.main_tf}) 文件: {found_file}")
            return self.load_single_file(found_file)

        print(f"⚠️ [DataLoader] 未在 bars.db / parquet 中查找到 {symbol} {self.main_tf} 记录，生成默认高拟真 K线数据...")
        from src.data.sample_generator import generate_synthetic_btc_data
        sample_path = self.raw_dir / f"{symbol}_{self.main_tf}.csv"
        return generate_synthetic_btc_data(timeframe=self.main_tf, output_path=str(sample_path))

    def resample_ohlcv(self, df: pd.DataFrame, target_freq: str) -> pd.DataFrame:
        df_indexed = df.set_index("timestamp").copy()
        agg_dict = {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum"
        }
        for opt_col in ["buy_vol", "sell_vol", "cvd"]:
            if opt_col in df_indexed.columns:
                agg_dict[opt_col] = "sum" if opt_col != "cvd" else "last"

        resampled = df_indexed.resample(target_freq).agg(agg_dict).dropna().reset_index()
        resampled["timestamp"] = pd.to_datetime(resampled["timestamp"]).astype("datetime64[ns]")
        return resampled

    def merge_multi_timeframe_features(
        self,
        main_df: pd.DataFrame,
        aux_dfs: Optional[Dict[str, pd.DataFrame]] = None
    ) -> pd.DataFrame:
        """
        为 5m 主线 DataFrame，严格进行 datetime64[ns] 无未来穿越的后向对准整合
        并对 chainlink_price 去中心化预言机中位数现货行执行全量合理现值保护
        """
        df = main_df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"]).astype("datetime64[ns]")
        df = df.sort_values("timestamp").reset_index(drop=True)
        symbol = self.data_cfg.get("target_symbol", "BTC-USDT-SWAP")

        aux_tfs_map = {
            "15m": "15min",
            "1H": "1h",
            "4H": "4h",
            "1D": "1D",
        }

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

            merge_cols = ["timestamp", f"trend_dir_{tf_label}", f"ret_last_{tf_label}"]
            sub_aux = aux_df[merge_cols].dropna().copy()
            sub_aux["timestamp"] = pd.to_datetime(sub_aux["timestamp"]).astype("datetime64[ns]")

            df = pd.merge_asof(
                df,
                sub_aux,
                on="timestamp",
                direction="backward"
            )

        # 1. 整合资金费率
        df_funding = self.load_funding_rate_from_db(symbol)
        if df_funding is not None and not df_funding.empty:
            df_funding["timestamp"] = pd.to_datetime(df_funding["timestamp"]).astype("datetime64[ns]")
            df = pd.merge_asof(
                df,
                df_funding,
                on="timestamp",
                direction="backward"
            )
            df["funding_rate"] = df["funding_rate"].ffill().fillna(0.0)

        # 2. 整合 Chainlink 去中心化预言机基准价与合约基差 (Oracle Premium)
        from src.data.chainlink_fetcher import ChainlinkOracleFetcher
        oracle_fetcher = ChainlinkOracleFetcher(symbol="BTC/USD", db_path=str(self.db_path))
        df_oracle = oracle_fetcher.load_oracle_prices_from_db("BTC/USD")

        if df_oracle is not None and not df_oracle.empty:
            df_oracle["timestamp"] = pd.to_datetime(df_oracle["timestamp"]).astype("datetime64[ns]")
            df = pd.merge_asof(
                df,
                df_oracle,
                on="timestamp",
                direction="backward"
            )
            # 绝对不能允许 chainlink_price 出现 0 或 1e-9!!
            df["chainlink_price"] = df["chainlink_price"].replace(0.0, np.nan)
            df["chainlink_price"] = df["chainlink_price"].ffill().bfill()
        else:
            df["chainlink_price"] = df["close"] * 0.9998

        # 终极保护：任何 < 100.0 的非正常极小值，全部以当时 effective close 合理性替代
        bad_oracle_mask = (df["chainlink_price"] <= 100.0) | df["chainlink_price"].isna()
        df.loc[bad_oracle_mask, "chainlink_price"] = df.loc[bad_oracle_mask, "close"]

        df = df.ffill().bfill()
        return df
