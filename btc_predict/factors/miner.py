"""
因子挖掘器（可落地版）

能力：
- 多页拉取更多 1m 历史（history-candles）
- 原子 + 二元算子（sub/add/mul/div）+ rank/delay 变换
- 全样本 Rank IC + 样本外 OOS Rank IC
- 相关过滤，避免高度同质因子
- 写入 registry，支持衰减淘汰

用法：
    python -m btc_predict.factors.miner
    python -m btc_predict.factors.miner --limit 500 --min-ic 0.02
"""

from __future__ import annotations

import argparse
import itertools
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from btc_predict.okx import OKXClient
from btc_predict.okx.endpoints import HISTORY_CANDLES, CANDLES
from btc_predict.data.live_fetcher import _candles_to_df
from .atoms import ATOM_NAMES, compute_atom_matrix
from .evaluate import (
    calc_ic_stats,
    calc_oos_rank_ic,
    corr_filter,
    make_forward_label,
)
from .registry import FactorRegistry

logger = logging.getLogger("btc_predict.factors.miner")

CORE_ATOMS = [
    "ret_z_20",
    "ret_z_40",
    "rsi_dev_14",
    "ma_dev_20",
    "ma_dev_40",
    "vol_ratio_10_30",
    "range_pos_20",
    "vol_chg_20",
    "ret_5",
    "close_loc_10",
]


class FactorMiner:
    def __init__(
        self,
        min_abs_rank_ic: float = 0.025,
        min_oos_rank_ic: float = 0.015,
        max_factors: int = 18,
        candle_limit: int = 500,
        max_corr: float = 0.85,
    ) -> None:
        self.min_abs_rank_ic = min_abs_rank_ic
        self.min_oos_rank_ic = min_oos_rank_ic
        self.max_factors = max_factors
        self.candle_limit = candle_limit
        self.max_corr = max_corr
        self.client = OKXClient()
        self.registry = FactorRegistry()

    def fetch_history(self, inst_id: str = "BTC-USDT") -> pd.DataFrame:
        """
        尽量多拉 1m：先 candles，不足再用 history-candles 向前翻页。
        OKX 单次 limit 最大约 300，这里做有限翻页。
        """
        limit_per = min(300, self.candle_limit)
        all_rows: List[List[str]] = []

        try:
            chunk = self.client.get_candles(inst_id=inst_id, bar="1m", limit=limit_per)
            all_rows.extend(chunk)
        except Exception as e:
            logger.error("candles fetch failed: %s", e)
            raise

        # 向前翻页
        pages = max(0, (self.candle_limit - 1) // limit_per)
        for _ in range(pages):
            if not all_rows:
                break
            # OKX: after = 更早的时间戳（返回更旧数据）
            oldest_ts = min(int(r[0]) for r in all_rows)
            try:
                data = self.client._request(
                    HISTORY_CANDLES,
                    {
                        "instId": inst_id,
                        "bar": "1m",
                        "limit": str(limit_per),
                        "after": str(oldest_ts),
                    },
                )
                more = data.get("data") or []
                if not more:
                    break
                all_rows.extend(more)
            except Exception as e:
                logger.warning("history-candles page failed: %s", e)
                break

        # 去重
        seen = set()
        unique = []
        for r in all_rows:
            ts = r[0]
            if ts not in seen:
                seen.add(ts)
                unique.append(r)

        df = _candles_to_df(unique)
        if "confirm" in df.columns and len(df) > 1 and int(df["confirm"].iloc[-1]) == 0:
            df = df.iloc[:-1].copy()
        logger.info("history bars: %d", len(df))
        return df

    def _build_candidate_series(
        self, mat: pd.DataFrame
    ) -> Dict[str, Tuple[pd.Series, Dict[str, Any]]]:
        """name -> (series, meta)"""
        out: Dict[str, Tuple[pd.Series, Dict[str, Any]]] = {}

        for name in ATOM_NAMES:
            if name not in mat.columns:
                continue
            out[f"atom_{name}"] = (
                mat[name],
                {"type": "atom", "atom": name, "weight": 1.0},
            )

        # rank 变换（截面在时序上用 rolling rank 近似）
        for name in CORE_ATOMS:
            if name not in mat.columns:
                continue
            ranked = mat[name].rolling(60, min_periods=20).rank(pct=True)
            out[f"rank_{name}"] = (
                ranked,
                {"type": "atom", "atom": name, "transform": "rank60", "weight": 1.0},
            )

        # delay
        for name in ("ret_z_20", "rsi_dev_14", "ma_dev_20"):
            if name not in mat.columns:
                continue
            delayed = mat[name].shift(3)
            out[f"delay3_{name}"] = (
                delayed,
                {"type": "atom", "atom": name, "transform": "delay3", "weight": 1.0},
            )

        core = [c for c in CORE_ATOMS if c in mat.columns]
        for left, right in itertools.combinations(core, 2):
            for op in ("sub", "add", "mul"):
                if op == "sub":
                    series = mat[left] - mat[right]
                elif op == "add":
                    series = mat[left] + mat[right]
                else:
                    series = mat[left] * mat[right]
                fname = f"expr_{op}_{left}_{right}"
                out[fname] = (
                    series,
                    {
                        "type": "expr",
                        "op": op,
                        "left": left,
                        "right": right,
                        "weight": 1.0,
                    },
                )

        return out

    def _eval_one(
        self, series: pd.Series, forward: pd.Series, name: str, meta: Dict
    ) -> Optional[Dict]:
        stats = calc_ic_stats(series, forward)
        ric = stats.get("rank_ic", float("nan"))
        if ric != ric:
            return None
        oos = calc_oos_rank_ic(series, forward, train_ratio=0.7)
        oos_ric = oos.get("oos_rank_ic", float("nan"))
        return {
            "name": name,
            "rank_ic": float(ric),
            "ic": float(stats.get("ic", float("nan"))),
            "ir": float(stats["ir"]) if stats.get("ir") == stats.get("ir") else 0.0,
            "oos_rank_ic": float(oos_ric) if oos_ric == oos_ric else 0.0,
            "is_rank_ic": float(oos.get("is_rank_ic") or 0),
            "n": int(stats.get("n", 0)),
            **meta,
        }

    def mine(self, df: Optional[pd.DataFrame] = None) -> List[Dict[str, Any]]:
        if df is None:
            df = self.fetch_history()
        if len(df) < 100:
            logger.warning("history too short: %d", len(df))
            return []

        mat = compute_atom_matrix(df)
        forward = make_forward_label(df["close"].astype(float), horizon=1)
        candidates_map = self._build_candidate_series(mat)

        evaluated: List[Dict[str, Any]] = []
        series_for_corr: Dict[str, pd.Series] = {}

        for name, (series, meta) in candidates_map.items():
            r = self._eval_one(series, forward, name, meta)
            if r is None:
                continue
            evaluated.append(r)
            series_for_corr[name] = series

        # 主排序键：优先 OOS，再全样本 |rank_ic|
        evaluated.sort(
            key=lambda x: (abs(x.get("oos_rank_ic", 0.0)), abs(x.get("rank_ic", 0.0))),
            reverse=True,
        )

        ranked_names = [e["name"] for e in evaluated]
        kept_names = corr_filter(series_for_corr, ranked_names, max_corr=self.max_corr)
        kept_set = set(kept_names)
        filtered = [e for e in evaluated if e["name"] in kept_set]

        now = datetime.now(timezone.utc).isoformat()
        saved: List[Dict[str, Any]] = []

        for i, c in enumerate(filtered[: self.max_factors]):
            pass_is = abs(c["rank_ic"]) >= self.min_abs_rank_ic
            pass_oos = abs(c.get("oos_rank_ic", 0)) >= self.min_oos_rank_ic
            # 启用条件：全样本过线，且 OOS 同号或至少不太差
            same_sign = (
                c["rank_ic"] * c.get("oos_rank_ic", 0) > 0
                or abs(c.get("oos_rank_ic", 0)) < 1e-6
            )
            enabled = pass_is and pass_oos and same_sign

            item = {
                **c,
                "enabled": enabled,
                "decayed": False,
                "mined_at": now,
                "weight": max(0.15, abs(c.get("oos_rank_ic") or c["rank_ic"]) * 12),
            }
            # 清理 nan
            for k, v in list(item.items()):
                if isinstance(v, float) and (v != v):
                    item[k] = 0.0

            self.registry.upsert(item)
            saved.append(item)
            logger.info(
                "[%02d] %s ric=%+.4f oos=%+.4f en=%s",
                i,
                item["name"][:42],
                item["rank_ic"],
                item.get("oos_rank_ic", 0),
                enabled,
            )

        n_off = self.registry.disable_decayed(min_abs_ic=self.min_abs_rank_ic * 0.4)
        if n_off:
            logger.info("disabled %d decayed factors", n_off)

        return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="BTC 因子自动挖掘")
    parser.add_argument("--limit", type=int, default=500, help="1m K 线数量上限")
    parser.add_argument("--min-ic", type=float, default=0.025, help="|Rank IC| 启用阈值")
    parser.add_argument("--min-oos", type=float, default=0.015, help="|OOS Rank IC| 阈值")
    parser.add_argument("--max-factors", type=int, default=18)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    miner = FactorMiner(
        min_abs_rank_ic=args.min_ic,
        min_oos_rank_ic=args.min_oos,
        max_factors=args.max_factors,
        candle_limit=args.limit,
    )
    results = miner.mine()
    enabled = [r for r in results if r.get("enabled")]
    print(f"\n挖掘完成: 写入 {len(results)} 个, 启用 {len(enabled)} 个")
    print(f"registry: {miner.registry.path}")
    for r in enabled[:12]:
        print(
            f"  ✓ {r['name'][:40]:40s} ric={r['rank_ic']:+.4f} oos={r.get('oos_rank_ic', 0):+.4f}"
        )


if __name__ == "__main__":
    main()
