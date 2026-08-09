"""因子挖掘器（质量分 + 稳定性门控 + 保守权重 + 时序隔离）。

重要：挖掘只用历史前 mine_ratio 段计算 IC/选因子，
末段 holdout 留给模型训练评估，避免「挖因子看全样本」的信息泄露。
"""

from __future__ import annotations

import argparse
import itertools
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from okx import OKXClient
from okx.endpoints import HISTORY_CANDLES
from data.live_fetcher import _candles_to_df
from .atoms import ATOM_NAMES, compute_atom_matrix
from .evaluate import (
    calc_ic_stats,
    calc_oos_rank_ic,
    corr_filter,
    make_forward_label,
    quality_score,
)
from .registry import FactorRegistry

logger = logging.getLogger("factors.miner")

# 高噪声短周期动量不直接入选（易虚高 IC）
EXCLUDE_ATOMS = {"ret_1"}

CORE_ATOMS = [
    "ret_z_20", "ret_z_40", "rsi_dev_14", "ma_dev_20", "ma_dev_40",
    "vol_ratio_10_30", "range_pos_20", "vol_chg_20", "ret_5", "close_loc_10", "ret_3",
]


class FactorMiner:
    def __init__(
        self,
        min_abs_rank_ic: float = 0.03,
        min_oos_rank_ic: float = 0.02,
        min_stability: float = 0.35,
        max_factors: int = 14,
        candle_limit: int = 700,
        max_corr: float = 0.70,
        mine_ratio: float = 0.75,
    ) -> None:
        self.min_abs_rank_ic = min_abs_rank_ic
        self.min_oos_rank_ic = min_oos_rank_ic
        self.min_stability = min_stability
        self.max_factors = max_factors
        self.candle_limit = candle_limit
        self.max_corr = max_corr
        # 仅用前 mine_ratio 的历史做因子搜索；末段留给模型
        self.mine_ratio = float(min(0.90, max(0.50, mine_ratio)))
        self.client = OKXClient()
        self.registry = FactorRegistry()

    def fetch_history(self, inst_id: str = "BTC-USDT") -> pd.DataFrame:
        limit_per = min(300, self.candle_limit)
        all_rows: List[List[str]] = []
        chunk = self.client.get_candles(inst_id=inst_id, bar="1m", limit=limit_per)
        all_rows.extend(chunk)
        pages = max(0, (self.candle_limit - 1) // limit_per)
        for _ in range(pages):
            if not all_rows:
                break
            oldest_ts = min(int(r[0]) for r in all_rows)
            try:
                data = self.client._request(
                    HISTORY_CANDLES,
                    {"instId": inst_id, "bar": "1m", "limit": str(limit_per), "after": str(oldest_ts)},
                )
                more = data.get("data") or []
                if not more:
                    break
                all_rows.extend(more)
            except Exception as e:
                logger.warning("history-candles page failed: %s", e)
                break
        seen, unique = set(), []
        for r in all_rows:
            if r[0] not in seen:
                seen.add(r[0])
                unique.append(r)
        df = _candles_to_df(unique)
        if "confirm" in df.columns and len(df) > 1 and int(df["confirm"].iloc[-1]) == 0:
            df = df.iloc[:-1].copy()
        logger.info("history bars: %d", len(df))
        return df

    def _build_candidate_series(self, mat: pd.DataFrame) -> Dict[str, Tuple[pd.Series, Dict[str, Any]]]:
        out: Dict[str, Tuple[pd.Series, Dict[str, Any]]] = {}
        for name in ATOM_NAMES:
            if name in EXCLUDE_ATOMS or name not in mat.columns:
                continue
            out[f"atom_{name}"] = (mat[name], {"type": "atom", "atom": name})

        for name in CORE_ATOMS:
            if name not in mat.columns:
                continue
            ranked = mat[name].rolling(60, min_periods=20).rank(pct=True)
            out[f"rank_{name}"] = (ranked, {"type": "atom", "atom": name, "transform": "rank60"})

        for name in ("ret_z_20", "rsi_dev_14", "ma_dev_20", "ret_3"):
            if name not in mat.columns:
                continue
            out[f"delay3_{name}"] = (mat[name].shift(3), {"type": "atom", "atom": name, "transform": "delay3"})

        core = [c for c in CORE_ATOMS if c in mat.columns]
        for left, right in itertools.combinations(core, 2):
            for op in ("sub", "add", "mul"):
                if op == "sub":
                    series = mat[left] - mat[right]
                elif op == "add":
                    series = mat[left] + mat[right]
                else:
                    series = mat[left] * mat[right]
                out[f"expr_{op}_{left}_{right}"] = (
                    series,
                    {"type": "expr", "op": op, "left": left, "right": right},
                )
        return out

    def _eval_one(self, series: pd.Series, forward: pd.Series, name: str, meta: Dict) -> Optional[Dict]:
        stats = calc_ic_stats(series, forward)
        ric = stats.get("rank_ic", float("nan"))
        if ric != ric:
            return None
        oos = calc_oos_rank_ic(series, forward, train_ratio=0.7)
        oos_ric = float(oos.get("oos_rank_ic") or 0)
        is_ric = float(oos.get("is_rank_ic") or 0)
        stability = float(oos.get("stability") or 0)
        ir = float(stats["ir"]) if stats.get("ir") == stats.get("ir") else 0.0
        q = quality_score(float(ric), oos_ric, is_ric, stability, ir)
        return {
            "name": name,
            "rank_ic": float(ric),
            "ic": float(stats.get("ic") or 0),
            "ir": ir,
            "oos_rank_ic": oos_ric,
            "is_rank_ic": is_ric,
            "oos_fold_mean": float(oos.get("oos_fold_mean") or 0),
            "stability": stability,
            "quality": q,
            "n": int(stats.get("n", 0)),
            **meta,
        }

    def _make_weight(self, c: Dict[str, Any]) -> float:
        q = float(c.get("quality") or 0)
        st = float(c.get("stability") or 0)
        return float(max(0.2, min(1.5, 0.35 + 8.0 * q + 0.4 * st)))

    def _should_enable(self, c: Dict[str, Any]) -> bool:
        ric = float(c.get("rank_ic") or 0)
        oos = float(c.get("oos_rank_ic") or 0)
        is_r = float(c.get("is_rank_ic") or 0)
        st = float(c.get("stability") or 0)
        q = float(c.get("quality") or 0)
        if abs(ric) < self.min_abs_rank_ic:
            return False
        if abs(oos) < self.min_oos_rank_ic:
            return False
        if abs(is_r) < self.min_abs_rank_ic * 0.6:
            return False
        if ric * oos <= 0:
            return False
        if st < self.min_stability:
            return False
        if abs(is_r) > 1e-6 and abs(oos) > 3.0 * abs(is_r):
            return False
        if q < 0.012:
            return False
        return True

    def mine(self, df: Optional[pd.DataFrame] = None) -> List[Dict[str, Any]]:
        if df is None:
            df = self.fetch_history()
        if len(df) < 150:
            logger.warning("history too short: %d", len(df))
            return []

        # ---- 时序隔离：只用前 mine_ratio 段搜索因子 ----
        n_full = len(df)
        cut = max(120, int(n_full * self.mine_ratio))
        cut = min(cut, n_full - 30) if n_full > 180 else n_full
        df_mine = df.iloc[:cut].copy()
        logger.info(
            "mine window bars=%d/%d ratio=%.2f (holdout=%d for model)",
            len(df_mine), n_full, len(df_mine) / max(n_full, 1), n_full - len(df_mine),
        )

        mat = compute_atom_matrix(df_mine)
        forward = make_forward_label(df_mine["close"].astype(float), horizon=1)
        candidates_map = self._build_candidate_series(mat)

        evaluated: List[Dict[str, Any]] = []
        series_for_corr: Dict[str, pd.Series] = {}
        for name, (series, meta) in candidates_map.items():
            r = self._eval_one(series, forward, name, meta)
            if r is None:
                continue
            evaluated.append(r)
            series_for_corr[name] = series

        evaluated.sort(key=lambda x: (x.get("quality", 0.0), abs(x.get("oos_rank_ic", 0.0))), reverse=True)
        ranked_names = [e["name"] for e in evaluated]
        kept_names = corr_filter(series_for_corr, ranked_names, max_corr=self.max_corr)
        kept_set = set(kept_names)
        filtered = [e for e in evaluated if e["name"] in kept_set]

        now = datetime.now(timezone.utc).isoformat()
        saved: List[Dict[str, Any]] = []
        for i, c in enumerate(filtered[: self.max_factors]):
            enabled = self._should_enable(c)
            item = {
                **c,
                "enabled": enabled,
                "decayed": False,
                "mined_at": now,
                "mine_bars": len(df_mine),
                "full_bars": n_full,
                "mine_ratio": self.mine_ratio,
                "weight": self._make_weight(c),
            }
            for k, v in list(item.items()):
                if isinstance(v, float) and (v != v):
                    item[k] = 0.0
            self.registry.upsert(item)
            saved.append(item)
            logger.info(
                "[%02d] %s q=%.4f ric=%+.3f oos=%+.3f st=%.2f en=%s w=%.2f",
                i, item["name"][:40], item.get("quality", 0), item["rank_ic"],
                item.get("oos_rank_ic", 0), item.get("stability", 0), enabled, item["weight"],
            )

        n_off = self.registry.disable_decayed(min_abs_ic=self.min_abs_rank_ic * 0.5)
        if n_off:
            logger.info("disabled %d decayed factors", n_off)
        return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="BTC 因子自动挖掘")
    parser.add_argument("--limit", type=int, default=700)
    parser.add_argument("--min-ic", type=float, default=0.03)
    parser.add_argument("--min-oos", type=float, default=0.02)
    parser.add_argument("--max-factors", type=int, default=14)
    parser.add_argument("--mine-ratio", type=float, default=0.75, help="仅用前多少比例历史挖因子")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    miner = FactorMiner(
        min_abs_rank_ic=args.min_ic,
        min_oos_rank_ic=args.min_oos,
        max_factors=args.max_factors,
        candle_limit=args.limit,
        mine_ratio=args.mine_ratio,
    )
    results = miner.mine()
    enabled = [r for r in results if r.get("enabled")]
    print(f"\n挖掘完成: 写入 {len(results)} 个, 启用 {len(enabled)} 个")
    for r in enabled[:15]:
        print(f"  ✓ {r['name'][:42]:42s} q={r.get('quality',0):.4f} oos={r.get('oos_rank_ic',0):+.3f} st={r.get('stability',0):.2f}")


if __name__ == "__main__":
    main()
