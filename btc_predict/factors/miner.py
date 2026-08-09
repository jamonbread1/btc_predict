"""
因子挖掘器（最小可用版）

策略：
1. 评估全部原子因子的 IC / Rank IC
2. 随机/穷举简单二元组合（sub/add）
3. 按 |Rank IC| 排序，写入 registry（超过阈值则 enabled）

用法：
    python -m btc_predict.factors.miner
"""

from __future__ import annotations

import itertools
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from btc_predict.okx import OKXClient
from btc_predict.data.live_fetcher import _candles_to_df
from .atoms import ATOM_NAMES, compute_atom_matrix
from .evaluate import calc_ic_stats, make_forward_label
from .registry import FactorRegistry

logger = logging.getLogger("btc_predict.factors.miner")


class FactorMiner:
    def __init__(
        self,
        min_abs_rank_ic: float = 0.03,
        max_factors: int = 20,
        candle_limit: int = 300,
    ) -> None:
        self.min_abs_rank_ic = min_abs_rank_ic
        self.max_factors = max_factors
        self.candle_limit = candle_limit
        self.client = OKXClient()
        self.registry = FactorRegistry()

    def fetch_history(self, inst_id: str = "BTC-USDT") -> pd.DataFrame:
        raw = self.client.get_candles(inst_id=inst_id, bar="1m", limit=self.candle_limit)
        df = _candles_to_df(raw)
        # 去掉未收盘
        if "confirm" in df.columns and len(df) > 1 and int(df["confirm"].iloc[-1]) == 0:
            df = df.iloc[:-1].copy()
        return df

    def _eval_series(self, series: pd.Series, forward: pd.Series, name: str, meta: Dict) -> Optional[Dict]:
        stats = calc_ic_stats(series, forward)
        ric = stats.get("rank_ic", float("nan"))
        if ric != ric:  # nan
            return None
        return {
            "name": name,
            "rank_ic": float(ric),
            "ic": float(stats.get("ic", float("nan"))),
            "ir": float(stats.get("ir", float("nan"))) if stats.get("ir") == stats.get("ir") else 0.0,
            "n": int(stats.get("n", 0)),
            **meta,
        }

    def mine(self, df: Optional[pd.DataFrame] = None) -> List[Dict[str, Any]]:
        if df is None:
            df = self.fetch_history()
        if len(df) < 80:
            logger.warning("history too short: %d", len(df))
            return []

        mat = compute_atom_matrix(df)
        forward = make_forward_label(df["close"].astype(float), horizon=1)

        candidates: List[Dict[str, Any]] = []

        # 1) 原子
        for name in ATOM_NAMES:
            if name not in mat.columns:
                continue
            r = self._eval_series(
                mat[name],
                forward,
                name=f"atom_{name}",
                meta={"type": "atom", "atom": name, "weight": 1.0},
            )
            if r:
                candidates.append(r)

        # 2) 简单二元：sub / add（控制组合数量）
        core = ["ret_z_20", "ret_z_40", "rsi_dev_14", "ma_dev_20", "vol_ratio_10_30", "range_pos_20", "vol_chg_20"]
        core = [c for c in core if c in mat.columns]
        for left, right in itertools.combinations(core, 2):
            for op in ("sub", "add"):
                if op == "sub":
                    series = mat[left] - mat[right]
                else:
                    series = mat[left] + mat[right]
                fname = f"expr_{op}_{left}_{right}"
                r = self._eval_series(
                    series,
                    forward,
                    name=fname,
                    meta={
                        "type": "expr",
                        "op": op,
                        "left": left,
                        "right": right,
                        "weight": 1.0,
                    },
                )
                if r:
                    candidates.append(r)

        # 排序
        candidates.sort(key=lambda x: abs(x.get("rank_ic", 0.0)), reverse=True)

        # 写入 registry
        now = datetime.now(timezone.utc).isoformat()
        saved = []
        for i, c in enumerate(candidates[: self.max_factors]):
            enabled = abs(c["rank_ic"]) >= self.min_abs_rank_ic
            item = {
                **c,
                "enabled": enabled,
                "decayed": False,
                "mined_at": now,
                "weight": max(0.2, abs(c["rank_ic"]) * 10),
            }
            self.registry.upsert(item)
            saved.append(item)
            logger.info(
                "[%02d] %s rank_ic=%.4f ic=%.4f enabled=%s",
                i,
                item["name"],
                item["rank_ic"],
                item["ic"],
                enabled,
            )

        # 淘汰过弱已启用因子
        n_off = self.registry.disable_decayed(min_abs_ic=self.min_abs_rank_ic * 0.5)
        if n_off:
            logger.info("disabled %d decayed factors", n_off)

        return saved


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    miner = FactorMiner(min_abs_rank_ic=0.025, max_factors=15, candle_limit=300)
    results = miner.mine()
    enabled = [r for r in results if r.get("enabled")]
    print(f"\n挖掘完成: 候选写入 {len(results)} 个, 启用 {len(enabled)} 个")
    print(f"registry: {miner.registry.path}")
    for r in enabled[:10]:
        print(f"  ✓ {r['name']:40s} rank_ic={r['rank_ic']:+.4f}")


if __name__ == "__main__":
    main()
