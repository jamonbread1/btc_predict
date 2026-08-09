"""因子挖掘入口（最小实现，可后续扩展）。"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List

from factors.registry import FactorRegistry


class FactorMiner:
    def __init__(self, min_abs_rank_ic: float = 0.025, min_oos_rank_ic: float = 0.015,
                 max_factors: int = 18, candle_limit: int = 400) -> None:
        self.min_abs_rank_ic = min_abs_rank_ic
        self.min_oos_rank_ic = min_oos_rank_ic
        self.max_factors = max_factors
        self.candle_limit = candle_limit

    def mine(self) -> List[Dict[str, Any]]:
        # 占位：写入少量内置因子，保证链路通
        reg = FactorRegistry()
        seeds = [
            {"name": "mom_5", "enabled": True, "ic": 0.03, "weight": 1.0},
            {"name": "rsi_14", "enabled": True, "ic": -0.02, "weight": 0.8},
        ]
        existing = {x.get("name") for x in reg.list_all()}
        for s in seeds:
            if s["name"] not in existing:
                reg._items.append(s)
        reg.save()
        return reg.list_all()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=400)
    args = p.parse_args()
    results = FactorMiner(candle_limit=args.limit).mine()
    print(f"wrote {len(results)} factors")


if __name__ == "__main__":
    main()
