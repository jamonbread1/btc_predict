from __future__ import annotations

import pandas as pd

from src.config import get_config
from src.features.indicators import add_indicators
from src.features.targets import make_targets


class FeaturePipeline:
    def __init__(self, config=None):
        self.config = config or get_config()
        self.feat_cfg = self.config.get_section("features")
        self.tgt_cfg = self.config.get_section("target")

    def build(self, df: pd.DataFrame, with_target: bool = True) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame()
        out = add_indicators(df, self.feat_cfg)
        if with_target:
            out = make_targets(out, self.tgt_cfg)
        return out
