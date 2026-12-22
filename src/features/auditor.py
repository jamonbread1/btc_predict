"""特征审计：低方差 / 高共线性剪枝（仅应在训练窗上调用）。"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


class FeatureAuditor:
    def __init__(self, corr_threshold: float = 0.95, var_threshold: float = 1e-6):
        self.corr_threshold = corr_threshold
        self.var_threshold = var_threshold
        self.dropped_features: List[str] = []
        self.audit_report: Dict[str, Any] = {}

    def audit_and_prune(
        self, df: pd.DataFrame, feature_names: List[str]
    ) -> Tuple[List[str], Dict[str, Any]]:
        valid_feats = [f for f in feature_names if f in df.columns]
        if not valid_feats:
            self.audit_report = {
                "total_initial": 0,
                "retained_count": 0,
                "dropped_variance_count": 0,
                "dropped_correlation_count": 0,
                "dropped_list": [],
                "audit_passed": False,
                "msg": "无候选特征",
            }
            return [], self.audit_report

        sub_df = df[valid_feats].replace([np.inf, -np.inf], np.nan)
        dropped_by_nan = [c for c in valid_feats if sub_df[c].notna().sum() < 5]
        work = [c for c in valid_feats if c not in dropped_by_nan]
        sub_df = sub_df[work] if work else sub_df

        dropped_by_var: List[str] = []
        if work:
            variances = sub_df.var(numeric_only=True)
            for col in work:
                val = variances.get(col, np.nan)
                if np.isnan(val) or val <= self.var_threshold:
                    dropped_by_var.append(col)

        remaining_feats = [f for f in work if f not in dropped_by_var]

        dropped_by_corr: List[str] = []
        if len(remaining_feats) > 1:
            corr_mat = sub_df[remaining_feats].corr().abs()
            upper_tri = corr_mat.where(np.triu(np.ones(corr_mat.shape), k=1).astype(bool))
            for col in upper_tri.columns:
                if any(upper_tri[col] > self.corr_threshold):
                    dropped_by_corr.append(col)

        clean_features = [f for f in remaining_feats if f not in dropped_by_corr]
        self.dropped_features = dropped_by_nan + dropped_by_var + dropped_by_corr

        if not clean_features:
            fallback = remaining_feats or work or valid_feats
            clean_features = fallback[: min(32, len(fallback))]
            audit_passed = False
        elif len(clean_features) < 3:
            fallback = remaining_feats or work
            clean_features = fallback[: min(10, len(fallback))]
            audit_passed = False
        else:
            audit_passed = True

        retained = set(clean_features)
        self.dropped_features = [c for c in self.dropped_features if c not in retained]
        self.audit_report = {
            "dropped_by_reason": {
                reason: [c for c in columns if c not in retained]
                for reason, columns in (("nan", dropped_by_nan), ("variance", dropped_by_var),
                                        ("correlation", dropped_by_corr))
            },
            "total_initial": len(valid_feats),
            "retained_count": len(clean_features),
            "dropped_variance_count": len(set(dropped_by_var) - retained),
            "dropped_correlation_count": len(set(dropped_by_corr) - retained),
            "dropped_nan_count": len(set(dropped_by_nan) - retained),
            "dropped_list": self.dropped_features,
            "audit_passed": audit_passed,
        }
        print(
            f"🛡️ [FeatureAuditor] 审计完成! 初始特征 {len(valid_feats)} -> 纯净特征 {len(clean_features)} "
            f"(剔除冗余共线性: {len(dropped_by_corr)} 处)"
        )
        return clean_features, self.audit_report
