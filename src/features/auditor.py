import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Any


class FeatureAuditor:
    """
    量化指标自检与防过拟合审计器 (Feature Auditor & Anti-Overfitting Pruner)
    1. 扫描剔除低方差、常数与噪音列 (Zero/Low Variance Pruning)
    2. 计算多重共线性皮尔逊相关矩阵，剔除高度相互关联 (> 0.95) 的冗余技术因子
    """

    def __init__(self, corr_threshold: float = 0.95, var_threshold: float = 1e-6):
        self.corr_threshold = corr_threshold
        self.var_threshold = var_threshold
        self.dropped_features: List[str] = []
        self.audit_report: Dict[str, Any] = {}

    def audit_and_prune(self, df: pd.DataFrame, feature_names: List[str]) -> Tuple[List[str], Dict[str, Any]]:
        """
        输入完整的有效数字特征列表 feature_names，返回通过审计排查的精简纯净因子列表
        """
        valid_feats = [f for f in feature_names if f in df.columns]
        sub_df = df[valid_feats].copy()

        dropped_by_var = []
        dropped_by_corr = []

        # 1. 低方差/零方差排查
        variances = sub_df.var()
        for col, val in variances.items():
            if np.isnan(val) or val <= self.var_threshold:
                dropped_by_var.append(col)

        remaining_feats = [f for f in valid_feats if f not in dropped_by_var]

        # 2. 相关系数高共线性剪枝
        if len(remaining_feats) > 1:
            corr_mat = sub_df[remaining_feats].corr().abs()
            upper_tri = corr_mat.where(np.triu(np.ones(corr_mat.shape), k=1).astype(bool))
            
            for col in upper_tri.columns:
                if any(upper_tri[col] > self.corr_threshold):
                    dropped_by_corr.append(col)

        clean_features = [f for f in remaining_feats if f not in dropped_by_corr]
        self.dropped_features = dropped_by_var + dropped_by_corr

        self.audit_report = {
            "total_initial": len(valid_feats),
            "retained_count": len(clean_features),
            "dropped_variance_count": len(dropped_by_var),
            "dropped_correlation_count": len(dropped_by_corr),
            "dropped_list": self.dropped_features,
            "audit_passed": True
        }

        if len(clean_features) < 3:
            # 如果因为数据异常或全同列导致只剩下不足3个，降维保护让剩余核心列保留
            clean_features = remaining_feats[:min(10, len(remaining_feats))]
            self.audit_report["audit_passed"] = False

        print(f"🛡️ [FeatureAuditor] 审计完成! 初始特征 {len(valid_feats)} -> 纯净特征 {len(clean_features)} (剔除冗余共线性: {len(dropped_by_corr)} 处)")
        return clean_features, self.audit_report
