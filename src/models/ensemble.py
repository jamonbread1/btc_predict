import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional
from sklearn.metrics import log_loss, mean_squared_error
from src.models.base import BaseModel
from src.models.cv import PurgedTimeSeriesCV


class WeightedEnsemble(BaseModel):
    """
    自适应纯净滚动交叉验证集成器 (Purged CV Adaptive Ensemble)
    1. 自动对给定的多候选模型执行 Purged Group TimeSeries Cross-Validation
    2. 基于各模型在未隔离多折样本外上的调整后损失与过拟合偏载度 (Skew Penalty)
       反向自适应分配集成权值，自动削弱或惩罚单向死多头/死空头模型！
    3. 全面融合 LightGBM, XGBoost, CatBoost 推导出最合理解的未来判断。
    """

    def __init__(
        self,
        models: List[BaseModel],
        weights: Optional[List[float]] = None,
        task_type: str = "classification",
        use_purged_cv: bool = True
    ):
        super().__init__(name="WeightedEnsemble", task_type=task_type)
        self.models = models
        self.weights = weights or [1.0 / len(models)] * len(models)
        self.use_purged_cv = use_purged_cv
        self.cv_results: Dict[str, Dict[str, Any]] = {}
        self.is_calibrated = False

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series, X_val: Optional[pd.DataFrame] = None, y_val: Optional[pd.Series] = None):
        """
        全平台时序纯净组交叉验证权重探索 + 子模型正式拟合
        """
        self.feature_names = list(X_train.columns)

        # 1. 启动多模型样本外纯净交叉验证 (Purged Group CV Validation)
        if self.use_purged_cv and len(X_train) >= 200:
            print("🛡️ [AdaptiveEnsemble] 启动 Purged TimeSeries 纯净组多折滚动交叉验证...")
            cv_engine = PurgedTimeSeriesCV(n_splits=3, embargo_bars=36)
            self.cv_results = cv_engine.evaluate_models(self.models, X_train, y_train)

            # 依据 CV 的非单边偏斜得分配置集成权重
            raw_weights = []
            for m in self.models:
                m_res = self.cv_results.get(m.name, {})
                w = float(m_res.get("cv_score_weight", 1.0))
                raw_weights.append(w)

            total_w = sum(raw_weights) + 1e-9
            self.weights = [round(w / total_w, 4) for w in raw_weights]
            self.is_calibrated = True
            print(f"🎯 [AdaptiveEnsemble] 纯净交叉验证权值自校准完毕! 比例: {dict(zip([m.name for m in self.models], self.weights))}")
        else:
            self.weights = [round(1.0 / len(self.models), 4)] * len(self.models)

        # 2. 正式在有效窗口上拟合候选模型
        for idx, model in enumerate(self.models):
            print(f"🔧 [AdaptiveEnsemble] 正在正式对准训练核心子模型 [{idx+1}/{len(self.models)}]: {model.name} ...")
            model.fit(X_train, y_train, X_val, y_val)

        print("✅ [AdaptiveEnsemble] 全量集成训练结束，具有真正抵御单极与多空失衡能力的模型在列!")

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        probas = []
        for idx, model in enumerate(self.models):
            p = model.predict_proba(X)
            probas.append(p * self.weights[idx])
        
        sum_proba = np.sum(probas, axis=0)
        return sum_proba

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.task_type == "classification":
            proba = self.predict_proba(X)
            return np.argmax(proba, axis=1)
        else:
            probas = [model.predict(X) * self.weights[idx] for idx, model in enumerate(self.models)]
            return np.sum(probas, axis=0)

    def get_feature_importance(self) -> pd.DataFrame:
        imp_dfs = []
        for idx, model in enumerate(self.models):
            df_imp = model.get_feature_importance()
            if not df_imp.empty:
                df_imp["importance"] = df_imp["importance"] * self.weights[idx]
                imp_dfs.append(df_imp)

        if not imp_dfs:
            return pd.DataFrame()

        merged = pd.concat(imp_dfs, axis=0)
        grouped = merged.groupby("feature")["importance"].sum().reset_index()
        return grouped.sort_values("importance", ascending=False).reset_index(drop=True)
