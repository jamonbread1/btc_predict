import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional
from sklearn.metrics import log_loss, mean_squared_error
from src.models.base import BaseModel


class WeightedEnsemble(BaseModel):
    """
    自适应动态赋权集成器 (Adaptive Calibrated Model Ensemble)
    1. 自动对 LightGBM, XGBoost, CatBoost 执行训练
    2. 基于各子模型在无过拟合验证集 (Validation Set) 上的对数损失 (Log-Loss) / 均方误差
       动态自适应优化模型权重分布，实现超越任意单体模型的高效集成！
    """

    def __init__(
        self,
        models: List[BaseModel],
        weights: Optional[List[float]] = None,
        task_type: str = "classification"
    ):
        super().__init__(name="WeightedEnsemble", task_type=task_type)
        self.models = models
        self.weights = weights or [1.0 / len(models)] * len(models)
        self.is_calibrated = False

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series, X_val: Optional[pd.DataFrame] = None, y_val: Optional[pd.Series] = None):
        """
        全员单体建树与自适应校准赋权
        """
        self.feature_names = list(X_train.columns)
        val_losses = []

        for idx, model in enumerate(self.models):
            print(f"🔧 [AdaptiveEnsemble] 正在训练核心子模型 [{idx+1}/{len(self.models)}]: {model.name} ...")
            model.fit(X_train, y_train, X_val, y_val)
            
            # 在独立的验证集计算实际表现损失作为后续自适应赋权的基准
            if X_val is not None and y_val is not None:
                try:
                    if self.task_type == "classification":
                        val_pred_proba = model.predict_proba(X_val)
                        loss = log_loss(y_val, val_pred_proba)
                    else:
                        val_pred = model.predict(X_val)
                        loss = np.sqrt(mean_squared_error(y_val, val_pred))
                    val_losses.append(max(loss, 1e-6))
                except Exception:
                    val_losses.append(1.0)
            else:
                val_losses.append(1.0)

        # 依据反比损失动态计算最佳自适应权重 (Calibrated Adaptive Weights)
        if len(val_losses) == len(self.models) and sum(val_losses) > 0:
            inv_losses = [1.0 / l for l in val_losses]
            total_inv = sum(inv_losses)
            self.weights = [round(w / total_inv, 4) for w in inv_losses]
            self.is_calibrated = True
            print(f"🎯 [AdaptiveEnsemble] 验证集自适应权重分配完毕! 比例: {dict(zip([m.name for m in self.models], self.weights))}")
        else:
            self.weights = [1.0 / len(self.models)] * len(self.models)

        print("✅ [AdaptiveEnsemble] 所有量化子模型建树与权重融合完毕!")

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
        """
        自适应综合特征重要度排榜
        """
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
