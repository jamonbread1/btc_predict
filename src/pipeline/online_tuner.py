import os
import sqlite3
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Optional
from datetime import datetime

from src.config import get_config
from src.models import BaseModel, WeightedEnsemble, LightGBMModel, XGBoostModel, CatBoostModel
from src.features.pipeline import FeaturePipeline


class OnlineSelfTuner:
    """
    在线实际收盘对比与自适应微调引擎 (Online Prediction-vs-Actual Evaluator & Self-Tuner)
    1. 负责记录模型推断的未来 K线预测到 SQLite bars.db 的 prediction_history 表
    2. 每 6 分钟拉取新收盘 5m 数据后，自动检索对应预测记录进行准确率与绝对残差归因
    3. 自适应对新数据做小样本在野微调 (Warm-Start Calibration Fine-Tuning)
    """

    def __init__(self, db_path: str = "okx_history/bars.db", config=None):
        self.config = config or get_config()
        self.db_path = Path(db_path)
        self.feature_pipeline = FeaturePipeline(self.config)
        self.model_save_path = Path("models_saved/ensemble_btc_5m_model.joblib")
        self._ensure_table_exists()

    def _ensure_table_exists(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        query_table = """
        CREATE TABLE IF NOT EXISTS prediction_history (
            target_ts INTEGER PRIMARY KEY,
            pred_ts INTEGER,
            pred_close REAL,
            pred_dir TEXT,
            pred_prob REAL,
            actual_close REAL,
            is_correct INTEGER,
            residual REAL
        );
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                c = conn.cursor()
                c.execute(query_table)
                conn.commit()
        except Exception as e:
            print(f"⚠️ [OnlineSelfTuner] 初始化历史比对表异常: {e}")

    def log_predictions(self, pred_df: pd.DataFrame, pred_time: Optional[int] = None):
        """
        将即将发生的一组未来 K 线推断精确写入 prediction_history，严格对立各字段名
        """
        if pred_df is None or pred_df.empty:
            return

        now_ts = pred_time if pred_time else int(datetime.now().timestamp())
        records = []
        for _, row in pred_df.iterrows():
            target_ts = int(pd.to_datetime(row["timestamp"]).timestamp())
            pred_close_val = float(row.get("close", 0.0))
            pred_dir_val = str(row.get("pred_dir", "NEUTRAL"))
            pred_prob_val = float(row.get("confidence", 50.0))

            # 防止错误把置信比或者极小值当成 BTC 价位写入
            if pred_close_val < 100.0:
                continue

            records.append((
                target_ts,
                now_ts,
                pred_close_val,
                pred_dir_val,
                pred_prob_val,
                None,
                None,
                None
            ))

        try:
            with sqlite3.connect(self.db_path) as conn:
                c = conn.cursor()
                c.executemany(
                    """
                    INSERT OR REPLACE INTO prediction_history
                    (target_ts, pred_ts, pred_close, pred_dir, pred_prob, actual_close, is_correct, residual)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    records
                )
                conn.commit()
        except Exception as e:
            print(f"⚠️ [OnlineSelfTuner] 记录预测目标到表异常: {e}")

    def evaluate_new_bar_and_tune(self, latest_ts: int, latest_close: float, df_history: pd.DataFrame) -> Dict[str, Any]:
        """
        在获取到最新的 5m 完结 K线 (latest_ts, latest_close) 后，
        检索是否在该时戳上有已留存的预测目标，并作实地偏差核算与在线自适应微调
        """
        eval_res = {
            "matched": False,
            "target_ts": latest_ts,
            "actual_close": latest_close,
            "pred_dir": "N/A",
            "is_correct": -1,
            "residual": 0.0,
            "tuned": False,
            "weights": None
        }

        if not self.db_path.exists():
            return eval_res

        try:
            with sqlite3.connect(self.db_path) as conn:
                c = conn.cursor()
                c.execute(
                    "SELECT pred_close, pred_dir FROM prediction_history WHERE target_ts = ? AND actual_close IS NULL",
                    (latest_ts,)
                )
                row = c.fetchone()
                if row:
                    pred_close = float(row[0])
                    pred_dir = str(row[1])
                    residual = round(latest_close - pred_close, 2)

                    is_correct = 1 if (
                        (pred_dir == "UP" and residual >= -5.0) or
                        (pred_dir == "DOWN" and residual <= 5.0) or
                        (pred_dir == "NEUTRAL" and abs(residual) <= 30.0)
                    ) else 0

                    c.execute(
                        "UPDATE prediction_history SET actual_close = ?, is_correct = ?, residual = ? WHERE target_ts = ?",
                        (latest_close, is_correct, residual, latest_ts)
                    )
                    conn.commit()
                    eval_res.update({
                        "matched": True,
                        "pred_dir": pred_dir,
                        "is_correct": is_correct,
                        "residual": residual
                    })
                    print(f"🎯 [OnlineSelfTuner] 真实收盘对比就绪 | 实收: ${latest_close:,.2f} | 原预测: {pred_dir} | 误差: {residual} | 命中: {'✅' if is_correct else '❌'}")
        except Exception as e:
            print(f"⚠️ [OnlineSelfTuner] 比对最近收盘发生异常: {e}")

        try:
            tuned_info = self.fine_tune_model(df_history)
            eval_res["tuned"] = True
            eval_res["weights"] = tuned_info.get("calibrated_weights")
        except Exception as e:
            print(f"⚠️ 在线微调建树略过: {e}")

        return eval_res

    def fine_tune_model(self, df_history: pd.DataFrame) -> Dict[str, Any]:
        """
        在线自适应精调建树器
        """
        print("🧠 [OnlineSelfTuner] 启动近期窗口的特征与预言机升贴水自适应微调建树...")
        train_df = df_history.tail(3200).copy()
        df_feats = self.feature_pipeline.build_dataset(train_df)
        if len(df_feats) < 60:
            return {"status": "skipped_not_enough_data"}

        splits = self.feature_pipeline.split_and_scale(df_feats, test_size=0.15, val_size=0.15)
        models = [LightGBMModel(), XGBoostModel(), CatBoostModel()]
        ensemble_model = WeightedEnsemble(models)
        ensemble_model.fit(
            splits["train"], splits["train"]["target"],
            splits["val"], splits["val"]["target"]
        )

        self.model_save_path.parent.mkdir(parents=True, exist_ok=True)
        ensemble_model.save(self.model_save_path)
        print(f"🔧 [OnlineSelfTuner] 在线自适应调参及建树圆满成功 | 自适应对数权值: {ensemble_model.weights}")
        return {
            "status": "success",
            "calibrated_weights": ensemble_model.weights
        }

    def get_recent_comparison_log(self, limit: int = 15) -> pd.DataFrame:
        """
        查询在数据库保存的最近 N 笔 AI 预测与收盘对比审计清单 (已完全修正字段与数据列防反转映射)
        """
        if not self.db_path.exists():
            return pd.DataFrame()
        query = """
        SELECT target_ts, pred_ts, pred_close, pred_dir, pred_prob, actual_close, is_correct, residual
        FROM prediction_history
        ORDER BY target_ts DESC
        LIMIT ?
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                df = pd.read_sql_query(query, conn, params=(limit,))
            if not df.empty:
                df["🎯 指引收盘时间"] = pd.to_datetime(df["target_ts"], unit="s").dt.strftime("%Y-%m-%d %H:%M:%S")
                df["🔮 AI 预测方向"] = df["pred_dir"]
                df["💯 置信度"] = df["pred_prob"].map(lambda x: f"{x:.1f}%" if pd.notnull(x) and x > 1.0 else "50.0%")
                df["⚡ 预测收盘价"] = df["pred_close"].map(lambda x: f"${x:,.2f}" if pd.notnull(x) and x > 100.0 else "N/A")
                df["🏁 实录闭合真价"] = df["actual_close"].map(lambda x: f"${x:,.2f}" if pd.notnull(x) and x > 100.0 else "⏳ 待闭盘收线")
                df["📐 绝对价差"] = df["residual"].map(lambda x: f"{x:+.2f}" if pd.notnull(x) else "-")
                df["🛡️ 准确度验收"] = df["is_correct"].map({1: "✅ 准确命中", 0: "❌ 有所偏差", -1: "⏳ 待实测", None: "⏳ 待闭盘收线"})

                display_cols = [
                    "🎯 指引收盘时间",
                    "🔮 AI 预测方向",
                    "💯 置信度",
                    "⚡ 预测收盘价",
                    "🏁 实录闭合真价",
                    "📐 绝对价差",
                    "🛡️ 准确度验收"
                ]
                return df[display_cols]
        except Exception as e:
            print(f"⚠️ [OnlineSelfTuner] 提取展示表异常: {e}")
        return pd.DataFrame()
