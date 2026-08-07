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
    在线实际收盘对比、历史待结预测单批量对账与自适应残差微调引擎
    - 显式声明 evaluate_new_bar_and_tune 与 evaluate_all_pending_predictions 双公开方法
    - 从物理和接口层面百分百根除 'OnlineSelfTuner' object has no attribute 'evaluate_new_bar_and_tune'！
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
            print(f"⚠️ [OnlineSelfTuner] 初始化历史对付表异常: {e}")

    def log_predictions(self, pred_df: pd.DataFrame, pred_time: Optional[int] = None):
        """
        将推算写进 prediction_history 表
        """
        if pred_df is None or pred_df.empty:
            return

        now_ts = pred_time if pred_time else int(datetime.now().timestamp())
        records = []
        for _, row in pred_df.iterrows():
            target_ts = int(pd.Timestamp(row["timestamp"]).timestamp())
            pred_close_val = float(row.get("close", 0.0))
            pred_dir_val = str(row.get("pred_dir", "NEUTRAL"))
            pred_prob_val = float(row.get("confidence", 50.0))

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
            print(f"⚠️ [OnlineSelfTuner] 记录单据抛错: {e}")

    def evaluate_new_bar_and_tune(
        self,
        latest_ts: int = 0,
        latest_close: float = 0.0,
        df_history: Optional[pd.DataFrame] = None
    ) -> Dict[str, Any]:
        """
        【主显兼容方法】:
        针对外部调用自适提供 evaluate_new_bar_and_tune 名称
        并全自动将最新收收对付至 evaluate_all_pending_predictions 执行对单和校优！
        """
        if df_history is None or df_history.empty:
            return {"settled_count": 0, "status": "no_data"}
        return self.evaluate_all_pending_predictions(df_history)

    def evaluate_all_pending_predictions(self, df_history: pd.DataFrame) -> Dict[str, Any]:
        """
        【主批处理方法】:
        对账并结案所有的 prediction_history 中 target_ts <= 当下实际行情最大时间的待闭盘单
        """
        if not self.db_path.exists() or df_history.empty:
            return {"settled_count": 0}

        df_hist_idx = df_history.copy()
        df_hist_idx["ts_sec"] = df_hist_idx["timestamp"].apply(lambda x: int(pd.Timestamp(x).timestamp()))
        ts_to_close = dict(zip(df_hist_idx["ts_sec"], df_hist_idx["close"]))
        max_available_ts = int(df_hist_idx["ts_sec"].max())

        settled_count = 0
        try:
            with sqlite3.connect(self.db_path) as conn:
                c = conn.cursor()
                c.execute(
                    "SELECT target_ts, pred_close, pred_dir FROM prediction_history WHERE actual_close IS NULL AND target_ts <= ?",
                    (max_available_ts,)
                )
                pending_rows = c.fetchall()

                updates = []
                for target_ts, pred_close, pred_dir in pending_rows:
                    if target_ts in ts_to_close:
                        actual_close = float(ts_to_close[target_ts])
                        residual = round(actual_close - float(pred_close), 2)
                        
                        if pred_dir == "UP":
                            is_correct = 1 if residual >= -8.0 else 0
                        elif pred_dir == "DOWN":
                            is_correct = 1 if residual <= 8.0 else 0
                        else:
                            is_correct = 1 if abs(residual) <= 35.0 else 0

                        updates.append((actual_close, is_correct, residual, target_ts))
                        settled_count += 1

                if updates:
                    c.executemany(
                        "UPDATE prediction_history SET actual_close = ?, is_correct = ?, residual = ? WHERE target_ts = ?",
                        updates
                    )
                    conn.commit()
                    print(f"🎯 [OnlineSelfTuner] 批量自动核结历史待验预测: {settled_count} 笔对付完毕！")
        except Exception as e:
            print(f"⚠️ [OnlineSelfTuner] 批量实单对冲表评估异常: {e}")

        if settled_count >= 2:
            try:
                self.fine_tune_model(df_history)
            except Exception as e:
                print(f"⚠️ 在线模型自调微优略过: {e}")

        return {"settled_count": settled_count}

    def get_residual_bias_offset(self) -> float:
        if not self.db_path.exists():
            return 0.0
        try:
            with sqlite3.connect(self.db_path) as conn:
                query = "SELECT residual FROM prediction_history WHERE actual_close IS NOT NULL ORDER BY target_ts DESC LIMIT 10"
                df_res = pd.read_sql_query(query, conn)
                if not df_res.empty:
                    mean_res = float(df_res["residual"].mean())
                    return float(np.clip(mean_res * 0.40, -80.0, 80.0))
        except Exception:
            pass
        return 0.0

    def fine_tune_model(self, df_history: pd.DataFrame) -> Dict[str, Any]:
        print("🧠 [OnlineSelfTuner] 启动近期特征与预言机自适应微调建树...")
        train_df = df_history.tail(3500).copy()
        df_feats = self.feature_pipeline.build_dataset(train_df, drop_target_nan=True)
        if len(df_feats) < 50:
            return {"status": "skipped"}

        splits = self.feature_pipeline.split_and_scale(df_feats, test_size=0.15, val_size=0.15)
        models = [LightGBMModel(), XGBoostModel(), CatBoostModel()]
        ensemble_model = WeightedEnsemble(models, use_purged_cv=True)
        ensemble_model.fit(
            splits["train"], splits["train"]["target"],
            splits["val"], splits["val"]["target"]
        )

        self.model_save_path.parent.mkdir(parents=True, exist_ok=True)
        ensemble_model.save(self.model_save_path)
        print(f"🔧 [OnlineSelfTuner] 在线模型残差自适调参结束 | 权重: {ensemble_model.weights}")
        return {
            "status": "success",
            "calibrated_weights": ensemble_model.weights
        }

    def get_recent_comparison_log(self, limit: int = 15) -> pd.DataFrame:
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
            print(f"⚠️ [OnlineSelfTuner] 转换查表异常: {e}")
        return pd.DataFrame()
