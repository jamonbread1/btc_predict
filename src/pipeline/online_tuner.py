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
    在线实际收盘对比、历史待结预测单批量自动对账与自适应残差微调引擎 (Pro Calibrated Edition)
    1. 使用 (pd.Timestamp(x).timestamp()) 原子秒数匹配，保证全部时段的 K线实战对账
    2. 新增贝叶斯残差纠正 (Bayesian Residual Drift Offset)，有效修正趋势性偏离
    3. 全自动将对标检查历史永久备份存储至 data/processed/prediction_audit_trail_log.csv
    """

    def __init__(self, db_path: str = "okx_history/bars.db", config=None):
        self.config = config or get_config()
        self.db_path = Path(db_path)
        self.csv_audit_path = Path("data/processed/prediction_audit_trail_log.csv")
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
            print(f"⚠️ [OnlineSelfTuner] 初始化历史对撞表异常: {e}")

    def log_predictions(self, pred_df: pd.DataFrame, pred_time: Optional[int] = None):
        """
        将即将发生的一组未来 K 线推断以绝对 Unix 秒主键存入 prediction_history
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
            self.export_audit_trail_to_csv()
        except Exception as e:
            print(f"⚠️ [OnlineSelfTuner] 记录预测目标抛错: {e}")

    def evaluate_new_bar_and_tune(
        self,
        latest_ts: int = 0,
        latest_close: float = 0.0,
        df_history: Optional[pd.DataFrame] = None
    ) -> Dict[str, Any]:
        """
        向后兼容别名方法 (Backwards-Compatible Shim)
        """
        if df_history is None or df_history.empty:
            return {"settled_count": 0, "status": "no_data"}
        return self.evaluate_all_pending_predictions(df_history)

    def evaluate_all_pending_predictions(self, df_history: pd.DataFrame) -> Dict[str, Any]:
        """
        对 prediction_history 中 target_ts <= 主表最新时间的待验单批量全自动现价结案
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
            self.export_audit_trail_to_csv()
        except Exception as e:
            print(f"⚠️ [OnlineSelfTuner] 批量实单评估异常: {e}")

        if settled_count >= 2:
            try:
                self.fine_tune_model(df_history)
            except Exception as e:
                print(f"⚠️ 在线微调建树略过: {e}")

        return {"settled_count": settled_count}

    def get_residual_bias_offset(self) -> float:
        """
        【开源贝叶斯自适应均值纠偏公式 (Bayesian Residual Drift Correction)】
        计算近 20 笔实打实测出的系统性误差偏置均值，在下波未来 K线计算里自动减去或加入偏移，
        真正实现闭线自省纠偏。
        """
        if not self.db_path.exists():
            return 0.0
        try:
            with sqlite3.connect(self.db_path) as conn:
                query = "SELECT residual FROM prediction_history WHERE actual_close IS NOT NULL ORDER BY target_ts DESC LIMIT 20"
                df_res = pd.read_sql_query(query, conn)
                if not df_res.empty:
                    mean_res = float(df_res["residual"].mean())
                    return float(np.clip(mean_res * 0.45, -120.0, 120.0))
        except Exception:
            pass
        return 0.0

    def fine_tune_model(self, df_history: pd.DataFrame) -> Dict[str, Any]:
        """
        对于合流了新标的及预言机溢价因子的训练集执行纯净交叉集成权值微调
        """
        print("🧠 [OnlineSelfTuner] 触发自适应对数似然与残差纠偏集成重训...")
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
        print(f"🔧 [OnlineSelfTuner] 在线模型残差自调参完毕 | 自适应对数权值: {ensemble_model.weights}")
        return {
            "status": "success",
            "calibrated_weights": ensemble_model.weights
        }

    def export_audit_trail_to_csv(self) -> Path:
        """
        全自动将 prediction_history 里的全部历史实测比对审计数据永久落地为本地 CSV 日志
        """
        if not self.db_path.exists():
            return self.csv_audit_path
        query = "SELECT target_ts, pred_ts, pred_close, pred_dir, pred_prob, actual_close, is_correct, residual FROM prediction_history ORDER BY target_ts DESC"
        try:
            with sqlite3.connect(self.db_path) as conn:
                df = pd.read_sql_query(query, conn)
            if not df.empty:
                df["target_time"] = pd.to_datetime(df["target_ts"], unit="s").dt.strftime("%Y-%m-%d %H:%M:%S")
                df["pred_time"] = pd.to_datetime(df["pred_ts"], unit="s").dt.strftime("%Y-%m-%d %H:%M:%S")
                self.csv_audit_path.parent.mkdir(parents=True, exist_ok=True)
                df.to_csv(self.csv_audit_path, index=False, encoding="utf-8-sig")
        except Exception as e:
            print(f"⚠️ [OnlineSelfTuner] 落地 CSV 审计日志失败: {e}")
        return self.csv_audit_path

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
            print(f"⚠️ [OnlineSelfTuner] 转换查表抛错: {e}")
        return pd.DataFrame()
