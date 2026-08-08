import os
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Optional
from datetime import datetime

from src.config import get_config
from src.models import BaseModel, WeightedEnsemble, LightGBMModel, XGBoostModel, CatBoostModel
from src.features.pipeline import FeaturePipeline
from src.utils.db import connect as db_connect
from src.utils.paths import processed_dir


class OnlineSelfTuner:
    """
    在线收盘对比、待结预测批量对账与自适应残差微调
    - is_correct 改为相对收益率阈值，避免 BTC ~10万价位下 ±8 美元过严/失真
    """

    def __init__(self, db_path: str = "okx_history/bars.db", config=None):
        self.config = config or get_config()
        self.db_path = Path(db_path)
        self.csv_audit_path = processed_dir(self.config) / "prediction_audit_trail_log.csv"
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
        # 对账表（因子引擎数据源）：每根已结算预测一行，带引擎标签，
        # future 多引擎对账按 (target_ts, engine) 区分
        query_recon = """
        CREATE TABLE IF NOT EXISTS reconciliation (
            target_ts INTEGER NOT NULL,
            engine TEXT NOT NULL DEFAULT 'ensemble',
            pred_ts INTEGER,
            pred_close REAL,
            pred_dir TEXT,
            pred_prob REAL,
            actual_close REAL,
            residual REAL,
            residual_bps REAL,
            is_correct INTEGER,
            settled_ts INTEGER,
            PRIMARY KEY (target_ts, engine)
        );
        """
        try:
            with db_connect(self.db_path) as conn:
                c = conn.cursor()
                c.execute(query_table)
                c.execute(query_recon)
                conn.commit()
        except Exception as e:
            print(f"⚠️ [OnlineSelfTuner] 初始化历史对撞表异常: {e}")

    def log_predictions(self, pred_df: pd.DataFrame, pred_time: Optional[int] = None):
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
            with db_connect(self.db_path) as conn:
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
        if df_history is None or df_history.empty:
            return {"settled_count": 0, "status": "no_data"}
        return self.evaluate_all_pending_predictions(df_history)

    def evaluate_all_pending_predictions(self, df_history: pd.DataFrame, auto_retrain: bool = True) -> Dict[str, Any]:
        """对账待结预测。auto_retrain=False 时只结算不重训（重训由市场循环按间隔触发，
        避免在请求/同步路径上偶发全量重训造成卡顿）。"""
        if not self.db_path.exists() or df_history.empty:
            return {"settled_count": 0}

        df_hist_idx = df_history.copy()
        df_hist_idx["ts_sec"] = df_hist_idx["timestamp"].apply(lambda x: int(pd.Timestamp(x).timestamp()))
        ts_to_close = dict(zip(df_hist_idx["ts_sec"], df_hist_idx["close"]))
        max_available_ts = int(df_hist_idx["ts_sec"].max())

        settled_count = 0
        try:
            with db_connect(self.db_path) as conn:
                c = conn.cursor()
                c.execute(
                    "SELECT target_ts, pred_ts, pred_close, pred_dir, pred_prob FROM prediction_history "
                    "WHERE actual_close IS NULL AND target_ts <= ?",
                    (max_available_ts,)
                )
                pending_rows = c.fetchall()

                updates = []
                recon_rows = []
                settled_ts = int(datetime.now().timestamp())
                for target_ts, pred_ts, pred_close, pred_dir, pred_prob in pending_rows:
                    if target_ts in ts_to_close:
                        actual_close = float(ts_to_close[target_ts])
                        residual = round(actual_close - float(pred_close), 2)
                        rel_err = residual / max(actual_close, 1.0)
                        if pred_dir == "UP":
                            is_correct = 1 if rel_err >= -0.0008 else 0
                        elif pred_dir == "DOWN":
                            is_correct = 1 if rel_err <= 0.0008 else 0
                        else:
                            is_correct = 1 if abs(rel_err) <= 0.0025 else 0

                        updates.append((actual_close, is_correct, residual, target_ts))
                        recon_rows.append((
                            target_ts, "ensemble", pred_ts, float(pred_close), pred_dir,
                            float(pred_prob) if pred_prob is not None else None,
                            actual_close, residual, round(rel_err * 1e4, 2), is_correct, settled_ts,
                        ))
                        settled_count += 1

                if updates:
                    c.executemany(
                        "UPDATE prediction_history SET actual_close = ?, is_correct = ?, residual = ? WHERE target_ts = ?",
                        updates
                    )
                    # 同步落对账表（因子引擎数据源）
                    c.executemany(
                        """INSERT OR REPLACE INTO reconciliation
                        (target_ts, engine, pred_ts, pred_close, pred_dir, pred_prob,
                         actual_close, residual, residual_bps, is_correct, settled_ts)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        recon_rows,
                    )
                    conn.commit()
                    print(f"🎯 [OnlineSelfTuner] 批量自动核结历史待验预测: {settled_count} 笔对付完毕（已录对账表）！")
            self.export_audit_trail_to_csv()
        except Exception as e:
            print(f"⚠️ [OnlineSelfTuner] 批量实单评估异常: {e}")

        if auto_retrain and settled_count >= 2:
            try:
                self.fine_tune_model(df_history)
            except Exception as e:
                print(f"⚠️ 在线微调建树略过: {e}")

        return {"settled_count": settled_count}

    def get_residual_bias_offset(
        self,
        window: Optional[int] = None,
        shrink: Optional[float] = None,
        clip_usd: Optional[float] = None,
    ) -> float:
        """残差偏置纠偏量：最近 window 条已结算残差均值 × shrink，clip 限幅。
        参数读 config.yaml online.bias 段。目标是让预测偏差稳定地围绕 0 波动。"""
        bias_cfg = (self.config.get_section("online") or {}).get("bias", {}) or {}
        if not bias_cfg.get("enabled", True):
            return 0.0
        window = int(window if window is not None else bias_cfg.get("window", 20))
        shrink = float(shrink if shrink is not None else bias_cfg.get("shrink", 0.45))
        clip_usd = float(clip_usd if clip_usd is not None else bias_cfg.get("clip_usd", 120.0))
        if not self.db_path.exists():
            return 0.0
        try:
            with db_connect(self.db_path) as conn:
                query = "SELECT residual FROM prediction_history WHERE actual_close IS NOT NULL ORDER BY target_ts DESC LIMIT ?"
                df_res = pd.read_sql_query(query, conn, params=(window,))
                if not df_res.empty:
                    mean_res = float(df_res["residual"].mean())
                    return float(np.clip(mean_res * shrink, -clip_usd, clip_usd))
        except Exception:
            pass
        return 0.0

    def get_bias_stats(self, window: int = 60) -> Dict[str, Any]:
        """偏差统计：最近 window 条已结算记录的残差分布 + 当前纠偏量（供前端偏差面板）。"""
        if not self.db_path.exists():
            return {"rows": [], "summary": {}}
        try:
            with db_connect(self.db_path) as conn:
                df = pd.read_sql_query(
                    "SELECT target_ts, pred_close, actual_close, residual, is_correct "
                    "FROM prediction_history WHERE actual_close IS NOT NULL "
                    "ORDER BY target_ts DESC LIMIT ?",
                    conn, params=(int(window),),
                )
            if df.empty:
                return {"rows": [], "summary": {}}
            df = df.sort_values("target_ts").reset_index(drop=True)
            res = df["residual"].astype(float)
            n_dir = int(df["is_correct"].isin([0, 1]).sum())
            summary = {
                "n": int(len(df)),
                "mean": round(float(res.mean()), 2),
                "std": round(float(res.std(ddof=0)), 2) if len(res) > 1 else 0.0,
                "abs_mean": round(float(res.abs().mean()), 2),
                "hit_rate": round(float(df["is_correct"].mean()), 4) if n_dir else None,
                "offset": round(self.get_residual_bias_offset(), 2),
            }
            df["ts"] = pd.to_datetime(df["target_ts"], unit="s").dt.strftime("%Y-%m-%d %H:%M:%S")
            df["rolling_mean"] = res.rolling(10, min_periods=1).mean().round(2)
            return {
                "rows": df[["ts", "residual", "rolling_mean", "is_correct"]].round(3).to_dict(orient="records"),
                "summary": summary,
            }
        except Exception as e:
            return {"rows": [], "summary": {}, "error": str(e)}

    def fine_tune_model(self, df_history: pd.DataFrame) -> Dict[str, Any]:
        print("🧠 [OnlineSelfTuner] 触发自适应对数似然与残差纠偏集成重训...")
        train_df = df_history.tail(3500).copy()
        df_feats = self.feature_pipeline.build_dataset(train_df, drop_target_nan=True)
        if len(df_feats) < 50:
            return {"status": "skipped"}

        splits = self.feature_pipeline.split_and_scale(df_feats, test_size=0.15, val_size=0.15)
        # LIVE: use Optuna-tuned hyperparams when available
        try:
            from src.models.hyperparams_store import build_ensemble_with_tuned, load_tuned_hyperparams
            tuned = load_tuned_hyperparams()
            if tuned:
                print(f"📦 [OnlineSelfTuner] load tuned hyperparams: {list(tuned.keys())}")
            ensemble_model = build_ensemble_with_tuned(task_type="classification", tuned=tuned, use_purged_cv=True)
        except Exception as e:
            print(f"⚠️ tuned hyperparams fallback to defaults: {e}")
            models = [LightGBMModel(), XGBoostModel(), CatBoostModel()]
            ensemble_model = WeightedEnsemble(models, use_purged_cv=True)
        ensemble_model.fit(
            splits["train"], splits["train"]["target"],
            splits["val"], splits["val"]["target"]
        )
        # 绑定训练用 scaler（训练/推理同尺度，修复此前线上错位问题）
        if self.feature_pipeline._is_fitted:
            ensemble_model.set_feature_scaler(self.feature_pipeline.scaler, splits["features"])

        self.model_save_path.parent.mkdir(parents=True, exist_ok=True)
        ensemble_model.save(self.model_save_path)  # 原子保存
        try:
            from src.core.services import get_registry
            get_registry().update(ensemble_model)  # 预测侧立即用新模型
        except Exception:
            pass
        print(f"🔧 [OnlineSelfTuner] online retrain done | weights: {ensemble_model.weights}")
        return {
            "status": "success",
            "calibrated_weights": ensemble_model.weights
        }

    def get_recent_reconciliation(self, limit: int = 40) -> pd.DataFrame:
        """对账表预览（UI 库表页用）。"""
        if not self.db_path.exists():
            return pd.DataFrame()
        try:
            with db_connect(self.db_path) as conn:
                df = pd.read_sql_query(
                    "SELECT target_ts, engine, pred_close, pred_dir, pred_prob, actual_close, "
                    "residual, residual_bps, is_correct, settled_ts "
                    "FROM reconciliation ORDER BY target_ts DESC LIMIT ?",
                    conn, params=(int(limit),))
            if not df.empty:
                df["ts"] = pd.to_datetime(df["target_ts"], unit="s").dt.strftime("%Y-%m-%d %H:%M:%S")
            return df
        except Exception as e:
            print(f"⚠️ [OnlineSelfTuner] 对账表查询: {e}")
            return pd.DataFrame()

    def export_audit_trail_to_csv(self) -> Path:
        if not self.db_path.exists():
            return self.csv_audit_path
        query = (
            "SELECT target_ts, pred_ts, pred_close, pred_dir, pred_prob, actual_close, is_correct, residual "
            "FROM prediction_history ORDER BY target_ts DESC"
        )
        try:
            with db_connect(self.db_path) as conn:
                df = pd.read_sql_query(query, conn)
            if not df.empty:
                df["target_time"] = pd.to_datetime(df["target_ts"], unit="s").dt.strftime("%Y-%m-%d %H:%M:%S")
                df["pred_time"] = pd.to_datetime(df["pred_ts"], unit="s").dt.strftime("%Y-%m-%d %H:%M:%S")
                self.csv_audit_path.parent.mkdir(parents=True, exist_ok=True)
                df.to_csv(self.csv_audit_path, index=False, encoding="utf-8-sig")
        except Exception as e:
            print(f"⚠️ [OnlineSelfTuner] CSV export failed: {e}")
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
            with db_connect(self.db_path) as conn:
                df = pd.read_sql_query(query, conn, params=(limit,))
            if not df.empty:
                df["ts"] = pd.to_datetime(df["target_ts"], unit="s").dt.strftime("%Y-%m-%d %H:%M:%S")
                df["dir"] = df["pred_dir"]
                df["conf"] = df["pred_prob"].map(lambda x: f"{x:.1f}%" if pd.notnull(x) and x > 1.0 else "50.0%")
                df["pred"] = df["pred_close"].map(lambda x: f"${x:,.2f}" if pd.notnull(x) and x > 100.0 else "N/A")
                df["actual"] = df["actual_close"].map(lambda x: f"${x:,.2f}" if pd.notnull(x) and x > 100.0 else "pending")
                df["residual_v"] = df["residual"].map(lambda x: f"{x:+.2f}" if pd.notnull(x) else "-")
                df["ok"] = df["is_correct"].map({1: "hit", 0: "miss", -1: "pending", None: "pending"})
                return df[["ts", "dir", "conf", "pred", "actual", "residual_v", "ok"]]
        except Exception as e:
            print(f"⚠️ [OnlineSelfTuner] log query: {e}")
        return pd.DataFrame()
