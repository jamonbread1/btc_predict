"""严格时间回测：只评涨跌方向准确率。

与实盘对齐（方案 A）：
- 数据：本地 5m bars.db
- 标签：y_t = 1{close[t+1] > close[t]}（与 dual_engine pred_log settle 一致）
- 模型：启动时 load 当前 Ensemble / 权重 / 因子 registry，全程冻结，不重训
- 可选：ProbabilityCalibrator（与实盘同一套）
- 不在本回测内重新挖掘因子或 Optuna

输出：
- accuracy / acc_consensus：共识方向准确率
- acc_stat / acc_factor / acc_ensemble：各引擎单独方向准确率
- acc_confident：|prob-0.5| >= conf_edge 的样本准确率
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from predict.direction import direction_from_prob

logger = logging.getLogger("predict.backtest")


def _ensure_vol(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "vol" not in out.columns and "volume" in out.columns:
        out["vol"] = out["volume"]
    if "volume" not in out.columns and "vol" in out.columns:
        out["volume"] = out["vol"]
    if "confirm" not in out.columns:
        out["confirm"] = 1
    return out


def _dir_from_p(p: float) -> str:
    return "UP" if float(p) >= 0.5 else "DOWN"


def _hit(pred_dir: str, actual_up: int) -> int:
    pred_up = 1 if pred_dir == "UP" else 0
    return int(pred_up == int(actual_up))


def run_direction_backtest(
    df: pd.DataFrame,
    *,
    n_bars: int = 2000,
    train_ratio: float = 0.7,
    min_hist: int = 120,
    step: int = 1,
    record_log: bool = True,
    conf_edge: float = 0.03,
    use_calibration: bool = True,
    use_bias: bool = False,
) -> Dict[str, Any]:
    """
    从最新往前取 n_bars；前 train_ratio 为 warm-up（不计入准确率），
    后 (1-train_ratio) 为评测段。每一步只用 df.iloc[:i+1]。

    Ensemble / 权重 / registry：磁盘当前版本，全程冻结。
    use_calibration: 与实盘同一 ProbabilityCalibrator。
    use_bias: 默认 False（纯净回测）；实盘仍会用 pred_log bias。
    conf_edge: |prob_up - 0.5| >= conf_edge 计入 acc_confident。
    """
    if df is None or len(df) < min_hist + 30:
        return {"ok": False, "error": f"样本不足 need>={min_hist + 30}"}

    work = _ensure_vol(df).tail(int(n_bars)).reset_index(drop=True)
    n = len(work)
    warm = max(min_hist, int(n * float(train_ratio)))
    warm = min(warm, n - 20)

    from predict.factor_engine import FactorEngine
    from predict.stat_engine import StatBucketEngine

    # 与 DualEngine 一致：5m
    factor_eng = FactorEngine(bar="5m", lookback=min(400, n), use_registry=True, neutral_threshold=0.0)
    stat_eng = StatBucketEngine(bar="5m", lookback=min(1500, n), n_bins=4, min_bin_count=20)

    calibrator = None
    if use_calibration:
        try:
            from predict.calibration import ProbabilityCalibrator

            calibrator = ProbabilityCalibrator()
        except Exception:
            calibrator = None

    ensemble = None
    ens_meta: Dict[str, Any] = {}
    try:
        from models.ensemble import EnsembleModel

        ensemble = EnsembleModel.load()
        if not ensemble.is_ready():
            ensemble = None
        else:
            ens_meta = dict(ensemble.meta or {})
    except Exception:
        ensemble = None

    weights = None
    try:
        from models.weights import WeightStore

        weights = WeightStore()
    except Exception:
        weights = None

    bias = 0.0
    if use_bias:
        try:
            from data.pred_log import compute_bias

            binfo = compute_bias(min_n=40, use_backtest_fill=False)
            if binfo.get("ok"):
                bias = float(binfo.get("bias") or 0.0)
        except Exception:
            pass

    close = work["close"].astype(float).values
    ts_col = work["ts"] if "ts" in work.columns else None

    rows: List[Dict[str, Any]] = []
    correct = 0
    total = 0
    c_stat = c_factor = c_ens = 0
    n_stat = n_factor = n_ens = 0
    c_conf = 0
    n_conf = 0

    for i in range(warm, n - 1, max(1, int(step))):
        hist = work.iloc[: i + 1]
        try:
            fp = float(factor_eng.predict(hist).prob_up)
        except Exception:
            fp = 0.5
        try:
            sp = float(stat_eng.predict(hist).prob_up)
        except Exception:
            sp = 0.5

        if calibrator is not None:
            try:
                fp = float(calibrator.apply(fp))
                sp = float(calibrator.apply(sp))
            except Exception:
                pass

        ep = None
        if ensemble is not None:
            try:
                ep, _ = ensemble.predict_proba_up(hist)
                ep = float(ep)
                if calibrator is not None and hasattr(calibrator, "apply_light"):
                    ep = float(calibrator.apply_light(ep))
                elif calibrator is not None:
                    ep = float(calibrator.apply(ep))
            except Exception:
                ep = None

        # 宏观代理（回测不拉外部 API，避免非因果）
        ret = pd.Series(close[: i + 1]).pct_change()
        mom = float(ret.iloc[-5:].sum()) if len(ret) >= 5 else 0.0
        macro_score = float(np.clip(np.tanh(mom * 40), -1, 1))

        if weights is not None:
            blended, used_w = weights.blend_probs(fp, sp, ep, macro_score)
        else:
            if ep is not None:
                used_w = {"factor": 0.35, "stat": 0.30, "ensemble": 0.25, "macro": 0.10}
                blended = 0.35 * fp + 0.30 * sp + 0.25 * ep + 0.10 * (0.5 + 0.5 * macro_score)
            else:
                used_w = {"factor": 0.45, "stat": 0.45, "ensemble": 0.0, "macro": 0.10}
                blended = 0.45 * fp + 0.45 * sp + 0.10 * (0.5 + 0.5 * macro_score)

        blended = float(np.clip(blended - bias, 0.05, 0.95))
        adj = direction_from_prob(blended)
        # 标签：下一根收盘 > 本根收盘（与 live settle 一致）
        actual_up = 1 if close[i + 1] > close[i] else 0
        pred_up = 1 if adj["direction"] == "UP" else 0
        hit = int(pred_up == actual_up)
        correct += hit
        total += 1

        d_stat = _dir_from_p(sp)
        d_factor = _dir_from_p(fp)
        hit_s = _hit(d_stat, actual_up)
        hit_f = _hit(d_factor, actual_up)
        c_stat += hit_s
        n_stat += 1
        c_factor += hit_f
        n_factor += 1
        hit_e = None
        d_ens = None
        if ep is not None:
            d_ens = _dir_from_p(ep)
            hit_e = _hit(d_ens, actual_up)
            c_ens += hit_e
            n_ens += 1

        edge = abs(float(adj["prob_up"]) - 0.5)
        if edge >= float(conf_edge):
            c_conf += hit
            n_conf += 1

        bar_ts = None
        if ts_col is not None:
            t = ts_col.iloc[i]
            try:
                bar_ts = int(pd.Timestamp(t).timestamp())
            except Exception:
                bar_ts = None

        row = {
            "i": i,
            "bar_ts": bar_ts,
            "prob_up": round(adj["prob_up"], 4),
            "direction": adj["direction"],
            "actual_up": actual_up,
            "correct": hit,
            "prob_stat": round(sp, 4),
            "prob_factor": round(fp, 4),
            "prob_ensemble": round(ep, 4) if ep is not None else None,
            "dir_stat": d_stat,
            "dir_factor": d_factor,
            "dir_ensemble": d_ens,
            "hit_stat": hit_s,
            "hit_factor": hit_f,
            "hit_ensemble": hit_e,
            "edge": round(edge, 4),
        }
        rows.append(row)

        if record_log and bar_ts is not None:
            try:
                from data.pred_log import record_prediction

                record_prediction(
                    bar_ts=bar_ts + 300,  # 预测的下一根起点
                    prob_up=adj["prob_up"],
                    direction=adj["direction"],
                    actual_up=actual_up,
                    period="5m",
                    source="backtest",
                    meta={
                        "warm": warm,
                        "n_bars": n,
                        "label": "next_close_gt_prev_close",
                        "prob_stat": round(sp, 4),
                        "prob_factor": round(fp, 4),
                        "prob_ensemble": round(ep, 4) if ep is not None else None,
                        "dir_stat": d_stat,
                        "dir_factor": d_factor,
                        "dir_ensemble": d_ens,
                        "weights": used_w,
                        "frozen_ensemble": True,
                        "use_calibration": bool(calibrator is not None),
                    },
                )
            except Exception:
                pass

    acc = correct / total if total else 0.0
    acc_stat = c_stat / n_stat if n_stat else None
    acc_factor = c_factor / n_factor if n_factor else None
    acc_ensemble = c_ens / n_ens if n_ens else None
    acc_confident = c_conf / n_conf if n_conf else None
    baseline_up = float(np.mean([r["actual_up"] for r in rows])) if rows else 0.5

    ens_holdout = (ens_meta.get("ensemble") or {}) if ens_meta else {}
    overlap_warning = bool(
        ens_meta.get("trained_at") and ensemble is not None
    )  # 提醒：若模型用近期全量训练，与尾部回测可能重叠

    return {
        "ok": True,
        "n_bars_used": n,
        "warm_bars": warm,
        "test_points": total,
        "train_ratio": float(train_ratio),
        "step": int(step),
        "conf_edge": float(conf_edge),
        "label": "close[t+1] > close[t]",
        "bar": "5m",
        "frozen_ensemble": True,
        "use_calibration": bool(calibrator is not None),
        "use_bias": bool(use_bias),
        "accuracy": float(acc),
        "acc_consensus": float(acc),
        "correct": int(correct),
        "acc_stat": float(acc_stat) if acc_stat is not None else None,
        "acc_factor": float(acc_factor) if acc_factor is not None else None,
        "acc_ensemble": float(acc_ensemble) if acc_ensemble is not None else None,
        "n_stat": int(n_stat),
        "n_factor": int(n_factor),
        "n_ensemble": int(n_ens),
        "acc_confident": float(acc_confident) if acc_confident is not None else None,
        "n_confident": int(n_conf),
        "baseline_up_rate": baseline_up,
        "bias_applied": float(bias),
        "has_ensemble": ensemble is not None,
        "ensemble_holdout": ens_holdout,
        "overlap_warning": overlap_warning,
        "sample": rows[-30:],
        "note": (
            "标签=下一根5m收盘>本根收盘；引擎5m；Ensemble/权重冻结；"
            "warm-up不计分；可选校准与实盘一致；"
            "acc_*分引擎；acc_confident仅|p-0.5|>=conf_edge；"
            "若Ensemble用含测试段数据训练则overlap_warning=true分数偏乐观"
        ),
    }
