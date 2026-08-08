"""REST API 路由。全部端点轻量：读快照 / 登记后台任务，绝不在请求里做重计算。"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from src.core import services
from src.core.jobs import JobManager
from src.core.market_loop import MarketLoop
from src.core.settings import get_settings, update_settings
from src.utils.db import connect as db_connect
from src.utils.secrets_store import (
    clear_okx_credentials,
    load_okx_credentials,
    save_okx_credentials,
)

router = APIRouter(prefix="/api")
DB_PATH = Path("okx_history/bars.db")


# ----------------------------------------------------------------- helpers
def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    return obj


def db_meta_summary() -> str:
    if not DB_PATH.exists():
        return "未检测到 bars.db"
    try:
        with db_connect(DB_PATH, timeout=5.0) as conn:
            df = pd.read_sql_query(
                "SELECT n_bars, ts_min, ts_max FROM meta WHERE symbol='BTC-USDT-SWAP' AND bar='5m'",
                conn,
            )
        if df.empty:
            return "bars.db 存在 · meta 空"
        cnt = int(df["n_bars"].iloc[0])
        a = pd.to_datetime(df["ts_min"].iloc[0], unit="s").strftime("%Y-%m-%d")
        b = pd.to_datetime(df["ts_max"].iloc[0], unit="s").strftime("%Y-%m-%d")
        return f"{cnt:,} 根 · {a} → {b}"
    except Exception as e:
        return f"读取失败: {e}"


# ------------------------------------------------------------------ health
@router.get("/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "ts": time.time(), "db": db_meta_summary()}


# ---------------------------------------------------------------- settings
class SettingsPatch(BaseModel):
    patch: Dict[str, Any]


@router.get("/settings")
def read_settings() -> Dict[str, Any]:
    return get_settings()


@router.put("/settings")
def write_settings(body: SettingsPatch) -> Dict[str, Any]:
    merged = update_settings(body.patch)
    loop = MarketLoop.instance()
    if "auto_market_loop" in body.patch:
        if merged.get("auto_market_loop"):
            loop.start()
        else:
            loop.stop()
    return merged


# ------------------------------------------------------------------ market
@router.get("/market/status")
def market_status() -> Dict[str, Any]:
    return to_jsonable(MarketLoop.instance().get_status())


@router.post("/market/sync")
def market_sync() -> Dict[str, Any]:
    loop = MarketLoop.instance()
    if loop.request_manual_sync():
        return {"status": "scheduled", "msg": "后台循环已唤醒，正在同步"}
    jm = JobManager.instance()
    job = jm.submit("sync", lambda j: loop.run_cycle(trigger="manual"), label="手动同步行情")
    return {"status": "submitted", "job_id": job.id}


@router.get("/market/candles")
def market_candles(n_hist: int = 220, n_future: int = 1) -> Dict[str, Any]:
    """图表数据：最近历史 K + 最新 AI 未来预测（模型未就绪时 future 为空）。"""
    n_hist = int(min(max(n_hist, 60), 800))
    # 固定单根预测：只画下一根预测 K 线（多步外推为单调插值，已弃用）
    n_future = 1

    loop = MarketLoop.instance()
    df_hist = loop.get_last_history_tail()
    if df_hist is None or len(df_hist) < 60:
        df_hist = _read_history_tail(n=max(n_hist, 400))
    else:
        df_hist = df_hist.tail(max(n_hist, 400))

    future = pd.DataFrame()
    model_missing = False
    if df_hist is not None and not df_hist.empty:
        registry = services.get_registry()
        model = registry.get()
        if model is None:
            cached = loop.get_last_future()
            future = cached if cached is not None else pd.DataFrame()
            model_missing = future is None or future.empty
        else:
            try:
                fp = services.get_future_predictor()
                with services.feature_build_lock():
                    future = fp.predict_future_candles(
                        df_hist, n_future_bars=n_future, model=model, auto_warmup=False
                    )
            except Exception as e:
                future = pd.DataFrame()
                model_missing = True
                return _candles_payload(df_hist, future, n_hist, model_missing, str(e))
    return _candles_payload(df_hist, future, n_hist, model_missing, "")


def _candles_payload(df_hist, future, n_hist, model_missing, err) -> Dict[str, Any]:
    hist = pd.DataFrame() if df_hist is None else df_hist.tail(n_hist)
    return to_jsonable({
        "history": _df_records(hist, ["timestamp", "open", "high", "low", "close", "volume", "cvd"]),
        "future": _df_records(future, [
            "timestamp", "open", "high", "low", "close", "upper_band", "lower_band",
            "pred_dir", "confidence", "is_bull_trap", "is_bear_trap", "trap_reason",
        ]),
        "n_total": 0 if df_hist is None else len(df_hist),
        "model_missing": bool(model_missing),
        "error": err,
    })


def _df_records(df: Optional[pd.DataFrame], cols) -> list:
    if df is None or df.empty:
        return []
    keep = [c for c in cols if c in df.columns]
    out = df[keep].copy()
    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_datetime(out["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    return out.to_dict(orient="records")


def _read_history_tail(n: int = 400) -> pd.DataFrame:
    if not DB_PATH.exists():
        return pd.DataFrame()
    try:
        with db_connect(DB_PATH, timeout=10.0) as conn:
            df = pd.read_sql_query(
                "SELECT ts, open, high, low, close, vol AS volume, cvd FROM ohlcv "
                "WHERE symbol='BTC-USDT-SWAP' AND bar='5m' ORDER BY ts DESC LIMIT ?",
                conn, params=(int(n),),
            )
        if not df.empty:
            from src.utils.time_utils import to_naive_utc
            df["timestamp"] = to_naive_utc(pd.to_datetime(df["ts"], unit="s", utc=True))
            df = df.sort_values("timestamp").reset_index(drop=True)
        return df
    except Exception:
        return pd.DataFrame()


@router.get("/market/comparison")
def market_comparison(limit: int = 12) -> Dict[str, Any]:
    try:
        df = services.get_tuner().get_recent_comparison_log(limit=min(int(limit), 50))
        return {"rows": _df_records(df, list(df.columns)) if not df.empty else []}
    except Exception as e:
        return {"rows": [], "error": str(e)}


@router.get("/market/bias")
def market_bias(window: int = 60) -> Dict[str, Any]:
    """预测偏差（残差）面板：序列 + 均值/std/命中率 + 当前纠偏量。"""
    try:
        return to_jsonable(services.get_tuner().get_bias_stats(window=min(int(window), 200)))
    except Exception as e:
        return {"rows": [], "summary": {}, "error": str(e)}


# ------------------------------------------------------------- 双引擎预测
@router.get("/market/live")
def market_live() -> Dict[str, Any]:
    """盘中实时信号：当前周期 open 锚定的动态方向/概率/强度（前端每 10s 轮询）。

    最后一根 K 线允许未完结；LGBM 在含未完结 bar 的特征行上推理，
    预期准确率口径仍以收盘后结算为准。
    """
    try:
        from src.pipeline.live_signal import compute_live_signal
        loop = MarketLoop.instance()
        df_hist = loop.get_last_history_tail()
        if df_hist is None or len(df_hist) < 60:
            df_hist = _read_history_tail(400)
        return to_jsonable(compute_live_signal(df_hist))
    except Exception as e:
        return {"ok": False, "note": str(e)[:120]}


_ENGINES_CACHE: Dict[str, Any] = {"bar_ts": None, "payload": None}


@router.get("/market/engines")
def market_engines() -> Dict[str, Any]:
    """双引擎卡片：LGBM offset 因子模型 + 统计引擎（current_return_z 分桶）。
    各自输出方向/涨跌概率/信号强度(历史分位)/预期准确率(样本外真实统计)。
    融合权重 = 各自样本外方向准确率相对 50% 的边际。10 秒内同 bar 复用缓存。"""
    from src.config import get_config
    cfg = get_config()
    if not (cfg.get_section("engines") or {}).get("dual_enabled", True):
        return {"enabled": False}
    if not get_settings().get("show_dual_engines", True):
        return {"enabled": False}

    loop = MarketLoop.instance()
    df_hist = loop.get_last_history_tail()
    if df_hist is None or df_hist.empty:
        df_hist = _read_history_tail(n=400)
    if df_hist is None or len(df_hist) < 60:
        return {"enabled": True, "engines": [], "combined": None, "note": "数据不足"}

    bar_ts = str(df_hist["timestamp"].iloc[-1])
    if _ENGINES_CACHE["bar_ts"] == bar_ts and _ENGINES_CACHE["payload"] is not None:
        return _ENGINES_CACHE["payload"]

    engines_out = []
    w_offset = w_stat = 0.0
    p_offset = p_stat = None

    # Engine A：offset 因子模型（需要特征工程，与主模型同一 pipeline）
    try:
        from src.models.offset_engine import OffsetFactorEngine
        oe, meta = OffsetFactorEngine.load_cached(cfg)
        if oe is not None and oe.model is not None:
            pipe = services.get_future_predictor().feature_pipeline
            with services.feature_build_lock():
                df_feats = pipe.build_dataset(df_hist.tail(400).copy(), drop_target_nan=False)
            if df_feats is not None and not df_feats.empty:
                pred = oe.predict_one(df_feats)
                if pred:
                    p_offset = pred["prob_up"]
                    oos = dict(oe.oos_ or {})
                    acc = oos.get("acc")
                    w_offset = max(float(acc) - 0.5, 0.0) if acc is not None else 0.0
                    engines_out.append(_engine_card(
                        "offset", "LGBM offset 因子模型", "因子引擎", pred, oos))
    except Exception as e:
        engines_out.append({"key": "offset", "error": str(e)[:120]})

    # Engine B：统计引擎（close 序列即可，无需特征工程）
    try:
        from src.models.stat_engine import StatBucketEngine
        se = StatBucketEngine.load_cached(config=cfg)
        if se is not None:
            pred = se.predict_one(df_hist.tail(max(se.z_window * 2, 320)))
            if pred:
                p_stat = pred["prob_up"]
                oos = dict(se.oos_ or {})
                acc = oos.get("acc")
                w_stat = max(float(acc) - 0.5, 0.0) if acc is not None else 0.0
                engines_out.append(_engine_card(
                    "stat", "统计引擎", f"{se.factor_name} 分桶概率模型", pred, oos))
    except Exception as e:
        engines_out.append({"key": "stat", "error": str(e)[:120]})

    combined = None
    probs = [(w_offset, p_offset), (w_stat, p_stat)]
    avail = [(w, p) for w, p in probs if p is not None]
    if avail:
        wsum = sum(w for w, _ in avail)
        if wsum <= 1e-9:
            weights = [1.0 / len(avail)] * len(avail)
        else:
            weights = [w / wsum for w, _ in avail]
        p_up = sum(w * p for w, (_, p) in zip(weights, avail))
        combined = {
            "direction": "UP" if p_up >= 0.5 else "DOWN",
            "direction_zh": "上涨" if p_up >= 0.5 else "下跌",
            "prob_up_pct": round(p_up * 100, 2),
            "prob_down_pct": round((1 - p_up) * 100, 2),
            "weights": {"offset": round(weights[0], 3) if p_offset is not None else 0.0,
                        "stat": round(weights[-1], 3) if p_stat is not None else 0.0},
        }

    payload = to_jsonable({
        "enabled": True,
        "engines": engines_out,
        "combined": combined,
        "bar_ts": bar_ts,
        "note": "预期准确率为各自测试集样本外真实统计，非收益保证",
    })
    _ENGINES_CACHE["bar_ts"] = bar_ts
    _ENGINES_CACHE["payload"] = payload
    return payload


def _engine_card(key: str, name: str, tag: str, pred: Dict[str, Any], oos: Dict[str, Any]) -> Dict[str, Any]:
    direction = "UP" if float(pred.get("prob_up", 0.5)) >= 0.5 else "DOWN"
    return {
        "key": key,
        "name": name,
        "tag": tag,
        "direction": direction,
        "direction_zh": "上涨" if direction == "UP" else "下跌",
        "prob_up_pct": round(float(pred.get("prob_up", 0.5)) * 100, 2),
        "prob_down_pct": round(float(pred.get("prob_down", 0.5)) * 100, 2),
        "strength_pct": round(float(pred.get("strength_pct", 0.0)), 2),
        "acc_pct": round(float(oos.get("acc")) * 100, 2) if oos.get("acc") is not None else None,
        "n_samples": oos.get("n"),
        "n_hits": oos.get("hits"),
        "horizon_bars": oos.get("horizon_bars"),
    }


# ------------------------------------------------------------------ sentiment
@router.get("/market/sentiment")
def market_sentiment() -> Dict[str, Any]:
    """情绪快照：最新 F&G + 新闻情绪 + 近端序列（供主盘提示与观察面板）。"""
    try:
        df = services.get_sentiment().load_series(limit=90)
        if df is None or df.empty:
            return {"rows": [], "latest": None}
        last = df.iloc[-1]
        fng = last.get("fng")
        fng_class = last.get("fng_class")
        latest = {
            "ts": int(last["ts"]),
            "time": pd.to_datetime(int(last["ts"]), unit="s").strftime("%Y-%m-%d %H:%M"),
            "fng": None if pd.isna(fng) else float(fng),
            "fng_class": "" if (fng_class is None or (isinstance(fng_class, float) and pd.isna(fng_class))) else str(fng_class),
            "news_score": None if pd.isna(last.get("news_score")) else float(last.get("news_score")),
            "news_n": int(last.get("news_n") or 0),
        }
        out = df.tail(60).copy()
        out["time"] = pd.to_datetime(out["ts"], unit="s").dt.strftime("%m-%d %H:%M")
        return to_jsonable({"rows": out[["time", "fng", "news_score"]].to_dict(orient="records"),
                            "latest": latest})
    except Exception as e:
        return {"rows": [], "latest": None, "error": str(e)}


# --------------------------------------------------------------------- jobs
class JobCreate(BaseModel):
    kind: str
    params: Dict[str, Any] = {}


@router.get("/jobs")
def jobs_list() -> Dict[str, Any]:
    return {"jobs": JobManager.instance().list_jobs(limit=20)}


@router.get("/jobs/{job_id}")
def job_status(job_id: str) -> Dict[str, Any]:
    job = JobManager.instance().get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return to_jsonable(job.to_dict())


@router.post("/jobs/{job_id}/cancel")
def job_cancel(job_id: str) -> Dict[str, Any]:
    ok = JobManager.instance().cancel(job_id)
    return {"cancelled": ok}


@router.post("/jobs")
def jobs_create(body: JobCreate) -> Dict[str, Any]:
    kind = str(body.kind)
    params = body.params or {}
    jm = JobManager.instance()

    if kind == "train":
        job = jm.submit("train", lambda j: _run_train(j, params), label="本地训练+验证")
    elif kind == "retrain":
        job = jm.submit("retrain", lambda j: _run_retrain(j), label="在线迭代（重训 live 模型）")
    elif kind == "compose1m":
        job = jm.submit("compose1m", lambda j: _run_compose_1m(j, params), label="1m→5m 合成近端 K 线")
    elif kind == "backtest":
        job = jm.submit("backtest", lambda j: _run_backtest(j, params), label="训练+扣费回测")
    elif kind == "backfill":
        job = jm.submit("backfill", lambda j: _run_backfill(j), label="历史回填至 2019")
    elif kind == "funding":
        job = jm.submit("funding", lambda j: _run_funding(j), label="同步资金费率")
    elif kind == "smoke":
        job = jm.submit("smoke", lambda j: _run_smoke(j), label="OKX 接口自检")
    elif kind == "factor_mine":
        job = jm.submit("factor_mine", lambda j: _run_factor_mine(j), label="自动因子挖掘（RankIC 评估入库）")
    else:
        raise HTTPException(status_code=400, detail=f"unknown job kind: {kind}")
    return {"job_id": job.id, "state": job.state}


# ------------------------------------------------------------- job workers
def _cancelled(job) -> bool:
    return job.cancel_event.is_set()


def _run_train(job, params: Dict[str, Any]) -> Dict[str, Any]:
    from src.config import get_config
    from src.pipeline.evaluator import TrainValidateEvaluator

    jm = JobManager.instance()
    jm.update_progress(job.id, phase="data", msg="加载数据…")

    model_type = str(params.get("model", "ensemble"))
    max_bars = int(params.get("max_bars") or 0) or None
    trials = int(params.get("trials") or 8)
    tune = bool(params.get("tune", True))

    file_path = None
    if str(params.get("source", "db")) == "synth":
        from src.data.sample_generator import generate_synthetic_btc_data
        file_path = "data/raw/BTC-USDT-SWAP_5m.csv"
        generate_synthetic_btc_data(
            timeframe="5m", n_periods=int(max_bars or 6000), output_path=file_path
        )

    jm.update_progress(
        job.id, phase="train",
        msg=f"训练中 model={model_type} tune={tune} trials={trials}（Purged-CV Optuna）…",
    )
    ev = TrainValidateEvaluator(get_config())
    report = ev.run(
        file_path=file_path,
        model_type=model_type,
        max_bars=max_bars,
        tune=tune,
        n_trials=trials,
    )
    if _cancelled(job):
        return {"status": "cancelled"}
    return _slim_report(report)


def _slim_report(report: Dict[str, Any]) -> Dict[str, Any]:
    keep = ["model_type", "tune", "n_trials", "tuned_params", "n_bars",
            "n_train", "n_val", "n_test", "time_range", "model_path",
            "metrics_train", "metrics_val", "metrics_test", "engines"]
    out = {k: report.get(k) for k in keep if k in report}
    for split in ("train", "val", "test"):
        m = out.get(f"metrics_{split}")
        if isinstance(m, dict):
            m.pop("classification_report", None)
    return to_jsonable(out)


def _run_backtest(job, params: Dict[str, Any]) -> Dict[str, Any]:
    import numpy as np
    from src.config import get_config
    from src.pipeline.runner import PipelineRunner

    jm = JobManager.instance()
    jm.update_progress(job.id, phase="data", msg="加载数据…")

    model_type = str(params.get("model", "lightgbm"))
    max_bars = int(params.get("max_bars") or 0) or None
    compound = bool(params.get("compound", False))
    min_conf = float(params.get("min_conf", 0.55))

    file_path = None
    if bool(params.get("synth", False)):
        from src.data.sample_generator import generate_synthetic_btc_data
        file_path = "data/raw/BTC-USDT-SWAP_5m.csv"
        generate_synthetic_btc_data(
            timeframe="5m", n_periods=int(max_bars or 6000), output_path=file_path
        )

    cfg = get_config()
    # 不再改动 training 配置段（此前会在同一进程内污染后续训练任务的调参开关）
    cfg.update("backtest", "compound", compound)
    cfg.update("backtest", "min_confidence", min_conf)

    runner = PipelineRunner(cfg)
    jm.update_progress(job.id, phase="train", msg=f"训练 {model_type} 并回测…")
    if max_bars and not bool(params.get("synth", False)):
        res = _run_bt_with_max_bars(runner, model_type, max_bars)
    else:
        res = runner.run_all(file_path=file_path, model_type=model_type)
    runner.dataset_splits = {}
    runner.model = None
    return _slim_backtest(res)


def _run_bt_with_max_bars(runner, model_type: str, max_bars: int):
    from src.data.loader import DataLoader
    from src.features.pipeline import FeaturePipeline

    loader = DataLoader(runner.config)
    df = loader.load_main_timeframe()
    if df is not None and len(df) > max_bars:
        df = df.iloc[-max_bars:].reset_index(drop=True)
    pipe = FeaturePipeline(runner.config)
    feats = pipe.build_dataset(df)
    del df
    runner.dataset_splits = pipe.split_and_scale(feats)
    del feats
    runner.feature_pipeline = pipe
    runner.train_model(model_type)
    bt = runner.evaluate_and_backtest()
    runner.dataset_splits = {}
    return {"splits": None, "model": runner.model, "backtest": bt}


def _slim_backtest(res: Dict[str, Any]) -> Dict[str, Any]:
    bt = (res or {}).get("backtest") or {}
    metrics = bt.get("metrics") or {}
    equity = bt.get("equity_df")
    trades = bt.get("trades_df")

    equity_rows = []
    if isinstance(equity, pd.DataFrame) and not equity.empty:
        keep = [c for c in ("timestamp", "equity", "close") if c in equity.columns]
        eq = equity[keep]
        step = max(1, len(eq) // 800)
        eq = eq.iloc[::step]
        equity_rows = _df_records(eq, keep)

    trades_rows = []
    if isinstance(trades, pd.DataFrame) and not trades.empty:
        trades_rows = _df_records(trades.tail(80), list(trades.columns))

    imp_rows = []
    model = (res or {}).get("model")
    if model is not None:
        try:
            imp = model.get_feature_importance()
            if imp is not None and not imp.empty:
                imp_rows = _df_records(imp.head(16), ["feature", "importance"])
        except Exception:
            pass

    return to_jsonable({
        "metrics": metrics,
        "initial_capital": bt.get("initial_capital"),
        "final_capital": bt.get("final_capital"),
        "equity": equity_rows,
        "trades": trades_rows,
        "feature_importance": imp_rows,
    })


def _run_retrain(job) -> Dict[str, Any]:
    """手动迭代：用本地最近 6000 根 K 线重训 live 集成模型并原子替换。
    与其它训练任务共用 COMPUTE_LOCK，避免并发训练。"""
    jm = JobManager.instance()
    jm.update_progress(job.id, phase="data", msg="读取最近行情…")
    fetcher = services.get_fetcher()
    df = fetcher.update_and_merge_to_local(tail_limit=6000)
    if df is None or len(df) < 400:
        return {"status": "error", "msg": f"可用 K 线不足（{0 if df is None else len(df)} 根），请先回填数据"}
    jm.update_progress(job.id, phase="train", msg="重训集成模型（含权重优化）…")
    tuner = services.get_tuner()
    res = tuner.fine_tune_model(df)
    if job.cancel_event.is_set():
        return {"status": "cancelled"}
    st = services.get_registry().status()
    res = dict(res or {})
    res["weights"] = st.get("weights", [])
    jm.update_progress(job.id, phase="done", msg="模型已热替换")
    return to_jsonable(res)


def _run_compose_1m(job, params: Dict[str, Any]) -> Dict[str, Any]:
    pages = int(params.get("pages") or 4)
    jm = JobManager.instance()
    jm.update_progress(job.id, phase="fetch", msg=f"拉取 1m K 线（{pages} 页）…")
    res = services.get_fetcher().compose_5m_from_1m(pages=pages)
    return to_jsonable(res)


def _run_backfill(job) -> Dict[str, Any]:
    jm = JobManager.instance()
    fetcher = services.get_fetcher()

    def on_progress(info: Dict[str, Any]):
        if job.cancel_event.is_set():
            return
        jm.update_progress(
            job.id,
            page=int(info.get("page", 0)),
            total_inserted=int(info.get("total_inserted", 0)),
            oldest=str(info.get("oldest_iso", "")),
            pages_per_sec=round(float(info.get("pages_per_sec", 0)), 2),
            eta_min=round(float(info.get("eta_min", 0)), 1),
            msg=str(info.get("message", "")),
        )

    n = fetcher.ensure_history(
        rate_limit_s=0.03,
        progress_callback=on_progress,
        cancel_event=job.cancel_event,
    )
    if job.cancel_event.is_set():
        return {"status": "cancelled", "inserted": int(n or 0)}
    return {"status": "ok", "inserted": int(n or 0)}


def _run_funding(job) -> Dict[str, Any]:
    fetcher = services.get_fetcher()
    return fetcher.ensure_and_sync_funding(max_pages=30)


def _run_factor_mine(job) -> Dict[str, Any]:
    from src.features.factor_miner import FactorMiner

    jm = JobManager.instance()
    jm.update_progress(job.id, phase="mine", msg="加载历史并生成候选因子…")
    miner = FactorMiner()

    def _pg(done: int, total: int) -> None:
        if done % 10 == 0 or done == total:
            jm.update_progress(job.id, phase="mine", msg=f"RankIC 评估 {done}/{total}")
        if _cancelled(job):
            raise RuntimeError("cancelled")

    res = miner.mine(progress=_pg)
    jm.update_progress(job.id, phase="done", msg="挖掘完成")
    return res


def _run_smoke(job) -> Dict[str, Any]:
    import requests as _rq
    from datetime import datetime, timezone

    headers = {"User-Agent": "btc-predict-ui/1.0"}
    base = "https://www.okx.com"
    checks = []

    def check(name, path, params):
        try:
            r = _rq.get(f"{base}{path}", params=params, headers=headers, timeout=8)
            j = r.json()
            ok = r.status_code == 200 and j.get("code") == "0"
            n = len(j.get("data") or [])
            checks.append({"接口": name, "结果": "PASS" if ok else "FAIL", "详情": f"HTTP {r.status_code} n={n}"})
        except Exception as e:
            checks.append({"接口": name, "结果": "FAIL", "详情": str(e)[:160]})

    check("candles", "/api/v5/market/candles", {"instId": "BTC-USDT-SWAP", "bar": "5m", "limit": "5"})
    check("history-candles", "/api/v5/market/history-candles", {"instId": "BTC-USDT-SWAP", "bar": "5m", "limit": "5"})
    check("instruments", "/api/v5/public/instruments", {"instType": "SWAP", "instId": "BTC-USDT-SWAP"})
    after = int(datetime(2020, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
    check("history@2020", "/api/v5/market/history-candles",
          {"instId": "BTC-USDT-SWAP", "bar": "5m", "limit": "3", "after": str(after)})
    check("funding-rate-history", "/api/v5/public/funding-rate-history",
          {"instId": "BTC-USDT-SWAP", "limit": "5"})
    passed = sum(1 for c in checks if c["结果"] == "PASS")
    return {"checks": checks, "passed": passed, "total": len(checks)}


# --------------------------------------------------------------------- data
@router.get("/data/table")
def data_table(name: str = "ohlcv", limit: int = 40) -> Dict[str, Any]:
    limit = min(max(int(limit), 1), 200)
    if not DB_PATH.exists():
        return {"rows": [], "error": "bars.db 不存在"}
    name = str(name)
    try:
        with db_connect(DB_PATH, timeout=8.0) as conn:
            if name == "meta":
                df = pd.read_sql_query("SELECT * FROM meta", conn)
            elif name == "ohlcv":
                df = pd.read_sql_query(
                    "SELECT ts, open, high, low, close, vol FROM ohlcv WHERE symbol='BTC-USDT-SWAP' AND bar='5m' ORDER BY ts DESC LIMIT ?",
                    conn, params=(limit,),
                )
            elif name == "prediction_history":
                df = pd.read_sql_query("SELECT * FROM prediction_history ORDER BY target_ts DESC LIMIT ?", conn, params=(limit,))
            elif name == "reconciliation":
                df = services.get_tuner().get_recent_reconciliation(limit=min(int(limit), 200))
            elif name == "derivatives":
                df = pd.read_sql_query(
                    "SELECT * FROM derivatives ORDER BY ts DESC LIMIT ?", conn, params=(limit,))
            elif name == "sentiment":
                df = pd.read_sql_query(
                    "SELECT * FROM sentiment ORDER BY ts DESC LIMIT ?", conn, params=(limit,))
            elif name == "paper_trading_orders":
                df = pd.read_sql_query("SELECT * FROM paper_trading_orders ORDER BY ts_created DESC LIMIT ?", conn, params=(limit,))
            elif name == "chainlink_prices":
                df = pd.read_sql_query("SELECT ts, price FROM chainlink_prices ORDER BY ts DESC LIMIT ?", conn, params=(limit,))
            elif name == "funding":
                df = pd.read_sql_query("SELECT * FROM funding ORDER BY ts DESC LIMIT ?", conn, params=(limit,))
            elif name == "factor_library":
                from src.features.factor_miner import DDL as _FL_DDL
                conn.execute(_FL_DDL)
                df = pd.read_sql_query(
                    "SELECT * FROM factor_library ORDER BY abs(ic_oos) DESC LIMIT ?", conn, params=(limit,))
            else:
                raise HTTPException(status_code=400, detail="unknown table")
        return {"rows": _df_records(df, list(df.columns))}
    except HTTPException:
        raise
    except Exception as e:
        return {"rows": [], "error": str(e)}


# -------------------------------------------------------------------- trade
class Credentials(BaseModel):
    api_key: str = ""
    secret_key: str = ""
    passphrase: str = ""


@router.get("/trade/status")
def trade_status() -> Dict[str, Any]:
    creds = load_okx_credentials()
    settings = get_settings()
    return {
        "configured": bool(creds.get("api_key") and creds.get("secret_key")),
        "autonomous_trade": bool(settings.get("autonomous_trade", False)),
    }


@router.post("/trade/credentials")
def trade_credentials(body: Credentials) -> Dict[str, Any]:
    path = save_okx_credentials(body.api_key, body.secret_key, body.passphrase)
    trader = services.get_trader()
    trader.update_credentials(body.api_key, body.secret_key, body.passphrase)
    return {"status": "ok", "path": str(path)}


@router.delete("/trade/credentials")
def trade_credentials_clear() -> Dict[str, Any]:
    clear_okx_credentials()
    trader = services.get_trader()
    trader.update_credentials("", "", "")
    return {"status": "cleared"}


@router.post("/trade/balance")
def trade_balance() -> Dict[str, Any]:
    return services.get_trader().test_connection_and_balance()


class TestOrder(BaseModel):
    side: str = "UP"


@router.post("/trade/test-order")
def trade_test_order(body: TestOrder) -> Dict[str, Any]:
    trader = services.get_trader()
    status = MarketLoop.instance().get_status()
    last_close = float(status.get("last_close") or 65000.0)
    res = trader.execute_autonomous_step(
        pred_dir=body.side if body.side in ("UP", "DOWN") else "UP",
        last_close=last_close,
        avail_usdt=None,  # 读 config paper_trading.avail_usdt
        realized_vol=0.002,
        confidence=60.0,
        expected_move=0.0012,
        skip_cost_check=True,
        skip_signal_filters=True,
    )
    return to_jsonable(res)


@router.get("/trade/guard")
def trade_guard() -> Dict[str, Any]:
    """风控护栏状态：停机标记、估算当日 PnL/权益/回撤、震荡市判定。"""
    try:
        return to_jsonable(services.get_trader().guard_status())
    except Exception as e:
        return {"halted": False, "error": str(e)}


@router.post("/trade/reset-halt")
def trade_reset_halt() -> Dict[str, Any]:
    return to_jsonable(services.get_trader().reset_halt())


@router.get("/trade/orders")
def trade_orders(limit: int = 30) -> Dict[str, Any]:
    try:
        df = services.get_trader().get_order_audit_logs(limit=min(int(limit), 100))
        return {"rows": _df_records(df, list(df.columns)) if not df.empty else []}
    except Exception as e:
        return {"rows": [], "error": str(e)}


@router.get("/market/audit-csv")
def market_audit_csv():
    from fastapi.responses import PlainTextResponse
    path = services.get_tuner().export_audit_trail_to_csv()
    if path.exists():
        return PlainTextResponse(path.read_text(encoding="utf-8-sig"), media_type="text/csv")
    raise HTTPException(status_code=404, detail="no audit csv yet")
