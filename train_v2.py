"""时序切分训练单模型 LightGBM，保存 models_saved/lightgbm_v2.joblib。"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.data.loader import DataLoader
from src.features.pipeline import FeaturePipeline
from src.models.lightgbm_model import LightGBMClassifier
from src.utils.logger import get_logger

log = get_logger("train")


def main():
    df = DataLoader().load()
    if df is None or len(df) < 500:
        log.error("数据不足，请先同步行情")
        return
    feat = FeaturePipeline().build(df, with_target=True).dropna(subset=["target"])
    n = len(feat)
    i_train = int(n * 0.7)
    i_val = int(n * 0.85)
    train, val = feat.iloc[:i_train], feat.iloc[i_train:i_val]
    y_tr, y_va = train["target"].astype(int), val["target"].astype(int)
    model = LightGBMClassifier()
    model.fit(train, y_tr, val, y_va)
    out = Path("models_saved/lightgbm_v2.joblib")
    model.save(out)
    p = model.predict_proba(val)
    pred = model.classes_[np.argmax(p, axis=1)]
    acc = float((pred == y_va.values).mean())
    log.info("saved %s | val_acc=%.3f | n_train=%d n_val=%d", out, acc, len(train), len(val))


if __name__ == "__main__":
    main()
