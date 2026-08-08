"""本地模型注册：列表 / 选中 / 元数据。"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

MODELS_DIR = Path("models_saved")
ACTIVE_FILE = MODELS_DIR / "active.json"
META_SUFFIX = ".meta.json"


def _ensure_dir() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)


def list_models() -> List[Dict[str, Any]]:
    _ensure_dir()
    active = get_active_model()
    items: List[Dict[str, Any]] = []
    for p in sorted(MODELS_DIR.glob("*.joblib"), key=lambda x: x.stat().st_mtime, reverse=True):
        meta_path = Path(str(p) + ".meta.json")
        meta: Dict[str, Any] = {}
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        st = p.stat()
        items.append(
            {
                "name": p.stem,
                "path": str(p),
                "size_kb": round(st.st_size / 1024, 1),
                "mtime": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                "active": p.stem == active or str(p) == active,
                "metrics": meta.get("metrics", {}),
                "params": meta.get("params", {}),
                "note": meta.get("note", ""),
            }
        )
    return items


def get_active_model() -> Optional[str]:
    _ensure_dir()
    if not ACTIVE_FILE.exists():
        default = MODELS_DIR / "lightgbm_v2.joblib"
        if default.exists():
            return "lightgbm_v2"
        models = list(MODELS_DIR.glob("*.joblib"))
        return models[0].stem if models else None
    try:
        data = json.loads(ACTIVE_FILE.read_text(encoding="utf-8"))
        return data.get("name") or data.get("path")
    except Exception:
        return None


def set_active_model(name: str) -> Dict[str, Any]:
    _ensure_dir()
    path = MODELS_DIR / f"{name}.joblib"
    if not path.exists():
        path = Path(name)
        if not path.exists():
            path = MODELS_DIR / name
        if not path.exists():
            raise FileNotFoundError(f"模型不存在: {name}")
        name = path.stem
    ACTIVE_FILE.write_text(
        json.dumps({"name": name, "path": str(MODELS_DIR / f"{name}.joblib"), "set_at": datetime.now(timezone.utc).isoformat()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {"ok": True, "name": name, "path": str(MODELS_DIR / f"{name}.joblib")}


def resolve_model_path(name: Optional[str] = None) -> Optional[Path]:
    _ensure_dir()
    if name:
        p = MODELS_DIR / f"{name}.joblib"
        if p.exists():
            return p
        p2 = Path(name)
        if p2.exists():
            return p2
        return None
    active = get_active_model()
    if not active:
        return None
    p = MODELS_DIR / f"{active}.joblib"
    return p if p.exists() else None


def save_meta(name: str, metrics: Dict[str, Any], params: Dict[str, Any], note: str = "") -> None:
    _ensure_dir()
    path = MODELS_DIR / f"{name}.joblib.meta.json"
    path.write_text(
        json.dumps(
            {
                "name": name,
                "metrics": metrics,
                "params": params,
                "note": note,
                "saved_at": datetime.now(timezone.utc).isoformat(),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def delete_model(name: str) -> bool:
    p = MODELS_DIR / f"{name}.joblib"
    meta = MODELS_DIR / f"{name}.joblib.meta.json"
    ok = False
    if p.exists():
        p.unlink()
        ok = True
    if meta.exists():
        meta.unlink()
    active = get_active_model()
    if active == name and ACTIVE_FILE.exists():
        ACTIVE_FILE.unlink()
    return ok
