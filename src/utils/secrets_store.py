"""本地密钥持久化（不进 git）。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

SECRETS_DIR = Path(".secrets")
OKX_PATH = SECRETS_DIR / "okx_paper.json"


def load_okx_credentials() -> Dict[str, str]:
    if not OKX_PATH.exists():
        return {"api_key": "", "secret_key": "", "passphrase": ""}
    try:
        data = json.loads(OKX_PATH.read_text(encoding="utf-8"))
        return {
            "api_key": str(data.get("api_key") or ""),
            "secret_key": str(data.get("secret_key") or ""),
            "passphrase": str(data.get("passphrase") or ""),
        }
    except Exception:
        return {"api_key": "", "secret_key": "", "passphrase": ""}


def save_okx_credentials(api_key: str, secret_key: str, passphrase: str) -> Path:
    SECRETS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "api_key": (api_key or "").strip(),
        "secret_key": (secret_key or "").strip(),
        "passphrase": (passphrase or "").strip(),
    }
    OKX_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        OKX_PATH.chmod(0o600)
    except Exception:
        pass
    return OKX_PATH


def clear_okx_credentials() -> None:
    if OKX_PATH.exists():
        OKX_PATH.unlink()
