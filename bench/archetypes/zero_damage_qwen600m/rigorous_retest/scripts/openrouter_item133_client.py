#!/usr/bin/env python3
"""Thread-safe OpenRouter client for Item 133 story/outline generation (Deviation 4 & Author Choice C/D).

Pinned Writer Specification (2026-11-30):
  - Model: `deepseek/deepseek-v4.1-flash-1017`
  - Provider: `deepinfra/fp8` (`allow_fallbacks: false`, provider-stated precision `fp8`)
  - Reasoning: OFF (`reasoning: {"enabled": false}`)
  - Key: read strictly from `~/.config/openrouter_key`; NEVER printed or written to repo, logs, or reports.
  - Hard spending cap: `$12.00` USD cumulative across writer + any hosted verifier, persisted atomically
    in `$SYSTEMONE_ROOT/item133_probe_v1_data/openrouter_spend_ledger.json`. Stops immediately if reached.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

WRITER_MODEL = "deepseek/deepseek-v4.1-flash-1017"
WRITER_PROVIDER = "deepinfra/fp8"
WRITER_PRECISION = "fp8"
PRICE_IN_PER_M = 0.0980
PRICE_OUT_PER_M = 0.2940
DEFAULT_SPEND_CAP_USD = 12.00

REPO_ROOT = Path(__file__).resolve().parents[5]
SYSTEMONE_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(REPO_ROOT.parent)))
LEDGER_PATH = SYSTEMONE_ROOT / "item133_probe_v1_data" / "openrouter_spend_ledger.json"

_LOCK = threading.Lock()
_CACHED_KEY: Optional[str] = None


class SpendCapReachedError(RuntimeError):
    """Raised immediately when cumulative OpenRouter spend reaches or exceeds the cap."""


def _load_key() -> str:
    global _CACHED_KEY
    if _CACHED_KEY is None:
        kp = Path.home() / ".config" / "openrouter_key"
        assert kp.exists(), "Missing ~/.config/openrouter_key"
        _CACHED_KEY = kp.read_text(encoding="utf-8").strip()
        assert _CACHED_KEY, "Empty ~/.config/openrouter_key"
    return _CACHED_KEY


def _read_ledger_unlocked(ledger_path: Path = LEDGER_PATH) -> Dict[str, Any]:
    if ledger_path.exists():
        try:
            return json.loads(ledger_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "cap_usd": DEFAULT_SPEND_CAP_USD,
        "total_cost_usd": 0.0,
        "total_calls": 0,
        "total_prompt_tokens": 0,
        "total_completion_tokens": 0,
        "total_reasoning_tokens": 0,
        "by_tag": {},
    }


def _write_ledger_unlocked(data: Dict[str, Any], ledger_path: Path = LEDGER_PATH) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ledger_path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, ledger_path)


def get_spend_summary(ledger_path: Path = LEDGER_PATH) -> Dict[str, Any]:
    with _LOCK:
        return dict(_read_ledger_unlocked(ledger_path))


def openrouter_chat(
    sys_p: str,
    usr_p: str,
    temp: float = 0.78,
    seed: int = 1,
    max_tokens: int = 520,
    tag: str = "item133_writer",
    cap_usd: float = DEFAULT_SPEND_CAP_USD,
    ledger_path: Path = LEDGER_PATH,
) -> str:
    """Call pinned DeepSeek V4.1 Flash (deepinfra/fp8, reasoning OFF) with hard cumulative spend cap."""
    with _LOCK:
        led = _read_ledger_unlocked(ledger_path)
        if float(led.get("total_cost_usd", 0.0)) >= float(cap_usd):
            raise SpendCapReachedError(
                f"OpenRouter spending cap reached: ${led['total_cost_usd']:.6f} >= ${cap_usd:.2f}"
            )

    key = _load_key()
    payload = {
        "model": WRITER_MODEL,
        "messages": [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": usr_p},
        ],
        "temperature": float(temp),
        "top_p": 0.92,
        "max_tokens": int(max_tokens),
        "seed": int(seed),
        "reasoning": {"enabled": False},
        "provider": {"order": [WRITER_PROVIDER], "allow_fallbacks": False},
    }
    body = json.dumps(payload).encode("utf-8")

    last_err: Optional[Exception] = None
    data: Optional[Dict[str, Any]] = None
    for att in range(6):
        try:
            req = urllib.request.Request(
                "https://openrouter.ai/api/v1/chat/completions",
                data=body,
                headers={
                    "Authorization": f"Bearer {key}",
                    "Content-Type": "application/json",
                },
            )
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code in (400, 401, 402, 403):
                raise RuntimeError(f"OpenRouter fatal HTTP {e.code}") from None
            time.sleep(min(20.0, 1.5 * (2 ** att)))
        except Exception as e:
            last_err = e
            time.sleep(min(20.0, 1.5 * (2 ** att)))

    if data is None:
        raise RuntimeError(f"OpenRouter call failed after 6 attempts: {type(last_err).__name__}")

    u = data.get("usage") or {}
    p_tok = int(u.get("prompt_tokens", 0) or 0)
    c_tok = int(u.get("completion_tokens", 0) or 0)
    r_tok = int((u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0)
    cost = float(u.get("cost", 0.0) or 0.0)
    if cost <= 0.0:
        cost = (p_tok * PRICE_IN_PER_M + c_tok * PRICE_OUT_PER_M) / 1e6

    with _LOCK:
        led = _read_ledger_unlocked(ledger_path)
        led["cap_usd"] = float(cap_usd)
        led["total_cost_usd"] = round(float(led.get("total_cost_usd", 0.0)) + cost, 8)
        led["total_calls"] = int(led.get("total_calls", 0)) + 1
        led["total_prompt_tokens"] = int(led.get("total_prompt_tokens", 0)) + p_tok
        led["total_completion_tokens"] = int(led.get("total_completion_tokens", 0)) + c_tok
        led["total_reasoning_tokens"] = int(led.get("total_reasoning_tokens", 0)) + r_tok
        bt = led.setdefault("by_tag", {}).setdefault(tag, {"calls": 0, "cost_usd": 0.0, "in_tok": 0, "out_tok": 0})
        bt["calls"] = int(bt["calls"]) + 1
        bt["cost_usd"] = round(float(bt["cost_usd"]) + cost, 8)
        bt["in_tok"] = int(bt["in_tok"]) + p_tok
        bt["out_tok"] = int(bt["out_tok"]) + c_tok
        _write_ledger_unlocked(led, ledger_path)

    txt = (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
    txt = re.sub(r"<think>.*?(?:</think>|$)", "", txt, flags=re.S)
    txt = re.sub(r"^.*?</think>", "", txt, flags=re.S).strip()
    txt = re.sub(r"^```[a-zA-Z0-9_-]*\s*|\s*```$", "", txt).strip()
    return " ".join(l.strip() for l in txt.splitlines() if l.strip())
