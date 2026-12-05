r"""Shared Item 84f + Item 85 Native-Format BOS Gate Helper.

Amended rule (Referee Note Item 85):
  - Determine whether the model's NATIVE input format begins with BOS:
      native_format_begins_with_bos = (default encode("Sample sentence.") starts with bos_token_id)
                                      OR (apply_chat_template([{"role":"user","content":"x"}], tokenize=False)
                                          starts with bos_token)
  - Models whose tokenizer defines a BOS id equal to EOS with add_bos_token=False and a role-header
    chat template (e.g., phi4_mini, olmo3_7b) are logged as `native_bos_status = "native: none"`.
  - Models whose tokenizer defines no BOS id (e.g., qwen38_27b, qwen35_9b, inkling2_mini, qwen3_06b)
    are logged as `native_bos_status = "native: none"`.
  - Models whose native format begins with BOS (e.g., gemma4_31b, gemma4_e4b, llama31_8b, mistral7b)
    are logged as `native_bos_status = "native: bos"`.
  - The 84f gate FAILS ONLY when `native_format_begins_with_bos` is True AND
    `n_texts_began_with_bos < n_texts` (unless `allow_missing_bos=True` is explicitly passed and recorded).
"""
from typing import Any, Dict


def inspect_native_bos_format(tok: Any) -> Dict[str, Any]:
    bos_id = getattr(tok, "bos_token_id", None)
    eos_id = getattr(tok, "eos_token_id", None)
    bos_str = getattr(tok, "bos_token", None)
    enc_def_bos = False
    if bos_id is not None:
        try:
            e_def = tok.encode("Sample sentence.")
            enc_def_bos = bool(len(e_def) > 0 and int(e_def[0]) == int(bos_id))
        except Exception:
            enc_def_bos = False
    chat_starts_bos = False
    if bos_id is not None and bos_str:
        try:
            tmpl = tok.apply_chat_template(
                [{"role": "user", "content": "x"}],
                tokenize=False,
                add_generation_prompt=True,
            )
            chat_starts_bos = bool(isinstance(tmpl, str) and tmpl.startswith(bos_str))
        except Exception:
            chat_starts_bos = False
    native_bos = bool(bos_id is not None and (enc_def_bos or chat_starts_bos))
    return {
        "tokenizer_bos_token_id": int(bos_id) if bos_id is not None else None,
        "tokenizer_eos_token_id": int(eos_id) if eos_id is not None else None,
        "bos_equals_eos": bool(bos_id is not None and eos_id is not None and int(bos_id) == int(eos_id)),
        "encode_default_prepends_bos": bool(enc_def_bos),
        "chat_template_starts_with_bos": bool(chat_starts_bos),
        "native_format_begins_with_bos": bool(native_bos),
        "native_bos_status": "native: bos" if native_bos else "native: none",
    }


def enforce_native_bos_gate_84f(
    model_name: str,
    tok: Any,
    n_texts: int,
    n_texts_began_with_bos: int,
    allow_missing_bos: bool = False,
) -> Dict[str, Any]:
    info = inspect_native_bos_format(tok)
    gate_required = bool(info["native_format_begins_with_bos"])
    passed = True
    if gate_required and int(n_texts_began_with_bos) < int(n_texts):
        if not allow_missing_bos:
            raise RuntimeError(
                f"Item 84f/85 native-BOS gate FAILED on {model_name}: "
                f"native_bos_status={info['native_bos_status']!r}, "
                f"tokenizer_bos_token_id={info['tokenizer_bos_token_id']}, "
                f"n_texts_began_with_bos={n_texts_began_with_bos}/{n_texts}"
            )
        passed = False
    out = dict(info)
    out.update({
        "n_texts": int(n_texts),
        "n_texts_began_with_bos": int(n_texts_began_with_bos),
        "allow_missing_bos_override": bool(allow_missing_bos),
        "bos_84f_gate_required": bool(gate_required),
        "bos_84f_gate_passed": bool(passed),
    })
    return out
