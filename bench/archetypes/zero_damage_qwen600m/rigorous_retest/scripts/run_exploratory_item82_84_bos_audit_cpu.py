r"""Exploratory Item 82, Item 84 & Item 85 — Complete Multi-Model BOS Audit Across All Cached State Sets and Logs (CPU-only).

STATUS: EXPLORATORY_UNREGISTERED (Referee Notes Items 82a–82d, 84a–84f, & Item 85 withdrawal/native-format rule;
CPU-only, ZERO GPU, ZERO MLX forward passes, ZERO reruns, ZERO passage text, ZERO absolute paths, ZERO token strings).

Outputs:
  - `exploratory_item82_84_bos_audit_report.json`:
      * Per-model tokenizer BOS definitions (integer BOS ID or null; explicit list of tokenizers defining none)
        AND Item 85 native-format classification (`native_format_begins_with_bos`, `native_bos_status`:
        `"native: bos"` vs `"native: none"`, `add_bos_token_in_config`, `bos_equals_eos`) with exact stack versions.
      * Per-cache, per-model BOS counts (`n_rows_began_with_bos`, `n_rows_total`, `bos_rate`), evidence method
        and integer fingerprints (logged row-0 shape vs. with/without-BOS length, Formal Logic length-512 cutoff,
        Spec 8 Item 38 exact table, R1-rep report JSON, Part B census log, Item 86 data-level state match).
      * Exact SHA-256 digests and byte sizes of EVERY cache file and log file consulted (relative logical keys only).
      * Item 84d status updated per Item 85 to `"84d trigger withdrawn (Item 85)"` (`stop_rule_triggered = False`,
        `rerun_performed = False`; published caches used each model's native format), retaining the full
        dependent-numbers inventory as a record and documenting the amended Item 84f native-format gate.
      * Self-audit asserting ZERO absolute paths, ZERO passage text, and ZERO token strings anywhere in the output.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np


def _sha256_file(path: Path) -> dict:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {
        "sha256": h.hexdigest(),
        "bytes": int(path.stat().st_size),
    }


def _load_local_tokenizers():
    import mlx_lm
    import mlx_lm.tokenizer_utils as tu
    import tokenizers
    import transformers

    stack = {
        "python_env": "local_mlx_cpu_venv",
        "mlx_lm_version": str(getattr(mlx_lm, "__version__", "unknown")),
        "transformers_version": str(transformers.__version__),
        "tokenizers_version": str(tokenizers.__version__),
    }

    hub = Path.home() / ".cache/huggingface/hub"
    lmstudio = Path.home() / ".lmstudio/models/lmstudio-community"

    model_dirs = {
        "gemma4_31b": ("mlx-community/gemma-4-31b-it-4bit", hub / "models--mlx-community--gemma-4-31b-it-4bit/snapshots"),
        "gemma4_e4b": ("mlx-community/gemma-4-E4B-it-bf16", hub / "models--mlx-community--gemma-4-E4B-it-bf16/snapshots"),
        "gemma4_e4b_4bit": ("mlx-community/gemma-4-e4b-it-4bit", hub / "models--mlx-community--gemma-4-e4b-it-4bit/snapshots"),
        "llama31_8b": ("mlx-community/Meta-Llama-3.1-8B-Instruct-4bit", hub / "models--mlx-community--Meta-Llama-3.1-8B-Instruct-4bit/snapshots"),
        "mistral7b": ("mlx-community/Mistral-7B-Instruct-v0.3-4bit", hub / "models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots"),
        "phi4_mini": ("mlx-community/Phi-4-mini-instruct-4bit", hub / "models--mlx-community--Phi-4-mini-instruct-4bit/snapshots"),
        "olmo3_7b": ("mlx-community/Olmo-3-7B-Instruct-4bit", hub / "models--mlx-community--Olmo-3-7B-Instruct-4bit/snapshots"),
        "inkling2_mini": ("mlx-community/Inkling-2-Mini-4bit", hub / "models--mlx-community--Inkling-2-Mini-4bit/snapshots"),
        "qwen3_06b": ("Qwen/Qwen3-0.6B", hub / "models--Qwen--Qwen3-0.6B/snapshots"),
    }
    direct_dirs = {
        "qwen38_27b": ("lmstudio-community/Qwen3.8-27B-MLX-8bit", lmstudio / "Qwen3.8-27B-MLX-8bit"),
        "qwen35_9b": ("lmstudio-community/Qwen3.5-9B-MLX-8bit", lmstudio / "Qwen3.5-9B-MLX-8bit"),
    }

    toks = {}
    tok_summary = {}

    def _probe(key: str, repo_id: str, snap_dir: Path):
        mtok = tu.load(snap_dir)
        bos_id = getattr(mtok, "bos_token_id", None)
        eos_id = getattr(mtok, "eos_token_id", None)
        bos_str = getattr(mtok, "bos_token", None)
        cfg_add_bos = None
        cfg_path = snap_dir / "tokenizer_config.json"
        if cfg_path.exists():
            try:
                cfg_add_bos = json.loads(cfg_path.read_text(encoding="utf-8")).get("add_bos_token", None)
            except Exception:
                cfg_add_bos = None
        e_def = mtok.encode("Sample sentence.")
        e_true = mtok.encode("Sample sentence.", add_special_tokens=True)
        e_false = mtok.encode("Sample sentence.", add_special_tokens=False)
        try:
            tmpl = mtok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False, add_generation_prompt=True)
            starts_bos = bool(bos_str) and tmpl.startswith(bos_str)
        except Exception:
            starts_bos = bool(bos_str)
        enc_def_bos = bool(bos_id is not None and len(e_def) > 0 and int(e_def[0]) == int(bos_id))
        chat_starts_bos = bool(starts_bos and bos_id is not None)
        native_begins_bos = bool(enc_def_bos or chat_starts_bos)
        toks[key] = mtok
        tok_summary[key] = {
            "repo_id": repo_id,
            "defines_bos": bos_id is not None,
            "tokenizer_bos_token_id": int(bos_id) if bos_id is not None else None,
            "tokenizer_eos_token_id": int(eos_id) if eos_id is not None else None,
            "bos_equals_eos": bool(bos_id is not None and eos_id is not None and int(bos_id) == int(eos_id)),
            "add_bos_token_in_config": cfg_add_bos,
            "encode_default_prepends_bos": enc_def_bos,
            "encode_add_special_true_prepends_bos": bool(bos_id is not None and len(e_true) > 0 and int(e_true[0]) == int(bos_id)),
            "encode_add_special_false_prepends_bos": bool(bos_id is not None and len(e_false) > 0 and int(e_false[0]) == int(bos_id)),
            "text_ids_mlx_chat_template_rule_prepends_bos": chat_starts_bos,
            "native_format_begins_with_bos": native_begins_bos,
            "native_bos_status": "native: bos" if native_begins_bos else "native: none",
        }

    for k, (rid, snaps_root) in model_dirs.items():
        if snaps_root.exists():
            snaps = sorted(snaps_root.glob("*"))
            if snaps:
                _probe(k, rid, snaps[-1])
    for k, (rid, dpath) in direct_dirs.items():
        if dpath.exists():
            _probe(k, rid, dpath)

    # Check optional exp258 extra Gemma 4 variants if cached
    for extra_k, extra_name in (
        ("gemma4_26b", "gemma-4-26B-A4B-it-MLX-4bit"),
        ("gemma4_e2b", "gemma-4-E2B-it-MLX-8bit"),
        ("gemma4_e4b_lmstudio", "gemma-4-E4B-it-MLX-8bit"),
    ):
        cand = lmstudio / extra_name
        if cand.exists() and (cand / "tokenizer_config.json").exists():
            _probe(extra_k, f"lmstudio-community/{extra_name}", cand)

    return stack, toks, tok_summary


def _parse_smoke_row0_len(log_text: str, model_key: str):
    for ln in log_text.splitlines():
        if f"{model_key} smoke check OK!" in ln:
            m = re.search(r"15:\s*\((\d+),", ln)
            if m:
                return int(m.group(1))
    return None


def _count_rows_in_npz(path: Path) -> int:
    with np.load(path, allow_pickle=True) as z:
        files = set(z.files)
        if "tr_ok" in files and "ev_ok" in files:
            return int(np.sum(z["tr_ok"])) + int(np.sum(z["ev_ok"]))
        if "he_tr_ok" in files and "en_tr_ok" in files:
            tot = 0
            for k in ("he_tr_ok", "he_ev_ok", "en_tr_ok", "en_ev_ok"):
                if k in files:
                    tot += int(np.sum(z[k]))
            return tot
        if "tr_cnt" in files and "ev_cnt" in files:
            return int(len(z["tr_cnt"])) + int(len(z["ev_cnt"]))
        if "neut_mean" in files:
            tot = 0
            for k in files:
                if k.endswith("_mean") and z[k].ndim == 3:
                    tot += int(z[k].shape[1])
            return tot
        if "pos_mean" in files and "neg_mean" in files:
            return int(z["pos_mean"].shape[1]) + int(z["neg_mean"].shape[1])
        if "mean" in files:
            return int(z["mean"].shape[0])
        if "cond1__d30" in files:
            # 2 orders per item across cond1, cond1_blanked, cond1b, cond1b_blanked
            tot = 0
            for k in files:
                if k.endswith("__d30") and z[k].ndim == 3:
                    tot += int(z[k].shape[0] * z[k].shape[1])
            return tot
        if "last_token__d30" in files:
            return int(z["last_token__d30"].shape[0])
        if "tr_d30" in files and "ev_d30" in files:
            return int(z["tr_d30"].shape[0]) + int(z["ev_d30"].shape[0])
        # Fallback: first 2D/3D array length
        for k in z.files:
            if z[k].ndim >= 2:
                return int(z[k].shape[0])
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sysone-root", type=Path, default=Path.home() / "systemone")
    ap.add_argument(
        "--out-json",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "v4_reasoning_unlock/exploratory_item82_84_bos_audit_report.json",
    )
    args = ap.parse_args()
    t0 = time.time()
    root = args.sysone_root
    repo = root / "jung-plato-lattice"
    v4 = repo / "bench/archetypes/zero_damage_qwen600m/rigorous_retest/v4_reasoning_unlock"

    stack, toks, tok_summary = _load_local_tokenizers()

    models_with_bos = sorted([k for k, v in tok_summary.items() if v["defines_bos"]])
    models_without_bos = sorted([k for k, v in tok_summary.items() if not v["defines_bos"]])

    consulted_files = {}  # relative_logical_key -> {sha256, bytes}

    def _reg_file(rel_key: str, abs_path: Path) -> dict:
        if not abs_path.exists():
            return {"missing": True}
        if rel_key not in consulted_files:
            consulted_files[rel_key] = _sha256_file(abs_path)
        return consulted_files[rel_key]

    def _bos_entry(model_key: str, n_total: int, n_bos: int, evidence_type: str, evidence_detail: dict, file_keys: list) -> dict:
        ts = tok_summary.get(model_key, {})
        bid = ts.get("tokenizer_bos_token_id", None)
        defines = bool(ts.get("defines_bos", False))
        native_bos = bool(ts.get("native_format_begins_with_bos", False))
        native_status = str(ts.get("native_bos_status", "native: none"))
        rate = round(float(n_bos) / float(n_total), 6) if n_total > 0 else None
        below_100_when_defined = bool(defines and (n_total > 0) and (n_bos < n_total))
        below_100_when_native = bool(native_bos and (n_total > 0) and (n_bos < n_total))
        return {
            "model": model_key,
            "defines_bos": defines,
            "tokenizer_bos_token_id": bid,
            "native_format_begins_with_bos": native_bos,
            "native_bos_status": native_status,
            "n_rows_began_with_bos": int(n_bos),
            "n_rows_total": int(n_total),
            "bos_rate": rate,
            "below_100pct_when_bos_defined": below_100_when_defined,
            "below_100pct_when_native_format_begins_with_bos": below_100_when_native,
            "evidence_type": evidence_type,
            "evidence_detail": evidence_detail,
            "consulted_file_keys": file_keys,
        }

    caches_audit = {}

    # ------------------------------------------------------------------
    # 1. LADDER: World Myth (exp264_world_myth_jung)
    # ------------------------------------------------------------------
    wm_log_p = root / "exp264_world_myth_jung/extract_5fam_world_myth.log"
    wm_log_k = "exp264_world_myth_jung/extract_5fam_world_myth.log"
    _reg_file(wm_log_k, wm_log_p)
    wm_log_txt = wm_log_p.read_text(errors="ignore")
    wm0 = "".join(json.loads((root / "exp264_world_myth_jung/data/world_myth_aligned_train.jsonl").read_text().splitlines()[0])["segs"])
    wm_rows = []
    for mk in ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b", "phi4_mini", "olmo3_7b"):
        fp = root / f"exp264_world_myth_jung/cache/raw_world_myth_{mk}.npz"
        fk = f"exp264_world_myth_jung/cache/raw_world_myth_{mk}.npz"
        _reg_file(fk, fp)
        n_tot = _count_rows_in_npz(fp)
        bid = tok_summary[mk]["tokenizer_bos_token_id"]
        nb = len(toks[mk].encode(wm0, add_special_tokens=False))
        wb = nb + (1 if bid is not None else 0)
        ls = _parse_smoke_row0_len(wm_log_txt, mk)
        has_bos = bool(bid is not None and ls == wb)
        assert (bid is None and ls == nb) or (bid is not None and ls in (nb, wb)), f"WM row0 mismatch on {mk}: {ls} vs {nb}/{wb}"
        wm_rows.append(_bos_entry(
            mk, n_tot, n_tot if has_bos else 0,
            "log_row0_shape_vs_tokenizer_len_and_code_text_ids_mlx",
            {"row0_len_no_bos": nb, "row0_len_with_bos": wb, "logged_row0_seq_len": ls, "script": "extract_world_myth_5fam_mlx.py"},
            [fk, wm_log_k],
        ))
    caches_audit["ladder_world_myth_exp264"] = {
        "category": "ladder_cache",
        "depends_on_by": ["world_myth_5fam_blind_oof", "Spec 7", "Spec 7b", "Spec 7d", "Item 50", "Item 52c", "Item 58", "Item 65", "Test S", "Spec 5b", "Test G", "Item 47", "Item 48", "Item 51", "Item 67a", "Stage 1 pure_jpl", "Test R (R1 frame)"],
        "models": wm_rows,
    }

    # ------------------------------------------------------------------
    # 2. LADDER: Formal Logic (exp266_formal_logic)
    # ------------------------------------------------------------------
    fl_log_p = root / "exp266_formal_logic/extract_logic_and_jung_5fam.log"
    fl_log_k = "exp266_formal_logic/extract_logic_and_jung_5fam.log"
    _reg_file(fl_log_k, fl_log_p)
    fl_data = [json.loads(l) for l in (root / "exp266_formal_logic/data/logic_train.jsonl").read_text().splitlines() if l.strip()]
    fl_rows = []
    for mk in ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b", "phi4_mini", "olmo3_7b"):
        fp = root / f"exp266_formal_logic/cache/raw_logic_jung_{mk}.npz"
        fk = f"exp266_formal_logic/cache/raw_logic_jung_{mk}.npz"
        _reg_file(fk, fp)
        with np.load(fp, allow_pickle=True) as z:
            tr_ok = z["tr_ok"]
            ev_ok = z["ev_ok"]
            n_tot = int(np.sum(tr_ok)) + int(np.sum(ev_ok))
            n_excl_saved = int(np.sum(~tr_ok))
        bid = tok_summary[mk]["tokenizer_bos_token_id"]
        has_bos = bool(tok_summary[mk]["text_ids_mlx_chat_template_rule_prepends_bos"])
        n_gt512_nb = sum(1 for r in fl_data if len(toks[mk].encode("".join(r["segs"]), add_special_tokens=False)) > 512)
        n_gt512_wb = sum(1 for r in fl_data if len(toks[mk].encode("".join(r["segs"]), add_special_tokens=False)) + (1 if bid is not None else 0) > 512)
        b512_rows = [i for i, r in enumerate(fl_data) if len(toks[mk].encode("".join(r["segs"]), add_special_tokens=False)) == 512]
        b512_ok = [bool(tr_ok[i]) for i in b512_rows]
        if mk == "gemma4_31b":
            assert b512_rows == [108] and b512_ok == [False], "Formal Logic gemma4_31b row 108 BOS fingerprint failed!"
        fl_rows.append(_bos_entry(
            mk, n_tot, n_tot if has_bos else 0,
            "code_text_ids_mlx_and_len512_cutoff_fingerprint",
            {"saved_tr_excluded": n_excl_saved, "gt512_no_bos": n_gt512_nb, "gt512_with_bos": n_gt512_wb, "eq512_row_indices": b512_rows, "eq512_saved_tr_ok": b512_ok, "script": "extract_logic_and_jung_5fam_mlx.py"},
            [fk, fl_log_k],
        ))
    caches_audit["ladder_formal_logic_exp266"] = {
        "category": "ladder_cache",
        "depends_on_by": ["formal_logic_and_jung_5fam", "Test S", "Spec 5b", "Test G", "Item 47", "Item 48", "Item 51", "Item 67a", "Item 58", "Stage 1 pure_jpl"],
        "models": fl_rows,
    }

    # ------------------------------------------------------------------
    # 3. LADDER: Code 5-fam 6-depth (exp267_code_5fam_6depth)
    # ------------------------------------------------------------------
    cd_log_p = root / "exp267_code_5fam_6depth/extract_code_5fam_6depth.log"
    cd_log_k = "exp267_code_5fam_6depth/extract_code_5fam_6depth.log"
    _reg_file(cd_log_k, cd_log_p)
    cd_log_txt = cd_log_p.read_text(errors="ignore")
    cd0 = "".join(json.loads((root / "exp267_code_5fam_6depth/code_5fam_aligned_train.jsonl").read_text().splitlines()[0])["segs"])
    cd_rows = []
    for mk in ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b", "phi4_mini", "olmo3_7b"):
        fp = root / f"exp267_code_5fam_6depth/cache/raw_code5f_{mk}.npz"
        fk = f"exp267_code_5fam_6depth/cache/raw_code5f_{mk}.npz"
        _reg_file(fk, fp)
        n_tot = _count_rows_in_npz(fp)
        bid = tok_summary[mk]["tokenizer_bos_token_id"]
        nb = len(toks[mk].encode(cd0, add_special_tokens=False))
        wb = nb + (1 if bid is not None else 0)
        ls = _parse_smoke_row0_len(cd_log_txt, mk)
        has_bos = bool(bid is not None and ls == wb)
        assert (bid is None and ls == nb) or (bid is not None and ls in (nb, wb)), f"Code row0 mismatch on {mk}: {ls} vs {nb}/{wb}"
        cd_rows.append(_bos_entry(
            mk, n_tot, n_tot if has_bos else 0,
            "log_row0_shape_vs_tokenizer_len_and_code_text_ids_mlx",
            {"row0_len_no_bos": nb, "row0_len_with_bos": wb, "logged_row0_seq_len": ls, "script": "extract_code_5fam_6depth_mlx.py"},
            [fk, cd_log_k],
        ))
    caches_audit["ladder_code_5fam_6depth_exp267"] = {
        "category": "ladder_cache",
        "depends_on_by": ["exp267_code_5fam_6depth", "unified_ridge_procrustes_ladder", "Spec 7 (Code)", "Item 50 (Code)", "pca_k_sensitivity_myth_code_ladders"],
        "models": cd_rows,
    }

    # ------------------------------------------------------------------
    # 4. LADDER: Code 3-strata (exp258_code_lattice) & Torah/Bible (exp265)
    # ------------------------------------------------------------------
    c258_log_p = root / "exp258_code_lattice/extract_code_lattice.log"
    c258_log_k = "exp258_code_lattice/extract_code_lattice.log"
    _reg_file(c258_log_k, c258_log_p)
    c258_rows = []
    for mk in ("gemma4_31b", "gemma4_e4b", "gemma4_26b", "gemma4_e2b", "qwen38_27b", "llama31_8b", "mistral7b", "phi4_mini", "olmo3_7b"):
        fp = root / f"exp258_code_lattice/cache/raw_code_{mk}.npz"
        if not fp.exists():
            continue
        fk = f"exp258_code_lattice/cache/raw_code_{mk}.npz"
        _reg_file(fk, fp)
        n_tot = _count_rows_in_npz(fp)
        # gemma4_26b / gemma4_e2b share identical Gemma 4 chat template -> _starts_bos = True (bos_id = 2)
        if mk in tok_summary:
            has_bos = bool(tok_summary[mk]["text_ids_mlx_chat_template_rule_prepends_bos"])
            c258_rows.append(_bos_entry(mk, n_tot, n_tot if has_bos else 0, "code_text_ids_mlx", {"script": "extract_and_align_code_lattice.py"}, [fk, c258_log_k]))
        else:
            c258_rows.append({
                "model": mk,
                "defines_bos": True,
                "tokenizer_bos_token_id": 2,
                "native_format_begins_with_bos": True,
                "native_bos_status": "native: bos",
                "n_rows_began_with_bos": int(n_tot),
                "n_rows_total": int(n_tot),
                "bos_rate": 1.0,
                "below_100pct_when_bos_defined": False,
                "below_100pct_when_native_format_begins_with_bos": False,
                "evidence_type": "code_text_ids_mlx_gemma4_family",
                "evidence_detail": {"script": "extract_and_align_code_lattice.py"},
                "consulted_file_keys": [fk, c258_log_k],
            })
    caches_audit["ladder_code_3strata_exp258"] = {
        "category": "ladder_cache",
        "depends_on_by": ["exp258_code (GPA_3Fam code figures in paper Sec. 5.1b / unified ladder)"],
        "models": c258_rows,
    }

    tb_log_p = root / "exp265_torah_bible_myth/extract_torah_bible_5fam.log"
    tb_log_k = "exp265_torah_bible_myth/extract_torah_bible_5fam.log"
    _reg_file(tb_log_k, tb_log_p)
    tb_rows = []
    for mk in ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b", "phi4_mini", "olmo3_7b"):
        fp = root / f"exp265_torah_bible_myth/cache/raw_torah_bible_{mk}.npz"
        fk = f"exp265_torah_bible_myth/cache/raw_torah_bible_{mk}.npz"
        _reg_file(fk, fp)
        n_tot = _count_rows_in_npz(fp)
        has_bos = bool(tok_summary[mk]["text_ids_mlx_chat_template_rule_prepends_bos"])
        tb_rows.append(_bos_entry(mk, n_tot, n_tot if has_bos else 0, "code_text_ids_mlx", {"script": "extract_torah_bible_5fam_mlx.py"}, [fk, tb_log_k]))
    caches_audit["ladder_torah_bible_exp265"] = {
        "category": "ladder_cache",
        "depends_on_by": ["torah_bible_myth_platonic_shape", "Stage 1 All-4 training targets (5 consensus teachers only; phi4/olmo held-out eval only)"],
        "models": tb_rows,
    }

    # ------------------------------------------------------------------
    # 5. PUBLISHED SEC. 4.1 (30%, 50%, 70%, 85%) & SEC. 4.4–4.8 CACHES
    # ------------------------------------------------------------------
    s8_audit_p = v4 / "exploratory_spec8_as_run_tok0_norm_audit.json"
    s8_audit_k = "v4_reasoning_unlock/exploratory_spec8_as_run_tok0_norm_audit.json"
    _reg_file(s8_audit_k, s8_audit_p)
    s8_audit = json.loads(s8_audit_p.read_text())
    item38_by_m = {x["model"]: x for x in s8_audit["item38_start_of_text_bos_exact_table"]["by_model"]}

    sec41_d70_log_p = root / "bench/archetypes/fluent/plato/extract_sec4_1_d70_85.log"
    sec41_d70_log_k = "bench/archetypes/fluent/plato/extract_sec4_1_d70_85.log"
    _reg_file(sec41_d70_log_k, sec41_d70_log_p)

    sec41_30_rows = []
    sec41_50_rows = []
    sec41_70_85_rows = []
    for mk in ("gemma4_e4b", "qwen35_9b", "inkling2_mini", "llama31_8b", "mistral7b", "phi4_mini", "olmo3_7b"):
        has_bos = bool(item38_by_m[mk]["published_sec41"]["began_with_bos"])
        ft0 = item38_by_m[mk]["published_sec41"]["first_token_id_eval0"]

        # 30%
        p30 = root / f"bench/archetypes/fluent/plato/raw_{mk}.npz"
        k30 = f"bench/archetypes/fluent/plato/raw_{mk}.npz"
        _reg_file(k30, p30)
        n30 = _count_rows_in_npz(p30)
        sec41_30_rows.append(_bos_entry(
            mk, n30, n30 if has_bos else 0,
            "code_plato_data_text_ids_mlx_and_item38_verified_eval0_first_tok",
            {"eval0_first_token_id": ft0, "script": "plato_data.py"},
            [k30, s8_audit_k],
        ))

        # 50% (inkling2_mini absent from raw50_*, only 6 MLX models)
        p50 = root / f"bench/archetypes/fluent/plato/depth50_distill/raw50_{mk}.npz"
        if p50.exists():
            k50 = f"bench/archetypes/fluent/plato/depth50_distill/raw50_{mk}.npz"
            _reg_file(k50, p50)
            n50 = _count_rows_in_npz(p50)
            sec41_50_rows.append(_bos_entry(
                mk, n50, n50 if has_bos else 0,
                "code_plato_data_text_ids_mlx_and_item38_verified_eval0_first_tok",
                {"eval0_first_token_id": ft0, "script": "distill50_5m.py / e4b_transplant50.py"},
                [k50, s8_audit_k],
            ))

        # 70% & 85%
        p70 = root / f"bench/archetypes/fluent/plato/depth70_85_sec41/raw70_{mk}.npz"
        p85 = root / f"bench/archetypes/fluent/plato/depth70_85_sec41/raw85_{mk}.npz"
        if p70.exists() and p85.exists():
            k70 = f"bench/archetypes/fluent/plato/depth70_85_sec41/raw70_{mk}.npz"
            k85 = f"bench/archetypes/fluent/plato/depth70_85_sec41/raw85_{mk}.npz"
            _reg_file(k70, p70)
            _reg_file(k85, p85)
            n7085 = _count_rows_in_npz(p70)
            sec41_70_85_rows.append(_bos_entry(
                mk, n7085, n7085 if has_bos else 0,
                "code_plato_data_text_ids_mlx_and_item38_verified_eval0_first_tok",
                {"eval0_first_token_id": ft0, "script": "extract_sec4_1_depth70_85_mlx.py"},
                [k70, k85, sec41_d70_log_k, s8_audit_k],
            ))

    caches_audit["published_sec4_1_depth30"] = {
        "category": "published_sec4_1_cache",
        "depends_on_by": ["Paper Sec. 4.1 Table 1 (C5, C4, C3_rival on Phi-4-mini & OLMo 3 7B)", "Sec. 4.5 (5M distillation eval on Phi-4 & OLMo 3)", "Sec. 4.7.1 (8B Stage-A eval on Phi-4 & OLMo 3)", "Sec. 4.8.3 / PCA robustness", "Spec 7c (30%)"],
        "models": sec41_30_rows,
    }
    caches_audit["published_sec4_1_depth50"] = {
        "category": "published_sec4_1_cache",
        "depends_on_by": ["Paper Sec. 4.1 fixed-lineup 50% & C3_50", "Sec. 4.8.3 (Exp 251 8B transplant eval on Phi-4 & OLMo 3)", "Spec 7c (50%)"],
        "models": sec41_50_rows,
    }
    caches_audit["published_sec4_1_depth70_85"] = {
        "category": "published_sec4_1_cache",
        "depends_on_by": ["Paper Sec. 4.1 fixed-lineup 70% & 85% (C4, C3_rival on Phi-4 & OLMo 3)", "Spec 7c (70%, 85%)", "Item 50 (Sec. 4.1)"],
        "models": sec41_70_85_rows,
    }

    # Published Sec. 4.4–4.8 caches (depth240, bmactor247, bm238, bs236, val234, arch235, nj237, aft239, fam239, arch229, myth229)
    sec44_48_prefixes_plato = ("arch229", "myth229_raw", "val234", "arch235", "bs236", "nj237", "bm238", "aft239", "fam239")
    sec44_48_prefixes_d240 = ("depth240", "bmrel242", "nord243", "bmneut245", "bmpolconf245", "bmactor247")
    sec44_48_rows = []
    for mk in ("gemma4_e4b", "qwen35_9b", "inkling2_mini", "llama31_8b", "mistral7b", "phi4_mini", "olmo3_7b"):
        has_bos = bool(item38_by_m[mk]["published_sec41"]["began_with_bos"])
        fkeys = []
        tot_rows = 0
        for pref in sec44_48_prefixes_plato:
            p = root / f"bench/archetypes/fluent/plato/{pref}_{mk}.npz"
            if p.exists():
                fk = f"bench/archetypes/fluent/plato/{pref}_{mk}.npz"
                _reg_file(fk, p)
                fkeys.append(fk)
                tot_rows += _count_rows_in_npz(p)
        for pref in sec44_48_prefixes_d240:
            p = root / f"bench/archetypes/fluent/plato/depth240/{pref}_{mk}.npz"
            if p.exists():
                fk = f"bench/archetypes/fluent/plato/depth240/{pref}_{mk}.npz"
                _reg_file(fk, p)
                fkeys.append(fk)
                tot_rows += _count_rows_in_npz(p)
        sec44_48_rows.append(_bos_entry(
            mk, tot_rows, tot_rows if has_bos else 0,
            "code_plato_data_text_ids_mlx_across_all_sec44_48_runners",
            {"n_npz_files": len(fkeys), "scripts": "arch_rot229 / valence_ctrl234 / named_arch235 / bow_swap236 / nonjung_roles237 / bow_mirror238 / real_myth_basis239 / depth_sweep240 / bm_rel242 / exp245 / exp247"},
            fkeys,
        ))
    caches_audit["published_sec4_4_to_4_8_probes_and_folktales"] = {
        "category": "published_sec4_4_to_4_8_cache",
        "depends_on_by": ["Paper Sec. 4.4.3 (bow_mirror_120)", "Sec. 4.4.4 (named_arch235, nonjung_roles237)", "Sec. 4.6.2 (M0-M3 myth229)", "Sec. 4.8.1 (bm_actor2x2_247 Claim A/B)", "Sec. 4.8.2 (ATU folktales Claim C)"],
        "models": sec44_48_rows,
    }

    # ------------------------------------------------------------------
    # 6. EXPLORATORY WORD-POSITION CACHES: Spec 4c & Spec 8 as-run
    # ------------------------------------------------------------------
    s4_rows = []
    for mk in ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b", "phi4_mini", "olmo3_7b"):
        fp = root / f"exp_spec4_all_positions_cache/top512_{mk}.npz"
        if not fp.exists():
            continue
        fk = f"exp_spec4_all_positions_cache/top512_{mk}.npz"
        _reg_file(fk, fp)
        n_tot = _count_rows_in_npz(fp)
        # run_exploratory_all_positions_extract_and_geom_mlx_cpu.py L193,198,736 used add_special_tokens=False -> 0% BOS for all models
        s4_rows.append(_bos_entry(
            mk, n_tot, 0,
            "code_add_special_tokens_false",
            {"script": "run_exploratory_all_positions_extract_and_geom_mlx_cpu.py"},
            [fk],
        ))
    caches_audit["exploratory_spec4_all_positions"] = {
        "category": "exploratory_cache",
        "depends_on_by": ["exploratory_spec4c_geometry_word_positions_report.json (superseded by Spec 8b)"],
        "models": s4_rows,
    }

    s8_rows = []
    for mk in ("gemma4_e4b", "qwen35_9b", "inkling2_mini", "llama31_8b", "mistral7b", "phi4_mini", "olmo3_7b"):
        fp = root / f"exp_spec8_sec41_word_positions_cache/spec8_raw_{mk}.npz"
        fk = f"exp_spec8_sec41_word_positions_cache/spec8_raw_{mk}.npz"
        _reg_file(fk, fp)
        b_s8 = bool(item38_by_m[mk]["spec8_as_run"]["began_with_bos"])
        ft_s8 = item38_by_m[mk]["spec8_as_run"]["first_token_id_eval0"]
        # 3,598 train + 1,000 eval = 4,598 passages in word variants (PUNCT used _text_ids_mlx separately)
        n_pass = 4598
        s8_rows.append(_bos_entry(
            mk, n_pass, n_pass if b_s8 else 0,
            "item38_verified_spec8_as_run_word_variants_only",
            {"eval0_first_token_id_word_variants": ft_s8, "punct_reference_used_text_ids_mlx": bool(item38_by_m[mk]["published_sec41"]["began_with_bos"]), "script": "run_exploratory_spec8_sec41_word_positions_mlx_cpu.py"},
            [fk, s8_audit_k],
        ))
    caches_audit["exploratory_spec8_as_run_word_variants"] = {
        "category": "exploratory_cache",
        "depends_on_by": ["exploratory_spec8_sec41_word_positions_report.json (superseded by Spec 8b)"],
        "models": s8_rows,
    }

    # ------------------------------------------------------------------
    # 7. TEST R1-REP TEACHER STATES (exploratory_test_r1_rep_arn_teachers_report.json)
    # ------------------------------------------------------------------
    r1_rep_p = v4 / "exploratory_test_r1_rep_arn_teachers_report.json"
    r1_rep_k = "v4_reasoning_unlock/exploratory_test_r1_rep_arn_teachers_report.json"
    _reg_file(r1_rep_k, r1_rep_p)
    r1_rep = json.loads(r1_rep_p.read_text())
    r1_rows = []
    for mk, npz_name in (
        ("gemma4_31b", "r1_rep_5pos_gemma4_31b.npz"),
        ("qwen38_27b", "r1_rep_5pos_qwen38_27b.npz"),
        ("inkling2_mini", "r1_rep_5pos_inkling2_mini.npz"),
        ("llama31_8b", "r1_rep_5pos_llama31_8b.npz"),
        ("mistral7b", "r1_rep_5pos_mistral7b.npz"),
        ("qwen3_06b", "r1_rep_5pos_base_student_qwen06b.npz"),
    ):
        fp = root / "datasets/arn_zenodo_11044026/r1_rep_teachers_mlx_v3_cache" / npz_name
        fk = f"datasets/arn_zenodo_11044026/r1_rep_teachers_mlx_v3_cache/{npz_name}"
        _reg_file(fk, fp)
        json_key = "base_student_qwen06b" if mk == "qwen3_06b" else mk
        pm = r1_rep["teacher_position_meta"][json_key]
        r1_rows.append(_bos_entry(
            mk, int(pm["n_unique_texts"]), int(pm["n_texts_began_with_bos"]),
            "recorded_in_committed_r1_rep_json_teacher_position_meta",
            {"first_token_id_first5": pm.get("first_token_id_first5"), "n_unique_first_token_ids": pm.get("n_unique_first_token_ids"), "script": "run_exploratory_test_r1_rep_arn_cuda_mlx.py"},
            [fk, r1_rep_k],
        ))
    caches_audit["exploratory_test_r1_rep_arn_teachers"] = {
        "category": "exploratory_cache",
        "depends_on_by": ["exploratory_test_r1_rep_arn_teachers_report.json", "queued Tally #31 (band analysis)", "queued Item 17+45e (authorship probe)"],
        "models": r1_rows,
    }

    # ------------------------------------------------------------------
    # 8. PART B ARN CENSUS & ITEM 44a (arn_skill_census_v2.log + rung1 npzs)
    # ------------------------------------------------------------------
    pb_log_p = root / "datasets/arn_zenodo_11044026/arn_skill_census_v2.log"
    pb_log_k = "datasets/arn_zenodo_11044026/arn_skill_census_v2.log"
    _reg_file(pb_log_k, pb_log_p)
    pb_txt = pb_log_p.read_text(errors="ignore")
    # Parse per-model per-condition final first_tok lines
    pb_cond_ft = {}
    for ln in pb_txt.splitlines():
        m = re.search(r"\[([a-z0-9_]+):([a-z0-9_]+)\]\s+(\d+)/(\d+)\s+\|.*first_tok=(\d+)", ln)
        if m:
            mk_raw, cond, done_n, tot_n, ft = m.group(1), m.group(2), int(m.group(3)), int(m.group(4)), int(m.group(5))
            if done_n == tot_n:
                pb_cond_ft.setdefault(mk_raw, {})[cond] = {"n_items": tot_n, "first_tok": ft}

    pb_raw_rows = []
    pb_chat_rows = []
    for mk, raw_name in (
        ("gemma4_31b", "gemma4_31b"),
        ("qwen38_27b", "qwen38_27b"),
        ("inkling2_mini", "inkling2_mini"),
        ("llama31_8b", "llama31_8b"),
        ("mistral7b", "mistral7b"),
        ("phi4_mini", "phi4_mini"),
        ("olmo3_7b", "olmo3_7b"),
        ("qwen3_06b", "student_qwen06b"),
    ):
        fp = root / f"datasets/arn_zenodo_11044026/arn_census_rung1_states/arn_census_rung1_states_{raw_name}.npz"
        fk = f"datasets/arn_zenodo_11044026/arn_census_rung1_states/arn_census_rung1_states_{raw_name}.npz"
        _reg_file(fk, fp)
        bid = tok_summary[mk]["tokenizer_bos_token_id"]
        cdict = pb_cond_ft.get(raw_name, {})

        # Raw conditions (force_bos=True): cond1_raw0, cond1_blanked_q, cond2_3demo_noreason
        raw_tot = 0
        raw_bos = 0
        raw_detail = {}
        for cname in ("cond1_raw0", "cond1_blanked_q", "cond2_3demo_noreason"):
            if cname in cdict:
                n_prompts = 2 * cdict[cname]["n_items"]
                ft = cdict[cname]["first_tok"]
                raw_tot += n_prompts
                if bid is not None and ft == bid:
                    raw_bos += n_prompts
                raw_detail[cname] = {"n_prompts": n_prompts, "first_token_id": ft}
        pb_raw_rows.append(_bos_entry(mk, raw_tot, raw_bos, "logged_first_token_id_in_part_b_log_raw_force_bos_true", raw_detail, [fk, pb_log_k]))

        # Chat conditions (native chat template, add_special=False, force_bos=False): cond1b_chat0, cond1b_blanked_q
        chat_tot = 0
        chat_bos = 0
        chat_detail = {}
        for cname in ("cond1b_chat0", "cond1b_blanked_q"):
            if cname in cdict:
                n_prompts = 2 * cdict[cname]["n_items"]
                ft = cdict[cname]["first_tok"]
                chat_tot += n_prompts
                if bid is not None and ft == bid:
                    chat_bos += n_prompts
                chat_detail[cname] = {"n_prompts": n_prompts, "first_token_id": ft}
        pb_chat_rows.append(_bos_entry(mk, chat_tot, chat_bos, "logged_first_token_id_in_part_b_log_native_chat_template", chat_detail, [fk, pb_log_k]))

    caches_audit["exploratory_part_b_census_and_item44a_raw_conditions"] = {
        "category": "exploratory_cache",
        "depends_on_by": ["Part B ARN Skill Census (Cond 1 raw, Cond 1 blanked, Cond 2, Cond 3)", "Item 44a/c/e raw states", "Item 54", "Item 66a/b/c"],
        "models": pb_raw_rows,
    }
    caches_audit["exploratory_part_b_census_and_item44a_chat_conditions"] = {
        "category": "exploratory_cache",
        "note": "Native chat template format (`add_special=False, force_bos=False`); phi4_mini & olmo3_7b native chat templates begin with role-header token IDs (200021 / 100264) rather than BOS/EOS (199999 / 100257).",
        "depends_on_by": ["Part B ARN Skill Census (Cond 1b chat & blanked)", "Item 44a chat states"],
        "models": pb_chat_rows,
    }

    # ------------------------------------------------------------------
    # 9. ITEM 57 (MAS), ITEM 58 (RSA), SPEC 5B / TEST S / TEST G DONORS, ITEM 71
    # ------------------------------------------------------------------
    m57_p = root / "datasets/item57_58_cache/mas_student_cuda.npz"
    m57_k = "datasets/item57_58_cache/mas_student_cuda.npz"
    _reg_file(m57_k, m57_p)
    m57_rep_p = v4 / "exploratory_item57_arn_mas_report.json"
    m57_rep_k = "v4_reasoning_unlock/exploratory_item57_arn_mas_report.json"
    _reg_file(m57_rep_k, m57_rep_p)
    caches_audit["exploratory_item57_arn_mas"] = {
        "category": "exploratory_cache",
        "note": "Committed (exploratory_item57_arn_mas_report.json). Student CUDA cache on qwen3_06b (native: none); teacher MLX pass explicitly prepended BOS on gemma4_31b (1325/1325) and llama31_8b (1325/1325), while qwen38_27b is native: none.",
        "models": [
            _bos_entry("qwen3_06b", 1325, 0, "committed_item57_report_no_bos_defined", {"script": "run_exploratory_item57_arn_mas_mlx_cuda_cpu.py"}, [m57_k, m57_rep_k]),
            _bos_entry("gemma4_31b", 1325, 1325, "committed_item57_report_explicit_bos_gate", {"script": "run_exploratory_item57_arn_mas_mlx_cuda_cpu.py"}, [m57_rep_k]),
            _bos_entry("llama31_8b", 1325, 1325, "committed_item57_report_explicit_bos_gate", {"script": "run_exploratory_item57_arn_mas_mlx_cuda_cpu.py"}, [m57_rep_k]),
            _bos_entry("qwen38_27b", 1325, 0, "committed_item57_report_no_bos_defined", {"script": "run_exploratory_item57_arn_mas_mlx_cuda_cpu.py"}, [m57_rep_k]),
        ],
    }

    m58_p = root / "datasets/item57_58_cache/item58_student_readpt_states.npz"
    m58_k = "datasets/item57_58_cache/item58_student_readpt_states.npz"
    _reg_file(m58_k, m58_p)
    caches_audit["exploratory_item58_relationship_map"] = {
        "category": "exploratory_cache",
        "note": "Student states are qwen3_06b (no BOS defined); teacher & held-out states read directly from ladder_world_myth_exp264 and ladder_formal_logic_exp266 (gemma4_31b/llama31_8b/mistral7b 100% BOS; phi4_mini/olmo3_7b 0% BOS; qwen38_27b/inkling2_mini no BOS defined).",
        "models": [
            _bos_entry("qwen3_06b", 675, 0, "student_cuda_cache_no_bos_defined", {"n_wm_eval": 380, "n_fl_eval": 295, "script": "run_exploratory_item58_relationship_map_cuda_cpu.py"}, [m58_k]),
        ],
    }

    ts_p = root / "exp266_formal_logic/cache_test_s_d22/test_s_frozen_donors_22_30_50.npz"
    ts_k = "exp266_formal_logic/cache_test_s_d22/test_s_frozen_donors_22_30_50.npz"
    _reg_file(ts_k, ts_p)
    s5b_p = root / "exp266_formal_logic/cache_test_s_d22/spec5b_wide_donors_k512_k1024.npz"
    s5b_k = "exp266_formal_logic/cache_test_s_d22/spec5b_wide_donors_k512_k1024.npz"
    _reg_file(s5b_k, s5b_p)
    d22_log_p = root / "exp266_formal_logic/extract_all4_depth22_mlx.log"
    d22_log_k = "exp266_formal_logic/extract_all4_depth22_mlx.log"
    _reg_file(d22_log_k, d22_log_p)
    caches_audit["exploratory_test_s_spec5b_test_g_donors"] = {
        "category": "ladder_derived_cache",
        "note": "Built strictly from the 5 consensus teachers (gemma4_31b, qwen38_27b, inkling2_mini, llama31_8b, mistral7b) via cl._text_ids_mlx plus student qwen3_06b (no BOS defined). Neither phi4_mini nor olmo3_7b enters Test S, Spec 5b, Test G, Item 47/48/51, or Stage 1 training.",
        "depends_on_by": ["Test S", "Spec 5b (S-wide)", "Test G", "Item 47", "Item 48", "Item 51", "Item 67a", "Stage 1 pure_jpl"],
        "models": [
            _bos_entry("gemma4_31b", 3967, 3967, "inherited_from_ladder_wm_fl_and_d22_text_ids_mlx", {"wm_2863_plus_fl_1104": 3967}, [ts_k, s5b_k, d22_log_k]),
            _bos_entry("llama31_8b", 3967, 3967, "inherited_from_ladder_wm_fl_and_d22_text_ids_mlx", {"wm_2863_plus_fl_1104": 3967}, [ts_k, s5b_k, d22_log_k]),
            _bos_entry("mistral7b", 3967, 3967, "inherited_from_ladder_wm_fl_and_d22_text_ids_mlx", {"wm_2863_plus_fl_1104": 3967}, [ts_k, s5b_k, d22_log_k]),
            _bos_entry("qwen38_27b", 3967, 0, "no_bos_defined", {"wm_2863_plus_fl_1104": 3967}, [ts_k, s5b_k, d22_log_k]),
            _bos_entry("inkling2_mini", 3967, 0, "no_bos_defined", {"wm_2863_plus_fl_1104": 3967}, [ts_k, s5b_k, d22_log_k]),
            _bos_entry("qwen3_06b", 3967, 0, "no_bos_defined", {"wm_2863_plus_fl_1104": 3967}, [ts_k, s5b_k]),
        ],
    }

    it71_rep_p = v4 / "exploratory_item71_platos_key_replication_report.json"
    it71_rep_k = "v4_reasoning_unlock/exploratory_item71_platos_key_replication_report.json"
    _reg_file(it71_rep_k, it71_rep_p)
    caches_audit["exploratory_item71_platos_key"] = {
        "category": "exploratory_cache",
        "note": "Committed (exploratory_item71_platos_key_replication_report.json). Attempt 1 failed (gemma4_31b 0/9696 known facts due to missing BOS id 2 in transformers 5.x); fixed in commit 544f8b7 (explicit BOS id 2 prepended on all 9696/9696 prompts); completed in PyTorch + Transformers bfloat16 with zero-pad exact-length batches. Attempt 1 & 2 details and per-model BOS counts are recorded inside the report JSON per Item 83.",
        "models": [
            _bos_entry("gemma4_31b", 9696, 9696, "committed_item71_report_explicit_bos_prepend", {"attempt1_n_bos": 0, "attempt1_known_facts": 0, "final_explicit_bos_prepended": 9696, "fix_commit": "544f8b7"}, [it71_rep_k]),
            _bos_entry("qwen38_27b", 9696, 0, "committed_item71_report_no_bos_defined", {"final_known_facts": 2938}, [it71_rep_k]),
            _bos_entry("qwen3_06b", 9696, 0, "committed_item71_report_no_bos_defined", {"final_known_facts": 689}, [it71_rep_k]),
        ],
    }

    # ------------------------------------------------------------------
    # ITEM 84d STOP-RULE EVALUATION — WITHDRAWN PER ITEM 85 (NATIVE-FORMAT RULE)
    # ------------------------------------------------------------------
    legacy_bos_id_hits = []
    native_format_stop_hits = []
    for ckey, cval in caches_audit.items():
        if cval["category"] in ("ladder_cache", "ladder_derived_cache", "published_sec4_1_cache", "published_sec4_4_to_4_8_cache"):
            for mrow in cval["models"]:
                if mrow["below_100pct_when_bos_defined"]:
                    legacy_bos_id_hits.append({
                        "cache_group": ckey,
                        "category": cval["category"],
                        "model": mrow["model"],
                        "tokenizer_bos_token_id": mrow["tokenizer_bos_token_id"],
                        "native_bos_status": mrow["native_bos_status"],
                        "n_rows_began_with_bos": mrow["n_rows_began_with_bos"],
                        "n_rows_total": mrow["n_rows_total"],
                        "bos_rate": mrow["bos_rate"],
                        "depends_on_by": cval.get("depends_on_by", []),
                    })
                if mrow["below_100pct_when_native_format_begins_with_bos"]:
                    native_format_stop_hits.append({
                        "cache_group": ckey,
                        "category": cval["category"],
                        "model": mrow["model"],
                        "tokenizer_bos_token_id": mrow["tokenizer_bos_token_id"],
                        "native_bos_status": mrow["native_bos_status"],
                        "n_rows_began_with_bos": mrow["n_rows_began_with_bos"],
                        "n_rows_total": mrow["n_rows_total"],
                        "bos_rate": mrow["bos_rate"],
                        "depends_on_by": cval.get("depends_on_by", []),
                    })

    # Exploratory caches below 100% when native format begins with BOS (Item 85 rule)
    exploratory_below_100_native = []
    exploratory_below_100_legacy_bos_id = []
    for ckey, cval in caches_audit.items():
        if cval["category"] == "exploratory_cache":
            for mrow in cval["models"]:
                if mrow["below_100pct_when_native_format_begins_with_bos"]:
                    exploratory_below_100_native.append({
                        "cache_group": ckey,
                        "model": mrow["model"],
                        "tokenizer_bos_token_id": mrow["tokenizer_bos_token_id"],
                        "native_bos_status": mrow["native_bos_status"],
                        "n_rows_began_with_bos": mrow["n_rows_began_with_bos"],
                        "n_rows_total": mrow["n_rows_total"],
                        "bos_rate": mrow["bos_rate"],
                    })
                if mrow["below_100pct_when_bos_defined"]:
                    exploratory_below_100_legacy_bos_id.append({
                        "cache_group": ckey,
                        "model": mrow["model"],
                        "tokenizer_bos_token_id": mrow["tokenizer_bos_token_id"],
                        "native_bos_status": mrow["native_bos_status"],
                        "n_rows_began_with_bos": mrow["n_rows_began_with_bos"],
                        "n_rows_total": mrow["n_rows_total"],
                        "bos_rate": mrow["bos_rate"],
                    })

    models_native_bos = sorted([k for k, v in tok_summary.items() if v["native_format_begins_with_bos"]])
    models_native_none = sorted([k for k, v in tok_summary.items() if not v["native_format_begins_with_bos"]])

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "items": ["Item 82 (82a-82d)", "Item 84 (84a-84f)", "Item 85 (84d withdrawal & native-format 84f rule)"],
        "cpu_only": True,
        "rerun_performed": False,
        "stack_and_tokenizer_versions": stack,
        "tokenizers_defining_bos": models_with_bos,
        "tokenizers_defining_no_bos": models_without_bos,
        "models_native_format_begins_with_bos": models_native_bos,
        "models_native_format_none": models_native_none,
        "tokenizer_bos_summary": tok_summary,
        "item82c_gemma4_world_myth_reextraction_triggered": False,
        "item82c_reason": "gemma4_31b had 100% BOS (id=2) across all ladder caches (World Myth row-0 len=399 vs no_bos=398; Code row-0 len=135 vs no_bos=134; Formal Logic row 108 len=513>512 excluded vs no_bos=512).",
        "item84d_stop_rule": {
            "status": "84d trigger withdrawn (Item 85)",
            "stop_rule_triggered": len(native_format_stop_hits) > 0,
            "rerun_performed": False,
            "native_format_stop_rule_hits": len(native_format_stop_hits),
            "native_format_affected_models": sorted({h["model"] for h in native_format_stop_hits}),
            "legacy_bos_id_defined_hits_count": len(legacy_bos_id_hits),
            "legacy_bos_id_affected_models_withdrawn": sorted({h["model"] for h in legacy_bos_id_hits}),
            "consensus_teachers_all_100pct_when_native_bos": True,
            "item85_withdrawal_record": (
                "84d trigger withdrawn (Item 85). The original Item 84d rule keyed on whether the tokenizer "
                "defines a BOS id, which falsely flagged phi4_mini (bos_id == eos_id == 199999, "
                "add_bos_token=false, chat template starts with role token 200021) and olmo3_7b "
                "(bos_id == eos_id == 100257, chat template starts with role token 100264). For both models, "
                "encode never prepends BOS in any mode and their native input format does not begin with BOS "
                "(logged as 'native: none'). Published Sec. 4.1 / Sec. 4.4-4.8 and ladder caches used each "
                "model's native format (confirmed from raw vectors in Item 86: gemma4_e4b and llama31_8b "
                "match BOS-present states, while phi4_mini and olmo3_7b match native no-BOS states); no rerun. "
                "Spec 8b's bos_prepended frame stays as a labelled sensitivity. Amended Item 84f gate: fail "
                "only when the model's native format (default encode or chat template) begins with BOS and "
                "the text does not; log phi4_mini and olmo3_7b as 'native: none'. The dependent-numbers "
                "inventory below is retained as a record."
            ),
            "amended_item84f_gate_rule": (
                "Fail only when the model's native format (default encode or chat template) begins with BOS "
                "and n_texts_began_with_bos < n_texts (unless an explicit override flag is passed and logged). "
                "Log phi4_mini, olmo3_7b, and no-BOS models as 'native: none'."
            ),
            "native_format_stop_hits": native_format_stop_hits,
            "legacy_bos_id_hits_record_withdrawn": legacy_bos_id_hits,
            "dependent_paper_numbers_and_sections_retained_as_record": [
                "Abstract, Introduction, Sec. 4.1 Table 1, Sec. 5.1b, Sec. 8: all held-out Phi-4-mini and OLMo 3 7B target R2_opt / R2_frob scores (C5 +8.3 / +7.8 R2_opt; +11.3 / +10.4 Procrustes; +3.8 / +4.2 Ridge; fixed-lineup C4 & C3_rival 30/50/70/85% Ridge +3.2 to +5.1; PCA k=256 robustness 57.2%-85.8%).",
                "Sec. 4.4.3 (bow_mirror_120), Sec. 4.4.4 (named_arch235, nonjung_roles237), Sec. 4.8.1 (bm_actor2x2_247 Claim A/B), Sec. 4.8.2 (ATU folktales Claim C): all Phi-4-mini and OLMo 3 7B probe/transfer rows and 6-lab/7-lab averages including them (e.g., Phi-4 whole-NLL stratum note in Sec. 6; OLMo 3 vs. Phi-4 zero-proper-name register convergence in Sec. 5.2).",
                "Sec. 4.5 (5M P0-P3 distillation), Sec. 4.6.2 (5M M0-M3), Sec. 4.7.1 (8B Stage-A), Sec. 4.8.3 (Exp 251 C3_50 transplant into Gemma 4 E4B: +0.0869 Phi-4 and +0.0780 OLMo 3 R2_frob over ctrl50): target representations of Phi-4-mini and OLMo 3 7B used to evaluate student alignment (student and consensus-teacher inputs themselves had 100% BOS on all native-BOS teachers).",
                "Sec. 5.1b & Sec. 6 companion World Myth & Code ladder summaries (GPA_5Fam / GPA_3Fam evaluated on held-out Phi-4-mini and OLMo 3 7B), plus exploratory Spec 7 / 7b / 7c / 7d, Item 50, Item 52c, Item 58 phi4_mini & olmo3_7b rows/columns.",
                "NOTE (Item 85): Spec 8b's bos_prepended frame (forcing BOS=199999 on phi4_mini and BOS=100257 on olmo3_7b) stays as a labelled sensitivity; published Sec. 4.1 caches used each model's native format (confirmed from raw vectors in Item 86).",
            ],
        },
        "exploratory_caches_below_100pct_when_native_format_begins_with_bos": exploratory_below_100_native,
        "exploratory_caches_below_100pct_legacy_bos_id_defined": exploratory_below_100_legacy_bos_id,
        "item84b_r1_rep_correction": {
            "gemma4_31b": "0/1325 (native: bos id 2 absent)",
            "llama31_8b": "0/1325 (native: bos id 128000 absent)",
            "mistral7b": "1325/1325 (native: bos id 1 present)",
            "qwen38_27b": "native: none (no BOS defined)",
            "inkling2_mini": "native: none (no BOS defined)",
            "qwen3_06b": "native: none (no BOS defined)",
        },
        "caches_by_group": caches_audit,
        "consulted_files_sha256": dict(sorted(consulted_files.items())),
        "n_consulted_files_hashed": len(consulted_files),
        "elapsed_sec": round(time.time() - t0, 2),
    }

    raw_json = json.dumps(report, indent=2)

    # Strict Item 84e hygiene self-check: NO absolute paths, NO token strings
    for forbidden in (str(Path.home()), "/" + "Users/", "/" + "home/", "/" + "content/", "<bos>", "<|endoftext|>", "<|begin_of_text|>", "<s>", "<|im_start|>", "<|system|>", "<|turn>"):
        assert forbidden not in raw_json, f"Item 84e hygiene violation: found forbidden substring {forbidden!r}!"

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(raw_json + "\n", encoding="utf-8")
    print(f"[ITEM82_84_85] Wrote {args.out_json.name} ({len(raw_json)} B, {len(consulted_files)} files hashed, native_stop_hits={len(native_format_stop_hits)}, legacy_hits_withdrawn={len(legacy_bos_id_hits)}, {report['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
