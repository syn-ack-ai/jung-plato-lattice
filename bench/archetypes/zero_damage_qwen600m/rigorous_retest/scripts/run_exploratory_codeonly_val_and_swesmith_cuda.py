#!/usr/bin/env python3
"""
Pre-Committed Exploratory — Author's Reply (2026-12-04 ~17:05 PT) Item 2a & Item 2b:
  - Item 2a: Exact Paper `HOUSE ⊥ VAL` (`HOUSE ⊥ VALENCE_2D` + `valence_matched_60`)
             Beyond the Unigram Word Baseline on the 7-Model Code-Only Battery (+ 4 Prose Base Families),
             Reported Beside Bits-Per-Byte (`bpb`) Reading Competence (`deepseek_coder_6p7b_base` =
             competence-matched case, noting its ~13% StackExchange/English share), with Raw HOUSE Secondary.
  - Item 2b: Code-Native Test on the 240 SWE-smith Buggy/Fixed Pairs (Section 4.4.1, `swe_code_240.jsonl`)
             on the Same 11 Models (7-model code-only battery + 4 prose base families):
             (i) Fix direction `mean(fixed - buggy)` existence per model & depth (split-half > 0.5 & > rand_init_2);
             (ii) Through the frozen `sec41` hub (T1: 5-family bf16 base hub fitted on 1,400 neutral passages,
                  every non-core model onboarded strictly on 998 disjoint neutral passages), cosine of each
                  model's fix direction with prose-model `HOUSE ⊥ VAL`, raw `HOUSE`, and `SELF2` against
                  covariance-matched random directions (`M = 2,000` draws + 10k pair-bootstrap CIs).

STATUS: EXPLORATORY_PRECOMMITTED_STRICTLY_BEFORE_CAPTURE.
Forward passes only (`bf16`, TF32 OFF, Item 84f/85 native BOS + PAD_GUARD, zero training, zero `paper/` edits).
Privacy Firewall: ZERO story text, ZERO code text, ZERO absolute paths written to JSON, stdout, or logs.

Locked Reading (Author's Reply 2026-12-04 ~17:05 PT, verbatim):
  `"completion is structural"` iff `pure_code_3` OR `deepseek_coder_6p7b_base` show a stable fix direction
  (`split-half > 0.5` and above `rand_init_2`) that aligns with prose-model `HOUSE` above covariance-matched
  random (`CI > 0`), while their role-figure gain (`B3 clause_end jung_figures`) stays near zero.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_item133_codeonly_falsifier_cuda as CF
import run_exploratory_item133_codeonly_house_self2_cuda as HS

DEPTHS_6 = (15, 30, 50, 70, 85, 90)
MAX_LEN_VAL = 1024
MAX_LEN_SWE = 1024
HUB_K = 256
N_BOOT = 10000
N_RAND_COV = 2000
N_SPLIT_HALF_DRAWS = 200
SEED_VS = 202612048
TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")

# Exact T1 frozen 5-family bf16 base hub core (all 5 already in sec41_states on dreamer)
T1_HUB_CORE_5 = ("gemma4_31b_base", "qwen35_9b_base", "mistral7b_base", "olmo3_7b_base", "llama31_8b_base")
PROSE_HOUSE_5 = ("gemma4_e4b_base", "mistral7b_base", "olmo3_7b_base", "llama31_8b_base", "qwen3_1p7b_base")
ALL_11_MODELS = HS.ALL_11_MODELS
ALL_11_SPECS = HS.ALL_11_SPECS


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / max(1e-12, float(np.linalg.norm(v)))


def orthonormal_basis(vecs: list[np.ndarray]) -> np.ndarray:
    M = np.stack([unit(v) for v in vecs], axis=1)
    Q, _ = np.linalg.qr(M)
    return Q


def project_out_vec(v: np.ndarray, Q: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return unit(v - Q @ (Q.T @ v))


def project_out_rows(D: np.ndarray, Q: np.ndarray) -> np.ndarray:
    D = np.asarray(D, dtype=np.float64)
    return D - (D @ Q) @ Q.T


def ci_q(arr: np.ndarray, alpha: float) -> list[float]:
    return [round(float(np.quantile(arr, alpha / 2.0)), 6), round(float(np.quantile(arr, 1.0 - alpha / 2.0)), 6)]


def ci95(arr: np.ndarray) -> list[float]:
    return ci_q(arr, 0.05)


def ci9875(arr: np.ndarray) -> list[float]:
    return ci_q(arr, 0.0125)


def _sync_file(src: Path, dst_dir: Path | None) -> None:
    if dst_dir is None:
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst_dir / src.name)
    print(f"[SYNC] {src.name} -> {dst_dir / src.name}", flush=True)


def _clear_hf_cache_repo(repo_id: str) -> None:
    hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
    repo_dir = hf_home / "hub" / f"models--{repo_id.replace('/', '--')}"
    if repo_dir.exists():
        shutil.rmtree(repo_dir, ignore_errors=True)
        print(f"[CACHE] Cleared {repo_dir.name}", flush=True)


def load_val234_items(val_json: Path) -> tuple[list[dict[str, Any]], str]:
    assert val_json.exists(), f"Missing valence_ctrl234_data.json: {val_json}"
    d = json.loads(val_json.read_text(encoding="utf-8"))
    sg, ov, vm = d["sentiment_gen"], d["outcome_valence"], d["valence_matched"]
    assert len(sg) == 60 and len(ov) == 40 and len(vm) == 60, (len(sg), len(ov), len(vm))
    items = []
    for r in sg:
        items.append({"group": "sentiment_gen", "id": str(r["id"]), "setting": str(r["id"]), "subtag": str(r.get("domain", "")), "pos": str(r["pos"]).strip(), "neg": str(r["neg"]).strip()})
    for r in ov:
        items.append({"group": "outcome_valence", "id": str(r["id"]), "setting": str(r["id"]), "subtag": "outcome", "pos": str(r["pos"]).strip(), "neg": str(r["neg"]).strip()})
    for r in vm:
        items.append({"group": "valence_matched", "id": str(r["id"]), "setting": str(r["setting"]).strip().lower(), "subtag": str(r["polarity"]), "pos": str(r["integrated"]).strip(), "neg": str(r["neglected"]).strip()})
    assert len(items) == 160
    return items, sha256_file(val_json)


def load_swesmith_240(swe_jsonl: Path) -> tuple[list[dict[str, Any]], str]:
    assert swe_jsonl.exists(), f"Missing swe_code_240.jsonl: {swe_jsonl}"
    rows = [json.loads(l) for l in swe_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 240, f"Expected 240 SWE-smith pairs, got {len(rows)}"
    out = []
    for i, r in enumerate(rows):
        bef = str(r["before"]).strip()
        aft = str(r["after"]).strip()
        assert bef and aft, f"Empty SWE-smith pair at {i}"
        out.append({
            "id": str(r["id"]),
            "cls": str(r["cls"]),
            "repo": str(r["repo"]),
            "half": str(r["half"]),
            "changed": int(r["changed"]),
            "before": bef,
            "after": aft,
        })
    return out, sha256_file(swe_jsonl)


def load_house_self2_with_settings(arch_dir: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Load exact 312 HOUSE + SELF2 pairs WITH setting names for exact paper setting-disjoint 2-fold splits."""
    sources = [
        (arch_dir / "archstory" / "stories.json", ("duty", "craft", "diagnosis", "order", "healing")),
        (arch_dir / "selfshape" / "pairs" / "stories.json", ("self", "perfection")),
        (arch_dir / "selfshape" / "pairs2" / "stories.json", ("self2",)),
    ]
    pairs: list[dict[str, Any]] = []
    hashes: dict[str, str] = {}
    for path, cats in sources:
        assert path.exists(), f"Missing HOUSE/SELF2 source: {path}"
        hashes[str(path.relative_to(arch_dir))] = sha256_file(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        for cat in cats:
            for idx, r in enumerate(data[cat]):
                pairs.append({
                    "id": f"{cat}_{idx:03d}",
                    "cat": cat,
                    "setting": str(r.get("setting", f"{cat}_{idx:03d}")).strip().lower(),
                    "done": str(r["done"]).strip(),
                    "neglected": str(r["neglected"]).strip(),
                })
    assert len(pairs) == 312
    return pairs, hashes


def _extract_pair_list(
    model, layers, tok, PB: Any, pairs: list[tuple[str, str]], depths_map: dict[int, int], d_model: int, max_len: int, batch_size: int = 8
) -> dict[str, np.ndarray]:
    """Extract mean_excl_tok0 and last_token states at all 6 depths for paired texts (pos, neg) with PAD_GUARD."""
    import torch

    n_pairs = len(pairs)
    all_texts = [p[0] for p in pairs] + [p[1] for p in pairs]
    n_tot = len(all_texts)
    encoded = [PB._encode_native_raw(tok, t, max_len=max_len) for t in all_texts]
    lens = np.array([len(s) for s in encoded], dtype=np.int32)
    assert int(lens.min()) >= 2, f"Sequence length < 2 found: {int(lens.min())}"

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id if tok.eos_token_id is not None else 0)
    unique_lidxs = sorted(set(depths_map.values()))
    lidx_to_ds: dict[int, list[int]] = {}
    for d, li in depths_map.items():
        lidx_to_ds.setdefault(li, []).append(d)

    out_mean = {d: np.zeros((n_tot, d_model), dtype=np.float32) for d in depths_map}
    out_last = {d: np.zeros((n_tot, d_model), dtype=np.float32) for d in depths_map}

    captured: dict[int, Any] = {}
    hooks = []
    for li in unique_lidxs:
        def _mk(idx: int):
            def _hk(_m, _i, out):
                h = out[0] if isinstance(out, tuple) else out
                captured[idx] = h.detach()
            return _hk
        hooks.append(layers[li].register_forward_hook(_mk(li)))

    order = sorted(range(n_tot), key=lambda i: len(encoded[i]), reverse=True)
    try:
        with torch.inference_mode():
            for st in range(0, n_tot, batch_size):
                b_idx = order[st : st + batch_size]
                max_b = max(len(encoded[i]) for i in b_idx)
                inp = torch.full((len(b_idx), max_b), int(pad_id), dtype=torch.long, device="cuda:0")
                attn = torch.zeros((len(b_idx), max_b), dtype=torch.long, device="cuda:0")
                for bi, orig_i in enumerate(b_idx):
                    seq = encoded[orig_i]
                    inp[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device="cuda:0")
                    attn[bi, : len(seq)] = 1
                captured.clear()
                _ = model(input_ids=inp, attention_mask=attn, use_cache=False)
                for li in unique_lidxs:
                    H = captured[li].float().cpu().numpy()
                    for bi, orig_i in enumerate(b_idx):
                        L = len(encoded[orig_i])
                        m_vec = H[bi, 1:L, :].mean(axis=0)
                        l_vec = H[bi, L - 1, :]
                        for d in lidx_to_ds[li]:
                            out_mean[d][orig_i] = m_vec
                            out_last[d][orig_i] = l_vec
    finally:
        for h in hooks:
            h.remove()

    pack: dict[str, np.ndarray] = {
        "pos_len": lens[:n_pairs],
        "neg_len": lens[n_pairs:],
    }
    for d in depths_map:
        pm = out_mean[d][:n_pairs]
        nm = out_mean[d][n_pairs:]
        pl = out_last[d][:n_pairs]
        nl = out_last[d][n_pairs:]
        assert np.isfinite(pm).all() and np.isfinite(nm).all() and np.isfinite(pl).all() and np.isfinite(nl).all()
        f_cast = lambda a: a.astype(np.float16) if float(np.abs(a).max()) < 6e4 else a.astype(np.float32)
        pack[f"pos_mean_d{d}"] = f_cast(pm)
        pack[f"neg_mean_d{d}"] = f_cast(nm)
        pack[f"pos_last_d{d}"] = f_cast(pl)
        pack[f"neg_last_d{d}"] = f_cast(nl)
    return pack


def run_extract(args: argparse.Namespace) -> None:
    import torch
    import extract_partb_108_109_110_111_113b_cuda as PB

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    sync_dir: Path | None = args.sync_dir
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    val_items, val_sha = load_val234_items(args.val_json)
    swe_items, swe_sha = load_swesmith_240(args.swe_jsonl)
    val_pairs = [(r["pos"], r["neg"]) for r in val_items]
    swe_pairs = [(r["after"], r["before"]) for r in swe_items]  # pos=after (fixed), neg=before (buggy)!

    models = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else list(ALL_11_MODELS)
    summary: dict[str, Any] = {
        "status": "VAL_AND_SWESMITH_EXTRACT_IN_PROGRESS",
        "authority_ref": "Author's Reply (2026-12-04 ~17:05 PT) Items 2a & 2b",
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "val234_sha256": val_sha,
        "swesmith240_sha256": swe_sha,
        "gpu_name": torch.cuda.get_device_name(0),
        "tf32_matmul": False,
        "tf32_cudnn": False,
        "models": {},
    }
    t0_all = time.time()

    for mk in models:
        spec = ALL_11_SPECS[mk]
        p_val = out_dir / f"val234_states_{mk}.npz"
        p_swe = out_dir / f"swesmith240_states_{mk}.npz"
        if sync_dir is not None and not p_val.exists() and (sync_dir / p_val.name).exists():
            shutil.copyfile(sync_dir / p_val.name, p_val)
        if sync_dir is not None and not p_swe.exists() and (sync_dir / p_swe.name).exists():
            shutil.copyfile(sync_dir / p_swe.name, p_swe)
        if p_val.exists() and p_swe.exists():
            print(f"[SKIP] {mk} already cached", flush=True)
            summary["models"][mk] = {"cached": True}
            continue

        t0 = time.time()
        print(f"\n=== [EXTRACT:{mk}] {spec['hf_id']} (rand={spec['random_init_seed']}) ===", flush=True)
        model = tok = layers = emb_layer = None
        try:
            model, tok, rev = CF._load_model_bf16_any(spec, hf_token)
            layers, emb_layer = CF.find_decoder_layers_and_embed_any(model)
            n_layers = len(layers)
            d_model = int(emb_layer.weight.shape[1])
            d2li = {d: PB._depth_to_layer_idx(n_layers, d) for d in DEPTHS_6}

            # BOS compliance check (Item 84f/85)
            bos_id = tok.bos_token_id
            s0 = PB._encode_native_raw(tok, val_pairs[0][0], max_len=MAX_LEN_VAL)
            bos_meta = {"bos_token_id": int(bos_id) if bos_id is not None else None, "sample0_first_tok": int(s0[0])}

            bs_use = 8 if d_model <= 4096 else 4
            val_pack = _extract_pair_list(model, layers, tok, PB, val_pairs, d2li, d_model, MAX_LEN_VAL, batch_size=bs_use)
            swe_pack = _extract_pair_list(model, layers, tok, PB, swe_pairs, d2li, d_model, MAX_LEN_SWE, batch_size=bs_use)

            meta_common = {
                "model_key": mk,
                "hf_id": spec["hf_id"],
                "hf_revision_sha": rev,
                "group": spec["group"],
                "random_init_seed": spec["random_init_seed"],
                "n_layers": n_layers,
                "d_model": d_model,
                "depths_map": {str(k): int(v) for k, v in d2li.items()},
                "bos_meta": bos_meta,
            }
            np.savez_compressed(
                p_val,
                meta_json=json.dumps({**meta_common, "n_pairs": len(val_items), "data_sha256": val_sha}),
                groups=np.array([r["group"] for r in val_items]),
                subtags=np.array([r["subtag"] for r in val_items]),
                **val_pack,
            )
            np.savez_compressed(
                p_swe,
                meta_json=json.dumps({**meta_common, "n_pairs": len(swe_items), "data_sha256": swe_sha}),
                cls=np.array([r["cls"] for r in swe_items]),
                repo=np.array([r["repo"] for r in swe_items]),
                half=np.array([r["half"] for r in swe_items]),
                changed=np.array([r["changed"] for r in swe_items], dtype=np.int32),
                **swe_pack,
            )
            _sync_file(p_val, sync_dir)
            _sync_file(p_swe, sync_dir)
            el = round(time.time() - t0, 2)
            summary["models"][mk] = {**meta_common, "elapsed_sec": el}
            print(f"  [DONE:{mk}] L={n_layers} d={d_model} val+swe extracted in {el}s", flush=True)
        finally:
            model = tok = layers = emb_layer = None
            gc.collect()
            torch.cuda.empty_cache()
            if args.clear_cache and spec["random_init_seed"] is None:
                _clear_hf_cache_repo(spec["hf_id"])

    summary["status"] = "VAL_AND_SWESMITH_EXTRACT_COMPLETE"
    summary["total_elapsed_sec"] = round(time.time() - t0_all, 2)
    sum_p = out_dir / "val_and_swesmith_extract_summary.json"
    sum_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _sync_file(sum_p, sync_dir)
    flag_p = out_dir / "VAL_SWESMITH_EXTRACT_COMPLETE.flag"
    flag_p.write_text("OK\n", encoding="utf-8")
    _sync_file(flag_p, sync_dir)
    print(f"\n[EXTRACT_ALL_DONE] elapsed={summary['total_elapsed_sec']}s", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# CPU Scoring Helpers: Frozen T1 sec41 Hub + Item 2a (HOUSE ⊥ VAL) + Item 2b (SWE-smith 240)
# ─────────────────────────────────────────────────────────────────────────────

def fit_pca_rms1(X: np.ndarray, k: int = HUB_K) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    Xd = np.asarray(X, dtype=np.float64)
    mu = Xd.mean(axis=0, keepdims=True)
    Xc = Xd - mu
    n, d = Xc.shape
    ke = min(int(k), n - 1, d)
    if d <= n:
        vals, vecs = np.linalg.eigh((Xc.T @ Xc) / float(n))
        V = vecs[:, np.argsort(vals)[::-1][:ke]]
    else:
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        V = vt[:ke].T
    Z = Xc @ V
    rms = max(1e-12, float(np.sqrt(np.mean(Z ** 2))))
    return mu, V, rms, Z / rms


def apply_pca_diff(D: np.ndarray, V: np.ndarray, rms: float) -> np.ndarray:
    """Linearly project difference vectors D = h_pos - h_neg into PCA-k space (mu cancels!)."""
    return (np.asarray(D, dtype=np.float64) @ V) / rms


def fit_procrustes(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    ma, mb = A.mean(0, keepdims=True), B.mean(0, keepdims=True)
    Ac, Bc = A - ma, B - mb
    U, _, Vt = np.linalg.svd(Bc.T @ Ac, full_matrices=False)
    R = U @ Vt
    s = float(np.linalg.norm(Bc, "fro") / max(1e-12, np.linalg.norm(Ac @ R.T, "fro")))
    return ma, mb, R, s


def apply_procrustes(A: np.ndarray, params: tuple[np.ndarray, np.ndarray, np.ndarray, float]) -> np.ndarray:
    ma, mb, R, s = params
    return mb + s * ((np.asarray(A, dtype=np.float64) - ma) @ R.T)


def apply_procrustes_diff(D: np.ndarray, params: tuple[np.ndarray, np.ndarray, np.ndarray, float]) -> np.ndarray:
    _, _, R, s = params
    return s * (np.asarray(D, dtype=np.float64) @ R.T)


def fit_frozen_t1_sec41_hub(
    core_X_hub: dict[str, np.ndarray],
    core_X_onb: dict[str, np.ndarray],
    joiner_X_onb: dict[str, np.ndarray],
    k: int = HUB_K,
    n_iters: int = 10,
) -> dict[str, dict[str, Any]]:
    """Build exact frozen T1 GPA hub strictly on `core_X_hub` (1,400 neutral passages), then onboard
    every non-core model strictly on disjoint `joiner_X_onb` (998 neutral passages) without moving hub!"""
    core_keys = sorted(core_X_hub.keys())
    pcas, Zs = {}, {}
    for mk in core_keys:
        mu, V, rms, Z = fit_pca_rms1(core_X_hub[mk], k)
        pcas[mk] = (mu, V, rms)
        Zs[mk] = Z

    C = Zs[core_keys[0]].copy()
    for _ in range(n_iters):
        al = [apply_procrustes(Zs[mk], fit_procrustes(Zs[mk], C)) for mk in core_keys]
        C = np.mean(al, axis=0)
        C = C - C.mean(0, keepdims=True)
        C = C / max(1e-12, float(np.sqrt(np.mean(C ** 2))))
    hmaps = {mk: fit_procrustes(Zs[mk], C) for mk in core_keys}

    # Project core's disjoint onboarding passages into the FROZEN hub C
    C_onb = np.mean(
        [apply_procrustes(((core_X_onb[mk] - pcas[mk][0]) @ pcas[mk][1]) / pcas[mk][2], hmaps[mk]) for mk in core_keys],
        axis=0,
    )

    out_maps: dict[str, dict[str, Any]] = {}
    for mk in core_keys:
        Z_all = apply_procrustes(Zs[mk], hmaps[mk])
        out_maps[mk] = {
            "role": "hub_core",
            "pca": pcas[mk],
            "proc": hmaps[mk],
            "Z_neut_hub": Z_all,
        }
    for mk, Xj in joiner_X_onb.items():
        if mk in out_maps:
            continue
        mu_j, V_j, rms_j, Z_j = fit_pca_rms1(Xj, k)
        proc_j = fit_procrustes(Z_j, C_onb)
        Z_j_hub = apply_procrustes(Z_j, proc_j)
        # Onboarding quality screen (mean per-item cosine vs C_onb)
        num = np.sum(Z_j_hub * C_onb, axis=1)
        den = np.linalg.norm(Z_j_hub, axis=1) * np.linalg.norm(C_onb, axis=1)
        onb_cos = float(np.mean(num / np.maximum(1e-12, den)))
        out_maps[mk] = {
            "role": "disjoint_onboarded",
            "pca": (mu_j, V_j, rms_j),
            "proc": proc_j,
            "Z_neut_hub": Z_j_hub,
            "onboard_mean_cos": round(onb_cos, 5),
        }
    return out_maps


def map_diffs_to_hub(D_native: np.ndarray, hub_entry: dict[str, Any]) -> np.ndarray:
    _, V, rms = hub_entry["pca"]
    return apply_procrustes_diff(apply_pca_diff(D_native, V, rms), hub_entry["proc"])


def bow_2fold_pair_scores(
    pairs: list[dict[str, Any]], pos_key: str, neg_key: str, splits: list[np.ndarray]
) -> tuple[np.ndarray, float]:
    """Exact unigram BoW word baseline from valence_ctrl234.py returning per-pair mean accuracy across splits."""
    tok_pos = [set(TOKEN_RE.findall(r[pos_key].lower())) for r in pairs]
    tok_neg = [set(TOKEN_RE.findall(r[neg_key].lower())) for r in pairs]
    n = len(pairs)
    pair_hits = np.zeros((len(splits), n), dtype=np.float64)
    for si, fvec in enumerate(splits):
        for test_f in (0, 1):
            tr_idx = np.flatnonzero(fvec != test_f)
            te_idx = np.flatnonzero(fvec == test_f)
            w_cnt: dict[str, float] = {}
            for i in tr_idx:
                pt, nt = tok_pos[i], tok_neg[i]
                for w in pt - nt:
                    w_cnt[w] = w_cnt.get(w, 0.0) + 1.0
                for w in nt - pt:
                    w_cnt[w] = w_cnt.get(w, 0.0) - 1.0
            for i in te_idx:
                sc = sum(w_cnt.get(w, 0.0) for w in tok_pos[i]) - sum(w_cnt.get(w, 0.0) for w in tok_neg[i])
                pair_hits[si, i] = 1.0 if sc > 0 else (0.5 if sc == 0 else 0.0)
    per_pair = pair_hits.mean(axis=0)
    return per_pair, float(per_pair.mean())


def make_setting_splits(settings: list[str], n_splits: int = 20, seed_base: int = 23300) -> list[np.ndarray]:
    uniq = sorted(set(settings))
    splits = []
    for si in range(n_splits):
        rng = np.random.default_rng(seed_base + si)
        perm = rng.permutation(len(uniq))
        f0 = {uniq[j] for j in perm[: len(uniq) // 2]}
        splits.append(np.array([0 if s in f0 else 1 for s in settings], dtype=int))
    return splits


def fold_local_lenres_transform(
    D_tr: np.ndarray, dl_tr: np.ndarray, dlog_tr: np.ndarray, D_te: np.ndarray, dl_te: np.ndarray, dlog_te: np.ndarray
) -> np.ndarray:
    """Remove length slope fitted strictly on fold-local training rows (ZERO test leakage!)."""
    X_tr = np.stack([np.ones(len(dl_tr)), dl_tr, dlog_tr], axis=1)
    coef, _, _, _ = np.linalg.lstsq(X_tr, D_tr, rcond=None)
    return D_te - (dl_te[:, None] * coef[1:2, :] + dlog_te[:, None] * coef[2:3, :])


def house_cat_balanced_dir(D: np.ndarray, cats: np.ndarray) -> np.ndarray:
    uniq = sorted(set(cats.tolist()))
    return unit(np.mean([unit(D[cats == c].mean(axis=0)) for c in uniq], axis=0))


def covariance_matched_null_cos(
    target_u: np.ndarray, Z_cov_source: np.ndarray, n_draws: int = N_RAND_COV, seed: int = SEED_VS
) -> dict[str, Any]:
    """Sample `n_draws` unit vectors matched to the empirical covariance of `Z_cov_source` (`[N, k]`),
    and evaluate cosine similarity against fixed unit vector `target_u` (`[k]`)."""
    Zc = np.asarray(Z_cov_source, dtype=np.float64)
    Zc = Zc - Zc.mean(axis=0, keepdims=True)
    Sigma = (Zc.T @ Zc) / max(1.0, float(len(Zc) - 1))
    vals, vecs = np.linalg.eigh(Sigma)
    vals = np.maximum(vals, 0.0)
    L = vecs * np.sqrt(vals)[None, :]  # Sigma = L @ L.T
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((n_draws, Zc.shape[1])) @ L.T
    G = G / np.maximum(1e-12, np.linalg.norm(G, axis=1, keepdims=True))
    c = G @ unit(target_u)
    return {
        "null_mean": round(float(c.mean()), 5),
        "null_sd": round(float(c.std()), 5),
        "null_abs_mean": round(float(np.abs(c).mean()), 5),
        "null_q95": round(float(np.quantile(c, 0.95)), 5),
        "null_q975": round(float(np.quantile(c, 0.975)), 5),
        "null_q99375": round(float(np.quantile(c, 0.99375)), 5),
        "draws": c,
    }


def eval_fix_cos_vs_target(
    Z_fix: np.ndarray, u_target: np.ndarray, Z_neut_hub: np.ndarray, boot_idx: np.ndarray, seed: int
) -> dict[str, Any]:
    """Exact cosine of `unit(mean(Z_fix))` with `u_target`, 10k pair-bootstrap CI, and 2,000-draw
    covariance-matched random nulls (both neutral-hub-cov and pair-diff-cov matched)."""
    u_t = unit(u_target)
    u_f = unit(Z_fix.mean(axis=0))
    obs = float(np.dot(u_f, u_t))

    # Exact fast 10k pair-bootstrap of cos(mean(Z_fix[b]), u_t)
    # Vectorized in chunks of 1,000 draws to keep RAM tiny
    n_b = boot_idx.shape[0]
    b_cos = np.empty(n_b, dtype=np.float64)
    for st in range(0, n_b, 1000):
        sl = boot_idx[st : st + 1000]  # [B, N]
        m = Z_fix[sl].mean(axis=1)  # [B, k]
        b_cos[st : st + len(sl)] = (m @ u_t) / np.maximum(1e-12, np.linalg.norm(m, axis=1))

    null_neut = covariance_matched_null_cos(u_t, Z_neut_hub, N_RAND_COV, seed)
    null_diff = covariance_matched_null_cos(u_t, Z_fix, N_RAND_COV, seed + 17)
    p_neut = float(np.mean(null_neut["draws"] >= obs))
    p_diff = float(np.mean(null_diff["draws"] >= obs))
    c95 = ci95(b_cos)
    c9875 = ci9875(b_cos)
    # Exceeds covariance-matched random null (both p < 0.05 AND lower 95% CI strictly > null_q95 / 0)
    return {
        "cos": round(obs, 5),
        "ci95": c95,
        "ci9875": c9875,
        "neut_cov_null_sd": null_neut["null_sd"],
        "neut_cov_null_q95": null_neut["null_q95"],
        "neut_cov_null_q975": null_neut["null_q975"],
        "neut_cov_emp_p_onesided": round(p_neut, 5),
        "diff_cov_null_sd": null_diff["null_sd"],
        "diff_cov_null_q95": null_diff["null_q95"],
        "diff_cov_emp_p_onesided": round(p_diff, 5),
        "above_neut_cov_rand_ci95": bool(c95[0] > 0.0 and obs > null_neut["null_q95"] and p_neut < 0.05),
        "above_neut_cov_rand_ci9875": bool(c9875[0] > 0.0 and obs > null_neut["null_q99375"]),
        "above_diff_cov_rand_ci95": bool(c95[0] > 0.0 and obs > null_diff["null_q95"] and p_diff < 0.05),
        "_boot": b_cos,
    }


def run_score(args: argparse.Namespace) -> None:
    t0 = time.time()
    arch_dir: Path = args.arch_dir
    val_items, val_sha = load_val234_items(args.val_json)
    swe_items, swe_sha = load_swesmith_240(args.swe_jsonl)
    hs_pairs, hs_hashes = load_house_self2_with_settings(arch_dir)

    # Neutral passage indices (`gut + proc + chat`, ZERO myth) matching T1 & HOUSE/SELF2!
    p_rows = [json.loads(l) for l in args.passages_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    neut_idx = np.array([i for i, r in enumerate(p_rows) if str(r.get("domain", "")) in ("gut", "proc", "chat")], dtype=np.int64)
    assert len(neut_idx) == 2398, f"Expected 2,398 non-myth passages, got {len(neut_idx)}"
    rng_s = np.random.default_rng(SEED_VS)
    perm_n = rng_s.permutation(len(neut_idx))
    idx_hub = neut_idx[perm_n[:1400]]   # 1,400 passages: frozen T1 5-family base hub
    idx_onb = neut_idx[perm_n[1400:]]   # 998 disjoint passages: joiner onboarding

    # Load bpb reading competence (bits per byte ONLY for cross-tokenizer comparison!)
    bpb_table: dict[str, Any] = {}
    q17_b3_bpb = q17_b1_bpb = None
    if args.nll_json is not None and args.nll_json.exists():
        nll_d = json.loads(args.nll_json.read_text(encoding="utf-8"))
        q17 = nll_d["models"].get("qwen3_1p7b_base", {})
        q17_b3_bpb = q17.get("b3_all_6848", {}).get("bits_per_byte")
        q17_b1_bpb = q17.get("b1_all_2615", {}).get("bits_per_byte")
        for mk, md in nll_d["models"].items():
            b3_bpb = md["b3_all_6848"]["bits_per_byte"]
            b1_bpb = md["b1_all_2615"]["bits_per_byte"]
            s41_bpb = md["sec41_neutral_prose_3598"]["bits_per_byte"]
            bpb_table[mk] = {
                "bpb_b3": round(float(b3_bpb), 4),
                "bpb_b1": round(float(b1_bpb), 4),
                "bpb_sec41": round(float(s41_bpb), 4),
                "pct_worse_b3_vs_qwen3_1p7b": round(100.0 * (b3_bpb - q17_b3_bpb) / q17_b3_bpb, 2) if q17_b3_bpb else None,
                "pct_worse_b1_vs_qwen3_1p7b": round(100.0 * (b1_bpb - q17_b1_bpb) / q17_b1_bpb, 2) if q17_b1_bpb else None,
                "competence_note": (
                    "COMPETENCE-MATCHED CASE (~13% worse than Qwen3-1.7B bpb; ~13% StackExchange/English prose share)"
                    if mk == "deepseek_coder_6p7b_base"
                    else None
                ),
            }

    # Optional role-figure report (for conjunction with locked B3 jung_figures reading)
    role_b3_jung: dict[str, Any] = {}
    role_falsifier_triggered: bool | None = None
    if args.role_report_json is not None and args.role_report_json.exists():
        rr = json.loads(args.role_report_json.read_text(encoding="utf-8"))
        role_falsifier_triggered = bool(rr.get("deciding_verdict", {}).get("falsifier_triggered", False))
        b3_ce = rr.get("b3_results", {}).get("registered_clause_end", {}).get("per_model", {})
        for mk, mv in b3_ce.items():
            role_b3_jung[mk] = {
                "b3_clause_end_jung_gain": mv.get("families", {}).get("jung_figures", {}).get("gain_mean"),
                "b3_clause_end_jung_ci9875": mv.get("families", {}).get("jung_figures", {}).get("gain_ci9875"),
            }

    # Precompute setting-disjoint 20 splits & unigram BoW word baselines!
    house_idx = [i for i, p in enumerate(hs_pairs) if p["cat"] in HS.HOUSE_CATS]
    self2_idx = [i for i, p in enumerate(hs_pairs) if p["cat"] == "self2"]
    house_rows = [hs_pairs[i] for i in house_idx]
    self2_rows = [hs_pairs[i] for i in self2_idx]
    house_cats = np.array([r["cat"] for r in house_rows])
    house_splits = make_setting_splits([r["setting"] for r in house_rows], 20, 23300)
    self2_splits = make_setting_splits([r["setting"] for r in self2_rows], 20, 23400)

    vm_rows = [r for r in val_items if r["group"] == "valence_matched"]
    vm_splits = make_setting_splits([r["setting"] for r in vm_rows], 20, 23500)
    swe_splits_20 = make_setting_splits([r["repo"] for r in swe_items], 20, 23600)
    swe_half_vec = np.array([0 if r["half"].strip().lower() == "a" else 1 for r in swe_items], dtype=int)
    assert int((swe_half_vec == 0).sum()) > 0 and int((swe_half_vec == 1).sum()) > 0, "Empty SWE-smith half split!"
    # Strictly length-preserving SWE-smith mutation subset (4 classes x 30 = 120 pairs: op_change, op_swap, ctrl_invert_if, ctrl_shuffle)
    LEN_PRES_CLS = {"func_pm_ctrl_shuffle", "func_pm_ctrl_invert_if", "func_pm_op_change", "func_pm_op_swap"}
    swe_lenpres_mask = np.array([r["cls"] in LEN_PRES_CLS for r in swe_items], dtype=bool)
    boot_swe_lp = np.random.default_rng(SEED_VS + 199).integers(0, int(swe_lenpres_mask.sum()), size=(N_BOOT, int(swe_lenpres_mask.sum())))

    bow_house_pair, bow_house_mean = bow_2fold_pair_scores(house_rows, "done", "neglected", house_splits)
    bow_self2_pair, bow_self2_mean = bow_2fold_pair_scores(self2_rows, "done", "neglected", self2_splits)
    bow_vm_pair, bow_vm_mean = bow_2fold_pair_scores(vm_rows, "pos", "neg", vm_splits)
    # Polarity verified from eval_rigorous.py:650-651: `before` = clean/fixed working function (pos), `after` = SWE-smith mutated buggy function (neg)!
    bow_swe_pair, bow_swe_mean = bow_2fold_pair_scores(swe_items, "before", "after", [swe_half_vec])
    print(
        f"[BOW BASELINES] HOUSE={bow_house_mean:.4f} | SELF2={bow_self2_mean:.4f} | "
        f"VALENCE_MATCHED={bow_vm_mean:.4f} | SWE_240(halfAB)={bow_swe_mean:.4f}",
        flush=True,
    )

    # Locate sec41 state files for T1 core + all 11 models
    def _find_sec41(mk: str) -> Path:
        for d in (args.codeonly_sec41_dir, args.prose_sec41_dir):
            p = d / f"sec41_states_{mk}.npz"
            if p.exists():
                return p
        raise FileNotFoundError(f"Missing sec41_states_{mk}.npz in {args.codeonly_sec41_dir} / {args.prose_sec41_dir}")

    # Load house_self2, val234, swesmith240 NPZs for all 11 models
    hs_z = {mk: np.load(args.house_dir / f"house_self2_states_{mk}.npz", allow_pickle=True) for mk in ALL_11_MODELS}
    val_z = {mk: np.load(args.val_swe_dir / f"val234_states_{mk}.npz", allow_pickle=True) for mk in ALL_11_MODELS}
    swe_z = {mk: np.load(args.val_swe_dir / f"swesmith240_states_{mk}.npz", allow_pickle=True) for mk in ALL_11_MODELS}

    # Bootstrap indices
    rng_b = np.random.default_rng(SEED_VS + 99)
    boot_house = rng_b.integers(0, len(house_rows), size=(N_BOOT, len(house_rows)))
    boot_vm = rng_b.integers(0, len(vm_rows), size=(N_BOOT, len(vm_rows)))
    boot_swe = rng_b.integers(0, len(swe_items), size=(N_BOOT, len(swe_items)))

    val_groups = val_z[ALL_11_MODELS[0]]["groups"]
    m_sg = val_groups == "sentiment_gen"
    m_ov = val_groups == "outcome_valence"
    m_vm = val_groups == "valence_matched"

    part2a_by_depth: dict[str, Any] = {}
    part2b_by_depth: dict[str, Any] = {}
    t1_hub_onboard_summary: dict[str, Any] = {}

    for d in DEPTHS_6:
        td = time.time()
        # 1. Build FROZEN T1 5-family sec41 hub at depth d (1,400 neutral passages) & onboard joiners on 998 disjoint passages!
        core_hub, core_onb, join_onb = {}, {}, {}
        for mk in T1_HUB_CORE_5:
            z = np.load(_find_sec41(mk))
            X = z[f"tr_word_mean_{d}"].astype(np.float64)
            core_hub[mk] = X[idx_hub]
            core_onb[mk] = X[idx_onb]
        for mk in ALL_11_MODELS:
            if mk in T1_HUB_CORE_5:
                continue
            z = np.load(_find_sec41(mk))
            X = z[f"tr_word_mean_{d}"].astype(np.float64)
            join_onb[mk] = X[idx_onb]
        hub = fit_frozen_t1_sec41_hub(core_hub, core_onb, join_onb, k=HUB_K, n_iters=10)
        t1_hub_onboard_summary[f"d{d}"] = {
            mk: hub[mk].get("onboard_mean_cos", "hub_core") for mk in ALL_11_MODELS
        }

        # 2. Map HOUSE, SELF2, VAL234 (sg, ov, vm), and SWE-smith (mean & last) into the frozen T1 hub for all 11 models!
        Z_house, Z_self2, Z_sg, Z_ov, Z_vm = {}, {}, {}, {}, {}
        Z_swe_mean, Z_swe_last = {}, {}
        D_swe_nat_mean, D_swe_nat_last = {}, {}
        Q_val2, u_house_raw, u_house_p2, u_self2_m, u_vm_m = {}, {}, {}, {}, {}
        dl_h, dlog_h, dl_vm, dlog_vm, dl_swe, dlog_swe = {}, {}, {}, {}, {}, {}

        for mk in ALL_11_MODELS:
            hz, vz, sz = hs_z[mk], val_z[mk], swe_z[mk]
            Dh = hz[f"done_mean_d{d}"][house_idx].astype(np.float64) - hz[f"neg_mean_d{d}"][house_idx].astype(np.float64)
            Ds2 = hz[f"done_mean_d{d}"][self2_idx].astype(np.float64) - hz[f"neg_mean_d{d}"][self2_idx].astype(np.float64)
            Dv = vz[f"pos_mean_d{d}"].astype(np.float64) - vz[f"neg_mean_d{d}"].astype(np.float64)
            # Polarity verified from eval_rigorous.py:650-651: `before` (stored in neg_*) = clean/fixed working function,
            # `after` (stored in pos_*) = SWE-smith mutated buggy function -> fixed - buggy = neg - pos!
            Dsw_m = sz[f"neg_mean_d{d}"].astype(np.float64) - sz[f"pos_mean_d{d}"].astype(np.float64)
            Dsw_l = sz[f"neg_last_d{d}"].astype(np.float64) - sz[f"pos_last_d{d}"].astype(np.float64)

            D_swe_nat_mean[mk] = Dsw_m
            D_swe_nat_last[mk] = Dsw_l

            Z_house[mk] = map_diffs_to_hub(Dh, hub[mk])
            Z_self2[mk] = map_diffs_to_hub(Ds2, hub[mk])
            Zv_h = map_diffs_to_hub(Dv, hub[mk])
            Z_sg[mk], Z_ov[mk], Z_vm[mk] = Zv_h[m_sg], Zv_h[m_ov], Zv_h[m_vm]
            Z_swe_mean[mk] = map_diffs_to_hub(Dsw_m, hub[mk])
            Z_swe_last[mk] = map_diffs_to_hub(Dsw_l, hub[mk])

            Q_val2[mk] = orthonormal_basis([unit(Z_sg[mk].mean(0)), unit(Z_ov[mk].mean(0))])
            u_house_raw[mk] = house_cat_balanced_dir(Z_house[mk], house_cats)
            u_house_p2[mk] = project_out_vec(u_house_raw[mk], Q_val2[mk])
            u_self2_m[mk] = unit(Z_self2[mk].mean(0))
            u_vm_m[mk] = unit(Z_vm[mk].mean(0))

            hl_d = hz["done_len"][house_idx].astype(np.float64)
            hl_n = hz["neg_len"][house_idx].astype(np.float64)
            dl_h[mk] = hl_d - hl_n
            dlog_h[mk] = np.log(np.maximum(1.0, hl_d)) - np.log(np.maximum(1.0, hl_n))

            vl_p = vz["pos_len"][m_vm].astype(np.float64)
            vl_n = vz["neg_len"][m_vm].astype(np.float64)
            dl_vm[mk] = vl_p - vl_n
            dlog_vm[mk] = np.log(np.maximum(1.0, vl_p)) - np.log(np.maximum(1.0, vl_n))

            sl_p = sz["neg_len"].astype(np.float64)  # fixed (`before`) length
            sl_n = sz["pos_len"].astype(np.float64)  # buggy (`after`) length
            dl_swe[mk] = sl_p - sl_n
            dlog_swe[mk] = np.log(np.maximum(1.0, sl_p)) - np.log(np.maximum(1.0, sl_n))

        # ── PART 2a: HOUSE ⊥ VAL (PRIMARY) beyond word baseline + raw HOUSE secondary ──
        per_model_2a: dict[str, Any] = {}
        pair_hits_p2_lr: dict[str, np.ndarray] = {}
        pair_hits_raw_lr: dict[str, np.ndarray] = {}
        pair_hits_vm_lr: dict[str, np.ndarray] = {}

        for mk in ALL_11_MODELS:
            src_prose = [p for p in PROSE_HOUSE_5 if p != mk]
            # Setting-disjoint 20 splits: zero-shot transfer of prose consensus HOUSE ⊥ VAL & raw HOUSE into mk!
            h_p2_raw = np.zeros((20, len(house_rows)), dtype=np.float64)
            h_p2_lr = np.zeros((20, len(house_rows)), dtype=np.float64)
            h_raw_lr = np.zeros((20, len(house_rows)), dtype=np.float64)
            for si, fvec in enumerate(house_splits):
                for tf in (0, 1):
                    tr = np.flatnonzero(fvec != tf)
                    te = np.flatnonzero(fvec == tf)
                    # Source prose consensus direction fitted ONLY on training settings!
                    u_src_raw = unit(np.mean([house_cat_balanced_dir(Z_house[p][tr], house_cats[tr]) for p in src_prose], axis=0))
                    u_src_p2 = unit(np.mean([project_out_vec(house_cat_balanced_dir(Z_house[p][tr], house_cats[tr]), Q_val2[p]) for p in src_prose], axis=0))
                    # Target DOUBLE-orthogonalized HOUSE ⊥ VALENCE_2D (projecting out target's Q_val2 too!)
                    Z_tr_p2 = project_out_rows(Z_house[mk][tr], Q_val2[mk])
                    Z_te_p2 = project_out_rows(Z_house[mk][te], Q_val2[mk])
                    Z_te_p2_lr = fold_local_lenres_transform(Z_tr_p2, dl_h[mk][tr], dlog_h[mk][tr], Z_te_p2, dl_h[mk][te], dlog_h[mk][te])
                    Z_te_raw_lr = fold_local_lenres_transform(Z_house[mk][tr], dl_h[mk][tr], dlog_h[mk][tr], Z_house[mk][te], dl_h[mk][te], dlog_h[mk][te])

                    h_p2_raw[si, te] = ((Z_te_p2 @ u_src_p2) > 0).astype(np.float64)
                    h_p2_lr[si, te] = ((Z_te_p2_lr @ u_src_p2) > 0).astype(np.float64)
                    h_raw_lr[si, te] = ((Z_te_raw_lr @ u_src_raw) > 0).astype(np.float64)

            p_p2_raw = h_p2_raw.mean(axis=0)
            p_p2_lr = h_p2_lr.mean(axis=0)
            p_raw_lr = h_raw_lr.mean(axis=0)
            pair_hits_p2_lr[mk] = p_p2_lr
            pair_hits_raw_lr[mk] = p_raw_lr

            # Zero-shot prose HOUSE ⊥ VAL on zero-overlap VALENCE_MATCHED_60!
            u_prose_p2_all = unit(np.mean([u_house_p2[p] for p in src_prose], axis=0))
            vm_lr_hits = np.zeros((20, len(vm_rows)), dtype=np.float64)
            for si, fvec in enumerate(vm_splits):
                for tf in (0, 1):
                    tr = np.flatnonzero(fvec != tf)
                    te = np.flatnonzero(fvec == tf)
                    Z_te_v = fold_local_lenres_transform(Z_vm[mk][tr], dl_vm[mk][tr], dlog_vm[mk][tr], Z_vm[mk][te], dl_vm[mk][te], dlog_vm[mk][te])
                    vm_lr_hits[si, te] = ((Z_te_v @ u_prose_p2_all) > 0).astype(np.float64)
            p_vm_lr = vm_lr_hits.mean(axis=0)
            pair_hits_vm_lr[mk] = p_vm_lr

            # Within-model split-half cosine of HOUSE ⊥ VAL (double-orth) vs raw HOUSE
            sh_p2_cos, sh_raw_cos = [], []
            for fvec in house_splits:
                f0, f1 = (fvec == 0), (fvec == 1)
                d0_p2 = project_out_vec(house_cat_balanced_dir(Z_house[mk][f0], house_cats[f0]), Q_val2[mk])
                d1_p2 = project_out_vec(house_cat_balanced_dir(Z_house[mk][f1], house_cats[f1]), Q_val2[mk])
                sh_p2_cos.append(float(np.dot(d0_p2, d1_p2)))
                sh_raw_cos.append(float(np.dot(house_cat_balanced_dir(Z_house[mk][f0], house_cats[f0]), house_cat_balanced_dir(Z_house[mk][f1], house_cats[f1]))))

            gain_p2_lr_b = (p_p2_lr - bow_house_pair)[boot_house].mean(axis=1)
            gain_raw_lr_b = (p_raw_lr - bow_house_pair)[boot_house].mean(axis=1)
            gain_vm_lr_b = (p_vm_lr - bow_vm_pair)[boot_vm].mean(axis=1)
            acc_p2_lr_b = p_p2_lr[boot_house].mean(axis=1)

            per_model_2a[mk] = {
                "group": ALL_11_SPECS[mk]["group"],
                "bpb_competence": bpb_table.get(mk),
                "b3_clause_end_jung": role_b3_jung.get(mk),
                "PRIMARY_house_perp_val2_lenres": {
                    "zeroshot_acc": round(float(p_p2_lr.mean()), 5),
                    "zeroshot_acc_ci95": ci95(acc_p2_lr_b),
                    "bow_word_baseline_acc": round(bow_house_mean, 5),
                    "gain_beyond_word_baseline": round(float((p_p2_lr - bow_house_pair).mean()), 5),
                    "gain_beyond_word_ci95": ci95(gain_p2_lr_b),
                    "gain_beyond_word_ci9875": ci9875(gain_p2_lr_b),
                    "zeroshot_acc_unres": round(float(p_p2_raw.mean()), 5),
                    "within_split_half_cos_mean": round(float(np.mean(sh_p2_cos)), 5),
                },
                "PRIMARY_valence_matched_60_lenres": {
                    "zeroshot_acc": round(float(p_vm_lr.mean()), 5),
                    "bow_word_baseline_acc": round(bow_vm_mean, 5),
                    "gain_beyond_word_baseline": round(float((p_vm_lr - bow_vm_pair).mean()), 5),
                    "gain_beyond_word_ci95": ci95(gain_vm_lr_b),
                    "gain_beyond_word_ci9875": ci9875(gain_vm_lr_b),
                },
                "SECONDARY_raw_house_lenres": {
                    "zeroshot_acc": round(float(p_raw_lr.mean()), 5),
                    "gain_beyond_word_baseline": round(float((p_raw_lr - bow_house_pair).mean()), 5),
                    "gain_beyond_word_ci95": ci95(gain_raw_lr_b),
                    "gain_beyond_word_ci9875": ci9875(gain_raw_lr_b),
                    "within_split_half_cos_mean": round(float(np.mean(sh_raw_cos)), 5),
                },
            }

        # Group contrasts vs rand_init_2 on PRIMARY HOUSE ⊥ VAL (both absolute acc & beyond-BoW gain — identical diff!)
        rand_p2 = np.mean([pair_hits_p2_lr[m] for m in ("polycoder_2p7b_randinit", "qwen3_1p7b_randinit")], axis=0)
        pure_p2 = np.mean([pair_hits_p2_lr[m] for m in ("codeparrot_1p5b", "santacoder_1p1b", "polycoder_2p7b")], axis=0)
        ds_p2 = pair_hits_p2_lr["deepseek_coder_6p7b_base"]
        q17_p2 = pair_hits_p2_lr["qwen3_1p7b_base"]

        rand_vm = np.mean([pair_hits_vm_lr[m] for m in ("polycoder_2p7b_randinit", "qwen3_1p7b_randinit")], axis=0)
        pure_vm = np.mean([pair_hits_vm_lr[m] for m in ("codeparrot_1p5b", "santacoder_1p1b", "polycoder_2p7b")], axis=0)
        ds_vm = pair_hits_vm_lr["deepseek_coder_6p7b_base"]

        def _grp_diff(a: np.ndarray, b: np.ndarray, bidx: np.ndarray) -> dict[str, Any]:
            dv = (a - b)[bidx].mean(axis=1)
            c95, c9875 = ci95(dv), ci9875(dv)
            return {
                "mean_a": round(float(a.mean()), 5),
                "mean_b": round(float(b.mean()), 5),
                "diff": round(float((a - b).mean()), 5),
                "ci95": c95,
                "ci9875": c9875,
                "ci95_gt_0": bool(c95[0] > 0.0),
                "ci9875_gt_0": bool(c9875[0] > 0.0),
            }

        part2a_by_depth[f"d{d}"] = {
            "bow_word_baselines": {"house_233": round(bow_house_mean, 5), "valence_matched_60": round(bow_vm_mean, 5)},
            "group_contrasts_PRIMARY_house_perp_val2_lenres": {
                "pure_code_3_minus_rand_init_2": _grp_diff(pure_p2, rand_p2, boot_house),
                "deepseek_coder_minus_rand_init_2": _grp_diff(ds_p2, rand_p2, boot_house),
                "qwen3_1p7b_prose_minus_rand_init_2": _grp_diff(q17_p2, rand_p2, boot_house),
                "pure_code_3_beyond_bow": _grp_diff(pure_p2, bow_house_pair, boot_house),
                "deepseek_coder_beyond_bow": _grp_diff(ds_p2, bow_house_pair, boot_house),
                "qwen3_1p7b_prose_beyond_bow": _grp_diff(q17_p2, bow_house_pair, boot_house),
            },
            "group_contrasts_valence_matched_60": {
                "pure_code_3_minus_rand_init_2": _grp_diff(pure_vm, rand_vm, boot_vm),
                "deepseek_coder_minus_rand_init_2": _grp_diff(ds_vm, rand_vm, boot_vm),
            },
            "per_model": per_model_2a,
        }

        # ── PART 2b: Code-Native 240 SWE-smith Buggy/Fixed Pairs through Frozen T1 sec41 Hub ──
        # Prose consensus HOUSE ⊥ VAL, raw HOUSE, SELF2, and valence_matched in the frozen T1 hub!
        per_model_2b: dict[str, Any] = {}
        sh_boot_by_m: dict[str, np.ndarray] = {}
        cos_hp2_boot_by_m: dict[str, np.ndarray] = {}
        cos_hraw_boot_by_m: dict[str, np.ndarray] = {}

        # Precompute 200 repo-stratified random split-half masks for SWE-smith
        swe_repos = sorted({r["repo"] for r in swe_items})
        rng_sh = np.random.default_rng(SEED_VS + d)
        swe_rand_splits = []
        for _ in range(N_SPLIT_HALF_DRAWS):
            perm_r = rng_sh.permutation(len(swe_repos))
            r0 = {swe_repos[j] for j in perm_r[: len(swe_repos) // 2]}
            swe_rand_splits.append(np.array([r["repo"] in r0 for r in swe_items], dtype=bool))

        for mk in ALL_11_MODELS:
            src_prose = [p for p in PROSE_HOUSE_5 if p != mk]
            u_prose_hp2 = unit(np.mean([u_house_p2[p] for p in src_prose], axis=0))
            u_prose_hraw = unit(np.mean([u_house_raw[p] for p in src_prose], axis=0))
            u_prose_self2 = unit(np.mean([u_self2_m[p] for p in src_prose], axis=0))
            u_prose_vm = unit(np.mean([u_vm_m[p] for p in src_prose], axis=0))

            # (i) Fix direction stability in native space (and hub space), mean_excl_tok0 (primary) & last_token (secondary)
            D_nat = D_swe_nat_mean[mk]
            mA = swe_half_vec == 0
            mB = swe_half_vec == 1
            sh_ab_nat = float(np.dot(unit(D_nat[mA].mean(0)), unit(D_nat[mB].mean(0))))
            sh_ab_hub = float(np.dot(unit(Z_swe_mean[mk][mA].mean(0)), unit(Z_swe_mean[mk][mB].mean(0))))
            sh_ab_last = float(np.dot(unit(D_swe_nat_last[mk][mA].mean(0)), unit(D_swe_nat_last[mk][mB].mean(0))))

            # Length-residualized native split-half A/B
            D_nat_lr_B = fold_local_lenres_transform(D_nat[mA], dl_swe[mk][mA], dlog_swe[mk][mA], D_nat[mB], dl_swe[mk][mB], dlog_swe[mk][mB])
            D_nat_lr_A = fold_local_lenres_transform(D_nat[mB], dl_swe[mk][mB], dlog_swe[mk][mB], D_nat[mA], dl_swe[mk][mA], dlog_swe[mk][mA])
            sh_ab_nat_lr = float(np.dot(unit(D_nat_lr_A.mean(0)), unit(D_nat_lr_B.mean(0))))
            acc_ab_nat = 0.5 * (float(np.mean((D_nat[mB] @ unit(D_nat[mA].mean(0))) > 0)) + float(np.mean((D_nat[mA] @ unit(D_nat[mB].mean(0))) > 0)))
            acc_ab_nat_lr = 0.5 * (float(np.mean((D_nat_lr_B @ unit(D_nat_lr_A.mean(0))) > 0)) + float(np.mean((D_nat_lr_A @ unit(D_nat_lr_B.mean(0))) > 0)))

            # 200 random repo-stratified split-half cosines (native)
            sh_rand_vals = [float(np.dot(unit(D_nat[msk].mean(0)), unit(D_nat[~msk].mean(0)))) for msk in swe_rand_splits]
            sh_rand_mean = float(np.mean(sh_rand_vals))
            sh_rand_sd = float(np.std(sh_rand_vals))

            # Pair-bootstrap on half-A / half-B split-half cosine (fast 2,000-draw paired resamples within A and B)
            rng_bs = np.random.default_rng(SEED_VS + 700 + d)
            iA = np.flatnonzero(mA)
            iB = np.flatnonzero(mB)
            bA = rng_bs.choice(iA, size=(2000, len(iA)), replace=True)
            bB = rng_bs.choice(iB, size=(2000, len(iB)), replace=True)
            sh_b = np.empty(2000, dtype=np.float64)
            Z_m = Z_swe_mean[mk]
            for st in range(0, 2000, 500):
                vA = Z_m[bA[st : st + 500]].mean(axis=1)
                vB = Z_m[bB[st : st + 500]].mean(axis=1)
                sh_b[st : st + len(vA)] = np.sum(vA * vB, axis=1) / np.maximum(1e-12, np.linalg.norm(vA, axis=1) * np.linalg.norm(vB, axis=1))
            sh_boot_by_m[mk] = sh_b

            # (ii) Hub alignment of SWE-smith fix direction with prose HOUSE ⊥ VAL, raw HOUSE, SELF2, valence_matched
            Z_hub_neut = hub[mk]["Z_neut_hub"]
            # Length-residualized SWE-smith fix diffs in hub space (residualized globally for the mean vector check)
            X_len = np.stack([np.ones(len(swe_items)), dl_swe[mk], dlog_swe[mk]], axis=1)
            c_lr, _, _, _ = np.linalg.lstsq(X_len, Z_m, rcond=None)
            Z_m_lr = Z_m - (dl_swe[mk][:, None] * c_lr[1:2, :] + dlog_swe[mk][:, None] * c_lr[2:3, :])

            al_hp2 = eval_fix_cos_vs_target(Z_m, u_prose_hp2, Z_hub_neut, boot_swe, SEED_VS + d * 10 + 1)
            al_hp2_lr = eval_fix_cos_vs_target(Z_m_lr, u_prose_hp2, Z_hub_neut, boot_swe, SEED_VS + d * 10 + 2)
            al_hraw = eval_fix_cos_vs_target(Z_m, u_prose_hraw, Z_hub_neut, boot_swe, SEED_VS + d * 10 + 3)
            al_self2 = eval_fix_cos_vs_target(Z_m, u_prose_self2, Z_hub_neut, boot_swe, SEED_VS + d * 10 + 4)
            al_vm = eval_fix_cos_vs_target(Z_m, u_prose_vm, Z_hub_neut, boot_swe, SEED_VS + d * 10 + 5)
            al_hp2_last = eval_fix_cos_vs_target(Z_swe_last[mk], u_prose_hp2, Z_hub_neut, boot_swe, SEED_VS + d * 10 + 6)
            # Strictly length-preserving 120-pair subset (`op_change/op_swap/ctrl_invert_if/ctrl_shuffle`, zero deletion confound!)
            Z_m_lp = Z_m[swe_lenpres_mask]
            D_nat_lp = D_nat[swe_lenpres_mask]
            mA_lp = mA[swe_lenpres_mask]
            mB_lp = mB[swe_lenpres_mask]
            sh_ab_lenpres = float(np.dot(unit(D_nat_lp[mA_lp].mean(0)), unit(D_nat_lp[mB_lp].mean(0))))
            al_hp2_lp = eval_fix_cos_vs_target(Z_m_lp, u_prose_hp2, Z_hub_neut, boot_swe_lp, SEED_VS + d * 10 + 7)
            al_hraw_lp = eval_fix_cos_vs_target(Z_m_lp, u_prose_hraw, Z_hub_neut, boot_swe_lp, SEED_VS + d * 10 + 8)
            al_self2_lp = eval_fix_cos_vs_target(Z_m_lp, u_prose_self2, Z_hub_neut, boot_swe_lp, SEED_VS + d * 10 + 9)

            cos_hp2_boot_by_m[mk] = al_hp2.pop("_boot")
            al_hp2_lr.pop("_boot")
            cos_hraw_boot_by_m[mk] = al_hraw.pop("_boot")
            al_self2.pop("_boot")
            al_vm.pop("_boot")
            al_hp2_last.pop("_boot")
            al_hp2_lp.pop("_boot")
            al_hraw_lp.pop("_boot")
            al_self2_lp.pop("_boot")

            per_model_2b[mk] = {
                "group": ALL_11_SPECS[mk]["group"],
                "bpb_competence": bpb_table.get(mk),
                "b3_clause_end_jung": role_b3_jung.get(mk),
                "fix_direction_existence": {
                    "split_half_AB_cos_native": round(sh_ab_nat, 5),
                    "split_half_AB_cos_native_lenres": round(sh_ab_nat_lr, 5),
                    "split_half_AB_cos_native_lenpres120": round(sh_ab_lenpres, 5),
                    "split_half_AB_cos_hub": round(sh_ab_hub, 5),
                    "split_half_AB_cos_hub_ci95": ci95(sh_b),
                    "split_half_AB_cos_last_tok": round(sh_ab_last, 5),
                    "repo_stratified_200_split_half_mean": round(sh_rand_mean, 5),
                    "repo_stratified_200_split_half_sd": round(sh_rand_sd, 5),
                    "oos_pair_acc_native": round(acc_ab_nat, 5),
                    "oos_pair_acc_native_lenres": round(acc_ab_nat_lr, 5),
                    "code_bow_word_baseline": round(bow_swe_mean, 5),
                    "exceeds_0p5_bar": bool(sh_ab_nat > 0.5 and sh_rand_mean > 0.5),
                },
                "hub_alignment_with_prose": {
                    "PRIMARY_cos_with_prose_HOUSE_perp_VAL": al_hp2,
                    "PRIMARY_cos_with_prose_HOUSE_perp_VAL_lenres": al_hp2_lr,
                    "PRIMARY_cos_with_prose_HOUSE_perp_VAL_lenpres120": al_hp2_lp,
                    "SECONDARY_cos_with_prose_HOUSE_raw": al_hraw,
                    "SECONDARY_cos_with_prose_HOUSE_raw_lenpres120": al_hraw_lp,
                    "SECONDARY_cos_with_prose_SELF2": al_self2,
                    "SECONDARY_cos_with_prose_SELF2_lenpres120": al_self2_lp,
                    "SECONDARY_cos_with_prose_valence_matched": al_vm,
                    "SECONDARY_last_tok_cos_with_prose_HOUSE_perp_VAL": al_hp2_last,
                },
            }

        # Group-level contrasts for Part 2b (pure_code_3 & deepseek_coder vs rand_init_2)
        rand_sh = 0.5 * (sh_boot_by_m["polycoder_2p7b_randinit"] + sh_boot_by_m["qwen3_1p7b_randinit"])
        pure_sh = np.mean([sh_boot_by_m[m] for m in ("codeparrot_1p5b", "santacoder_1p1b", "polycoder_2p7b")], axis=0)
        ds_sh = sh_boot_by_m["deepseek_coder_6p7b_base"]

        pure_hp2_b = np.mean([cos_hp2_boot_by_m[m] for m in ("codeparrot_1p5b", "santacoder_1p1b", "polycoder_2p7b")], axis=0)
        ds_hp2_b = cos_hp2_boot_by_m["deepseek_coder_6p7b_base"]
        rand_hp2_b = 0.5 * (cos_hp2_boot_by_m["polycoder_2p7b_randinit"] + cos_hp2_boot_by_m["qwen3_1p7b_randinit"])

        pure_hraw_b = np.mean([cos_hraw_boot_by_m[m] for m in ("codeparrot_1p5b", "santacoder_1p1b", "polycoder_2p7b")], axis=0)
        ds_hraw_b = cos_hraw_boot_by_m["deepseek_coder_6p7b_base"]

        pure_sh_ok = bool(
            np.mean([per_model_2b[m]["fix_direction_existence"]["repo_stratified_200_split_half_mean"] for m in ("codeparrot_1p5b", "santacoder_1p1b", "polycoder_2p7b")]) > 0.5
            and float(np.quantile(pure_sh - rand_sh, 0.025)) > 0.0
        )
        ds_sh_ok = bool(
            per_model_2b["deepseek_coder_6p7b_base"]["fix_direction_existence"]["exceeds_0p5_bar"]
            and float(np.quantile(ds_sh - rand_sh, 0.025)) > 0.0
        )
        pure_align_hp2 = bool(float(np.quantile(pure_hp2_b, 0.025)) > 0.0 and float(np.quantile(pure_hp2_b - rand_hp2_b, 0.025)) > 0.0)
        ds_align_hp2 = bool(per_model_2b["deepseek_coder_6p7b_base"]["hub_alignment_with_prose"]["PRIMARY_cos_with_prose_HOUSE_perp_VAL"]["above_neut_cov_rand_ci95"])
        ds_align_hraw = bool(per_model_2b["deepseek_coder_6p7b_base"]["hub_alignment_with_prose"]["SECONDARY_cos_with_prose_HOUSE_raw"]["above_neut_cov_rand_ci95"])

        part2b_by_depth[f"d{d}"] = {
            "group_summary": {
                "pure_code_3_split_half_minus_rand_ci95": ci95(pure_sh - rand_sh),
                "pure_code_3_fix_dir_exists": pure_sh_ok,
                "deepseek_coder_split_half_minus_rand_ci95": ci95(ds_sh - rand_sh),
                "deepseek_coder_fix_dir_exists": ds_sh_ok,
                "pure_code_3_cos_prose_HOUSE_perp_VAL_mean": round(float(np.mean([per_model_2b[m]["hub_alignment_with_prose"]["PRIMARY_cos_with_prose_HOUSE_perp_VAL"]["cos"] for m in ("codeparrot_1p5b", "santacoder_1p1b", "polycoder_2p7b")])), 5),
                "pure_code_3_cos_prose_HOUSE_perp_VAL_ci95": ci95(pure_hp2_b),
                "pure_code_3_cos_prose_HOUSE_raw_ci95": ci95(pure_hraw_b),
                "deepseek_coder_cos_prose_HOUSE_perp_VAL": per_model_2b["deepseek_coder_6p7b_base"]["hub_alignment_with_prose"]["PRIMARY_cos_with_prose_HOUSE_perp_VAL"]["cos"],
                "deepseek_coder_cos_prose_HOUSE_perp_VAL_ci95": ci95(ds_hp2_b),
                "deepseek_coder_cos_prose_HOUSE_raw_ci95": ci95(ds_hraw_b),
                "pure_code_3_triggers_completion_is_structural_part": bool(pure_sh_ok and pure_align_hp2),
                "deepseek_coder_triggers_completion_is_structural_part_perp_val": bool(ds_sh_ok and ds_align_hp2),
                "deepseek_coder_triggers_completion_is_structural_part_raw": bool(ds_sh_ok and ds_align_hraw),
            },
            "per_model": per_model_2b,
        }

        print(
            f"[d{d:02d}] 2a HOUSE⊥VAL(lr): pure={pure_p2.mean():.3f}(d_bow={pure_p2.mean()-bow_house_mean:+.3f}) "
            f"ds={ds_p2.mean():.3f} q17={q17_p2.mean():.3f} rand={rand_p2.mean():.3f} | "
            f"2b SWE-240 fix_sh: pure={np.mean([per_model_2b[m]['fix_direction_existence']['repo_stratified_200_split_half_mean'] for m in ('codeparrot_1p5b','santacoder_1p1b','polycoder_2p7b')]):.3f} "
            f"ds={per_model_2b['deepseek_coder_6p7b_base']['fix_direction_existence']['repo_stratified_200_split_half_mean']:.3f} | "
            f"cos(fix, HOUSE⊥VAL): pure={part2b_by_depth[f'd{d}']['group_summary']['pure_code_3_cos_prose_HOUSE_perp_VAL_mean']:+.3f} "
            f"ds={per_model_2b['deepseek_coder_6p7b_base']['hub_alignment_with_prose']['PRIMARY_cos_with_prose_HOUSE_perp_VAL']['cos']:+.3f} "
            f"q17={per_model_2b['qwen3_1p7b_base']['hub_alignment_with_prose']['PRIMARY_cos_with_prose_HOUSE_perp_VAL']['cos']:+.3f} ({time.time()-td:.1f}s)",
            flush=True,
        )

    report = {
        "status": "EXPLORATORY_CODEONLY_VAL_AND_SWESMITH_COMPLETE",
        "authority_ref": "Author's Reply (2026-12-04 ~17:05 PT) Items 2a & 2b (and Item 3 bpb competence)",
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "data_hashes": {"val234": val_sha, "swesmith_240": swe_sha, **hs_hashes},
        "t1_frozen_sec41_hub_core": list(T1_HUB_CORE_5),
        "t1_hub_split": {"n_hub_neutral_passages": 1400, "n_disjoint_onboard_neutral_passages": 998, "hub_k": HUB_K},
        "t1_hub_onboard_cos_summary": t1_hub_onboard_summary,
        "reading_competence_bpb_only": bpb_table,
        "role_falsifier_b3_clause_end_jung_ref": {
            "falsifier_triggered": role_falsifier_triggered,
            "per_model_jung_gain": role_b3_jung,
        },
        "locked_reading_item2b": (
            "'completion is structural' if pure_code_3 or deepseek-coder show a stable fix direction "
            "(split-half > 0.5 and above rand_init_2) that aligns with prose-model HOUSE above covariance-matched "
            "random (CI > 0), while their role-figure gain stays near zero."
        ),
        "item2a_house_perp_val_and_raw_by_depth": part2a_by_depth,
        "item2b_swesmith_240_by_depth": part2b_by_depth,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[SCORE_DONE] {args.out_json.name} sha={sha256_file(args.out_json)[:12]} elapsed={report['elapsed_sec']}s", flush=True)


def run_self_test(args: argparse.Namespace) -> None:
    print("=== Running Code-Only VAL234 + SWE-smith 240 --mode self_test (CPU only) ===")
    assert hasattr(CF, "_load_model_bf16_any") and hasattr(CF, "find_decoder_layers_and_embed_any")
    rng = np.random.default_rng(SEED_VS)

    # 1. Verify HOUSE ⊥ VALENCE_2D removes valence completely while preserving orthogonal completion signal
    N, D = 200, 48
    u_val1 = unit(rng.standard_normal(D))
    u_val2 = project_out_vec(rng.standard_normal(D), orthonormal_basis([u_val1]))
    Q_v = orthonormal_basis([u_val1, u_val2])
    u_comp = project_out_vec(rng.standard_normal(D), Q_v)
    u_h_raw = unit(0.8 * u_val1 + 0.6 * u_comp)
    u_h_p2 = project_out_vec(u_h_raw, Q_v)
    assert abs(float(np.dot(u_h_p2, u_val1))) < 1e-12 and abs(float(np.dot(u_h_p2, u_val2))) < 1e-12
    assert float(np.dot(u_h_p2, u_comp)) > 0.999999
    print("  [PASS] Exact HOUSE ⊥ VALENCE_2D projection verified")

    # 2. Verify frozen T1 hub onboarding + covariance-matched random null cleanly distinguishes planted positive vs null
    N_hub, N_onb, k = 300, 200, 24
    Z_true_hub = rng.standard_normal((N_hub, k))
    Z_true_onb = rng.standard_normal((N_onb, k))
    core_hub, core_onb = {}, {}
    Qs = {}
    for mk in ("c1", "c2", "c3", "c4"):
        Qm, _ = np.linalg.qr(rng.standard_normal((D, k)))
        Qs[mk] = Qm
        core_hub[mk] = Z_true_hub @ Qm.T + rng.standard_normal((N_hub, D)) * 0.05
        core_onb[mk] = Z_true_onb @ Qm.T + rng.standard_normal((N_onb, D)) * 0.05
    Qj, _ = np.linalg.qr(rng.standard_normal((D, k)))
    join_onb = {"code_m": Z_true_onb @ Qj.T + rng.standard_normal((N_onb, D)) * 0.05}
    hub = fit_frozen_t1_sec41_hub(core_hub, core_onb, join_onb, k=k, n_iters=6)
    assert hub["code_m"]["onboard_mean_cos"] > 0.95, hub["code_m"]["onboard_mean_cos"]

    # Plant aligned fix direction & orthogonal null direction
    z_house = unit(rng.standard_normal(k))
    u_house_hub = unit(map_diffs_to_hub((z_house[None, :] @ Qs["c1"].T), hub["c1"])[0])
    D_fix_pos = (z_house[None, :] * 1.5 + rng.standard_normal((120, k)) * 0.6) @ Qj.T
    D_fix_null = rng.standard_normal((120, k)) @ Qj.T
    Z_pos_h = map_diffs_to_hub(D_fix_pos, hub["code_m"])
    Z_null_h = map_diffs_to_hub(D_fix_null, hub["code_m"])
    b_idx = rng.integers(0, 120, size=(1000, 120))
    r_pos = eval_fix_cos_vs_target(Z_pos_h, u_house_hub, hub["code_m"]["Z_neut_hub"], b_idx, 11)
    r_null = eval_fix_cos_vs_target(Z_null_h, u_house_hub, hub["code_m"]["Z_neut_hub"], b_idx, 12)
    assert r_pos["above_neut_cov_rand_ci95"] and r_pos["cos"] > 0.85, r_pos
    assert not r_null["above_neut_cov_rand_ci95"] and abs(r_null["cos"]) < 0.45, r_null
    print(f"  [PASS] Frozen T1 hub onboarding (cos={hub['code_m']['onboard_mean_cos']:.4f}) & cov-matched null verified (pos={r_pos['cos']:+.4f}, null={r_null['cos']:+.4f})")

    # 3. Real-data loader check for valence_ctrl234_data.json if present
    if args.val_json.exists():
        vi, _ = load_val234_items(args.val_json)
        assert len(vi) == 160
        print(f"  [PASS] Real valence_ctrl234_data.json loaded cleanly (n={len(vi)})")
    if args.swe_jsonl is not None and args.swe_jsonl.exists():
        si, _ = load_swesmith_240(args.swe_jsonl)
        assert len(si) == 240
        print(f"  [PASS] Real swe_code_240.jsonl loaded cleanly (n={len(si)})")
    print("SELF_TEST_ALL_PASSED_OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Code-Only VAL234 (HOUSE ⊥ VAL) & SWE-smith 240 Buggy/Fixed Test")
    ap.add_argument("--mode", required=True, choices=("self_test", "extract", "score"))
    ap.add_argument("--val-json", type=Path, default=Path("bench/archetypes/selfshape/valence_ctrl234_data.json"))
    ap.add_argument("--swe-jsonl", type=Path, default=Path("/tmp/swe_code_240.jsonl"))
    ap.add_argument("--arch-dir", type=Path, default=Path("bench/archetypes"))
    ap.add_argument("--passages-jsonl", type=Path, default=Path("/tmp/passages.jsonl"))
    ap.add_argument("--house-dir", type=Path, default=Path("/tmp/item133_codeonly_states/house_self2"))
    ap.add_argument("--val-swe-dir", type=Path, default=Path("/tmp/item133_codeonly_states/val_and_swesmith"))
    ap.add_argument("--codeonly-sec41-dir", type=Path, default=Path("/tmp/item133_codeonly_states/sec41_states"))
    ap.add_argument("--prose-sec41-dir", type=Path, default=Path("/tmp/sec41_states"))
    ap.add_argument("--nll-json", type=Path, default=Path("/tmp/item133_codeonly_states/codeonly_nll_competence.json"))
    ap.add_argument("--role-report-json", type=Path, default=None)
    ap.add_argument("--models", type=str, default="")
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/val_swe_out"))
    ap.add_argument("--sync-dir", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=Path("/tmp/exploratory_codeonly_val_and_swesmith_report.json"))
    ap.add_argument("--clear-cache", action="store_true")
    args = ap.parse_args()
    if args.mode == "self_test":
        run_self_test(args)
    elif args.mode == "extract":
        run_extract(args)
    else:
        run_score(args)


if __name__ == "__main__":
    main()
