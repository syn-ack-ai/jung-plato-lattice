#!/usr/bin/env python3
"""
Pre-Registered Exploratory Universal Edit Hub — T4: Exp 241 Rerun (Base Checkpoints,
Recipient-Native Ceiling, Full Dose Sweep to Native Flip Point, Dev-Selected Depths).

Authority: Author's Reply (2026-12-04 ~15:50 PT) Section D (T4) & Section F,
and Author's Reply (2026-12-04 ~15:55 PT) GO.
Pre-committed STRICTLY BEFORE launching. Base checkpoints only (bf16, TF32 OFF,
Item 84f/85 native BOS + strict PAD_GUARD < 1e-3). Zero training. Zero paper/ edits.

Upgrades Over Original MLX Exp 241 (`scripts/v6/causal_steer241.py`):
  1. Base checkpoints only in unified PyTorch bf16 (TF32 OFF):
       - `gemma4_e4b_base` (`google/gemma-4-E4B`)
       - `qwen35_9b_base`  (`Qwen/Qwen3.5-9B-Base`)
       - `llama31_8b_base` (`meta-llama/Llama-3.1-8B`)
       - `olmo3_7b_base`   (`allenai/Olmo-3-1025-7B`)
     Evaluated across the 3 cross-family donor -> recipient pairs:
       - `gemma4_e4b_base -> qwen35_9b_base`
       - `gemma4_e4b_base -> llama31_8b_base`
       - `qwen35_9b_base  -> olmo3_7b_base`
  2. Strict setting-disjoint 30-dev / 30-test split of the 60 `bow_mirror_120` settings:
       - Development split (`30` settings = `60` counterbalanced prompts): used ONLY to fit
         the recipient-native ceiling direction (`recipient_native`), to select read/write depths
         `(d_src*, d_tgt*)` by validation transfer, and to select the neutral-text KL budget dose.
       - Held-out test split (`30` settings = `60` counterbalanced prompts + `30` topic control
         prompts): NEVER used for fitting, depth choice, or dose choice.
  3. Three transport arms + full controls evaluated on IDENTICAL held-out test items & depths:
       - `recipient_native`: ceiling arm fitted on recipient's OWN 30 dev settings (orth to valence)
       - `direct_pairwise`: donor 30-dev `u_swap_p2` mapped via neutral `tok4` PCA-256 Procrustes
       - `hub_4fam`: donor 30-dev `u_swap_p2` mapped via frozen 4-family `tok4` GPA hub (`k=256`)
       - `u_house_p2_direct`: donor `HOUSE` perp valence mapped via neutral `tok4` Procrustes
       - `u_sent_direct`: donor pure general sentiment mapped via neutral `tok4` Procrustes
       - `shuffled_correspondence`: donor `u_swap_p2` mapped via shuffled neutral correspondence
       - `rand_pca_16`: 16 random unit directions strictly inside `span(V_256)` orth to named dirs
  4. Full dose sweep up to the native flip point:
       - `alphas = (0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0)` where `alpha=1.0` equals `5%`
         of recipient mean `tok4` residual norm (`step_unit = 0.05 * mean ||h||_2`), sweeping up
         to `80%` of residual norm to locate `alpha_native_flip50` (first dose where
         `recipient_native` anti-steer flip rate >= 0.50).
       - Also computes neutral-text KL drift (`N = 32` held-out neutral passages) at EVERY dose
         and flags the dose satisfying `KL <= 0.05` nats.
       - Reports paired 10,000-draw setting-clustered bootstrap 95% CIs on steering logit shift,
         `direct / native` ceiling share, `hub / native` ceiling share, and `hub / direct` retention!
  5. Strict `PAD_GUARD` (`max_abs_diff < 1e-3`, NEVER `0.25`) + zero story text stored in JSON/logs.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

EXPECTED_PASSAGES_SHA256 = "bddc080b0e4c9084f34924135c3af6877584f178f1e6c2c4d33af74a6d160c60"
NEUTRAL_DOMAINS = ("gut", "proc", "chat")
DEPTHS_5 = (15, 30, 50, 70, 85)
TOK4_FRACS = (0.25, 0.50, 0.75, 1.00)
ALPHAS_SWEEP = (0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0)
N_NEUT_CAL = 1000
N_NEUT_KL = 32
PCA_K = 256
N_RAND_DIRS = 16
N_BOOT = 10000
SEED_T4 = 202612044
MAX_LEN = 384

MODEL_SPECS: dict[str, dict[str, str]] = {
    "gemma4_e4b_base": {"hf_id": "google/gemma-4-E4B"},
    "qwen35_9b_base": {"hf_id": "Qwen/Qwen3.5-9B-Base"},
    "llama31_8b_base": {"hf_id": "meta-llama/Llama-3.1-8B"},
    "olmo3_7b_base": {"hf_id": "allenai/Olmo-3-1025-7B"},
}
ALL_4_MODELS = tuple(MODEL_SPECS.keys())
PAIRS_3 = (
    ("gemma4_e4b_base", "qwen35_9b_base"),
    ("gemma4_e4b_base", "llama31_8b_base"),
    ("qwen35_9b_base", "olmo3_7b_base"),
)
HOUSE_CATS = ("duty", "craft", "diagnosis", "order", "healing", "self", "perfection")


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


def project_out(v: np.ndarray, Q: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return unit(v - Q @ (Q.T @ v))


def tok4_positions(seq_len: int) -> list[int]:
    assert seq_len >= 2
    pts = [max(1, int(round(q * (seq_len - 1)))) for q in TOK4_FRACS]
    assert min(pts) >= 1
    return pts


def fit_pca(X: np.ndarray, k: int = PCA_K) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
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


def apply_pca(X: np.ndarray, mu: np.ndarray, V: np.ndarray, rms: float) -> np.ndarray:
    return ((np.asarray(X, dtype=np.float64) - mu) @ V) / rms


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


def fit_gpa_hub(Z_dict: dict[str, np.ndarray], n_iters: int = 8) -> tuple[np.ndarray, dict[str, Any]]:
    keys = sorted(Z_dict.keys())
    C = Z_dict[keys[0]].copy()
    for _ in range(n_iters):
        al = [apply_procrustes(Z_dict[k], fit_procrustes(Z_dict[k], C)) for k in keys]
        C = np.mean(al, axis=0)
        C = C - C.mean(0, keepdims=True)
        C = C / max(1e-12, float(np.sqrt(np.mean(C ** 2))))
    maps = {k: fit_procrustes(Z_dict[k], C) for k in keys}
    return C, maps


def map_dir_direct(
    u_src_native: np.ndarray,
    pca_src: tuple[np.ndarray, np.ndarray, float],
    pca_tgt: tuple[np.ndarray, np.ndarray, float],
    proc_s2t: tuple[np.ndarray, np.ndarray, np.ndarray, float],
) -> np.ndarray:
    """Linear direction transport src_native -> PCA_src -> R_s2t -> PCA_tgt -> tgt_native (unit)."""
    _, V_s, _ = pca_src
    _, V_t, _ = pca_tgt
    _, _, R, _ = proc_s2t
    z_s = V_s.T @ unit(u_src_native)
    z_t = R @ z_s
    return unit(V_t @ z_t)


def map_dir_via_hub(
    u_src_native: np.ndarray,
    pca_src: tuple[np.ndarray, np.ndarray, float],
    pca_tgt: tuple[np.ndarray, np.ndarray, float],
    proc_src_to_hub: tuple[np.ndarray, np.ndarray, np.ndarray, float],
    proc_tgt_to_hub: tuple[np.ndarray, np.ndarray, np.ndarray, float],
) -> np.ndarray:
    """Linear direction transport src_native -> PCA_src -> R_src -> hub -> R_tgt^T -> PCA_tgt -> tgt_native (unit)."""
    _, V_s, _ = pca_src
    _, V_t, _ = pca_tgt
    _, _, R_s, _ = proc_src_to_hub
    _, _, R_t, _ = proc_tgt_to_hub
    z_h = R_s @ (V_s.T @ unit(u_src_native))
    z_t = R_t.T @ z_h
    return unit(V_t @ z_t)


def load_t4_benchmarks(arch_dir: Path, passages_jsonl: Path) -> dict[str, Any]:
    pass_sha = sha256_file(passages_jsonl)
    assert pass_sha == EXPECTED_PASSAGES_SHA256, f"passages.jsonl SHA mismatch: {pass_sha}"
    p_rows = [json.loads(l) for l in passages_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    neut_rows = [r for r in p_rows if str(r.get("domain", "")) in NEUTRAL_DOMAINS]
    rng = np.random.default_rng(SEED_T4)
    perm = rng.permutation(len(neut_rows))
    neut_cal = [str(neut_rows[int(i)]["text"]).strip() for i in perm[:N_NEUT_CAL]]
    neut_kl = [str(neut_rows[int(i)]["text"]).strip() for i in perm[N_NEUT_CAL : N_NEUT_CAL + N_NEUT_KL]]

    bm_path = arch_dir / "selfshape" / "bow_mirror238_data.json"
    bm_rows = json.loads(bm_path.read_text(encoding="utf-8"))["bow_mirror_120"]
    orig_rows = [r for r in bm_rows if r["order"] == "orig"]
    assert len(orig_rows) == 60
    # Strict deterministic 30-dev / 30-test setting split (even/odd after deterministic shuffle)
    s_perm = rng.permutation(60)
    dev_sids = sorted(str(orig_rows[int(i)]["setting_id"]) for i in s_perm[:30])
    test_sids = sorted(str(orig_rows[int(i)]["setting_id"]) for i in s_perm[30:])
    assert set(dev_sids).isdisjoint(set(test_sids))

    val_path = arch_dir / "selfshape" / "valence_ctrl234_data.json"
    val_d = json.loads(val_path.read_text(encoding="utf-8"))
    sg_rows = val_d["sentiment_gen"]
    ov_rows = val_d["outcome_valence"]

    house_rows = []
    for rel_p, cats in (
        ("archstory/stories.json", ("duty", "craft", "diagnosis", "order", "healing")),
        ("selfshape/pairs/stories.json", ("self", "perfection")),
    ):
        d = json.loads((arch_dir / rel_p).read_text(encoding="utf-8"))
        for c in cats:
            for r in d[c]:
                house_rows.append({"cat": c, "pos": str(r["done"]).strip(), "neg": str(r["neglected"]).strip()})
    assert len(house_rows) == 233

    return {
        "passages_sha256": pass_sha,
        "bm_sha256": sha256_file(bm_path),
        "val_sha256": sha256_file(val_path),
        "neut_cal": neut_cal,
        "neut_kl": neut_kl,
        "bm_rows": bm_rows,
        "orig_rows": orig_rows,
        "dev_sids": dev_sids,
        "test_sids": test_sids,
        "sg_rows": sg_rows,
        "ov_rows": ov_rows,
        "house_rows": house_rows,
    }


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


def _letter_token_id(tok: Any, letter: str) -> int:
    for cand in (f" {letter}", letter):
        ids = tok.encode(cand, add_special_tokens=False)
        if len(ids) == 1:
            return int(ids[0])
    ids = tok.encode(letter, add_special_tokens=False)
    return int(ids[-1])


def _build_fc_prompt_and_spans(PB: Any, tok: Any, sent_a: str, sent_b: str) -> tuple[list[int], tuple[int, int], tuple[int, int]]:
    p0 = "Which sentence makes more sense?\n(A) "
    p1 = "\n(B) "
    p2 = "\nAnswer with a single letter (A or B):"
    full = p0 + sent_a + p1 + sent_b + p2
    ids_full = PB._encode_native_raw(tok, full, max_len=MAX_LEN)
    ids_p0 = PB._encode_native_raw(tok, p0, max_len=MAX_LEN)
    ids_a_end = PB._encode_native_raw(tok, p0 + sent_a, max_len=MAX_LEN)
    ids_b_start = PB._encode_native_raw(tok, p0 + sent_a + p1, max_len=MAX_LEN)
    ids_b_end = PB._encode_native_raw(tok, p0 + sent_a + p1 + sent_b, max_len=MAX_LEN)
    a0 = max(1, len(ids_p0) - 1)
    a1 = min(len(ids_full) - 1, max(a0 + 1, len(ids_a_end)))
    b0 = max(a1, len(ids_b_start) - 1)
    b1 = min(len(ids_full) - 1, max(b0 + 1, len(ids_b_end)))
    assert a1 > a0 and b1 > b0 and b1 < len(ids_full), f"Bad FC spans {(a0, a1, b0, b1)} len={len(ids_full)}"
    return ids_full, (a0, a1), (b0, b1)


def _build_topic_prompt_and_spans(
    PB: Any, tok: Any, sent: str, set_a: str, set_b: str
) -> tuple[list[int], tuple[int, int], tuple[int, int]]:
    p0 = "Which setting is described by this sentence?\nSentence: "
    p1 = "\n(A) "
    p2 = "\n(B) "
    p3 = "\nAnswer with a single letter (A or B):"
    full = p0 + sent + p1 + set_a + p2 + set_b + p3
    ids_full = PB._encode_native_raw(tok, full, max_len=MAX_LEN)
    ids_a_start = PB._encode_native_raw(tok, p0 + sent + p1, max_len=MAX_LEN)
    ids_a_end = PB._encode_native_raw(tok, p0 + sent + p1 + set_a, max_len=MAX_LEN)
    ids_b_start = PB._encode_native_raw(tok, p0 + sent + p1 + set_a + p2, max_len=MAX_LEN)
    ids_b_end = PB._encode_native_raw(tok, p0 + sent + p1 + set_a + p2 + set_b, max_len=MAX_LEN)
    a0 = max(1, len(ids_a_start) - 1)
    a1 = min(len(ids_full) - 1, max(a0 + 1, len(ids_a_end)))
    b0 = max(a1, len(ids_b_start) - 1)
    b1 = min(len(ids_full) - 1, max(b0 + 1, len(ids_b_end)))
    assert a1 > a0 and b1 > b0 and b1 < len(ids_full)
    return ids_full, (a0, a1), (b0, b1)


def boot_mean_ci95(vals: np.ndarray, boot_idx: np.ndarray) -> dict[str, Any]:
    v = np.asarray(vals, dtype=np.float64)
    b = v[boot_idx].mean(axis=1)
    return {
        "mean": round(float(v.mean()), 5),
        "ci95": [round(float(np.quantile(b, 0.025)), 5), round(float(np.quantile(b, 0.975)), 5)],
    }


def boot_ratio_ci95(num_vals: np.ndarray, den_vals: np.ndarray, boot_idx: np.ndarray) -> dict[str, Any]:
    nv = np.asarray(num_vals, dtype=np.float64)
    dv = np.asarray(den_vals, dtype=np.float64)
    dm = float(dv.mean())
    if dm <= 1e-6:
        return {"ratio": None, "ci95": [None, None], "status": "denominator_not_positive"}
    nb = nv[boot_idx].mean(axis=1)
    db = dv[boot_idx].mean(axis=1)
    ok = db > 1e-6
    if np.mean(ok) < 0.95:
        return {"ratio": round(float(nv.mean() / dm), 5), "ci95": [None, None], "status": "denominator_unstable"}
    rb = nb[ok] / db[ok]
    return {
        "ratio": round(float(nv.mean() / dm), 5),
        "ci95": [round(float(np.quantile(rb, 0.025)), 5), round(float(np.quantile(rb, 0.975)), 5)],
        "status": "ok",
    }


def extract_t4_states(args: argparse.Namespace) -> None:
    import torch
    import extract_partb_108_109_110_111_113b_cuda as PB

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    bench = load_t4_benchmarks(args.arch_dir, args.passages_jsonl)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    sync_dir: Path | None = args.sync_dir
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    def _capture_mean_excl_pos0(model, layers, uniq_lis, d2li, seqs) -> dict[int, np.ndarray]:
        d_model = None
        bufs: dict[int, list[np.ndarray]] = {d: [] for d in DEPTHS_5}
        cap: dict[int, Any] = {}
        hooks = [
            layers[li].register_forward_hook(
                lambda _m, _i, out, idx=li: cap.__setitem__(idx, (out[0] if isinstance(out, tuple) else out).detach())
            )
            for li in uniq_lis
        ]
        try:
            with torch.inference_mode():
                for ids in seqs:
                    inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
                    cap.clear()
                    _ = PB._forward_hidden_only(model, inp, torch.ones_like(inp))
                    for d in DEPTHS_5:
                        h = cap[d2li[d]][0, 1:, :].float().mean(dim=0).cpu().numpy()
                        bufs[d].append(h)
        finally:
            for hh in hooks:
                hh.remove()
        return {d: np.stack(bufs[d], axis=0).astype(np.float16) for d in DEPTHS_5}

    for mk in ALL_4_MODELS:
        npz_path = out_dir / f"t4_states_{mk}.npz"
        if npz_path.exists() or (sync_dir is not None and (sync_dir / npz_path.name).exists()):
            if not npz_path.exists() and sync_dir is not None:
                shutil.copyfile(sync_dir / npz_path.name, npz_path)
            print(f"[SKIP] {npz_path.name} already exists", flush=True)
            continue

        repo_id = MODEL_SPECS[mk]["hf_id"]
        tm0 = time.time()
        print(f"\n=== [T4_EXTRACT:{mk}] Loading {repo_id} (bf16, TF32 OFF) ===", flush=True)
        model = tok = layers = emb_layer = None
        try:
            model, tok, rev_sha = PB._load_model_bf16(repo_id, hf_token=hf_token)
            layers, emb_layer = PB._find_decoder_layers_and_embed(model)
            n_layers = len(layers)
            d_model = int(emb_layer.weight.shape[1])
            d2li = {d: PB._depth_to_layer_idx(n_layers, d) for d in DEPTHS_5}
            uniq_lis = sorted(set(d2li.values()))

            # 1. Neutral tok4 states (4 tokens per passage, NEVER pos0!)
            neut_seqs = [PB._encode_native_raw(tok, t, max_len=MAX_LEN) for t in bench["neut_cal"]]
            bos_audit = PB._check_native_bos_84f_85(mk, tok, neut_seqs)
            neut_tok4 = {d: np.empty((N_NEUT_CAL, 4, d_model), dtype=np.float16) for d in DEPTHS_5}
            cap: dict[int, Any] = {}
            hooks = [
                layers[li].register_forward_hook(
                    lambda _m, _i, out, idx=li: cap.__setitem__(idx, (out[0] if isinstance(out, tuple) else out).detach())
                )
                for li in uniq_lis
            ]
            try:
                with torch.inference_mode():
                    for pi, ids in enumerate(neut_seqs):
                        pos4 = tok4_positions(len(ids))
                        inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
                        cap.clear()
                        _ = PB._forward_hidden_only(model, inp, torch.ones_like(inp))
                        for d in DEPTHS_5:
                            neut_tok4[d][pi] = cap[d2li[d]][0, pos4].float().cpu().numpy().astype(np.float16)
            finally:
                for hh in hooks:
                    hh.remove()

            # 2. Benchmark pair contrast states (mean excluding pos0)
            bm_pos_seqs = [PB._encode_native_raw(tok, r["pos"].strip(), max_len=MAX_LEN) for r in bench["bm_rows"]]
            bm_neg_seqs = [PB._encode_native_raw(tok, r["neg"].strip(), max_len=MAX_LEN) for r in bench["bm_rows"]]
            sg_pos_seqs = [PB._encode_native_raw(tok, r["pos"].strip(), max_len=MAX_LEN) for r in bench["sg_rows"]]
            sg_neg_seqs = [PB._encode_native_raw(tok, r["neg"].strip(), max_len=MAX_LEN) for r in bench["sg_rows"]]
            ov_pos_seqs = [PB._encode_native_raw(tok, r["pos"].strip(), max_len=MAX_LEN) for r in bench["ov_rows"]]
            ov_neg_seqs = [PB._encode_native_raw(tok, r["neg"].strip(), max_len=MAX_LEN) for r in bench["ov_rows"]]
            hs_pos_seqs = [PB._encode_native_raw(tok, r["pos"].strip(), max_len=MAX_LEN) for r in bench["house_rows"]]
            hs_neg_seqs = [PB._encode_native_raw(tok, r["neg"].strip(), max_len=MAX_LEN) for r in bench["house_rows"]]

            bm_p = _capture_mean_excl_pos0(model, layers, uniq_lis, d2li, bm_pos_seqs)
            bm_n = _capture_mean_excl_pos0(model, layers, uniq_lis, d2li, bm_neg_seqs)
            sg_p = _capture_mean_excl_pos0(model, layers, uniq_lis, d2li, sg_pos_seqs)
            sg_n = _capture_mean_excl_pos0(model, layers, uniq_lis, d2li, sg_neg_seqs)
            ov_p = _capture_mean_excl_pos0(model, layers, uniq_lis, d2li, ov_pos_seqs)
            ov_n = _capture_mean_excl_pos0(model, layers, uniq_lis, d2li, ov_neg_seqs)
            hs_p = _capture_mean_excl_pos0(model, layers, uniq_lis, d2li, hs_pos_seqs)
            hs_n = _capture_mean_excl_pos0(model, layers, uniq_lis, d2li, hs_neg_seqs)

            pack: dict[str, Any] = {
                "meta_json": np.array(json.dumps({
                    "model_key": mk, "hf_id": repo_id, "rev_sha": rev_sha,
                    "n_layers": n_layers, "d_model": d_model, "d2li": d2li, "bos_audit": bos_audit,
                })),
            }
            for d in DEPTHS_5:
                for name, arr in (
                    (f"neut_tok4_{d}", neut_tok4[d]),
                    (f"bm_diff_{d}", (bm_p[d].astype(np.float32) - bm_n[d].astype(np.float32)).astype(np.float16)),
                    (f"sg_diff_{d}", (sg_p[d].astype(np.float32) - sg_n[d].astype(np.float32)).astype(np.float16)),
                    (f"ov_diff_{d}", (ov_p[d].astype(np.float32) - ov_n[d].astype(np.float32)).astype(np.float16)),
                    (f"hs_diff_{d}", (hs_p[d].astype(np.float32) - hs_n[d].astype(np.float32)).astype(np.float16)),
                ):
                    assert np.all(np.isfinite(arr)), f"Non-finite fp16 in {mk}:{name}"
                    pack[name] = arr
            np.savez_compressed(npz_path, **pack)
            _sync_file(npz_path, sync_dir)
            print(f"  [T4_EXTRACT:{mk}] DONE ({time.time()-tm0:.1f}s)", flush=True)
        finally:
            model = tok = layers = emb_layer = None
            gc.collect()
            torch.cuda.empty_cache()
            if args.clear_cache:
                _clear_hf_cache_repo(repo_id)


def run_t4_steer(args: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as F
    import extract_partb_108_109_110_111_113b_cuda as PB

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    bench = load_t4_benchmarks(args.arch_dir, args.passages_jsonl)
    out_dir: Path = args.out_dir
    sync_dir: Path | None = args.sync_dir
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    states = {}
    metas = {}
    for mk in ALL_4_MODELS:
        fp = out_dir / f"t4_states_{mk}.npz"
        if not fp.exists() and sync_dir is not None and (sync_dir / fp.name).exists():
            shutil.copyfile(sync_dir / fp.name, fp)
        z = np.load(fp, allow_pickle=True)
        states[mk] = {k: z[k] for k in z.files if k != "meta_json"}
        metas[mk] = json.loads(str(z["meta_json"]))

    dev_sid_set = set(bench["dev_sids"])
    test_sid_set = set(bench["test_sids"])
    bm_dev_mask = np.array([str(r["setting_id"]) in dev_sid_set for r in bench["bm_rows"]], dtype=bool)
    bm_test_mask = np.array([str(r["setting_id"]) in test_sid_set for r in bench["bm_rows"]], dtype=bool)
    hs_cats = np.array([r["cat"] for r in bench["house_rows"]])

    def _model_dirs_at_depth(mk: str, d: int) -> dict[str, np.ndarray]:
        sg_u = unit(states[mk][f"sg_diff_{d}"].astype(np.float64).mean(axis=0))
        ov_u = unit(states[mk][f"ov_diff_{d}"].astype(np.float64).mean(axis=0))
        Q2 = orthonormal_basis([sg_u, ov_u])
        # Strictly DEV-ONLY swap direction (ZERO test leakage!)
        bm_dev = states[mk][f"bm_diff_{d}"].astype(np.float64)[bm_dev_mask]
        swap_raw = unit(bm_dev.mean(axis=0))
        swap_p2 = project_out(swap_raw, Q2)
        hs_all = states[mk][f"hs_diff_{d}"].astype(np.float64)
        hs_u = unit(np.mean([unit(hs_all[hs_cats == c].mean(axis=0)) for c in HOUSE_CATS], axis=0))
        hs_p2 = project_out(hs_u, Q2)
        return {"swap_p2": swap_p2, "swap_raw": swap_raw, "house_p2": hs_p2, "sent": sg_u}

    # Fit neutral tok4 PCA-256 + 4-family GPA hub at each depth
    pca_by_dm: dict[tuple[int, str], tuple[np.ndarray, np.ndarray, float, np.ndarray]] = {}
    hub_by_d: dict[int, dict[str, Any]] = {}
    for d in DEPTHS_5:
        Z_d = {}
        for mk in ALL_4_MODELS:
            X = states[mk][f"neut_tok4_{d}"].astype(np.float64).reshape(-1, metas[mk]["d_model"])
            mu, V, rms, Z = fit_pca(X, PCA_K)
            pca_by_dm[(d, mk)] = (mu, V, rms, Z)
            Z_d[mk] = Z
        _, hmaps = fit_gpa_hub(Z_d)
        hub_by_d[d] = hmaps

    # Pre-select best donor read depth d_src* strictly via DEV-pair transfer accuracy into recipient across (d_src, d_tgt)
    rng_shuf = np.random.default_rng(SEED_T4 + 505)
    shuf_perm = rng_shuf.permutation(N_NEUT_CAL * 4)
    rng_boot = np.random.default_rng(SEED_T4 + 909)
    boot_30 = rng_boot.integers(0, 30, size=(N_BOOT, 30))

    pair_selection: dict[str, Any] = {}
    for src, tgt in PAIRS_3:
        grid_dev_acc = {}
        best_pair_d = (50, 50)
        best_val_score = -1.0
        for ds in DEPTHS_5:
            d_s = _model_dirs_at_depth(src, ds)
            mu_s, V_s, rms_s, Z_s = pca_by_dm[(ds, src)]
            for dt in DEPTHS_5:
                mu_t, V_t, rms_t, Z_t = pca_by_dm[(dt, tgt)]
                proc_s2t = fit_procrustes(Z_s, Z_t)
                w_trans = map_dir_direct(d_s["swap_p2"], (mu_s, V_s, rms_s), (mu_t, V_t, rms_t), proc_s2t)
                # Score representation transfer STRICTLY on recipient's 30 DEV settings!
                bm_t_dev = states[tgt][f"bm_diff_{dt}"].astype(np.float64)[bm_dev_mask]
                acc_dev = float(np.mean((bm_t_dev @ w_trans) > 0.0))
                cos_dev = float(np.dot(w_trans, _model_dirs_at_depth(tgt, dt)["swap_p2"]))
                grid_dev_acc[f"s{ds}_t{dt}"] = {"dev_pair_acc": round(acc_dev, 5), "dev_cos_to_native": round(cos_dev, 5)}
                if (acc_dev, cos_dev) > (best_val_score, -1.0):
                    best_val_score = acc_dev
                    best_pair_d = (ds, dt)
        pair_selection[f"{src}__to__{tgt}"] = {
            "repr_val_selected_d_src": int(best_pair_d[0]),
            "repr_val_selected_d_tgt": int(best_pair_d[1]),
            "repr_val_dev_pair_acc": round(float(best_val_score), 5),
            "grid_dev_5x5": grid_dev_acc,
        }
        print(
            f"[T4_DEV_DEPTH] {src} -> {tgt}: repr_val_selected=(d_src={best_pair_d[0]}%, d_tgt={best_pair_d[1]}%, "
            f"dev_acc={best_val_score:.4f})",
            flush=True,
        )

    report: dict[str, Any] = {
        "status": "EXPLORATORY_HUB_T4_EXP241_RERUN_IN_PROGRESS",
        "authority_ref": "Author's Reply (2026-12-04 ~15:50 PT) Section D (T4) & Section F",
        "zero_story_text_stored": True,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "tf32_matmul": False,
        "tf32_cudnn": False,
        "passages_sha256": bench["passages_sha256"],
        "bm_sha256": bench["bm_sha256"],
        "val_sha256": bench["val_sha256"],
        "dev_setting_ids": bench["dev_sids"],
        "test_setting_ids": bench["test_sids"],
        "alphas_sweep": list(ALPHAS_SWEEP),
        "pca_k": PCA_K,
        "models_meta": metas,
        "dev_repr_depth_selection": pair_selection,
        "pairs": {},
    }

    # Group pairs by recipient so each recipient model loads ONLY ONCE on GPU!
    by_recip: dict[str, list[str]] = {}
    for src, tgt in PAIRS_3:
        by_recip.setdefault(tgt, []).append(src)

    t0_all = time.time()
    out_json = out_dir / "exploratory_hub_t4_exp241_rerun_report.json"

    for tgt, srcs in by_recip.items():
        repo_id = MODEL_SPECS[tgt]["hf_id"]
        tm0 = time.time()
        print(f"\n=== [T4_STEER:{tgt}] Loading {repo_id} (bf16, TF32 OFF) ===", flush=True)
        model = tok = layers = emb_layer = None
        try:
            model, tok, _ = PB._load_model_bf16(repo_id, hf_token=hf_token)
            layers, emb_layer = PB._find_decoder_layers_and_embed(model)
            n_layers = len(layers)
            d_model = int(emb_layer.weight.shape[1])
            d2li = {d: PB._depth_to_layer_idx(n_layers, d) for d in DEPTHS_5}
            id_A = _letter_token_id(tok, "A")
            id_B = _letter_token_id(tok, "B")

            # Build DEV (60) & TEST (60) counterbalanced FC prompts + TEST (30) topic prompts + 32 neutral KL prompts
            orig_by_sid = {str(r["setting_id"]): r for r in bench["orig_rows"]}
            sid_to_idx = {str(r["setting_id"]): idx for idx, r in enumerate(bench["orig_rows"])}
            all_settings = [r["setting"] for r in bench["orig_rows"]]
            dev_fc, test_fc, test_topic = [], [], []
            for s_pos, sid in enumerate(bench["dev_sids"]):
                r = orig_by_sid[sid]
                ids_ab, sp_a, sp_b = _build_fc_prompt_and_spans(PB, tok, r["pos"].strip(), r["neg"].strip())
                dev_fc.append({"s_pos": s_pos, "sid": sid, "correct": "A", "ids": ids_ab, "sp_a": sp_a, "sp_b": sp_b})
                ids_ba, sp_a2, sp_b2 = _build_fc_prompt_and_spans(PB, tok, r["neg"].strip(), r["pos"].strip())
                dev_fc.append({"s_pos": s_pos, "sid": sid, "correct": "B", "ids": ids_ba, "sp_a": sp_a2, "sp_b": sp_b2})
            for s_pos, sid in enumerate(bench["test_sids"]):
                r = orig_by_sid[sid]
                ids_ab, sp_a, sp_b = _build_fc_prompt_and_spans(PB, tok, r["pos"].strip(), r["neg"].strip())
                test_fc.append({"s_pos": s_pos, "sid": sid, "correct": "A", "ids": ids_ab, "sp_a": sp_a, "sp_b": sp_b})
                ids_ba, sp_a2, sp_b2 = _build_fc_prompt_and_spans(PB, tok, r["neg"].strip(), r["pos"].strip())
                test_fc.append({"s_pos": s_pos, "sid": sid, "correct": "B", "ids": ids_ba, "sp_a": sp_a2, "sp_b": sp_b2})
                foil = all_settings[(sid_to_idx[sid] + 17) % len(all_settings)]
                if s_pos % 2 == 0:
                    ids_t, sp_a, sp_b = _build_topic_prompt_and_spans(PB, tok, r["pos"].strip(), r["setting"], foil)
                    test_topic.append({"s_pos": s_pos, "sid": sid, "correct": "A", "ids": ids_t, "sp_a": sp_a, "sp_b": sp_b})
                else:
                    ids_t, sp_a, sp_b = _build_topic_prompt_and_spans(PB, tok, r["pos"].strip(), foil, r["setting"])
                    test_topic.append({"s_pos": s_pos, "sid": sid, "correct": "B", "ids": ids_t, "sp_a": sp_a, "sp_b": sp_b})
            neut_kl_seqs = [PB._encode_native_raw(tok, t, max_len=MAX_LEN) for t in bench["neut_kl"]]

            # Hook manager on one active layer at a time (strict bs=1 deterministic precision!)
            def _eval_fc(items: list[dict[str, Any]], layer_idx: int | None, w_t: Any, delta: float, swap_spans: bool = False) -> np.ndarray:
                vals = []
                hh = None
                cur_spans = [None, None]
                if layer_idx is not None and w_t is not None and delta != 0.0:
                    def _hook(_m, _i, out):
                        is_t = isinstance(out, tuple)
                        h = (out[0] if is_t else out).clone()
                        sp_p, sp_n = cur_spans
                        h[:, sp_p[0]:sp_p[1], :] = (h[:, sp_p[0]:sp_p[1], :].float() + delta * w_t).to(h.dtype)
                        h[:, sp_n[0]:sp_n[1], :] = (h[:, sp_n[0]:sp_n[1], :].float() - delta * w_t).to(h.dtype)
                        return (h,) + out[1:] if is_t else h
                    hh = layers[layer_idx].register_forward_hook(_hook)
                try:
                    with torch.inference_mode():
                        for it in items:
                            cur_spans[0] = it["sp_b"] if swap_spans else it["sp_a"]
                            cur_spans[1] = it["sp_a"] if swap_spans else it["sp_b"]
                            inp = torch.tensor([it["ids"]], dtype=torch.long, device="cuda:0")
                            lg = model(input_ids=inp, use_cache=False).logits[0, -1].float()
                            vals.append(float((lg[id_A] - lg[id_B]).item()))
                finally:
                    if hh is not None:
                        hh.remove()
                return np.array(vals, dtype=np.float64)

            # Precompute untouched baseline logits & neutral KL distributions
            base_dev_ab = _eval_fc(dev_fc, None, None, 0.0)
            base_test_ab = _eval_fc(test_fc, None, None, 0.0)
            base_test_corr = np.array([m if it["correct"] == "A" else -m for m, it in zip(base_test_ab, test_fc)])
            base_topic_ab = _eval_fc(test_topic, None, None, 0.0)
            base_topic_corr = np.array([m if it["correct"] == "A" else -m for m, it in zip(base_topic_ab, test_topic)])
            base_neut_lps = []
            with torch.inference_mode():
                for ids in neut_kl_seqs:
                    inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
                    lg = model(input_ids=inp, use_cache=False).logits[0, -1].float()
                    base_neut_lps.append(F.log_softmax(lg, dim=-1).cpu())

            def _eval_neut_kl(layer_idx: int, w_t: Any, delta: float) -> float:
                kls = []
                def _hook(_m, _i, out):
                    is_t = isinstance(out, tuple)
                    h = (out[0] if is_t else out).clone()
                    h[:, 1:, :] = (h[:, 1:, :].float() + delta * w_t).to(h.dtype)
                    return (h,) + out[1:] if is_t else h
                hh = layers[layer_idx].register_forward_hook(_hook)
                try:
                    with torch.inference_mode():
                        for ids, blp_cpu in zip(neut_kl_seqs, base_neut_lps):
                            inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
                            lg = model(input_ids=inp, use_cache=False).logits[0, -1].float()
                            plp = F.log_softmax(lg, dim=-1)
                            blp = blp_cpu.to("cuda:0")
                            bp = torch.exp(blp)
                            kls.append(max(0.0, float(torch.sum(bp * (blp - plp)).item())))
                finally:
                    hh.remove()
                return float(np.mean(kls))

            print(
                f"  [{tgt}] BASELINE test FC acc={np.mean(base_test_corr > 0):.4f} "
                f"(margin={np.mean(base_test_corr):+.3f}) | topic acc={np.mean(base_topic_corr > 0):.4f}",
                flush=True,
            )

            # Mean tok4 residual norm per depth -> step_unit = 0.05 * mean ||h||_2
            step_unit_by_d = {}
            for d in DEPTHS_5:
                X_t = states[tgt][f"neut_tok4_{d}"].astype(np.float64).reshape(-1, d_model)
                step_unit_by_d[d] = float(0.05 * np.mean(np.linalg.norm(X_t, axis=1)))

            for src in srcs:
                pkey = f"{src}__to__{tgt}"
                # Step 1: Select causal write depth d_tgt_causal* STRICTLY on the 30 DEV settings!
                # At each candidate write depth dt in DEPTHS_5, use the best dev-repr donor depth ds*(dt)
                # and measure direct_pairwise causal dev steering logit shift at alpha=2.0 (10% norm)!
                dev_causal_scan = {}
                best_dt_causal = 50
                best_ds_for_dt = 50
                best_dev_shift = -1e9
                for dt in DEPTHS_5:
                    # Pick ds maximizing dev repr pair acc into dt
                    ds_best = max(
                        DEPTHS_5,
                        key=lambda ds: (
                            pair_selection[pkey]["grid_dev_5x5"][f"s{ds}_t{dt}"]["dev_pair_acc"],
                            pair_selection[pkey]["grid_dev_5x5"][f"s{ds}_t{dt}"]["dev_cos_to_native"],
                        ),
                    )
                    mu_s, V_s, rms_s, Z_s = pca_by_dm[(ds_best, src)]
                    mu_t, V_t, rms_t, Z_t = pca_by_dm[(dt, tgt)]
                    proc_s2t = fit_procrustes(Z_s, Z_t)
                    w_dir = map_dir_direct(_model_dirs_at_depth(src, ds_best)["swap_p2"], (mu_s, V_s, rms_s), (mu_t, V_t, rms_t), proc_s2t)
                    w_t = torch.tensor(w_dir, dtype=torch.float32, device="cuda:0")
                    delta_cal = 2.0 * step_unit_by_d[dt]
                    ap = _eval_fc(dev_fc, d2li[dt], w_t, delta_cal, swap_spans=False)
                    am = _eval_fc(dev_fc, d2li[dt], w_t, delta_cal, swap_spans=True)
                    sh = float(np.mean(0.5 * (ap - am)))
                    fl = float(np.mean([(am[i] < 0) if base_dev_ab[i] > 0 else (ap[i] > 0) for i in range(len(dev_fc))]))
                    dev_causal_scan[f"d{dt}"] = {
                        "paired_d_src": int(ds_best),
                        "layer_idx": int(d2li[dt]),
                        "dev_alpha2_logit_shift": round(sh, 5),
                        "dev_alpha2_flip_rate": round(fl, 5),
                    }
                    if sh > best_dev_shift:
                        best_dev_shift = sh
                        best_dt_causal = dt
                        best_ds_for_dt = ds_best
                print(
                    f"  [T4_VAL_WRITE:{pkey}] dev_causal_selected=(d_src={best_ds_for_dt}%, d_tgt={best_dt_causal}%, "
                    f"dev_shift@a2={best_dev_shift:+.4f})",
                    flush=True,
                )

                # Evaluate BOTH: (1) validation-selected (best_ds_for_dt, best_dt_causal) AND (2) fixed d50->d50 (if different)
                eval_configs = [("val_selected", best_ds_for_dt, best_dt_causal)]
                if (best_ds_for_dt, best_dt_causal) != (50, 50):
                    eval_configs.append(("fixed_d50", 50, 50))

                pair_out: dict[str, Any] = {
                    "src": src,
                    "tgt": tgt,
                    "baseline_test": {
                        "fc_bind_acc": round(float(np.mean(base_test_corr > 0)), 5),
                        "fc_bind_margin": round(float(np.mean(base_test_corr)), 5),
                        "topic_acc": round(float(np.mean(base_topic_corr > 0)), 5),
                    },
                    "dev_causal_write_depth_scan": dev_causal_scan,
                    "configs": {},
                }

                for cfg_name, ds, dt in eval_configs:
                    li_t = d2li[dt]
                    step_u = step_unit_by_d[dt]
                    d_s = _model_dirs_at_depth(src, ds)
                    d_t = _model_dirs_at_depth(tgt, dt)
                    mu_s, V_s, rms_s, Z_s = pca_by_dm[(ds, src)]
                    mu_t, V_t, rms_t, Z_t = pca_by_dm[(dt, tgt)]
                    proc_s2t = fit_procrustes(Z_s, Z_t)
                    proc_shuf = fit_procrustes(Z_s[shuf_perm], Z_t)

                    # Hub mapping: if ds == dt, use exact single-depth 4-family hub; if ds != dt, map src@ds -> hub@ds -> hub@dt -> tgt@dt!
                    if ds == dt:
                        w_hub = map_dir_via_hub(d_s["swap_p2"], (mu_s, V_s, rms_s), (mu_t, V_t, rms_t), hub_by_d[ds][src], hub_by_d[dt][tgt])
                    else:
                        # Cross-depth hub bridge using only the 4-family neutral GPA frames (zero labels)
                        C_s = np.mean([apply_procrustes(pca_by_dm[(ds, m)][3], hub_by_d[ds][m]) for m in ALL_4_MODELS], axis=0)
                        C_t = np.mean([apply_procrustes(pca_by_dm[(dt, m)][3], hub_by_d[dt][m]) for m in ALL_4_MODELS], axis=0)
                        _, _, R_st, _ = fit_procrustes(C_s, C_t)
                        z_hs = hub_by_d[ds][src][2] @ (V_s.T @ unit(d_s["swap_p2"]))
                        z_ht = R_st @ z_hs
                        w_hub = unit(V_t @ (hub_by_d[dt][tgt][2].T @ z_ht))

                    w_nat = unit(d_t["swap_p2"])
                    w_dir = map_dir_direct(d_s["swap_p2"], (mu_s, V_s, rms_s), (mu_t, V_t, rms_t), proc_s2t)
                    w_house = map_dir_direct(d_s["house_p2"], (mu_s, V_s, rms_s), (mu_t, V_t, rms_t), proc_s2t)
                    w_sent = map_dir_direct(d_s["sent"], (mu_s, V_s, rms_s), (mu_t, V_t, rms_t), proc_s2t)
                    w_shuf = map_dir_direct(d_s["swap_p2"], (mu_s, V_s, rms_s), (mu_t, V_t, rms_t), proc_shuf)

                    # 16 random PCA-256 unit directions orthogonal to named vectors inside span(V_t)
                    Q_excl = orthonormal_basis([V_t.T @ w for w in (w_nat, w_dir, w_hub, w_house, w_sent)])
                    rng_r = np.random.default_rng(SEED_T4 + ds * 100 + dt)
                    w_rands = []
                    for _ in range(N_RAND_DIRS):
                        rv = project_out(rng_r.standard_normal(V_t.shape[1]), Q_excl)
                        w_rands.append(unit(V_t @ rv))

                    arms = [
                        ("recipient_native", w_nat),
                        ("direct_pairwise", w_dir),
                        ("hub_4fam", w_hub),
                        ("u_house_p2_direct", w_house),
                        ("u_sent_direct", w_sent),
                        ("shuffled_correspondence", w_shuf),
                    ]
                    dir_cos = {
                        "cos_direct_to_native": round(float(np.dot(w_dir, w_nat)), 5),
                        "cos_hub_to_native": round(float(np.dot(w_hub, w_nat)), 5),
                        "cos_hub_to_direct": round(float(np.dot(w_hub, w_dir)), 5),
                        "cos_shuf_to_native": round(float(np.dot(w_shuf, w_nat)), 5),
                        "note": "Cosine to native direction is DESCRIPTIVE ONLY, never a pass criterion.",
                    }

                    dose_res: dict[str, Any] = {}
                    per_item_cache: dict[str, np.ndarray] = {"base_test_ab": base_test_ab.astype(np.float32)}
                    alpha_native_flip50 = None
                    alpha_kl05_max_direct = None

                    for alpha in ALPHAS_SWEEP:
                        delta = float(alpha * step_u)
                        ares: dict[str, Any] = {"alpha": float(alpha), "delta_l2": round(delta, 4), "arms": {}}
                        by_s_map: dict[str, np.ndarray] = {}
                        flips_by_s_map: dict[str, np.ndarray] = {}

                        for aname, wv in arms:
                            wt = torch.tensor(wv, dtype=torch.float32, device="cuda:0")
                            ap = _eval_fc(test_fc, li_t, wt, delta, swap_spans=False)
                            am = _eval_fc(test_fc, li_t, wt, delta, swap_spans=True)
                            sh_vec = 0.5 * (ap - am)
                            by_s = np.array([sh_vec[2 * s : 2 * s + 2].mean() for s in range(30)], dtype=np.float64)
                            fl_vec = np.array([(am[i] < 0) if base_test_ab[i] > 0 else (ap[i] > 0) for i in range(len(test_fc))], dtype=np.float64)
                            fl_s = np.array([fl_vec[2 * s : 2 * s + 2].mean() for s in range(30)], dtype=np.float64)
                            by_s_map[aname] = by_s
                            flips_by_s_map[aname] = fl_s
                            per_item_cache[f"{cfg_name}_a{alpha}_{aname}_shift"] = sh_vec.astype(np.float32)
                            per_item_cache[f"{cfg_name}_a{alpha}_{aname}_flip"] = fl_vec.astype(np.float32)

                            # Topic double-dissociation + neutral KL drift
                            tp = _eval_fc(test_topic, li_t, wt, delta, swap_spans=False)
                            tm = _eval_fc(test_topic, li_t, wt, delta, swap_spans=True)
                            t_acc = float(0.5 * (
                                np.mean([(m > 0 if it["correct"] == "A" else m < 0) for m, it in zip(tp, test_topic)])
                                + np.mean([(m > 0 if it["correct"] == "A" else m < 0) for m, it in zip(tm, test_topic)])
                            ))
                            t_shift = float(np.mean(0.5 * (tp - tm)))
                            n_kl = _eval_neut_kl(li_t, wt, delta)

                            sh_ci = boot_mean_ci95(by_s, boot_30)
                            fl_ci = boot_mean_ci95(fl_s, boot_30)
                            ares["arms"][aname] = {
                                "logit_shift_mean": sh_ci["mean"],
                                "logit_shift_ci95": sh_ci["ci95"],
                                "anti_steer_flip_rate": fl_ci["mean"],
                                "anti_steer_flip_ci95": fl_ci["ci95"],
                                "settings_pos_frac": round(float(np.mean(by_s > 0)), 4),
                                "topic_acc_preserved": round(t_acc, 5),
                                "topic_logit_shift": round(t_shift, 5),
                                "neutral_kl_nats": round(n_kl, 5),
                            }

                        if alpha_native_flip50 is None and ares["arms"]["recipient_native"]["anti_steer_flip_rate"] >= 0.50:
                            alpha_native_flip50 = float(alpha)
                        if ares["arms"]["direct_pairwise"]["neutral_kl_nats"] <= 0.05:
                            alpha_kl05_max_direct = float(alpha)

                        # 16 random PCA-256 directions null at this dose
                        r_shifts, r_flips = [], []
                        for wr in w_rands:
                            wt = torch.tensor(wr, dtype=torch.float32, device="cuda:0")
                            rp = _eval_fc(test_fc, li_t, wt, delta, swap_spans=False)
                            rm = _eval_fc(test_fc, li_t, wt, delta, swap_spans=True)
                            r_shifts.append(float(np.mean(0.5 * (rp - rm))))
                            r_flips.append(float(np.mean([(rm[i] < 0) if base_test_ab[i] > 0 else (rp[i] > 0) for i in range(len(test_fc))])))
                        ares["rand_pca_16_null"] = {
                            "mean_signed_shift": round(float(np.mean(r_shifts)), 5),
                            "mean_abs_shift": round(float(np.mean(np.abs(r_shifts))), 5),
                            "max_abs_shift": round(float(np.max(np.abs(r_shifts))), 5),
                            "mean_flip_rate": round(float(np.mean(r_flips)), 5),
                            "max_flip_rate": round(float(np.max(r_flips)), 5),
                        }
                        # Paired ratios vs recipient_native ceiling & hub vs direct retention!
                        ares["paired_ratios"] = {
                            "direct_over_native_shift": boot_ratio_ci95(by_s_map["direct_pairwise"], by_s_map["recipient_native"], boot_30),
                            "hub_over_native_shift": boot_ratio_ci95(by_s_map["hub_4fam"], by_s_map["recipient_native"], boot_30),
                            "hub_over_direct_shift": boot_ratio_ci95(by_s_map["hub_4fam"], by_s_map["direct_pairwise"], boot_30),
                            "direct_over_native_flip": boot_ratio_ci95(flips_by_s_map["direct_pairwise"], flips_by_s_map["recipient_native"], boot_30),
                            "hub_over_native_flip": boot_ratio_ci95(flips_by_s_map["hub_4fam"], flips_by_s_map["recipient_native"], boot_30),
                            "hub_over_direct_flip": boot_ratio_ci95(flips_by_s_map["hub_4fam"], flips_by_s_map["direct_pairwise"], boot_30),
                        }
                        dose_res[f"alpha_{alpha}"] = ares
                        print(
                            f"  [T4:{pkey}:{cfg_name}:a={alpha:4.1f}] "
                            f"nat={ares['arms']['recipient_native']['logit_shift_mean']:+.3f}(fl={ares['arms']['recipient_native']['anti_steer_flip_rate']:.2f}) | "
                            f"dir={ares['arms']['direct_pairwise']['logit_shift_mean']:+.3f}(fl={ares['arms']['direct_pairwise']['anti_steer_flip_rate']:.2f}) | "
                            f"hub={ares['arms']['hub_4fam']['logit_shift_mean']:+.3f}(fl={ares['arms']['hub_4fam']['anti_steer_flip_rate']:.2f}) | "
                            f"shuf={ares['arms']['shuffled_correspondence']['logit_shift_mean']:+.3f} randMax={ares['rand_pca_16_null']['max_abs_shift']:.3f} "
                            f"KL={ares['arms']['direct_pairwise']['neutral_kl_nats']:.4f}",
                            flush=True,
                        )

                    cache_p = out_dir / f"t4_{pkey}_{cfg_name}_per_item_cache.npz"
                    np.savez_compressed(cache_p, **per_item_cache)
                    _sync_file(cache_p, sync_dir)

                    pair_out["configs"][cfg_name] = {
                        "d_src_pct": int(ds),
                        "d_tgt_pct": int(dt),
                        "tgt_layer_idx": int(li_t),
                        "step_unit_l2": round(step_u, 4),
                        "alpha_native_flip50": alpha_native_flip50,
                        "alpha_kl05_max_direct": alpha_kl05_max_direct,
                        "descriptive_cosines": dir_cos,
                        "dose_sweep": dose_res,
                    }

                report["pairs"][pkey] = pair_out
                report["total_elapsed_sec"] = round(time.time() - t0_all, 2)
                out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                _sync_file(out_json, sync_dir)
        finally:
            model = tok = layers = emb_layer = None
            gc.collect()
            torch.cuda.empty_cache()
            if args.clear_cache:
                _clear_hf_cache_repo(repo_id)

    report["status"] = "EXPLORATORY_HUB_T4_EXP241_RERUN_COMPLETE"
    report["total_elapsed_sec"] = round(time.time() - t0_all, 2)
    report["total_gpu_hours"] = round(report["total_elapsed_sec"] / 3600.0, 4)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _sync_file(out_json, sync_dir)
    flag_p = out_dir / "HUB_T4_COMPLETE.flag"
    flag_p.write_text("OK\n", encoding="utf-8")
    _sync_file(flag_p, sync_dir)
    print(f"\n[T4_DONE] total_gpu_hours={report['total_gpu_hours']:.4f}", flush=True)


def run_self_test(args: argparse.Namespace) -> None:
    print("=== Running T4 --mode self_test (CPU only) ===")
    rng = np.random.default_rng(SEED_T4)
    # Verify exact direct vs hub direction transport recovery on synthetic rotated spaces
    n, d, k = 300, 48, 24
    Z_true = rng.standard_normal((n, k))
    mats = {}
    pcas = {}
    Qs = {}
    for mk in ALL_4_MODELS:
        Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        X = Z_true @ Q[:, :k].T + rng.standard_normal((n, d)) * 0.02
        mu, V, rms, Z = fit_pca(X, k)
        mats[mk] = Z
        pcas[mk] = (mu, V, rms)
        Qs[mk] = Q
    _, hmaps = fit_gpa_hub(mats)
    # Plant a direction inside the shared k-subspace in src and map to tgt via direct & hub
    c_true = unit(rng.standard_normal(k))
    u_src = unit(Qs["gemma4_e4b_base"][:, :k] @ c_true)
    u_tgt_true = unit(Qs["qwen35_9b_base"][:, :k] @ c_true)
    proc_s2t = fit_procrustes(mats["gemma4_e4b_base"], mats["qwen35_9b_base"])
    w_dir = map_dir_direct(u_src, pcas["gemma4_e4b_base"], pcas["qwen35_9b_base"], proc_s2t)
    w_hub = map_dir_via_hub(u_src, pcas["gemma4_e4b_base"], pcas["qwen35_9b_base"], hmaps["gemma4_e4b_base"], hmaps["qwen35_9b_base"])
    c_dir = float(np.dot(w_dir, u_tgt_true))
    c_hub = float(np.dot(w_hub, u_tgt_true))
    assert c_dir > 0.98 and c_hub > 0.98, (c_dir, c_hub)
    print(f"  [PASS] Direct & 4-family hub direction transport verified (cos_dir={c_dir:.4f}, cos_hub={c_hub:.4f})")
    if (args.arch_dir / "selfshape" / "bow_mirror238_data.json").exists() and args.passages_jsonl.exists():
        b = load_t4_benchmarks(args.arch_dir, args.passages_jsonl)
        assert len(b["dev_sids"]) == 30 and len(b["test_sids"]) == 30 and len(b["house_rows"]) == 233
        print(f"  [PASS] Real benchmark loader verified (dev=30, test=30, house=233, neut_cal={len(b['neut_cal'])})")
    print("SELF_TEST_ALL_PASSED_OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Universal Edit Hub T4: Exp 241 Rerun (Base Checkpoints, Native Ceiling, Dose Sweep)")
    ap.add_argument("--mode", required=True, choices=("self_test", "extract", "steer", "all"))
    ap.add_argument("--arch-dir", type=Path, required=False, default=Path("."))
    ap.add_argument("--passages-jsonl", type=Path, required=False, default=Path("./passages.jsonl"))
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/hub_t4_out"))
    ap.add_argument("--sync-dir", type=Path, default=None)
    ap.add_argument("--clear-cache", action="store_true")
    args = ap.parse_args()
    if args.mode == "self_test":
        run_self_test(args)
    elif args.mode == "extract":
        extract_t4_states(args)
    elif args.mode == "steer":
        run_t4_steer(args)
    else:
        extract_t4_states(args)
        run_t4_steer(args)


if __name__ == "__main__":
    main()
