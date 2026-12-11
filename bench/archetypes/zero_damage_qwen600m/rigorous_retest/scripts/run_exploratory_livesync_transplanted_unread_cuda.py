#!/usr/bin/env python3
"""
Pre-Committed Exploratory — Author's Replies (2026-12-04 ~21:55 PT & ~22:00 PT real time):
  "Transplanted but unread?" Check on Saved Live-Sync Checkpoints (`step0`, `a`, `b'`, plus
  optional `b_prime_lam01`) on `dreamer` RTX 4090 (`$0.00`, NO new training).

Protocol (Exact Author Spec):
  0. Parity Gate (when `--ref-report` is provided):
     Confirm each re-run arm's metrics (`fresh_code_vault_nll`, `wikitext2_nll`, `frame_ii_mean_wcka`)
     match its committed seed-101 record within tight numerical tolerance BEFORE running ablations.
  1. SUBSPACE ABLATION (held-out `fresh_code_vault_1000` and `WikiText-2` test chunks):
     At each read layer (`5, 15, 22`) one at a time AND all three together (`all3`):
       - Project out the 256-dim student-side shape subspace `Q` that the sync loss acted on
         (centered at the layer's calibration mean `mu_s`, strictly on positions `t >= 1` per Item 155:
         `h_abl = h - ((h - mu_s) @ Q) @ Q.T`).
       - Primary subspace: `b'`'s exact final student-side sync subspace `Q_bprime = orth(train_last_bridge_A)`
         (verified `== span(train_last_V_s)`), evaluated identically on `step0`, `a`, and `b'`
         (plus each checkpoint's own Frame (ii) bridge subspace `Q_own = orth(post_f2_bridge_A)` as
         companion diagnostic so zero ambiguity exists).
       - Control: `20` covariance-matched random 256-dim orthonormal subspaces drawn from each
         checkpoint's own `cal_local` activation covariance `Sigma_h` at each layer
         (`Q_rand = qr(Sigma_h^{1/2} G)`), evaluated with the exact same centered projection hook.
     Report per-arm NLL increase `delta_nll` (with 10k item-bootstrap 95% CI), excess over the
     20-draw random-subspace mean (`delta_nll(sync) - mean_20(delta_nll(cov_rand))`), and paired
     item-bootstrap differences `(b' - a)`, `(b' - step0)`, `(a - step0)`.
  2. OUTPUT SENSITIVITY (`T0b` Top-64 Output-Jacobian Energy Share):
     At the same read layers (`5, 15, 22`) on fixed held-out `vault` (`N=64`) and `WikiText-2`
     (`N=64`) items, compute `T0b`'s exact Top-64 centered-logit Hutchinson-Rademacher VJP (`Q=8`
     probes/item, `bf16`, `TF32` OFF, `bs=1`) and measure the per-item Jacobian energy share
     lying inside the 256-dim shape subspace:
       `e_i(Q) = sum_q ||Q^T g_{i,q}||^2 / sum_q ||g_{i,q}||^2`,
     beside the 20 covariance-matched random 256-dim subspaces (and isotropic `256/1024 = 0.25`),
     plus paired item-bootstrap 95% CIs for `(b' - a)`, `(b' - step0)`, `(a - step0)`.
  3. DESCRIPTIVE READING (No Bar; Author's ~21:55 PT wording):
     - `"transplanted_but_unread"` if, for `b'`, ablation `delta_nll` is NOT above the random-subspace
       control (95% CI) AND output-Jacobian share inside the shape subspace is NOT higher than in `a` (95% CI).
     - `"transplanted_and_read"` if BOTH are clearly higher than in `a` (and ablation > random control).
     - `"mixed"` otherwise (detailed per layer & domain).

Precision: `bf16` weights, `fp32` logits/metrics, `TF32` OFF (`allow_tf32 = False`).
Zero `paper/` edits. Zero story/code text or absolute paths stored in JSON reports.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

STUDENT_HF_ID = "Qwen/Qwen3-0.6B-Base"
DEPTHS_3 = (30, 50, 70)
N_RAND_SUBSPACES = 20
N_JAC_ITEMS = 64
N_HUTCH_PROBES = 8
N_TOP_LOGITS = 64
MAX_JAC_LEN = 256
N_BOOT = 10000
SEED_UNREAD = 202612049


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def orth_basis(M: np.ndarray) -> np.ndarray:
    """Return exact orthonormal column basis Q [d, k] spanning columns of M [d, k]."""
    Q, _ = np.linalg.qr(np.asarray(M, dtype=np.float64), mode="reduced")
    return Q


def subspace_overlap(A: np.ndarray, B: np.ndarray) -> float:
    """Mean squared principal-angle cosine tr((A^T B)(B^T A)) / min(kA, kB) in [0, 1]."""
    M = np.asarray(A, dtype=np.float64).T @ np.asarray(B, dtype=np.float64)
    return float(np.sum(M * M) / min(A.shape[1], B.shape[1]))


def sample_cov_matched_subspaces(
    H_cal: np.ndarray, k: int, n_draws: int, seed: int
) -> list[np.ndarray]:
    """Sample `n_draws` covariance-matched random k-dim orthonormal subspaces Q_r in R^d:
    draw G ~ N(0, I_{d x k}), transform X = Sigma_h^{1/2} G (so column directions follow the
    layer's exact activation covariance), then QR-orthonormalize Q_r = orth(X)."""
    H = np.asarray(H_cal, dtype=np.float64)
    Hc = H - H.mean(axis=0, keepdims=True)
    n, d = Hc.shape
    Sigma = (Hc.T @ Hc) / max(1.0, float(n - 1))
    evals, evecs = np.linalg.eigh(Sigma)
    evals = np.maximum(evals, 0.0)
    eps = 1e-6 * max(1e-12, float(evals.mean()))
    Sigma_half = (evecs * np.sqrt(evals + eps)[None, :]) @ evecs.T
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_draws):
        G = rng.standard_normal((d, k))
        X = Sigma_half @ G
        Q, _ = np.linalg.qr(X, mode="reduced")
        out.append(Q)
    return out


def boot_ci_1d(vals: np.ndarray, seed: int) -> dict[str, Any]:
    v = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(N_BOOT, len(v)))
    b = v[idx].mean(axis=1)
    lo, hi = float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))
    return {
        "n": int(len(v)),
        "mean": round(float(v.mean()), 6),
        "sd": round(float(v.std(ddof=1)), 6) if len(v) > 1 else 0.0,
        "ci95": [round(lo, 6), round(hi, 6)],
        "ci95_gt_0": bool(lo > 0.0),
        "ci95_lt_0": bool(hi < 0.0),
    }


def paired_boot_diff(a: np.ndarray, b: np.ndarray, seed: int) -> dict[str, Any]:
    return boot_ci_1d(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64), seed)


def jacobian_energy_share_per_item(G_items: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Given VJP tensor G_items [N_items, Q_probes, d] and orthonormal Q [d, k], return
    per-item Jacobian energy share `sum_q ||Q^T g_{i,q}||^2 / sum_q ||g_{i,q}||^2` in [0, 1]."""
    G = np.asarray(G_items, dtype=np.float64)
    proj = np.einsum("iqd,dk->iqk", G, np.asarray(Q, dtype=np.float64))
    num = np.sum(proj * proj, axis=(1, 2))
    den = np.maximum(1e-24, np.sum(G * G, axis=(1, 2)))
    return num / den


def check_seed101_parity(
    rerun_dir: Path, ref_report_path: Path, arms: list[str], seed: int, max_nll_tol: float = 0.005, max_cka_tol: float = 0.015
) -> dict[str, Any]:
    """Verify re-run seed metrics against committed live-sync report before running ablations."""
    ref = json.loads(ref_report_path.read_text(encoding="utf-8"))
    out: dict[str, Any] = {"checked_arms": {}, "all_passed": True}
    for arm in arms:
        if arm == "step0":
            continue
        p = rerun_dir / f"live_sync_{arm}_s{seed}.json"
        if not p.exists():
            continue
        rec = json.loads(p.read_text(encoding="utf-8"))
        ref_list = ref.get("per_run_records", {}).get(arm, [])
        ref_m = [r for r in ref_list if int(r["seed"]) == int(seed)]
        if not ref_m:
            out["checked_arms"][arm] = {"status": "no_ref_record"}
            continue
        rr = ref_m[0]
        dv = abs(float(rec["fresh_code_vault_nll"]) - float(rr["fresh_code_vault_nll"]))
        dw = abs(float(rec["wikitext2_nll"]) - float(rr["wikitext2_nll"]))
        dc = abs(float(rec["alignment"]["frame_ii_mean_wcka"]) - float(rr["alignment"]["frame_ii_mean_wcka"]))
        ok = bool(dv <= max_nll_tol and dw <= max_nll_tol and dc <= max_cka_tol)
        if not ok:
            out["all_passed"] = False
        out["checked_arms"][arm] = {
            "rerun_vault_nll": rec["fresh_code_vault_nll"],
            "ref_vault_nll": rr["fresh_code_vault_nll"],
            "abs_diff_vault": round(dv, 6),
            "rerun_wt2_nll": rec["wikitext2_nll"],
            "ref_wt2_nll": rr["wikitext2_nll"],
            "abs_diff_wt2": round(dw, 6),
            "rerun_f2_wcka": rec["alignment"]["frame_ii_mean_wcka"],
            "ref_f2_wcka": rr["alignment"]["frame_ii_mean_wcka"],
            "abs_diff_f2_wcka": round(dc, 6),
            "passed": ok,
        }
    return out


def _prepare_eval_batches(tok: Any, vault_texts: list[str], wt2_lines: list[str], max_seq_len: int = 576, wt2_stride: int = 512):
    """Pre-tokenize vault items (1,000) and WikiText-2 test chunks identically to live_shape_sync."""
    vault_seqs: list[list[int]] = []
    for txt in vault_texts:
        ids = tok.encode(txt, add_special_tokens=False)[:max_seq_len]
        if len(ids) >= 2:
            vault_seqs.append(ids)

    full_wt2 = "\n".join(wt2_lines)
    wt2_ids = tok.encode(full_wt2, add_special_tokens=False)
    wt2_chunks: list[list[int]] = []
    for st in range(0, len(wt2_ids) - 1, wt2_stride):
        ch = wt2_ids[st : st + wt2_stride + 1]
        if len(ch) >= 16:
            wt2_chunks.append(ch)
    return vault_seqs, wt2_chunks


def _eval_seqs_nll_batched(model: Any, seqs: list[list[int]], pad_id: int, batch_size: int = 16) -> np.ndarray:
    """Exact per-item mean token NLL (identical to unpadded bs=1 because right-padding with
    causal attention mask gives bit-equivalent logits for valid prefix tokens, up to bf16 rounding)."""
    import torch
    import torch.nn.functional as F

    # Sort by length for tight packing, then restore original item order
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    per_item = np.zeros(len(seqs), dtype=np.float64)
    with torch.inference_mode():
        for b0 in range(0, len(order), batch_size):
            idxs = order[b0 : b0 + batch_size]
            lens = [len(seqs[i]) for i in idxs]
            max_l = max(lens)
            inp = torch.full((len(idxs), max_l), pad_id, dtype=torch.long, device="cuda:0")
            att = torch.zeros((len(idxs), max_l), dtype=torch.long, device="cuda:0")
            for bi, i in enumerate(idxs):
                L = len(seqs[i])
                inp[bi, :L] = torch.tensor(seqs[i], dtype=torch.long)
                att[bi, :L] = 1
            logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits[:, :-1, :].float()
            targets = inp[:, 1:]
            valid = att[:, 1:] == 1
            # Exact per-token cross-entropy without flattening across items
            logp = F.log_softmax(logits, dim=-1)
            tok_nll = -logp.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
            for bi, i in enumerate(idxs):
                v = valid[bi]
                per_item[i] = float(tok_nll[bi][v].mean().item())
    return per_item


def _extract_vjp_items(
    model: Any,
    layers: Any,
    seqs: list[list[int]],
    layer_idx: int,
    d_model: int,
    seed: int,
) -> np.ndarray:
    """Extract T0b Top-64 centered-logit Hutchinson-Rademacher VJP rows [N_items, Q_probes, d_model]
    at `layer_idx` (final token position, exact bf16, TF32 OFF, bs=1)."""
    import torch

    rng = np.random.default_rng(seed)
    G_all = np.zeros((len(seqs), N_HUTCH_PROBES, d_model), dtype=np.float64)

    for si, raw_ids in enumerate(seqs):
        ids = raw_ids[:MAX_JAC_LEN]
        inp = torch.tensor([ids[:-1]], dtype=torch.long, device="cuda:0")
        t_pos = inp.shape[1] - 1
        with torch.inference_mode():
            base_logits = model(input_ids=inp, use_cache=False).logits[0, -1].float()
        top64_idx = torch.topk(base_logits, k=N_TOP_LOGITS).indices

        delta = torch.zeros(d_model, dtype=torch.float32, device="cuda:0", requires_grad=True)

        def _inj(_m, _i, out):
            is_t = isinstance(out, tuple)
            h = (out[0] if is_t else out).clone()
            h[:, t_pos, :] = (h[:, t_pos, :].float() + delta).to(h.dtype)
            return (h,) + out[1:] if is_t else h

        hh = layers[layer_idx].register_forward_hook(_inj)
        try:
            logits_g = model(input_ids=inp, use_cache=False).logits[0, -1].float()
            l64 = logits_g[top64_idx]
            l64_c = l64 - l64.mean()
            rad = torch.tensor(
                rng.choice([-1.0, 1.0], size=(N_HUTCH_PROBES, N_TOP_LOGITS)),
                dtype=torch.float32,
                device="cuda:0",
            )
            for qi in range(N_HUTCH_PROBES):
                sc = torch.dot(rad[qi], l64_c)
                gq = torch.autograd.grad(sc, delta, retain_graph=(qi < N_HUTCH_PROBES - 1))[0].detach().cpu().numpy()
                G_all[si, qi, :] = gq.astype(np.float64)
        finally:
            hh.remove()
            del logits_g, delta
    return G_all


def run_check(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import run_exploratory_live_shape_sync_qwen06b_cuda as LS

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    t0_all = time.time()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    seed = int(args.seed)
    sel_layers = [int(x) for x in args.read_layers.split(",")]
    assert len(sel_layers) == 3, f"Expected 3 read layers, got {sel_layers}"
    depth_to_layer = {30: sel_layers[0], 50: sel_layers[1], 70: sel_layers[2]}

    # Step 0: Parity check against committed live-sync report if provided!
    parity_res: dict[str, Any] = {"skipped": True}
    if args.ref_report is not None and args.rerun_dir is not None and args.ref_report.exists():
        parity_res = check_seed101_parity(args.rerun_dir, args.ref_report, arms, seed)
        print(f"=== [PARITY_GATE] {json.dumps(parity_res, indent=2)} ===", flush=True)
        if not parity_res["all_passed"] and not args.ignore_parity_fail:
            raise RuntimeError(f"Parity gate failed vs committed seed-{seed} JSONs: {parity_res}")

    # Load tokenizer, held-out datasets, and frames pack (for cal_local activation covariance!)
    lfo = bool(args.local_files_only)
    tok = AutoTokenizer.from_pretrained(STUDENT_HF_ID, trust_remote_code=False, local_files_only=lfo)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    vault_rows = [json.loads(l) for l in args.vault_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    vault_texts = [str(r["text"]) for r in vault_rows]
    wt2_lines = json.loads(args.wikitext2_json.read_text(encoding="utf-8"))
    vault_seqs, wt2_chunks = _prepare_eval_batches(tok, vault_texts, wt2_lines)
    print(f"[DATA] vault_items={len(vault_seqs)}, wt2_chunks={len(wt2_chunks)}", flush=True)

    # Fixed deterministic 64-item subsets for T0b VJP output sensitivity
    rng_sub = np.random.default_rng(SEED_UNREAD)
    jac_vault_idx = sorted(rng_sub.choice(len(vault_seqs), size=min(N_JAC_ITEMS, len(vault_seqs)), replace=False).tolist())
    jac_wt2_idx = sorted(rng_sub.choice(len(wt2_chunks), size=min(N_JAC_ITEMS, len(wt2_chunks)), replace=False).tolist())
    jac_vault_seqs = [vault_seqs[i] for i in jac_vault_idx]
    jac_wt2_seqs = [wt2_chunks[i] for i in jac_wt2_idx]

    pack_z = np.load(args.frames_pack, allow_pickle=True)
    pack = {k: pack_z[k] for k in pack_z.files}
    cal_local = pack["cal_local"]

    # Load primary synced subspace from `b_prime` (or primary_sync_arm)
    sync_ref_arm = args.primary_sync_arm
    sync_br_path = args.ckpt_dir / f"live_sync_{sync_ref_arm}_s{seed}_bridge.npz"
    assert sync_br_path.exists(), f"Missing primary sync bridge file: {sync_br_path}"
    sync_br = np.load(sync_br_path)

    Q_bprime: dict[int, np.ndarray] = {}
    mu_bprime: dict[int, np.ndarray] = {}
    bridge_subspace_checks: dict[str, Any] = {}
    for d in DEPTHS_3:
        li = depth_to_layer[d]
        A_last = sync_br[f"train_last_bridge_A_{d}"].astype(np.float64)
        V_last = sync_br[f"train_last_V_s_{d}"].astype(np.float64)
        V_post = sync_br[f"post_V_s_{d}"].astype(np.float64)
        Q_A = orth_basis(A_last)
        ov_av = subspace_overlap(Q_A, V_last)
        ov_post = subspace_overlap(Q_A, V_post)
        assert ov_av > 0.9999, f"Bridge A colspace != V_s at L{li}: ov={ov_av}"
        Q_bprime[li] = Q_A
        mu_bprime[li] = sync_br[f"train_last_mu_s_{d}"].astype(np.float64).reshape(-1)
        bridge_subspace_checks[f"L{li}_d{d}"] = {
            "overlap_orthA_vs_trainLastVs": round(ov_av, 6),
            "overlap_trainLastVs_vs_postVs": round(ov_post, 6),
            "subspace_rank": int(Q_A.shape[1]),
        }
    print(f"[BRIDGE_VERIFY] {bridge_subspace_checks}", flush=True)

    # Evaluate each arm cleanly ONE model resident at a time on RTX 4090!
    torch.cuda.reset_peak_memory_stats()
    arm_results: dict[str, Any] = {}
    raw_store: dict[str, dict[str, Any]] = {}
    layer_configs = [(f"L{li}", [li]) for li in sel_layers] + [("all3", list(sel_layers))]

    for arm in arms:
        t_arm = time.time()
        print(f"\n==================== [ARM: {arm} (seed={seed})] ====================", flush=True)
        model = AutoModelForCausalLM.from_pretrained(STUDENT_HF_ID, dtype=torch.bfloat16, device_map={"": 0}, local_files_only=lfo)
        if arm != "step0":
            pt_path = args.ckpt_dir / f"live_sync_{arm}_s{seed}_bf16_state_dict.pt"
            assert pt_path.exists(), f"Missing checkpoint: {pt_path}"
            sd = torch.load(pt_path, map_location="cpu", weights_only=True)
            model.load_state_dict(sd, strict=True)
            del sd
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        layers = model.model.layers
        d_model = int(model.config.hidden_size)

        # Load arm's own saved bridge subspace (for `own_f2_subspace` companion check & layer mean mu_own)
        br_p = (
            args.ckpt_dir / "live_sync_step0_bridge.npz"
            if arm == "step0"
            else args.ckpt_dir / f"live_sync_{arm}_s{seed}_bridge.npz"
        )
        arm_br = np.load(br_p)
        Q_own: dict[int, np.ndarray] = {}
        mu_own: dict[int, np.ndarray] = {}
        own_vs_bprime_ov: dict[str, float] = {}
        for d in DEPTHS_3:
            li = depth_to_layer[d]
            if arm == "step0":
                Q_own[li] = orth_basis(arm_br[f"bridge_A_{d}"])
                mu_own[li] = arm_br[f"mu_s_{d}"].astype(np.float64).reshape(-1)
            elif f"train_last_bridge_A_{d}" in arm_br.files and arm == sync_ref_arm:
                Q_own[li] = orth_basis(arm_br[f"train_last_bridge_A_{d}"])
                mu_own[li] = arm_br[f"train_last_mu_s_{d}"].astype(np.float64).reshape(-1)
            else:
                Q_own[li] = orth_basis(arm_br[f"post_f2_bridge_A_{d}"])
                mu_own[li] = arm_br[f"post_mu_s_{d}"].astype(np.float64).reshape(-1)
            own_vs_bprime_ov[f"L{li}"] = round(subspace_overlap(Q_own[li], Q_bprime[li]), 5)

        # Extract cal_local activations to build 20 covariance-matched random 256-dim subspaces for THIS checkpoint
        H_cal = LS._extract_student_states_on_rows(model, layers, pack, cal_local, sel_layers, pad_id, batch_size=16)
        rand_subs: dict[int, list[np.ndarray]] = {}
        for li in sel_layers:
            rand_subs[li] = sample_cov_matched_subspaces(H_cal[li], k=256, n_draws=N_RAND_SUBSPACES, seed=SEED_UNREAD + li * 37)
        del H_cal

        # Baseline (unablated) NLL vectors on vault & WikiText-2
        base_vault = _eval_seqs_nll_batched(model, vault_seqs, pad_id, batch_size=16)
        base_wt2 = _eval_seqs_nll_batched(model, wt2_chunks, pad_id, batch_size=16)
        print(f"  [BASE {arm}] vault_nll={base_vault.mean():.5f} wt2_nll={base_wt2.mean():.5f} own_vs_bprime_ov={own_vs_bprime_ov}", flush=True)

        def _run_ablation(sub_map: dict[int, np.ndarray], mu_map: dict[int, np.ndarray], active_layers: list[int]) -> tuple[np.ndarray, np.ndarray]:
            hooks = []
            for li in active_layers:
                Qt = torch.tensor(sub_map[li], dtype=torch.float32, device="cuda:0")
                mt = torch.tensor(mu_map[li], dtype=torch.float32, device="cuda:0")

                def _make_hk(Q_loc, m_loc):
                    def _hk(_m, _i, out):
                        is_t = isinstance(out, tuple)
                        h = (out[0] if is_t else out).clone()
                        # Project out span(Q_loc) strictly at positions >= 1 (Item 155), centered at layer mean
                        h_pos = h[:, 1:, :].float()
                        proj = ((h_pos - m_loc) @ Q_loc) @ Q_loc.T
                        h[:, 1:, :] = (h_pos - proj).to(h.dtype)
                        return (h,) + out[1:] if is_t else h
                    return _hk

                hooks.append(layers[li].register_forward_hook(_make_hk(Qt, mt)))
            try:
                v_nll = _eval_seqs_nll_batched(model, vault_seqs, pad_id, batch_size=16)
                w_nll = _eval_seqs_nll_batched(model, wt2_chunks, pad_id, batch_size=16)
            finally:
                for hh in hooks:
                    hh.remove()
            return v_nll, w_nll

        # PART 1: Subspace Ablation across L5, L15, L22, and all3
        abl_summary: dict[str, Any] = {}
        raw_store[arm] = {"abl": {}, "jac": {}}

        for cfg_name, act_layers in layer_configs:
            # (a) Primary: fixed b' frame (ii) synced subspace (centered at THIS checkpoint's mean mu_own)
            v_bp, w_bp = _run_ablation(Q_bprime, mu_own, act_layers)
            dv_bp = v_bp - base_vault
            dw_bp = w_bp - base_wt2

            # (b) Companion: checkpoint's own frame (ii) bridge subspace (identical to (a) for b')
            if arm == sync_ref_arm:
                dv_own, dw_own = dv_bp.copy(), dw_bp.copy()
            else:
                v_own, w_own = _run_ablation(Q_own, mu_own, act_layers)
                dv_own = v_own - base_vault
                dw_own = w_own - base_wt2

            # (c) 20 covariance-matched random 256-dim subspaces
            dv_rands = np.zeros((N_RAND_SUBSPACES, len(vault_seqs)), dtype=np.float64)
            dw_rands = np.zeros((N_RAND_SUBSPACES, len(wt2_chunks)), dtype=np.float64)
            for ri in range(N_RAND_SUBSPACES):
                rmap = {li: rand_subs[li][ri] for li in act_layers}
                vr, wr = _run_ablation(rmap, mu_own, act_layers)
                dv_rands[ri] = vr - base_vault
                dw_rands[ri] = wr - base_wt2

            dv_rand_mean_per_item = dv_rands.mean(axis=0)
            dw_rand_mean_per_item = dw_rands.mean(axis=0)
            dv_rand_draw_means = dv_rands.mean(axis=1)
            dw_rand_draw_means = dw_rands.mean(axis=1)

            raw_store[arm]["abl"][cfg_name] = {
                "vault_bprime_delta": dv_bp,
                "vault_own_delta": dv_own,
                "vault_rand_mean_delta": dv_rand_mean_per_item,
                "vault_excess_bprime": dv_bp - dv_rand_mean_per_item,
                "vault_excess_own": dv_own - dv_rand_mean_per_item,
                "wt2_bprime_delta": dw_bp,
                "wt2_own_delta": dw_own,
                "wt2_rand_mean_delta": dw_rand_mean_per_item,
                "wt2_excess_bprime": dw_bp - dw_rand_mean_per_item,
                "wt2_excess_own": dw_own - dw_rand_mean_per_item,
            }

            abl_summary[cfg_name] = {
                "vault": {
                    "bprime_subspace_delta_nll": boot_ci_1d(dv_bp, SEED_UNREAD + 101),
                    "own_f2_subspace_delta_nll": boot_ci_1d(dv_own, SEED_UNREAD + 102),
                    "cov_rand_20_mean": round(float(dv_rand_draw_means.mean()), 6),
                    "cov_rand_20_sd": round(float(dv_rand_draw_means.std(ddof=1)), 6),
                    "cov_rand_20_min_max": [round(float(dv_rand_draw_means.min()), 6), round(float(dv_rand_draw_means.max()), 6)],
                    "bprime_minus_cov_rand_mean": paired_boot_diff(dv_bp, dv_rand_mean_per_item, SEED_UNREAD + 103),
                    "own_minus_cov_rand_mean": paired_boot_diff(dv_own, dv_rand_mean_per_item, SEED_UNREAD + 104),
                    "bprime_gt_cov_rand_max": bool(float(dv_bp.mean()) > float(dv_rand_draw_means.max())),
                },
                "wikitext2": {
                    "bprime_subspace_delta_nll": boot_ci_1d(dw_bp, SEED_UNREAD + 201),
                    "own_f2_subspace_delta_nll": boot_ci_1d(dw_own, SEED_UNREAD + 202),
                    "cov_rand_20_mean": round(float(dw_rand_draw_means.mean()), 6),
                    "cov_rand_20_sd": round(float(dw_rand_draw_means.std(ddof=1)), 6),
                    "cov_rand_20_min_max": [round(float(dw_rand_draw_means.min()), 6), round(float(dw_rand_draw_means.max()), 6)],
                    "bprime_minus_cov_rand_mean": paired_boot_diff(dw_bp, dw_rand_mean_per_item, SEED_UNREAD + 203),
                    "own_minus_cov_rand_mean": paired_boot_diff(dw_own, dw_rand_mean_per_item, SEED_UNREAD + 204),
                    "bprime_gt_cov_rand_max": bool(float(dw_bp.mean()) > float(dw_rand_draw_means.max())),
                },
            }
            print(
                f"  [ABL {arm:13s} {cfg_name:4s}] "
                f"vault: bp={dv_bp.mean():+.4f} own={dv_own.mean():+.4f} rand20={dv_rand_draw_means.mean():+.4f} "
                f"(exc_bp={abl_summary[cfg_name]['vault']['bprime_minus_cov_rand_mean']['mean']:+.4f}) | "
                f"wt2: bp={dw_bp.mean():+.4f} own={dw_own.mean():+.4f} rand20={dw_rand_draw_means.mean():+.4f}",
                flush=True,
            )

        # PART 2: T0b Top-64 Output-Jacobian Energy Share at L5, L15, L22
        jac_summary: dict[str, Any] = {}
        for li in sel_layers:
            lname = f"L{li}"
            jac_summary[lname] = {}
            raw_store[arm]["jac"][lname] = {}
            for dom, jseqs in (("vault", jac_vault_seqs), ("wikitext2", jac_wt2_seqs)):
                G_items = _extract_vjp_items(model, layers, jseqs, li, d_model, seed=SEED_UNREAD + li * 100 + (0 if dom == "vault" else 50))
                sh_bp = jacobian_energy_share_per_item(G_items, Q_bprime[li])
                sh_own = sh_bp.copy() if arm == sync_ref_arm else jacobian_energy_share_per_item(G_items, Q_own[li])
                sh_rands = np.stack([jacobian_energy_share_per_item(G_items, rand_subs[li][ri]) for ri in range(N_RAND_SUBSPACES)], axis=0)
                sh_rand_mean_item = sh_rands.mean(axis=0)
                sh_rand_draw_means = sh_rands.mean(axis=1)

                raw_store[arm]["jac"][lname][dom] = {
                    "bprime_share": sh_bp,
                    "own_share": sh_own,
                    "rand_mean_share": sh_rand_mean_item,
                }
                jac_summary[lname][dom] = {
                    "bprime_subspace_jac_share": boot_ci_1d(sh_bp, SEED_UNREAD + 301),
                    "own_f2_subspace_jac_share": boot_ci_1d(sh_own, SEED_UNREAD + 302),
                    "cov_rand_20_mean": round(float(sh_rand_draw_means.mean()), 6),
                    "cov_rand_20_sd": round(float(sh_rand_draw_means.std(ddof=1)), 6),
                    "cov_rand_20_min_max": [round(float(sh_rand_draw_means.min()), 6), round(float(sh_rand_draw_means.max()), 6)],
                    "bprime_minus_cov_rand_mean": paired_boot_diff(sh_bp, sh_rand_mean_item, SEED_UNREAD + 303),
                    "isotropic_null": round(256.0 / float(d_model), 6),
                }
                print(
                    f"  [JAC {arm:13s} {lname:4s} {dom:9s}] "
                    f"bp={sh_bp.mean():.4f} own={sh_own.mean():.4f} rand20={sh_rand_draw_means.mean():.4f} (iso={256.0/d_model:.3f})",
                    flush=True,
                )
            torch.cuda.empty_cache()

        arm_results[arm] = {
            "baseline_vault_nll": round(float(base_vault.mean()), 6),
            "baseline_wikitext2_nll": round(float(base_wt2.mean()), 6),
            "own_vs_bprime_subspace_overlap": own_vs_bprime_ov,
            "ablation": abl_summary,
            "jacobian_energy_share": jac_summary,
            "elapsed_sec": round(time.time() - t_arm, 2),
        }
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # PART 3: Paired Item-Bootstrap Contrasts (`b_prime - a`, `b_prime - step0`, `a - step0`, etc.)
    paired_contrasts: dict[str, Any] = {}
    pairs_to_compare = []
    if sync_ref_arm in arms and "a" in arms:
        pairs_to_compare.append((sync_ref_arm, "a"))
    if sync_ref_arm in arms and "step0" in arms:
        pairs_to_compare.append((sync_ref_arm, "step0"))
    if "a" in arms and "step0" in arms:
        pairs_to_compare.append(("a", "step0"))
    for extra in arms:
        if extra not in ("step0", "a", sync_ref_arm):
            if "a" in arms:
                pairs_to_compare.append((extra, "a"))
            if sync_ref_arm in arms:
                pairs_to_compare.append((extra, sync_ref_arm))

    for a1, a2 in pairs_to_compare:
        pkey = f"{a1}_minus_{a2}"
        p_abl = {}
        for cfg_name, _ in layer_configs:
            p_abl[cfg_name] = {}
            for dom in ("vault", "wt2"):
                p_abl[cfg_name][dom] = {
                    "bprime_subspace_delta_nll_diff": paired_boot_diff(
                        raw_store[a1]["abl"][cfg_name][f"{dom}_bprime_delta"],
                        raw_store[a2]["abl"][cfg_name][f"{dom}_bprime_delta"],
                        SEED_UNREAD + 401,
                    ),
                    "own_f2_subspace_delta_nll_diff": paired_boot_diff(
                        raw_store[a1]["abl"][cfg_name][f"{dom}_own_delta"],
                        raw_store[a2]["abl"][cfg_name][f"{dom}_own_delta"],
                        SEED_UNREAD + 402,
                    ),
                    "excess_over_cov_rand_bprime_diff": paired_boot_diff(
                        raw_store[a1]["abl"][cfg_name][f"{dom}_excess_bprime"],
                        raw_store[a2]["abl"][cfg_name][f"{dom}_excess_bprime"],
                        SEED_UNREAD + 403,
                    ),
                }
        p_jac = {}
        for li in sel_layers:
            lname = f"L{li}"
            p_jac[lname] = {}
            for dom in ("vault", "wikitext2"):
                p_jac[lname][dom] = {
                    "bprime_jac_share_diff": paired_boot_diff(
                        raw_store[a1]["jac"][lname][dom]["bprime_share"],
                        raw_store[a2]["jac"][lname][dom]["bprime_share"],
                        SEED_UNREAD + 501,
                    ),
                    "own_f2_jac_share_diff": paired_boot_diff(
                        raw_store[a1]["jac"][lname][dom]["own_share"],
                        raw_store[a2]["jac"][lname][dom]["own_share"],
                        SEED_UNREAD + 502,
                    ),
                }
        paired_contrasts[pkey] = {"ablation": p_abl, "jacobian_energy_share": p_jac}

    # Descriptive Reading Summary (Author's ~21:55 PT wording, evaluated on primary `b_prime` vs `a` on vault all3 & layers)
    descriptive_reading: dict[str, Any] = {"note": "Descriptive only (no bar)."}
    if sync_ref_arm in arm_results and "a" in arm_results:
        bp_abl_all3_v_gt_rand = bool(arm_results[sync_ref_arm]["ablation"]["all3"]["vault"]["bprime_minus_cov_rand_mean"]["ci95_gt_0"])
        bp_abl_any_layer_v_gt_rand = any(
            bool(arm_results[sync_ref_arm]["ablation"][f"L{li}"]["vault"]["bprime_minus_cov_rand_mean"]["ci95_gt_0"])
            for li in sel_layers
        )
        pk_ba = f"{sync_ref_arm}_minus_a"
        bp_abl_all3_v_gt_a = bool(paired_contrasts[pk_ba]["ablation"]["all3"]["vault"]["bprime_subspace_delta_nll_diff"]["ci95_gt_0"])
        bp_jac_any_v_gt_a = any(
            bool(paired_contrasts[pk_ba]["jacobian_energy_share"][f"L{li}"]["vault"]["bprime_jac_share_diff"]["ci95_gt_0"])
            for li in sel_layers
        )
        bp_jac_all_v_gt_a = all(
            bool(paired_contrasts[pk_ba]["jacobian_energy_share"][f"L{li}"]["vault"]["bprime_jac_share_diff"]["ci95_gt_0"])
            for li in sel_layers
        )
        if (not bp_abl_all3_v_gt_rand and not bp_abl_any_layer_v_gt_rand) and (not bp_jac_any_v_gt_a):
            verdict = "TRANSPLANTED_BUT_UNREAD"
        elif (bp_abl_all3_v_gt_rand and bp_abl_all3_v_gt_a) and bp_jac_any_v_gt_a:
            verdict = "TRANSPLANTED_AND_READ"
        else:
            verdict = "MIXED_OR_PARTIAL"
        descriptive_reading.update({
            "verdict": verdict,
            "bprime_all3_vault_abl_gt_cov_rand_ci": bp_abl_all3_v_gt_rand,
            "bprime_any_single_layer_vault_abl_gt_cov_rand_ci": bp_abl_any_layer_v_gt_rand,
            "bprime_all3_vault_abl_gt_a_ci": bp_abl_all3_v_gt_a,
            "bprime_any_layer_vault_jac_share_gt_a_ci": bp_jac_any_v_gt_a,
            "bprime_all_layers_vault_jac_share_gt_a_ci": bp_jac_all_v_gt_a,
        })

    report = {
        "status": "EXPLORATORY_LIVESYNC_TRANSPLANTED_UNREAD_COMPLETE",
        "no_bar": True,
        "authority_ref": "Author's Replies (2026-12-04 ~21:55 PT & ~22:00 PT real time): Transplanted but unread? on step0, a, b' (seed 101)",
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "gpu_name": torch.cuda.get_device_name(0),
        "peak_cuda_mem_allocated_gib": round(float(torch.cuda.max_memory_allocated() / (1024 ** 3)), 4),
        "peak_cuda_mem_reserved_gib": round(float(torch.cuda.max_memory_reserved() / (1024 ** 3)), 4),
        "seed": seed,
        "arms": arms,
        "primary_sync_arm": sync_ref_arm,
        "read_layers": sel_layers,
        "n_vault_items": len(vault_seqs),
        "n_wikitext2_chunks": len(wt2_chunks),
        "n_rand_subspaces": N_RAND_SUBSPACES,
        "n_jac_items_per_domain": N_JAC_ITEMS,
        "n_hutch_probes": N_HUTCH_PROBES,
        "parity_gate": parity_res,
        "bridge_subspace_checks": bridge_subspace_checks,
        "per_arm": arm_results,
        "paired_contrasts": paired_contrasts,
        "descriptive_reading": descriptive_reading,
        "total_elapsed_sec": round(time.time() - t0_all, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[UNREAD_DONE] verdict={descriptive_reading.get('verdict')} | "
        f"peak_alloc={report['peak_cuda_mem_allocated_gib']:.3f} GiB, "
        f"peak_res={report['peak_cuda_mem_reserved_gib']:.3f} GiB | "
        f"elapsed={report['total_elapsed_sec']:.1f}s -> {args.out_json}",
        flush=True,
    )


def run_self_test() -> None:
    print("=== Running Transplanted-But-Unread --mode self_test (CPU only) ===")
    rng = np.random.default_rng(SEED_UNREAD)
    d, k, n = 64, 16, 400
    Q_all, _ = np.linalg.qr(rng.standard_normal((d, d)))
    V_s = Q_all[:, :k]
    Q_orth = Q_all[:, k : 2 * k]
    R_p, _ = np.linalg.qr(rng.standard_normal((k, k)))
    scale_inv = np.diag(1.0 / (0.5 + rng.random(k)))
    # 1. Exact orth(bridge_A) == span(V_s)
    bridge_A = V_s @ R_p.T @ scale_inv
    Q_A = orth_basis(bridge_A)
    ov = subspace_overlap(Q_A, V_s)
    assert ov > 0.999999, f"Bridge A span mismatch: {ov}"

    # 2. Exact Jacobian energy share: read head in span(V_s) -> 1.0, unread head in Q_orth -> 0.0, rand -> ~k/d
    G_read = np.einsum("iqk,dk->iqd", rng.standard_normal((40, 8, k)), V_s)
    G_unread = np.einsum("iqk,dk->iqd", rng.standard_normal((40, 8, k)), Q_orth)
    G_iso = rng.standard_normal((40, 8, d))
    e_read = float(jacobian_energy_share_per_item(G_read, Q_A).mean())
    e_unread = float(jacobian_energy_share_per_item(G_unread, Q_A).mean())
    e_iso = float(jacobian_energy_share_per_item(G_iso, Q_A).mean())
    assert abs(e_read - 1.0) < 1e-12 and abs(e_unread - 0.0) < 1e-12 and 0.18 < e_iso < 0.32, (e_read, e_unread, e_iso)

    # 3. Synthetic centered ablation separates "read" vs "unread" heads cleanly over covariance-matched random draws
    H = rng.standard_normal((n, k)) @ V_s.T * 2.0 + rng.standard_normal((n, k)) @ Q_orth.T * 2.0 + rng.standard_normal((n, d)) * 0.2
    mu = H.mean(axis=0)
    rands = sample_cov_matched_subspaces(H, k=k, n_draws=20, seed=SEED_UNREAD + 1)

    def _loss_after_abl(W_head: np.ndarray, Q_abl: np.ndarray) -> float:
        H_abl = H - ((H - mu) @ Q_abl) @ Q_abl.T
        return float(np.mean(((H - H_abl) @ W_head) ** 2))

    l_read_sync = _loss_after_abl(V_s, Q_A)
    l_read_rand = float(np.mean([_loss_after_abl(V_s, qr) for qr in rands]))
    l_unread_sync = _loss_after_abl(Q_orth, Q_A)
    l_unread_rand = float(np.mean([_loss_after_abl(Q_orth, qr) for qr in rands]))
    assert l_read_sync > 1.8 * l_read_rand and l_unread_sync < 1e-12 < l_unread_rand, (
        l_read_sync, l_read_rand, l_unread_sync, l_unread_rand
    )
    print(
        f"  [PASS] orth(A)==V_s (ov={ov:.6f}); Jac share read={e_read:.3f}/unread={e_unread:.3f}/iso={e_iso:.3f}; "
        f"Ablation loss read(sync={l_read_sync:.2f} > rand={l_read_rand:.2f}), unread(sync={l_unread_sync:.2e} < rand={l_unread_rand:.2f})"
    )
    print("SELF_TEST_ALL_PASSED_OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Transplanted but unread? Check on saved live-sync checkpoints")
    ap.add_argument("--mode", required=True, choices=("self_test", "run"))
    ap.add_argument("--ckpt-dir", type=Path, default=Path("/tmp/livesync_ckpts"))
    ap.add_argument("--rerun-dir", type=Path, default=None)
    ap.add_argument("--ref-report", type=Path, default=None)
    ap.add_argument("--ignore-parity-fail", action="store_true")
    ap.add_argument("--frames-pack", type=Path, default=Path("/tmp/livesync_data/live_sync_frames_pack.npz"))
    ap.add_argument("--vault-jsonl", type=Path, default=Path("/tmp/livesync_data/fresh_code_vault_1000.jsonl"))
    ap.add_argument("--wikitext2-json", type=Path, default=Path("/tmp/livesync_data/wikitext2_raw_test.json"))
    ap.add_argument("--read-layers", type=str, default="5,15,22")
    ap.add_argument("--arms", type=str, default="step0,a,b_prime")
    ap.add_argument("--primary-sync-arm", type=str, default="b_prime")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--out-json", type=Path, default=Path("/tmp/exploratory_livesync_transplanted_unread_report.json"))
    args = ap.parse_args()
    if args.mode == "self_test":
        run_self_test()
    else:
        run_check(args)


if __name__ == "__main__":
    main()
