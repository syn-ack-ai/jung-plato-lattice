"""Exploratory Method Test G — Graft: A Side Channel in the Teachers' Space With a Trained Write-Back.

STATUS: EXPLORATORY_UNREGISTERED (script & dated amendment committed BEFORE running).
Any pass is strictly a candidate for pre-registered replication; all nulls reported in full.

Architecture & Setup:
  - Base `Qwen/Qwen3-0.6B` is 100% FROZEN in exact FP32 (NO LoRA anywhere).
  - Data: the Test S frozen donor bundle (`test_s_frozen_donors_22_30_50.npz`); training passages for
    fitting ONLY (`2,483` World Myth / `780` Formal Logic), held-out `world_myth_eval_380` (`380` pass)
    and `formal_logic_eval_295` (`295` pass) for scoring ONLY.
  - Blocks `6, 8, 14` (`22 / 30 / 50%` depth), ONE block per run.
  - Graft at block `b`: at each read position take a 256-dim side state `s`, compute `W s + c`
    (`W: 1024 x 256` zero-initialized, `c: 1024` zero-initialized; `263,168` trainable params), and
    add `W s + c` to the output hidden state of block `b` before running frozen blocks `b+1..27`.
  - Fixed training budget (identical across EVERY arm and seed, locked in dated amendment):
    5 paired seeds (`101..105`), `120` AdamW steps, batch size `8` passages/step, `lr = 3e-3` cosine
    decay to `3e-4`, `weight_decay = 0.0`, grad norm clip `1.0`, next-token cross-entropy strictly on
    tokens after the first read position (`t >= pts[0]`) on training passages.

Five Arms (side state `s`, each RMS-1 normalized on training split for fair optimization):
  1. `G0_oracle`: true `GPA_5Fam` 256-dim state at that read position.
  2. `G0_single`: best single teacher chosen STRICTLY on training passages (reads Test S's
     `train_selected_best_single_teacher` if `--test-s-report` is provided, else runs the exact
     same internal training-passage selection — zero held-out access).
  3. `Control_A`: the student's own top-256 PCA component at block `b` (PCA fitted strictly on
     training passages only).
  4. `Control_B`: `GPA_5Fam` state from a DIFFERENT passage (cross-passage derangement in both
     training and evaluation).
  5. `G1_learned`: output of a side-channel predictor head (`LayerNorm(1024) -> Linear(1024, 512) ->
     GELU -> Linear(512, 256)`, `658,176` params) fitted on training passages (`400` AdamW steps,
     batch `512` points, MSE + cosine loss) to predict `GPA_5Fam` from the student's block-`b` state,
     then FROZEN (reporting held-out `R^2_frob` on eval passages), then training `(W, c)` with the
     exact same 120-step budget.

Locked Decision Rules:
  - Removing the graft (and step-0 zero-init) MUST reproduce base logits to FP32 precision.
  - Teacher information is usable through a graft iff `G0_oracle - Control_A < 0` AND
    `G0_oracle - Control_B < 0` (10k paired group-bootstrap 95% CI excluding `0`);
    oracle ceiling = `-(G0_oracle - Control_A)`.
  - Consensus vs. single: `G0_oracle - G0_single` with 95% CI.
  - Learned graft works iff `G1_learned - Control_A < 0` (CI excluding `0`); reports `G1` as a
    fraction of the oracle ceiling `(G1 - Control_A) / (G0 - Control_A)`.
  - If `G0_oracle` does not beat `Control_A`, states so plainly.
  - Reports trained parameter counts and added inference cost (FLOPs/read-pt + measured ms/passage).
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_ID = "Qwen/Qwen3-0.6B"
DEPTHS = (22, 30, 50)
DEPTH_TO_BLOCK = {22: 6, 30: 8, 50: 14}
SEEDS = (101, 102, 103, 104, 105)
TEACHERS_5 = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b")
ARMS_G = ("G0_oracle", "G0_single", "Control_A", "Control_B", "G1_learned")

# Locked fixed training hyperparameters (stated verbatim in dated amendment before running!)
GRAFT_STEPS = 120
GRAFT_BATCH_SIZE = 8
GRAFT_LR = 3e-3
GRAFT_LR_MIN = 3e-4
GRAFT_HEAD_STEPS = 400
GRAFT_HEAD_BATCH = 512
GRAFT_HEAD_LR = 1e-3


def five_seed_t_ci(seed_diffs: list):
    arr = np.asarray(seed_diffs, dtype=np.float64)
    m = float(arr.mean())
    if len(arr) < 2:
        return {"mean": round(m, 6), "sd": 0.0, "t_ci95": [round(m, 6), round(m, 6)], "excludes_zero": False}
    sd = float(arr.std(ddof=1))
    se = sd / math.sqrt(len(arr))
    half = 2.7764451051977987 * se  # t_{0.975, df=4}
    return {
        "mean": round(m, 6),
        "sd": round(sd, 6),
        "se": round(se, 6),
        "t_ci95": [round(m - half, 6), round(m + half, 6)],
        "excludes_zero": bool((m - half) > 0.0 or (m + half) < 0.0),
        "sig_improves_lt_0": bool((m + half) < 0.0),
    }


def make_g1_predictor_head(d_in: int = 1024, d_hid: int = 512, d_out: int = 256):
    import torch.nn as nn
    return nn.Sequential(
        nn.LayerNorm(d_in),
        nn.Linear(d_in, d_hid),
        nn.GELU(),
        nn.Linear(d_hid, d_out),
    )


def fit_g1_predictor_head_fp32(H_tr: np.ndarray, Z_tr: np.ndarray, H_ev: np.ndarray, Z_ev: np.ndarray, seed: int, dev):
    """Fit `G1` predictor head strictly on training read-position states, freeze, and report held-out R^2_frob."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    np.random.seed(seed)
    head = make_g1_predictor_head(H_tr.shape[1], 512, Z_tr.shape[1]).to(dev, dtype=torch.float32)
    opt = torch.optim.AdamW(head.parameters(), lr=GRAFT_HEAD_LR, weight_decay=1e-4)

    H_tr_t = torch.from_numpy(H_tr).to(dev, dtype=torch.float32)
    Z_tr_t = torch.from_numpy(Z_tr).to(dev, dtype=torch.float32)
    N = H_tr_t.shape[0]
    rng = np.random.default_rng(seed + 77)

    head.train()
    for _ in range(GRAFT_HEAD_STEPS):
        idx = rng.integers(0, N, size=min(GRAFT_HEAD_BATCH, N))
        idx_t = torch.from_numpy(idx).to(dev, dtype=torch.long)
        pred = head(H_tr_t[idx_t])
        tgt = Z_tr_t[idx_t]
        mse = F.mse_loss(pred, tgt)
        cos = 1.0 - F.cosine_similarity(pred, tgt, dim=-1).mean()
        loss = mse + 0.25 * cos
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()

    head.eval()
    for p in head.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        pred_tr = []
        for i in range(0, len(H_tr), 1024):
            pred_tr.append(head(H_tr_t[i : i + 1024]).cpu().numpy())
        pred_tr = np.concatenate(pred_tr, axis=0).astype(np.float32)

        H_ev_t = torch.from_numpy(H_ev).to(dev, dtype=torch.float32)
        pred_ev = []
        for i in range(0, len(H_ev), 1024):
            pred_ev.append(head(H_ev_t[i : i + 1024]).cpu().numpy())
        pred_ev = np.concatenate(pred_ev, axis=0).astype(np.float32)

    # Held-out R^2_frob predicting GPA_5Fam on eval passages (strictly out-of-sample!)
    z_ev64 = Z_ev.astype(np.float64)
    p_ev64 = pred_ev.astype(np.float64)
    sst = float(np.sum((z_ev64 - z_ev64.mean(axis=0, keepdims=True)) ** 2))
    sse = float(np.sum((z_ev64 - p_ev64) ** 2))
    r2_ev = 1.0 - sse / max(1e-12, sst)
    cos_ev = float(np.mean(
        np.sum(z_ev64 * p_ev64, axis=1)
        / np.maximum(1e-12, np.linalg.norm(z_ev64, axis=1) * np.linalg.norm(p_ev64, axis=1))
    ))
    n_head_params = sum(int(p.numel()) for p in head.parameters())
    return head, pred_tr, pred_ev, round(r2_ev, 5), round(cos_ev, 5), n_head_params


def run_from_block_b_fp32(model, h_b, mask_4d, pos_ids, block_idx: int):
    """Run frozen blocks `block_idx + 1 .. 27 -> RMSNorm -> lm_head` in FP32."""
    h = h_b
    pos_emb = model.model.rotary_emb(h, pos_ids)
    for li in range(block_idx + 1, len(model.model.layers)):
        out = model.model.layers[li](h, attention_mask=mask_4d, position_ids=pos_ids, position_embeddings=pos_emb)
        h = out[0] if isinstance(out, tuple) else out
    h = model.model.norm(h)
    return model.lm_head(h)


def train_graft_wc_fp32(
    model,
    tr_seqs: list,
    tr_pts_list: list,
    tr_po: np.ndarray,
    s_tr: np.ndarray,
    block_idx: int,
    pad_id: int,
    dev,
    seed: int,
    steps: int = GRAFT_STEPS,
    batch_size: int = GRAFT_BATCH_SIZE,
):
    """Train ONLY zero-initialized linear graft `W s + c` (`W: 1024x256`, `c: 1024`) on frozen base Qwen3-0.6B
    via next-token cross-entropy strictly on tokens after the first read position (`t >= pts[0]`)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    d_model = model.config.hidden_size  # 1024
    d_side = s_tr.shape[1]              # 256
    W = nn.Parameter(torch.zeros((d_model, d_side), dtype=torch.float32, device=dev))
    c = nn.Parameter(torch.zeros((d_model,), dtype=torch.float32, device=dev))
    opt = torch.optim.AdamW([W, c], lr=GRAFT_LR, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=GRAFT_LR_MIN)

    # Exact deterministic passage batch schedule shared identically across ALL arms for a given seed!
    rng = np.random.default_rng(seed * 1009 + block_idx * 17)
    n_tr = len(tr_seqs)
    s_tr_t = torch.from_numpy(s_tr).to(dev, dtype=torch.float32)

    t0 = time.time()
    losses = []
    for step in range(steps):
        p_idxs = rng.integers(0, n_tr, size=batch_size).tolist()
        b_seqs = [tr_seqs[pi] for pi in p_idxs]
        b_pts = [tr_pts_list[pi] for pi in p_idxs]
        mx = max(len(x) for x in b_seqs)
        B = len(b_seqs)

        inp = torch.full((B, mx), pad_id, dtype=torch.long, device=dev)
        am = torch.zeros((B, mx), dtype=torch.long, device=dev)
        for bi, seq in enumerate(b_seqs):
            inp[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=dev)
            am[bi, : len(seq)] = 1

        # Forward through FROZEN blocks 0..block_idx with NO gradient graph (bit-exact & fast!)
        with torch.no_grad():
            h = model.model.embed_tokens(inp)
            pos_ids = torch.arange(mx, device=dev).unsqueeze(0).expand(B, mx)
            mask_4d = torch.triu(torch.full((mx, mx), float("-inf"), dtype=torch.float32, device=dev), diagonal=1)
            mask_4d = mask_4d.unsqueeze(0).unsqueeze(0).expand(B, 1, mx, mx).clone()
            pad_mask = (am == 0).unsqueeze(1).unsqueeze(2)
            mask_4d = mask_4d.masked_fill(pad_mask, float("-inf"))
            pos_emb = model.model.rotary_emb(h, pos_ids)
            for li in range(block_idx + 1):
                out = model.model.layers[li](h, attention_mask=mask_4d, position_ids=pos_ids, position_embeddings=pos_emb)
                h = out[0] if isinstance(out, tuple) else out

        # Add trainable graft `W s + c` ONLY at read positions of each passage
        h_in = h.detach().clone()
        delta = torch.zeros_like(h_in)
        for bi, pi in enumerate(p_idxs):
            pts = b_pts[bi]
            p0, p1 = int(tr_po[pi]), int(tr_po[pi + 1])
            s_p = s_tr_t[p0:p1]  # (K, 256)
            w_add = F.linear(s_p, W, c)  # (K, 1024)
            pt_t = torch.tensor(pts, dtype=torch.long, device=dev)
            delta[bi, pt_t, :] = w_add
        h_graft = h_in + delta

        # Run frozen blocks block_idx+1..27 -> lm_head WITH grad flowing strictly into (W, c)
        logits = run_from_block_b_fp32(model, h_graft, mask_4d, pos_ids, block_idx)

        # Next-token CE strictly on tokens after first read position (`t >= pts[0]`)
        tot_loss = 0.0
        tot_tok = 0
        for bi, seq in enumerate(b_seqs):
            L = len(seq)
            t_start = int(b_pts[bi][0])
            if L - 1 <= t_start:
                continue
            lg = logits[bi, t_start : L - 1, :]
            tg = inp[bi, t_start + 1 : L]
            tot_loss = tot_loss + F.cross_entropy(lg, tg, reduction="sum")
            tot_tok += int(tg.numel())

        loss = tot_loss / max(1, tot_tok)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([W, c], 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss.item()))

    w_fro = float(torch.linalg.norm(W.detach()).item())
    c_norm = float(torch.linalg.norm(c.detach()).item())
    return W.detach(), c.detach(), {
        "loss_step0": round(losses[0], 5),
        "loss_final": round(losses[-1], 5),
        "loss_last10_mean": round(float(np.mean(losses[-10:])), 5),
        "W_fro": round(w_fro, 5),
        "c_norm": round(c_norm, 5),
        "train_wall_sec": round(time.time() - t0, 2),
    }


def eval_graft_dataset_fp32(
    model,
    ev_seqs: list,
    ev_pts_list: list,
    ev_po: np.ndarray,
    ev_dists_list: list,
    pad_id: int,
    dev,
    block_idx: int,
    W=None,
    c=None,
    s_ev: np.ndarray = None,
    batch_size: int = 8,
    ts_mod=None,
):
    """Evaluate exact FP32 raw & cv2 NLL + A1 distance bins with optional trained graft `(W, c)` at block `block_idx`.
    Also measures exact wall-clock ms/passage for inference cost accounting."""
    import torch
    import torch.nn.functional as F

    t0 = time.time()
    n_items = len(ev_seqs)
    n_bins = len(ts_mod.A1_BINS)
    item_tok = np.zeros(n_items, dtype=np.float64)
    item_raw_sum = np.zeros(n_items, dtype=np.float64)
    item_grid_sum = np.zeros((n_items, len(ts_mod.T_GRID)), dtype=np.float64)
    bin_tok = np.zeros((n_bins, n_items), dtype=np.float64)
    bin_grid_sum = np.zeros((n_bins, n_items, len(ts_mod.T_GRID)), dtype=np.float64)
    sample_logits = None

    s_ev_t = torch.from_numpy(s_ev).to(dev, dtype=torch.float32) if s_ev is not None else None

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_inf0 = time.time()

    with torch.no_grad():
        for start in range(0, n_items, batch_size):
            end = min(n_items, start + batch_size)
            b_seqs = ev_seqs[start:end]
            b_pts = ev_pts_list[start:end]
            mx = max(len(x) for x in b_seqs)
            B = len(b_seqs)

            inp = torch.full((B, mx), pad_id, dtype=torch.long, device=dev)
            am = torch.zeros((B, mx), dtype=torch.long, device=dev)
            for bi, seq in enumerate(b_seqs):
                inp[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=dev)
                am[bi, : len(seq)] = 1

            h = model.model.embed_tokens(inp)
            pos_ids = torch.arange(mx, device=dev).unsqueeze(0).expand(B, mx)
            mask_4d = torch.triu(torch.full((mx, mx), float("-inf"), dtype=torch.float32, device=dev), diagonal=1)
            mask_4d = mask_4d.unsqueeze(0).unsqueeze(0).expand(B, 1, mx, mx).clone()
            pad_mask = (am == 0).unsqueeze(1).unsqueeze(2)
            mask_4d = mask_4d.masked_fill(pad_mask, float("-inf"))
            pos_emb = model.model.rotary_emb(h, pos_ids)

            for li in range(block_idx + 1):
                out = model.model.layers[li](h, attention_mask=mask_4d, position_ids=pos_ids, position_embeddings=pos_emb)
                h = out[0] if isinstance(out, tuple) else out

            if W is not None and s_ev_t is not None:
                for bi in range(B):
                    gi = start + bi
                    pts = b_pts[bi]
                    p0, p1 = int(ev_po[gi]), int(ev_po[gi + 1])
                    s_p = s_ev_t[p0:p1]
                    w_add = F.linear(s_p, W, c)
                    pt_t = torch.tensor(pts, dtype=torch.long, device=dev)
                    h[bi, pt_t, :] = h[bi, pt_t, :] + w_add

            logits = run_from_block_b_fp32(model, h, mask_4d, pos_ids, block_idx)
            if sample_logits is None:
                sample_logits = logits[0, : min(32, len(b_seqs[0])), :64].cpu().numpy()

            for bi in range(B):
                gi = start + bi
                L = len(b_seqs[bi])
                t_start = int(b_pts[bi][0])
                if L - 1 <= t_start:
                    continue
                lg = logits[bi, t_start : L - 1, :]
                tg = inp[bi, t_start + 1 : L]
                n_tok = int(tg.numel())
                item_tok[gi] = float(n_tok)

                dists_p = ev_dists_list[gi]
                assert len(dists_p) == n_tok, f"dist len mismatch: {len(dists_p)} vs {n_tok}"
                bin_masks = [np.array([fn(int(d)) for d in dists_p], dtype=bool) for _, fn in ts_mod.A1_BINS]
                for b_i, bm in enumerate(bin_masks):
                    bin_tok[b_i, gi] = float(bm.sum())

                raw_l = F.cross_entropy(lg, tg, reduction="none")
                item_raw_sum[gi] = float(raw_l.sum().item())

                for ti, Tv in enumerate(ts_mod.T_GRID):
                    if abs(Tv - 1.0) < 1e-9:
                        lt = raw_l
                    else:
                        lt = F.cross_entropy(lg / float(Tv), tg, reduction="none")
                    item_grid_sum[gi, ti] = float(lt.sum().item())
                    lt_np = lt.cpu().numpy()
                    for b_i, bm in enumerate(bin_masks):
                        if bm.any():
                            bin_grid_sum[b_i, gi, ti] = float(lt_np[bm].sum())

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    inf_ms_per_pass = 1000.0 * (time.time() - t_inf0) / max(1, n_items)

    # Exact 2-fold temperature calibration (`cv2`)
    item_cv2_sum = np.zeros(n_items, dtype=np.float64)
    bin_cv2_sum = np.zeros((n_bins, n_items), dtype=np.float64)
    cv2_Ts = []
    for f in (0, 1):
        tr_m = (np.arange(n_items) % 2) != f
        te_m = ~tr_m
        best_ti = int(np.argmin(item_grid_sum[tr_m].sum(axis=0)))
        cv2_Ts.append(float(ts_mod.T_GRID[best_ti]))
        item_cv2_sum[te_m] = item_grid_sum[te_m, best_ti]
        bin_cv2_sum[:, te_m] = bin_grid_sum[:, te_m, best_ti]

    tot_tok = float(item_tok.sum())
    return {
        "n_tokens": int(tot_tok),
        "nll_T1": round(float(item_raw_sum.sum() / max(1.0, tot_tok)), 6),
        "cv2_nll": round(float(item_cv2_sum.sum() / max(1.0, tot_tok)), 6),
        "cv2_T": cv2_Ts,
        "inf_ms_per_passage": round(inf_ms_per_pass, 3),
        "item_tok": item_tok,
        "item_raw_sum": item_raw_sum,
        "item_cv2_sum": item_cv2_sum,
        "bin_tok": bin_tok,
        "bin_cv2_sum": bin_cv2_sum,
        "sample_logits": sample_logits,
        "wall_sec": round(time.time() - t0, 2),
    }


def eval_random_g1_head_fp32(H_tr: np.ndarray, H_ev: np.ndarray, seed: int, dev):
    """Item 47a (`Control_A_mlp_random`): exact `make_g1_predictor_head` architecture (658,176 params)
    at random init, frozen, NEVER trained; input = full 1,024-d student state, output = 256-d."""
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    head = make_g1_predictor_head(H_tr.shape[1], 512, 256).to(dev, dtype=torch.float32)
    head.eval()
    for p in head.parameters():
        p.requires_grad_(False)

    H_tr_t = torch.from_numpy(H_tr).to(dev, dtype=torch.float32)
    H_ev_t = torch.from_numpy(H_ev).to(dev, dtype=torch.float32)
    with torch.no_grad():
        pred_tr = np.concatenate([head(H_tr_t[i : i + 1024]).cpu().numpy() for i in range(0, len(H_tr), 1024)], axis=0).astype(np.float32)
        pred_ev = np.concatenate([head(H_ev_t[i : i + 1024]).cpu().numpy() for i in range(0, len(H_ev), 1024)], axis=0).astype(np.float32)
    n_head_params = sum(int(p.numel()) for p in head.parameters())
    return head, pred_tr, pred_ev, n_head_params


def run_item47_mlp_controls(args):
    """Item 47 (labelled: 'control added after Test G results were seen'): matched frozen-MLP self-controls
    (`Control_A_mlp_random` [47a], `Control_A_mlp_self` [47b]) plus exact-parity `G1_learned` on `g4`,
    same script, budget, seeds 101-105, blocks 6/8/14, both datasets. Reports `G1_learned` minus each
    control per cell and per A1 bin with BOTH 10k group-bootstrap and 5-seed t-CIs (47c-47d)."""
    t0 = time.time()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str(SCRIPT_DIR))
    import run_exploratory_test_s_swap_ceiling_cuda as ts

    assert args.donors_npz.exists(), f"Missing frozen donor bundle: {args.donors_npz}"
    dt = dict(np.load(args.donors_npz, allow_pickle=True))
    meta = json.loads(str(dt["meta_json"]))
    committed_g = json.loads(args.committed_test_g_report.read_text()) if (args.committed_test_g_report and args.committed_test_g_report.exists()) else None

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[TEST_G:ITEM47] Device={dev} ({gpu_name}) | Loading FROZEN base {MODEL_ID} in exact FP32...", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    ARMS_47 = ("G1_learned", "Control_A_mlp_random", "Control_A_mlp_self")
    results_by_dataset = {}
    n_cells_passing_both = 0
    cells_summary = []

    def _norm_tr_ev(z_tr, z_ev):
        z_tr64 = np.asarray(z_tr, dtype=np.float64)
        z_ev64 = np.asarray(z_ev, dtype=np.float64)
        rms = max(1e-12, float(np.sqrt(np.mean(z_tr64 ** 2))))
        return (z_tr64 / rms).astype(np.float32), (z_ev64 / rms).astype(np.float32)

    for ds_label, ds_info in meta["datasets"].items():
        pfx = ds_info["prefix"]
        tr_if, tr_io = dt[f"{pfx}_tr_ids_flat"], dt[f"{pfx}_tr_ids_off"]
        tr_pf, tr_po = dt[f"{pfx}_tr_pts_flat"], dt[f"{pfx}_tr_pts_off"]
        ev_if, ev_io = dt[f"{pfx}_ev_ids_flat"], dt[f"{pfx}_ev_ids_off"]
        ev_pf, ev_po = dt[f"{pfx}_ev_pts_flat"], dt[f"{pfx}_ev_pts_off"]

        n_tr = len(tr_io) - 1
        n_ev = len(ev_io) - 1
        tr_seqs = [tr_if[int(tr_io[i]) : int(tr_io[i + 1])].astype(np.int64)[:512].tolist() for i in range(n_tr)]
        tr_pts_list = [np.clip(tr_pf[int(tr_po[i]) : int(tr_po[i + 1])].astype(np.int64), 0, len(tr_seqs[i]) - 1).tolist() for i in range(n_tr)]
        ev_seqs = [ev_if[int(ev_io[i]) : int(ev_io[i + 1])].astype(np.int64)[:512].tolist() for i in range(n_ev)]
        ev_pts_list = [np.clip(ev_pf[int(ev_po[i]) : int(ev_po[i + 1])].astype(np.int64), 0, len(ev_seqs[i]) - 1).tolist() for i in range(n_ev)]
        ev_dists_list = [ts.compute_signed_distances_for_passage(len(ev_seqs[i]), ev_pts_list[i]) for i in range(n_ev)]

        print(f"\n[TEST_G:ITEM47:{ds_label}] Extracting frozen base student states (train={n_tr}, eval={n_ev})...", flush=True)
        H_tr = ts.extract_student_states_fp32(model, tr_if, tr_io, tr_pf, tr_po, pad_id, dev, batch_size=args.batch_size)
        H_ev = ts.extract_student_states_fp32(model, ev_if, ev_io, ev_pf, ev_po, pad_id, dev, batch_size=args.batch_size)

        no_graft = eval_graft_dataset_fp32(
            model, ev_seqs, ev_pts_list, ev_po, ev_dists_list, pad_id, dev,
            block_idx=DEPTH_TO_BLOCK[30], W=None, c=None, s_ev=None, batch_size=args.batch_size, ts_mod=ts,
        )

        ds_out = {
            "n_train_passages": n_tr,
            "n_eval_passages": n_ev,
            "n_scored_tokens_after_first_read": no_graft["n_tokens"],
            "base_no_graft": {
                "nll_T1": no_graft["nll_T1"],
                "cv2_nll": no_graft["cv2_nll"],
                "cv2_T": no_graft["cv2_T"],
                "inf_ms_per_passage": no_graft["inf_ms_per_passage"],
            },
            "by_depth": {},
        }

        for dep in DEPTHS:
            blk = DEPTH_TO_BLOCK[dep]
            dk = f"d{dep}_L{blk}"

            # Zero-graft parity assertion (exact FP32 guard)
            W0 = torch.zeros((model.config.hidden_size, 256), dtype=torch.float32, device=dev)
            c0 = torch.zeros((model.config.hidden_size,), dtype=torch.float32, device=dev)
            gpa_tr_raw = dt[f"{pfx}_d{dep}_GPA_5Fam_tr"].astype(np.float32)
            gpa_ev_raw = dt[f"{pfx}_d{dep}_GPA_5Fam_ev"].astype(np.float32)
            parity = eval_graft_dataset_fp32(
                model, ev_seqs, ev_pts_list, ev_po, ev_dists_list, pad_id, dev,
                block_idx=blk, W=W0, c=c0, s_ev=gpa_ev_raw, batch_size=args.batch_size, ts_mod=ts,
            )
            max_lg_diff = float(np.max(np.abs(parity["sample_logits"] - no_graft["sample_logits"])))
            assert max_lg_diff < 1e-5 and abs(parity["nll_T1"] - no_graft["nll_T1"]) < 1e-6

            # Student top-256 PCA target strictly on training passages (exact Control_A target for 47b)
            Ht = H_tr[dep].astype(np.float64)
            mu_S = Ht.mean(axis=0, keepdims=True)
            Hc = Ht - mu_S
            vals, vecs = np.linalg.eigh((Hc.T @ Hc) / float(len(Hc)))
            V_S = vecs[:, np.argsort(vals)[::-1][:256]]
            U_tr = Hc @ V_S
            U_ev = (H_ev[dep].astype(np.float64) - mu_S) @ V_S
            u_rms = max(1e-12, float(np.sqrt(np.mean(U_tr ** 2))))
            ctrl_a_tr = (U_tr / u_rms).astype(np.float32)
            ctrl_a_ev = (U_ev / u_rms).astype(np.float32)

            g0_tr, g0_ev = _norm_tr_ev(gpa_tr_raw, gpa_ev_raw)

            arm_evals = {a: [] for a in ARMS_47}
            arm_train_diags = {a: [] for a in ARMS_47}
            g1_r2s, self_r2s = [], []
            n_hp_chk = None

            for sd in SEEDS:
                # 1. Exact G1_learned reproduction for exact paired bootstrap & 5-seed t parity
                _, g1_tr_raw, g1_ev_raw, r2_g1, _cos_g1, n_hp = fit_g1_predictor_head_fp32(
                    H_tr[dep], g0_tr, H_ev[dep], g0_ev, seed=sd * 31 + blk, dev=dev
                )
                g1_tr, g1_ev = _norm_tr_ev(g1_tr_raw, g1_ev_raw)
                g1_r2s.append(r2_g1)
                n_hp_chk = n_hp

                # 2. Item 47a: Control_A_mlp_random (658,176-param g_phi at random init, frozen, never trained)
                _, rnd_tr_raw, rnd_ev_raw, n_hp_rnd = eval_random_g1_head_fp32(
                    H_tr[dep], H_ev[dep], seed=sd * 31 + blk, dev=dev
                )
                assert n_hp_rnd == n_hp == 658176, f"Param count mismatch: {n_hp_rnd} vs {n_hp}"
                rnd_tr, rnd_ev = _norm_tr_ev(rnd_tr_raw, rnd_ev_raw)

                # 3. Item 47b: Control_A_mlp_self (exact g_phi recipe & 400 steps predicting student top-256 PCA)
                _, slf_tr_raw, slf_ev_raw, r2_slf, _cos_slf, n_hp_slf = fit_g1_predictor_head_fp32(
                    H_tr[dep], ctrl_a_tr, H_ev[dep], ctrl_a_ev, seed=sd * 31 + blk, dev=dev
                )
                assert n_hp_slf == n_hp == 658176
                slf_tr, slf_ev = _norm_tr_ev(slf_tr_raw, slf_ev_raw)
                self_r2s.append(r2_slf)

                side_states = {
                    "G1_learned": (g1_tr, g1_ev),
                    "Control_A_mlp_random": (rnd_tr, rnd_ev),
                    "Control_A_mlp_self": (slf_tr, slf_ev),
                }
                for arm in ARMS_47:
                    s_tr_a, s_ev_a = side_states[arm]
                    W_a, c_a, tdiag = train_graft_wc_fp32(
                        model, tr_seqs, tr_pts_list, tr_po, s_tr_a,
                        block_idx=blk, pad_id=pad_id, dev=dev, seed=sd,
                    )
                    ev_r = eval_graft_dataset_fp32(
                        model, ev_seqs, ev_pts_list, ev_po, ev_dists_list, pad_id, dev,
                        block_idx=blk, W=W_a, c=c_a, s_ev=s_ev_a, batch_size=args.batch_size, ts_mod=ts,
                    )
                    arm_evals[arm].append(ev_r)
                    arm_train_diags[arm].append({"seed": sd, **tdiag})
                    del W_a, c_a

                print(
                    f"  [ITEM47 {ds_label[:10]} {dk} s={sd}] "
                    + " | ".join(f"{a}={arm_evals[a][-1]['cv2_nll'] - no_graft['cv2_nll']:+.5f}" for a in ARMS_47)
                    + f" | self_R2={r2_slf:.4f}",
                    flush=True,
                )

            # Verify parity of G1_learned against committed Test G JSON (if provided)
            g1_mean_cv2 = round(float(np.mean([r["cv2_nll"] for r in arm_evals["G1_learned"]])), 6)
            g1_parity_diff = None
            if committed_g is not None:
                ref_g1 = committed_g["results_by_dataset"][ds_label]["by_depth"][dk]["by_arm"]["G1_learned"]["mean_cv2_nll"]
                g1_parity_diff = round(abs(g1_mean_cv2 - ref_g1), 6)
                print(f"  [ITEM47 PARITY {ds_label[:10]} {dk}] G1_learned cv2={g1_mean_cv2:.6f} vs committed={ref_g1:.6f} (abs_diff={g1_parity_diff:.6f})", flush=True)
                assert g1_parity_diff < 2e-3, f"G1_learned parity drift too large at {ds_label} {dk}: {g1_parity_diff}"

            def _paired_summary_with_bin_t(runs_a: list, runs_b: list, seed_b: int):
                mean_cv2_a = np.mean([r["item_cv2_sum"] for r in runs_a], axis=0)
                mean_cv2_b = np.mean([r["item_cv2_sum"] for r in runs_b], axis=0)
                mean_raw_a = np.mean([r["item_raw_sum"] for r in runs_a], axis=0)
                mean_raw_b = np.mean([r["item_raw_sum"] for r in runs_b], axis=0)
                boot_cv2 = ts.paired_group_boot_nll_diff(mean_cv2_a, mean_cv2_b, no_graft["item_tok"], seed=seed_b)
                boot_raw = ts.paired_group_boot_nll_diff(mean_raw_a, mean_raw_b, no_graft["item_tok"], seed=seed_b + 1)
                if len(runs_a) == len(runs_b) and len(runs_a) > 1:
                    s_cv2 = [ra["cv2_nll"] - rb["cv2_nll"] for ra, rb in zip(runs_a, runs_b)]
                    s_raw = [ra["nll_T1"] - rb["nll_T1"] for ra, rb in zip(runs_a, runs_b)]
                else:
                    s_cv2 = [ra["cv2_nll"] - runs_b[0]["cv2_nll"] for ra in runs_a]
                    s_raw = [ra["nll_T1"] - runs_b[0]["nll_T1"] for ra in runs_a]
                by_bin = {}
                for bi, (bname, _) in enumerate(ts.A1_BINS):
                    btok = no_graft["bin_tok"][bi]
                    tot_bt = max(1.0, float(btok.sum()))
                    ba = np.mean([r["bin_cv2_sum"][bi] for r in runs_a], axis=0)
                    bb = np.mean([r["bin_cv2_sum"][bi] for r in runs_b], axis=0)
                    b_boot = ts.paired_group_boot_nll_diff(ba, bb, btok, seed=seed_b + 10 + bi)
                    if len(runs_a) == len(runs_b) and len(runs_a) > 1:
                        sb = [float(ra["bin_cv2_sum"][bi].sum() - rb["bin_cv2_sum"][bi].sum()) / tot_bt for ra, rb in zip(runs_a, runs_b)]
                    else:
                        sb = [float(ra["bin_cv2_sum"][bi].sum() - runs_b[0]["bin_cv2_sum"][bi].sum()) / tot_bt for ra in runs_a]
                    by_bin[bname] = {
                        "boot_cv2": b_boot,
                        "seed_t_cv2": five_seed_t_ci(sb),
                    }
                return {
                    "boot_cv2": boot_cv2,
                    "boot_raw": boot_raw,
                    "seed_t_cv2": five_seed_t_ci(s_cv2),
                    "seed_t_raw": five_seed_t_ci(s_raw),
                    "by_a1_bin_cv2": by_bin,
                }

            by_arm_summary = {}
            for ai, arm in enumerate(ARMS_47):
                by_arm_summary[arm] = {
                    "mean_cv2_nll": round(float(np.mean([r["cv2_nll"] for r in arm_evals[arm]])), 6),
                    "mean_raw_nll": round(float(np.mean([r["nll_T1"] for r in arm_evals[arm]])), 6),
                    "mean_inf_ms_per_passage": round(float(np.mean([r["inf_ms_per_passage"] for r in arm_evals[arm]])), 3),
                    "minus_no_graft": _paired_summary_with_bin_t(arm_evals[arm], [no_graft], seed_b=11000 + blk * 100 + ai * 20),
                    "train_diags_by_seed": arm_train_diags[arm],
                }

            g1_vs_rnd = _paired_summary_with_bin_t(arm_evals["G1_learned"], arm_evals["Control_A_mlp_random"], seed_b=15000 + blk * 100)
            g1_vs_slf = _paired_summary_with_bin_t(arm_evals["G1_learned"], arm_evals["Control_A_mlp_self"], seed_b=15100 + blk * 100)
            slf_vs_rnd = _paired_summary_with_bin_t(arm_evals["Control_A_mlp_self"], arm_evals["Control_A_mlp_random"], seed_b=15200 + blk * 100)

            beats_rnd_both = bool(g1_vs_rnd["boot_cv2"]["sig_improves_lt_0"] and g1_vs_rnd["seed_t_cv2"]["sig_improves_lt_0"])
            beats_slf_both = bool(g1_vs_slf["boot_cv2"]["sig_improves_lt_0"] and g1_vs_slf["seed_t_cv2"]["sig_improves_lt_0"])
            cell_pass = bool(beats_rnd_both and beats_slf_both)
            if cell_pass:
                n_cells_passing_both += 1
            cells_summary.append({
                "dataset": ds_label,
                "cell": dk,
                "G1_minus_mlp_random_cv2": g1_vs_rnd["boot_cv2"]["diff"],
                "G1_minus_mlp_random_both_ci_lt0": beats_rnd_both,
                "G1_minus_mlp_self_cv2": g1_vs_slf["boot_cv2"]["diff"],
                "G1_minus_mlp_self_both_ci_lt0": beats_slf_both,
                "passes_47d_cell": cell_pass,
            })

            ds_out["by_depth"][dk] = {
                "block_idx": blk,
                "graft_removed_parity_verified": True,
                "graft_removed_max_abs_logit_diff": float(f"{max_lg_diff:.3e}"),
                "g1_parity_abs_diff_vs_committed_test_g": g1_parity_diff,
                "g1_predictor_head_params": n_hp_chk,
                "g1_predictor_head_heldout_r2_mean": round(float(np.mean(g1_r2s)), 5),
                "control_a_mlp_self_heldout_r2_by_seed": self_r2s,
                "control_a_mlp_self_heldout_r2_mean": round(float(np.mean(self_r2s)), 5),
                "by_arm": by_arm_summary,
                "item47c_contrasts": {
                    "G1_learned_minus_Control_A_mlp_random": g1_vs_rnd,
                    "G1_learned_minus_Control_A_mlp_self": g1_vs_slf,
                    "Control_A_mlp_self_minus_Control_A_mlp_random": slf_vs_rnd,
                },
                "cell_verdict_47d": {
                    "beats_mlp_random_both_cis": beats_rnd_both,
                    "beats_mlp_self_both_cis": beats_slf_both,
                    "passes_cell": cell_pass,
                },
            }
            print(
                f"  [ITEM47 SUMMARY {ds_label[:10]} {dk}] G1-mlp_rnd={g1_vs_rnd['boot_cv2']['diff']:+.6f} (both={beats_rnd_both}) | "
                f"G1-mlp_self={g1_vs_slf['boot_cv2']['diff']:+.6f} (both={beats_slf_both}) | pass={cell_pass}",
                flush=True,
            )

        results_by_dataset[ds_label] = ds_out

    verdict_47 = {
        "n_cells_passing_both_controls_and_both_cis": n_cells_passing_both,
        "n_cells_total": 6,
        "threshold_cells": 4,
        "passes_47d": bool(n_cells_passing_both >= 4),
        "plain_reading": (
            "TEACHER_SUPERVISION_ADDS_USABLE_INFO_NO_TEACHER_AT_INFERENCE"
            if n_cells_passing_both >= 4
            else "G1_EDGE_IS_NONLINEAR_SELF_FEATURES"
        ),
        "cells": cells_summary,
    }

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "amendment_label": "control added after Test G results were seen",
        "mandatory_note_item31b": "The result is the student plus a module (W + c: 263,168 params; frozen MLP head: 658,176 params = 921,344 total added params), not the student alone.",
        "test": "TEST_G_ITEM47_MATCHED_FROZEN_MLP_SELF_CONTROLS",
        "model_id": MODEL_ID,
        "dtype": "float32",
        "base_model_frozen": True,
        "lora_used": False,
        "gpu_name": gpu_name,
        "locked_train_budget": {
            "seeds": list(SEEDS),
            "steps": GRAFT_STEPS,
            "batch_size_passages": GRAFT_BATCH_SIZE,
            "optimizer": "AdamW",
            "lr": GRAFT_LR,
            "lr_min_cosine": GRAFT_LR_MIN,
            "weight_decay": 0.0,
            "g1_head_steps": GRAFT_HEAD_STEPS,
            "g1_head_batch_pts": GRAFT_HEAD_BATCH,
            "g1_head_lr": GRAFT_HEAD_LR,
        },
        "locked_verdict_item47": verdict_47,
        "results_by_dataset": results_by_dataset,
        "elapsed_sec": round(time.time() - t0, 1),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(report, indent=2)
    if len(txt.encode("utf-8")) > 1_800_000:
        txt = json.dumps(report, separators=(",", ":"))
    args.out_json.write_text(txt)
    print(
        f"\n[TEST_G:ITEM47 DONE] passes={n_cells_passing_both}/6 verdict={verdict_47['plain_reading']} | "
        f"saved -> {args.out_json} ({args.out_json.stat().st_size / 1e6:.2f} MB) in {report['elapsed_sec']}s",
        flush=True,
    )


def run_item48_wider_graft(args):
    """Item 48 (optional Test G extension on g4, after Item 47): Wider Graft, Matched Pairs (`k in {512, 1024}`
    beside parity-verified `k = 256`). Same script, frozen base Qwen3-0.6B FP32, budget, seeds 101-105,
    blocks 6 / 8 / 14, both datasets; ONLY side-state width `k` changes (`W` is `1024 x k`).
    Mandatory note (48d / 31b): the result is the student plus a module, not the student alone."""
    t0 = time.time()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str(SCRIPT_DIR))
    import run_exploratory_test_s_swap_ceiling_cuda as ts

    assert args.donors_npz.exists(), f"Missing k=256 donor bundle: {args.donors_npz}"
    assert args.donors_wide_npz is not None and args.donors_wide_npz.exists(), f"Missing Spec 5b wide donor bundle: {args.donors_wide_npz}"
    assert args.committed_test_g_report is not None and args.committed_test_g_report.exists(), (
        f"Missing committed Test G report for k=256 parity & train-selected single teacher: {args.committed_test_g_report}"
    )

    dt256 = dict(np.load(args.donors_npz, allow_pickle=True))
    dtW = dict(np.load(args.donors_wide_npz, allow_pickle=True))
    meta = json.loads(str(dt256["meta_json"]))
    committed_g = json.loads(args.committed_test_g_report.read_text())

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[TEST_G:ITEM48] Device={dev} ({gpu_name}) | Loading FROZEN base {MODEL_ID} in exact FP32 (k=256/512/1024)...", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    def _norm_tr_ev(z_tr, z_ev):
        z_tr64 = np.asarray(z_tr, dtype=np.float64)
        z_ev64 = np.asarray(z_ev, dtype=np.float64)
        rms = max(1e-12, float(np.sqrt(np.mean(z_tr64 ** 2))))
        return (z_tr64 / rms).astype(np.float32), (z_ev64 / rms).astype(np.float32)

    WIDE_KS = (512, 1024)
    ARMS_K = ("G0_oracle", "G0_single", "Control_A", "Control_B")
    results_by_dataset = {}
    cells_summary = []
    n_512_gt_256_both = 0
    n_1024_gt_512_both = 0
    n_1024_gt_256_both = 0
    n_512_gt_256_boot = 0
    n_1024_gt_512_boot = 0

    for ds_label, ds_info in meta["datasets"].items():
        pfx = ds_info["prefix"]
        tr_if, tr_io = dt256[f"{pfx}_tr_ids_flat"], dt256[f"{pfx}_tr_ids_off"]
        tr_pf, tr_po = dt256[f"{pfx}_tr_pts_flat"], dt256[f"{pfx}_tr_pts_off"]
        ev_if, ev_io = dt256[f"{pfx}_ev_ids_flat"], dt256[f"{pfx}_ev_ids_off"]
        ev_pf, ev_po = dt256[f"{pfx}_ev_pts_flat"], dt256[f"{pfx}_ev_pts_off"]
        # Verify exact alignment between k=256 bundle and Spec 5b wide bundle
        assert np.array_equal(tr_if, dtW[f"{pfx}_tr_ids_flat"]) and np.array_equal(ev_if, dtW[f"{pfx}_ev_ids_flat"])
        assert np.array_equal(tr_pf, dtW[f"{pfx}_tr_pts_flat"]) and np.array_equal(ev_pf, dtW[f"{pfx}_ev_pts_flat"])

        n_tr = len(tr_io) - 1
        n_ev = len(ev_io) - 1
        tr_seqs = [tr_if[int(tr_io[i]) : int(tr_io[i + 1])].astype(np.int64)[:512].tolist() for i in range(n_tr)]
        tr_pts_list = [np.clip(tr_pf[int(tr_po[i]) : int(tr_po[i + 1])].astype(np.int64), 0, len(tr_seqs[i]) - 1).tolist() for i in range(n_tr)]
        ev_seqs = [ev_if[int(ev_io[i]) : int(ev_io[i + 1])].astype(np.int64)[:512].tolist() for i in range(n_ev)]
        ev_pts_list = [np.clip(ev_pf[int(ev_po[i]) : int(ev_po[i + 1])].astype(np.int64), 0, len(ev_seqs[i]) - 1).tolist() for i in range(n_ev)]
        ev_dists_list = [ts.compute_signed_distances_for_passage(len(ev_seqs[i]), ev_pts_list[i]) for i in range(n_ev)]

        print(f"\n[TEST_G:ITEM48:{ds_label}] Extracting frozen base student states (train={n_tr}, eval={n_ev})...", flush=True)
        H_tr = ts.extract_student_states_fp32(model, tr_if, tr_io, tr_pf, tr_po, pad_id, dev, batch_size=args.batch_size)
        H_ev = ts.extract_student_states_fp32(model, ev_if, ev_io, ev_pf, ev_po, pad_id, dev, batch_size=args.batch_size)

        no_graft = eval_graft_dataset_fp32(
            model, ev_seqs, ev_pts_list, ev_po, ev_dists_list, pad_id, dev,
            block_idx=DEPTH_TO_BLOCK[30], W=None, c=None, s_ev=None, batch_size=args.batch_size, ts_mod=ts,
        )

        ds_out = {
            "n_train_passages": n_tr,
            "n_eval_passages": n_ev,
            "n_scored_tokens_after_first_read": no_graft["n_tokens"],
            "base_no_graft": {
                "nll_T1": no_graft["nll_T1"],
                "cv2_nll": no_graft["cv2_nll"],
                "cv2_T": no_graft["cv2_T"],
                "inf_ms_per_passage": no_graft["inf_ms_per_passage"],
            },
            "by_depth": {},
        }

        for dep in DEPTHS:
            blk = DEPTH_TO_BLOCK[dep]
            dk = f"d{dep}_L{blk}"
            ref_dep = committed_g["results_by_dataset"][ds_label]["by_depth"][dk]
            best_single_t = ref_dep["g0_single_teacher"]

            # Full 1,024-dim train-only student PCA basis (prefixes [:256], [:512], [:1024] give exact Control_A_k!)
            Ht = H_tr[dep].astype(np.float64)
            mu_S = Ht.mean(axis=0, keepdims=True)
            Hc = Ht - mu_S
            vals, vecs = np.linalg.eigh((Hc.T @ Hc) / float(len(Hc)))
            V_full = vecs[:, np.argsort(vals)[::-1]]  # (1024, 1024)
            U_tr_full = Hc @ V_full
            U_ev_full = (H_ev[dep].astype(np.float64) - mu_S) @ V_full

            # Exact cross-passage derangements matching committed Test G
            perm_tr_b = ts.make_cross_passage_derangement(tr_po, seed=55000 + blk)
            perm_ev_b = ts.make_cross_passage_derangement(ev_po, seed=66000 + blk)

            # Build normalized side states for k=256 (G0_oracle & Control_A parity pair) and k in (512, 1024) (all 4 arms)
            side_by_k = {}
            g0_256_tr, g0_256_ev = _norm_tr_ev(dt256[f"{pfx}_d{dep}_GPA_5Fam_tr"], dt256[f"{pfx}_d{dep}_GPA_5Fam_ev"])
            ca_256_tr, ca_256_ev = _norm_tr_ev(U_tr_full[:, :256], U_ev_full[:, :256])
            side_by_k[256] = {
                "G0_oracle": (g0_256_tr, g0_256_ev),
                "Control_A": (ca_256_tr, ca_256_ev),
            }

            parity_max_diff_by_k = {}
            for kw in WIDE_KS:
                g0_tr, g0_ev = _norm_tr_ev(dtW[f"{pfx}_k{kw}_d{dep}_GPA_5Fam_tr"], dtW[f"{pfx}_k{kw}_d{dep}_GPA_5Fam_ev"])
                gs_tr, gs_ev = _norm_tr_ev(dtW[f"{pfx}_k{kw}_d{dep}_{best_single_t}_tr"], dtW[f"{pfx}_k{kw}_d{dep}_{best_single_t}_ev"])
                ca_tr, ca_ev = _norm_tr_ev(U_tr_full[:, :kw], U_ev_full[:, :kw])
                cb_tr, cb_ev = g0_tr[perm_tr_b], g0_ev[perm_ev_b]
                side_by_k[kw] = {
                    "G0_oracle": (g0_tr, g0_ev),
                    "G0_single": (gs_tr, gs_ev),
                    "Control_A": (ca_tr, ca_ev),
                    "Control_B": (cb_tr, cb_ev),
                }
                # Zero-graft parity guard for width kw
                W0 = torch.zeros((model.config.hidden_size, kw), dtype=torch.float32, device=dev)
                c0 = torch.zeros((model.config.hidden_size,), dtype=torch.float32, device=dev)
                par = eval_graft_dataset_fp32(
                    model, ev_seqs, ev_pts_list, ev_po, ev_dists_list, pad_id, dev,
                    block_idx=blk, W=W0, c=c0, s_ev=g0_ev, batch_size=args.batch_size, ts_mod=ts,
                )
                md = float(np.max(np.abs(par["sample_logits"] - no_graft["sample_logits"])))
                assert md < 1e-5 and abs(par["nll_T1"] - no_graft["nll_T1"]) < 1e-6, f"Parity failed k={kw} {dk}: {md}"
                parity_max_diff_by_k[f"k{kw}"] = float(f"{md:.3e}")

            arm_evals = {kw: {a: [] for a in side_by_k[kw]} for kw in (256, 512, 1024)}
            arm_diags = {kw: {a: [] for a in side_by_k[kw]} for kw in (256, 512, 1024)}

            for sd in SEEDS:
                for kw in (256, 512, 1024):
                    for arm, (s_tr_a, s_ev_a) in side_by_k[kw].items():
                        W_a, c_a, tdiag = train_graft_wc_fp32(
                            model, tr_seqs, tr_pts_list, tr_po, s_tr_a,
                            block_idx=blk, pad_id=pad_id, dev=dev, seed=sd,
                        )
                        ev_r = eval_graft_dataset_fp32(
                            model, ev_seqs, ev_pts_list, ev_po, ev_dists_list, pad_id, dev,
                            block_idx=blk, W=W_a, c=c_a, s_ev=s_ev_a, batch_size=args.batch_size, ts_mod=ts,
                        )
                        arm_evals[kw][arm].append(ev_r)
                        arm_diags[kw][arm].append({"seed": sd, **tdiag})
                        del W_a, c_a
                print(
                    f"  [ITEM48 {ds_label[:10]} {dk} s={sd}] "
                    + " | ".join(
                        f"k{kw}:G0-CA={(arm_evals[kw]['G0_oracle'][-1]['cv2_nll'] - arm_evals[kw]['Control_A'][-1]['cv2_nll']):+.5f}"
                        for kw in (256, 512, 1024)
                    ),
                    flush=True,
                )

            # Assert k=256 parity against committed Test G report
            g0_256_m = round(float(np.mean([r["cv2_nll"] for r in arm_evals[256]["G0_oracle"]])), 6)
            ca_256_m = round(float(np.mean([r["cv2_nll"] for r in arm_evals[256]["Control_A"]])), 6)
            ref_g0_256 = ref_dep["by_arm"]["G0_oracle"]["mean_cv2_nll"]
            ref_ca_256 = ref_dep["by_arm"]["Control_A"]["mean_cv2_nll"]
            par_256 = {
                "G0_oracle_256_abs_diff": round(abs(g0_256_m - ref_g0_256), 6),
                "Control_A_256_abs_diff": round(abs(ca_256_m - ref_ca_256), 6),
            }
            print(f"  [ITEM48 PARITY256 {ds_label[:10]} {dk}] {par_256}", flush=True)
            assert par_256["G0_oracle_256_abs_diff"] < 2e-3 and par_256["Control_A_256_abs_diff"] < 2e-3

            def _paired_summary_48(runs_a: list, runs_b: list, seed_b: int):
                mean_cv2_a = np.mean([r["item_cv2_sum"] for r in runs_a], axis=0)
                mean_cv2_b = np.mean([r["item_cv2_sum"] for r in runs_b], axis=0)
                mean_raw_a = np.mean([r["item_raw_sum"] for r in runs_a], axis=0)
                mean_raw_b = np.mean([r["item_raw_sum"] for r in runs_b], axis=0)
                boot_cv2 = ts.paired_group_boot_nll_diff(mean_cv2_a, mean_cv2_b, no_graft["item_tok"], seed=seed_b)
                boot_raw = ts.paired_group_boot_nll_diff(mean_raw_a, mean_raw_b, no_graft["item_tok"], seed=seed_b + 1)
                if len(runs_a) == len(runs_b) and len(runs_a) > 1:
                    s_cv2 = [ra["cv2_nll"] - rb["cv2_nll"] for ra, rb in zip(runs_a, runs_b)]
                    s_raw = [ra["nll_T1"] - rb["nll_T1"] for ra, rb in zip(runs_a, runs_b)]
                else:
                    s_cv2 = [ra["cv2_nll"] - runs_b[0]["cv2_nll"] for ra in runs_a]
                    s_raw = [ra["nll_T1"] - runs_b[0]["nll_T1"] for ra in runs_a]
                return {
                    "boot_cv2": boot_cv2,
                    "boot_raw": boot_raw,
                    "seed_t_cv2": five_seed_t_ci(s_cv2),
                    "seed_t_raw": five_seed_t_ci(s_raw),
                }

            def _did_teacher_only(kw_hi: int, kw_lo: int, seed_b: int):
                """Paired diff-in-diff of teacher-only NLL delta: (G0_hi - CA_hi) - (G0_lo - CA_lo).
                Negative means kw_hi has a LARGER teacher-only gain (lower NLL) than kw_lo."""
                d_hi_cv2 = np.mean([ra["item_cv2_sum"] - rb["item_cv2_sum"] for ra, rb in zip(arm_evals[kw_hi]["G0_oracle"], arm_evals[kw_hi]["Control_A"])], axis=0)
                d_lo_cv2 = np.mean([ra["item_cv2_sum"] - rb["item_cv2_sum"] for ra, rb in zip(arm_evals[kw_lo]["G0_oracle"], arm_evals[kw_lo]["Control_A"])], axis=0)
                d_hi_raw = np.mean([ra["item_raw_sum"] - rb["item_raw_sum"] for ra, rb in zip(arm_evals[kw_hi]["G0_oracle"], arm_evals[kw_hi]["Control_A"])], axis=0)
                d_lo_raw = np.mean([ra["item_raw_sum"] - rb["item_raw_sum"] for ra, rb in zip(arm_evals[kw_lo]["G0_oracle"], arm_evals[kw_lo]["Control_A"])], axis=0)
                boot_cv2 = ts.paired_group_boot_nll_diff(d_hi_cv2, d_lo_cv2, no_graft["item_tok"], seed=seed_b)
                boot_raw = ts.paired_group_boot_nll_diff(d_hi_raw, d_lo_raw, no_graft["item_tok"], seed=seed_b + 1)
                s_cv2 = [
                    (arm_evals[kw_hi]["G0_oracle"][i]["cv2_nll"] - arm_evals[kw_hi]["Control_A"][i]["cv2_nll"])
                    - (arm_evals[kw_lo]["G0_oracle"][i]["cv2_nll"] - arm_evals[kw_lo]["Control_A"][i]["cv2_nll"])
                    for i in range(len(SEEDS))
                ]
                s_raw = [
                    (arm_evals[kw_hi]["G0_oracle"][i]["nll_T1"] - arm_evals[kw_hi]["Control_A"][i]["nll_T1"])
                    - (arm_evals[kw_lo]["G0_oracle"][i]["nll_T1"] - arm_evals[kw_lo]["Control_A"][i]["nll_T1"])
                    for i in range(len(SEEDS))
                ]
                t_cv2 = five_seed_t_ci(s_cv2)
                t_raw = five_seed_t_ci(s_raw)
                return {
                    "boot_cv2_neg_means_wider_grows_teacher_only": boot_cv2,
                    "seed_t_cv2_neg_means_wider_grows_teacher_only": t_cv2,
                    "boot_raw_neg_means_wider_grows_teacher_only": boot_raw,
                    "seed_t_raw_neg_means_wider_grows_teacher_only": t_raw,
                    "teacher_only_gain_increase_nats": round(-boot_cv2["diff"], 6),
                    "grows_boot_ci_excl_0": bool(boot_cv2["sig_improves_lt_0"]),
                    "grows_both_cis_excl_0": bool(boot_cv2["sig_improves_lt_0"] and t_cv2["sig_improves_lt_0"]),
                }

            by_k_out = {
                "k256_committed_reference": {
                    "trainable_params_W_plus_c": 1024 * 256 + 1024,
                    "G0_oracle_minus_no_graft_cv2": ref_dep["by_arm"]["G0_oracle"]["minus_no_graft"]["boot_cv2"],
                    "G0_single_minus_no_graft_cv2": ref_dep["by_arm"]["G0_single"]["minus_no_graft"]["boot_cv2"],
                    "Control_A_minus_no_graft_cv2": ref_dep["by_arm"]["Control_A"]["minus_no_graft"]["boot_cv2"],
                    "Control_B_minus_no_graft_cv2": ref_dep["by_arm"]["Control_B"]["minus_no_graft"]["boot_cv2"],
                    "teacher_only_G0_minus_Control_A": {
                        "boot_cv2": ref_dep["locked_contrasts"]["G0_oracle_minus_Control_A"]["boot_cv2"],
                        "seed_t_cv2": ref_dep["locked_contrasts"]["G0_oracle_minus_Control_A"]["seed_t_cv2"],
                    },
                    "parity_rerun_check": par_256,
                }
            }

            for kw in WIDE_KS:
                by_arm_k = {}
                for ai, arm in enumerate(ARMS_K):
                    by_arm_k[arm] = {
                        "mean_cv2_nll": round(float(np.mean([r["cv2_nll"] for r in arm_evals[kw][arm]])), 6),
                        "mean_raw_nll": round(float(np.mean([r["nll_T1"] for r in arm_evals[kw][arm]])), 6),
                        "mean_inf_ms_per_passage": round(float(np.mean([r["inf_ms_per_passage"] for r in arm_evals[kw][arm]])), 3),
                        "minus_no_graft": _paired_summary_48(arm_evals[kw][arm], [no_graft], seed_b=21000 + kw * 10 + blk * 100 + ai * 7),
                        "train_diags_by_seed": arm_diags[kw][arm],
                    }
                g0_vs_ca_k = _paired_summary_48(arm_evals[kw]["G0_oracle"], arm_evals[kw]["Control_A"], seed_b=25000 + kw * 10 + blk * 100)
                g0_vs_cb_k = _paired_summary_48(arm_evals[kw]["G0_oracle"], arm_evals[kw]["Control_B"], seed_b=25100 + kw * 10 + blk * 100)
                g0_vs_gs_k = _paired_summary_48(arm_evals[kw]["G0_oracle"], arm_evals[kw]["G0_single"], seed_b=25200 + kw * 10 + blk * 100)
                tot_g0 = -by_arm_k["G0_oracle"]["minus_no_graft"]["boot_cv2"]["diff"]
                te_only = -g0_vs_ca_k["boot_cv2"]["diff"]
                by_k_out[f"k{kw}"] = {
                    "trainable_params_W_plus_c": int(1024 * kw + 1024),
                    "by_arm": by_arm_k,
                    "teacher_only_G0_minus_Control_A": g0_vs_ca_k,
                    "G0_minus_Control_B": g0_vs_cb_k,
                    "G0_minus_G0_single": g0_vs_gs_k,
                    "teacher_only_share_of_total_graft_gain": round(te_only / max(1e-12, tot_g0), 4),
                }

            did_512_256 = _did_teacher_only(512, 256, seed_b=28000 + blk * 100)
            did_1024_512 = _did_teacher_only(1024, 512, seed_b=28100 + blk * 100)
            did_1024_256 = _did_teacher_only(1024, 256, seed_b=28200 + blk * 100)

            if did_512_256["grows_both_cis_excl_0"]:
                n_512_gt_256_both += 1
            if did_512_256["grows_boot_ci_excl_0"]:
                n_512_gt_256_boot += 1
            if did_1024_512["grows_both_cis_excl_0"]:
                n_1024_gt_512_both += 1
            if did_1024_512["grows_boot_ci_excl_0"]:
                n_1024_gt_512_boot += 1
            if did_1024_256["grows_both_cis_excl_0"]:
                n_1024_gt_256_both += 1

            cells_summary.append({
                "dataset": ds_label,
                "cell": dk,
                "te_only_256_cv2": ref_dep["locked_contrasts"]["G0_oracle_minus_Control_A"]["boot_cv2"]["diff"],
                "te_only_512_cv2": by_k_out["k512"]["teacher_only_G0_minus_Control_A"]["boot_cv2"]["diff"],
                "te_only_1024_cv2": by_k_out["k1024"]["teacher_only_G0_minus_Control_A"]["boot_cv2"]["diff"],
                "did_512_vs_256_cv2": did_512_256["boot_cv2_neg_means_wider_grows_teacher_only"]["diff"],
                "512_above_256_both_cis": did_512_256["grows_both_cis_excl_0"],
                "did_1024_vs_512_cv2": did_1024_512["boot_cv2_neg_means_wider_grows_teacher_only"]["diff"],
                "1024_above_512_both_cis": did_1024_512["grows_both_cis_excl_0"],
            })

            ds_out["by_depth"][dk] = {
                "block_idx": blk,
                "g0_single_teacher_matched_to_k256": best_single_t,
                "graft_removed_parity_max_abs_diff_by_k": parity_max_diff_by_k,
                "by_k": by_k_out,
                "item48c_teacher_only_growth": {
                    "k512_minus_k256": did_512_256,
                    "k1024_minus_k512": did_1024_512,
                    "k1024_minus_k256": did_1024_256,
                },
            }
            print(
                f"  [ITEM48 SUMMARY {ds_label[:10]} {dk}] te_only 256/512/1024 = "
                f"{ref_dep['locked_contrasts']['G0_oracle_minus_Control_A']['boot_cv2']['diff']:+.5f} / "
                f"{by_k_out['k512']['teacher_only_G0_minus_Control_A']['boot_cv2']['diff']:+.5f} / "
                f"{by_k_out['k1024']['teacher_only_G0_minus_Control_A']['boot_cv2']['diff']:+.5f} | "
                f"512>256(both)={did_512_256['grows_both_cis_excl_0']} 1024>512(both)={did_1024_512['grows_both_cis_excl_0']}",
                flush=True,
            )

        results_by_dataset[ds_label] = ds_out

    verdict_48 = {
        "n_cells_total": 6,
        "threshold_cells": 4,
        "n_cells_512_above_256_both_cis": n_512_gt_256_both,
        "n_cells_512_above_256_boot_ci": n_512_gt_256_boot,
        "passes_512_above_256": bool(n_512_gt_256_both >= 4),
        "n_cells_1024_above_512_both_cis": n_1024_gt_512_both,
        "n_cells_1024_above_512_boot_ci": n_1024_gt_512_boot,
        "passes_1024_above_512": bool(n_1024_gt_512_both >= 4),
        "n_cells_1024_above_256_both_cis": n_1024_gt_256_both,
        "cells": cells_summary,
    }

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "mandatory_note_item31b_48d": "The result is the student plus a module (frozen Qwen3-0.6B + linear write-back W s + c), not the student alone.",
        "test": "TEST_G_ITEM48_WIDER_GRAFT_MATCHED_PAIRS_K512_K1024",
        "model_id": MODEL_ID,
        "dtype": "float32",
        "base_model_frozen": True,
        "lora_used": False,
        "gpu_name": gpu_name,
        "parameter_counts_by_k": {
            "base_model_trainable_params": 0,
            "k256_W_plus_c_params": 1024 * 256 + 1024,
            "k512_W_plus_c_params": 1024 * 512 + 1024,
            "k1024_W_plus_c_params": 1024 * 1024 + 1024,
        },
        "locked_train_budget": {
            "seeds": list(SEEDS),
            "steps": GRAFT_STEPS,
            "batch_size_passages": GRAFT_BATCH_SIZE,
            "optimizer": "AdamW",
            "lr": GRAFT_LR,
            "lr_min_cosine": GRAFT_LR_MIN,
            "weight_decay": 0.0,
        },
        "locked_verdict_item48": verdict_48,
        "results_by_dataset": results_by_dataset,
        "elapsed_sec": round(time.time() - t0, 1),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(report, indent=2)
    if len(txt.encode("utf-8")) > 1_800_000:
        txt = json.dumps(report, separators=(",", ":"))
    args.out_json.write_text(txt)
    print(
        f"\n[TEST_G:ITEM48 DONE] 512>256={n_512_gt_256_both}/6 1024>512={n_1024_gt_512_both}/6 | "
        f"saved -> {args.out_json} ({args.out_json.stat().st_size / 1e6:.2f} MB) in {report['elapsed_sec']}s",
        flush=True,
    )


def make_rand_linear_head(d_in: int = 1024, d_hid: int = 512, d_out: int = 256):
    """Item 51b: Exact `make_g1_predictor_head` with GELU replaced by Identity (zero RNG change -> bit-exact init)."""
    import torch.nn as nn
    return nn.Sequential(
        nn.LayerNorm(d_in),
        nn.Linear(d_in, d_hid),
        nn.Identity(),
        nn.Linear(d_hid, d_out),
    )


def eval_rand_linear_head_fp32(H_tr: np.ndarray, H_ev: np.ndarray, seed: int, dev):
    """Item 51b (`Control_A_rand_linear_256`): LayerNorm(1024) -> Linear(1024, 512) -> Identity -> Linear(512, 256),
    same random init & seed as `Control_A_mlp_random`, frozen, NEVER trained."""
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    head = make_rand_linear_head(H_tr.shape[1], 512, 256).to(dev, dtype=torch.float32)
    head.eval()
    for p in head.parameters():
        p.requires_grad_(False)

    H_tr_t = torch.from_numpy(H_tr).to(dev, dtype=torch.float32)
    H_ev_t = torch.from_numpy(H_ev).to(dev, dtype=torch.float32)
    with torch.no_grad():
        pred_tr = np.concatenate([head(H_tr_t[i : i + 1024]).cpu().numpy() for i in range(0, len(H_tr), 1024)], axis=0).astype(np.float32)
        pred_ev = np.concatenate([head(H_ev_t[i : i + 1024]).cpu().numpy() for i in range(0, len(H_ev), 1024)], axis=0).astype(np.float32)
    n_head_params = sum(int(p.numel()) for p in head.parameters())
    return head, pred_tr, pred_ev, n_head_params


def run_item51_rand_linear(args):
    """Item 51 (`51b–51d`): `Control_A_rand_linear_256` (GELU replaced by Identity, exact same random init/seed as
    `Control_A_mlp_random`, frozen, 263,168 trained `W + c` weights) paired with parity-verified `Control_A_mlp_random`
    and `Control_A_256` on `g4`, blocks 6/8/14, seeds 101..105, both datasets."""
    t0 = time.time()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str(SCRIPT_DIR))
    import run_exploratory_test_s_swap_ceiling_cuda as ts

    assert args.donors_npz.exists(), f"Missing frozen donor bundle: {args.donors_npz}"
    dt = dict(np.load(args.donors_npz, allow_pickle=True))
    meta = json.loads(str(dt["meta_json"]))
    committed_g = json.loads(args.committed_test_g_report.read_text()) if (args.committed_test_g_report and args.committed_test_g_report.exists()) else None
    committed_47 = json.loads(args.committed_item47_report.read_text()) if (args.committed_item47_report and args.committed_item47_report.exists()) else None

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[TEST_G:ITEM51] Device={dev} ({gpu_name}) | Loading FROZEN base {MODEL_ID} in exact FP32...", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    def _norm_tr_ev(z_tr, z_ev):
        z_tr64 = np.asarray(z_tr, dtype=np.float64)
        z_ev64 = np.asarray(z_ev, dtype=np.float64)
        rms = max(1e-12, float(np.sqrt(np.mean(z_tr64 ** 2))))
        return (z_tr64 / rms).astype(np.float32), (z_ev64 / rms).astype(np.float32)

    ARMS_51 = ("Control_A_rand_linear_256", "Control_A_mlp_random", "Control_A_256", "G1_learned")
    results_by_dataset = {}
    cells_summary = []
    n_within_003_mlp = 0
    n_within_003_ca256_while_mlp_ahead = 0
    n_g1_beats_rand_linear_both = 0

    for ds_label, ds_info in meta["datasets"].items():
        pfx = ds_info["prefix"]
        tr_if, tr_io = dt[f"{pfx}_tr_ids_flat"], dt[f"{pfx}_tr_ids_off"]
        tr_pf, tr_po = dt[f"{pfx}_tr_pts_flat"], dt[f"{pfx}_tr_pts_off"]
        ev_if, ev_io = dt[f"{pfx}_ev_ids_flat"], dt[f"{pfx}_ev_ids_off"]
        ev_pf, ev_po = dt[f"{pfx}_ev_pts_flat"], dt[f"{pfx}_ev_pts_off"]

        n_tr = len(tr_io) - 1
        n_ev = len(ev_io) - 1
        tr_seqs = [tr_if[int(tr_io[i]) : int(tr_io[i + 1])].astype(np.int64)[:512].tolist() for i in range(n_tr)]
        tr_pts_list = [np.clip(tr_pf[int(tr_po[i]) : int(tr_po[i + 1])].astype(np.int64), 0, len(tr_seqs[i]) - 1).tolist() for i in range(n_tr)]
        ev_seqs = [ev_if[int(ev_io[i]) : int(ev_io[i + 1])].astype(np.int64)[:512].tolist() for i in range(n_ev)]
        ev_pts_list = [np.clip(ev_pf[int(ev_po[i]) : int(ev_po[i + 1])].astype(np.int64), 0, len(ev_seqs[i]) - 1).tolist() for i in range(n_ev)]
        ev_dists_list = [ts.compute_signed_distances_for_passage(len(ev_seqs[i]), ev_pts_list[i]) for i in range(n_ev)]

        print(f"\n[TEST_G:ITEM51:{ds_label}] Extracting frozen base student states (train={n_tr}, eval={n_ev})...", flush=True)
        H_tr = ts.extract_student_states_fp32(model, tr_if, tr_io, tr_pf, tr_po, pad_id, dev, batch_size=args.batch_size)
        H_ev = ts.extract_student_states_fp32(model, ev_if, ev_io, ev_pf, ev_po, pad_id, dev, batch_size=args.batch_size)

        no_graft = eval_graft_dataset_fp32(
            model, ev_seqs, ev_pts_list, ev_po, ev_dists_list, pad_id, dev,
            block_idx=DEPTH_TO_BLOCK[30], W=None, c=None, s_ev=None, batch_size=args.batch_size, ts_mod=ts,
        )

        ds_out = {
            "n_train_passages": n_tr,
            "n_eval_passages": n_ev,
            "n_scored_tokens_after_first_read": no_graft["n_tokens"],
            "base_no_graft": {
                "nll_T1": no_graft["nll_T1"],
                "cv2_nll": no_graft["cv2_nll"],
                "cv2_T": no_graft["cv2_T"],
                "inf_ms_per_passage": no_graft["inf_ms_per_passage"],
            },
            "by_depth": {},
        }

        for dep in DEPTHS:
            blk = DEPTH_TO_BLOCK[dep]
            dk = f"d{dep}_L{blk}"

            # Zero-graft parity guard
            W0 = torch.zeros((model.config.hidden_size, 256), dtype=torch.float32, device=dev)
            c0 = torch.zeros((model.config.hidden_size,), dtype=torch.float32, device=dev)
            gpa_tr_raw = dt[f"{pfx}_d{dep}_GPA_5Fam_tr"].astype(np.float32)
            gpa_ev_raw = dt[f"{pfx}_d{dep}_GPA_5Fam_ev"].astype(np.float32)
            g0_tr, g0_ev = _norm_tr_ev(gpa_tr_raw, gpa_ev_raw)
            parity = eval_graft_dataset_fp32(
                model, ev_seqs, ev_pts_list, ev_po, ev_dists_list, pad_id, dev,
                block_idx=blk, W=W0, c=c0, s_ev=gpa_ev_raw, batch_size=args.batch_size, ts_mod=ts,
            )
            max_lg_diff = float(np.max(np.abs(parity["sample_logits"] - no_graft["sample_logits"])))
            assert max_lg_diff < 1e-5 and abs(parity["nll_T1"] - no_graft["nll_T1"]) < 1e-6

            # Student top-256 PCA (`Control_A_256`)
            Ht = H_tr[dep].astype(np.float64)
            mu_S = Ht.mean(axis=0, keepdims=True)
            Hc = Ht - mu_S
            vals, vecs = np.linalg.eigh((Hc.T @ Hc) / float(len(Hc)))
            V_S = vecs[:, np.argsort(vals)[::-1][:256]]
            U_tr = Hc @ V_S
            U_ev = (H_ev[dep].astype(np.float64) - mu_S) @ V_S
            ca256_tr, ca256_ev = _norm_tr_ev(U_tr, U_ev)

            arm_evals = {a: [] for a in ARMS_51}
            arm_diags = {a: [] for a in ARMS_51}
            g1_r2s = []

            for sd in SEEDS:
                h_seed = sd * 31 + blk
                h_mlp, mlp_tr_raw, mlp_ev_raw, n_hp_mlp = eval_random_g1_head_fp32(H_tr[dep], H_ev[dep], seed=h_seed, dev=dev)
                h_lin, lin_tr_raw, lin_ev_raw, n_hp_lin = eval_rand_linear_head_fp32(H_tr[dep], H_ev[dep], seed=h_seed, dev=dev)
                assert n_hp_lin == n_hp_mlp == 658176
                # Bit-exact verification that rand_linear has identical random weights/biases to mlp_random!
                assert all(torch.equal(p1, p2) for p1, p2 in zip(h_lin.parameters(), h_mlp.parameters())), (
                    f"Init mismatch between rand_linear and mlp_random at {dk} s={sd}"
                )
                del h_mlp, h_lin
                lin_tr, lin_ev = _norm_tr_ev(lin_tr_raw, lin_ev_raw)
                mlp_tr, mlp_ev = _norm_tr_ev(mlp_tr_raw, mlp_ev_raw)

                # Item 53b: re-evaluate G1_learned with asserted parity so G1 - Control_A_rand_linear_256 has paired CIs
                _, g1_tr_raw, g1_ev_raw, r2_g1, _cos_g1, n_hp_g1 = fit_g1_predictor_head_fp32(
                    H_tr[dep], g0_tr, H_ev[dep], g0_ev, seed=h_seed, dev=dev
                )
                assert n_hp_g1 == 658176
                g1_tr, g1_ev = _norm_tr_ev(g1_tr_raw, g1_ev_raw)
                g1_r2s.append(r2_g1)

                side_states = {
                    "Control_A_rand_linear_256": (lin_tr, lin_ev),
                    "Control_A_mlp_random": (mlp_tr, mlp_ev),
                    "Control_A_256": (ca256_tr, ca256_ev),
                    "G1_learned": (g1_tr, g1_ev),
                }
                for arm in ARMS_51:
                    s_tr_a, s_ev_a = side_states[arm]
                    W_a, c_a, tdiag = train_graft_wc_fp32(
                        model, tr_seqs, tr_pts_list, tr_po, s_tr_a,
                        block_idx=blk, pad_id=pad_id, dev=dev, seed=sd,
                    )
                    ev_r = eval_graft_dataset_fp32(
                        model, ev_seqs, ev_pts_list, ev_po, ev_dists_list, pad_id, dev,
                        block_idx=blk, W=W_a, c=c_a, s_ev=s_ev_a, batch_size=args.batch_size, ts_mod=ts,
                    )
                    arm_evals[arm].append(ev_r)
                    arm_diags[arm].append({"seed": sd, **tdiag})
                    del W_a, c_a

                print(
                    f"  [ITEM51 {ds_label[:10]} {dk} s={sd}] "
                    + " | ".join(f"{a}={arm_evals[a][-1]['cv2_nll'] - no_graft['cv2_nll']:+.5f}" for a in ARMS_51),
                    flush=True,
                )

            # Assert parity against committed Test G (`Control_A_256`, `G1_learned`) and committed Item 47 (`Control_A_mlp_random`, `G1_learned`)
            parity_refs = {}
            ca256_m = round(float(np.mean([r["cv2_nll"] for r in arm_evals["Control_A_256"]])), 6)
            mlp_m = round(float(np.mean([r["cv2_nll"] for r in arm_evals["Control_A_mlp_random"]])), 6)
            lin_m = round(float(np.mean([r["cv2_nll"] for r in arm_evals["Control_A_rand_linear_256"]])), 6)
            g1_m = round(float(np.mean([r["cv2_nll"] for r in arm_evals["G1_learned"]])), 6)
            if committed_g is not None:
                ref_ca = committed_g["results_by_dataset"][ds_label]["by_depth"][dk]["by_arm"]["Control_A"]["mean_cv2_nll"]
                d_ca = round(abs(ca256_m - ref_ca), 6)
                parity_refs["Control_A_256_abs_diff_vs_committed_test_g"] = d_ca
                assert d_ca < 2e-3, f"Control_A_256 parity drift at {ds_label} {dk}: {d_ca}"
                ref_g1_g = committed_g["results_by_dataset"][ds_label]["by_depth"][dk]["by_arm"]["G1_learned"]["mean_cv2_nll"]
                d_g1_g = round(abs(g1_m - ref_g1_g), 6)
                parity_refs["G1_learned_abs_diff_vs_committed_test_g"] = d_g1_g
                assert d_g1_g < 2e-3, f"G1_learned parity drift vs Test G at {ds_label} {dk}: {d_g1_g}"
            if committed_47 is not None:
                ref_mlp = committed_47["results_by_dataset"][ds_label]["by_depth"][dk]["by_arm"]["Control_A_mlp_random"]["mean_cv2_nll"]
                d_mlp = round(abs(mlp_m - ref_mlp), 6)
                parity_refs["Control_A_mlp_random_abs_diff_vs_committed_item47"] = d_mlp
                assert d_mlp < 2e-3, f"Control_A_mlp_random parity drift at {ds_label} {dk}: {d_mlp}"
                ref_g1_47 = committed_47["results_by_dataset"][ds_label]["by_depth"][dk]["by_arm"]["G1_learned"]["mean_cv2_nll"]
                d_g1_47 = round(abs(g1_m - ref_g1_47), 6)
                parity_refs["G1_learned_abs_diff_vs_committed_item47"] = d_g1_47
                assert d_g1_47 < 2e-3, f"G1_learned parity drift vs Item 47 at {ds_label} {dk}: {d_g1_47}"
            print(f"  [ITEM51 PARITY {ds_label[:10]} {dk}] {parity_refs}", flush=True)

            def _paired_summary_51(runs_a: list, runs_b: list, seed_b: int):
                mean_cv2_a = np.mean([r["item_cv2_sum"] for r in runs_a], axis=0)
                mean_cv2_b = np.mean([r["item_cv2_sum"] for r in runs_b], axis=0)
                mean_raw_a = np.mean([r["item_raw_sum"] for r in runs_a], axis=0)
                mean_raw_b = np.mean([r["item_raw_sum"] for r in runs_b], axis=0)
                boot_cv2 = ts.paired_group_boot_nll_diff(mean_cv2_a, mean_cv2_b, no_graft["item_tok"], seed=seed_b)
                boot_raw = ts.paired_group_boot_nll_diff(mean_raw_a, mean_raw_b, no_graft["item_tok"], seed=seed_b + 1)
                if len(runs_a) == len(runs_b) and len(runs_a) > 1:
                    s_cv2 = [ra["cv2_nll"] - rb["cv2_nll"] for ra, rb in zip(runs_a, runs_b)]
                    s_raw = [ra["nll_T1"] - rb["nll_T1"] for ra, rb in zip(runs_a, runs_b)]
                else:
                    s_cv2 = [ra["cv2_nll"] - runs_b[0]["cv2_nll"] for ra in runs_a]
                    s_raw = [ra["nll_T1"] - runs_b[0]["nll_T1"] for ra in runs_a]
                by_bin = {}
                for bi, (bname, _) in enumerate(ts.A1_BINS):
                    btok = no_graft["bin_tok"][bi]
                    tot_bt = max(1.0, float(btok.sum()))
                    ba = np.mean([r["bin_cv2_sum"][bi] for r in runs_a], axis=0)
                    bb = np.mean([r["bin_cv2_sum"][bi] for r in runs_b], axis=0)
                    b_boot = ts.paired_group_boot_nll_diff(ba, bb, btok, seed=seed_b + 10 + bi)
                    if len(runs_a) == len(runs_b) and len(runs_a) > 1:
                        sb = [float(ra["bin_cv2_sum"][bi].sum() - rb["bin_cv2_sum"][bi].sum()) / tot_bt for ra, rb in zip(runs_a, runs_b)]
                    else:
                        sb = [float(ra["bin_cv2_sum"][bi].sum() - runs_b[0]["bin_cv2_sum"][bi].sum()) / tot_bt for ra in runs_a]
                    by_bin[bname] = {"boot_cv2": b_boot, "seed_t_cv2": five_seed_t_ci(sb)}
                return {
                    "boot_cv2": boot_cv2,
                    "boot_raw": boot_raw,
                    "seed_t_cv2": five_seed_t_ci(s_cv2),
                    "seed_t_raw": five_seed_t_ci(s_raw),
                    "by_a1_bin_cv2": by_bin,
                }

            by_arm_summary = {}
            for ai, arm in enumerate(ARMS_51):
                by_arm_summary[arm] = {
                    "mean_cv2_nll": round(float(np.mean([r["cv2_nll"] for r in arm_evals[arm]])), 6),
                    "mean_raw_nll": round(float(np.mean([r["nll_T1"] for r in arm_evals[arm]])), 6),
                    "mean_inf_ms_per_passage": round(float(np.mean([r["inf_ms_per_passage"] for r in arm_evals[arm]])), 3),
                    "minus_no_graft": _paired_summary_51(arm_evals[arm], [no_graft], seed_b=31000 + blk * 100 + ai * 20),
                    "train_diags_by_seed": arm_diags[arm],
                }

            lin_vs_mlp = _paired_summary_51(arm_evals["Control_A_rand_linear_256"], arm_evals["Control_A_mlp_random"], seed_b=35000 + blk * 100)
            lin_vs_ca = _paired_summary_51(arm_evals["Control_A_rand_linear_256"], arm_evals["Control_A_256"], seed_b=35100 + blk * 100)
            mlp_vs_ca = _paired_summary_51(arm_evals["Control_A_mlp_random"], arm_evals["Control_A_256"], seed_b=35200 + blk * 100)
            g1_vs_lin = _paired_summary_51(arm_evals["G1_learned"], arm_evals["Control_A_rand_linear_256"], seed_b=35300 + blk * 100)

            diff_lin_mlp = float(lin_vs_mlp["boot_cv2"]["diff"])
            diff_lin_ca = float(lin_vs_ca["boot_cv2"]["diff"])
            diff_mlp_ca = float(mlp_vs_ca["boot_cv2"]["diff"])
            diff_g1_lin = float(g1_vs_lin["boot_cv2"]["diff"])
            mlp_ahead_of_ca = bool(mlp_vs_ca["boot_cv2"]["sig_improves_lt_0"] and mlp_vs_ca["seed_t_cv2"]["sig_improves_lt_0"])
            within_mlp = bool(abs(diff_lin_mlp) <= 0.003)
            within_ca_while_mlp = bool(abs(diff_lin_ca) <= 0.003 and mlp_ahead_of_ca)
            g1_beats_lin_both = bool(g1_vs_lin["boot_cv2"]["sig_improves_lt_0"] and g1_vs_lin["seed_t_cv2"]["sig_improves_lt_0"])
            # Fraction of (Control_A_256 -> Control_A_mlp_random) gap captured by Control_A_rand_linear_256
            frac_between = round(diff_lin_ca / diff_mlp_ca, 4) if abs(diff_mlp_ca) > 1e-6 else None

            if within_mlp:
                n_within_003_mlp += 1
            if within_ca_while_mlp:
                n_within_003_ca256_while_mlp_ahead += 1
            if g1_beats_lin_both:
                n_g1_beats_rand_linear_both += 1

            rl_bins = by_arm_summary["Control_A_rand_linear_256"]["minus_no_graft"]["by_a1_bin_cv2"]
            cells_summary.append({
                "dataset": ds_label,
                "cell": dk,
                "rand_linear_minus_no_graft_cv2": by_arm_summary["Control_A_rand_linear_256"]["minus_no_graft"]["boot_cv2"]["diff"],
                "mlp_random_minus_no_graft_cv2": by_arm_summary["Control_A_mlp_random"]["minus_no_graft"]["boot_cv2"]["diff"],
                "ctrl_a_256_minus_no_graft_cv2": by_arm_summary["Control_A_256"]["minus_no_graft"]["boot_cv2"]["diff"],
                "g1_learned_minus_no_graft_cv2": by_arm_summary["G1_learned"]["minus_no_graft"]["boot_cv2"]["diff"],
                "rand_linear_minus_mlp_random_cv2": diff_lin_mlp,
                "rand_linear_minus_ctrl_a_256_cv2": diff_lin_ca,
                "g1_learned_minus_rand_linear_cv2": diff_g1_lin,
                "g1_beats_rand_linear_both_cis": g1_beats_lin_both,
                "within_003_of_mlp_random": within_mlp,
                "within_003_of_ctrl_a_256_while_mlp_ahead": within_ca_while_mlp,
                "fraction_of_mlp_over_ca256_gap": frac_between,
                "rand_linear_d0_minus_no_graft_cv2": rl_bins["d_0"]["boot_cv2"]["diff"],
                "rand_linear_dplus1_minus_no_graft_cv2": rl_bins["d_plus1"]["boot_cv2"]["diff"],
            })

            ds_out["by_depth"][dk] = {
                "block_idx": blk,
                "graft_removed_parity_verified": True,
                "graft_removed_max_abs_logit_diff": float(f"{max_lg_diff:.3e}"),
                "bit_exact_random_init_verified_vs_mlp_random": True,
                "g1_predictor_head_heldout_r2_mean": round(float(np.mean(g1_r2s)), 4),
                "parity_vs_committed_reports": parity_refs,
                "by_arm": by_arm_summary,
                "item51_contrasts": {
                    "Control_A_rand_linear_256_minus_Control_A_mlp_random": lin_vs_mlp,
                    "Control_A_rand_linear_256_minus_Control_A_256": lin_vs_ca,
                    "Control_A_mlp_random_minus_Control_A_256": mlp_vs_ca,
                    "G1_learned_minus_Control_A_rand_linear_256": g1_vs_lin,
                },
                "cell_reading_51c": {
                    "within_003_of_mlp_random": within_mlp,
                    "within_003_of_ctrl_a_256_while_mlp_ahead": within_ca_while_mlp,
                    "fraction_of_mlp_over_ca256_gap": frac_between,
                },
                "cell_reading_53b": {
                    "g1_learned_minus_rand_linear_cv2": diff_g1_lin,
                    "g1_beats_rand_linear_both_cis": g1_beats_lin_both,
                },
            }
            print(
                f"  [ITEM51 SUMMARY {ds_label[:10]} {dk}] lin-mlp={diff_lin_mlp:+.6f} (<=.003:{within_mlp}) | "
                f"lin-ca256={diff_lin_ca:+.6f} | frac={frac_between} | g1-lin={diff_g1_lin:+.6f} (both<0:{g1_beats_lin_both}) | "
                f"rl_d0={rl_bins['d_0']['boot_cv2']['diff']:+.4f} rl_d+1={rl_bins['d_plus1']['boot_cv2']['diff']:+.4f}",
                flush=True,
            )

        results_by_dataset[ds_label] = ds_out

    if n_within_003_mlp >= 4:
        reading_51c = "directions"
    elif n_within_003_ca256_while_mlp_ahead >= 4:
        reading_51c = "nonlinearity"
    else:
        reading_51c = "mixed"

    if n_g1_beats_rand_linear_both >= 4:
        reading_53b = (
            "the teacher-chosen summary beats both the variance-chosen and the random linear summary; "
            "only the nonlinear random module beats it."
        )
    else:
        reading_53b = (
            "G1's edge over mlp_self is not evidence of teacher information; "
            "a teacher-free random linear summary does as well or better."
        )

    verdict_51 = {
        "n_cells_total": 6,
        "threshold_cells": 4,
        "n_cells_within_003_of_mlp_random": n_within_003_mlp,
        "n_cells_within_003_of_ctrl_a_256_while_mlp_ahead": n_within_003_ca256_while_mlp_ahead,
        "pre_stated_reading_51c": reading_51c,
        "n_cells_g1_beats_rand_linear_both_cis": n_g1_beats_rand_linear_both,
        "pre_stated_reading_53b": reading_53b,
        "cells": cells_summary,
    }

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "mandatory_note_item31b": "The result is the student plus a module (frozen Qwen3-0.6B + frozen 658,176-param random map + 263,168 trained W+c weights), not the student alone.",
        "test": "TEST_G_ITEM51_CONTROL_A_RAND_LINEAR_256_VS_MLP_RANDOM_AND_CA256",
        "model_id": MODEL_ID,
        "dtype": "float32",
        "base_model_frozen": True,
        "lora_used": False,
        "gpu_name": gpu_name,
        "trainable_graft_params_W_plus_c": 1024 * 256 + 1024,
        "frozen_random_map_params": 658176,
        "locked_train_budget": {
            "seeds": list(SEEDS),
            "steps": GRAFT_STEPS,
            "batch_size_passages": GRAFT_BATCH_SIZE,
            "optimizer": "AdamW",
            "lr": GRAFT_LR,
            "lr_min_cosine": GRAFT_LR_MIN,
            "weight_decay": 0.0,
        },
        "locked_verdict_item51": verdict_51,
        "results_by_dataset": results_by_dataset,
        "elapsed_sec": round(time.time() - t0, 1),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(report, indent=2)
    if len(txt.encode("utf-8")) > 1_800_000:
        txt = json.dumps(report, separators=(",", ":"))
    args.out_json.write_text(txt)
    print(
        f"\n[TEST_G:ITEM51 DONE] reading={reading_51c} (within_mlp={n_within_003_mlp}/6, within_ca256={n_within_003_ca256_while_mlp_ahead}/6) | "
        f"saved -> {args.out_json} in {report['elapsed_sec']}s",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("full", "item47-mlp-controls", "item48-wider-graft", "item51-rand-linear"), default="full")
    ap.add_argument("--donors-npz", type=Path, default=SCRIPT_DIR / "cache" / "test_s_frozen_donors_22_30_50.npz")
    ap.add_argument("--donors-wide-npz", type=Path, default=None)
    ap.add_argument("--test-s-report", type=Path, default=SCRIPT_DIR / "results_phase_a_isolation" / "exploratory_test_s_swap_ceiling_report.json")
    ap.add_argument("--committed-test-g-report", type=Path, default=None)
    ap.add_argument("--committed-item47-report", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=SCRIPT_DIR / "results_phase_a_isolation" / "exploratory_test_g_graft_report.json")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    if args.mode == "item47-mlp-controls":
        run_item47_mlp_controls(args)
        return
    if args.mode == "item48-wider-graft":
        run_item48_wider_graft(args)
        return
    if args.mode == "item51-rand-linear":
        run_item51_rand_linear(args)
        return

    t0 = time.time()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str(SCRIPT_DIR))
    import run_exploratory_test_s_swap_ceiling_cuda as ts

    assert args.donors_npz.exists(), f"Missing frozen donor bundle: {args.donors_npz}"
    dt = dict(np.load(args.donors_npz, allow_pickle=True))
    meta = json.loads(str(dt["meta_json"]))
    test_s_data = json.loads(args.test_s_report.read_text()) if args.test_s_report.exists() else None

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[TEST_G] Device={dev} ({gpu_name}) | Loading FROZEN base {MODEL_ID} in exact FP32 (NO LoRA)...", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    results_by_dataset = {}
    any_g0_usable = False
    any_g1_works = False

    for ds_label, ds_info in meta["datasets"].items():
        pfx = ds_info["prefix"]
        tr_if, tr_io = dt[f"{pfx}_tr_ids_flat"], dt[f"{pfx}_tr_ids_off"]
        tr_pf, tr_po = dt[f"{pfx}_tr_pts_flat"], dt[f"{pfx}_tr_pts_off"]
        ev_if, ev_io = dt[f"{pfx}_ev_ids_flat"], dt[f"{pfx}_ev_ids_off"]
        ev_pf, ev_po = dt[f"{pfx}_ev_pts_flat"], dt[f"{pfx}_ev_pts_off"]

        n_tr = len(tr_io) - 1
        n_ev = len(ev_io) - 1
        tr_seqs = [tr_if[int(tr_io[i]) : int(tr_io[i + 1])].astype(np.int64)[:512].tolist() for i in range(n_tr)]
        tr_pts_list = [np.clip(tr_pf[int(tr_po[i]) : int(tr_po[i + 1])].astype(np.int64), 0, len(tr_seqs[i]) - 1).tolist() for i in range(n_tr)]
        ev_seqs = [ev_if[int(ev_io[i]) : int(ev_io[i + 1])].astype(np.int64)[:512].tolist() for i in range(n_ev)]
        ev_pts_list = [np.clip(ev_pf[int(ev_po[i]) : int(ev_po[i + 1])].astype(np.int64), 0, len(ev_seqs[i]) - 1).tolist() for i in range(n_ev)]
        ev_dists_list = [ts.compute_signed_distances_for_passage(len(ev_seqs[i]), ev_pts_list[i]) for i in range(n_ev)]

        # Extract frozen base student states at blocks 6, 8, 14 on train & eval read positions
        print(f"\n[TEST_G:{ds_label}] Extracting frozen base student states (train={n_tr}, eval={n_ev})...", flush=True)
        H_tr = ts.extract_student_states_fp32(model, tr_if, tr_io, tr_pf, tr_po, pad_id, dev, batch_size=args.batch_size)
        H_ev = ts.extract_student_states_fp32(model, ev_if, ev_io, ev_pf, ev_po, pad_id, dev, batch_size=args.batch_size)

        # Unmodified base (`no_graft`) baseline
        no_graft = eval_graft_dataset_fp32(
            model, ev_seqs, ev_pts_list, ev_po, ev_dists_list, pad_id, dev,
            block_idx=DEPTH_TO_BLOCK[30], W=None, c=None, s_ev=None, batch_size=args.batch_size, ts_mod=ts,
        )
        print(
            f"[TEST_G:{ds_label}] Base no_graft: raw={no_graft['nll_T1']:.6f} cv2={no_graft['cv2_nll']:.6f} "
            f"tok={no_graft['n_tokens']} ({no_graft['inf_ms_per_passage']:.2f} ms/pass)",
            flush=True,
        )

        ds_out = {
            "n_train_passages": n_tr,
            "n_eval_passages": n_ev,
            "n_scored_tokens_after_first_read": no_graft["n_tokens"],
            "base_no_graft": {
                "nll_T1": no_graft["nll_T1"],
                "cv2_nll": no_graft["cv2_nll"],
                "cv2_T": no_graft["cv2_T"],
                "inf_ms_per_passage": no_graft["inf_ms_per_passage"],
            },
            "by_depth": {},
        }

        for dep in DEPTHS:
            blk = DEPTH_TO_BLOCK[dep]
            dk = f"d{dep}_L{blk}"

            # 1. Exact base-model parity assertion when graft is zero/removed!
            W0 = torch.zeros((model.config.hidden_size, 256), dtype=torch.float32, device=dev)
            c0 = torch.zeros((model.config.hidden_size,), dtype=torch.float32, device=dev)
            gpa_tr_raw = dt[f"{pfx}_d{dep}_GPA_5Fam_tr"].astype(np.float32)
            gpa_ev_raw = dt[f"{pfx}_d{dep}_GPA_5Fam_ev"].astype(np.float32)
            parity = eval_graft_dataset_fp32(
                model, ev_seqs, ev_pts_list, ev_po, ev_dists_list, pad_id, dev,
                block_idx=blk, W=W0, c=c0, s_ev=gpa_ev_raw, batch_size=args.batch_size, ts_mod=ts,
            )
            max_lg_diff = float(np.max(np.abs(parity["sample_logits"] - no_graft["sample_logits"])))
            assert max_lg_diff < 1e-5 and abs(parity["nll_T1"] - no_graft["nll_T1"]) < 1e-6, (
                f"Zero-graft parity FAILED at {dk}: max_lg_diff={max_lg_diff}"
            )
            print(f"[TEST_G:{ds_label} {dk}] Graft-removed/zero-init parity VERIFIED (max_logit_diff={max_lg_diff:.2e})", flush=True)

            # 2. Choose G0_single teacher STRICTLY on training passages (reuse Test S train selection if available, else 3-fold train CV R^2!)
            Ht = H_tr[dep].astype(np.float64)
            mu_S = Ht.mean(axis=0, keepdims=True)
            Hc = Ht - mu_S
            vals, vecs = np.linalg.eigh((Hc.T @ Hc) / float(len(Hc)))
            V_S = vecs[:, np.argsort(vals)[::-1][:256]]
            U_tr = Hc @ V_S
            U_ev = (H_ev[dep].astype(np.float64) - mu_S) @ V_S
            u_rms = max(1e-12, float(np.sqrt(np.mean(U_tr ** 2))))
            ctrl_a_tr = (U_tr / u_rms).astype(np.float32)
            ctrl_a_ev = (U_ev / u_rms).astype(np.float32)

            if test_s_data is not None and ds_label in test_s_data.get("results_by_dataset", {}):
                best_single_t = test_s_data["results_by_dataset"][ds_label]["by_depth"][dk]["train_selected_best_single_teacher"]["procrustes_primary"]["selected_teacher"]
                sel_source = "reused_from_test_s_train_val_patch_gain_selector"
            else:
                raw_z_tr_5 = {tn: dt[f"{pfx}_d{dep}_{tn}_tr"].astype(np.float64) for tn in TEACHERS_5}
                best_single_t, _ = ts.select_best_single_teacher_train_cv3(raw_z_tr_5, U_tr, tr_po, "procrustes_primary")
                sel_source = "train_cv3_r2_strictly_on_training_passages"

            # Normalize each donor side state on train split to exact RMS=1.0 for identical optimization scaling
            def _norm_tr_ev(z_tr, z_ev):
                z_tr64 = np.asarray(z_tr, dtype=np.float64)
                z_ev64 = np.asarray(z_ev, dtype=np.float64)
                rms = max(1e-12, float(np.sqrt(np.mean(z_tr64 ** 2))))
                return (z_tr64 / rms).astype(np.float32), (z_ev64 / rms).astype(np.float32)

            g0_tr, g0_ev = _norm_tr_ev(gpa_tr_raw, gpa_ev_raw)
            gs_tr, gs_ev = _norm_tr_ev(dt[f"{pfx}_d{dep}_{best_single_t}_tr"], dt[f"{pfx}_d{dep}_{best_single_t}_ev"])

            # Control B: cross-passage derangement of GPA_5Fam (different passage in BOTH train & eval!)
            perm_tr_b = ts.make_cross_passage_derangement(tr_po, seed=55000 + blk)
            perm_ev_b = ts.make_cross_passage_derangement(ev_po, seed=66000 + blk)
            ctrl_b_tr = g0_tr[perm_tr_b]
            ctrl_b_ev = g0_ev[perm_ev_b]

            # 3. Train & evaluate all 5 arms across all 5 seeds (G1 head refitted per seed on training passages, then frozen!)
            arm_evals = {a: [] for a in ARMS_G}
            arm_train_diags = {a: [] for a in ARMS_G}
            g1_head_r2s = []
            g1_head_coss = []
            g1_head_params = None

            for sd in SEEDS:
                # Fit G1 predictor head strictly on training passages for this seed, freeze it, report held-out R^2
                _, g1_tr_raw, g1_ev_raw, r2_ev_g1, cos_ev_g1, n_hp = fit_g1_predictor_head_fp32(
                    H_tr[dep], g0_tr, H_ev[dep], g0_ev, seed=sd * 31 + blk, dev=dev
                )
                g1_tr, g1_ev = _norm_tr_ev(g1_tr_raw, g1_ev_raw)
                g1_head_r2s.append(r2_ev_g1)
                g1_head_coss.append(cos_ev_g1)
                g1_head_params = n_hp

                side_states = {
                    "G0_oracle": (g0_tr, g0_ev),
                    "G0_single": (gs_tr, gs_ev),
                    "Control_A": (ctrl_a_tr, ctrl_a_ev),
                    "Control_B": (ctrl_b_tr, ctrl_b_ev),
                    "G1_learned": (g1_tr, g1_ev),
                }

                for arm in ARMS_G:
                    s_tr_a, s_ev_a = side_states[arm]
                    W_a, c_a, tdiag = train_graft_wc_fp32(
                        model, tr_seqs, tr_pts_list, tr_po, s_tr_a,
                        block_idx=blk, pad_id=pad_id, dev=dev, seed=sd,
                    )
                    ev_r = eval_graft_dataset_fp32(
                        model, ev_seqs, ev_pts_list, ev_po, ev_dists_list, pad_id, dev,
                        block_idx=blk, W=W_a, c=c_a, s_ev=s_ev_a, batch_size=args.batch_size, ts_mod=ts,
                    )
                    arm_evals[arm].append(ev_r)
                    arm_train_diags[arm].append({"seed": sd, **tdiag})
                    del W_a, c_a

                print(
                    f"  [TEST_G {ds_label[:10]} {dk} s={sd}] "
                    + " | ".join(
                        f"{a}={arm_evals[a][-1]['cv2_nll'] - no_graft['cv2_nll']:+.5f}" for a in ARMS_G
                    )
                    + f" | G1_head_R2={r2_ev_g1:.4f}",
                    flush=True,
                )

            # 4. Aggregate 5-seed paired results & locked decision contrasts (10k paired group-bootstrap + 5-seed t-CI!)
            def _paired_summary(runs_a: list, runs_b: list, seed_b: int, include_bins: bool = True):
                mean_cv2_a = np.mean([r["item_cv2_sum"] for r in runs_a], axis=0)
                mean_cv2_b = np.mean([r["item_cv2_sum"] for r in runs_b], axis=0)
                mean_raw_a = np.mean([r["item_raw_sum"] for r in runs_a], axis=0)
                mean_raw_b = np.mean([r["item_raw_sum"] for r in runs_b], axis=0)
                boot_cv2 = ts.paired_group_boot_nll_diff(mean_cv2_a, mean_cv2_b, no_graft["item_tok"], seed=seed_b)
                boot_raw = ts.paired_group_boot_nll_diff(mean_raw_a, mean_raw_b, no_graft["item_tok"], seed=seed_b + 1)
                if len(runs_a) == len(runs_b) and len(runs_a) > 1:
                    s_cv2 = [ra["cv2_nll"] - rb["cv2_nll"] for ra, rb in zip(runs_a, runs_b)]
                    s_raw = [ra["nll_T1"] - rb["nll_T1"] for ra, rb in zip(runs_a, runs_b)]
                else:
                    s_cv2 = [ra["cv2_nll"] - runs_b[0]["cv2_nll"] for ra in runs_a]
                    s_raw = [ra["nll_T1"] - runs_b[0]["nll_T1"] for ra in runs_a]
                out = {
                    "boot_cv2": boot_cv2,
                    "boot_raw": boot_raw,
                    "seed_t_cv2": five_seed_t_ci(s_cv2),
                    "seed_t_raw": five_seed_t_ci(s_raw),
                }
                if include_bins:
                    out["by_a1_bin_cv2"] = {}
                    for bi, (bname, _) in enumerate(ts.A1_BINS):
                        ba = np.mean([r["bin_cv2_sum"][bi] for r in runs_a], axis=0)
                        bb = np.mean([r["bin_cv2_sum"][bi] for r in runs_b], axis=0)
                        out["by_a1_bin_cv2"][bname] = ts.paired_group_boot_nll_diff(ba, bb, no_graft["bin_tok"][bi], seed=seed_b + 10 + bi)
                return out

            by_arm_summary = {}
            for ai, arm in enumerate(ARMS_G):
                by_arm_summary[arm] = {
                    "mean_cv2_nll": round(float(np.mean([r["cv2_nll"] for r in arm_evals[arm]])), 6),
                    "mean_raw_nll": round(float(np.mean([r["nll_T1"] for r in arm_evals[arm]])), 6),
                    "mean_inf_ms_per_passage": round(float(np.mean([r["inf_ms_per_passage"] for r in arm_evals[arm]])), 3),
                    "minus_no_graft": _paired_summary(arm_evals[arm], [no_graft], seed_b=1000 + blk * 100 + ai * 20),
                    "train_diags_by_seed": arm_train_diags[arm],
                }

            g0_vs_ca = _paired_summary(arm_evals["G0_oracle"], arm_evals["Control_A"], seed_b=5000 + blk * 100)
            g0_vs_cb = _paired_summary(arm_evals["G0_oracle"], arm_evals["Control_B"], seed_b=5100 + blk * 100)
            g0_vs_gs = _paired_summary(arm_evals["G0_oracle"], arm_evals["G0_single"], seed_b=5200 + blk * 100)
            g1_vs_ca = _paired_summary(arm_evals["G1_learned"], arm_evals["Control_A"], seed_b=5300 + blk * 100)
            g1_vs_g0 = _paired_summary(arm_evals["G1_learned"], arm_evals["G0_oracle"], seed_b=5400 + blk * 100)

            g0_usable_here = bool(g0_vs_ca["boot_cv2"]["sig_improves_lt_0"] and g0_vs_cb["boot_cv2"]["sig_improves_lt_0"])
            g1_works_here = bool(g1_vs_ca["boot_cv2"]["sig_improves_lt_0"])
            if g0_usable_here:
                any_g0_usable = True
            if g1_works_here:
                any_g1_works = True

            oracle_ceiling = -g0_vs_ca["boot_cv2"]["diff"]  # positive means G0 beats Control_A
            g1_frac_ceiling = round((-g1_vs_ca["boot_cv2"]["diff"]) / oracle_ceiling, 4) if oracle_ceiling > 1e-6 else None

            dep_node = {
                "block_idx": blk,
                "graft_removed_parity_verified": True,
                "graft_removed_max_abs_logit_diff": float(f"{max_lg_diff:.3e}"),
                "g0_single_teacher": best_single_t,
                "g0_single_selection_source": sel_source,
                "g1_predictor_head_heldout_r2_by_seed": g1_head_r2s,
                "g1_predictor_head_heldout_r2_mean": round(float(np.mean(g1_head_r2s)), 5),
                "g1_predictor_head_heldout_cos_mean": round(float(np.mean(g1_head_coss)), 5),
                "by_arm": by_arm_summary,
                "locked_contrasts": {
                    "G0_oracle_minus_Control_A": g0_vs_ca,
                    "G0_oracle_minus_Control_B": g0_vs_cb,
                    "G0_oracle_minus_G0_single": g0_vs_gs,
                    "G1_learned_minus_Control_A": g1_vs_ca,
                    "G1_learned_minus_G0_oracle": g1_vs_g0,
                },
                "block_verdict": {
                    "teacher_info_usable_through_graft": g0_usable_here,
                    "g0_beats_control_a": bool(g0_vs_ca["boot_cv2"]["sig_improves_lt_0"]),
                    "oracle_ceiling_nats_G0_over_Control_A": round(oracle_ceiling, 6),
                    "g1_learned_graft_works": g1_works_here,
                    "g1_fraction_of_oracle_ceiling": g1_frac_ceiling,
                },
            }
            ds_out["by_depth"][dk] = dep_node
            print(
                f"  [TEST_G SUMMARY {ds_label[:10]} {dk}] G0-CtrlA={g0_vs_ca['boot_cv2']['diff']:+.5f} {g0_vs_ca['boot_cv2']['ci95']} | "
                f"G0-CtrlB={g0_vs_cb['boot_cv2']['diff']:+.5f} | G0-Single({best_single_t[:6]})={g0_vs_gs['boot_cv2']['diff']:+.5f} | "
                f"G1-CtrlA={g1_vs_ca['boot_cv2']['diff']:+.5f} (frac={g1_frac_ceiling}) | usable={g0_usable_here}",
                flush=True,
            )

        results_by_dataset[ds_label] = ds_out

    # Exact parameter counts & FLOPs per read position
    wc_params = 1024 * 256 + 1024  # 263,168
    g1_hp = g1_head_params if g1_head_params is not None else (2 * 1024 + 1024 * 512 + 512 + 512 * 256 + 256)  # 658,176
    param_and_cost = {
        "base_model_trainable_params": 0,
        "graft_W_plus_c_params": wc_params,
        "g1_predictor_head_params": g1_hp,
        "g1_total_added_params": wc_params + g1_hp,
        "added_flops_per_read_position_W_only": int(2 * 1024 * 256 + 1024),
        "added_flops_per_read_position_G1_full": int(2 * (1024 * 512 + 512 * 256 + 256 * 1024)),
        "note": "Graft runs ONLY at the ~7 read positions per passage (not every token), adding <0.05% FLOPs vs full 28-block forward.",
    }

    verdict = {
        "any_block_teacher_info_usable_through_graft": any_g0_usable,
        "any_block_g1_learned_graft_works": any_g1_works,
        "plain_statement": (
            "G0_ORACLE_BEATS_CONTROL_A_AND_B_THROUGH_GRAFT"
            if any_g0_usable
            else "G0_ORACLE_DOES_NOT_BEAT_CONTROL_A_AND_B_AT_ANY_TESTED_BLOCK"
        ),
    }

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "test": "TEST_G_GRAFT_SIDE_CHANNEL_WRITE_BACK",
        "model_id": MODEL_ID,
        "dtype": "float32",
        "base_model_frozen": True,
        "lora_used": False,
        "gpu_name": gpu_name,
        "locked_train_budget": {
            "seeds": list(SEEDS),
            "steps": GRAFT_STEPS,
            "batch_size_passages": GRAFT_BATCH_SIZE,
            "optimizer": "AdamW",
            "lr": GRAFT_LR,
            "lr_min_cosine": GRAFT_LR_MIN,
            "weight_decay": 0.0,
            "g1_head_steps": GRAFT_HEAD_STEPS,
            "g1_head_batch_pts": GRAFT_HEAD_BATCH,
            "g1_head_lr": GRAFT_HEAD_LR,
        },
        "parameter_counts_and_inference_cost": param_and_cost,
        "locked_verdict": verdict,
        "results_by_dataset": results_by_dataset,
        "elapsed_sec": round(time.time() - t0, 1),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(report, indent=2)
    if len(txt.encode("utf-8")) > 1_800_000:
        txt = json.dumps(report, separators=(",", ":"))
    args.out_json.write_text(txt)
    print(f"\n[TEST_G DONE] verdict={verdict['plain_statement']} | saved -> {args.out_json} ({args.out_json.stat().st_size / 1e6:.2f} MB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
