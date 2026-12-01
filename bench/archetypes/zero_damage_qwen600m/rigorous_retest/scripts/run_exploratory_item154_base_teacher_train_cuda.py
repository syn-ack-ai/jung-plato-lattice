#!/usr/bin/env python3
"""
Exploratory Item 154 (Author Direction: Base Teachers Only & Dose Sweep on Base Models, 2026-11-30 23:07 PT) —
Base-Teacher Dose Sweep (`x1, x2, x4, x8`) + Item 143 Dose Dial (`x4, x8`) on `Qwen3-0.6B-Base` ONLY (`partb1`).

STATUS: EXPLORATORY_UNREGISTERED (TRAINING APPROVED BY THE AUTHOR FOR THESE ARMS ONLY — Point 3;
pre-committed BEFORE running; enforces TEACHER RULE: refuses chat-teacher file `85e357c6...`;
zero ARN/StoryAnalogy text stored in repo/JSON/logs; stdout emits allow-listed `[ITEM154 ...]` and
`[TOGGLE_GUARD ...]` lines only).

Exact Specification (Points 3a-3g):
  - 3a. Student: `Qwen/Qwen3-0.6B-Base` ONLY (chat-student arms dropped per Author Direction).
        Teachers: `T1b` (base `gemma-4-31B`), `T1bs`, `C0b` (base-teacher consensus), `C0bs`
        from Item 153 `targets_item153_base_teachers_256.npz`. Seeds `101..105`, frozen pre-warmed heads.
  - 3b. Doses: `x1` (60 steps, warmup 8), `x2` (120, 16), `x4` (240, 32), `x8` (480, 64). NO `x16`.
  - 3c. Item 143 Dose Dial (no training): apply scales `(0.25, 0.5, 0.75, 1.25, 1.5)` to the saved `x4`
        and `x8` adapters of `T1b` and `T1bs` (beside `1.0`).
  - 3d. REFEREE'S ADDITION (author may strike via `--no-plain-ce`): one `plain_ce` arm per dose,
        norm-matched to `T1b`'s exact `fro` for that dose and seed.
  - 3e. Measures (identical to Stage A + `rsa58`): ARN (all 4 partitions, total, surface slope),
        StoryAnalogy (360), next-word `cv2` loss on `wm234`, `fl295` conclusion, `brand_new`, `code_eval`,
        `fro`, `kl_on`, and `rsa58`. Saves per-item vectors outside git (`--hits-cache-npz`).
  - 3f. `x4` (`T1b`, `T1bs`, `C0b`, `C0bs`) stays the PRE-STATED comparison (predictions i-iii);
        `x1, x2, x8`, dose-dial settings, and `plain_ce` are labelled DESCRIPTIVE.
  - 3g. REFEREE'S ADDITION (author may strike): deterministic 50/50 split of the 1,095 ARN items grouped by
        proverb (asserting zero shared proverb or `query_narrative` between halves; does NOT require
        disjointness of `first_choice`/`second_choice` stories — prints at start-up the exact count of
        test-half items whose `first_choice` or `second_choice` text also appears in any selection-half
        item, alongside strictly 3-story-disjoint count). Choose the best `(dose, dial)` setting of `T1b`
        on the selection half ONLY; report its gain over untouched student and over matched `T1bs` on the
        held-out test half with 10k paired item-bootstrap 95% CIs (removes selection bias from the ARN
        test-half gain only). Note: Item 157 (which trains on one half) must NOT reuse this proverb split
        as-is; Item 157 requires a test set where NONE of an item's three stories appears in any fit item.
  - C.1-C.4 (Author Direction 2026-11-30 23:50 PT — WHITENED ARMS, TRAINING APPROVED FOR THESE ARMS ONLY):
        Queued after the plain x4 arms: `T1bw` and `T1bws` on `Qwen3-0.6B-Base` at `x2` (120, 16) and `x4`
        (240, 32), seeds 101..105, frozen heads re-warmed on whitened targets. Per depth, on `T1b` targets
        (k=256), scale each principal direction by `(lambda_i + gamma * mean_lambda)^(-alpha)` with
        `alpha=0.5, gamma=0.02`, then rescale so mean target L2 norm is unchanged (NO column re-standardization
        after whitening). Logs per-depth & total gradient norms. Locked C.4 reading: whitening helps iff
        `(T1bw - T1bws) > (T1b - T1bs)` with paired item CI > 0 on test-half ARN or StoryAnalogy AND `wm234`
        change is no worse than `T1b` at the same dose; else `"no gain from whitening at this dose"`.
"""
import argparse
import csv
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_item102_teacher_dose_grid_cuda as I102
import run_exploratory_item142_stage0_arn_all4_cuda as S0
import run_exploratory_item142_stageA_s1_cuda as SA

FORBIDDEN_CHAT_TARGETS_SHA = "85e357c64fdfce9fc5b85f92b96a0a26dab9ef95d41e7db4c27ebd13d273b798"
SEEDS = (101, 102, 103, 104, 105)
DOSES_4 = (("x1", 60, 8), ("x2", 120, 16), ("x4", 240, 32), ("x8", 480, 64))
BASE_ARMS = ("T1b", "T1bs", "C0b", "C0bs")
DIAL_SCALES = (0.25, 0.5, 0.75, 1.25, 1.5)
DIAL_DOSES = ("x4", "x8")
DIAL_ARMS = ("T1b", "T1bs")
PARTITIONS = S0.PARTITIONS


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _build_50_50_story_split(arn_csv: Path) -> tuple[np.ndarray, dict]:
    """Deterministic balanced 50/50 ARN split grouped by proverb (asserts zero proverb or query_narrative overlap;
    reports exact count of test-half items whose first_choice or second_choice also appears in any selection-half item)."""
    rows = list(csv.DictReader(arn_csv.open("r", encoding="utf-8-sig", newline="")))
    N = len(rows)
    assert N == 1095
    by_prov = {}
    for i, r in enumerate(rows):
        by_prov.setdefault(r["proverb"].strip().lower(), []).append(i)
    groups = sorted(by_prov.values(), key=lambda g: (-len(g), g[0]))

    sel_mask = np.zeros(N, dtype=bool)
    n_sel, n_tst = 0, 0
    for grp in groups:
        if n_sel <= n_tst:
            sel_mask[grp] = True
            n_sel += len(grp)
        else:
            n_tst += len(grp)

    # Assert ZERO overlap of proverb or query_narrative between halves; audit choice-story overlap transparently
    sel_p, tst_p, sel_q, tst_q = set(), set(), set(), set()
    sel_all_stories = set()
    for i, r in enumerate(rows):
        pv = r["proverb"].strip().lower()
        qn = r["query_narrative"].strip().lower()
        c1 = r["first_choice"].strip().lower()
        c2 = r["second_choice"].strip().lower()
        if sel_mask[i]:
            sel_p.add(pv)
            sel_q.add(qn)
            sel_all_stories.update((qn, c1, c2))
        else:
            tst_p.add(pv)
            tst_q.add(qn)
    assert len(sel_p & tst_p) == 0, "Proverb leakage across 50/50 split!"
    assert len(sel_q & tst_q) == 0, "Source-story query_narrative leakage across 50/50 split!"
    assert abs(n_sel - n_tst) <= 5, f"Imbalanced 50/50 split: {n_sel} vs {n_tst}"

    n_choice_overlap = 0
    n_strict_3story_disjoint = 0
    for i, r in enumerate(rows):
        if not sel_mask[i]:
            qn = r["query_narrative"].strip().lower()
            c1 = r["first_choice"].strip().lower()
            c2 = r["second_choice"].strip().lower()
            if (c1 in sel_all_stories) or (c2 in sel_all_stories):
                n_choice_overlap += 1
            if (qn not in sel_all_stories) and (c1 not in sel_all_stories) and (c2 not in sel_all_stories):
                n_strict_3story_disjoint += 1

    split_sha = hashlib.sha256(sel_mask.astype(np.uint8).tobytes()).hexdigest()
    meta = {
        "split_grouping": "proverb_family_only_zero_proverb_and_query_overlap",
        "n_proverb_groups": len(groups),
        "n_selection_proverbs": len(sel_p),
        "n_test_proverbs": len(tst_p),
        "n_selection_items": int(n_sel),
        "n_test_items": int(n_tst),
        "zero_proverb_and_query_narrative_overlap_verified": True,
        "test_items_with_first_or_second_choice_in_selection_half": int(n_choice_overlap),
        "test_items_strictly_3story_disjoint_from_selection_half": int(n_strict_3story_disjoint),
        "split_mask_sha256": split_sha,
    }
    return sel_mask, meta


def _make_base_arm_proxy_npz(t153_npz: dict, arm: str) -> tuple[dict, str]:
    proxy = {
        "tr_ids_flat": t153_npz["tr_ids_flat"],
        "tr_ids_off": t153_npz["tr_ids_off"],
        "tr_pts_flat": t153_npz["tr_pts_flat"],
        "tr_pts_off": t153_npz["tr_pts_off"],
    }
    if arm in ("T1b", "T1bs"):
        for d in I102.DEPTHS:
            proxy[f"T1_gemma_{d}_tr"] = t153_npz[f"T1b_{d}_tr"]
        return proxy, ("T1" if arm == "T1b" else "T1s")
    if arm in ("C0b", "C0bs"):
        for d in I102.DEPTHS:
            proxy[f"C0_{d}_tr"] = t153_npz[f"C0b_{d}_tr"]
        return proxy, ("C0" if arm == "C0b" else "C0s")
    raise ValueError(f"Unknown arm: {arm}")


def _build_whitened_t1bw_targets(t153_npz: dict, is_shuf: bool, seed: int, alpha: float = 0.5, gamma: float = 0.02) -> tuple[dict, dict]:
    """Exact Section C.2 whitening per depth on T1b (k=256): scale each principal direction by
    `(lambda_i + gamma * mean_lambda)^(-alpha)`, then rescale so mean target L2 norm is unchanged."""
    jpl_tgts = {}
    w_meta = {}
    for dep in I102.DEPTHS:
        raw = t153_npz[f"T1b_{dep}_tr"].astype(np.float64)
        Xc = raw - raw.mean(axis=0, keepdims=True)
        orig_norm = float(np.mean(np.linalg.norm(Xc, axis=1)))
        cov = (Xc.T @ Xc) / float(max(1, Xc.shape[0] - 1))
        evals, evecs = np.linalg.eigh(cov)
        evals = np.maximum(evals, 0.0)
        mean_lam = float(np.mean(evals))
        scale_e = (evals + float(gamma) * max(1e-12, mean_lam)) ** (-float(alpha))
        Xw = ((Xc @ evecs) * scale_e[None, :]) @ evecs.T
        new_norm = float(np.mean(np.linalg.norm(Xw, axis=1)))
        Xw = Xw * (orig_norm / max(1e-12, new_norm))
        final_norm = float(np.mean(np.linalg.norm(Xw, axis=1)))
        assert abs(final_norm - orig_norm) / max(1e-8, orig_norm) < 1e-4
        arr = Xw.astype(np.float32)
        if is_shuf:
            perm = np.random.default_rng(seed + dep + 500).permutation(len(arr))
            arr = arr[perm]
        jpl_tgts[dep] = arr
        w_meta[f"d{dep}"] = {
            "alpha": alpha, "gamma": gamma,
            "orig_mean_norm": round(orig_norm, 6),
            "whitened_rescaled_mean_norm": round(final_norm, 6),
            "eig_max": round(float(evals[-1]), 6), "eig_min": round(float(evals[0]), 6),
            "shuffled": bool(is_shuf),
        }
    return jpl_tgts, w_meta


def _train_whitened_t1bw_arm(model, tok, t153_npz: dict, is_shuf: bool, seed: int, steps: int, warmup_steps: int, n_code_tr: int = 1596, grad_log_every: int = 20):
    """Exact Item 102 120c recipe (frozen heads re-warmed on whitened T1bw targets) + per-depth gradient norms (C.3)."""
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    dev = next(model.parameters()).device
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    lr, rank, jpl_w = 1.5e-4, 16, 0.40
    p2, s4d, s1 = I102.p2, I102.s4d, I102.s1
    DEPTHS = I102.DEPTHS
    DEPTH_TO_BLOCK = I102.DEPTH_TO_BLOCK

    for prm in model.parameters():
        prm.requires_grad_(False)
    wrappers_raw, lora_params = [], []
    for li in p2.ACTIVE_LAYERS:
        layer = model.model.layers[li]
        for mname, parent, attr in (("o_proj", layer.self_attn, "o_proj"), ("down_proj", layer.mlp, "down_proj")):
            w = p2.ToggleLoRALinear(getattr(parent, attr), r=rank, alpha=float(rank))
            setattr(parent, attr, w)
            wrappers_raw.append((f"L{li}.{mname}", parent, attr, w))
            lora_params.extend([w.lora_A, w.lora_B])

    jpl_tgts, w_meta = _build_whitened_t1bw_targets(t153_npz, is_shuf=is_shuf, seed=seed, alpha=0.5, gamma=0.02)
    jpl_mlps = {d: p2.DiscardableTransitionMLP(d_in=1024, d_hid=max(512, int(jpl_tgts[d].shape[1])), d_out=int(jpl_tgts[d].shape[1])).to(dev) for d in DEPTHS}

    s4d.prewarm_mlps_depths(model, wrappers_raw, t153_npz, jpl_tgts, jpl_mlps, DEPTHS, pad_id, dev, seed + 888)
    prewarm_fit = s1.eval_prewarm_mlp_fit(model, wrappers_raw, t153_npz, jpl_tgts, jpl_mlps, DEPTHS, pad_id, dev)
    for mm in jpl_mlps.values():
        mm.eval()
        for prm in mm.parameters():
            prm.requires_grad_(False)

    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    rng = np.random.default_rng(seed)
    _ = rng.permutation(0)
    _ = rng.permutation(n_code_tr)
    n_pass_tot = len(t153_npz["tr_ids_off"]) - 1
    j_perm, j_cur = rng.permutation(n_pass_tot), 0
    ids_f, ids_o = t153_npz["tr_ids_flat"], t153_npz["tr_ids_off"]
    pts_f, pts_o = t153_npz["tr_pts_flat"], t153_npz["tr_pts_off"]

    grad_samples = []
    grad_norms_all = []
    loss_step0 = loss_final = None

    try:
        model.train()
        for step in range(steps):
            frac = step / max(1, steps - 1)
            lr_mul = min(1.0, (step + 1) / float(warmup_steps)) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            opt.param_groups[0]["lr"] = lr * lr_mul
            opt.zero_grad(set_to_none=True)

            batch = []
            while len(batch) < 4:
                if j_cur >= len(j_perm):
                    j_perm, j_cur = rng.permutation(n_pass_tot), 0
                pi = int(j_perm[j_cur]); j_cur += 1
                ids = ids_f[int(ids_o[pi]) : int(ids_o[pi + 1])].astype(np.int64)[:512]
                pts = np.clip(pts_f[int(pts_o[pi]) : int(pts_o[pi + 1])].astype(np.int64), 0, len(ids) - 1)
                if len(ids) >= 8 and len(pts) >= 3:
                    batch.append((ids, pts, {dep: jpl_tgts[dep][int(pts_o[pi]) : int(pts_o[pi + 1])] for dep in DEPTHS}))

            ml = max(len(x[0]) for x in batch)
            inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
            att = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
            for bi, (ids, _, _) in enumerate(batch):
                inp[bi, : len(ids)] = torch.from_numpy(ids).to(dev)
                att[bi, : len(ids)] = 1

            cap = {}
            hks = [model.model.layers[DEPTH_TO_BLOCK[d]].register_forward_hook(lambda _m, _i, o, idx=DEPTH_TO_BLOCK[d]: cap.__setitem__(idx, o[0] if isinstance(o, tuple) else o)) for d in DEPTHS]
            try:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    model(input_ids=inp, attention_mask=att, use_cache=False)
                term_losses = {}
                for dep in DEPTHS:
                    li = DEPTH_TO_BLOCK[dep]
                    dh = torch.cat([cap[li][bi, pts, :].float()[1:] - cap[li][bi, pts, :].float()[:-1] for bi, (_, pts, _) in enumerate(batch)], dim=0)
                    dz = torch.cat([torch.from_numpy(ts[dep]).to(dev)[1:] - torch.from_numpy(ts[dep]).to(dev)[:-1] for _, _, ts in batch], dim=0)
                    pr = jpl_mlps[dep](dh)
                    term_losses[dep] = (jpl_w / float(len(DEPTHS))) * ((1.0 - F.cosine_similarity(pr, dz, dim=-1).mean()) + F.mse_loss(F.normalize(pr, dim=-1), F.normalize(dz, dim=-1)))
                total_loss = sum(term_losses.values())
                lval = float(total_loss.item())

                if (step % grad_log_every == 0) or (step == steps - 1):
                    rec_g = {"step": int(step)}
                    for dep in DEPTHS:
                        gd = torch.autograd.grad(term_losses[dep], lora_params, retain_graph=True, allow_unused=True)
                        gn_d = math.sqrt(sum(float(g.detach().float().pow(2).sum().item()) for g in gd if g is not None))
                        rec_g[f"d{dep}_weighted_grad_norm"] = round(gn_d, 6)
                    grad_samples.append(rec_g)

                total_loss.backward()
            finally:
                for hk in hks:
                    hk.remove()
            del inp, att, cap

            if step == 0:
                loss_step0 = round(lval, 6)
            loss_final = round(lval, 6)
            gn = float(torch.nn.utils.clip_grad_norm_(lora_params, 1.0).item())
            grad_norms_all.append(gn)
            opt.step()

        state = {}
        for tag, parent, attr, w in wrappers_raw:
            state[tag] = {"lora_A": w.lora_A.detach().cpu().clone(), "lora_B": w.lora_B.detach().cpu().clone(), "scale": float(w.scale)}
            setattr(parent, attr, w.base)
        per_depth_mean = {
            f"d{dep}_mean_grad_norm": round(float(np.mean([s[f"d{dep}_weighted_grad_norm"] for s in grad_samples])), 6)
            for dep in DEPTHS
        }
        diag = {
            "arm": ("T1bws" if is_shuf else "T1bw"),
            "seed": int(seed), "steps": int(steps), "warmup_steps": int(warmup_steps),
            "freeze_heads_after_prewarm": True,
            "whitening_meta": w_meta,
            "prewarm_mlp_fit": prewarm_fit,
            "loss_step0": loss_step0, "loss_final": loss_final,
            "total_grad_norm_mean": round(float(np.mean(grad_norms_all)), 5),
            "per_term_grad_norms_by_depth": per_depth_mean,
            "per_term_grad_samples": grad_samples,
            "elapsed_sec": round(time.time() - t0, 1),
        }
        return state, diag
    except Exception:
        for _, parent, attr, w in wrappers_raw:
            setattr(parent, attr, w.base)
        raise
    finally:
        del wrappers_raw, jpl_mlps, opt
        gc.collect()
        torch.cuda.empty_cache()


def _load_rsa_ds(rsa_npz_path: Path, wm380_seqs, wm380_pts, fl295_seqs, fl295_pts) -> dict:
    from scipy.stats import rankdata
    d_r = np.load(rsa_npz_path, allow_pickle=True)
    out = {}
    for key, seqs, pts_l in (("wm", wm380_seqs, wm380_pts), ("lg", fl295_seqs, fl295_pts)):
        pids = d_r[f"{key}__pids"]
        tkeys = d_r[f"{key}__type_keys"]
        T_tf = d_r[f"{key}__T_tfidf"].astype(np.float64)
        n = len(pids)
        wi_i, wi_j = np.where((pids[:, None] == pids[None, :]) & (np.arange(n)[:, None] < np.arange(n)[None, :]))
        ac_i, ac_j = np.where((pids[:, None] != pids[None, :]) & (np.arange(n)[:, None] < np.arange(n)[None, :]))
        rng = np.random.default_rng(5800 + (0 if key == "wm" else 1))
        if len(ac_i) > 20000:
            sel = rng.choice(len(ac_i), size=20000, replace=False)
            ac_i, ac_j = ac_i[sel], ac_j[sel]
        z_wi = rankdata(T_tf[wi_i, wi_j]).astype(np.float64); z_wi = (z_wi - z_wi.mean()) / max(1e-12, z_wi.std())
        z_ac = rankdata(T_tf[ac_i, ac_j]).astype(np.float64); z_ac = (z_ac - z_ac.mean()) / max(1e-12, z_ac.std())
        ref_ranks = {}
        for dep in I102.DEPTHS:
            ref_ranks[dep] = {}
            for rname, rkey in (("gemma4_31b", "S_gemma"), ("teacher_avg5", "S_teacher_avg5")):
                S_ref = d_r[f"{key}__d{dep}__{rkey}"].astype(np.float64)
                rw = rankdata(S_ref[wi_i, wi_j]).astype(np.float64); rw = (rw - rw.mean()) / max(1e-12, rw.std())
                ra = rankdata(S_ref[ac_i, ac_j]).astype(np.float64); ra = (ra - ra.mean()) / max(1e-12, ra.std())
                ref_ranks[dep][rname] = (rw, ra)
        out[key] = {
            "seqs": seqs, "pts_l": pts_l, "type_keys": tkeys,
            "wi_i": wi_i, "wi_j": wi_j, "ac_i": ac_i, "ac_j": ac_j,
            "z_wi": z_wi, "z_ac": z_ac, "ref_ranks": ref_ranks,
        }
    return out


def _agg_rsa(rsa_list: list[dict]) -> dict:
    out = {}
    for ds_key in rsa_list[0]:
        out[ds_key] = {}
        for dk in rsa_list[0][ds_key]:
            out[ds_key][dk] = {}
            for ref in rsa_list[0][ds_key][dk]:
                out[ds_key][dk][ref] = {
                    m: round(float(np.mean([r[ds_key][dk][ref][m] for r in rsa_list])), 5)
                    for m in ("within_raw", "within_partial", "across_raw", "across_partial")
                }
    return out


def _adapter_fro(state: dict, scale_mult: float = 1.0) -> float:
    fro_sq = 0.0
    for v in state.values():
        dw = (v["lora_B"].float() @ v["lora_A"].float()) * (float(v["scale"]) * float(scale_mult))
        fro_sq += float(torch.linalg.matrix_norm(dw).item() ** 2)
    return round(float(np.sqrt(fro_sq)), 5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp263-dir", type=Path, default=I102.EXP263_DIR)
    ap.add_argument("--item153-targets-npz", type=Path, required=True)
    ap.add_argument("--storyanalogy-json", type=Path, required=True)
    ap.add_argument("--rsa-targets-npz", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--hits-cache-npz", type=Path, required=True, help="Per-item vectors stored strictly outside git")
    ap.add_argument("--no-plain-ce", action="store_true", help="Strike Referee Addition 3d (norm-matched plain_ce)")
    ap.add_argument("--batch-size-nll", type=int, default=8)
    ap.add_argument("--batch-size-ab", type=int, default=32)
    args = ap.parse_args()

    t0_all = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s1 = I102.s1
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "adapters").mkdir(parents=True, exist_ok=True)
    (args.out_dir / "ckpt").mkdir(parents=True, exist_ok=True)
    script_sha = _sha256_file(Path(__file__))

    t153_sha = _sha256_file(args.item153_targets_npz)
    assert t153_sha != FORBIDDEN_CHAT_TARGETS_SHA, "TEACHER RULE VIOLATION: chat-teacher target pack 85e357c6 is forbidden!"
    t153_npz = dict(np.load(args.item153_targets_npz, allow_pickle=True))
    assert "T1b_30_tr" in t153_npz and "C0b_30_tr" in t153_npz, "Target pack must contain base-teacher T1b & C0b!"

    arn_csv = args.exp263_dir / "cache/arn_dataset.csv"
    sel_mask, split_meta = _build_50_50_story_split(arn_csv)
    tst_mask = ~sel_mask
    print(
        f"[ITEM154] ARN proverb split: sel={split_meta['n_selection_items']} test={split_meta['n_test_items']} | "
        f"test_items_with_first_or_second_choice_in_selection={split_meta['test_items_with_first_or_second_choice_in_selection_half']}/{split_meta['n_test_items']} "
        f"(strict_3story_disjoint={split_meta['test_items_strictly_3story_disjoint_from_selection_half']}/{split_meta['n_test_items']}) "
        f"sha={split_meta['split_mask_sha256'][:12]}",
        flush=True,
    )

    rsa_p = args.rsa_targets_npz or (args.exp263_dir / "cache/eval_item102_rsa_targets.npz")
    rsa_sha = _sha256_file(rsa_p) if rsa_p.exists() else None

    hf_id = "Qwen/Qwen3-0.6B-Base"
    tok = AutoTokenizer.from_pretrained(hf_id)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    tok_A = tok.encode(" A", add_special_tokens=False)[-1]
    tok_B = tok.encode(" B", add_special_tokens=False)[-1]

    dt = np.load(args.exp263_dir / "cache/test_s_frozen_donors_22_30_50.npz", allow_pickle=True)
    d_c = dict(np.load(args.exp263_dir.parent / "exp258_code_lattice/targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
    d_m_eval = dict(np.load(args.exp263_dir / "cache/targets_myth_epic_31b_gpa_gcca.npz", allow_pickle=True))
    n_code_tr = len(d_c["tr_ids_off"]) - 1

    wm_f, wm_o = dt["wm_ev_ids_flat"], dt["wm_ev_ids_off"]
    wm_pf, wm_po = dt["wm_ev_pts_flat"], dt["wm_ev_pts_off"]
    wm380_seqs = [wm_f[int(wm_o[i]) : int(wm_o[i + 1])].astype(np.int64)[:512].tolist() for i in range(len(wm_o) - 1)]
    wm380_pts = [np.clip(wm_pf[int(wm_po[i]) : int(wm_po[i + 1])].astype(np.int64), 1, len(wm380_seqs[i]) - 1).tolist() for i in range(len(wm_o) - 1)]
    hm_f, hm_o = d_m_eval["ev_ids_flat"], d_m_eval["ev_ids_off"]
    hm_set = {tuple(hm_f[int(hm_o[i]) : int(hm_o[i + 1])].astype(np.int64)[:512].tolist()) for i in range(len(hm_o) - 1)}
    c234_idx = [i for i, s in enumerate(wm380_seqs) if tuple(s) in hm_set]
    wm234_seqs = [wm380_seqs[i] for i in c234_idx]
    wm234_pts = [wm380_pts[i] for i in c234_idx]
    wm234_slices = {"all_tokens": [np.ones(max(0, (len(sq) - 1) - int(pt[0])), dtype=bool) for sq, pt in zip(wm234_seqs, wm234_pts)]}

    lg_f, lg_o = dt["lg_ev_ids_flat"], dt["lg_ev_ids_off"]
    lg_pf, lg_po = dt["lg_ev_pts_flat"], dt["lg_ev_pts_off"]
    fl295_seqs = [lg_f[int(lg_o[i]) : int(lg_o[i + 1])].astype(np.int64)[:512].tolist() for i in range(len(lg_o) - 1)]
    fl295_pts = [np.clip(lg_pf[int(lg_po[i]) : int(lg_po[i + 1])].astype(np.int64), 1, len(fl295_seqs[i]) - 1).tolist() for i in range(len(lg_o) - 1)]
    fl_conc_masks, fl_conc_meta = I102.c234._build_formal_logic_conclusion_slices(fl295_seqs, fl295_pts, tok)
    assert fl_conc_meta["conclusion_mask_sha256"] == I102.EXPECTED_FL_MASK_SHA256
    fl295_slices = {
        "all_tokens": [np.ones(max(0, (len(sq) - 1) - int(pt[0])), dtype=bool) for sq, pt in zip(fl295_seqs, fl295_pts)],
        "conclusion_tokens": fl_conc_masks["conclusion_tokens"],
    }

    bn_rows = [json.loads(l) for l in open(args.exp263_dir / "cache/brand_new_myths.jsonl") if l.strip()]
    bn_seqs = [tok.encode(r["text"], add_special_tokens=False) for r in bn_rows]
    bn_slices = {"all_tokens": [np.ones(len(s) - 1, dtype=bool) for s in bn_seqs]}

    ev_cf, ev_co = d_c["ev_ids_flat"], d_c["ev_ids_off"]
    code_seqs = [ev_cf[int(ev_co[i]) : int(ev_co[i + 1])].astype(np.int64).tolist() for i in range(len(ev_co) - 1)]
    code_slices = {"all_tokens": [np.ones(len(s) - 1, dtype=bool) for s in code_seqs]}

    rsa_ds = _load_rsa_ds(rsa_p, wm380_seqs, wm380_pts, fl295_seqs, fl295_pts) if rsa_p.exists() else None
    arn_cats, arn_raw_pairs, _ = SA._load_arn_raw_and_optional_chat(arn_csv, tok, include_chat=False)
    sa_pairs = I102._load_storyanalogy_prompts(args.storyanalogy_json, tok)
    masks = {p: (arn_cats == p) for p in PARTITIONS}

    model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=torch.float32).to(dev)
    model.eval()
    guard_tuple = s1.capture_unwrapped_guard_logits(model, wm234_seqs, pad_id, dev)

    def _eval_all():
        res = {
            "wm234": I102.eval_nll_slices_fp32(model, wm234_seqs, wm234_pts, wm234_slices, pad_id, dev, args.batch_size_nll),
            "fl295": I102.eval_nll_slices_fp32(model, fl295_seqs, fl295_pts, fl295_slices, pad_id, dev, args.batch_size_nll),
            "brand_new": I102.eval_nll_slices_fp32(model, bn_seqs, None, bn_slices, pad_id, dev, args.batch_size_nll),
            "code_eval": I102.eval_nll_slices_fp32(model, code_seqs, None, code_slices, pad_id, dev, args.batch_size_nll),
            "rsa58": (I102.eval_item58_rsa_one_model(model, rsa_ds, pad_id, dev, args.batch_size_nll) if rsa_ds is not None else None),
        }
        _, sa_m, sa_h = I102.eval_ab_prompts_fp32(model, sa_pairs, tok_A, tok_B, pad_id, dev, args.batch_size_ab)
        res["storyanalogy"] = {"margin": sa_m, "hit": sa_h}
        _, _, rh = I102.eval_ab_prompts_fp32(model, arn_raw_pairs, tok_A, tok_B, pad_id, dev, args.batch_size_ab)
        res["arn_raw"] = {"hit": rh}
        return res

    base_ev = _eval_all()
    base_rh = base_ev["arn_raw"]["hit"]
    base_ref = {
        "wm234_cv2": base_ev["wm234"]["slices"]["all_tokens"]["nll_cv2"],
        "fl_conc_cv2": base_ev["fl295"]["slices"]["conclusion_tokens"]["nll_cv2"],
        "brand_new_cv2": base_ev["brand_new"]["slices"]["all_tokens"]["nll_cv2"],
        "code_eval_cv2": base_ev["code_eval"]["slices"]["all_tokens"]["nll_cv2"],
        "storyanalogy_acc": round(float(base_ev["storyanalogy"]["hit"].mean()), 5),
        "storyanalogy_margin": round(float(base_ev["storyanalogy"]["margin"].mean()), 5),
        "arn_raw": {
            **{p: round(float(base_rh[masks[p]].mean()), 5) for p in PARTITIONS},
            "total": round(float(base_rh.mean()), 5),
            "selection_half_total": round(float(base_rh[sel_mask].mean()), 5),
            "test_half_total": round(float(base_rh[tst_mask].mean()), 5),
            "surface_slope": round(float(base_rh[masks["near_vs_far"]].mean() - base_rh[masks["far_vs_near"]].mean()), 5),
        },
        "rsa58": base_ev["rsa58"],
    }
    print(f"[ITEM154] BASE Qwen3-0.6B-Base arn_tot={base_ref['arn_raw']['total']:.4f} slp={base_ref['arn_raw']['surface_slope']:+.4f} SA={base_ref['storyanalogy_acc']:.4f} wm234={base_ref['wm234_cv2']:.4f}", flush=True)

    hits_pack = {
        "arn_cats": arn_cats,
        "selection_mask_50_50": sel_mask.astype(np.uint8),
        "base__arn_raw_hit": base_rh.astype(np.float32),
        "base__sa_hit": base_ev["storyanalogy"]["hit"].astype(np.float32),
        "base__sa_margin": base_ev["storyanalogy"]["margin"].astype(np.float32),
    }

    def _summarize_setting(tag: str, evs: list[dict], dgs: list[dict]) -> tuple[dict, np.ndarray]:
        def _nll_vs_base(k, sl):
            b_sl = base_ev[k]["slices"][sl]
            diffs_s = [e[k]["slices"][sl]["nll_cv2"] - b_sl["nll_cv2"] for e in evs]
            it_d = np.mean([e[k]["slices"][sl]["item_cv2_sum"] - b_sl["item_cv2_sum"] for e in evs], axis=0)
            bt = I102._paired_passage_boot_nll(it_d, b_sl["item_tok"], I102._det_seed(f"154|{tag}|{k}|{sl}"))
            return {"delta_cv2_5seed_mean": round(float(np.mean(diffs_s)), 6), "seed_t_ci95": I102._five_seed_t_ci(diffs_s), "passage_boot": bt}

        rh_mat = np.stack([e["arn_raw"]["hit"] for e in evs], axis=0)
        rh_mean = rh_mat.mean(axis=0)
        arn_out = {}
        for p in PARTITIONS:
            mk = masks[p]
            arn_out[p] = {
                "acc": round(float(rh_mean[mk].mean()), 5),
                "vs_base": S0._paired_item_boot_ci(rh_mean[mk], base_rh[mk], I102._det_seed(f"154|{tag}|p|{p}")),
            }
        tot_ds = [float(rh_mat[i].mean() - base_rh.mean()) for i in range(len(evs))]
        arn_out["total"] = {
            "acc": round(float(rh_mean.mean()), 5),
            "vs_base_item_boot": S0._paired_item_boot_ci(rh_mean, base_rh, I102._det_seed(f"154|{tag}|tot")),
            "vs_base_seed_t": I102._five_seed_t_ci(tot_ds),
        }
        arn_out["selection_half_total"] = round(float(rh_mean[sel_mask].mean()), 5)
        arn_out["test_half_total"] = {
            "acc": round(float(rh_mean[tst_mask].mean()), 5),
            "vs_base_item_boot": S0._paired_item_boot_ci(rh_mean[tst_mask], base_rh[tst_mask], I102._det_seed(f"154|{tag}|tst")),
        }
        arn_out["surface_slope"] = round(float(rh_mean[masks["near_vs_far"]].mean() - rh_mean[masks["far_vs_near"]].mean()), 5)

        sa_h_mat = np.stack([e["storyanalogy"]["hit"] for e in evs], axis=0)
        sa_m_mat = np.stack([e["storyanalogy"]["margin"] for e in evs], axis=0)
        hits_pack[f"{tag}__arn_raw_hit"] = rh_mat.astype(np.float32)
        hits_pack[f"{tag}__sa_hit"] = sa_h_mat.astype(np.float32)
        hits_pack[f"{tag}__sa_margin"] = sa_m_mat.astype(np.float32)

        rec = {
            "fro_mean": round(float(np.mean([d["fro"] for d in dgs])), 5),
            "kl_on_mean": round(float(np.mean([d["kl_on"] for d in dgs])), 6),
            "per_seed_diag": dgs,
            "nll_vs_base": {
                "wm234": _nll_vs_base("wm234", "all_tokens"),
                "fl295_conclusion": _nll_vs_base("fl295", "conclusion_tokens"),
                "brand_new": _nll_vs_base("brand_new", "all_tokens"),
                "code_eval": _nll_vs_base("code_eval", "all_tokens"),
            },
            "storyanalogy": {
                "acc": round(float(sa_h_mat.mean()), 5),
                "margin": round(float(sa_m_mat.mean()), 5),
                "acc_vs_base_boot": S0._paired_item_boot_ci(sa_h_mat.mean(0), base_ev["storyanalogy"]["hit"], I102._det_seed(f"154|{tag}|sa")),
            },
            "arn_raw": arn_out,
            "rsa58_mean": (_agg_rsa([e["rsa58"] for e in evs]) if rsa_ds is not None else None),
        }
        return rec, rh_mat

    def _eval_adapter_state(state: dict, scale_mult: float, guard_tag: str) -> tuple[dict, float, float]:
        wrappers = s1.attach_lora_wrappers(model, rank=16)
        try:
            b_scales = s1.load_adapter_into_wrappers(wrappers, state, dev)
            scaled = {k: float(v) * float(scale_mult) for k, v in b_scales.items()}
            tg = s1.verify_lora_toggle_guard(model, wrappers, scaled, guard_tuple, dev, label=guard_tag)
            for wtag, _, _, _, w in wrappers:
                w.scale = scaled[wtag]
                w.enabled = True
            ev_r = _eval_all()
            return ev_r, round(float(tg["all_on_kl_from_base"]), 6), float(tg["all_off_max_abs_diff_vs_unwrapped_fp32"])
        finally:
            s1.detach_lora_wrappers(wrappers)

    # Candidate settings for Referee Point 3g (T1b vs matched T1bs across doses x1,x2,x4,x8 & dial scales on x4,x8)
    t1b_candidates = {}   # cand_key -> (rh_mat_T1b, rh_mat_T1bs, summary_T1b)
    by_dose = {}
    saved_states = {}     # (dose, arm, sd) -> state

    for dose, steps_d, warmup_d in DOSES_4:
        arms_to_run = list(BASE_ARMS) + ([] if args.no_plain_ce else ["plain_ce"])
        arm_evs, arm_dgs, arm_mats = {}, {}, {}
        t1b_fros_by_seed = {}

        for arm in arms_to_run:
            arm_evs[arm], arm_dgs[arm] = [], []
            proxy_npz, proxy_arm = _make_base_arm_proxy_npz(t153_npz, arm) if arm in BASE_ARMS else (None, None)
            for sd in SEEDS:
                ad_p = args.out_dir / "adapters" / f"S1_base_{dose}_{arm}_s{sd}.pt"
                if ad_p.exists():
                    ck = torch.load(ad_p, map_location="cpu", weights_only=False)
                    state = ck["adapter_state"] if isinstance(ck, dict) and "adapter_state" in ck else ck
                    diag = ck.get("diag", {"arm": arm, "dose": dose, "seed": sd, "resumed": True}) if isinstance(ck, dict) else {"arm": arm, "dose": dose, "seed": sd, "resumed": True}
                else:
                    if arm in BASE_ARMS:
                        state, diag = I102.train_jpl_item102_arm(
                            model, tok, proxy_npz, proxy_arm, sd, steps_d, warmup_d,
                            freeze_heads_after_prewarm=True, n_code_tr=n_code_tr,
                        )
                        diag["arm"] = arm
                    else:
                        tgt_fro = t1b_fros_by_seed[sd]
                        state, diag = I102.train_plain_ce_norm_matched(
                            model, t153_npz, pad_id, dev, sd, tgt_fro, steps_d, warmup_d
                        )
                        diag["arm"] = "plain_ce"
                        diag["matched_T1b_fro"] = tgt_fro
                    torch.save({"adapter_state": state, "diag": diag}, ad_p)

                diag["fro"] = _adapter_fro(state, 1.0)
                if arm == "T1b":
                    t1b_fros_by_seed[sd] = diag["fro"]
                if dose in DIAL_DOSES and arm in DIAL_ARMS:
                    saved_states[(dose, arm, sd)] = state

                ev_r, kl_on, off_diff = _eval_adapter_state(state, 1.0, f"154:{dose}_{arm}_s{sd}")
                diag["kl_on"] = kl_on
                diag["off_max_diff"] = off_diff
                arm_evs[arm].append(ev_r)
                arm_dgs[arm].append(diag)

            arm_rec, rh_mat = _summarize_setting(f"{dose}_{arm}_sc1.0", arm_evs[arm], arm_dgs[arm])
            arm_mats[arm] = (arm_rec, rh_mat)
            print(
                f"[ITEM154] {dose} {arm:8s} sc=1.00 | arn={arm_rec['arn_raw']['total']['acc']:.4f} "
                f"({arm_rec['arn_raw']['total']['vs_base_item_boot']['diff']:+.4f}) "
                f"slp={arm_rec['arn_raw']['surface_slope']:+.4f} SA={arm_rec['storyanalogy']['acc']:.4f} "
                f"wm234={arm_rec['nll_vs_base']['wm234']['delta_cv2_5seed_mean']:+.5f} fro={arm_rec['fro_mean']:.3f} kl={arm_rec['kl_on_mean']:.4f}",
                flush=True,
            )

        def _pair_contrast(a_real, a_shuf):
            rm, sm = arm_mats[a_real][1], arm_mats[a_shuf][1]
            ds = [float(rm[i].mean() - sm[i].mean()) for i in range(len(SEEDS))]
            bt = S0._paired_item_boot_ci(rm.mean(0), sm.mean(0), I102._det_seed(f"154|{dose}|{a_real}_m_{a_shuf}"))
            st = I102._five_seed_t_ci(ds)
            wm_ds = [arm_evs[a_real][i]["wm234"]["slices"]["all_tokens"]["nll_cv2"] - arm_evs[a_shuf][i]["wm234"]["slices"]["all_tokens"]["nll_cv2"] for i in range(len(SEEDS))]
            return {
                "arn_raw_total_diff_item_boot": bt,
                "arn_raw_total_diff_seed_t": st,
                "both_cis_gt_0": bool(bt["sig_gt_0"] and st["ci95"][0] > 0.0),
                "wm234_cv2_diff_5seed": round(float(np.mean(wm_ds)), 6),
                "wm234_cv2_diff_seed_t": I102._five_seed_t_ci(wm_ds),
            }

        t1b_candidates[f"{dose}_sc1.0"] = (arm_mats["T1b"][1], arm_mats["T1bs"][1], arm_mats["T1b"][0])
        by_dose[dose] = {
            "status_type": "PRE_STATED_PRIMARY_C3" if dose == "x4" else "DESCRIPTIVE_DOSE_SWEEP",
            "steps": steps_d, "warmup": warmup_d,
            "arms": {a: arm_mats[a][0] for a in arms_to_run},
            "contrasts": {
                "T1b_minus_T1bs": _pair_contrast("T1b", "T1bs"),
                "C0b_minus_C0bs": _pair_contrast("C0b", "C0bs"),
                "T1b_minus_C0b": _pair_contrast("T1b", "C0b"),
            },
        }

    # Point 3c: Item 143 dose dial on saved x4 and x8 adapters of T1b and T1bs (zero training!)
    dial_out = {}
    for dose in DIAL_DOSES:
        dial_out[dose] = {}
        for sc in DIAL_SCALES:
            sk = f"scale_{sc:.2f}"
            d_mats = {}
            for arm in DIAL_ARMS:
                evs, dgs = [], []
                for sd in SEEDS:
                    st_a = saved_states[(dose, arm, sd)]
                    ev_r, kl_on, off_diff = _eval_adapter_state(st_a, sc, f"154_dial:{dose}_{arm}_sc{sc:.2f}_s{sd}")
                    evs.append(ev_r)
                    dgs.append({"arm": arm, "dose": dose, "seed": sd, "dial_scale": sc, "fro": _adapter_fro(st_a, sc), "kl_on": kl_on, "off_max_diff": off_diff})
                rec_d, mat_d = _summarize_setting(f"dial_{dose}_{arm}_sc{sc:.2f}", evs, dgs)
                d_mats[arm] = (rec_d, mat_d)
                print(
                    f"[ITEM154] DIAL {dose} {arm:4s} sc={sc:.2f} | arn={rec_d['arn_raw']['total']['acc']:.4f} "
                    f"({rec_d['arn_raw']['total']['vs_base_item_boot']['diff']:+.4f}) SA={rec_d['storyanalogy']['acc']:.4f} "
                    f"wm234={rec_d['nll_vs_base']['wm234']['delta_cv2_5seed_mean']:+.5f} fro={rec_d['fro_mean']:.3f} kl={rec_d['kl_on_mean']:.4f}",
                    flush=True,
                )
            t1b_candidates[f"{dose}_sc{sc:.2f}"] = (d_mats["T1b"][1], d_mats["T1bs"][1], d_mats["T1b"][0])
            rm, sm = d_mats["T1b"][1], d_mats["T1bs"][1]
            dial_out[dose][sk] = {
                "dial_scale": sc,
                "T1b": d_mats["T1b"][0],
                "T1bs": d_mats["T1bs"][0],
                "T1b_minus_T1bs_item_boot": S0._paired_item_boot_ci(rm.mean(0), sm.mean(0), I102._det_seed(f"154|dial|{dose}|{sk}")),
            }

    # Point 3g (Referee Addition): Select single best (dose, dial) T1b setting on selection half ONLY -> evaluate on test half
    sel_scores = {ck: round(float(v[0].mean(0)[sel_mask].mean()), 5) for ck, v in t1b_candidates.items()}
    best_ck = max(sel_scores, key=lambda k: sel_scores[k])
    best_t1b_mat, best_t1bs_mat, _ = t1b_candidates[best_ck]
    referee_3g = {
        "descriptive_referee_addition": True,
        "split_meta": split_meta,
        "selection_half_T1b_acc_by_setting": sel_scores,
        "selected_best_setting_on_selection_half": best_ck,
        "selected_selection_half_acc": sel_scores[best_ck],
        "heldout_test_half_T1b_acc": round(float(best_t1b_mat.mean(0)[tst_mask].mean()), 5),
        "heldout_test_half_untouched_acc": base_ref["arn_raw"]["test_half_total"],
        "heldout_test_half_T1bs_acc": round(float(best_t1bs_mat.mean(0)[tst_mask].mean()), 5),
        "heldout_test_half_T1b_minus_untouched": S0._paired_item_boot_ci(best_t1b_mat.mean(0)[tst_mask], base_rh[tst_mask], I102._det_seed("154|3g|vs_base")),
        "heldout_test_half_T1b_minus_T1bs": S0._paired_item_boot_ci(best_t1b_mat.mean(0)[tst_mask], best_t1bs_mat.mean(0)[tst_mask], I102._det_seed("154|3g|vs_shuf")),
    }
    print(
        f"[ITEM154] REFEREE_3G selected={best_ck} (sel={sel_scores[best_ck]:.4f}) | "
        f"test T1b={referee_3g['heldout_test_half_T1b_acc']:.4f} vs_base={referee_3g['heldout_test_half_T1b_minus_untouched']['diff']:+.4f} "
        f"{referee_3g['heldout_test_half_T1b_minus_untouched']['ci95']} | vs_T1bs={referee_3g['heldout_test_half_T1b_minus_T1bs']['diff']:+.4f} "
        f"{referee_3g['heldout_test_half_T1b_minus_T1bs']['ci95']}",
        flush=True,
    )

    # Section C.1-C.4: Whitened Base-Teacher Arms T1bw & T1bws at x2 and x4 (queued after plain x4 arms!)
    whitened_out = {}
    for w_dose, w_steps, w_warmup in (("x2", 120, 16), ("x4", 240, 32)):
        w_evs, w_dgs, w_mats = {}, {}, {}
        for warm, is_sh in (("T1bw", False), ("T1bws", True)):
            w_evs[warm], w_dgs[warm] = [], []
            for sd in SEEDS:
                ad_p = args.out_dir / "adapters" / f"S1_base_{w_dose}_{warm}_s{sd}.pt"
                if ad_p.exists():
                    ck = torch.load(ad_p, map_location="cpu", weights_only=False)
                    state = ck["adapter_state"] if isinstance(ck, dict) and "adapter_state" in ck else ck
                    diag = ck.get("diag", {"arm": warm, "dose": w_dose, "seed": sd, "resumed": True})
                else:
                    state, diag = _train_whitened_t1bw_arm(model, tok, t153_npz, is_shuf=is_sh, seed=sd, steps=w_steps, warmup_steps=w_warmup, n_code_tr=n_code_tr)
                    torch.save({"adapter_state": state, "diag": diag}, ad_p)
                diag["fro"] = _adapter_fro(state, 1.0)
                ev_r, kl_on, off_diff = _eval_adapter_state(state, 1.0, f"154w:{w_dose}_{warm}_s{sd}")
                diag["kl_on"] = kl_on
                diag["off_max_diff"] = off_diff
                w_evs[warm].append(ev_r)
                w_dgs[warm].append(diag)
            rec_w, mat_w = _summarize_setting(f"{w_dose}_{warm}_sc1.0", w_evs[warm], w_dgs[warm])
            # Attach mean per-depth gradient norms (C.3)
            if all("per_term_grad_norms_by_depth" in d for d in w_dgs[warm]):
                rec_w["per_term_grad_norms_by_depth_5seed_mean"] = {
                    f"d{dep}": round(float(np.mean([d["per_term_grad_norms_by_depth"][f"d{dep}_mean_grad_norm"] for d in w_dgs[warm]])), 6)
                    for dep in I102.DEPTHS
                }
            w_mats[warm] = (rec_w, mat_w)
            print(
                f"[ITEM154] WHITENED {w_dose} {warm:6s} | arn={rec_w['arn_raw']['total']['acc']:.4f} "
                f"(tst={rec_w['arn_raw']['test_half_total']['acc']:.4f}) SA={rec_w['storyanalogy']['acc']:.4f} "
                f"wm234={rec_w['nll_vs_base']['wm234']['delta_cv2_5seed_mean']:+.5f} fro={rec_w['fro_mean']:.3f} kl={rec_w['kl_on_mean']:.4f}",
                flush=True,
            )

        # Locked Section C.4 reading: (T1bw - T1bws) - (T1b - T1bs) on test-half ARN & StoryAnalogy + wm234 non-inferiority
        w_arn = w_mats["T1bw"][1].mean(0) - w_mats["T1bws"][1].mean(0)
        p_arn = hits_pack[f"{w_dose}_T1b_sc1.0__arn_raw_hit"].mean(0) - hits_pack[f"{w_dose}_T1bs_sc1.0__arn_raw_hit"].mean(0)
        w_sa = hits_pack[f"{w_dose}_T1bw_sc1.0__sa_hit"].mean(0) - hits_pack[f"{w_dose}_T1bws_sc1.0__sa_hit"].mean(0)
        p_sa = hits_pack[f"{w_dose}_T1b_sc1.0__sa_hit"].mean(0) - hits_pack[f"{w_dose}_T1bs_sc1.0__sa_hit"].mean(0)

        did_test_arn = S0._paired_item_boot_ci(w_arn[tst_mask], p_arn[tst_mask], I102._det_seed(f"154w|c4|{w_dose}|arn_tst"))
        did_all_arn = S0._paired_item_boot_ci(w_arn, p_arn, I102._det_seed(f"154w|c4|{w_dose}|arn_all"))
        did_sa = S0._paired_item_boot_ci(w_sa, p_sa, I102._det_seed(f"154w|c4|{w_dose}|sa"))
        wm_t1bw = w_mats["T1bw"][0]["nll_vs_base"]["wm234"]["delta_cv2_5seed_mean"]
        wm_t1b = by_dose[w_dose]["arms"]["T1b"]["nll_vs_base"]["wm234"]["delta_cv2_5seed_mean"]
        wm_no_worse = bool(wm_t1bw <= wm_t1b)
        helps = bool((did_test_arn["sig_gt_0"] or did_sa["sig_gt_0"]) and wm_no_worse)
        reading_c4 = "whitening helps" if helps else "no gain from whitening at this dose"

        whitened_out[w_dose] = {
            "steps": w_steps, "warmup": w_warmup,
            "arms": {"T1bw": w_mats["T1bw"][0], "T1bws": w_mats["T1bws"][0]},
            "T1bw_minus_T1bws_all_arn_boot": S0._paired_item_boot_ci(w_mats["T1bw"][1].mean(0), w_mats["T1bws"][1].mean(0), I102._det_seed(f"154w|{w_dose}|twin_all")),
            "T1bw_minus_T1bws_test_arn_boot": S0._paired_item_boot_ci(w_mats["T1bw"][1].mean(0)[tst_mask], w_mats["T1bws"][1].mean(0)[tst_mask], I102._det_seed(f"154w|{w_dose}|twin_tst")),
            "diff_in_diff_T1bw_vs_T1b_test_arn": did_test_arn,
            "diff_in_diff_T1bw_vs_T1b_all_arn": did_all_arn,
            "diff_in_diff_T1bw_vs_T1b_storyanalogy": did_sa,
            "wm234_T1bw_delta": wm_t1bw,
            "wm234_T1b_delta": wm_t1b,
            "wm234_no_worse_than_T1b": wm_no_worse,
            "reading_C4": reading_c4,
        }
        print(
            f"[ITEM154] READING_C4 {w_dose} | DiD test_arn={did_test_arn['diff']:+.4f} {did_test_arn['ci95']} | "
            f"DiD SA={did_sa['diff']:+.4f} {did_sa['ci95']} | wm_T1bw={wm_t1bw:+.5f} vs T1b={wm_t1b:+.5f} -> {reading_c4}",
            flush=True,
        )

    args.hits_cache_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp_h = args.hits_cache_npz.with_name(args.hits_cache_npz.stem + ".tmp.npz")
    np.savez_compressed(tmp_h, **hits_pack)
    tmp_h.replace(args.hits_cache_npz)

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "author_approved_training": "AUTHOR'S DIRECTION: BASE TEACHERS ONLY & DOSE SWEEP (23:07 PT Point 3) + WHITENED ARMS T1bw/T1bws (23:50 PT Section C.1)",
        "teacher_rule_enforced_no_chat_85e357c6": True,
        "item": "Item 154 — Base-Teacher Dose Sweep (x1, x2, x4, x8 + Dial + plain_ce) & Whitened Arms (T1bw/T1bws x2/x4) on Qwen3-0.6B-Base ONLY",
        "student_hf_id": hf_id,
        "zero_arn_text_stored": True,
        "script_sha256": script_sha,
        "item153_targets_npz_sha256": t153_sha,
        "rsa_targets_npz_sha256": rsa_sha,
        "hits_cache_npz_sha256": _sha256_file(args.hits_cache_npz),
        "prestated_x4_predictions_C3": [
            "(i) T1b costs less next-word loss than T1 at x4",
            "(ii) C0b does at least as well as C0 on wm234",
            "(iii) whether T1b keeps the ARN edge depends on Item 151 (Section B)",
        ],
        "base_reference": base_ref,
        "by_dose": by_dose,
        "dose_dial_x4_x8_T1b_T1bs_descriptive": dial_out,
        "referee_3g_50_50_story_split_selection_test": referee_3g,
        "whitened_arms_C1_C4": whitened_out,
        "elapsed_sec": round(time.time() - t0_all, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out_json.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.out_json)
    print(f"[ITEM154] ALL_DONE saved -> {args.out_json} elapsed_s={rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
