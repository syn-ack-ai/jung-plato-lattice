"""Exploratory Full 5-Seed Exp 257 Direct Logit-Path & Per-Passage Decomposition.

STATUS: EXPLORATORY (UNREGISTERED). Committed prior to execution.
Evaluates ALL 5 seeds (101..105) x 3 arms (`true_stratified_r3`, `shuffle_within_domain`, `kl_only`)
x 2 conditions (`a_all_on`, `b_zero_L15_20`) on the exact saved Exp 257 LoRA adapters in FP32 across:
  - `held_gut_seen_books`    (467 passages, 91,579 tokens, from 234 of 265 fit books)
  - `held_gut_unseen_books`  (427 passages, 84,410 tokens, from 162 unseen books)
  - `held_myth_unseen_books` (380 passages, Odyssey + Phantastes, unseen books)
  - `wikitext2`              (62 articles)
  - `dev_code`               (399 functions)
  - `held_gut_enlarged`      (894 passages = seen + unseen, for cross-set v_bar cosine)

Implements every requested Part A decomposition check:
  1. 8 counterfactuals per row (strictly 2-fold passage-grouped OOF for set-wide v_bar and alpha):
       `base`, `temp_only`, `mean_vocab_only`, `temp_plus_mean_vocab`,
       `residual_not_setwide_only` ("not explained by a set-wide vocabulary offset or temperature"),
       `passage_mean_residual_only` (constant per passage/article mean of dz_res),
       `within_passage_remainder_only` (dz_res minus per-passage/article mean),
       `full_edit`.
  2. Both orderings + non-additive remainder:
       - `residual_not_setwide_only - base` vs `full_edit - temp_plus_mean_vocab` (+ remainder)
       - `within_passage_remainder_only - base` vs `residual_not_setwide_only - passage_mean_residual_only` (+ remainder)
  3. Paired 5-seed t-CIs (df=4) AND 10k item-level paired bootstrap 95% CIs on every component
     vs base, and strictly as differences (not ratios) for `true - shuf` and `true - kl_only`.
  4. Direct "accent" test: per-seed & 5-seed cosine between v_bar(held_gut_enlarged) and
     v_bar(wikitext2), v_bar(dev_code), v_bar(held_gut_seen_books), v_bar(held_gut_unseen_books),
     v_bar(held_myth_unseen_books), PLUS top-30 boosted and top-30 suppressed tokens of each v_bar.
  5. Direct L15..20 cancellation amount check (`a_all_on` vs `b_zero_L15_20`): change in squared
     L2 norm ||v_bar||_2^2, ||v_bar||_2, mean_vocab_only delta NLL (T1 & cv2), AND energy share.
"""
import gc
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
EXP258_DIR = ROOT.parent / "exp258_code_lattice"
for p in (str(ROOT), str(EXP258_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_exp257_cancellation_temp_and_entropy_cuda as eval_te  # noqa: E402
import eval_rigorous as ev  # noqa: E402
import recipe_rigorous as rec  # noqa: E402
import run_exp257_cancellation_diagnostic_cuda as diag257  # noqa: E402
import run_exploratory_bias_gain_radial_and_e1_cuda as ex  # noqa: E402

SEEDS = [101, 102, 103, 104, 105]
ARMS = ("true_stratified_r3", "shuffle_within_domain", "kl_only")
CONDS = ("a_all_on", "b_zero_L15_20")
ADAPTER_DIR = ROOT / "results_cancellation_diag" / "adapters"
OUT_DIR = ROOT / "results_exploratory_edits"
T_GRID = eval_te.T_GRID
T1_IDX = eval_te.T1_IDX
CF_NAMES = (
    "base",
    "temp_only",
    "mean_vocab_only",
    "temp_plus_mean_vocab",
    "residual_not_setwide_only",
    "passage_mean_residual_only",
    "within_passage_remainder_only",
    "passage_mean_residual_xfit_only",
    "within_passage_remainder_xfit_only",
    "full_edit",
)
SPLIT_NAMES = (
    "held_gut_seen_books",
    "held_gut_unseen_books",
    "held_myth_unseen_books",
    "wikitext2",
    "dev_code",
    "held_gut_enlarged",
)


def make_tgrid_scorer(dev):
    """Build fast exact FP32 31-temperature NLL scorer (tries torch.compile on fixed (32, V) tiles
    with exact parity verification against eager, falling back cleanly to eager if unavailable)."""
    inv_t_gpu = torch.tensor([1.0 / float(T) for T in T_GRID], dtype=torch.float32, device=dev)

    def _eager_tile(sl: torch.Tensor, tg_sh: torch.Tensor, inv_t: torch.Tensor) -> torch.Tensor:
        mx = sl.max(dim=-1, keepdim=True).values
        sh = sl - mx
        tg_s = tg_sh - mx.squeeze(-1)
        cols = []
        for ti in range(len(T_GRID)):
            invT = inv_t[ti]
            lse = torch.log(torch.exp(sh * invT).sum(dim=-1))
            cols.append((lse - tg_s * invT).sum())
        return torch.stack(cols)

    compiled_fn = None
    try:
        fn_c = torch.compile(_eager_tile, fullgraph=True)
        # Verify exact FP32 parity on a dummy fixed-shape (32, 151936) tile
        dummy_sl = torch.randn((32, 151936), dtype=torch.float32, device=dev)
        dummy_tg = dummy_sl[:, 0].clone()
        r_e = _eager_tile(dummy_sl, dummy_tg, inv_t_gpu)
        r_c = fn_c(dummy_sl, dummy_tg, inv_t_gpu)
        max_err = float((r_e - r_c).abs().max().item())
        del dummy_sl, dummy_tg, r_e, r_c
        torch.cuda.empty_cache()
        if max_err < 1e-3:
            compiled_fn = fn_c
            print(f"[TGRID] torch.compile verified (max_abs_diff={max_err:.2e} across 32x151936)", flush=True)
        else:
            print(f"[TGRID] torch.compile parity diff {max_err:.2e} >= 1e-3; using eager", flush=True)
    except Exception as e:
        print(f"[TGRID] torch.compile unavailable ({e}); using eager", flush=True)

    def score_seq(lg: torch.Tensor, tgt: torch.Tensor, chunk_tok: int = 32) -> np.ndarray:
        L = int(lg.shape[0])
        out = np.zeros(len(T_GRID), dtype=np.float64)
        for c0 in range(0, L, chunk_tok):
            c1 = min(L, c0 + chunk_tok)
            sl = lg[c0:c1]
            tg = sl.gather(1, tgt[c0:c1].unsqueeze(1)).squeeze(1)
            if compiled_fn is not None and (c1 - c0) == chunk_tok:
                out += compiled_fn(sl, tg, inv_t_gpu).double().cpu().numpy()
            else:
                out += _eager_tile(sl, tg, inv_t_gpu).double().cpu().numpy()
        return out

    return score_seq


def finalize_cf_arrays(cf_nll: dict, item_tok: np.ndarray):
    """Compute exact raw T=1 and 2-fold CV temp-scaled (cv2) NLL + per-item sums for every counterfactual."""
    n_items = len(item_tok)
    folds = np.array([i % 2 for i in range(n_items)], dtype=np.int32)
    tot_tok = int(item_tok.sum())
    out = {}
    for cname, mat in cf_nll.items():
        raw_sums = mat[:, T1_IDX]
        cv2_sums = np.zeros(n_items, dtype=np.float64)
        cv2_T = []
        for f in (0, 1):
            tr_m, te_m = folds != f, folds == f
            ti = int(np.argmin(mat[tr_m].sum(axis=0) / max(1, int(item_tok[tr_m].sum()))))
            cv2_T.append(T_GRID[ti])
            cv2_sums[te_m] = mat[te_m, ti]
        out[cname] = {
            "nll_T1": round(float(raw_sums.sum() / max(1, tot_tok)), 6),
            "cv2_nll": round(float(cv2_sums.sum() / max(1, tot_tok)), 6),
            "cv2_T": cv2_T,
            "item_raw_sum": raw_sums.tolist(),
            "item_cv2_sum": cv2_sums.tolist(),
            "item_tok": item_tok.tolist(),
        }
    return out


@torch.no_grad()
def eval_base_once(model_base, seqs, groups, score_seq, pad_id, dev, batch_size=4):
    """Compute exact base NLL grid (n_items, nT) once per split so it is reused across all 30 states."""
    model_base.eval()
    uniq_g = sorted(set(groups))
    g_to_idx = {g: i for i, g in enumerate(uniq_g)}
    n_items = len(uniq_g)
    nll = np.zeros((n_items, len(T_GRID)), dtype=np.float64)
    toks = np.zeros(n_items, dtype=np.int64)
    for s in range(0, len(seqs), batch_size):
        batch = seqs[s : s + batch_size]
        b_grps = groups[s : s + batch_size]
        ml = max(len(x) for x in batch)
        inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
        attn = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
        for bi, ids in enumerate(batch):
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
            attn[bi, : len(ids)] = 1
        lg_b = model_base(input_ids=inp, attention_mask=attn, use_cache=False).logits
        for bi, (ids, grp) in enumerate(zip(batch, b_grps)):
            L = len(ids) - 1
            gi = g_to_idx[grp]
            z0c = lg_b[bi, :L].float()
            z0c = z0c - z0c.mean(dim=-1, keepdim=True)
            toks[gi] += L
            nll[gi] += score_seq(z0c, inp[bi, 1 : L + 1])
            del z0c
        del lg_b, inp, attn
    torch.cuda.empty_cache()
    return nll, toks


@torch.no_grad()
def decomp_single_split(
    model_base, model_edit, seqs, groups, base_nll_mat, base_tok_arr,
    score_seq, pad_id, dev, batch_size=2,
):
    """Run exact 2-fold OOF set-wide + per-passage/article decomposition on ONE split.
    Handles both single-chunk passages (held_gut, held_myth, dev_code) AND multi-chunk articles (wikitext2)!"""
    model_base.eval()
    model_edit.eval()
    V = int(model_base.config.vocab_size)
    uniq_g = sorted(set(groups))
    g_to_idx = {g: i for i, g in enumerate(uniq_g)}
    n_items = len(uniq_g)
    item_fold = np.array([i % 2 for i in range(n_items)], dtype=np.int32)
    is_multichunk = len(seqs) > n_items  # True for wikitext2 (62 articles across ~600 chunks)

    # Pass 1: per-fold sufficient stats for OOF (v_bar, alpha) + exact per-article sums if multi-chunk
    sum_dz = [torch.zeros(V, dtype=torch.float64, device=dev) for _ in (0, 1)]
    sum_z0 = [torch.zeros(V, dtype=torch.float64, device=dev) for _ in (0, 1)]
    sum_z0_sq = [0.0, 0.0]
    sum_z0_dz = [0.0, 0.0]
    n_tok_f = [0, 0]

    # For multi-chunk articles (only 62 items -> ~110 MB CPU RAM for full + 2 half-article folds!),
    # accumulate per-item sum_dz and sum_z0 overall AND split into first-half vs second-half token positions!
    art_sum_dz = np.zeros((n_items, V), dtype=np.float64) if is_multichunk else None
    art_sum_z0 = np.zeros((n_items, V), dtype=np.float64) if is_multichunk else None
    art_tok = np.zeros(n_items, dtype=np.int64) if is_multichunk else None
    art_sum_dz_h = [np.zeros((n_items, V), dtype=np.float64), np.zeros((n_items, V), dtype=np.float64)] if is_multichunk else None
    art_sum_z0_h = [np.zeros((n_items, V), dtype=np.float64), np.zeros((n_items, V), dtype=np.float64)] if is_multichunk else None
    art_tok_h = [np.zeros(n_items, dtype=np.int64), np.zeros(n_items, dtype=np.int64)] if is_multichunk else None
    art_mid = (base_tok_arr // 2) if is_multichunk else None
    art_cur1 = np.zeros(n_items, dtype=np.int64) if is_multichunk else None

    for s in range(0, len(seqs), batch_size):
        batch = seqs[s : s + batch_size]
        b_grps = groups[s : s + batch_size]
        ml = max(len(x) for x in batch)
        inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
        attn = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
        for bi, ids in enumerate(batch):
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
            attn[bi, : len(ids)] = 1
        lg_b = model_base(input_ids=inp, attention_mask=attn, use_cache=False).logits
        lg_e = model_edit(input_ids=inp, attention_mask=attn, use_cache=False).logits
        for bi, (ids, grp) in enumerate(zip(batch, b_grps)):
            L = len(ids) - 1
            gi = g_to_idx[grp]
            f = int(item_fold[gi])
            z0c = lg_b[bi, :L].float()
            z0c = z0c - z0c.mean(dim=-1, keepdim=True)
            zec = lg_e[bi, :L].float()
            zec = zec - zec.mean(dim=-1, keepdim=True)
            dzc = zec - z0c
            s_dz = dzc.double().sum(dim=0)
            s_z0 = z0c.double().sum(dim=0)
            sum_dz[f] += s_dz
            sum_z0[f] += s_z0
            sum_z0_sq[f] += float((z0c.double() ** 2).sum().item())
            sum_z0_dz[f] += float((z0c.double() * dzc.double()).sum().item())
            n_tok_f[f] += L
            if is_multichunk:
                art_sum_dz[gi] += s_dz.cpu().numpy()
                art_sum_z0[gi] += s_z0.cpu().numpy()
                art_tok[gi] += L
                c0 = int(art_cur1[gi])
                m_a = int(art_mid[gi])
                n0 = max(0, min(L, m_a - c0))
                if n0 > 0:
                    art_sum_dz_h[0][gi] += dzc[:n0].double().sum(dim=0).cpu().numpy()
                    art_sum_z0_h[0][gi] += z0c[:n0].double().sum(dim=0).cpu().numpy()
                    art_tok_h[0][gi] += n0
                if n0 < L:
                    art_sum_dz_h[1][gi] += dzc[n0:].double().sum(dim=0).cpu().numpy()
                    art_sum_z0_h[1][gi] += z0c[n0:].double().sum(dim=0).cpu().numpy()
                    art_tok_h[1][gi] += (L - n0)
                art_cur1[gi] += L
            del z0c, zec, dzc, s_dz, s_z0
        del lg_b, lg_e, inp, attn
    torch.cuda.empty_cache()

    v_bar = [(sum_dz[f] / max(1, n_tok_f[f])).float() for f in (0, 1)]
    alpha_f = []
    for f in (0, 1):
        num = sum_z0_dz[f] - float((v_bar[f].double() * sum_z0[f]).sum().item())
        alpha_f.append(float(num / max(1e-12, sum_z0_sq[f])))

    v_bar_all = ((sum_dz[0] + sum_dz[1]) / max(1, n_tok_f[0] + n_tok_f[1])).cpu().numpy().astype(np.float64)
    v_bar_sq_norm = float(np.sum(v_bar_all ** 2))
    v_bar_l2_norm = math.sqrt(v_bar_sq_norm)

    # Precompute exact per-article in-sample AND 2-half cross-fitted r_bar_p for multi-chunk articles
    art_r_bar = None
    art_r_bar_h = None
    if is_multichunk:
        v_np = [v_bar[0].double().cpu().numpy(), v_bar[1].double().cpu().numpy()]
        art_r_bar = np.zeros((n_items, V), dtype=np.float32)
        art_r_bar_h = [np.zeros((n_items, V), dtype=np.float32), np.zeros((n_items, V), dtype=np.float32)]
        for gi in range(n_items):
            tr_f = 1 - int(item_fold[gi])
            L_a = max(1, int(art_tok[gi]))
            art_r_bar[gi] = ((art_sum_dz[gi] / L_a) - v_np[tr_f] - alpha_f[tr_f] * (art_sum_z0[gi] / L_a)).astype(np.float32)
            for hf in (0, 1):
                Lh = max(1, int(art_tok_h[hf][gi]))
                art_r_bar_h[hf][gi] = ((art_sum_dz_h[hf][gi] / Lh) - v_np[tr_f] - alpha_f[tr_f] * (art_sum_z0_h[hf][gi] / Lh)).astype(np.float32)
        del art_sum_dz, art_sum_z0, art_sum_dz_h, art_sum_z0_h

    # Pass 2: score all 9 non-base counterfactuals (reuse cached base_nll_mat!)
    cf_nll = {c: np.zeros((n_items, len(T_GRID)), dtype=np.float64) for c in CF_NAMES}
    cf_nll["base"] = base_nll_mat.copy()
    e_tot = e_mean = e_temp = e_res = e_pmean = e_within = e_pmean_xf = e_within_xf = 0.0
    art_cur2 = np.zeros(n_items, dtype=np.int64) if is_multichunk else None

    for s in range(0, len(seqs), batch_size):
        batch = seqs[s : s + batch_size]
        b_grps = groups[s : s + batch_size]
        ml = max(len(x) for x in batch)
        inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
        attn = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
        for bi, ids in enumerate(batch):
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
            attn[bi, : len(ids)] = 1
        lg_b = model_base(input_ids=inp, attention_mask=attn, use_cache=False).logits
        lg_e = model_edit(input_ids=inp, attention_mask=attn, use_cache=False).logits
        for bi, (ids, grp) in enumerate(zip(batch, b_grps)):
            L = len(ids) - 1
            gi = g_to_idx[grp]
            tr_f = 1 - int(item_fold[gi])
            vb = v_bar[tr_f].unsqueeze(0)
            al = alpha_f[tr_f]
            tgt = inp[bi, 1 : L + 1]

            z0c = lg_b[bi, :L].float()
            z0c = z0c - z0c.mean(dim=-1, keepdim=True)
            zec = lg_e[bi, :L].float()
            zec = zec - zec.mean(dim=-1, keepdim=True)
            dzc = zec - z0c

            e_tot += float((dzc.double() ** 2).sum().item())
            e_mean += float((vb.double() ** 2).sum().item()) * L
            e_temp += float(((al * z0c).double() ** 2).sum().item())

            cf_nll["full_edit"][gi] += score_seq(zec, tgt)

            tmp = z0c * (1.0 + al)
            cf_nll["temp_only"][gi] += score_seq(tmp, tgt)
            tmp.add_(vb)
            cf_nll["temp_plus_mean_vocab"][gi] += score_seq(tmp, tgt)
            del tmp

            tmp = z0c + vb
            cf_nll["mean_vocab_only"][gi] += score_seq(tmp, tgt)
            del tmp

            dz_res = dzc - vb - al * z0c
            e_res += float((dz_res.double() ** 2).sum().item())
            tmp = z0c + dz_res
            cf_nll["residual_not_setwide_only"][gi] += score_seq(tmp, tgt)
            del tmp

            # Item 6: Split residual_not_setwide into per-passage/article mean r_bar_p vs within-passage remainder
            # (A) In-sample per-passage mean (known to bias credit from within_passage_remainder toward passage_mean_residual)
            if is_multichunk:
                rb = torch.from_numpy(art_r_bar[gi]).to(dev).unsqueeze(0)
            else:
                rb = dz_res.mean(dim=0, keepdim=True)
            dz_within = dz_res - rb
            e_pmean += float((rb.double() ** 2).sum().item()) * L
            e_within += float((dz_within.double() ** 2).sum().item())

            tmp = z0c + rb
            cf_nll["passage_mean_residual_only"][gi] += score_seq(tmp, tgt)
            del tmp

            tmp = z0c + dz_within
            cf_nll["within_passage_remainder_only"][gi] += score_seq(tmp, tgt)
            del tmp, rb, dz_within

            # (B) 2-fold cross-fitted per-passage mean (estimate rb on opposite half of passage/article positions!)
            if is_multichunk:
                c0 = int(art_cur2[gi])
                m_a = int(art_mid[gi])
                n0 = max(0, min(L, m_a - c0))
                art_cur2[gi] += L
                if n0 == L:
                    rb_xf = torch.from_numpy(art_r_bar_h[1][gi]).to(dev).unsqueeze(0).expand(L, -1)
                elif n0 == 0:
                    rb_xf = torch.from_numpy(art_r_bar_h[0][gi]).to(dev).unsqueeze(0).expand(L, -1)
                else:
                    rb_xf = torch.cat([
                        torch.from_numpy(art_r_bar_h[1][gi]).to(dev).unsqueeze(0).expand(n0, -1),
                        torch.from_numpy(art_r_bar_h[0][gi]).to(dev).unsqueeze(0).expand(L - n0, -1),
                    ], dim=0)
            else:
                mid = max(1, L // 2)
                if L >= 2:
                    rb_h0 = dz_res[:mid].mean(dim=0, keepdim=True)
                    rb_h1 = dz_res[mid:].mean(dim=0, keepdim=True)
                    rb_xf = torch.cat([rb_h1.expand(mid, -1), rb_h0.expand(L - mid, -1)], dim=0)
                    del rb_h0, rb_h1
                else:
                    rb_xf = torch.zeros_like(dz_res)
            dz_within_xf = dz_res - rb_xf
            e_pmean_xf += float((rb_xf.double() ** 2).sum().item())
            e_within_xf += float((dz_within_xf.double() ** 2).sum().item())

            tmp = z0c + rb_xf
            cf_nll["passage_mean_residual_xfit_only"][gi] += score_seq(tmp, tgt)
            del tmp

            tmp = z0c + dz_within_xf
            cf_nll["within_passage_remainder_xfit_only"][gi] += score_seq(tmp, tgt)
            del tmp, rb_xf, dz_within_xf, dz_res, z0c, zec, dzc
        del lg_b, lg_e, inp, attn
    torch.cuda.empty_cache()

    cf_fin = finalize_cf_arrays(cf_nll, base_tok_arr)
    return {
        "n_items": int(n_items),
        "n_tokens": int(base_tok_arr.sum()),
        "oof_alpha_temp_folds": [round(a, 6) for a in alpha_f],
        "v_bar_sq_norm": round(v_bar_sq_norm, 6),
        "v_bar_l2_norm": round(v_bar_l2_norm, 6),
        "v_bar_vec": v_bar_all,  # stripped before JSON save; used for cosines & top-30 tokens!
        "oof_energy_shares": {
            "mean_vocab_shift": round(e_mean / max(1e-20, e_tot), 6),
            "scalar_temp": round(e_temp / max(1e-20, e_tot), 6),
            "residual_not_setwide": round(e_res / max(1e-20, e_tot), 6),
            "passage_mean_residual_insample": round(e_pmean / max(1e-20, e_tot), 6),
            "within_passage_remainder_insample": round(e_within / max(1e-20, e_tot), 6),
            "within_share_of_residual_insample": round(e_within / max(1e-20, e_res), 6),
            "passage_mean_residual_xfit": round(e_pmean_xf / max(1e-20, e_tot), 6),
            "within_passage_remainder_xfit": round(e_within_xf / max(1e-20, e_tot), 6),
            "within_share_of_residual_xfit": round(e_within_xf / max(1e-20, e_res), 6),
        },
        "cf": cf_fin,
    }


def cosine_np(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-20 or nb < 1e-20:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def top_k_tokens(vec: np.ndarray, tok, k: int = 30):
    pos_idx = np.argsort(vec)[-k:][::-1]
    neg_idx = np.argsort(vec)[:k]
    return {
        "top_boosted": [{"token_id": int(i), "token": repr(tok.decode([int(i)])), "shift": round(float(vec[i]), 5)} for i in pos_idx],
        "top_suppressed": [{"token_id": int(i), "token": repr(tok.decode([int(i)])), "shift": round(float(vec[i]), 5)} for i in neg_idx],
    }


def paired_dual_ci(a_runs_5, b_runs_5, key_a, key_b, metric="cv2"):
    """Exact 5-seed paired t-CI (df=4) AND 10k item-level paired bootstrap 95% CI for
    `a[key_a] - b[key_b]` on raw_T1 or cv2."""
    sum_k = "item_cv2_sum" if metric == "cv2" else "item_raw_sum"
    scl_k = "cv2_nll" if metric == "cv2" else "nll_T1"
    toks = a_runs_5[0]["cf"][key_a]["item_tok"]
    a_vals = [r["cf"][key_a][scl_k] for r in a_runs_5]
    b_vals = [r["cf"][key_b][scl_k] for r in b_runs_5]
    seed_diffs = [av - bv for av, bv in zip(a_vals, b_vals)]
    a_sums = [r["cf"][key_a][sum_k] for r in a_runs_5]
    b_sums = [r["cf"][key_b][sum_k] for r in b_runs_5]
    return {
        "mean_a": round(float(np.mean(a_vals)), 6),
        "mean_b": round(float(np.mean(b_vals)), 6),
        "paired_seed_ci95": diag257.sample_stats(seed_diffs),
        "item_boot_ci95": diag257.item_bootstrap_nll(a_sums, b_sums, toks),
    }


def ordering_and_remainder_dual_ci(runs_5, c_hi, c_lo, c_direct, c_base="base", metric="cv2"):
    """Compute BOTH orderings (`c_direct - c_base` and `c_hi - c_lo`) AND their exact
    non-additive remainder `(c_hi - c_lo) - (c_direct - c_base)` with 5-seed + item-boot CIs!"""
    sum_k = "item_cv2_sum" if metric == "cv2" else "item_raw_sum"
    scl_k = "cv2_nll" if metric == "cv2" else "nll_T1"
    toks = runs_5[0]["cf"][c_base]["item_tok"]
    ord1 = paired_dual_ci(runs_5, runs_5, c_direct, c_base, metric=metric)
    ord2 = paired_dual_ci(runs_5, runs_5, c_hi, c_lo, metric=metric)
    rem_seed = [
        (r["cf"][c_hi][scl_k] - r["cf"][c_lo][scl_k]) - (r["cf"][c_direct][scl_k] - r["cf"][c_base][scl_k])
        for r in runs_5
    ]
    # Item-level non-additive remainder: (hi - lo) - (direct - base) = (hi + base) - (lo + direct)
    lhs_sums = [[h + b for h, b in zip(r["cf"][c_hi][sum_k], r["cf"][c_base][sum_k])] for r in runs_5]
    rhs_sums = [[l + d for l, d in zip(r["cf"][c_lo][sum_k], r["cf"][c_direct][sum_k])] for r in runs_5]
    return {
        "ordering1_direct_minus_base": ord1,
        "ordering2_full_minus_preceding": ord2,
        "non_additive_remainder": {
            "paired_seed_ci95": diag257.sample_stats(rem_seed),
            "item_boot_ci95": diag257.item_bootstrap_nll(lhs_sums, rhs_sums, toks),
        },
    }


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = ev.default_paths()
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(ev.MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    book_split = json.loads((ROOT / "held_gut_enlarged_book_split.json").read_text())
    seen_idx = book_split["seen_indices"]
    unseen_idx = book_split["unseen_indices"]

    d_t = dict(np.load(paths["targets_npz"], allow_pickle=True))
    d_c = dict(np.load(EXP258_DIR / "targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
    fit_idx, _ = rec.select_stratified_indices(d_t["tr_domains"], n_fit=1200, seed=2026)
    raw_sets, sets_audit = ex.build_enlarged_eval_sets(tok, paths, d_t, d_c, fit_idx)

    enl_seqs = raw_sets["held_gut_enlarged"][0]
    splits = {
        "held_gut_seen_books": ([enl_seqs[i] for i in seen_idx], list(range(len(seen_idx)))),
        "held_gut_unseen_books": ([enl_seqs[i] for i in unseen_idx], list(range(len(unseen_idx)))),
        "held_myth_unseen_books": raw_sets["held_myth_unseen_books"],
        "wikitext2": raw_sets["wikitext2"],
        "dev_code": raw_sets["dev_code"],
        "held_gut_enlarged": raw_sets["held_gut_enlarged"],
    }

    model_base = AutoModelForCausalLM.from_pretrained(ev.MODEL_ID, dtype=torch.float32, attn_implementation="sdpa").to(dev)
    model_base.eval()
    model_edit = AutoModelForCausalLM.from_pretrained(ev.MODEL_ID, dtype=torch.float32, attn_implementation="sdpa").to(dev)
    model_edit.eval()
    score_seq = make_tgrid_scorer(dev)

    # 1. Cache exact base NLL grids ONCE for all 6 splits
    print("[BASE] Computing cached FP32 base NLL grids...", flush=True)
    base_cache = {}
    base_summary = {}
    for sn in SPLIT_NAMES:
        sq, gr = splits[sn]
        if sn == "held_gut_enlarged":
            # Reassemble exact enlarged grid from seen + unseen? Wait: fold parity (i % 2) depends on item order!
            # Compute enlarged directly or index cleanly in original order!
            b_nll = np.zeros((len(enl_seqs), len(T_GRID)), dtype=np.float64)
            b_tok = np.zeros(len(enl_seqs), dtype=np.int64)
            s_nll, s_tok = base_cache["held_gut_seen_books"]
            u_nll, u_tok = base_cache["held_gut_unseen_books"]
            for loc_i, orig_i in enumerate(seen_idx):
                b_nll[orig_i] = s_nll[loc_i]; b_tok[orig_i] = s_tok[loc_i]
            for loc_i, orig_i in enumerate(unseen_idx):
                b_nll[orig_i] = u_nll[loc_i]; b_tok[orig_i] = u_tok[loc_i]
            base_cache[sn] = (b_nll, b_tok)
        else:
            base_cache[sn] = eval_base_once(model_base, sq, gr, score_seq, pad_id, dev, batch_size=4)
        fin = finalize_cf_arrays({"base": base_cache[sn][0]}, base_cache[sn][1])["base"]
        base_summary[sn] = {k: v for k, v in fin.items() if not k.startswith("item_")}
        print(f"  [BASE:{sn:23s}] T1={fin['nll_T1']:.6f} cv2={fin['cv2_nll']:.6f} T={fin['cv2_T']} tok={int(base_cache[sn][1].sum())}", flush=True)

    # 2. Attach Exp 257 LoRA wrappers ONCE (`rec.LoRALinearWrap` uses `.active`)
    wrappers = []
    for li in rec.ACTIVE_LAYERS:
        layer = model_edit.model.layers[li]
        for mod_name, parent, attr in (("o_proj", layer.self_attn, "o_proj"), ("down_proj", layer.mlp, "down_proj")):
            w = rec.LoRALinearWrap(getattr(parent, attr), r=24, alpha=24.0)
            setattr(parent, attr, w)
            wrappers.append((f"L{li}.{mod_name}", li, parent, attr, w))

    # Store per-(arm, cond, split) list of 5 seed dicts
    runs = {arm: {cn: {sn: [] for sn in SPLIT_NAMES} for cn in CONDS} for arm in ARMS}
    vbar_cosines = {arm: {cn: [] for cn in CONDS} for arm in ARMS}
    vbar_5seed_sum = {arm: {cn: {sn: None for sn in SPLIT_NAMES} for cn in CONDS} for arm in ARMS}
    vbar_s101 = {arm: {cn: {} for cn in CONDS} for arm in ARMS}

    try:
        for arm in ARMS:
            for sd in SEEDS:
                ap = ADAPTER_DIR / f"{arm}_s{sd}.pt"
                assert ap.exists(), f"Missing adapter {ap}!"
                state = torch.load(ap, map_location="cpu", weights_only=True)
                with torch.no_grad():
                    for tag, li, _, _, w in wrappers:
                        st = state[tag]
                        w.lora_A.copy_(st["lora_A"].to(dev))
                        w.lora_B.copy_(st["lora_B"].to(dev))
                        w.scale = float(st["scale"])
                for cn in CONDS:
                    for tag, li, _, _, w in wrappers:
                        w.active = True if cn == "a_all_on" else bool(li <= 14)

                    t_st = time.time()
                    v_by_s = {}
                    for sn in SPLIT_NAMES:
                        sq, gr = splits[sn]
                        b_nll, b_tok = base_cache[sn]
                        res = decomp_single_split(model_base, model_edit, sq, gr, b_nll, b_tok, score_seq, pad_id, dev, batch_size=2)
                        v_vec = res.pop("v_bar_vec")
                        v_by_s[sn] = v_vec
                        vbar_5seed_sum[arm][cn][sn] = v_vec.copy() if vbar_5seed_sum[arm][cn][sn] is None else (vbar_5seed_sum[arm][cn][sn] + v_vec)
                        if sd == 101 and sn in ("held_gut_enlarged", "wikitext2", "dev_code", "held_myth_unseen_books"):
                            vbar_s101[arm][cn][sn] = top_k_tokens(v_vec, tok, k=30)
                        runs[arm][cn][sn].append({"seed": sd, **res})

                    # Cross-set v_bar cosines ("accent" test — Addition 1)
                    vg = v_by_s["held_gut_enlarged"]
                    cos_row = {
                        "seed": sd,
                        "gut_enlarged_vs_wikitext2": round(cosine_np(vg, v_by_s["wikitext2"]), 6),
                        "gut_enlarged_vs_dev_code": round(cosine_np(vg, v_by_s["dev_code"]), 6),
                        "gut_enlarged_vs_seen_books": round(cosine_np(vg, v_by_s["held_gut_seen_books"]), 6),
                        "gut_enlarged_vs_unseen_books": round(cosine_np(vg, v_by_s["held_gut_unseen_books"]), 6),
                        "gut_enlarged_vs_myth_unseen": round(cosine_np(vg, v_by_s["held_myth_unseen_books"]), 6),
                        "seen_books_vs_unseen_books": round(cosine_np(v_by_s["held_gut_seen_books"], v_by_s["held_gut_unseen_books"]), 6),
                        "wikitext2_vs_dev_code": round(cosine_np(v_by_s["wikitext2"], v_by_s["dev_code"]), 6),
                    }
                    vbar_cosines[arm][cn].append(cos_row)
                    g_u = runs[arm][cn]["held_gut_unseen_books"][-1]["cf"]
                    w_r = runs[arm][cn]["wikitext2"][-1]["cf"]
                    print(
                        f"[5SEED {arm:21s} {cn:13s} s={sd}] ({time.time()-t_st:.1f}s) "
                        f"cos(gut,wt2)={cos_row['gut_enlarged_vs_wikitext2']:.3f} cos(gut,code)={cos_row['gut_enlarged_vs_dev_code']:.3f} | "
                        f"unseen_gut(full={g_u['full_edit']['cv2_nll']-g_u['base']['cv2_nll']:+.5f}, "
                        f"mean={g_u['mean_vocab_only']['cv2_nll']-g_u['base']['cv2_nll']:+.5f}, "
                        f"pmean={g_u['passage_mean_residual_only']['cv2_nll']-g_u['base']['cv2_nll']:+.5f}, "
                        f"within={g_u['within_passage_remainder_only']['cv2_nll']-g_u['base']['cv2_nll']:+.5f}) | "
                        f"wt2(res={w_r['residual_not_setwide_only']['cv2_nll']-w_r['base']['cv2_nll']:+.5f}, "
                        f"within={w_r['within_passage_remainder_only']['cv2_nll']-w_r['base']['cv2_nll']:+.5f})",
                        flush=True,
                    )
    finally:
        for _, _, parent, attr, w in wrappers:
            setattr(parent, attr, w.base)
        del wrappers
        gc.collect()
        torch.cuda.empty_cache()

    # 3. Aggregate 5-seed summaries, dual CIs, both orderings + remainders, true-shuf differences, L15..20 amounts, & accent tokens
    summary_by_arm_cond = {}
    for arm in ARMS:
        summary_by_arm_cond[arm] = {}
        for cn in CONDS:
            by_sp = {}
            for sn in SPLIT_NAMES:
                rs = runs[arm][cn][sn]
                cf_vs_base = {}
                for cname in CF_NAMES:
                    if cname == "base":
                        cf_vs_base[cname] = base_summary[sn]
                    else:
                        cf_vs_base[cname] = {
                            "raw_T1": paired_dual_ci(rs, rs, cname, "base", metric="raw"),
                            "temp_scaled_cv2": paired_dual_ci(rs, rs, cname, "base", metric="cv2"),
                        }
                by_sp[sn] = {
                    "v_bar_sq_norm": diag257.sample_stats([r["v_bar_sq_norm"] for r in rs]),
                    "v_bar_l2_norm": diag257.sample_stats([r["v_bar_l2_norm"] for r in rs]),
                    "oof_energy_shares": {
                        ek: diag257.sample_stats([r["oof_energy_shares"][ek] for r in rs])
                        for ek in rs[0]["oof_energy_shares"]
                    },
                    "counterfactuals_vs_base": cf_vs_base,
                    "setwide_vs_residual_orderings": {
                        "raw_T1": ordering_and_remainder_dual_ci(rs, "full_edit", "temp_plus_mean_vocab", "residual_not_setwide_only", "base", metric="raw"),
                        "temp_scaled_cv2": ordering_and_remainder_dual_ci(rs, "full_edit", "temp_plus_mean_vocab", "residual_not_setwide_only", "base", metric="cv2"),
                    },
                    "pmean_vs_within_passage_orderings_insample": {
                        "raw_T1": ordering_and_remainder_dual_ci(rs, "residual_not_setwide_only", "passage_mean_residual_only", "within_passage_remainder_only", "base", metric="raw"),
                        "temp_scaled_cv2": ordering_and_remainder_dual_ci(rs, "residual_not_setwide_only", "passage_mean_residual_only", "within_passage_remainder_only", "base", metric="cv2"),
                    },
                    "pmean_vs_within_passage_orderings_xfit": {
                        "raw_T1": ordering_and_remainder_dual_ci(rs, "residual_not_setwide_only", "passage_mean_residual_xfit_only", "within_passage_remainder_xfit_only", "base", metric="raw"),
                        "temp_scaled_cv2": ordering_and_remainder_dual_ci(rs, "residual_not_setwide_only", "passage_mean_residual_xfit_only", "within_passage_remainder_xfit_only", "base", metric="cv2"),
                    },
                }

            cos_rows = vbar_cosines[arm][cn]
            cos_keys = [k for k in cos_rows[0] if k != "seed"]
            cos_summary = {ck: diag257.sample_stats([cr[ck] for cr in cos_rows]) for ck in cos_keys}
            top30_mean = {
                sn: top_k_tokens(vbar_5seed_sum[arm][cn][sn] / float(len(SEEDS)), tok, k=30)
                for sn in ("held_gut_enlarged", "wikitext2", "dev_code", "held_myth_unseen_books")
            }
            summary_by_arm_cond[arm][cn] = {
                "by_split": by_sp,
                "accent_test_v_bar_cosines": {"summary_5seed": cos_summary, "per_seed": cos_rows},
                "accent_test_top30_tokens_5seed_mean": top30_mean,
                "accent_test_top30_tokens_s101": vbar_s101[arm][cn],
            }

    # 4. Paired arm contrasts: true - shuf AND true - kl_only (strictly as differences with dual CIs!)
    arm_contrasts = {}
    for cname_c, arm_a, arm_b in (
        ("true_minus_shuf", "true_stratified_r3", "shuffle_within_domain"),
        ("true_minus_kl_only", "true_stratified_r3", "kl_only"),
    ):
        arm_contrasts[cname_c] = {}
        for cn in CONDS:
            arm_contrasts[cname_c][cn] = {}
            for sn in SPLIT_NAMES:
                ra = runs[arm_a][cn][sn]
                rb = runs[arm_b][cn][sn]
                comp = {}
                for cfn in CF_NAMES:
                    if cfn == "base":
                        continue
                    comp[cfn] = {
                        "raw_T1": paired_dual_ci(ra, rb, cfn, cfn, metric="raw"),
                        "temp_scaled_cv2": paired_dual_ci(ra, rb, cfn, cfn, metric="cv2"),
                    }
                # Also ordering 2 difference: (full - temp_plus_mean)_true - (full - temp_plus_mean)_shuf
                ord2_cv2_diffs = [
                    (a["cf"]["full_edit"]["cv2_nll"] - a["cf"]["temp_plus_mean_vocab"]["cv2_nll"])
                    - (b["cf"]["full_edit"]["cv2_nll"] - b["cf"]["temp_plus_mean_vocab"]["cv2_nll"])
                    for a, b in zip(ra, rb)
                ]
                arm_contrasts[cname_c][cn][sn] = {
                    "by_counterfactual_diff": comp,
                    "ordering2_full_minus_temp_mean_cv2_paired_seed": diag257.sample_stats(ord2_cv2_diffs),
                    "v_bar_sq_norm_diff": diag257.sample_stats([a["v_bar_sq_norm"] - b["v_bar_sq_norm"] for a, b in zip(ra, rb)]),
                    "mean_vocab_energy_share_diff": diag257.sample_stats([a["oof_energy_shares"]["mean_vocab_shift"] - b["oof_energy_shares"]["mean_vocab_shift"] for a, b in zip(ra, rb)]),
                }

    # 5. L15..20 cancellation amount & share check (`a_all_on - b_zero_L15_20` and `b - a`) per arm
    l15_20_effect = {}
    for arm in ARMS:
        l15_20_effect[arm] = {}
        for sn in SPLIT_NAMES:
            ra = runs[arm]["a_all_on"][sn]
            rb = runs[arm]["b_zero_L15_20"][sn]
            l15_20_effect[arm][sn] = {
                "v_bar_sq_norm_cond_b": diag257.sample_stats([r["v_bar_sq_norm"] for r in rb]),
                "v_bar_sq_norm_cond_a": diag257.sample_stats([r["v_bar_sq_norm"] for r in ra]),
                "v_bar_sq_norm_a_minus_b": diag257.sample_stats([a["v_bar_sq_norm"] - b["v_bar_sq_norm"] for a, b in zip(ra, rb)]),
                "v_bar_l2_norm_a_minus_b": diag257.sample_stats([a["v_bar_l2_norm"] - b["v_bar_l2_norm"] for a, b in zip(ra, rb)]),
                "mean_vocab_share_a_minus_b": diag257.sample_stats([a["oof_energy_shares"]["mean_vocab_shift"] - b["oof_energy_shares"]["mean_vocab_shift"] for a, b in zip(ra, rb)]),
                "mean_vocab_only_a_minus_b_raw": paired_dual_ci(ra, rb, "mean_vocab_only", "mean_vocab_only", metric="raw"),
                "mean_vocab_only_a_minus_b_cv2": paired_dual_ci(ra, rb, "mean_vocab_only", "mean_vocab_only", metric="cv2"),
                "residual_not_setwide_a_minus_b_cv2": paired_dual_ci(ra, rb, "residual_not_setwide_only", "residual_not_setwide_only", metric="cv2"),
                "passage_mean_residual_insample_a_minus_b_cv2": paired_dual_ci(ra, rb, "passage_mean_residual_only", "passage_mean_residual_only", metric="cv2"),
                "within_passage_remainder_insample_a_minus_b_cv2": paired_dual_ci(ra, rb, "within_passage_remainder_only", "within_passage_remainder_only", metric="cv2"),
                "passage_mean_residual_xfit_a_minus_b_cv2": paired_dual_ci(ra, rb, "passage_mean_residual_xfit_only", "passage_mean_residual_xfit_only", metric="cv2"),
                "within_passage_remainder_xfit_a_minus_b_cv2": paired_dual_ci(ra, rb, "within_passage_remainder_xfit_only", "within_passage_remainder_xfit_only", metric="cv2"),
                "full_edit_b_minus_a_cv2": paired_dual_ci(rb, ra, "full_edit", "full_edit", metric="cv2"),
            }

    # Per-seed compact table (strip heavy item arrays before writing JSON)
    per_seed_compact = {}
    for arm in ARMS:
        per_seed_compact[arm] = {}
        for cn in CONDS:
            per_seed_compact[arm][cn] = {}
            for sn in SPLIT_NAMES:
                per_seed_compact[arm][cn][sn] = [
                    {
                        "seed": r["seed"],
                        "v_bar_sq_norm": r["v_bar_sq_norm"],
                        "v_bar_l2_norm": r["v_bar_l2_norm"],
                        "oof_alpha_temp_folds": r["oof_alpha_temp_folds"],
                        "oof_energy_shares": r["oof_energy_shares"],
                        "cf_scalars": {
                            cfn: {k: v for k, v in r["cf"][cfn].items() if not k.startswith("item_")}
                            for cfn in CF_NAMES
                        },
                    }
                    for r in runs[arm][cn][sn]
                ]

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "component_definition_note": (
            "`residual_not_setwide_only` is defined strictly as the logit shift not explained by a "
            "set-wide vocabulary offset or a scalar temperature change. It is split further into "
            "per-passage/article mean (`passage_mean_residual_*`) vs within-passage remainder "
            "(`within_passage_remainder_*`), reported in TWO variants side by side: "
            "(1) in-sample (`rb = dz_res.mean(dim=0)` on the same tokens it is scored on; in-sample "
            "estimation biases credit from `within_passage_remainder` toward `passage_mean_residual`), and "
            "(2) 2-fold cross-fitted (`_xfit_only`: `rb` estimated on the first half of each passage/article's "
            "token positions and scored on the second half, and vice versa). Only the within-passage "
            "remainder supports a claim about context use."
        ),
        "book_level_overlap_audit": {k: v for k, v in book_split.items() if not k.endswith("_indices")},
        "eval_sets_audit": sets_audit,
        "base": base_summary,
        "summary_by_arm_and_condition": summary_by_arm_cond,
        "paired_arm_contrasts_differences_only": arm_contrasts,
        "l15_20_cancellation_amount_and_share": l15_20_effect,
        "per_seed_records": per_seed_compact,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = OUT_DIR / "exploratory_exp257_logit_decomp_5seed_report.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Wrote {out_p} ({out_p.stat().st_size / 1e6:.2f} MB) in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
