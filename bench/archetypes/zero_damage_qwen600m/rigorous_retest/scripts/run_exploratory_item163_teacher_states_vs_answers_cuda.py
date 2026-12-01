#!/usr/bin/env python3
"""
Exploratory Item 163 (Referee Note 2026-12-01 14:00 PT Point 2 — Readout Only, ZERO Model Training):
  "Do the teacher's states know more than its answers?"

Setup (pre-committed BEFORE running; queued on partb1 strictly AFTER Step 4 Item 162b):
  - Model: base `google/gemma-4-31B` (`bf16`, `model.eval()`, `torch.no_grad()`, ZERO training).
  - Layers captured in one forward pass per prompt:
      * Primary band: `L29..L33` (`[29, 30, 31, 32, 33]`, Item 150b comparison plateau).
      * Control band: `L10..L14` (`[10, 11, 12, 13, 14]`).
  - Data: strict 3-story-disjoint ARN split (`268` fit items = `536` prompts in both AB/BA orders;
    `596` test items = `1,192` prompts in both AB/BA orders; `split_sha256 = 1af9f98a...`).
  - Prompt conditions:
      * `zero_shot` (`k=0`): exact ARN prompt (`SBC.R2_PROMPT_TEMPLATE` == `I156._make_prompt_with_spans`).
      * `k4` (exact Section E `seed=159001` 4-example prefix on all 596 test items and all disjoint fit items;
        for the small set of fit items overlapping the 4 seed-159001 examples, disjoint same-partition fit
        examples from `I162._select_fit_k4_examples_for_item` are substituted with zero proverb/story overlap).
  - Feature per prompt and layer: `mean(h_L[optA_tokens]) - mean(h_L[optB_tokens])` (`float32`),
    strictly inside Option A's block and Option B's block (hard-asserted disjoint & never touching tail/final token).
  - Probe: PCA to 64 dimensions fitted STRICTLY on fit prompts only (and strictly inside each CV train fold
    during CV), followed by L2-regularized (Ridge) logistic regression with penalty chosen by 5-fold CV grouped
    by item inside the 268 fit items (both AB & BA orders of every item in the same fold). Label: `y = 1` if A
    is the analogy (`AB`), `y = 0` if B is the analogy (`BA`).
  - Primary band predictor: mean of the 5 per-layer Ridge logistic probe decision margins across `L29..L33`
    (with every individual layer `L29..L33`, every control layer `L10..L14`, the `L10..L14` band mean, and the
    fit-CV-selected single layer in `L29..L33` also reported).
  - Controls:
      (1) Same probe with labels permuted inside the fit set (`permuted_fit_labels`; item-level flip sanity check beside).
      (2) Same probe at `L10..L14`.
  - Reporting: on test prompts per partition (`total`, `far_vs_near`, `near_vs_far`, `far_vs_far`, `near_vs_near`),
    probe per-prompt accuracy (and order-averaged accuracy) for `zero_shot` and `k4`, beside the teacher's own
    per-prompt accuracy on the exact same prompts; for `zero_shot`, split by `k=0` content-answered vs
    position-answered items; 10k paired item-bootstrap 95% CIs for `probe - teacher` and `probe - permuted`.

Locked Reading (fixed BEFORE running, on test `far_vs_far`, primary `zero_shot` `L29..L33` band probe):
  - "the states know more than the answers" ONLY IF `zero_shot` probe beats BOTH the teacher's own `zero_shot`
    per-prompt accuracy AND the permuted-label probe, with both 95% CIs strictly > 0.
  - "not shown; the probe was fitted on 536 prompts" if the 95% CI for `probe - teacher` includes 0.
  - Otherwise: report the numbers without a label (`locked_reading = None`).
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import minimize
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import extract_partb_108_109_110_111_113b_cuda as PB
import run_exploratory_item142_stage0_arn_all4_cuda as S0
import run_exploratory_item142_stageBC_cuda as SBC
import run_exploratory_item156_working_out_relay_cuda as I156
import run_exploratory_item159_fewshot_base_models_cuda as I159
import run_exploratory_item162_copy_base_teacher_answers_cuda as I162

TEACHER_HF_ID = "google/gemma-4-31B"
PRIMARY_BAND = [29, 30, 31, 32, 33]
CTRL_BAND = [10, 11, 12, 13, 14]
ALL_LAYERS = CTRL_BAND + PRIMARY_BAND
PCA_DIM = 64
LAM_GRID = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
PARTITIONS = ("total", "far_vs_near", "near_vs_far", "far_vs_far", "near_vs_near")


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _det_seed(tag: str) -> int:
    return int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16) % (2**31 - 1)


def _make_prompt_with_optAB_spans(anchor: str, cand_a: str, cand_b: str) -> tuple[str, int, int, int, int]:
    prefix = (
        "Read the reference passage and the two candidate passages below. "
        "Which candidate shares the same underlying structure or pattern as the reference passage, "
        "Option A or Option B?\n\n"
        f"Reference: {anchor}\n\n"
    )
    opt_a = f"Option A: {cand_a}"
    sep = "\n\n"
    opt_b = f"Option B: {cand_b}"
    tail = "\n\nAnswer: Option"
    a0 = len(prefix)
    a1 = a0 + len(opt_a)
    b0 = a1 + len(sep)
    b1 = b0 + len(opt_b)
    full = prefix + opt_a + sep + opt_b + tail
    # Exact parity assertion against I156 & SBC templates
    p156, cs156, ce156 = I156._make_prompt_with_spans(anchor, cand_a, cand_b)
    assert full == p156 and a0 == cs156 and b1 == ce156, "Prompt/span mismatch vs I156!"
    assert full == SBC.R2_PROMPT_TEMPLATE.format(anchor=anchor, cand_a=cand_a, cand_b=cand_b), "Prompt mismatch vs SBC!"
    return full, a0, a1, b0, b1


def _tokenize_with_optAB_positions(tok, full_text: str, a0: int, a1: int, b0: int, b1: int) -> tuple[list[int], list[int], list[int]]:
    native_bos, bos_id, _, _, _ = PB._detect_native_bos_85(tok)
    enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
    ids = [int(x) for x in enc["input_ids"]]
    offs = list(enc["offset_mapping"])
    t_shift = 0
    if native_bos and bos_id is not None:
        ids = [int(bos_id)] + ids
        t_shift = 1

    tail_first_tok = len(ids) - 1
    pos_a, pos_b = [], []
    for ti, (cs, ce) in enumerate(offs):
        if cs >= b1:
            tail_first_tok = min(tail_first_tok, ti + t_shift)
        elif ce > a0 and ce <= a1:
            pos_a.append(ti + t_shift)
        elif ce > b0 and ce <= b1:
            pos_b.append(ti + t_shift)

    assert len(pos_a) >= 2 and len(pos_b) >= 2, f"Too few optA/optB tokens: {len(pos_a)}, {len(pos_b)}"
    assert max(pos_a) < min(pos_b), f"Option A/B overlap: maxA={max(pos_a)} >= minB={min(pos_b)}"
    assert max(pos_b) < tail_first_tok and max(pos_b) < len(ids) - 1, "IRON RULE VIOLATION: tail/final token touched!"
    return ids, pos_a, pos_b


def _fit_pca_transform(X_tr: np.ndarray, X_te: np.ndarray, k: int = PCA_DIM) -> tuple[np.ndarray, np.ndarray]:
    """Fit centered PCA strictly on X_tr and project both X_tr and X_te to min(k, N_tr-1, D) dimensions."""
    mu = X_tr.mean(axis=0, keepdims=True)
    Xc = (X_tr - mu).astype(np.float64)
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    kk = min(int(k), vt.shape[0])
    V = vt[:kk].T  # [D, kk]
    Z_tr = (Xc @ V).astype(np.float64)
    Z_te = ((X_te - mu).astype(np.float64) @ V).astype(np.float64)
    return Z_tr, Z_te


def _fit_ridge_logreg(Z: np.ndarray, y01: np.ndarray, lam: float) -> tuple[np.ndarray, float]:
    """Exact L2-regularized logistic regression via L-BFGS-B (minimizes mean log-loss + 0.5*lam*||w||^2)."""
    n, d = Z.shape
    ys = np.where(y01 > 0.5, 1.0, -1.0)

    def _obj_grad(params: np.ndarray):
        w = params[:d]
        b = params[d]
        z = ys * (Z @ w + b)
        # Numerically stable softplus(-z)
        loss_vec = np.logaddexp(0.0, -z)
        loss = float(loss_vec.mean()) + 0.5 * float(lam) * float(np.dot(w, w))
        sig_neg = 1.0 / (1.0 + np.exp(np.clip(z, -40.0, 40.0)))
        coeff = -(ys * sig_neg) / float(n)
        gw = Z.T @ coeff + float(lam) * w
        gb = float(coeff.sum())
        return loss, np.concatenate([gw, [gb]])

    res = minimize(_obj_grad, np.zeros(d + 1, dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 300, "ftol": 1e-12})
    return res.x[:d], float(res.x[d])


def _fit_cv_probe_and_predict(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_test: np.ndarray,
    n_fit_items: int,
    cv_seed: int,
) -> dict:
    """5-fold item-grouped CV inside fit set (both AB & BA of item i in same fold; PCA-64 fitted inside train fold only).
    Refits PCA-64 + Ridge logistic at best CV penalty on full fit set and returns test decision margins & CV stats."""
    assert len(X_fit) == 2 * n_fit_items and len(y_fit) == 2 * n_fit_items
    rng = np.random.default_rng(cv_seed)
    item_perm = rng.permutation(n_fit_items)
    item_fold = np.empty(n_fit_items, dtype=np.int32)
    for rank, ii in enumerate(item_perm):
        item_fold[ii] = rank % 5
    prompt_fold = np.repeat(item_fold, 2)  # AB & BA strictly in same fold

    # Precompute fold PCA-64 projections strictly from each fold's training prompts
    fold_data = []
    for fd in range(5):
        va_m = (prompt_fold == fd)
        tr_m = ~va_m
        Z_tr, Z_va = _fit_pca_transform(X_fit[tr_m], X_fit[va_m], k=PCA_DIM)
        fold_data.append((Z_tr, y_fit[tr_m], Z_va, y_fit[va_m], va_m))

    best_lam, best_acc, best_nll = LAM_GRID[0], -1.0, 1e9
    cv_curve = {}
    for lam in LAM_GRID:
        oof_m = np.empty(len(y_fit), dtype=np.float64)
        for Z_tr, y_tr, Z_va, _, va_m in fold_data:
            w, b = _fit_ridge_logreg(Z_tr, y_tr, lam=float(lam))
            oof_m[va_m] = Z_va @ w + b
        acc = float(((oof_m > 0.0) == (y_fit > 0.5)).mean())
        ys = np.where(y_fit > 0.5, 1.0, -1.0)
        nll = float(np.logaddexp(0.0, -ys * oof_m).mean())
        cv_curve[str(lam)] = {"acc": round(acc, 5), "nll": round(nll, 5)}
        if (acc > best_acc + 1e-12) or (abs(acc - best_acc) <= 1e-12 and nll < best_nll):
            best_acc, best_nll, best_lam = acc, nll, float(lam)

    Z_fit_full, Z_test_full = _fit_pca_transform(X_fit, X_test, k=PCA_DIM)
    w_full, b_full = _fit_ridge_logreg(Z_fit_full, y_fit, lam=best_lam)
    test_margins = (Z_test_full @ w_full + b_full).astype(np.float64)
    return {
        "best_lam": best_lam,
        "cv5_oof_acc": round(best_acc, 5),
        "cv5_oof_nll": round(best_nll, 5),
        "test_margins": test_margins,
    }


def _eval_prompt_margins(margins_ab_ba: np.ndarray, test_cats: np.ndarray, teacher_diff_ab: np.ndarray, teacher_diff_ba: np.ndarray, perm_margins_ab_ba: np.ndarray | None, tag: str, k0_cd_mask: np.ndarray | None = None) -> dict:
    """Evaluate prompt-level probe margins (`len = 2*N_test`, AB at `0::2`, BA at `1::2`) against true labels
    (`y_AB = 1`, `y_BA = 0`), teacher's own per-prompt answers, and optional permuted-label control."""
    m_ab = margins_ab_ba[0::2]
    m_ba = margins_ab_ba[1::2]
    # Per-prompt hits for probe (item-level average over AB & BA prompts, exact for paired item bootstrap!)
    p_hit_ab = (m_ab > 0.0).astype(np.float64)
    p_hit_ba = (m_ba <= 0.0).astype(np.float64)  # label is 0 for BA
    p_pph = 0.5 * (p_hit_ab + p_hit_ba)
    p_oah = (0.5 * (m_ab - m_ba) > 0.0).astype(np.float64)

    # Teacher's own per-prompt hits (`diff_ab > 0` for AB, `diff_ba < 0` for BA, matching Section E.1 exactly!)
    t_hit_ab = (teacher_diff_ab > 0.0).astype(np.float64)
    t_hit_ba = (teacher_diff_ba < 0.0).astype(np.float64)
    t_pph = 0.5 * (t_hit_ab + t_hit_ba)
    t_oah = (0.5 * (teacher_diff_ab - teacher_diff_ba) > 0.0).astype(np.float64)

    q_pph = None
    if perm_margins_ab_ba is not None:
        q_ab = (perm_margins_ab_ba[0::2] > 0.0).astype(np.float64)
        q_ba = (perm_margins_ab_ba[1::2] <= 0.0).astype(np.float64)
        q_pph = 0.5 * (q_ab + q_ba)

    def _one(mask: np.ndarray, subtag: str) -> dict:
        n_it = int(mask.sum())
        if n_it == 0:
            return {"n_items": 0}
        rec = {
            "n_items": n_it,
            "n_prompts": 2 * n_it,
            "probe_per_prompt_acc": round(float(p_pph[mask].mean()), 5),
            "probe_order_avg_acc": round(float(p_oah[mask].mean()), 5),
            "teacher_per_prompt_acc": round(float(t_pph[mask].mean()), 5),
            "teacher_order_avg_acc": round(float(t_oah[mask].mean()), 5),
            "probe_minus_teacher_per_prompt_ci95": S0._paired_boot_diff_ci(
                p_pph[mask], t_pph[mask], _det_seed(f"163|{tag}|{subtag}|vs_t")
            ),
            "probe_minus_teacher_order_avg_ci95": S0._paired_boot_diff_ci(
                p_oah[mask], t_oah[mask], _det_seed(f"163|{tag}|{subtag}|vs_to")
            ),
        }
        if q_pph is not None:
            rec["permuted_probe_per_prompt_acc"] = round(float(q_pph[mask].mean()), 5)
            rec["probe_minus_permuted_per_prompt_ci95"] = S0._paired_boot_diff_ci(
                p_pph[mask], q_pph[mask], _det_seed(f"163|{tag}|{subtag}|vs_p")
            )
        return rec

    out = {"by_partition": {}}
    for p in PARTITIONS:
        m = np.ones(len(test_cats), dtype=bool) if p == "total" else (test_cats == p)
        rec_p = _one(m, p)
        if k0_cd_mask is not None:
            rec_p["split_k0_content_answered"] = _one(m & k0_cd_mask, f"{p}|cd")
            rec_p["split_k0_position_answered"] = _one(m & (~k0_cd_mask), f"{p}|pos")
        out["by_partition"][p] = rec_p
    return out


def classify_item163_reading(fvf_eval: dict) -> str | None:
    """Locked Reading (Referee Note 2026-12-01 14:00 PT Point 2, fixed BEFORE running)."""
    vs_t = fvf_eval["probe_minus_teacher_per_prompt_ci95"]
    vs_p = fvf_eval["probe_minus_permuted_per_prompt_ci95"]
    lo_t, hi_t = float(vs_t["ci95"][0]), float(vs_t["ci95"][1])
    lo_p = float(vs_p["ci95"][0])
    if (lo_t > 0.0) and (lo_p > 0.0):
        return "the states know more than the answers"
    if (lo_t <= 0.0) and (hi_t >= 0.0):
        return "not shown; the probe was fitted on 536 prompts"
    return None


@torch.no_grad()
def _capture_optAB_diff_features_and_logits(
    model,
    layers,
    tok_A: int,
    tok_B: int,
    prompts: list[tuple[list[int], list[int], list[int]]],
    needed_layers: list[int],
    dev,
) -> tuple[dict[int, np.ndarray], np.ndarray]:
    """Run exact B=1 bf16 forward passes returning `{L: [N_prompts, d_model] float32}` of `mean(optA) - mean(optB)`
    plus A-minus-B logit diffs at final position."""
    model.eval()
    uniq_l = sorted(set(needed_layers))
    d_model = int(PB._find_decoder_layers_and_embed(model)[1].weight.shape[1])
    feats = {li: np.empty((len(prompts), d_model), dtype=np.float32) for li in uniq_l}
    diffs = np.empty(len(prompts), dtype=np.float64)
    cap = {}
    hooks = [
        layers[li].register_forward_hook(
            lambda _m, _i, o, idx=li: cap.__setitem__(idx, (o[0] if isinstance(o, tuple) else o).detach())
        )
        for li in uniq_l
    ]
    try:
        for pi, (ids, pos_a, pos_b) in enumerate(prompts):
            cap.clear()
            inp = torch.tensor([ids], dtype=torch.long, device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(input_ids=inp, use_cache=False).logits[0, -1].float()
            diffs[pi] = float(lg[tok_A].item() - lg[tok_B].item())
            pa_t = torch.tensor(pos_a, dtype=torch.long, device=dev)
            pb_t = torch.tensor(pos_b, dtype=torch.long, device=dev)
            for li in uniq_l:
                h = cap[li][0].float()
                feats[li][pi] = (h[pa_t].mean(dim=0) - h[pb_t].mean(dim=0)).cpu().numpy()
            cap.clear()
            del inp, pa_t, pb_t
    finally:
        for hk in hooks:
            hk.remove()
    return feats, diffs


def _self_test_cpu() -> None:
    """Zero-GPU CPU self-test of optA/optB span identity, PCA-64 + item-grouped CV Ridge logistic probe, & locked reading."""
    full, a0, a1, b0, b1 = _make_prompt_with_optAB_spans("Ref text.", "Story alpha.", "Story beta.")
    assert full[a0:a1] == "Option A: Story alpha." and full[b0:b1] == "Option B: Story beta."
    # Synthetic anti-symmetric probe test
    rng = np.random.default_rng(16399)
    n_fit, n_test, d = 100, 120, 128
    w_true = rng.normal(size=(d,))
    w_true /= np.linalg.norm(w_true)
    sig_f = rng.normal(scale=0.6, size=(n_fit, d)) + 1.5 * w_true
    X_fit = np.empty((2 * n_fit, d), dtype=np.float32)
    X_fit[0::2] = sig_f
    X_fit[1::2] = -sig_f
    y_fit = np.tile(np.array([1.0, 0.0]), n_fit)
    sig_t = rng.normal(scale=0.6, size=(n_test, d)) + 1.5 * w_true
    X_test = np.empty((2 * n_test, d), dtype=np.float32)
    X_test[0::2] = sig_t
    X_test[1::2] = -sig_t
    res = _fit_cv_probe_and_predict(X_fit, y_fit, X_test, n_fit, cv_seed=1631)
    acc = float((((res["test_margins"][0::2] > 0.0).mean()) + ((res["test_margins"][1::2] <= 0.0).mean())) * 0.5)
    assert acc > 0.90, f"Synthetic probe accuracy too low: {acc}"

    assert classify_item163_reading({"probe_minus_teacher_per_prompt_ci95": {"ci95": [0.02, 0.12]}, "probe_minus_permuted_per_prompt_ci95": {"ci95": [0.05, 0.20]}}) == "the states know more than the answers"
    assert classify_item163_reading({"probe_minus_teacher_per_prompt_ci95": {"ci95": [-0.03, 0.08]}, "probe_minus_permuted_per_prompt_ci95": {"ci95": [0.05, 0.20]}}) == "not shown; the probe was fitted on 536 prompts"
    assert classify_item163_reading({"probe_minus_teacher_per_prompt_ci95": {"ci95": [-0.15, -0.02]}, "probe_minus_permuted_per_prompt_ci95": {"ci95": [0.05, 0.20]}}) is None
    print(f"ITEM163_CPU_SELF_TEST_OK syn_probe_acc={acc:.4f} best_lam={res['best_lam']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--arn-csv", type=Path, default=None)
    ap.add_argument("--sectionE-margins-npz", type=Path, default=None, help="Optional parity check against item159_c2_g31b_both_orders_local.npz")
    ap.add_argument("--save-features-npz", type=Path, default=None, help="Outside-git path to save compact optA-optB diff features")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    if args.self_test:
        _self_test_cpu()
        return

    assert args.arn_csv is not None and args.out_json is not None
    t0 = time.time()
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not hf_token and Path("/root/.cache/huggingface/token").exists():
        hf_token = Path("/root/.cache/huggingface/token").read_text(encoding="utf-8").strip()

    rows = I162._load_arn_rows_with_proverb(args.arn_csv)
    fit_idx, test_idx, split_meta = I156.build_strict_3story_disjoint_arn_split(rows)
    test_cats = np.array([rows[int(i)]["category"] for i in test_idx])

    # Exact Section E seed=159001 k=4 prefix
    exs_secE, exs_meta = I159._select_arn_fewshot_examples(rows, fit_idx, test_idx, seed=159001, k_max=8)
    k4_secE = exs_secE[:4]
    assert exs_meta["k4_row_indices"] == [337, 888, 372, 319], f"Unexpected Section E k=4 indices: {exs_meta['k4_row_indices']}"
    secE_pref = "".join(I159._format_example(e["query"], e["cand_a"], e["cand_b"], e["ans"]) for e in k4_secE)
    secE_provs = {rows[int(ri)]["proverb"] for ri in exs_meta["k4_row_indices"]}
    secE_stories = set()
    for ri in exs_meta["k4_row_indices"]:
        rr = rows[int(ri)]
        secE_stories.update([rr["query"], rr["analogy"], rr["distractor"]])

    print(f"[ITEM163] loading base teacher {TEACHER_HF_ID} (bf16), layers={ALL_LAYERS}...", flush=True)
    model, tok, rev_sha = PB._load_model_bf16(TEACHER_HF_ID, hf_token=hf_token)
    dev = next(model.parameters()).device
    layers, _ = PB._find_decoder_layers_and_embed(model)
    tok_A = tok.encode("Answer: Option A", add_special_tokens=False)[-1]
    tok_B = tok.encode("Answer: Option B", add_special_tokens=False)[-1]

    def _build_prompts(idxs: np.ndarray, is_k4: bool, is_fit: bool):
        prompts = []
        n_sub = 0
        for ii in idxs.tolist():
            r = rows[int(ii)]
            if not is_k4:
                pref = ""
            elif not is_fit:
                pref = secE_pref
            else:
                r_stories = {r["query"], r["analogy"], r["distractor"]}
                if (r["proverb"] not in secE_provs) and (len(r_stories & secE_stories) == 0):
                    pref = secE_pref
                else:
                    exs_f = I162._select_fit_k4_examples_for_item(rows, fit_idx, int(ii))
                    pref = "".join(I159._format_example(e["query"], e["cand_a"], e["cand_b"], e["ans"]) for e in exs_f)
                    n_sub += 1
            for ca, cb in ((r["analogy"], r["distractor"]), (r["distractor"], r["analogy"])):
                ptxt, a0, a1, b0, b1 = _make_prompt_with_optAB_spans(r["query"], ca, cb)
                full = pref + ptxt
                off = len(pref)
                prompts.append(_tokenize_with_optAB_positions(tok, full, off + a0, off + a1, off + b0, off + b1))
        return prompts, n_sub

    fit_z_p, _ = _build_prompts(fit_idx, is_k4=False, is_fit=True)
    test_z_p, _ = _build_prompts(test_idx, is_k4=False, is_fit=False)
    fit_k4_p, n_fit_k4_sub = _build_prompts(fit_idx, is_k4=True, is_fit=True)
    test_k4_p, _ = _build_prompts(test_idx, is_k4=True, is_fit=False)
    print(f"[ITEM163] prompts ready | fit={len(fit_z_p)} test={len(test_z_p)} | fit_k4_substituted={n_fit_k4_sub}/{len(fit_idx)}", flush=True)

    f_fit_z, d_fit_z = _capture_optAB_diff_features_and_logits(model, layers, tok_A, tok_B, fit_z_p, ALL_LAYERS, dev)
    f_test_z, d_test_z = _capture_optAB_diff_features_and_logits(model, layers, tok_A, tok_B, test_z_p, ALL_LAYERS, dev)
    f_fit_k4, d_fit_k4 = _capture_optAB_diff_features_and_logits(model, layers, tok_A, tok_B, fit_k4_p, ALL_LAYERS, dev)
    f_test_k4, d_test_k4 = _capture_optAB_diff_features_and_logits(model, layers, tok_A, tok_B, test_k4_p, ALL_LAYERS, dev)

    del model, layers, tok
    gc.collect()
    torch.cuda.empty_cache()

    # Optional exact parity check vs Section E margins NPZ
    parity_secE = None
    if args.sectionE_margins_npz is not None and args.sectionE_margins_npz.exists():
        e_npz = dict(np.load(args.sectionE_margins_npz, allow_pickle=True))
        max_z_ab = float(np.max(np.abs(d_test_z[0::2] - e_npz["gemma4_31b_base__native__k0__diff_ab"])))
        max_z_ba = float(np.max(np.abs(d_test_z[1::2] - e_npz["gemma4_31b_base__native__k0__diff_ba"])))
        max_4_ab = float(np.max(np.abs(d_test_k4[0::2] - e_npz["gemma4_31b_base__native__k4__diff_ab"])))
        max_4_ba = float(np.max(np.abs(d_test_k4[1::2] - e_npz["gemma4_31b_base__native__k4__diff_ba"])))
        parity_secE = {
            "sectionE_npz_sha256": _sha256_file(args.sectionE_margins_npz),
            "k0_max_abs_diff_ab": round(max_z_ab, 6),
            "k0_max_abs_diff_ba": round(max_z_ba, 6),
            "k4_max_abs_diff_ab": round(max_4_ab, 6),
            "k4_max_abs_diff_ba": round(max_4_ba, 6),
            "exact_match": bool(max(max_z_ab, max_z_ba, max_4_ab, max_4_ba) < 1e-3),
        }
        print(f"[ITEM163] PARITY_VS_SECTION_E: {json.dumps(parity_secE)}", flush=True)

    # Save compact optA-optB features outside git if requested
    feat_sha = None
    if args.save_features_npz is not None:
        args.save_features_npz.parent.mkdir(parents=True, exist_ok=True)
        pack = {
            "fit_idx": fit_idx.astype(np.int32),
            "test_idx": test_idx.astype(np.int32),
            "test_cats": test_cats,
            "d_fit_z": d_fit_z.astype(np.float32),
            "d_test_z": d_test_z.astype(np.float32),
            "d_fit_k4": d_fit_k4.astype(np.float32),
            "d_test_k4": d_test_k4.astype(np.float32),
        }
        for li in ALL_LAYERS:
            pack[f"f_fit_z_L{li}"] = f_fit_z[li].astype(np.float16)
            pack[f"f_test_z_L{li}"] = f_test_z[li].astype(np.float16)
            pack[f"f_fit_k4_L{li}"] = f_fit_k4[li].astype(np.float16)
            pack[f"f_test_k4_L{li}"] = f_test_k4[li].astype(np.float16)
        np.savez_compressed(args.save_features_npz, **pack)
        feat_sha = _sha256_file(args.save_features_npz)
        print(f"[ITEM163] saved compact features -> {args.save_features_npz.name} sha={feat_sha[:12]}", flush=True)

    # Fit probes (CPU): label y=1 for AB (Option A is analogy), y=0 for BA
    n_fit_items = len(fit_idx)
    y_fit = np.tile(np.array([1.0, 0.0], dtype=np.float64), n_fit_items)
    k0_cd_mask = ((d_test_z[0::2] > 0.0) != (d_test_z[1::2] > 0.0))

    def _run_condition(cond_name: str, f_fit: dict, f_test: dict, d_test: np.ndarray, include_k0_split: bool) -> dict:
        t_dab, t_dba = d_test[0::2], d_test[1::2]
        # Permuted fit labels (exact prompt-level permutation inside fit set) + item-level flip sanity check
        y_perm_prompt = np.random.default_rng(_det_seed(f"163|perm_prompt|{cond_name}")).permutation(y_fit)
        flips = np.random.default_rng(_det_seed(f"163|perm_item|{cond_name}")).integers(0, 2, size=n_fit_items)
        y_perm_item = np.empty_like(y_fit)
        for ii, fl in enumerate(flips):
            y_perm_item[2 * ii] = 1.0 - float(fl)
            y_perm_item[2 * ii + 1] = float(fl)

        per_layer_real, per_layer_perm, per_layer_perm_item = {}, {}, {}
        for li in ALL_LAYERS:
            r_real = _fit_cv_probe_and_predict(f_fit[li], y_fit, f_test[li], n_fit_items, _det_seed(f"163|cv|{cond_name}|L{li}|real"))
            r_perm = _fit_cv_probe_and_predict(f_fit[li], y_perm_prompt, f_test[li], n_fit_items, _det_seed(f"163|cv|{cond_name}|L{li}|perm"))
            r_pitem = _fit_cv_probe_and_predict(f_fit[li], y_perm_item, f_test[li], n_fit_items, _det_seed(f"163|cv|{cond_name}|L{li}|pitem"))
            per_layer_real[li] = r_real
            per_layer_perm[li] = r_perm
            per_layer_perm_item[li] = r_pitem

        # Primary band-averaged decision margins across L29..L33 and control L10..L14
        m_p_real = np.mean([per_layer_real[li]["test_margins"] for li in PRIMARY_BAND], axis=0)
        m_p_perm = np.mean([per_layer_perm[li]["test_margins"] for li in PRIMARY_BAND], axis=0)
        m_p_pitem = np.mean([per_layer_perm_item[li]["test_margins"] for li in PRIMARY_BAND], axis=0)
        m_c_real = np.mean([per_layer_real[li]["test_margins"] for li in CTRL_BAND], axis=0)
        m_c_perm = np.mean([per_layer_perm[li]["test_margins"] for li in CTRL_BAND], axis=0)

        cd_mask = k0_cd_mask if include_k0_split else None
        ev_primary = _eval_prompt_margins(m_p_real, test_cats, t_dab, t_dba, m_p_perm, f"{cond_name}|L29_33", k0_cd_mask=cd_mask)
        ev_ctrl = _eval_prompt_margins(m_c_real, test_cats, t_dab, t_dba, m_c_perm, f"{cond_name}|L10_14", k0_cd_mask=cd_mask)
        ev_pitem_sanity = _eval_prompt_margins(m_p_real, test_cats, t_dab, t_dba, m_p_pitem, f"{cond_name}|L29_33_pitem", k0_cd_mask=None)

        # Fit-CV-selected single layer inside L29..L33 (zero test peeking!)
        best_cv_l = max(PRIMARY_BAND, key=lambda li: (per_layer_real[li]["cv5_oof_acc"], -per_layer_real[li]["cv5_oof_nll"]))
        ev_best_cv = _eval_prompt_margins(
            per_layer_real[best_cv_l]["test_margins"], test_cats, t_dab, t_dba,
            per_layer_perm[best_cv_l]["test_margins"], f"{cond_name}|bestCV_L{best_cv_l}", k0_cd_mask=cd_mask,
        )

        # Per-layer summaries
        by_layer_summary = {}
        for li in ALL_LAYERS:
            ev_l = _eval_prompt_margins(
                per_layer_real[li]["test_margins"], test_cats, t_dab, t_dba,
                per_layer_perm[li]["test_margins"], f"{cond_name}|L{li}", k0_cd_mask=None,
            )
            by_layer_summary[f"L{li}"] = {
                "band": ("primary_L29_33" if li in PRIMARY_BAND else "control_L10_14"),
                "best_lam": per_layer_real[li]["best_lam"],
                "cv5_oof_acc": per_layer_real[li]["cv5_oof_acc"],
                "perm_cv5_oof_acc": per_layer_perm[li]["cv5_oof_acc"],
                "by_partition": ev_l["by_partition"],
            }

        # Direct paired contrast: primary band L29..L33 minus control band L10..L14 per partition
        p_pph = 0.5 * ((m_p_real[0::2] > 0.0).astype(np.float64) + (m_p_real[1::2] <= 0.0).astype(np.float64))
        c_pph = 0.5 * ((m_c_real[0::2] > 0.0).astype(np.float64) + (m_c_real[1::2] <= 0.0).astype(np.float64))
        band_vs_ctrl = {}
        for p in PARTITIONS:
            mm = np.ones(len(test_cats), dtype=bool) if p == "total" else (test_cats == p)
            band_vs_ctrl[p] = S0._paired_boot_diff_ci(p_pph[mm], c_pph[mm], _det_seed(f"163|{cond_name}|band_vs_ctrl|{p}"))

        return {
            "primary_band_L29_33": ev_primary,
            "control_band_L10_14": ev_ctrl,
            "primary_minus_control_band_per_prompt_ci95": band_vs_ctrl,
            "item_level_perm_control_sanity": ev_pitem_sanity,
            "fit_cv_selected_single_layer": {"layer": f"L{best_cv_l}", "cv5_oof_acc": per_layer_real[best_cv_l]["cv5_oof_acc"], "eval": ev_best_cv},
            "by_layer": by_layer_summary,
        }

    res_z = _run_condition("zero_shot", f_fit_z, f_test_z, d_test_z, include_k0_split=True)
    res_k4 = _run_condition("k4", f_fit_k4, f_test_k4, d_test_k4, include_k0_split=False)

    fvf_z_primary = res_z["primary_band_L29_33"]["by_partition"]["far_vs_far"]
    locked_reading = classify_item163_reading(fvf_z_primary)

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Item 163 (Referee Note 2026-12-01 14:00 PT Point 2) — Do the Teacher's States Know More Than Its Answers? (Readout Only, ZERO Model Training)",
        "zero_arn_text_stored": True,
        "zero_model_training": True,
        "teacher_hf_id": TEACHER_HF_ID,
        "teacher_hf_revision_sha": rev_sha,
        "precision": "bfloat16",
        "primary_band_layers": PRIMARY_BAND,
        "control_band_layers": CTRL_BAND,
        "pca_dim": PCA_DIM,
        "ridge_lam_grid": list(LAM_GRID),
        "strict_3story_split": split_meta,
        "k4_sectionE_meta": {
            "seed": 159001,
            "test_k4_row_indices": exs_meta["k4_row_indices"],
            "fit_k4_substituted_for_disjointness": f"{n_fit_k4_sub}/{len(fit_idx)}",
        },
        "parity_vs_sectionE_margins_npz": parity_secE,
        "saved_features_npz_name": (args.save_features_npz.name if args.save_features_npz else None),
        "saved_features_npz_sha256": feat_sha,
        "zero_shot": res_z,
        "k4": res_k4,
        "locked_reading_far_vs_far_zero_shot": {
            "probe_per_prompt_acc": fvf_z_primary["probe_per_prompt_acc"],
            "teacher_per_prompt_acc": fvf_z_primary["teacher_per_prompt_acc"],
            "permuted_probe_per_prompt_acc": fvf_z_primary["permuted_probe_per_prompt_acc"],
            "probe_minus_teacher_ci95": fvf_z_primary["probe_minus_teacher_per_prompt_ci95"],
            "probe_minus_permuted_ci95": fvf_z_primary["probe_minus_permuted_per_prompt_ci95"],
            "locked_reading": locked_reading,
        },
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(
        f"[ITEM163] ALL_DONE locked_reading={locked_reading!r} | "
        f"z_fvf probe={fvf_z_primary['probe_per_prompt_acc']:.4f} teacher={fvf_z_primary['teacher_per_prompt_acc']:.4f} "
        f"perm={fvf_z_primary['permuted_probe_per_prompt_acc']:.4f} diff_vs_t={fvf_z_primary['probe_minus_teacher_per_prompt_ci95']['obs']:+.4f} "
        f"ci={fvf_z_primary['probe_minus_teacher_per_prompt_ci95']['ci95']} | "
        f"k4_fvf probe={res_k4['primary_band_L29_33']['by_partition']['far_vs_far']['probe_per_prompt_acc']:.4f} "
        f"teacher={res_k4['primary_band_L29_33']['by_partition']['far_vs_far']['teacher_per_prompt_acc']:.4f} "
        f"elapsed_s={rep['elapsed_sec']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
