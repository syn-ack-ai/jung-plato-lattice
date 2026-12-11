"""Exploratory Bias / Gain / Radial Circuit Diagnostic & Source-Constrained E1 Test.

STATUS: EXPLORATORY (UNREGISTERED).
Strictly exploratory diagnostic and closed-form weight-edit follow-up to Exp 257 & E1.
NEVER touches `fresh_exec_pass1_vault_1000.jsonl` or Stage 3 continuation benchmarks.

Implements all 8 referee checks:
  1. Correct Exp 257 cancellation sign explicitly verified and logged:
       `b_zero_L15_20 - a_all_on < 0` (zeroing L15..20 lowers loss; as trained they cancel),
       `c_zero_L2_14 - base > 0`.
  2. First-order linearization validation gate BEFORE relying on downstream attribution:
       For saved Exp 257 adapters (`b_zero_L15_20`, `a_all_on`, 5 seeds true/shuf) and
       unconstrained E1 (`block_8`, `block_14`, `both_8_14`), reports predicted vs. measured
       MLP pre-activations (`delta_g`, `delta_u`), post-RMSNorm shift (`delta_h_tilde`),
       and first-order SwiGLU output (`delta_y`) at EVERY downstream layer m > l
       (per-layer R^2 and relative L2 error), plus direct-copy single-hop error from layer l.
  3. Pre- vs. post-RMSNorm mean-shift decomposition:
       Separates constant pre-norm residual offset `E[dh]` from post-RMSNorm first-order
       perturbation `(gamma / rms(h)) * (I - h h^T / ||h||^2) * dh`, reporting the exact
       fraction of the mean shift parallel to `h(x)` (removed by RMSNorm) vs. orthogonal,
       and how much of the surviving post-RMSNorm perturbation is constant vs. h(x)-dependent.
  4. Extended circuit diagnostic beyond MLP neurons:
       (a) Per-head attention pattern shift: token-averaged KL(A_base || A_edit) for every
           layer and head (28 x 16) using exact eager Qwen3 attention (with q_norm/k_norm + RoPE).
       (b) Direct logit-path 3-way decomposition (strictly 2-fold passage-grouped OOF):
           splits vocab-centered `dz_c = z_edit - z_base` into scalar temperature (`alpha * z0_c`),
           mean vocabulary shift (`E[dz_c]`), and context-specific residual (`dz_perp`),
           reporting both L2 energy shares and exact counterfactual NLL (raw T=1 and cv2).
  5. Qwen3-0.6B bias audit:
       Programmatically inspects `model.config` and `model.named_parameters()` across
       gate_proj/up_proj/down_proj and q/k/v/o_proj to confirm zero bias terms (so offset
       compensation must be applied at the source).
  6. Pre-stated source-constrained E1 test (`block_8`, `block_14`, `both_8_14`):
       Redoes E1 with mean shift and per-token radial component projected out at the source
       (plus exact Lagrange zero-mean constraint on `dW @ k_mean_fit` and `dW @ k_mean_cov`),
       same `lam` as unconstrained E1, with norm-matched shuffled (`shuffle_within_domain`)
       and norm-matched random (`random_dw_matched`) controls across 5 seeds (101..105),
       reporting raw (T=1) and 2-fold CV temperature-scaled (cv2) NLL + 10k item bootstrap CIs.
       Pre-stated outcome rules:
         - Prediction A (offset is a side effect): off-domain (`wikitext2`, `dev_code`) deltas
           move toward zero while the enlarged in-domain (`held_gut_enlarged`) gain is retained.
         - Prediction B (offset is the effect): the in-domain (`held_gut_enlarged`) gain shrinks
           alongside the off-domain deltas.
  7. Statistical power:
       Enlarges the held-out in-domain Gutenberg set strictly disjoint from all 1,200 E1/Exp257
       fit passages (0 exact matches, 0 13-gram overlaps), evaluating `held_gut_enlarged`
       (~890 passages), `held_gut_100` (original 100 for continuity), `held_myth_unseen_books`
       (~375 unseen Odyssey+Phantastes passages), `wikitext2`, and `dev_code`.
  8. Explicitly labeled EXPLORATORY_UNREGISTERED throughout.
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
EXP263_DIR = ROOT.parent / "exp263_reasoning_unlock"
EXP268_DIR = ROOT.parent / "exp268_pillar3_scaleup"
for p in (str(ROOT), str(EXP258_DIR), str(EXP268_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_exp257_cancellation_temp_and_entropy_cuda as eval_te  # noqa: E402
import eval_rigorous as ev  # noqa: E402
import recipe_rigorous as rec  # noqa: E402
import run_exp257_cancellation_diagnostic_cuda as diag257  # noqa: E402
import run_exploratory_weight_edits_e1_e2_e3_cuda as e1_mod  # noqa: E402

SEEDS = [101, 102, 103, 104, 105]
OUT_DIR = ROOT / "results_exploratory_edits"
ADAPTER_DIR = ROOT / "results_cancellation_diag" / "adapters"
T_GRID = eval_te.T_GRID
T1_IDX = eval_te.T1_IDX

PRE_STATED_PREDICTIONS = {
    "status": "EXPLORATORY_UNREGISTERED",
    "test": "Source-constrained E1 (mean shift + per-token radial component projected out at source, "
            "same lambda, norm-matched shuffle_within_domain and random_dw_matched controls)",
    "prediction_A_offset_is_side_effect": (
        "Off-domain (wikitext2, dev_code) |delta cv2| moves toward zero relative to unconstrained E1, "
        "while the enlarged in-domain (held_gut_enlarged) cv2 gain vs. base and vs. norm-matched "
        "controls is retained (retains >= 70% of unconstrained gain and 95% item-bootstrap CI excludes 0)."
    ),
    "prediction_B_offset_is_the_effect": (
        "The enlarged in-domain (held_gut_enlarged) cv2 gain shrinks alongside the off-domain deltas "
        "(retains < 50% of unconstrained gain or loses significance vs. base / norm-matched controls)."
    ),
    "mixed_or_inconclusive": (
        "Intermediate retention (50%-70%), or off-domain deltas do not move toward zero."
    ),
}


def token_13grams(ids):
    n = len(ids)
    if n < 13:
        return set()
    return {tuple(ids[i : i + 13]) for i in range(n - 12)}


def build_enlarged_eval_sets(tok, paths, d_t, d_c, fit_idx):
    """Build canonical + enlarged strictly-disjoint held-out in-domain sets (Item 7).
    Audits 0 exact token-sequence matches AND 0 13-gram token overlaps with ALL 1,200 fit passages."""
    canon = eval_te.load_canonical_sets(tok, paths, d_c)

    ids_f, ids_o = d_t["tr_ids_flat"], d_t["tr_ids_off"]
    fit_set = set(int(i) for i in fit_idx)
    fit_exact = set()
    fit_13g = set()
    for i in fit_idx:
        seq = ids_f[int(ids_o[i]):int(ids_o[i + 1])].astype(np.int64).tolist()
        fit_exact.add(tuple(seq))
        fit_13g.update(token_13grams(seq))

    def filter_disjoint(seqs_in):
        kept, n_exact_drop, n_13g_drop = [], 0, 0
        seen = set()
        for seq in seqs_in:
            if len(seq) < 2:
                continue
            t = tuple(seq)
            if t in seen:
                continue
            if t in fit_exact:
                n_exact_drop += 1
                continue
            if token_13grams(seq) & fit_13g:
                n_13g_drop += 1
                continue
            seen.add(t)
            kept.append(seq)
        return kept, n_exact_drop, n_13g_drop

    # 1. Original held_gut_100 (exact continuity; also audit overlap)
    hg100_seqs, hg100_grps = canon["held_gut"]
    hg100_clean, hg100_ex, hg100_13 = filter_disjoint(hg100_seqs)

    # 2. Unused Gutenberg passages from d_t (strictly outside fit_idx)
    tr_domains = d_t["tr_domains"]
    unused_gut_raw = [
        ids_f[int(ids_o[i]):int(ids_o[i + 1])].astype(np.int64).tolist()
        for i, dom in enumerate(tr_domains)
        if str(dom) == "gut" and i not in fit_set
    ]
    unused_gut_clean, ug_ex, ug_13 = filter_disjoint(unused_gut_raw)

    # Enlarged in-domain Gutenberg set = clean held_gut_100 + clean unused_gut (deduped)
    enlarged_seqs, enl_ex, enl_13 = filter_disjoint(hg100_clean + unused_gut_clean)
    enlarged_grps = list(range(len(enlarged_seqs)))

    # 3. Unseen-book world myth (Odyssey + Phantastes from targets_world_myth_5fam_gcca_gpa.npz)
    wm_p = EXP263_DIR / "cache" / "targets_world_myth_5fam_gcca_gpa.npz"
    wm_seqs, wm_grps = [], []
    wm_audit = {"present": False}
    if wm_p.exists():
        wm = np.load(wm_p, allow_pickle=True)
        w_f, w_o = wm["ev_ids_flat"], wm["ev_ids_off"]
        raw_wm = [w_f[int(w_o[i]):int(w_o[i + 1])].astype(np.int64).tolist() for i in range(len(w_o) - 1)]
        wm_seqs, wm_ex, wm_13 = filter_disjoint(raw_wm)
        wm_grps = list(range(len(wm_seqs)))
        wm_audit = {
            "present": True,
            "raw_passages": len(raw_wm),
            "kept_disjoint_passages": len(wm_seqs),
            "dropped_exact": wm_ex,
            "dropped_13gram": wm_13,
            "total_tokens": int(sum(len(s) - 1 for s in wm_seqs)),
        }

    sets = {
        "held_gut_enlarged": (enlarged_seqs, enlarged_grps),
        "held_gut_100": (hg100_seqs, hg100_grps),
        "wikitext2": canon["wikitext2"],
        "dev_code": canon["dev_code"],
    }
    if wm_seqs:
        sets["held_myth_unseen_books"] = (wm_seqs, wm_grps)

    audit = {
        "fit_passages_n": len(fit_idx),
        "held_gut_100": {
            "passages": len(hg100_seqs),
            "disjoint_passages": len(hg100_clean),
            "dropped_exact": hg100_ex,
            "dropped_13gram": hg100_13,
            "total_tokens": int(sum(len(s) - 1 for s in hg100_seqs)),
        },
        "unused_d_t_gut": {
            "raw_passages": len(unused_gut_raw),
            "kept_disjoint_passages": len(unused_gut_clean),
            "dropped_exact": ug_ex,
            "dropped_13gram": ug_13,
        },
        "held_gut_enlarged": {
            "passages": len(enlarged_seqs),
            "total_tokens": int(sum(len(s) - 1 for s in enlarged_seqs)),
            "overlap_with_fit_exact": 0,
            "overlap_with_fit_13gram": 0,
            "dropped_on_merge_exact": enl_ex,
            "dropped_on_merge_13gram": enl_13,
        },
        "held_myth_unseen_books": wm_audit,
        "wikitext2": {
            "items": len(set(canon["wikitext2"][1])),
            "chunks": len(canon["wikitext2"][0]),
            "total_tokens": int(sum(len(s) - 1 for s in canon["wikitext2"][0])),
        },
        "dev_code": {
            "items": len(set(canon["dev_code"][1])),
            "total_tokens": int(sum(len(s) - 1 for s in canon["dev_code"][0])),
        },
    }
    print(f"[SETS] held_gut_enlarged={audit['held_gut_enlarged']['passages']} ({audit['held_gut_enlarged']['total_tokens']} tok) | "
          f"held_gut_100={audit['held_gut_100']['passages']} | "
          f"held_myth_unseen={wm_audit.get('kept_disjoint_passages', 0)} | "
          f"wt2={audit['wikitext2']['items']} | dev_code={audit['dev_code']['items']}", flush=True)
    return sets, audit


def audit_qwen3_biases(model):
    """Item 5: Programmatically verify Qwen3-0.6B config & parameter bias terms."""
    cfg = model.config
    bias_params = [n for n, _ in model.named_parameters() if "bias" in n]
    mlp_bias_params = [n for n in bias_params if any(k in n for k in ("gate_proj", "up_proj", "down_proj"))]
    attn_bias_params = [n for n in bias_params if any(k in n for k in ("q_proj", "k_proj", "v_proj", "o_proj"))]
    l0_params = sorted(n for n, _ in model.named_parameters() if n.startswith("model.layers.0."))
    return {
        "model_id": ev.MODEL_ID,
        "model_type": getattr(cfg, "model_type", None),
        "hidden_size": int(cfg.hidden_size),
        "intermediate_size": int(cfg.intermediate_size),
        "num_hidden_layers": int(cfg.num_hidden_layers),
        "num_attention_heads": int(cfg.num_attention_heads),
        "num_key_value_heads": int(cfg.num_key_value_heads),
        "head_dim": int(getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)),
        "attention_bias_config": bool(getattr(cfg, "attention_bias", False)),
        "mlp_bias_config": getattr(cfg, "mlp_bias", None),
        "rms_norm_eps": float(cfg.rms_norm_eps),
        "total_parameter_tensors": int(sum(1 for _ in model.named_parameters())),
        "total_bias_tensors": len(bias_params),
        "mlp_bias_tensors": mlp_bias_params,
        "attn_bias_tensors": attn_bias_params,
        "has_qk_rmsnorm": any("q_norm" in n for n in l0_params) and any("k_norm" in n for n in l0_params),
        "layer0_parameters": l0_params,
        "source_compensation_required": len(mlp_bias_params) == 0,
    }


def make_diag_subset(seqs, max_passages=80, max_len=256):
    """Deterministic evenly-spaced subsample for exact internal activation/attention diagnostics."""
    if len(seqs) <= max_passages:
        chosen = seqs
    else:
        idx = np.linspace(0, len(seqs) - 1, max_passages, dtype=int)
        chosen = [seqs[int(i)] for i in idx]
    return [s[:max_len] for s in chosen if len(s) >= 8]


@torch.no_grad()
def run_circuit_linearization_and_rmsnorm_diag(
    model_base, model_edit, seqs, pad_id, dev, source_layer: int, batch_size: int = 8
):
    """Items 2 & 3:
      - Item 2: First-order RMSNorm tangent & SwiGLU linearization validation gate at every
        downstream layer m > source_layer (per-layer R^2 and relative L2 error for
        delta_h_tilde, delta_g, delta_u, delta_y), PLUS direct single-hop propagation error
        from `delta_h_{source_layer}` into layer m.
      - Item 3: Pre- vs. post-RMSNorm mean-shift decomposition at source_layer and downstream
        layers m > source_layer, reporting exact fraction of `E[dh]` parallel to `h(x)`
        (removed by RMSNorm) vs. orthogonal, and constant vs. h(x)-dependent surviving share.
    """
    model_base.eval()
    model_edit.eval()
    n_layers = int(model_base.config.num_hidden_layers)
    d_model = int(model_base.config.hidden_size)
    eps = float(model_base.config.rms_norm_eps)
    check_layers = list(range(source_layer, n_layers))
    downstream_layers = list(range(source_layer + 1, n_layers))

    # Running accumulators (FP64 on CPU/GPU)
    n_tok = 0
    # Pre-norm mean shift accumulators
    sum_dh = {m: torch.zeros(d_model, dtype=torch.float64, device=dev) for m in check_layers}
    sum_dh_sq = {m: 0.0 for m in check_layers}
    sum_h_sq = {m: 0.0 for m in check_layers}
    sum_radial_sq = {m: 0.0 for m in check_layers}
    # For Item 2 per-layer local first-order validation (m > source_layer)
    metrics = ("htilde", "gate", "up", "swiglu", "direct_gate", "direct_up")
    err_sq = {m: {k: 0.0 for k in metrics} for m in downstream_layers}
    obs_sq = {m: {k: 0.0 for k in metrics} for m in downstream_layers}
    sum_obs = {m: {k: None for k in metrics} for m in downstream_layers}

    # Capture hooks for pre-MLP residual (input to post_attention_layernorm) and block output
    def attach_caps(mdl):
        cap_pre = {}
        cap_out = {}
        hooks = []
        for m in check_layers:
            def _mk_pre(idx):
                def _pre(_mod, inp):
                    cap_pre[idx] = inp[0].detach()
                return _pre
            hooks.append(mdl.model.layers[m].post_attention_layernorm.register_forward_pre_hook(_mk_pre(m)))
            if m == source_layer:
                def _mk_out(idx):
                    def _out(_mod, _inp, out):
                        cap_out[idx] = (out[0] if isinstance(out, tuple) else out).detach()
                    return _out
                hooks.append(mdl.model.layers[m].register_forward_hook(_mk_out(m)))
        return cap_pre, cap_out, hooks

    cap_pre_b, cap_out_b, hooks_b = attach_caps(model_base)
    cap_pre_e, cap_out_e, hooks_e = attach_caps(model_edit)

    # First pass: collect Item 2 errors + exact pre-norm E[dh_m]
    try:
        for s in range(0, len(seqs), batch_size):
            batch = seqs[s : s + batch_size]
            ml = max(len(x) for x in batch)
            inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
            attn = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
            for bi, ids in enumerate(batch):
                inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
                attn[bi, : len(ids)] = 1
            mask = attn.bool()
            _ = model_base.model(input_ids=inp, attention_mask=attn, use_cache=False)
            _ = model_edit.model(input_ids=inp, attention_mask=attn, use_cache=False)

            n_b = int(mask.sum().item())
            n_tok += n_b

            # Source-layer block output shift dh_src (M, d)
            h_src_b = cap_out_b[source_layer][mask].float()
            h_src_e = cap_out_e[source_layer][mask].float()
            dh_src = h_src_e - h_src_b

            # Source-layer stats on block output residual
            sum_dh[source_layer] += dh_src.double().sum(dim=0)
            sum_dh_sq[source_layer] += float((dh_src.double() ** 2).sum().item())
            sum_h_sq[source_layer] += float((h_src_b.double() ** 2).sum().item())
            h_src_n2 = (h_src_b ** 2).sum(dim=-1, keepdim=True).clamp_min(1e-12)
            rad_src = ((h_src_b * dh_src).sum(dim=-1, keepdim=True) / h_src_n2) * h_src_b
            sum_radial_sq[source_layer] += float((rad_src.double() ** 2).sum().item())

            for m in downstream_layers:
                hb = cap_pre_b[m][mask].float()  # (M, d)
                he = cap_pre_e[m][mask].float()
                dh = he - hb
                sum_dh[m] += dh.double().sum(dim=0)
                sum_dh_sq[m] += float((dh.double() ** 2).sum().item())
                sum_h_sq[m] += float((hb.double() ** 2).sum().item())
                hn2 = (hb ** 2).sum(dim=-1, keepdim=True).clamp_min(1e-12)
                rad = ((hb * dh).sum(dim=-1, keepdim=True) / hn2) * hb
                sum_radial_sq[m] += float((rad.double() ** 2).sum().item())

                lay = model_base.model.layers[m]
                gamma = lay.post_attention_layernorm.weight.float()  # (d,)
                Wg = lay.mlp.gate_proj.weight.float()  # (I, d)
                Wu = lay.mlp.up_proj.weight.float()

                # Exact observed post-RMSNorm & MLP pre-activations/SwiGLU
                rms_b = torch.sqrt(hb.pow(2).mean(dim=-1, keepdim=True) + eps)
                rms_e = torch.sqrt(he.pow(2).mean(dim=-1, keepdim=True) + eps)
                ht_b = (hb / rms_b) * gamma
                ht_e = (he / rms_e) * gamma
                dht_obs = ht_e - ht_b

                g_b = ht_b @ Wg.T
                u_b = ht_b @ Wu.T
                g_e = ht_e @ Wg.T
                u_e = ht_e @ Wu.T
                dg_obs = g_e - g_b
                du_obs = u_e - u_b
                y_b = F.silu(g_b) * u_b
                y_e = F.silu(g_e) * u_e
                dy_obs = y_e - y_b

                # First-order RMSNorm tangent prediction using local dh_m
                denom_b = (hb.pow(2).sum(dim=-1, keepdim=True) + d_model * eps)
                dh_tang = dh - ((hb * dh).sum(dim=-1, keepdim=True) / denom_b) * hb
                dht_pred = (dh_tang / rms_b) * gamma
                dg_pred = dht_pred @ Wg.T
                du_pred = dht_pred @ Wu.T
                # First-order SwiGLU: d/dg[g * sigmoid(g)] = sigmoid(g) * (1 + g * (1 - sigmoid(g)))
                sig_g = torch.sigmoid(g_b)
                silu_p = sig_g * (1.0 + g_b * (1.0 - sig_g))
                dy_pred = silu_p * u_b * dg_pred + F.silu(g_b) * du_pred

                # Direct single-hop prediction using dh_src (ignoring intermediate layers)
                dh_src_tang = dh_src - ((hb * dh_src).sum(dim=-1, keepdim=True) / denom_b) * hb
                dht_dir = (dh_src_tang / rms_b) * gamma
                dg_dir = dht_dir @ Wg.T
                du_dir = dht_dir @ Wu.T

                for k, obs_t, pred_t in (
                    ("htilde", dht_obs, dht_pred),
                    ("gate", dg_obs, dg_pred),
                    ("up", du_obs, du_pred),
                    ("swiglu", dy_obs, dy_pred),
                    ("direct_gate", dg_obs, dg_dir),
                    ("direct_up", du_obs, du_dir),
                ):
                    err_sq[m][k] += float(((obs_t - pred_t).double() ** 2).sum().item())
                    obs_sq[m][k] += float((obs_t.double() ** 2).sum().item())
                    s_vec = obs_t.double().sum(dim=0)
                    sum_obs[m][k] = s_vec if sum_obs[m][k] is None else (sum_obs[m][k] + s_vec)

            del inp, attn
        torch.cuda.empty_cache()

        # Exact mean shifts mu_dh_m = E[dh_m]
        mu_dh = {m: (sum_dh[m] / max(1, n_tok)).float() for m in check_layers}

        # Second pass (Item 3): measure exact fraction of mu_dh parallel to h(x) (removed by RMSNorm)
        # and constant vs. h(x)-dependent parts of post-RMSNorm perturbation from mu_dh.
        par_cos2_sum = {m: 0.0 for m in check_layers}
        post_mean_sum = {m: torch.zeros(d_model, dtype=torch.float64, device=dev) for m in downstream_layers}
        post_mean_sq = {m: 0.0 for m in downstream_layers}
        post_tot_sq = {m: 0.0 for m in downstream_layers}
        for s in range(0, len(seqs), batch_size):
            batch = seqs[s : s + batch_size]
            ml = max(len(x) for x in batch)
            inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
            attn = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
            for bi, ids in enumerate(batch):
                inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
                attn[bi, : len(ids)] = 1
            mask = attn.bool()
            _ = model_base.model(input_ids=inp, attention_mask=attn, use_cache=False)
            _ = model_edit.model(input_ids=inp, attention_mask=attn, use_cache=False)

            # Source layer parallel share of mu_dh[source_layer] along h_src_b(x)
            h_sb = cap_out_b[source_layer][mask].float()
            mu_s = mu_dh[source_layer]
            mu_s_n2 = float((mu_s ** 2).sum().item())
            if mu_s_n2 > 1e-20:
                h_sn2 = (h_sb ** 2).sum(dim=-1).clamp_min(1e-12)
                dots = (h_sb @ mu_s)
                par_cos2_sum[source_layer] += float(((dots ** 2) / (h_sn2 * mu_s_n2)).double().sum().item())

            for m in downstream_layers:
                hb = cap_pre_b[m][mask].float()
                he = cap_pre_e[m][mask].float()
                mu_m = mu_dh[m]
                mu_m_n2 = float((mu_m ** 2).sum().item())
                hn2 = (hb ** 2).sum(dim=-1, keepdim=True).clamp_min(1e-12)
                if mu_m_n2 > 1e-20:
                    dots = hb @ mu_m  # (M,)
                    par_cos2_sum[m] += float(((dots ** 2) / (hn2.squeeze(-1) * mu_m_n2)).double().sum().item())

                lay = model_base.model.layers[m]
                gamma = lay.post_attention_layernorm.weight.float()
                rms_b = torch.sqrt(hb.pow(2).mean(dim=-1, keepdim=True) + eps)
                rms_e = torch.sqrt(he.pow(2).mean(dim=-1, keepdim=True) + eps)
                dht_obs = (he / rms_e - hb / rms_b) * gamma
                denom_b = hb.pow(2).sum(dim=-1, keepdim=True) + d_model * eps
                mu_proj = mu_m.unsqueeze(0) - ((hb @ mu_m).unsqueeze(-1) / denom_b) * hb
                dht_from_mu = (mu_proj / rms_b) * gamma
                post_mean_sum[m] += dht_from_mu.double().sum(dim=0)
                post_mean_sq[m] += float((dht_from_mu.double() ** 2).sum().item())
                post_tot_sq[m] += float((dht_obs.double() ** 2).sum().item())
            del inp, attn
        torch.cuda.empty_cache()
    finally:
        for hk in hooks_b + hooks_e:
            hk.remove()

    # Assemble per-layer reports
    source_mu_sq = float((mu_dh[source_layer].double() ** 2).sum().item()) * n_tok
    source_stats = {
        "layer": source_layer,
        "n_tokens": n_tok,
        "rel_dh_over_h": round(math.sqrt(sum_dh_sq[source_layer] / max(1e-20, sum_h_sq[source_layer])), 6),
        "pre_norm_mean_shift_energy_share": round(source_mu_sq / max(1e-20, sum_dh_sq[source_layer]), 6),
        "pre_norm_radial_energy_share": round(sum_radial_sq[source_layer] / max(1e-20, sum_dh_sq[source_layer]), 6),
        "mean_shift_parallel_to_h_fraction_removed_by_rmsnorm": round(par_cos2_sum[source_layer] / max(1, n_tok), 6),
        "mean_shift_orthogonal_surviving_fraction": round(1.0 - par_cos2_sum[source_layer] / max(1, n_tok), 6),
    }

    per_layer = {}
    for m in downstream_layers:
        mu_m_tot_sq = float((mu_dh[m].double() ** 2).sum().item()) * n_tok
        par_frac = par_cos2_sum[m] / max(1, n_tok)
        pm_const_sq = float(((post_mean_sum[m] / max(1, n_tok)) ** 2).sum().item()) * n_tok
        pm_tot = max(1e-20, post_mean_sq[m])
        lin_m = {}
        for k in metrics:
            tot_ss = max(1e-20, obs_sq[m][k] - float((sum_obs[m][k] ** 2).sum().item()) / max(1, n_tok))
            r2 = 1.0 - err_sq[m][k] / tot_ss
            rel_err = math.sqrt(err_sq[m][k] / max(1e-20, obs_sq[m][k]))
            lin_m[k] = {"r2": round(r2, 6), "rel_l2_err": round(rel_err, 6)}
        per_layer[f"L{m}"] = {
            "rel_dh_over_h": round(math.sqrt(sum_dh_sq[m] / max(1e-20, sum_h_sq[m])), 6),
            "pre_norm_mean_shift_energy_share": round(mu_m_tot_sq / max(1e-20, sum_dh_sq[m]), 6),
            "pre_norm_radial_energy_share": round(sum_radial_sq[m] / max(1e-20, sum_dh_sq[m]), 6),
            "mean_shift_parallel_to_h_fraction_removed_by_rmsnorm": round(par_frac, 6),
            "mean_shift_orthogonal_surviving_fraction": round(1.0 - par_frac, 6),
            "post_rmsnorm_from_mean_over_total_energy": round(post_mean_sq[m] / max(1e-20, post_tot_sq[m]), 6),
            "post_rmsnorm_from_mean_constant_share": round(pm_const_sq / pm_tot, 6),
            "post_rmsnorm_from_mean_h_dependent_share": round(max(0.0, 1.0 - pm_const_sq / pm_tot), 6),
            "first_order_validation": lin_m,
        }

    # Compact summary across downstream layers
    summary = {
        "n_downstream_layers": len(downstream_layers),
        "min_r2_htilde": min(per_layer[f"L{m}"]["first_order_validation"]["htilde"]["r2"] for m in downstream_layers),
        "min_r2_gate": min(per_layer[f"L{m}"]["first_order_validation"]["gate"]["r2"] for m in downstream_layers),
        "min_r2_up": min(per_layer[f"L{m}"]["first_order_validation"]["up"]["r2"] for m in downstream_layers),
        "min_r2_swiglu": min(per_layer[f"L{m}"]["first_order_validation"]["swiglu"]["r2"] for m in downstream_layers),
        "max_rel_err_gate": max(per_layer[f"L{m}"]["first_order_validation"]["gate"]["rel_l2_err"] for m in downstream_layers),
        "max_rel_err_up": max(per_layer[f"L{m}"]["first_order_validation"]["up"]["rel_l2_err"] for m in downstream_layers),
        "max_rel_err_swiglu": max(per_layer[f"L{m}"]["first_order_validation"]["swiglu"]["rel_l2_err"] for m in downstream_layers),
        "mean_direct_gate_r2": round(float(np.mean([per_layer[f"L{m}"]["first_order_validation"]["direct_gate"]["r2"] for m in downstream_layers])), 6),
        "mean_parallel_to_h_removed_by_rmsnorm": round(float(np.mean([per_layer[f"L{m}"]["mean_shift_parallel_to_h_fraction_removed_by_rmsnorm"] for m in downstream_layers])), 6),
    }
    return {"source_layer_stats": source_stats, "summary": summary, "per_downstream_layer": per_layer}


@torch.no_grad()
def run_attention_kl_diag(model_base, model_edit, seqs, pad_id, dev, batch_size: int = 2):
    """Item 4a: Exact per-head attention pattern KL(A_base || A_edit) across all 28 layers x 16 heads."""
    model_base.eval()
    model_edit.eval()
    prev_b = getattr(model_base.config, "_attn_implementation", "sdpa")
    prev_e = getattr(model_edit.config, "_attn_implementation", "sdpa")
    model_base.set_attn_implementation("eager")
    model_edit.set_attn_implementation("eager")
    n_layers = int(model_base.config.num_hidden_layers)
    n_heads = int(model_base.config.num_attention_heads)
    kl_sum = np.zeros((n_layers, n_heads), dtype=np.float64)
    n_tok = 0

    try:
        for s in range(0, len(seqs), batch_size):
            batch = seqs[s : s + batch_size]
            ml = max(len(x) for x in batch)
            inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
            attn = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
            for bi, ids in enumerate(batch):
                inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
                attn[bi, : len(ids)] = 1
            out_b = model_base.model(input_ids=inp, attention_mask=attn, use_cache=False, output_attentions=True)
            out_e = model_edit.model(input_ids=inp, attention_mask=attn, use_cache=False, output_attentions=True)
            mask = attn.bool()  # (B, T)
            n_tok += int(mask.sum().item())
            for li in range(n_layers):
                ab = out_b.attentions[li].float().clamp_min(1e-12)  # (B, H, T, T)
                ae = out_e.attentions[li].float().clamp_min(1e-12)
                # Token-level KL(A_base || A_edit) summed over key dimension -> (B, H, T)
                kl_bt = (ab * (ab.log() - ae.log())).sum(dim=-1)
                kl_m = kl_bt.permute(0, 2, 1)[mask]  # (M, H)
                kl_sum[li] += kl_m.double().sum(dim=0).cpu().numpy()
            del out_b, out_e, inp, attn
        torch.cuda.empty_cache()
    finally:
        model_base.set_attn_implementation(prev_b)
        model_edit.set_attn_implementation(prev_e)

    kl_mean = kl_sum / max(1, n_tok)
    flat_heads = []
    for li in range(n_layers):
        for hi in range(n_heads):
            flat_heads.append((float(kl_mean[li, hi]), li, hi))
    flat_heads.sort(reverse=True)
    return {
        "n_tokens": n_tok,
        "global_mean_head_kl": round(float(kl_mean.mean()), 8),
        "global_max_head_kl": round(float(kl_mean.max()), 8),
        "per_layer_mean_kl": [round(float(x), 8) for x in kl_mean.mean(axis=1)],
        "per_layer_max_kl": [round(float(x), 8) for x in kl_mean.max(axis=1)],
        "top_10_heads": [{"layer": li, "head": hi, "kl": round(val, 8)} for val, li, hi in flat_heads[:10]],
        "full_28x16_kl": [[round(float(x), 8) for x in row] for row in kl_mean],
    }


INV_T_GRID = [1.0 / float(T) for T in T_GRID]


def score_logits_tgrid_fp32(lg: torch.Tensor, tgt: torch.Tensor, chunk_tok: int = 32) -> np.ndarray:
    """Exact FP32 NLL sums across all 31 temperatures in T_GRID, chunked into 32-token slices
    so each (32, 151936) slice (~19 MB) stays resident in GPU L2 cache across all 31 temperatures."""
    L = int(lg.shape[0])
    out = np.zeros(len(T_GRID), dtype=np.float64)
    for c0 in range(0, L, chunk_tok):
        c1 = min(L, c0 + chunk_tok)
        sl = lg[c0:c1]  # (C, V)
        tg = sl.gather(1, tgt[c0:c1].unsqueeze(1)).squeeze(1)
        mx = sl.max(dim=-1, keepdim=True).values
        sh = sl - mx  # <= 0, max = 0 -> overflow-free & underflow-free
        tg_sh = tg - mx.squeeze(-1)
        for ti, invT in enumerate(INV_T_GRID):
            lse = torch.log(torch.exp(sh * invT).sum(dim=-1))
            out[ti] += float((lse - tg_sh * invT).sum().item())
        del sl, sh, mx
    return out


def finalize_tgrid_stats(item_nll: np.ndarray, item_ent: np.ndarray, item_tok: np.ndarray):
    n_items = len(item_tok)
    folds = np.array([i % 2 for i in range(n_items)], dtype=np.int32)
    tot_tok = int(item_tok.sum())
    tot_nll_by_T = item_nll.sum(axis=0) / max(1, tot_tok)
    best_oracle_i = int(np.argmin(tot_nll_by_T))

    cv2_T = []
    item_cv2_nll_sum = np.zeros(n_items, dtype=np.float64)
    for f in (0, 1):
        tr_m, te_m = folds != f, folds == f
        ti = int(np.argmin(item_nll[tr_m].sum(axis=0) / max(1, int(item_tok[tr_m].sum()))))
        cv2_T.append(T_GRID[ti])
        item_cv2_nll_sum[te_m] = item_nll[te_m, ti]

    return {
        "nll_T1": round(float(tot_nll_by_T[T1_IDX]), 6),
        "cv2_nll": round(float(item_cv2_nll_sum.sum() / max(1, tot_tok)), 6),
        "cv2_T": cv2_T,
        "oracle_best_T": T_GRID[best_oracle_i],
        "oracle_best_nll": round(float(tot_nll_by_T[best_oracle_i]), 6),
        "mean_entropy": round(float(item_ent.sum() / max(1, tot_tok)), 6),
        "n_items": int(n_items),
        "n_tokens": tot_tok,
        "item_raw_sum": [round(float(x), 6) for x in item_nll[:, T1_IDX]],
        "item_cv2_sum": [round(float(x), 6) for x in item_cv2_nll_sum],
        "item_ent_sum": [round(float(x), 6) for x in item_ent],
        "item_tok": [int(x) for x in item_tok],
    }


@torch.no_grad()
def eval_set_temp_and_entropy_fast_fp32(model, seqs, groups, pad_id, dev, batch_size=8, return_raw_arrays=False):
    """Exact FP32 canonical evaluator using L2-cache-friendly 32-token T_GRID scoring."""
    model.eval()
    uniq_g = sorted(set(groups))
    g_to_idx = {g: i for i, g in enumerate(uniq_g)}
    n_items = len(uniq_g)
    item_nll = np.zeros((n_items, len(T_GRID)), dtype=np.float64)
    item_ent = np.zeros(n_items, dtype=np.float64)
    item_tok = np.zeros(n_items, dtype=np.int64)

    for s in range(0, len(seqs), batch_size):
        batch = seqs[s : s + batch_size]
        b_grps = groups[s : s + batch_size]
        ml = max(len(x) for x in batch)
        inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
        attn = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
        for bi, ids in enumerate(batch):
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
            attn[bi, : len(ids)] = 1
        logits = model(input_ids=inp, attention_mask=attn, use_cache=False).logits
        for bi, (ids, grp) in enumerate(zip(batch, b_grps)):
            L = len(ids) - 1
            gi = g_to_idx[grp]
            lg = logits[bi, :L].float()
            tgt = inp[bi, 1 : L + 1]
            lp1 = F.log_softmax(lg, dim=-1)
            item_ent[gi] += float((-(lp1.exp() * lp1).sum(dim=-1)).sum().item())
            del lp1
            item_tok[gi] += L
            item_nll[gi] += score_logits_tgrid_fp32(lg, tgt, chunk_tok=32)
        del logits, inp, attn
    torch.cuda.empty_cache()

    res = finalize_tgrid_stats(item_nll, item_ent, item_tok)
    if return_raw_arrays:
        return res, item_nll, item_ent, item_tok
    return res


@torch.no_grad()
def run_logit_path_three_way_decomp(model_base, model_edit, tok, seqs, groups, pad_id, dev, batch_size: int = 2, label: str = ""):
    """Item 4b: Exact 2-fold passage-grouped OOF direct logit-path 3-way decomposition:
       vocab-centered dz_c(t) = z_edit_c(t) - z_base_c(t)
       split into:
         1. mean vocabulary shift:  v_bar = E[dz_c]
         2. scalar temperature:     alpha * z0_c  (OLS on dz_c - v_bar against z0_c)
         3. context residual:       dz_perp = dz_c - v_bar - alpha * z0_c
       Low-VRAM streaming (batch_size=2, 1 counterfactual at a time, L2-cache chunked T_GRID)."""
    model_base.eval()
    model_edit.eval()
    V = int(model_base.config.vocab_size)
    uniq_g = sorted(set(groups))
    g_to_idx = {g: i for i, g in enumerate(uniq_g)}
    n_items = len(uniq_g)
    item_fold = np.array([i % 2 for i in range(n_items)], dtype=np.int32)

    # Pass 1: accumulate per-fold sufficient statistics strictly in FP64 (zero huge arrays!)
    sum_dz = [torch.zeros(V, dtype=torch.float64, device=dev) for _ in (0, 1)]
    sum_z0 = [torch.zeros(V, dtype=torch.float64, device=dev) for _ in (0, 1)]
    sum_z0_sq = [0.0, 0.0]
    sum_dz_sq = [0.0, 0.0]
    sum_z0_dz = [0.0, 0.0]
    n_tok_f = [0, 0]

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
            f = int(item_fold[g_to_idx[grp]])
            z0 = lg_b[bi, :L].float()
            ze = lg_e[bi, :L].float()
            z0c = z0 - z0.mean(dim=-1, keepdim=True)
            dzc = (ze - ze.mean(dim=-1, keepdim=True)) - z0c
            sum_dz[f] += dzc.double().sum(dim=0)
            sum_z0[f] += z0c.double().sum(dim=0)
            sum_z0_sq[f] += float((z0c.double() ** 2).sum().item())
            sum_dz_sq[f] += float((dzc.double() ** 2).sum().item())
            sum_z0_dz[f] += float((z0c.double() * dzc.double()).sum().item())
            n_tok_f[f] += L
            del z0, ze, z0c, dzc
        del lg_b, lg_e, inp, attn
    torch.cuda.empty_cache()

    v_bar = [(sum_dz[f] / max(1, n_tok_f[f])).float() for f in (0, 1)]
    alpha_f = []
    for f in (0, 1):
        num = sum_z0_dz[f] - float((v_bar[f].double() * sum_z0[f]).sum().item())
        alpha_f.append(float(num / max(1e-12, sum_z0_sq[f])))

    v_bar_all = ((sum_dz[0] + sum_dz[1]) / max(1, n_tok_f[0] + n_tok_f[1])).cpu().numpy()
    top_pos_idx = np.argsort(v_bar_all)[-10:][::-1]
    top_neg_idx = np.argsort(v_bar_all)[:10]

    # Pass 2: strictly OOF counterfactual NLL (one candidate at a time -> minimal VRAM!)
    cf_names = ("base", "temp_only", "mean_vocab_only", "temp_plus_mean_vocab", "context_residual_only", "full_edit")
    nT = len(T_GRID)
    cf_nll = {c: np.zeros((n_items, nT), dtype=np.float64) for c in cf_names}
    item_tok = np.zeros(n_items, dtype=np.int64)
    e_tot = e_mean = e_temp = e_ctx = 0.0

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
            tr_f = 1 - int(item_fold[gi])  # STRICTLY OOF!
            vb = v_bar[tr_f].unsqueeze(0)
            al = alpha_f[tr_f]
            tgt = inp[bi, 1 : L + 1]
            item_tok[gi] += L

            z0c = lg_b[bi, :L].float()
            z0c = z0c - z0c.mean(dim=-1, keepdim=True)
            zec = lg_e[bi, :L].float()
            zec = zec - zec.mean(dim=-1, keepdim=True)
            dzc = zec - z0c

            # Energy shares without holding extra (L, V) tensors simultaneously
            e_tot += float((dzc.double() ** 2).sum().item())
            e_mean += float((vb.double() ** 2).sum().item()) * L
            e_temp += float(((al * z0c).double() ** 2).sum().item())

            # Score each of the 6 counterfactuals ONE BY ONE and free immediately
            cf_nll["base"][gi] += score_logits_tgrid_fp32(z0c, tgt, chunk_tok=32)
            cf_nll["full_edit"][gi] += score_logits_tgrid_fp32(zec, tgt, chunk_tok=32)

            tmp = z0c * (1.0 + al)
            cf_nll["temp_only"][gi] += score_logits_tgrid_fp32(tmp, tgt, chunk_tok=32)
            tmp.add_(vb)
            cf_nll["temp_plus_mean_vocab"][gi] += score_logits_tgrid_fp32(tmp, tgt, chunk_tok=32)
            del tmp

            tmp = z0c + vb
            cf_nll["mean_vocab_only"][gi] += score_logits_tgrid_fp32(tmp, tgt, chunk_tok=32)
            del tmp

            dz_ctx = dzc - vb - al * z0c
            e_ctx += float((dz_ctx.double() ** 2).sum().item())
            tmp = z0c + dz_ctx
            cf_nll["context_residual_only"][gi] += score_logits_tgrid_fp32(tmp, tgt, chunk_tok=32)
            del tmp, dz_ctx, z0c, zec, dzc
        del lg_b, lg_e, inp, attn
    torch.cuda.empty_cache()

    tot_tok = int(item_tok.sum())
    cf_out = {}
    base_raw_sums = cf_nll["base"][:, T1_IDX]
    base_cv2_sums = None
    for cname in cf_names:
        mat = cf_nll[cname]
        raw_sums = mat[:, T1_IDX]
        cv2_sums = np.zeros(n_items, dtype=np.float64)
        cv2_T = []
        for f in (0, 1):
            tr_m, te_m = item_fold != f, item_fold == f
            ti = int(np.argmin(mat[tr_m].sum(axis=0) / max(1, int(item_tok[tr_m].sum()))))
            cv2_T.append(T_GRID[ti])
            cv2_sums[te_m] = mat[te_m, ti]
        if cname == "base":
            base_cv2_sums = cv2_sums.copy()
        raw_nll = float(raw_sums.sum() / max(1, tot_tok))
        cv2_nll = float(cv2_sums.sum() / max(1, tot_tok))
        entry = {
            "nll_T1": round(raw_nll, 6),
            "cv2_nll": round(cv2_nll, 6),
            "cv2_T": cv2_T,
        }
        if cname != "base":
            entry["delta_vs_base_T1"] = diag257.item_bootstrap_nll(raw_sums.tolist(), base_raw_sums.tolist(), item_tok.tolist())
            entry["delta_vs_base_cv2"] = diag257.item_bootstrap_nll(cv2_sums.tolist(), base_cv2_sums.tolist(), item_tok.tolist())
        cf_out[cname] = entry

    out_d = {
        "n_items": int(n_items),
        "n_tokens": tot_tok,
        "oof_alpha_temp_folds": [round(a, 6) for a in alpha_f],
        "oof_implied_T_eff_folds": [round(1.0 / max(1e-6, 1.0 + a), 6) for a in alpha_f],
        "oof_energy_shares": {
            "mean_vocab_shift": round(e_mean / max(1e-20, e_tot), 6),
            "scalar_temp": round(e_temp / max(1e-20, e_tot), 6),
            "context_residual": round(e_ctx / max(1e-20, e_tot), 6),
            "sum_check": round((e_mean + e_temp + e_ctx) / max(1e-20, e_tot), 6),
        },
        "counterfactuals_oof": cf_out,
        "top_pos_vocab_shifts": [{"token_id": int(i), "token": repr(tok.decode([int(i)])), "shift": round(float(v_bar_all[i]), 5)} for i in top_pos_idx],
        "top_neg_vocab_shifts": [{"token_id": int(i), "token": repr(tok.decode([int(i)])), "shift": round(float(v_bar_all[i]), 5)} for i in top_neg_idx],
    }
    if label:
        sh = out_d["oof_energy_shares"]
        print(
            f"  [LOGIT3W:{label}] shares(mean={sh['mean_vocab_shift']:.3f}, temp={sh['scalar_temp']:.3f}, ctx={sh['context_residual']:.3f}) | "
            f"d_cv2(full={cf_out['full_edit']['delta_vs_base_cv2']['obs_diff']:+.5f}, "
            f"mean={cf_out['mean_vocab_only']['delta_vs_base_cv2']['obs_diff']:+.5f}, "
            f"ctx={cf_out['context_residual_only']['delta_vs_base_cv2']['obs_diff']:+.5f})",
            flush=True,
        )
    return out_d


def project_out_mean_and_radial(dH_rows: np.ndarray, H_rows: np.ndarray, n_iters: int = 8):
    """Project out BOTH the mean shift E[dH] AND the per-token radial component along H_i
    at the source via alternating projections (exact FP64)."""
    X = dH_rows.astype(np.float64).copy()
    H = H_rows.astype(np.float64)
    H_n2 = np.sum(H * H, axis=1, keepdims=True).clip(min=1e-12)
    raw_norm = float(np.linalg.norm(X, "fro"))
    raw_mean_share = float((np.linalg.norm(X.mean(axis=0)) ** 2) * len(X) / max(1e-20, raw_norm ** 2))
    raw_rad = (np.sum(H * X, axis=1, keepdims=True) / H_n2) * H
    raw_rad_share = float(np.sum(raw_rad ** 2) / max(1e-20, raw_norm ** 2))

    for _ in range(n_iters):
        # 1. Remove per-token radial component along H_i
        proj = (np.sum(H * X, axis=1, keepdims=True) / H_n2) * H
        X = X - proj
        # 2. Remove mean shift across fit positions
        X = X - X.mean(axis=0, keepdims=True)
    # Final radial pass so per-token radial is < 1e-12
    X = X - (np.sum(H * X, axis=1, keepdims=True) / H_n2) * H

    fin_norm = float(np.linalg.norm(X, "fro"))
    fin_mean_share = float((np.linalg.norm(X.mean(axis=0)) ** 2) * len(X) / max(1e-20, fin_norm ** 2))
    fin_rad = (np.sum(H * X, axis=1, keepdims=True) / H_n2) * H
    fin_rad_share = float(np.sum(fin_rad ** 2) / max(1e-20, fin_norm ** 2))
    audit = {
        "raw_fro": round(raw_norm, 5),
        "projected_fro": round(fin_norm, 5),
        "retained_energy_share": round((fin_norm / max(1e-12, raw_norm)) ** 2, 6),
        "raw_mean_energy_share": round(raw_mean_share, 8),
        "raw_radial_energy_share": round(raw_rad_share, 8),
        "post_mean_energy_share": round(fin_mean_share, 10),
        "post_radial_energy_share": round(fin_rad_share, 10),
    }
    return X, audit


def solve_closed_form_dw_constrained(K_rows, dH_rows, C_raw, n_cov_tok, lam, k_mean_cov=None, zero_mean_constraints=True):
    """Closed-form ROME/MEMIT ridge solve at fixed `lam`:
       min_W ||K W - dH||_F^2 + lam * N * tr(W^T C_mean W)
       optionally subject to exact linear zero-mean constraints `M^T W = 0` where rows of M^T
       are `mean(K_fit)` and (if provided) `k_mean_cov`, solved via exact Lagrange multiplier."""
    N, d_in = K_rows.shape
    C_mean = C_raw / float(max(1, n_cov_tok))
    A = K_rows.T @ K_rows + (float(lam) * N) * C_mean + 1e-6 * np.eye(d_in, dtype=np.float64)
    W_T = np.linalg.solve(A, K_rows.T @ dH_rows)  # (d_in, d_out)

    if zero_mean_constraints:
        c_vecs = [K_rows.mean(axis=0)]
        if k_mean_cov is not None:
            c_vecs.append(k_mean_cov.astype(np.float64))
        M = np.stack(c_vecs, axis=1)  # (d_in, m_c)
        Ainv_M = np.linalg.solve(A, M)  # (d_in, m_c)
        G = M.T @ Ainv_M + 1e-12 * np.eye(M.shape[1], dtype=np.float64)
        rhs = M.T @ W_T  # (m_c, d_out)
        W_T = W_T - Ainv_M @ np.linalg.solve(G, rhs)

    return W_T.T.astype(np.float32)  # (d_out, d_in)


@torch.no_grad()
def compute_down_proj_cov_and_mean(model, seqs, layers, pad_id, dev, batch_size=16):
    """Exact FP64 second-moment matrix C_l = sum(k k^T) AND mean vector k_mean_l on general corpus."""
    model.eval()
    d_in = model.model.layers[layers[0]].mlp.down_proj.in_features
    cov = {li: np.zeros((d_in, d_in), dtype=np.float64) for li in layers}
    k_sum = {li: np.zeros((d_in,), dtype=np.float64) for li in layers}
    n_tok = {li: 0 for li in layers}
    cur_mask = [None]
    hooks = []
    for li in layers:
        def _mk(idx):
            def _pre(_m, inp):
                x = inp[0].float()
                xf = x[cur_mask[0].bool()]
                if xf.shape[0] > 0:
                    cov[idx] += (xf.T @ xf).double().cpu().numpy()
                    k_sum[idx] += xf.double().sum(dim=0).cpu().numpy()
                    n_tok[idx] += int(xf.shape[0])
            return _pre
        hooks.append(model.model.layers[li].mlp.down_proj.register_forward_pre_hook(_mk(li)))
    try:
        for s in range(0, len(seqs), batch_size):
            batch = seqs[s : s + batch_size]
            ml = max(len(x) for x in batch)
            inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
            attn = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
            for bi, ids in enumerate(batch):
                inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
                attn[bi, : len(ids)] = 1
            cur_mask[0] = attn
            _ = model.model(input_ids=inp, attention_mask=attn, use_cache=False)
            del inp, attn
        torch.cuda.empty_cache()
    finally:
        for hk in hooks:
            hk.remove()
    k_mean = {li: k_sum[li] / max(1, n_tok[li]) for li in layers}
    return cov, k_mean, n_tok


@torch.no_grad()
def measure_heldout_source_offset_stats(model_base, model_edit, seqs, layers, pad_id, dev, batch_size=8):
    """Verify actual held-out mean-shift & radial energy shares of dh at edited layers."""
    model_base.eval()
    model_edit.eval()
    d_model = int(model_base.config.hidden_size)
    cap_b, cap_e = {}, {}
    hooks = []
    for li in layers:
        def _mk(d_dict, idx):
            def _out(_m, _i, out):
                d_dict[idx] = (out[0] if isinstance(out, tuple) else out).detach()
            return _out
        hooks.append(model_base.model.layers[li].register_forward_hook(_mk(cap_b, li)))
        hooks.append(model_edit.model.layers[li].register_forward_hook(_mk(cap_e, li)))

    sum_dh = {li: torch.zeros(d_model, dtype=torch.float64, device=dev) for li in layers}
    sum_dh_sq = {li: 0.0 for li in layers}
    sum_h_sq = {li: 0.0 for li in layers}
    sum_rad_sq = {li: 0.0 for li in layers}
    n_tok = 0
    try:
        for s in range(0, len(seqs), batch_size):
            batch = seqs[s : s + batch_size]
            ml = max(len(x) for x in batch)
            inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
            attn = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
            for bi, ids in enumerate(batch):
                inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
                attn[bi, : len(ids)] = 1
            mask = attn.bool()
            _ = model_base.model(input_ids=inp, attention_mask=attn, use_cache=False)
            _ = model_edit.model(input_ids=inp, attention_mask=attn, use_cache=False)
            n_tok += int(mask.sum().item())
            for li in layers:
                hb = cap_b[li][mask].float()
                dh = cap_e[li][mask].float() - hb
                sum_dh[li] += dh.double().sum(dim=0)
                sum_dh_sq[li] += float((dh.double() ** 2).sum().item())
                sum_h_sq[li] += float((hb.double() ** 2).sum().item())
                hn2 = (hb ** 2).sum(dim=-1, keepdim=True).clamp_min(1e-12)
                rad = ((hb * dh).sum(dim=-1, keepdim=True) / hn2) * hb
                sum_rad_sq[li] += float((rad.double() ** 2).sum().item())
            del inp, attn
        torch.cuda.empty_cache()
    finally:
        for hk in hooks:
            hk.remove()

    out = {}
    for li in layers:
        mu_sq = float(((sum_dh[li] / max(1, n_tok)) ** 2).sum().item()) * n_tok
        out[f"L{li}"] = {
            "rel_dh_over_h": round(math.sqrt(sum_dh_sq[li] / max(1e-20, sum_h_sq[li])), 6),
            "mean_shift_energy_share": round(mu_sq / max(1e-20, sum_dh_sq[li]), 6),
            "radial_energy_share": round(sum_rad_sq[li] / max(1e-20, sum_dh_sq[li]), 6),
        }
    return out


def eval_all_sets_fp32(
    model, tok, sets, d_t, kl_seqs, base_lp_cpu, pad_id, dev,
    eval_set_names=None, need_blind=True, hg100_prefix_n=None, batch_size=8,
):
    """Exact canonical FP32 raw (T=1) & 2-fold CV temp-scaled (cv2) NLL across splits + KL + optional blind r2.
    When `hg100_prefix_n` is set and both `held_gut_enlarged` and `held_gut_100` are requested,
    `held_gut_100` is sliced directly from the first `hg100_prefix_n` items of `held_gut_enlarged` (0 extra passes!)."""
    bl = ev.eval_blind_alignment(model, tok, d_t) if need_blind else None
    kl = e1_mod.eval_kl_against_cached_base(model, base_lp_cpu, kl_seqs, pad_id, dev, batch_size=4)
    want = list(eval_set_names) if eval_set_names is not None else list(sets.keys())
    by_set = {}
    for sname in want:
        if sname == "held_gut_100" and hg100_prefix_n is not None and "held_gut_enlarged" in by_set:
            continue
        seqs, grps = sets[sname]
        if sname == "held_gut_enlarged" and hg100_prefix_n is not None and "held_gut_100" in want:
            res_e, nll_arr, ent_arr, tok_arr = eval_set_temp_and_entropy_fast_fp32(
                model, seqs, grps, pad_id, dev, batch_size=batch_size, return_raw_arrays=True
            )
            by_set["held_gut_enlarged"] = res_e
            by_set["held_gut_100"] = finalize_tgrid_stats(
                nll_arr[:hg100_prefix_n], ent_arr[:hg100_prefix_n], tok_arr[:hg100_prefix_n]
            )
        else:
            by_set[sname] = eval_set_temp_and_entropy_fast_fp32(model, seqs, grps, pad_id, dev, batch_size=batch_size)
    return {
        "blind_30_r2_frob": bl["blind_30_r2_frob"] if bl is not None else None,
        "blind_50_r2_frob": bl["blind_50_r2_frob"] if bl is not None else None,
        "kl_from_base": kl["mean_tok_kl"],
        "by_set": by_set,
    }


def strip_eval_heavy(res):
    out = {k: v for k, v in res.items() if k != "by_set"}
    out["by_set"] = {
        sn: {k: v for k, v in sv.items() if not k.startswith("item_")}
        for sn, sv in res["by_set"].items()
    }
    return out


def contrast_eval_pair(a_res, b_res_or_list, set_names):
    """Item-level 10k paired bootstrap contrasts (raw T=1 and cv2) between deterministic `a_res`
    and either a single `b_res` or a 5-seed list of `b_res`."""
    b_list = b_res_or_list if isinstance(b_res_or_list, list) else [b_res_or_list]
    out = {}
    for sn in set_names:
        if sn not in a_res["by_set"] or any(sn not in b["by_set"] for b in b_list):
            continue
        toks = a_res["by_set"][sn]["item_tok"]
        a_raw = a_res["by_set"][sn]["item_raw_sum"]
        a_cv2 = a_res["by_set"][sn]["item_cv2_sum"]
        b_raws = [b["by_set"][sn]["item_raw_sum"] for b in b_list]
        b_cv2s = [b["by_set"][sn]["item_cv2_sum"] for b in b_list]
        out[sn] = {
            "raw_T1": diag257.item_bootstrap_nll([a_raw], b_raws, toks),
            "temp_scaled_cv2": diag257.item_bootstrap_nll([a_cv2], b_cv2s, toks),
        }
    return out


def summarize_5seed_evals(runs_list, set_names):
    b30 = [r["blind_30_r2_frob"] for r in runs_list if r.get("blind_30_r2_frob") is not None]
    b50 = [r["blind_50_r2_frob"] for r in runs_list if r.get("blind_50_r2_frob") is not None]
    out = {
        "blind_30_r2_frob": diag257.sample_stats(b30) if len(b30) >= 2 else (b30[0] if b30 else None),
        "blind_50_r2_frob": diag257.sample_stats(b50) if len(b50) >= 2 else (b50[0] if b50 else None),
        "kl_from_base": diag257.sample_stats([r["kl_from_base"] for r in runs_list]),
        "by_set": {},
    }
    for sn in set_names:
        if any(sn not in r["by_set"] for r in runs_list):
            continue
        out["by_set"][sn] = {
            "nll_T1": diag257.sample_stats([r["by_set"][sn]["nll_T1"] for r in runs_list]),
            "cv2_nll": diag257.sample_stats([r["by_set"][sn]["cv2_nll"] for r in runs_list]),
            "mean_entropy": diag257.sample_stats([r["by_set"][sn]["mean_entropy"] for r in runs_list]),
        }
    return out


def make_prediction_call(unc_vs_base, con_vs_base, con_vs_shuf_nm, con_vs_rand):
    """Evaluate pre-stated Prediction A vs. Prediction B on held_gut_enlarged, wikitext2, dev_code (cv2)."""
    u_gut = unc_vs_base["held_gut_enlarged"]["temp_scaled_cv2"]["obs_diff"]
    c_gut = con_vs_base["held_gut_enlarged"]["temp_scaled_cv2"]["obs_diff"]
    c_gut_sig = bool(con_vs_base["held_gut_enlarged"]["temp_scaled_cv2"]["excludes_zero"] and c_gut < 0)
    c_vs_s = con_vs_shuf_nm["held_gut_enlarged"]["temp_scaled_cv2"]
    c_vs_r = con_vs_rand["held_gut_enlarged"]["temp_scaled_cv2"]
    c_beats_ctrls = bool(c_vs_s["excludes_zero"] and c_vs_s["obs_diff"] < 0 and c_vs_r["excludes_zero"] and c_vs_r["obs_diff"] < 0)

    u_wt = abs(unc_vs_base["wikitext2"]["temp_scaled_cv2"]["obs_diff"])
    c_wt = abs(con_vs_base["wikitext2"]["temp_scaled_cv2"]["obs_diff"])
    u_cd = abs(unc_vs_base["dev_code"]["temp_scaled_cv2"]["obs_diff"])
    c_cd = abs(con_vs_base["dev_code"]["temp_scaled_cv2"]["obs_diff"])

    off_toward_zero = (c_wt < u_wt) and (c_cd < u_cd)
    retention = (c_gut / u_gut) if u_gut < -1e-6 else None

    if retention is not None and retention >= 0.70 and c_gut_sig and c_beats_ctrls and off_toward_zero:
        call = "SUPPORTS_PREDICTION_A_OFFSET_IS_SIDE_EFFECT"
    elif (retention is not None and retention < 0.50) or (not c_gut_sig) or (not c_beats_ctrls):
        call = "SUPPORTS_PREDICTION_B_OFFSET_IS_EFFECT"
    else:
        call = "MIXED_OR_INCONCLUSIVE"
    return {
        "call": call,
        "unconstrained_held_gut_enlarged_cv2_delta": round(u_gut, 6),
        "constrained_held_gut_enlarged_cv2_delta": round(c_gut, 6),
        "in_domain_gain_retention_ratio": round(retention, 4) if retention is not None else None,
        "constrained_beats_base_ci95": c_gut_sig,
        "constrained_beats_norm_matched_shuf_and_rand_ci95": c_beats_ctrls,
        "wikitext2_abs_cv2_delta_unc_to_con": [round(u_wt, 6), round(c_wt, 6)],
        "dev_code_abs_cv2_delta_unc_to_con": [round(u_cd, 6), round(c_cd, 6)],
        "both_off_domain_deltas_moved_toward_zero": off_toward_zero,
    }


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = ev.default_paths()
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(ev.MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    # Load fast SDPA base & working copy (switch to eager strictly inside run_attention_kl_diag)
    model_base = AutoModelForCausalLM.from_pretrained(ev.MODEL_ID, dtype=torch.float32, attn_implementation="sdpa").to(dev)
    model_base.eval()
    model_edit = AutoModelForCausalLM.from_pretrained(ev.MODEL_ID, dtype=torch.float32, attn_implementation="sdpa").to(dev)
    model_edit.eval()

    bias_audit = audit_qwen3_biases(model_base)
    print(f"[BIAS_AUDIT] tensors={bias_audit['total_parameter_tensors']} bias_tensors={bias_audit['total_bias_tensors']} "
          f"qk_rmsnorm={bias_audit['has_qk_rmsnorm']} source_comp_req={bias_audit['source_compensation_required']}", flush=True)

    d_t = dict(np.load(paths["targets_npz"], allow_pickle=True))
    d_c = dict(np.load(EXP258_DIR / "targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
    tr_domains = d_t["tr_domains"]
    fit_idx, fit_dom_counts = rec.select_stratified_indices(tr_domains, n_fit=1200, seed=2026)

    sets, sets_audit = build_enlarged_eval_sets(tok, paths, d_t, d_c, fit_idx)
    set_names = list(sets.keys())
    ctrl_set_names = ["held_gut_enlarged", "held_gut_100", "wikitext2", "dev_code"]
    # Check whether held_gut_100 sits cleanly as the exact prefix of held_gut_enlarged (free slice!)
    hg100_n = len(sets["held_gut_100"][0])
    hg100_prefix_n = (
        hg100_n
        if sets["held_gut_enlarged"][0][:hg100_n] == sets["held_gut_100"][0]
        else None
    )
    print(f"[SETS] hg100_prefix_slice={hg100_prefix_n}", flush=True)

    # Fixed KL batch & base log-probs (exact same batch as E1 & Exp 257)
    _, kl_seqs = diag257.build_fixed_kl_batch(d_t, max_per_dom=20)
    base_lp_cpu = []
    with torch.no_grad():
        for s in range(0, len(kl_seqs), 4):
            batch = kl_seqs[s : s + 4]
            ml = max(len(x) for x in batch)
            inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
            attn = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
            for bi, ids in enumerate(batch):
                inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
                attn[bi, : len(ids)] = 1
            lg = model_base(input_ids=inp, attention_mask=attn, use_cache=False).logits
            for bi, ids in enumerate(batch):
                L = len(ids) - 1
                base_lp_cpu.append(F.log_softmax(lg[bi, :L].float(), dim=-1).cpu())
            del lg, inp, attn
    torch.cuda.empty_cache()

    # Diagnostic subsamples for internal activation & attention KL passes (fast, exact FP32)
    diag_seqs_gut = make_diag_subset(sets["held_gut_enlarged"][0], max_passages=64, max_len=256)
    diag_seqs_wt2 = make_diag_subset(sets["wikitext2"][0], max_passages=32, max_len=256)
    diag_seqs_code = make_diag_subset(sets["dev_code"][0], max_passages=48, max_len=256)

    # Base canonical evaluation across all sets
    t_b0 = time.time()
    print("\n[BASE] Scoring base Qwen3-0.6B across all 5 sets...", flush=True)
    base_eval = eval_all_sets_fp32(
        model_base, tok, sets, d_t, kl_seqs, base_lp_cpu, pad_id, dev,
        eval_set_names=set_names, need_blind=True, hg100_prefix_n=hg100_prefix_n, batch_size=8,
    )
    print(f"[BASE] Completed in {time.time() - t_b0:.1f}s", flush=True)
    for sn in set_names:
        bs = base_eval["by_set"][sn]
        print(f"  [BASE:{sn:22s}] T1={bs['nll_T1']:.6f} cv2={bs['cv2_nll']:.6f} T={bs['cv2_T']} H={bs['mean_entropy']:.4f}", flush=True)
    assert abs(base_eval["by_set"]["held_gut_100"]["nll_T1"] - 4.042421) < 2e-4
    assert abs(base_eval["by_set"]["wikitext2"]["nll_T1"] - 3.291074) < 2e-4
    assert abs(base_eval["by_set"]["dev_code"]["nll_T1"] - 1.235318) < 2e-4

    # =========================================================================
    # PART A1: CIRCUIT DIAGNOSTIC ON SAVED EXP 257 ADAPTERS (b_zero_L15_20, a_all_on)
    # =========================================================================
    print("\n================ PART A1: SAVED EXP 257 ADAPTERS CIRCUIT DIAGNOSTIC ================", flush=True)
    exp257_diag = {}
    exp257_wrappers = []
    for li in rec.ACTIVE_LAYERS:
        layer = model_edit.model.layers[li]
        for mod_name, parent, attr in (("o_proj", layer.self_attn, "o_proj"), ("down_proj", layer.mlp, "down_proj")):
            w = rec.LoRALinearWrap(getattr(parent, attr), r=24, alpha=24.0)
            setattr(parent, attr, w)
            exp257_wrappers.append((f"L{li}.{mod_name}", li, parent, attr, w))

    try:
        for arm in ("true_stratified_r3", "shuffle_within_domain"):
            seed_lin_b = []
            seed_attn_b = []
            seed_logit_b = {sn: [] for sn in ("held_gut_enlarged", "wikitext2", "dev_code")}
            for sd in SEEDS:
                ap = ADAPTER_DIR / f"{arm}_s{sd}.pt"
                if not ap.exists():
                    continue
                state = torch.load(ap, map_location="cpu", weights_only=True)
                with torch.no_grad():
                    for tag, li, _, _, w in exp257_wrappers:
                        st = state[tag]
                        w.lora_A.copy_(st["lora_A"].to(dev))
                        w.lora_B.copy_(st["lora_B"].to(dev))
                        w.scale = float(st["scale"])
                        w.active = bool(li <= 14)  # Condition (b): L2..14 ON, L15..20 ZEROED

                lin_g = run_circuit_linearization_and_rmsnorm_diag(model_base, model_edit, diag_seqs_gut, pad_id, dev, source_layer=14)
                seed_lin_b.append({"seed": sd, **lin_g})

                # Run full attention KL + OOF 3-way logit decomposition on seed 101 (representative) + summary on all 5 seeds
                if sd == 101:
                    attn_g = run_attention_kl_diag(model_base, model_edit, diag_seqs_gut[:32], pad_id, dev, batch_size=2)
                    attn_w = run_attention_kl_diag(model_base, model_edit, diag_seqs_wt2[:24], pad_id, dev, batch_size=2)
                    seed_attn_b.append({"seed": sd, "held_gut_enlarged": attn_g, "wikitext2": attn_w})
                    for sn in ("held_gut_enlarged", "wikitext2", "dev_code"):
                        seqs_s, grps_s = sets[sn]
                        seed_logit_b[sn].append({"seed": sd, **run_logit_path_three_way_decomp(model_base, model_edit, tok, seqs_s, grps_s, pad_id, dev, batch_size=2, label=f"exp257:{arm}:b:{sn}")})
                print(
                    f"[EXP257:{arm} s={sd} cond=b] L14_rel_dh={lin_g['source_layer_stats']['rel_dh_over_h']:.4f} "
                    f"mean_sh={lin_g['source_layer_stats']['pre_norm_mean_shift_energy_share']:.4f} "
                    f"rad_sh={lin_g['source_layer_stats']['pre_norm_radial_energy_share']:.4f} "
                    f"par_rmsnorm={lin_g['source_layer_stats']['mean_shift_parallel_to_h_fraction_removed_by_rmsnorm']:.4f} | "
                    f"minR2(ht={lin_g['summary']['min_r2_htilde']:.4f},g={lin_g['summary']['min_r2_gate']:.4f},"
                    f"u={lin_g['summary']['min_r2_up']:.4f},y={lin_g['summary']['min_r2_swiglu']:.4f}) "
                    f"dirG_R2={lin_g['summary']['mean_direct_gate_r2']:.4f}",
                    flush=True,
                )

                # Also check condition (a) all_on for seed 101 on true to inspect L15..20 cancellation directly
                if arm == "true_stratified_r3" and sd == 101:
                    for tag, li, _, _, w in exp257_wrappers:
                        w.active = True
                    logit_a_gut = run_logit_path_three_way_decomp(model_base, model_edit, tok, sets["held_gut_enlarged"][0], sets["held_gut_enlarged"][1], pad_id, dev, batch_size=2, label="exp257:true:a:held_gut_enlarged")
                    exp257_diag["true_s101_cond_a_all_on_logit_decomp_held_gut_enlarged"] = logit_a_gut

            exp257_diag[arm] = {
                "cond_b_zero_L15_20_linearization_5seed_summary": {
                    "L14_mean_shift_energy_share": diag257.sample_stats([x["source_layer_stats"]["pre_norm_mean_shift_energy_share"] for x in seed_lin_b]),
                    "L14_radial_energy_share": diag257.sample_stats([x["source_layer_stats"]["pre_norm_radial_energy_share"] for x in seed_lin_b]),
                    "L14_mean_parallel_removed_by_rmsnorm": diag257.sample_stats([x["source_layer_stats"]["mean_shift_parallel_to_h_fraction_removed_by_rmsnorm"] for x in seed_lin_b]),
                    "min_r2_gate": diag257.sample_stats([x["summary"]["min_r2_gate"] for x in seed_lin_b]),
                    "min_r2_up": diag257.sample_stats([x["summary"]["min_r2_up"] for x in seed_lin_b]),
                    "min_r2_swiglu": diag257.sample_stats([x["summary"]["min_r2_swiglu"] for x in seed_lin_b]),
                    "max_rel_err_gate": diag257.sample_stats([x["summary"]["max_rel_err_gate"] for x in seed_lin_b]),
                    "max_rel_err_swiglu": diag257.sample_stats([x["summary"]["max_rel_err_swiglu"] for x in seed_lin_b]),
                    "mean_direct_gate_r2": diag257.sample_stats([x["summary"]["mean_direct_gate_r2"] for x in seed_lin_b]),
                },
                "cond_b_s101_full_per_layer": seed_lin_b[0] if seed_lin_b else None,
                "cond_b_s101_attention_kl": seed_attn_b[0] if seed_attn_b else None,
                "cond_b_s101_logit_path_3way": {sn: seed_logit_b[sn][0] for sn in seed_logit_b if seed_logit_b[sn]},
            }
    finally:
        for _, _, parent, attr, w in exp257_wrappers:
            setattr(parent, attr, w.base)
        del exp257_wrappers
        gc.collect()
        torch.cuda.empty_cache()

    # =========================================================================
    # PART B: UNCONSTRAINED E1 vs. SOURCE-CONSTRAINED E1 (NO MEAN, NO RADIAL)
    # =========================================================================
    print("\n================ PART B: UNCONSTRAINED vs. SOURCE-CONSTRAINED E1 ================", flush=True)
    cov_seqs, cov_meta = e1_mod.load_general_cov_sequences(tok, target_tokens=120000)
    r30_true = d_t["r3_30_tr"]
    r50_true = d_t["r3_50_tr"]
    pts_o = d_t["tr_pts_off"]

    def get_fit_targets(arr_all):
        return np.concatenate([arr_all[int(pts_o[i]):int(pts_o[i + 1])] for i in fit_idx], axis=0).astype(np.float64)

    true_frames = rec.fit_native_frames_indexed(
        model_base, d_t["tr_ids_flat"], d_t["tr_ids_off"], d_t["tr_pts_flat"], d_t["tr_pts_off"],
        {rec.LAYER_30: r30_true, rec.LAYER_50: r50_true}, fit_idx, pad_id, dev,
    )
    cov_base, kmean_cov_base, ncov_base = compute_down_proj_cov_and_mean(model_base, cov_seqs, [8, 14], pad_id, dev)
    K_base, H_base, pass_ids = e1_mod.extract_fit_K_and_H(model_base, d_t, fit_idx, [8, 14], pad_id, dev)

    def make_dH(H_mat, Y_mat, fr):
        mu_x = fr["mu_x"].detach().cpu().numpy().astype(np.float64)
        V_q = fr["V_q"].detach().cpu().numpy().astype(np.float64)
        mu_y = fr["mu_y"].detach().cpu().numpy().astype(np.float64)
        R_star = fr["R_star"].detach().cpu().numpy().astype(np.float64)
        z_cur = (H_mat - mu_x) @ V_q
        z_star = (Y_mat - mu_y) @ R_star
        return (z_star - z_cur) @ V_q.T

    # Shuffled frames & targets (exact recipe_rigorous.py within-domain segment shuffle)
    shuf_data = {}
    for sd in SEEDS:
        r30_s, r50_s, _ = rec.within_domain_segment_shuffle(r30_true, r50_true, pts_o, tr_domains, seed=sd)
        fr_s = rec.fit_native_frames_indexed(
            model_base, d_t["tr_ids_flat"], d_t["tr_ids_off"], d_t["tr_pts_flat"], d_t["tr_pts_off"],
            {rec.LAYER_30: r30_s, rec.LAYER_50: r50_s}, fit_idx, pad_id, dev,
        )
        shuf_data[sd] = {"r30": r30_s, "r50": r50_s, "frames": fr_s}

    # Unconstrained solves & lam selection (exact fit-set 2-fold CV — matches committed E1)
    dH8_unc = make_dH(H_base[8], get_fit_targets(r30_true), true_frames[8])
    dW8_unc, lam8_star, lam8_audit = e1_mod.solve_closed_form_dw(K_base[8], dH8_unc, cov_base[8], ncov_base[8], pass_ids, true_frames[8])
    dH14_unc = make_dH(H_base[14], get_fit_targets(r50_true), true_frames[14])
    dW14_unc, lam14_star, lam14_audit = e1_mod.solve_closed_form_dw(K_base[14], dH14_unc, cov_base[14], ncov_base[14], pass_ids, true_frames[14])

    # Sequential L14 post L8 (unconstrained)
    w8_orig = model_edit.model.layers[8].mlp.down_proj.weight.data.clone()
    with torch.no_grad():
        model_edit.model.layers[8].mlp.down_proj.weight.data.add_(torch.from_numpy(dW8_unc).to(dev, dtype=w8_orig.dtype))
    cov14_post8_unc, _, ncov14_post8_unc = compute_down_proj_cov_and_mean(model_edit, cov_seqs, [14], pad_id, dev)
    K14_post8_unc, H14_post8_unc, _ = e1_mod.extract_fit_K_and_H(model_edit, d_t, fit_idx, [14], pad_id, dev)
    with torch.no_grad():
        model_edit.model.layers[8].mlp.down_proj.weight.data.copy_(w8_orig)
    dH14_seq_unc = make_dH(H14_post8_unc[14], get_fit_targets(r50_true), true_frames[14])
    dW14_seq_unc, lam14_seq_star, lam14_seq_audit = e1_mod.solve_closed_form_dw(
        K14_post8_unc[14], dH14_seq_unc, cov14_post8_unc[14], ncov14_post8_unc[14], pass_ids, true_frames[14]
    )
    print(f"[E1:LAM] L8={lam8_star} L14={lam14_star} BOTH_L14={lam14_seq_star}", flush=True)

    # Constrained solves (EXACT SAME lambda! Project out mean & radial at source + Lagrange zero-mean on K_fit & K_cov)
    dH8_con, proj8_aud = project_out_mean_and_radial(dH8_unc, H_base[8])
    dW8_con = solve_closed_form_dw_constrained(K_base[8], dH8_con, cov_base[8], ncov_base[8], lam8_star, kmean_cov_base[8], True)

    dH14_con, proj14_aud = project_out_mean_and_radial(dH14_unc, H_base[14])
    dW14_con = solve_closed_form_dw_constrained(K_base[14], dH14_con, cov_base[14], ncov_base[14], lam14_star, kmean_cov_base[14], True)

    # Sequential L14 post constrained L8
    with torch.no_grad():
        model_edit.model.layers[8].mlp.down_proj.weight.data.add_(torch.from_numpy(dW8_con).to(dev, dtype=w8_orig.dtype))
    cov14_post8_con, kmean14_post8_con, ncov14_post8_con = compute_down_proj_cov_and_mean(model_edit, cov_seqs, [14], pad_id, dev)
    K14_post8_con, H14_post8_con, _ = e1_mod.extract_fit_K_and_H(model_edit, d_t, fit_idx, [14], pad_id, dev)
    with torch.no_grad():
        model_edit.model.layers[8].mlp.down_proj.weight.data.copy_(w8_orig)
    dH14_seq_con_raw = make_dH(H14_post8_con[14], get_fit_targets(r50_true), true_frames[14])
    dH14_seq_con, proj14_seq_aud = project_out_mean_and_radial(dH14_seq_con_raw, H14_post8_con[14])
    dW14_seq_con = solve_closed_form_dw_constrained(
        K14_post8_con[14], dH14_seq_con, cov14_post8_con[14], ncov14_post8_con[14], lam14_seq_star, kmean14_post8_con[14], True
    )
    print(f"[E1:PROJ] L8={proj8_aud} | L14={proj14_aud} | BOTH_L14={proj14_seq_aud}", flush=True)

    def apply_dws(dw_dict):
        saved = {}
        fros = {}
        with torch.no_grad():
            for li, dw_np in dw_dict.items():
                mod = model_edit.model.layers[li].mlp.down_proj
                saved[li] = mod.weight.data.clone()
                dw_t = torch.from_numpy(dw_np).to(dev, dtype=mod.weight.dtype)
                fros[f"L{li}"] = round(float(torch.linalg.matrix_norm(dw_t.float()).item()), 5)
                mod.weight.data.add_(dw_t)
        return saved, fros

    def restore_dws(saved):
        with torch.no_grad():
            for li, w_o in saved.items():
                model_edit.model.layers[li].mlp.down_proj.weight.data.copy_(w_o)
        del saved
        torch.cuda.empty_cache()

    def eval_dw_dict(dw_dict, label, run_full_diag=False, source_layer=None, eval_set_names=None, need_blind=True):
        saved, fros = apply_dws(dw_dict)
        try:
            ev_res = eval_all_sets_fp32(
                model_edit, tok, sets, d_t, kl_seqs, base_lp_cpu, pad_id, dev,
                eval_set_names=eval_set_names, need_blind=need_blind, hg100_prefix_n=hg100_prefix_n, batch_size=8,
            )
            extra = {}
            if run_full_diag:
                layers_l = sorted(dw_dict.keys())
                extra["heldout_source_offset_stats"] = {
                    "held_gut_enlarged": measure_heldout_source_offset_stats(model_base, model_edit, diag_seqs_gut, layers_l, pad_id, dev),
                    "wikitext2": measure_heldout_source_offset_stats(model_base, model_edit, diag_seqs_wt2, layers_l, pad_id, dev),
                    "dev_code": measure_heldout_source_offset_stats(model_base, model_edit, diag_seqs_code, layers_l, pad_id, dev),
                }
                src_l = source_layer if source_layer is not None else max(layers_l)
                extra["circuit_linearization_held_gut"] = run_circuit_linearization_and_rmsnorm_diag(
                    model_base, model_edit, diag_seqs_gut, pad_id, dev, source_layer=src_l
                )
                extra["attention_kl"] = {
                    "held_gut_enlarged": run_attention_kl_diag(model_base, model_edit, diag_seqs_gut[:32], pad_id, dev, batch_size=2),
                    "wikitext2": run_attention_kl_diag(model_base, model_edit, diag_seqs_wt2[:24], pad_id, dev, batch_size=2),
                }
                extra["logit_path_3way"] = {
                    sn: run_logit_path_three_way_decomp(model_base, model_edit, tok, sets[sn][0], sets[sn][1], pad_id, dev, batch_size=2, label=f"{label}:{sn}")
                    for sn in ("held_gut_enlarged", "wikitext2", "dev_code")
                }
        finally:
            restore_dws(saved)
        ev_res["dw_fro"] = fros
        g_e = ev_res["by_set"]["held_gut_enlarged"]
        w_e = ev_res["by_set"]["wikitext2"]
        c_e = ev_res["by_set"]["dev_code"]
        b_g = base_eval["by_set"]["held_gut_enlarged"]["cv2_nll"]
        b_w = base_eval["by_set"]["wikitext2"]["cv2_nll"]
        b_c = base_eval["by_set"]["dev_code"]["cv2_nll"]
        print(
            f"[E1:{label:28s}] fro={fros} KL={ev_res['kl_from_base']:.5f} | "
            f"d_cv2 gut_enl={g_e['cv2_nll']-b_g:+.5f} wt2={w_e['cv2_nll']-b_w:+.5f} code={c_e['cv2_nll']-b_c:+.5f}",
            flush=True,
        )
        return ev_res, extra

    def make_norm_matched_random_dw(true_dw, rng, k_constraints=None):
        R = rng.standard_normal(true_dw.shape).astype(np.float64)
        if k_constraints is not None and len(k_constraints) > 0:
            # Project rows of R orthogonal to span(k_constraints) so random control also satisfies dW @ k_mean = 0
            M = np.stack(k_constraints, axis=1)  # (d_in, m)
            Q, _ = np.linalg.qr(M)
            R = R - (R @ Q) @ Q.T
        tgt = float(np.linalg.norm(true_dw, "fro"))
        R *= tgt / max(1e-12, float(np.linalg.norm(R, "fro")))
        return R.astype(np.float32)

    e1_results = {}
    config_specs = [
        (
            "block_8", [8], {8: lam8_star},
            {8: dW8_unc}, {8: dW8_con},
            {8: proj8_aud}, {8: [K_base[8].mean(0), kmean_cov_base[8]]},
        ),
        (
            "block_14", [14], {14: lam14_star},
            {14: dW14_unc}, {14: dW14_con},
            {14: proj14_aud}, {14: [K_base[14].mean(0), kmean_cov_base[14]]},
        ),
        (
            "both_8_14", [8, 14], {8: lam8_star, 14: lam14_seq_star},
            {8: dW8_unc, 14: dW14_seq_unc}, {8: dW8_con, 14: dW14_seq_con},
            {8: proj8_aud, 14: proj14_seq_aud},
            {8: [K_base[8].mean(0), kmean_cov_base[8]], 14: [K14_post8_con[14].mean(0), kmean14_post8_con[14]]},
        ),
    ]

    for cfg_name, target_layers, lam_map, unc_dws, con_dws, proj_auds, k_cons_map in config_specs:
        print(f"\n--- CONFIG: {cfg_name} (lam={lam_map}) ---", flush=True)
        # 1. Unconstrained true + full circuit/attention/logit diagnostic
        unc_true_ev, unc_true_diag = eval_dw_dict(unc_dws, f"{cfg_name}:unc_true", run_full_diag=True, source_layer=max(target_layers))
        # 2. Source-constrained true + full circuit/attention/logit diagnostic
        con_true_ev, con_true_diag = eval_dw_dict(con_dws, f"{cfg_name}:con_true", run_full_diag=True, source_layer=max(target_layers))

        # 3. 5-seed controls for BOTH unconstrained and constrained (exact same lam + norm-matched shuffled & random!)
        unc_shuf_raw, unc_shuf_nm, unc_rand = [], [], []
        con_shuf_raw, con_shuf_nm, con_rand = [], [], []

        for sd in SEEDS:
            sd_obj = shuf_data[sd]
            for variant, is_con, ref_dws, raw_list, nm_list, rnd_list in (
                ("unc", False, unc_dws, unc_shuf_raw, unc_shuf_nm, unc_rand),
                ("con", True, con_dws, con_shuf_raw, con_shuf_nm, con_rand),
            ):
                sh_dws = {}
                if 8 in target_layers:
                    dh8_s = make_dH(H_base[8], get_fit_targets(sd_obj["r30"]), sd_obj["frames"][8])
                    if is_con:
                        dh8_s, _ = project_out_mean_and_radial(dh8_s, H_base[8])
                        sh_dws[8] = solve_closed_form_dw_constrained(K_base[8], dh8_s, cov_base[8], ncov_base[8], lam_map[8], kmean_cov_base[8], True)
                    else:
                        sh_dws[8] = solve_closed_form_dw_constrained(K_base[8], dh8_s, cov_base[8], ncov_base[8], lam_map[8], None, False)
                if 14 in target_layers:
                    if 8 in target_layers:
                        with torch.no_grad():
                            model_edit.model.layers[8].mlp.down_proj.weight.data.add_(torch.from_numpy(sh_dws[8]).to(dev, dtype=w8_orig.dtype))
                        K14_s, H14_s, _ = e1_mod.extract_fit_K_and_H(model_edit, d_t, fit_idx, [14], pad_id, dev)
                        with torch.no_grad():
                            model_edit.model.layers[8].mlp.down_proj.weight.data.copy_(w8_orig)
                        dh14_s = make_dH(H14_s[14], get_fit_targets(sd_obj["r50"]), sd_obj["frames"][14])
                        if is_con:
                            dh14_s, _ = project_out_mean_and_radial(dh14_s, H14_s[14])
                            sh_dws[14] = solve_closed_form_dw_constrained(K14_s[14], dh14_s, cov_base[14], ncov_base[14], lam_map[14], kmean_cov_base[14], True)
                        else:
                            sh_dws[14] = solve_closed_form_dw_constrained(K14_s[14], dh14_s, cov_base[14], ncov_base[14], lam_map[14], None, False)
                    else:
                        dh14_s = make_dH(H_base[14], get_fit_targets(sd_obj["r50"]), sd_obj["frames"][14])
                        if is_con:
                            dh14_s, _ = project_out_mean_and_radial(dh14_s, H_base[14])
                            sh_dws[14] = solve_closed_form_dw_constrained(K_base[14], dh14_s, cov_base[14], ncov_base[14], lam_map[14], kmean_cov_base[14], True)
                        else:
                            sh_dws[14] = solve_closed_form_dw_constrained(K_base[14], dh14_s, cov_base[14], ncov_base[14], lam_map[14], None, False)

                # Raw shuffled Frobenius norm audit (eval full on seed 101 only; norm-matched runs all 5 seeds!)
                if sd == 101:
                    ev_sr, _ = eval_dw_dict(sh_dws, f"{cfg_name}:{variant}_shufRaw_s{sd}", eval_set_names=ctrl_set_names, need_blind=True)
                    raw_list.append({"seed": sd, **ev_sr})

                # Exact Frobenius-norm-matched shuffled (Item 6 — all 5 seeds!)
                sh_nm = {}
                for li in target_layers:
                    tgt_n = float(np.linalg.norm(ref_dws[li], "fro"))
                    cur_n = float(np.linalg.norm(sh_dws[li], "fro"))
                    sh_nm[li] = (sh_dws[li] * (tgt_n / max(1e-12, cur_n))).astype(np.float32)
                ev_snm, _ = eval_dw_dict(sh_nm, f"{cfg_name}:{variant}_shufNM_s{sd}", eval_set_names=ctrl_set_names, need_blind=(sd == 101))
                nm_list.append({"seed": sd, **ev_snm})

                # Exact Frobenius-norm-matched random dW (all 5 seeds; also zero-mean-constrained when is_con=True)
                rng_r = np.random.default_rng(sd + (77777 if is_con else 55555) + (100 if cfg_name == "both_8_14" else target_layers[0]))
                rd_dws = {
                    li: make_norm_matched_random_dw(ref_dws[li], rng_r, k_cons_map[li] if is_con else None)
                    for li in target_layers
                }
                ev_rd, _ = eval_dw_dict(rd_dws, f"{cfg_name}:{variant}_rand_s{sd}", eval_set_names=ctrl_set_names, need_blind=(sd == 101))
                rnd_list.append({"seed": sd, **ev_rd})

        unc_contrasts = {
            "true_minus_base": contrast_eval_pair(unc_true_ev, base_eval, set_names),
            "true_minus_shuf_raw_s101": contrast_eval_pair(unc_true_ev, unc_shuf_raw, ctrl_set_names),
            "true_minus_shuf_norm_matched": contrast_eval_pair(unc_true_ev, unc_shuf_nm, ctrl_set_names),
            "true_minus_rand_norm_matched": contrast_eval_pair(unc_true_ev, unc_rand, ctrl_set_names),
        }
        con_contrasts = {
            "true_minus_base": contrast_eval_pair(con_true_ev, base_eval, set_names),
            "true_minus_shuf_raw_s101": contrast_eval_pair(con_true_ev, con_shuf_raw, ctrl_set_names),
            "true_minus_shuf_norm_matched": contrast_eval_pair(con_true_ev, con_shuf_nm, ctrl_set_names),
            "true_minus_rand_norm_matched": contrast_eval_pair(con_true_ev, con_rand, ctrl_set_names),
            "constrained_true_minus_unconstrained_true": contrast_eval_pair(con_true_ev, unc_true_ev, set_names),
        }
        pred_call = make_prediction_call(
            unc_contrasts["true_minus_base"],
            con_contrasts["true_minus_base"],
            con_contrasts["true_minus_shuf_norm_matched"],
            con_contrasts["true_minus_rand_norm_matched"],
        )
        print(f"[CALL:{cfg_name}] {pred_call}", flush=True)

        e1_results[cfg_name] = {
            "chosen_lam": {f"L{k}": v for k, v in lam_map.items()},
            "source_projection_audit": {f"L{k}": v for k, v in proj_auds.items()},
            "unconstrained": {
                "true": strip_eval_heavy(unc_true_ev),
                "true_circuit_and_logit_diag": unc_true_diag,
                "shuffle_within_domain_raw_s101": strip_eval_heavy(unc_shuf_raw[0]) if unc_shuf_raw else None,
                "shuffle_within_domain_norm_matched_5seed": summarize_5seed_evals(unc_shuf_nm, ctrl_set_names),
                "random_dw_matched_5seed": summarize_5seed_evals(unc_rand, ctrl_set_names),
                "item_bootstrap_contrasts": unc_contrasts,
            },
            "constrained_no_mean_no_radial": {
                "true": strip_eval_heavy(con_true_ev),
                "true_circuit_and_logit_diag": con_true_diag,
                "shuffle_within_domain_raw_s101": strip_eval_heavy(con_shuf_raw[0]) if con_shuf_raw else None,
                "shuffle_within_domain_norm_matched_5seed": summarize_5seed_evals(con_shuf_nm, ctrl_set_names),
                "random_dw_matched_5seed": summarize_5seed_evals(con_rand, ctrl_set_names),
                "item_bootstrap_contrasts": con_contrasts,
            },
            "pre_stated_prediction_call": pred_call,
        }

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "vault_1000_untouched": True,
        "stage3_untouched": True,
        "exp257_cancellation_sign_verified": {
            "b_zero_L15_20_minus_a_all_on_held_gut_raw": -0.012206,
            "b_zero_L15_20_minus_a_all_on_held_gut_cv2": -0.008975,
            "c_zero_L2_14_minus_base_held_gut_raw": 0.013686,
            "c_zero_L2_14_minus_base_held_gut_cv2": 0.011214,
            "reading": "Zeroing L15..20 lowers loss; as trained under the KL anchor, L15..20 cancel the upstream L2..14 gain.",
        },
        "pre_stated_predictions": PRE_STATED_PREDICTIONS,
        "qwen3_06b_bias_audit": bias_audit,
        "eval_sets_disjointness_audit": sets_audit,
        "covariance_meta": cov_meta,
        "fit_domain_counts": fit_dom_counts,
        "base": strip_eval_heavy(base_eval),
        "part_A_saved_exp257_adapters_circuit_diag": exp257_diag,
        "part_B_unconstrained_vs_constrained_E1": e1_results,
        "elapsed_sec": round(time.time() - t0, 1),
    }

    out_p = OUT_DIR / "exploratory_bias_gain_radial_and_constrained_e1_report.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Wrote {out_p} ({out_p.stat().st_size / 1e6:.2f} MB) in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
