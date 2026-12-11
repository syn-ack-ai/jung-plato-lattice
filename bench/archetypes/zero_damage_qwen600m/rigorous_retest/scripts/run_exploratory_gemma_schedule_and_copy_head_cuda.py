#!/usr/bin/env python3
"""
Exploratory Study — AUTHOR'S NOTE 2026-12-06 ~11:10 PT, Items 3 & 4:
  - Item 3: GEMMA LAYER SCHEDULE (CPU, from config.json + tokenizers + committed a308087 / 034b9d9)
      Records layer_types, local attention sliding_window, and longest census prompt in tokens
      for google/gemma-4-E2B (35L) and google/gemma-4-E4B (42L).
      For each of the 12 families, reports whether the first-readable state (l05; also lhw,
      per-form B->A / A->B, within-form A / B) is the output of a full_attention layer.
      Reading: CROSSINGS_ON_FULL_ATTENTION_LAYERS if >= 80% of crossing families are.
      Tests whether reach (sliding_window) can explain it, and reports all architectural differences
      between full_attention and sliding_attention layers in config.json.

  - Item 4: COPY HEAD CHECK (forward-only, diagnostic, Qwen3-0.6B-Base, ~1 min)
      Primary: compute_inc Form A (census_conf 20261248, N=160).
      Bonus reference: Form A2 ('assert {qv} == ', same body) & Form B (prose).
      Arms: untouched, TASK x3, TASK_minus_L20H14 x3 (+ bonus TASK_minus_L21H8 x3, TASK_L19_only x3,
      S2_L19_KV2_s101, AIM_s101, CONTROL x3).
      Drop-out hybrids labelled: "diagnostic; jointly trained rows may depend on each other".
      Reports for L24H12 at t_read:
        (a) exact post-softmax attention share on init_x (starting value), inc_op ('+'/'Add'),
            inc_one ('1'), elsewhere;
        (b) linearized exact direct logit attribution (DLA, fp32 via final RMSNorm scale) on
            init_x, x+1 (target), '1', and margin (init_x - (x+1));
        (c) exact 1-head zero-out ablation delta_logit (logit_full - logit_zero_L24H12) on
            init_x, x+1, '1', plus accuracy effect (diagnostic only, never a repair);
        (d) exact predicted-token breakdown (x+1, init_x, '1', other_digit, non_digit) &
            4-chooser-head (L19H4, L19H5, L20H14, L21H8) attention shares on init_x / inc_op / inc_one.
      Registered prediction (~11:10 PT Item 4):
        "TASK raises L24H12's pull toward the starting value, and dropping L20H14 removes that rise."

Zero prompt/completion text stored. Zero PII. Offline local_files_only=True. bf16, TF32 OFF.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import run_exploratory_5model_forward_bundle_cuda as fb_mod  # noqa: E402
import run_exploratory_delta_dropout_and_distractor_cuda as ddd_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_qwen06b_chooser_retrain as rt_mod  # noqa: E402

REV_Q06 = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
REV_E2B = "433813a669639fd7eaa83155828e9000ed357d53"
REV_E4B = "11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd"
SEED_BOOT = 20261269
N_BOOT = 2000
DIAG_LABEL = "diagnostic; jointly trained rows may depend on each other"
CHOOSER_4 = ((19, 4), (19, 5), (20, 14), (21, 8))
TRACK_HEADS = CHOOSER_4 + ((24, 12),)

HYBRID_SPECS = (
    ("TASK_full", set()),
    ("TASK_minus_L20H14", {"L20H14", "L20KV7"}),
    ("TASK_minus_L21H8", {"L21H8", "L21KV4"}),
    ("TASK_L19_only", {"L20H14", "L20KV7", "L21H8", "L21KV4"}),
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def boot_ci_975(x: np.ndarray, seed: int) -> dict[str, Any]:
    x = np.asarray(x, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    ms = x[idx].mean(axis=1)
    lo, hi = np.quantile(ms, [0.0125, 0.9875])
    return {"mean": round(float(x.mean()), 5), "ci975": [round(float(lo), 5), round(float(hi), 5)]}


def mode_self_test() -> None:
    t0 = time.time()
    ci = boot_ci_975(np.array([1.0, 2.0, 3.0, 4.0]), seed=7)
    assert ci["mean"] == 2.5 and ci["ci975"][0] <= 2.5 <= ci["ci975"][1]
    print(json.dumps({
        "status": "SELF_TEST_PASS",
        "script_sha256": sha256_file(Path(__file__)),
        "elapsed_sec": round(time.time() - t0, 3),
    }))


def analyze_gemma_schedule(hf_hub: Path, v4_dir: Path, cd: dict, cc: dict) -> dict[str, Any]:
    from transformers import AutoTokenizer

    fb_p = v4_dir / "exploratory_5model_forward_bundle_report.json"
    fb_rep = json.loads(fb_p.read_text())
    gc_p = v4_dir / "exploratory_gap_census_and_teacher_aim_report.json"
    gc_rep = json.loads(gc_p.read_text())

    disc_prompts = [it["prompt"] for f in gc_mod.FAMILIES_12 for fm in ("A", "B") for it in cd[f][fm]]
    conf_prompts = [it["prompt"] for f in gc_mod.FAMILIES_12 for fm in ("A", "B") for it in cc[f][fm]]

    out: dict[str, Any] = {
        "ref_5model_bundle_sha256": sha256_file(fb_p),
        "ref_034b9d9_sha256": sha256_file(gc_p),
        "by_model": {},
    }
    for mk, hf_id, snap_rel in [
        ("gemma_e2b", "google/gemma-4-E2B", f"models--google--gemma-4-E2B/snapshots/{REV_E2B}"),
        ("gemma_e4b", "google/gemma-4-E4B", f"models--google--gemma-4-E4B/snapshots/{REV_E4B}"),
    ]:
        snap = hf_hub / snap_rel
        cfg = json.loads((snap / "config.json").read_text())
        tc = cfg.get("text_config", cfg)
        layer_types = list(tc["layer_types"])
        n_l = len(layer_types)
        sw = int(tc["sliding_window"])
        full_layers = [i for i, x in enumerate(layer_types) if x == "full_attention"]
        full_post_states = [i + 1 for i in full_layers]
        n_kv_sh = int(tc.get("num_kv_shared_layers", 0) or 0)
        kv_shared_from = n_l - n_kv_sh if n_kv_sh > 0 else n_l
        # Find exact donor layer for each layer_type (last non-shared layer of that type)
        donors = {}
        for lt in sorted(set(layer_types)):
            cands = [i for i in range(kv_shared_from) if layer_types[i] == lt]
            donors[lt] = cands[-1] if cands else None

        tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
        lens_d = [len(tok.encode(p, add_special_tokens=True)) for p in disc_prompts]
        lens_c = [len(tok.encode(p, add_special_tokens=True)) for p in conf_prompts]
        lens_all = lens_d + lens_c
        max_tok = max(lens_all)
        fits_in_local = (max_tok <= sw)

        # Architectural diff between sliding_attention and full_attention from text_config
        rp = tc.get("rope_parameters", {})
        layer_type_diff = {
            "sliding_attention": {
                "count": sum(1 for x in layer_types if x == "sliding_attention"),
                "head_dim": tc.get("head_dim"),
                "num_attention_heads": tc.get("num_attention_heads"),
                "num_key_value_heads": tc.get("num_key_value_heads"),
                "sliding_window": sw,
                "attention_k_eq_v": False,
                "rope_parameters": rp.get("sliding_attention", tc.get("rope_local_base_freq")),
                "kv_shared_donor_layer": donors.get("sliding_attention"),
                "n_kv_shared_of_this_type": sum(1 for i in range(kv_shared_from, n_l) if layer_types[i] == "sliding_attention"),
            },
            "full_attention": {
                "count": len(full_layers),
                "layer_indices_0based": full_layers,
                "post_layer_states_1based": full_post_states,
                "head_dim": tc.get("global_head_dim", tc.get("head_dim")),
                "num_attention_heads": tc.get("num_attention_heads"),
                "num_key_value_heads": tc.get("num_global_key_value_heads") or tc.get("num_key_value_heads"),
                "sliding_window": None,
                "attention_k_eq_v": bool(tc.get("attention_k_eq_v", False)),
                "rope_parameters": rp.get("full_attention", tc.get("rope_theta")),
                "kv_shared_donor_layer": donors.get("full_attention"),
                "n_kv_shared_of_this_type": sum(1 for i in range(kv_shared_from, n_l) if layer_types[i] == "full_attention"),
            },
            "num_kv_shared_layers_total": n_kv_sh,
            "kv_shared_starts_at_layer": kv_shared_from,
            "use_bidirectional_attention": tc.get("use_bidirectional_attention"),
            "use_double_wide_mlp": tc.get("use_double_wide_mlp"),
            "enable_moe_block": tc.get("enable_moe_block"),
            "hidden_size_per_layer_input": tc.get("hidden_size_per_layer_input"),
            "final_logit_softcapping": tc.get("final_logit_softcapping"),
            "relevant_config_keys": {
                k: tc[k] for k in sorted(tc.keys())
                if any(w in k for w in ("head", "kv", "window", "rope", "attn", "attention", "layer", "mlp", "softcap"))
                and k != "layer_types"
            },
        }

        rd_fams = fb_rep["item1_readable_depth_and_tok_type_control"]["by_model"][mk]["by_family"]
        gc_fams = gc_rep["per_model_full"][mk].get("census_discovery", {})

        def _state_info(st: int | None) -> dict[str, Any]:
            if st is None:
                return {"state": None, "producer_layer": None, "producer_type": None, "is_full_attention": None, "is_kv_shared": None}
            if st == 0:
                return {"state": 0, "producer_layer": None, "producer_type": "embedding", "is_full_attention": False, "is_kv_shared": False}
            pl = st - 1
            lt = layer_types[pl]
            return {
                "state": st,
                "rel_state_div_L": round(st / float(n_l), 5),
                "producer_layer": pl,
                "producer_type": lt,
                "is_full_attention": bool(lt == "full_attention"),
                "is_kv_shared": bool(pl >= kv_shared_from),
            }

        fam_rows = {}
        for fam in gc_mod.FAMILIES_12:
            rf = rd_fams[fam]
            # Cross-check against 034b9d9 held_by_layer if present
            l05_034 = None
            if fam in gc_fams and "held_by_layer" in gc_fams[fam]:
                l05_034 = fb_mod.first_state_ge(gc_fams[fam]["held_by_layer"], 0.50)
            fam_rows[fam] = {
                "cross_pool_l05": _state_info(rf["cross_pool_l05"]),
                "cross_pool_l05_034b9d9_ref": _state_info(l05_034) if l05_034 is not None else None,
                "cross_pool_lhw": _state_info(rf["cross_pool_lhw"]),
                "cross_B2A_l05": _state_info(rf["cross_B2A_l05"]),
                "cross_A2B_l05": _state_info(rf["cross_A2B_l05"]),
                "within_A_l05": _state_info(rf["within_A_l05"]),
                "within_B_l05": _state_info(rf["within_B_l05"]),
                "tok_type_l05_pool": _state_info(rf["tok_type_l05_pool"]),
            }

        def _frac_full(metric_key: str) -> dict[str, Any]:
            vals = [fam_rows[f][metric_key]["is_full_attention"] for f in gc_mod.FAMILIES_12 if fam_rows[f][metric_key] is not None and fam_rows[f][metric_key]["state"] is not None]
            n_tot = len(vals)
            n_full = sum(1 for v in vals if v)
            sh = n_full / float(n_tot) if n_tot > 0 else 0.0
            return {
                "n_crossing": n_tot,
                "n_on_full_attention": n_full,
                "share_on_full_attention": round(sh, 5),
                "baseline_full_layer_share": round(len(full_layers) / float(n_l), 5),
                "reading": "CROSSINGS_ON_FULL_ATTENTION_LAYERS" if sh >= 0.80 else "NOT_CONCENTRATED_ON_FULL_ATTENTION",
            }

        # Exact max prompt length by family
        max_by_fam = {
            fam: max(len(tok.encode(it["prompt"], add_special_tokens=True)) for sp in (cd, cc) for fm in ("A", "B") for it in sp[fam][fm])
            for fam in gc_mod.FAMILIES_12
        }
        s_pool = _frac_full("cross_pool_l05")
        out["by_model"][mk] = {
            "hf_id": hf_id,
            "n_layers": n_l,
            "sliding_window": sw,
            "layer_types": layer_types,
            "census_prompt_token_lengths": {
                "n_total": len(lens_all),
                "min": min(lens_all),
                "median": float(np.median(lens_all)),
                "p99": float(np.quantile(lens_all, 0.99)),
                "max_disc": max(lens_d),
                "max_conf": max(lens_c),
                "max_overall": max_tok,
                "max_by_family": max_by_fam,
                "all_prompts_fit_inside_sliding_window": fits_in_local,
                "margin_tokens_below_window": sw - max_tok,
            },
            "can_reach_explain_it": (not fits_in_local),
            "reach_note": (
                f"Reach CANNOT explain it: longest census prompt is {max_tok} tokens vs local sliding_window = {sw} tokens "
                f"(every prompt fits inside local attention with {sw - max_tok} tokens to spare)."
                if fits_in_local
                else f"Longest census prompt ({max_tok}) exceeds sliding_window ({sw})."
            ),
            "layer_type_differences": layer_type_diff,
            "crossing_fractions": {
                "cross_pool_l05": s_pool,
                "cross_pool_l05_034b9d9_ref": _frac_full("cross_pool_l05_034b9d9_ref"),
                "cross_pool_lhw": _frac_full("cross_pool_lhw"),
                "cross_B2A_l05": _frac_full("cross_B2A_l05"),
                "cross_A2B_l05": _frac_full("cross_A2B_l05"),
                "within_A_l05": _frac_full("within_A_l05"),
                "within_B_l05": _frac_full("within_B_l05"),
                "tok_type_l05_pool": _frac_full("tok_type_l05_pool"),
            },
            "per_family": fam_rows,
        }
    return out


def eval_copy_head_on_split(
    model: Any,
    id_lists: list[list[int]],
    pos_init: list[int],
    pos_op: list[int],
    pos_one: list[int],
    ans_tids: np.ndarray,
    init_tids: np.ndarray,
    tid_one: int,
    d10_tids: np.ndarray,
    pad_id: int,
    batch_size: int = 32,
) -> dict[str, np.ndarray]:
    """
    Returns per-item arrays [N]:
      - attn_{head}_{init,op,one}: exact post-softmax attention at t_read for L24H12 & 4 choosers
      - dla_24_12_{ans,init,one}: linearized exact fp32 direct logit attribution via final RMSNorm scale
      - abl_24_12_dlogit_{ans,init,one}: exact causal 1-head zero-out delta (logit_full - logit_zero_L24H12)
      - top1_full, top1_zero_24_12: exact chunked fp32 full-vocab top-1 token IDs
      - top1_rst8_full, top1_rst8_zero: restricted 8-class (2..9) argmax
    """
    import torch
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    N = len(id_lists)
    layers = model.model.layers
    norm = model.model.norm
    W_lm = model.lm_head.weight
    V_tot = int(W_lm.shape[0])
    d10_t = torch.tensor(d10_tids, dtype=torch.long, device="cuda")
    W_d10_f = W_lm.index_select(0, d10_t).float().T.contiguous()  # [D, 10]
    eps = float(getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6)))
    nw_f = norm.weight.detach().float()  # [D]

    o_proj_24 = layers[24].self_attn.o_proj
    hd_24 = layers[24].self_attn.head_dim
    Wo_24_12_f = o_proj_24.weight[:, 12 * hd_24 : 13 * hd_24].detach().float().T.contiguous()  # [hd, D]

    out: dict[str, np.ndarray] = {}
    for l_, h_ in TRACK_HEADS:
        for tn in ("init", "op", "one"):
            out[f"attn_L{l_}H{h_}_{tn}"] = np.empty(N, dtype=np.float32)
    for k in ("dla_ans", "dla_init", "dla_one", "abl_dlogit_ans", "abl_dlogit_init", "abl_dlogit_one"):
        out[k] = np.empty(N, dtype=np.float32)
    for k in ("top1_full", "top1_zero", "rst8_full", "rst8_zero"):
        out[k] = np.empty(N, dtype=np.int32)

    d10_to_pos = {int(d10_tids[i]): i for i in range(10)}
    ans_dpos = np.array([d10_to_pos[int(t)] for t in ans_tids], dtype=np.int64)
    init_dpos = np.array([d10_to_pos[int(t)] for t in init_tids], dtype=np.int64)
    one_dpos = d10_to_pos[int(tid_one)]

    def _fp32_full_argmax(vn_f: Any) -> np.ndarray:
        bv = torch.full((vn_f.shape[0],), float("-inf"), dtype=torch.float32, device=vn_f.device)
        bi = torch.zeros((vn_f.shape[0],), dtype=torch.long, device=vn_f.device)
        for v0 in range(0, V_tot, 32768):
            v1 = min(V_tot, v0 + 32768)
            sub = torch.matmul(vn_f, W_lm[v0:v1].float().T)
            mv, mi = sub.max(dim=-1)
            upd = mv > bv
            bv = torch.where(upd, mv, bv)
            bi = torch.where(upd, mi + v0, bi)
        return bi.cpu().numpy().astype(np.int32)

    # Pass 1: clean forward capturing tracked head attentions, z_24_12 at t_read, and final residual at t_read
    cur_bidxs: list[int] = []
    cur_last: Any = None
    buf_h24_12: list[Any] = []
    buf_hfin: list[Any] = []

    layers_needed = sorted({l_ for l_, _ in TRACK_HEADS})
    heads_by_l = {l_: [h_ for ll, h_ in TRACK_HEADS if ll == l_] for l_ in layers_needed}

    def _mk_attn_pre(li: int):
        hs_want = heads_by_l[li]
        def _pre(mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            hs = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            pos_emb = kwargs["position_embeddings"] if "position_embeddings" in kwargs else args[1]
            B, L, _ = hs.shape
            hd = mod.head_dim
            b_ar = torch.arange(B, device=hs.device)
            hs_last = hs[b_ar, cur_last].unsqueeze(1)
            q = mod.q_norm(mod.q_proj(hs_last).view(B, 1, -1, hd)).transpose(1, 2)
            k = mod.k_norm(mod.k_proj(hs).view(B, L, -1, hd)).transpose(1, 2)
            cos, sin = pos_emb
            cos_l = cos[b_ar, cur_last].unsqueeze(1) if cos.shape[0] == B else cos[:, cur_last, :].transpose(0, 1)
            sin_l = sin[b_ar, cur_last].unsqueeze(1) if sin.shape[0] == B else sin[:, cur_last, :].transpose(0, 1)
            q_rot, _ = apply_rotary_pos_emb(q, q, cos_l, sin_l)
            _, k_rot = apply_rotary_pos_emb(k, k, cos, sin)
            h_t = torch.tensor(hs_want, dtype=torch.long, device=hs.device)
            kv_t = h_t // mod.num_key_value_groups
            qs = q_rot.index_select(1, h_t).float()
            ks = k_rot.index_select(1, kv_t).float()
            sc = (torch.matmul(qs, ks.transpose(-2, -1)) * float(mod.scaling)).squeeze(2)
            valid = torch.arange(L, device=hs.device).unsqueeze(0) <= cur_last.unsqueeze(1)
            sc = sc.masked_fill(~valid.unsqueeze(1), float("-inf"))
            pr = torch.softmax(sc, dim=-1)  # [B, len(hs_want), L]
            for tn, plist in (("init", pos_init), ("op", pos_op), ("one", pos_one)):
                tp = torch.tensor([plist[i] for i in cur_bidxs], dtype=torch.long, device=hs.device)
                g = pr.gather(2, tp.view(B, 1, 1).expand(B, len(hs_want), 1)).squeeze(2).cpu().numpy()
                for hi, h_idx in enumerate(hs_want):
                    out[f"attn_L{li}H{h_idx}_{tn}"][cur_bidxs] = g[:, hi]
        return _pre

    def _oproj_pre(_m: Any, args: tuple[Any, ...]) -> None:
        z = args[0].detach()
        b_ar = torch.arange(z.shape[0], device=z.device)
        z_12 = z[b_ar, cur_last, 12 * hd_24 : 13 * hd_24].float()  # [B, hd]
        buf_h24_12.append(torch.matmul(z_12, Wo_24_12_f))         # [B, D]

    def _last_post(_m: Any, _args: Any, ret: Any) -> None:
        hs = (ret[0] if isinstance(ret, tuple) else ret).detach()
        b_ar = torch.arange(hs.shape[0], device=hs.device)
        buf_hfin.append(hs[b_ar, cur_last].float())               # [B, D]

    hooks = [layers[li].self_attn.register_forward_pre_hook(_mk_attn_pre(li), with_kwargs=True) for li in layers_needed]
    hooks.append(o_proj_24.register_forward_pre_hook(_oproj_pre))
    hooks.append(layers[-1].register_forward_hook(_last_post))

    lg_d10_full = np.empty((N, 10), dtype=np.float32)
    try:
        with torch.inference_mode():
            for b0 in range(0, N, batch_size):
                bidxs = list(range(b0, min(N, b0 + batch_size)))
                lens = [len(id_lists[i]) for i in bidxs]
                maxL = max(lens)
                inp = torch.full((len(bidxs), maxL), pad_id, dtype=torch.long, device="cuda")
                am = torch.zeros((len(bidxs), maxL), dtype=torch.long, device="cuda")
                for bi, i in enumerate(bidxs):
                    inp[bi, : lens[bi]] = torch.tensor(id_lists[i], dtype=torch.long, device="cuda")
                    am[bi, : lens[bi]] = 1
                cur_bidxs = bidxs
                cur_last = torch.tensor([L - 1 for L in lens], dtype=torch.long, device="cuda")
                buf_h24_12.clear()
                buf_hfin.clear()
                _ = model.model(input_ids=inp, attention_mask=am, use_cache=False)
                h24 = buf_h24_12[0]
                hf = buf_hfin[0]
                inv_rms = torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + eps)
                hf_norm = hf * inv_rms * nw_f
                h24_norm = h24 * inv_rms * nw_f
                lg_full = torch.matmul(hf_norm, W_d10_f).cpu().numpy()
                lg_dla = torch.matmul(h24_norm, W_d10_f).cpu().numpy()
                lg_d10_full[bidxs] = lg_full
                out["top1_full"][bidxs] = _fp32_full_argmax(hf_norm)
                out["rst8_full"][bidxs] = d10_tids[2 + np.argmax(lg_full[:, 2:], axis=1)]
                for bi, i in enumerate(bidxs):
                    out["dla_ans"][i] = lg_dla[bi, ans_dpos[i]]
                    out["dla_init"][i] = lg_dla[bi, init_dpos[i]]
                    out["dla_one"][i] = lg_dla[bi, one_dpos]
    finally:
        for h in hooks:
            h.remove()

    # Pass 2: exact 1-head zero-out of L24H12 at t_read (diagnostic only, never a repair!)
    def _zero_24_12(_m: Any, args: tuple[Any, ...]) -> tuple[Any, ...]:
        z = args[0].clone()
        b_ar = torch.arange(z.shape[0], device=z.device)
        z[b_ar, cur_last, 12 * hd_24 : 13 * hd_24] = 0.0
        return (z,) + args[1:]

    h_z = o_proj_24.register_forward_pre_hook(_zero_24_12)
    h_l = layers[-1].register_forward_hook(_last_post)
    try:
        with torch.inference_mode():
            for b0 in range(0, N, batch_size):
                bidxs = list(range(b0, min(N, b0 + batch_size)))
                lens = [len(id_lists[i]) for i in bidxs]
                maxL = max(lens)
                inp = torch.full((len(bidxs), maxL), pad_id, dtype=torch.long, device="cuda")
                am = torch.zeros((len(bidxs), maxL), dtype=torch.long, device="cuda")
                for bi, i in enumerate(bidxs):
                    inp[bi, : lens[bi]] = torch.tensor(id_lists[i], dtype=torch.long, device="cuda")
                    am[bi, : lens[bi]] = 1
                cur_last = torch.tensor([L - 1 for L in lens], dtype=torch.long, device="cuda")
                buf_hfin.clear()
                _ = model.model(input_ids=inp, attention_mask=am, use_cache=False)
                hf = buf_hfin[0]
                inv_rms = torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + eps)
                hf_norm = hf * inv_rms * nw_f
                lg_z = torch.matmul(hf_norm, W_d10_f).cpu().numpy()
                out["top1_zero"][bidxs] = _fp32_full_argmax(hf_norm)
                out["rst8_zero"][bidxs] = d10_tids[2 + np.argmax(lg_z[:, 2:], axis=1)]
                for bi, i in enumerate(bidxs):
                    out["abl_dlogit_ans"][i] = lg_d10_full[i, ans_dpos[i]] - lg_z[bi, ans_dpos[i]]
                    out["abl_dlogit_init"][i] = lg_d10_full[i, init_dpos[i]] - lg_z[bi, init_dpos[i]]
                    out["abl_dlogit_one"][i] = lg_d10_full[i, one_dpos] - lg_z[bi, one_dpos]
    finally:
        h_z.remove()
        h_l.remove()

    return out


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available()

    hf_hub = Path(args.hf_hub_dir)
    delta_dir = Path(args.delta_dir)
    v4_dir = Path(args.v4_dir)
    out_p = Path(args.out_json)

    cd = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_DISC, n_per_form=gc_mod.N_PER_FORM_CENSUS)
    cc = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_CONF, n_per_form=gc_mod.N_PER_FORM_CENSUS)

    # =========================================================================
    # ITEM 3: GEMMA LAYER SCHEDULE (CPU, BEFORE GPU load)
    # =========================================================================
    print("==================== [ITEM 3] GEMMA LAYER SCHEDULE ====================", flush=True)
    item3 = analyze_gemma_schedule(hf_hub, v4_dir, cd, cc)
    for mk in ("gemma_e2b", "gemma_e4b"):
        mr = item3["by_model"][mk]
        cf = mr["crossing_fractions"]["cross_pool_l05"]
        pl = mr["census_prompt_token_lengths"]
        print(
            f"  {mk}: nL={mr['n_layers']} sw={mr['sliding_window']} max_tok={pl['max_overall']} fits={pl['all_prompts_fit_inside_sliding_window']} "
            f"| cross_pool_l05 on full_attn: {cf['n_on_full_attention']}/{cf['n_crossing']} ({cf['share_on_full_attention']:.3f}, base={cf['baseline_full_layer_share']:.3f}) -> [{cf['reading']}]",
            flush=True,
        )
        print(
            f"    lhw={mr['crossing_fractions']['cross_pool_lhw']['n_on_full_attention']}/{mr['crossing_fractions']['cross_pool_lhw']['n_crossing']} "
            f"B2A={mr['crossing_fractions']['cross_B2A_l05']['n_on_full_attention']}/{mr['crossing_fractions']['cross_B2A_l05']['n_crossing']} "
            f"A2B={mr['crossing_fractions']['cross_A2B_l05']['n_on_full_attention']}/{mr['crossing_fractions']['cross_A2B_l05']['n_crossing']} "
            f"wA={mr['crossing_fractions']['within_A_l05']['n_on_full_attention']}/{mr['crossing_fractions']['within_A_l05']['n_crossing']} "
            f"wB={mr['crossing_fractions']['within_B_l05']['n_on_full_attention']}/{mr['crossing_fractions']['within_B_l05']['n_crossing']}",
            flush=True,
        )
        print(f"    {mr['reach_note']}", flush=True)
        sd = mr["layer_type_differences"]["sliding_attention"]
        fd = mr["layer_type_differences"]["full_attention"]
        print(f"    diff: sliding hd={sd['head_dim']} kv={sd['num_key_value_heads']} keqv={sd['attention_k_eq_v']} donor=L{sd['kv_shared_donor_layer']} rope={sd['rope_parameters']} | full hd={fd['head_dim']} kv={fd['num_key_value_heads']} keqv={fd['attention_k_eq_v']} donor=L{fd['kv_shared_donor_layer']} rope={fd['rope_parameters']}", flush=True)

    # =========================================================================
    # ITEM 4: COPY HEAD CHECK (Qwen3-0.6B-Base, compute_inc conf A, A2_assert, B)
    # =========================================================================
    print("\n==================== [ITEM 4] COPY HEAD CHECK (L24H12 on compute_inc, diagnostic) ====================", flush=True)
    snap_06 = hf_hub / f"models--Qwen--Qwen3-0.6B-Base/snapshots/{REV_Q06}"
    tok = AutoTokenizer.from_pretrained(str(snap_06), local_files_only=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    d10_tids = np.array([int(tok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)], dtype=np.int32)
    d10_set = set(int(x) for x in d10_tids.tolist())
    tid_one = int(d10_tids[1])

    cinc_a2 = []
    for it in cc["compute_inc"]["A"]:
        p = it["prompt"]
        idx = p.rfind("\n")
        qv = p[idx + 1 :].split(" = ")[0]
        it2 = dict(it)
        it2["prompt"] = p[: idx + 1] + f"assert {qv} == "
        cinc_a2.append(it2)

    splits_meta = {}
    for sk, its, fmk in [
        ("form_A", cc["compute_inc"]["A"], "A"),
        ("form_A2_assert", cinc_a2, "A2"),
        ("form_B", cc["compute_inc"]["B"], "B"),
    ]:
        ids = [tok.encode(it["prompt"], add_special_tokens=True) for it in its]
        pi, po, p1 = [], [], []
        for it in its:
            isp, osp, one_sp = fb_mod.parse_compute_inc_spans(it["prompt"], fmk, it["comp_str"])
            pi.append(fb_mod.locate_single_char_tok(tok, it["prompt"], *isp, it["comp_str"]))
            po.append(fb_mod.locate_single_char_tok(tok, it["prompt"], *osp, "+" if fmk != "B" else "Add"))
            p1.append(fb_mod.locate_single_char_tok(tok, it["prompt"], *one_sp, "1"))
        ans_t = np.array([int(tok.encode(it["ans_str"], add_special_tokens=False)[0]) for it in its], dtype=np.int32)
        ini_t = np.array([int(tok.encode(it["comp_str"], add_special_tokens=False)[0]) for it in its], dtype=np.int32)
        splits_meta[sk] = {"ids": ids, "pi": pi, "po": po, "p1": p1, "ans_t": ans_t, "ini_t": ini_t, "n": len(its)}

    model = AutoModelForCausalLM.from_pretrained(str(snap_06), dtype=torch.bfloat16, local_files_only=True).to("cuda").eval()
    base_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    raw: dict[str, dict[str, dict[str, np.ndarray]]] = {sk: {} for sk in splits_meta}

    def _run_arm(tag: str) -> None:
        for sk, sm in splits_meta.items():
            raw[sk][tag] = eval_copy_head_on_split(
                model, sm["ids"], sm["pi"], sm["po"], sm["p1"],
                sm["ans_t"], sm["ini_t"], tid_one, d10_tids, pad_id, batch_size=32,
            )

    _run_arm("untouched")
    for rname, dfn in [
        ("S2_L19_KV2_s101", "delta_S2_L19_KV2_s101.pt"),
        ("AIM_s101", "delta_AIM_s101.pt"),
        ("CONTROL_s101", "delta_CONTROL_s101.pt"),
        ("CONTROL_s102", "delta_CONTROL_s102.pt"),
        ("CONTROL_s103", "delta_CONTROL_s103.pt"),
    ]:
        rt_mod.apply_saved_delta(model, base_sd, delta_dir / dfn)
        _run_arm(rname)

    for sd in (101, 102, 103):
        dd = torch.load(delta_dir / f"delta_TASK_s{sd}.pt", map_location="cpu", weights_only=False)
        for hname, zkeys in HYBRID_SPECS:
            ddd_mod.apply_masked_task_delta(model, base_sd, dd, zkeys)
            _run_arm(f"{hname}_s{sd}")

    del model, base_sd
    gc.collect()
    torch.cuda.empty_cache()

    groups = {
        "untouched": ["untouched"],
        "TASK_full_3s": ["TASK_full_s101", "TASK_full_s102", "TASK_full_s103"],
        "TASK_minus_L20H14_3s": ["TASK_minus_L20H14_s101", "TASK_minus_L20H14_s102", "TASK_minus_L20H14_s103"],
        "TASK_minus_L21H8_3s": ["TASK_minus_L21H8_s101", "TASK_minus_L21H8_s102", "TASK_minus_L21H8_s103"],
        "TASK_L19_only_3s": ["TASK_L19_only_s101", "TASK_L19_only_s102", "TASK_L19_only_s103"],
        "S2_L19_KV2_s101": ["S2_L19_KV2_s101"],
        "AIM_s101": ["AIM_s101"],
        "CONTROL_3s": ["CONTROL_s101", "CONTROL_s102", "CONTROL_s103"],
    }

    item4_by_split: dict[str, Any] = {}
    for si, sk in enumerate(("form_A", "form_A2_assert", "form_B")):
        sm = splits_meta[sk]
        ans_t, ini_t = sm["ans_t"], sm["ini_t"]
        u = raw[sk]["untouched"]
        s_out: dict[str, Any] = {}
        for gname, alist in groups.items():
            def _mvec(key: str) -> np.ndarray:
                return sum(raw[sk][a][key].astype(np.float64) for a in alist) / float(len(alist))

            a_ini = _mvec("attn_L24H12_init")
            a_op = _mvec("attn_L24H12_op")
            a_one = _mvec("attn_L24H12_one")
            d_ini = _mvec("dla_init")
            d_ans = _mvec("dla_ans")
            d_one = _mvec("dla_one")
            z_ini = _mvec("abl_dlogit_init")
            z_ans = _mvec("abl_dlogit_ans")
            z_one = _mvec("abl_dlogit_one")

            # Exact predicted-token breakdown (note init_t == tid_one when ans_t == '2' -> 20/160 items!)
            def _tok_bd(key_t1: str) -> dict[str, float]:
                sh_ans, sh_ini_not1, sh_one_is_ini, sh_one_not_ini, sh_oth_d, sh_nond = [], [], [], [], [], []
                for a in alist:
                    t1 = raw[sk][a][key_t1]
                    is_d = np.array([int(x) in d10_set for x in t1], dtype=bool)
                    sh_ans.append((t1 == ans_t).mean())
                    sh_ini_not1.append(((t1 == ini_t) & (t1 != tid_one)).mean())
                    sh_one_is_ini.append(((t1 == tid_one) & (ini_t == tid_one)).mean())
                    sh_one_not_ini.append(((t1 == tid_one) & (ini_t != tid_one)).mean())
                    sh_oth_d.append((is_d & (t1 != ans_t) & (t1 != ini_t) & (t1 != tid_one)).mean())
                    sh_nond.append((~is_d).mean())
                return {
                    "ans_x_plus_1": round(float(np.mean(sh_ans)), 5),
                    "init_x_total": round(float(np.mean(sh_ini_not1) + np.mean(sh_one_is_ini)), 5),
                    "digit_1_total": round(float(np.mean(sh_one_is_ini) + np.mean(sh_one_not_ini)), 5),
                    "digit_1_when_init_neq_1": round(float(np.mean(sh_one_not_ini)), 5),
                    "init_x_when_init_neq_1": round(float(np.mean(sh_ini_not1)), 5),
                    "digit_1_overlap_init_eq_1": round(float(np.mean(sh_one_is_ini)), 5),
                    "other_digit_excl_1_init_ans": round(float(np.mean(sh_oth_d)), 5),
                    "non_digit": round(float(np.mean(sh_nond)), 5),
                }

            rst8_acc = float(np.mean([(raw[sk][a]["rst8_full"] == ans_t).mean() for a in alist]))
            rst8_zero = float(np.mean([(raw[sk][a]["rst8_zero"] == ans_t).mean() for a in alist]))
            any_zero = float(np.mean([(raw[sk][a]["top1_zero"] == ans_t).mean() for a in alist]))
            ch_attn = {}
            for l_, h_ in CHOOSER_4:
                ch_attn[f"L{l_}H{h_}"] = {
                    "init_x": round(float(_mvec(f"attn_L{l_}H{h_}_init").mean()), 5),
                    "inc_op": round(float(_mvec(f"attn_L{l_}H{h_}_op").mean()), 5),
                    "inc_one": round(float(_mvec(f"attn_L{l_}H{h_}_one").mean()), 5),
                }

            rec_g = {
                "note": DIAG_LABEL if ("minus" in gname or "only" in gname) else "diagnostic only",
                "pred_any_token_breakdown": _tok_bd("top1_full"),
                "acc_any_token_zero_L24H12": round(any_zero, 5),
                "acc_rst8_full": round(rst8_acc, 5),
                "acc_rst8_zero_L24H12": round(rst8_zero, 5),
                "L24H12_attn": {
                    "init_x": round(float(a_ini.mean()), 5),
                    "init_x_minus_unt": boot_ci_975(a_ini - u["attn_L24H12_init"], SEED_BOOT + si * 100 + 1),
                    "inc_op": round(float(a_op.mean()), 5),
                    "inc_one": round(float(a_one.mean()), 5),
                    "inc_one_minus_unt": boot_ci_975(a_one - u["attn_L24H12_one"], SEED_BOOT + si * 100 + 2),
                    "elsewhere": round(float(np.maximum(0.0, 1.0 - a_ini - a_op - a_one).mean()), 5),
                    "per_seed_init_x": [round(float(raw[sk][a]["attn_L24H12_init"].mean()), 5) for a in alist],
                    "per_seed_inc_one": [round(float(raw[sk][a]["attn_L24H12_one"].mean()), 5) for a in alist],
                },
                "L24H12_DLA_fp32": {
                    "init_x": round(float(d_ini.mean()), 5),
                    "init_x_minus_unt": boot_ci_975(d_ini - u["dla_init"], SEED_BOOT + si * 100 + 3),
                    "ans_x_plus_1": round(float(d_ans.mean()), 5),
                    "margin_init_minus_ans": round(float((d_ini - d_ans).mean()), 5),
                    "margin_minus_unt": boot_ci_975((d_ini - d_ans) - (u["dla_init"] - u["dla_ans"]), SEED_BOOT + si * 100 + 4),
                    "digit_1": round(float(d_one.mean()), 5),
                    "digit_1_minus_unt": boot_ci_975(d_one - u["dla_one"], SEED_BOOT + si * 100 + 5),
                },
                "L24H12_exact_zeroout_dlogit": {
                    "init_x": round(float(z_ini.mean()), 5),
                    "init_x_minus_unt": boot_ci_975(z_ini - u["abl_dlogit_init"], SEED_BOOT + si * 100 + 6),
                    "ans_x_plus_1": round(float(z_ans.mean()), 5),
                    "digit_1": round(float(z_one.mean()), 5),
                    "digit_1_minus_unt": boot_ci_975(z_one - u["abl_dlogit_one"], SEED_BOOT + si * 100 + 7),
                },
                "chooser4_attn": ch_attn,
            }
            s_out[gname] = rec_g
        item4_by_split[sk] = s_out

        print(f"\n  --- compute_inc {sk} (N={sm['n']}) ---", flush=True)
        for gname in groups:
            gr = s_out[gname]
            bd = gr["pred_any_token_breakdown"]
            la = gr["L24H12_attn"]
            dl = gr["L24H12_DLA_fp32"]
            zl = gr["L24H12_exact_zeroout_dlogit"]
            print(
                f"  {gname:21s} | pred: ans={bd['ans_x_plus_1']:.3f} init={bd['init_x_total']:.3f} '1'={bd['digit_1_total']:.3f}(neq1={bd['digit_1_when_init_neq_1']:.3f}) oth={bd['other_digit_excl_1_init_ans']:.3f} "
                f"| L24H12 att(init={la['init_x']:.3f}, '1'={la['inc_one']:.3f}) "
                f"| DLA(init={dl['init_x']:+.3f}, ans={dl['ans_x_plus_1']:+.3f}, '1'={dl['digit_1']:+.3f}) "
                f"| zKO_dLg(init={zl['init_x']:+.3f}, '1'={zl['digit_1']:+.3f}) anyKO={gr['acc_any_token_zero_L24H12']:.3f} rst8={gr['acc_rst8_full']:.3f}->{gr['acc_rst8_zero_L24H12']:.3f}",
                flush=True,
            )
        print("    4-chooser attn (init_x / '1'):", flush=True)
        for gname in ("untouched", "TASK_full_3s", "TASK_minus_L20H14_3s", "TASK_minus_L21H8_3s", "S2_L19_KV2_s101", "AIM_s101"):
            ca = s_out[gname]["chooser4_attn"]
            st_s = "  ".join(f"{hk}={ca[hk]['init_x']:.3f}/{ca[hk]['inc_one']:.3f}" for hk in ("L19H4", "L19H5", "L20H14", "L21H8"))
            print(f"      {gname:21s}: {st_s}", flush=True)

    # Score registered prediction on Form A
    fa_u = item4_by_split["form_A"]["untouched"]
    fa_t = item4_by_split["form_A"]["TASK_full_3s"]
    fa_m = item4_by_split["form_A"]["TASK_minus_L20H14_3s"]
    att_rises = fa_t["L24H12_attn"]["init_x_minus_unt"]["ci975"][0] > 0.0
    dla_rises = fa_t["L24H12_DLA_fp32"]["init_x_minus_unt"]["ci975"][0] > 0.0
    pred_score = {
        "prediction": "TASK raises L24H12's pull toward the starting value, and dropping L20H14 removes that rise.",
        "form_A_L24H12_attn_init_x": {
            "untouched": fa_u["L24H12_attn"]["init_x"],
            "TASK_3s": fa_t["L24H12_attn"]["init_x"],
            "TASK_minus_unt": fa_t["L24H12_attn"]["init_x_minus_unt"],
            "TASK_minus_L20H14_3s": fa_m["L24H12_attn"]["init_x"],
            "mL20H14_minus_unt": fa_m["L24H12_attn"]["init_x_minus_unt"],
            "TASK_rises_sig": att_rises,
        },
        "form_A_L24H12_DLA_init_x": {
            "untouched": fa_u["L24H12_DLA_fp32"]["init_x"],
            "TASK_3s": fa_t["L24H12_DLA_fp32"]["init_x"],
            "TASK_minus_unt": fa_t["L24H12_DLA_fp32"]["init_x_minus_unt"],
            "TASK_minus_L20H14_3s": fa_m["L24H12_DLA_fp32"]["init_x"],
            "mL20H14_minus_unt": fa_m["L24H12_DLA_fp32"]["init_x_minus_unt"],
            "TASK_rises_sig": dla_rises,
        },
        "form_A_L24H12_attn_digit_1": {
            "untouched": fa_u["L24H12_attn"]["inc_one"],
            "TASK_3s": fa_t["L24H12_attn"]["inc_one"],
            "TASK_minus_unt": fa_t["L24H12_attn"]["inc_one_minus_unt"],
            "TASK_minus_L20H14_3s": fa_m["L24H12_attn"]["inc_one"],
            "mL20H14_minus_unt": fa_m["L24H12_attn"]["inc_one_minus_unt"],
        },
        "verdict": (
            "CONFIRMED" if (att_rises and dla_rises and fa_m["L24H12_attn"]["init_x"] < fa_t["L24H12_attn"]["init_x"])
            else ("MIXED" if (att_rises or dla_rises) else "REFUTED")
        ),
    }
    print(f"\n  [PREDICTION VERDICT on init_x pull]: {pred_score['verdict']}", flush=True)

    rep = {
        "status": "OK",
        "authority_ref": "AUTHOR'S NOTE 2026-12-06 ~11:10 PT, Items 3 (GEMMA LAYER SCHEDULE) & 4 (COPY HEAD CHECK)",
        "zero_text_stored": True,
        "diagnostic_note": "Item 4 is forward-only diagnostic only (never a repair); drop-out hybrids carry mandatory label: 'diagnostic; jointly trained rows may depend on each other'.",
        "script_sha256": sha256_file(Path(__file__)),
        "item3_gemma_layer_schedule": item3,
        "item4_copy_head_check": {
            "prediction_score": pred_score,
            "by_split": item4_by_split,
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rep, indent=2))
    print(f"\n[DONE] Wrote {out_p.name} ({out_p.stat().st_size/1024:.1f} KB, sha={sha256_file(out_p)[:12]}) in {rep['elapsed_sec']:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--hf-hub-dir", default="")
    ap.add_argument("--delta-dir", default="")
    ap.add_argument("--v4-dir", default="")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        for k in ("hf_hub_dir", "delta_dir", "v4_dir", "out_json"):
            assert getattr(args, k), f"Missing --{k.replace('_', '-')}"
        mode_run(args)


if __name__ == "__main__":
    main()
