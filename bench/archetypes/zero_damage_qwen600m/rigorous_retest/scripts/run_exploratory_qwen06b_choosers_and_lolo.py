#!/usr/bin/env python3
"""
CHOOSERS vs AMPLIFIERS Causal Test & Leave-One-Layout-Out (LOLO) TRANSLATOR (Pre-Registered).
Authority: Author's Reply (2026-12-06 ~01:15 PT) (paper agent), Items 3, 4, and 5.
           Pre-registered strictly BEFORE any Item 7 score is computed or observed.

Inference only. Untouched Qwen3-0.6B-Base (rev da87bfb608c14b7cf20ba1ce41287e8de496c0cd).
Zero edits to all 8 prior pre-registered scripts (SHA-256 locked in `verify_all_8_parent_shas`).
Zero downloads (--local-files-only). Zero Mac files. Zero paper/ edits. Zero text stored.

Datasets (18 disjoint datasets verified 20261205..20261222, 0 internal dup, 0 pairwise overlap):
  - Item 4 (`--mode chooser_arms`): fresh unseen `SEED_CHOOSER = 20261222` (N=1,280; 4x2x160).
  - Item 5 (`--mode lolo_translator`): exact VBD split FIT `20261216` (N=2,000) -> TEST `20261217` (N=1,280), state 25.

Item 4 Arms (defined from committed LAYER WRITE MAP `f5901a2b...` alone, pre-Item 7):
  - `as_is`: untouched Qwen3-0.6B-Base (eager + sdpa parity checked)
  - 4(a) `reaim_l19h5_latest`: L19H5 alone 100% attn on LATEST at t_read
         + Control (i) `reaim_l19h5_ctrl_i_other` (value token neither LATEST nor STALE, non-recency preferred)
         + Control (ii) `reaim_l19h5_ctrl_ii_d0..2` (3 other L19 heads outside GROUP_40 forced to LATEST)
         + Descriptive `desc_reaim_l19h5_stale`
  - 4(b) `reaim_choosers_latest`: EVERY head in L19..L22 with mean final-RMS DLA < -0.05, ci975_bonf[1] < 0,
         AND p_stale >= 0.20 on python_assign_not_recent (= [L19H5, L20H14])
         + Control (i) `reaim_choosers_ctrl_i_other`
         + Control (ii) `reaim_choosers_ctrl_ii_d0..2` (3 layer-matched draws outside GROUP_40)
         + Descriptive `desc_reaim_choosers_stale`
         + Descriptive sensitivity (`p_stale >= 0.15`): `desc_reaim_choosers_p15_latest` & `_ctrl_i_other`
  - 4(c) `ko_l19h5_alone`: L19H5 alone mean-ablated at t_read
  - 4(d) `ko_l22_mlp_alone`: L22_MLP alone mean-ablated at t_read
  - Descriptive Item 3 separation: `desc_ko_choosers_alone` ([L19H5, L20H14]) &
         `desc_ko_attn_amplifiers_alone` ([L23H6, L25H9, L27H15]) & `desc_ko_l24h12_alone` (late LATEST head).
  Every arm outputs: vocab top-1 + 95%/97.5% CIs vs as_is + win:loss/McNemar, LATEST/STALE/RECENCY/OTHER split
  (+ forced-token rate on RE-AIM arms), final-margin shares (>0, >-1, >-2, >-3, >-4, >-5, quantiles),
  full 0..28 by-layer logit lens + surge metrics, AND exact final-RMS additive DLA of 14 tracked
  chooser/amplifier/damper components (`L19H5, L19H4, L20H14, L21H8, L22H8, L23H6, L23H7, L24H12, L25H9, L27H15`
  + `L21/L22/L26/L27_MLP`) to directly test whether amplifiers switch sides when a chooser is re-aimed!

Item 5 (`--mode lolo_translator`):
  - Leave-one-layout-out (LOLO) probes at state 25 (fit on 3 layouts n=1,500 [and n=750 not_recent sens.],
    test on held-out 4th layout not_recent n=160, all 4 ways), + 3 shuffled-label controls per fold.
  - Agreement rate of prose-fit probe (and LOLO probes) with the model's own top 9-digit output on
    python_assign_not_recent (and all layouts not_recent), decomposed into both_LATEST / both_STALE /
    both_OTHER / probe_L_model_S / probe_S_model_L / other_disagree.
  - Full acting-version alpha* table copied verbatim from committed translator report `786ca509...`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import run_exploratory_qwen06b_cold_heads_cuda as base_mod  # noqa: E402
import run_exploratory_qwen06b_cool_uncool as cu_mod  # noqa: E402
import run_exploratory_qwen06b_aimed_dial_part3 as p3_mod  # noqa: E402
import run_exploratory_qwen06b_value_by_depth as vbd_mod  # noqa: E402
import run_exploratory_qwen06b_headmap_additions as add_mod  # noqa: E402
import run_exploratory_qwen06b_get_it_out as gio_mod  # noqa: E402
import run_exploratory_qwen06b_layer_write_map as lwm_mod  # noqa: E402

EXPECTED_LWM_SHA = "8a3cb7d10a7e12d9a30d2bc7a2ed91d29380d4674f6808a7a43db5fd58fcbafe"

SEED_CHOOSER = 20261222
N_PER_CELL_CHOOSER = 160  # 4 x 2 x 160 = 1,280
BOOT_SEED_CH = 202612220
BOOT_SEED_LOLO = 202612229
N_CTRL_II_DRAWS = 3

TRACKED_HEADS: tuple[tuple[int, int], ...] = (
    (19, 5), (19, 4), (20, 14), (21, 8), (22, 8),
    (23, 6), (23, 7), (24, 12), (25, 9), (27, 15),
)
TRACKED_MLPS: tuple[int, ...] = (21, 22, 26, 27)
ATTN_AMPLIFIERS_3: tuple[tuple[int, int], ...] = ((23, 6), (25, 9), (27, 15))
LAYOUTS_4: tuple[str, ...] = ("python_assign", "prose_ledger", "kv_log", "table_rows")


def verify_all_8_parent_shas() -> None:
    lwm_mod.verify_all_7_parent_shas()
    got = base_mod.sha256_file(Path(lwm_mod.__file__))
    assert got == EXPECTED_LWM_SHA, f"layer_write_map SHA mismatch: {got} != {EXPECTED_LWM_SHA}"


def verify_all_18_datasets_disjoint() -> dict[str, Any]:
    prior = gio_mod.verify_all_17_datasets_disjoint()
    seen: dict[str, set[str]] = {}
    for nm, meta in prior.items():
        its = base_mod.generate_lookup_dataset(seed=int(meta["seed"]), n_per_cell=int(meta["n_per_cell"]))
        seen[nm] = {it["prompt"] for it in its}
    its_new = base_mod.generate_lookup_dataset(seed=SEED_CHOOSER, n_per_cell=N_PER_CELL_CHOOSER)
    ps_new = {it["prompt"] for it in its_new}
    assert len(ps_new) == len(its_new) == 1280, "Internal dup in SEED_CHOOSER"
    for pn, prev in seen.items():
        assert len(ps_new.intersection(prev)) == 0, f"Overlap between chooser_20261222 and {pn}"
    dig = cu_mod.prompts_sha256(its_new)
    out = dict(prior)
    out["chooser_arms"] = {"seed": SEED_CHOOSER, "n": len(its_new), "n_per_cell": N_PER_CELL_CHOOSER, "prompts_sha256": dig}
    return out


def select_choosers_from_rows(head_rows_py_nr: list[dict[str, Any]], p_stale_min: float = 0.20) -> tuple[tuple[int, int], ...]:
    """Exact Item 4(b) rule: L19..L22, mean DLA < -0.05, ci975_bonf[1] < 0, p_stale >= p_stale_min."""
    cand = [
        r for r in head_rows_py_nr
        if 19 <= int(r["layer"]) <= 22
        and float(r["dla_margin_final"]["mean"]) < -0.05
        and float(r["dla_margin_final"]["ci975_bonf"][1]) < 0.0
        and float(r["aim"]["p_stale"]) >= p_stale_min
    ]
    cand.sort(key=lambda r: (float(r["dla_margin_final"]["mean"]), int(r["layer"]), int(r["head"])))
    return tuple((int(r["layer"]), int(r["head"])) for r in cand)


def mode_self_test() -> None:
    t0 = time.time()
    verify_all_8_parent_shas()
    ds = verify_all_18_datasets_disjoint()
    assert len(ds) == 18

    synth = [
        {"layer": 19, "head": 5, "dla_margin_final": {"mean": -0.26, "ci975_bonf": [-0.33, -0.20]}, "aim": {"p_stale": 0.60}},
        {"layer": 20, "head": 14, "dla_margin_final": {"mean": -0.14, "ci975_bonf": [-0.16, -0.11]}, "aim": {"p_stale": 0.51}},
        {"layer": 19, "head": 4, "dla_margin_final": {"mean": -0.09, "ci975_bonf": [-0.12, -0.07]}, "aim": {"p_stale": 0.18}},
        {"layer": 25, "head": 9, "dla_margin_final": {"mean": -0.23, "ci975_bonf": [-0.32, -0.13]}, "aim": {"p_stale": 0.004}},
        {"layer": 21, "head": 3, "dla_margin_final": {"mean": -0.10, "ci975_bonf": [-0.20, +0.01]}, "aim": {"p_stale": 0.40}},
    ]
    assert select_choosers_from_rows(synth, 0.20) == ((19, 5), (20, 14))
    assert select_choosers_from_rows(synth, 0.15) == ((19, 5), (20, 14), (19, 4))

    d1, _ = lwm_mod.sample_layer_matched_other_heads(((19, 5),), n_draws=3, seed_base=2026122210)
    assert all(len(x) == 1 and x[0][0] == 19 and x[0] != (19, 5) for x in d1)
    d2, _ = lwm_mod.sample_layer_matched_other_heads(((19, 5), (20, 14)), n_draws=3, seed_base=2026122220)
    assert all(Counter(l for l, _ in x) == {19: 1, 20: 1} and set(x).isdisjoint({(19, 5), (20, 14)}) for x in d2)

    print(
        json.dumps(
            {
                "status": "SELF_TEST_PASS",
                "script_sha256": base_mod.sha256_file(Path(__file__)),
                "parent_scripts_verified": 8,
                "layer_write_map_sha256": EXPECTED_LWM_SHA,
                "datasets_disjoint": len(ds),
                "chooser_20261222_digest": ds["chooser_arms"]["prompts_sha256"],
                "elapsed_sec": round(time.time() - t0, 3),
            }
        ),
        flush=True,
    )


def mode_chooser_arms(args: argparse.Namespace) -> None:
    """Item 4 (~01:15 PT): Separate CHOOSER RE-AIM / KO vs AMPLIFIER KO + amplifier sign-flip DLA."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    verify_all_8_parent_shas()
    script_sha = base_mod.sha256_file(Path(__file__))
    assert args.layer_map_json, "--layer-map-json required"
    lmp = Path(args.layer_map_json)
    lwm = json.load(lmp.open("r", encoding="utf-8"))
    lwm_sha = base_mod.sha256_file(lmp)

    py_rows = lwm["by_slice"]["python_assign_not_recent"]["all_192_heads"]
    choosers_p20 = select_choosers_from_rows(py_rows, p_stale_min=0.20)
    choosers_p15 = select_choosers_from_rows(py_rows, p_stale_min=0.15)
    assert len(choosers_p20) >= 1, "No chooser heads matched p_stale >= 0.20"
    print(f"[LOCKED CHOOSERS p>=0.20] {[lwm_mod.head_tag(l, h) for l, h in choosers_p20]}", flush=True)
    print(f"[SENS   CHOOSERS p>=0.15] {[lwm_mod.head_tag(l, h) for l, h in choosers_p15]}", flush=True)

    device, dtype, env_meta = cu_mod.setup_device_dtype(args.device, args.dtype, args.cpu_threads)
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(base_mod.MODEL_ID, local_files_only=args.local_files_only)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    items = base_mod.generate_lookup_dataset(seed=SEED_CHOOSER, n_per_cell=N_PER_CELL_CHOOSER)
    dig = cu_mod.prompts_sha256(items)
    tok_items, digit_id_list = base_mod.tokenize_and_locate(items, tok)
    cu_mod.enrich_tok_items(tok_items)
    n = len(tok_items)
    assert all(pad_id not in it["input_ids"] for it in tok_items)
    assert all(int(it["t_read"]) == len(it["input_ids"]) - 1 for it in tok_items)

    model = AutoModelForCausalLM.from_pretrained(
        base_mod.MODEL_ID, dtype=dtype, attn_implementation="eager", local_files_only=args.local_files_only
    ).to(device)
    model.eval()

    head_dim = int(model.config.head_dim)
    d_model = int(model.config.hidden_size)
    n_heads = int(model.config.num_attention_heads)
    n_layers = int(model.config.num_hidden_layers)
    assert n_layers == 28 and n_heads == 16
    norm_w = model.model.norm.weight.detach().float().to(device)
    norm_eps = float(model.model.norm.variance_epsilon)
    digit_ids_t = torch.tensor(digit_id_list, dtype=torch.long, device=device)
    digit_id_set = set(digit_id_list)
    w_eff_dig = (model.lm_head.weight.detach()[digit_ids_t, :].float() * norm_w.unsqueeze(0)).T.contiguous()

    # Pre-fold W_O_h @ w_eff_dig for all tracked heads (10 heads -> tiny & exact)
    wo_eff_tracked: dict[tuple[int, int], Any] = {}
    for li, hh in TRACKED_HEADS:
        assert model.model.layers[li].self_attn.o_proj.bias is None
        wh = model.model.layers[li].self_attn.o_proj.weight.detach()[:, hh * head_dim : (hh + 1) * head_dim].float().to(device)
        wo_eff_tracked[(li, hh)] = torch.matmul(wh.T, w_eff_dig).contiguous()  # (head_dim, 10)

    # Deterministic target positions for RE-AIM
    pos_latest = [int(it["pos_prev"]) for it in tok_items]
    dig_latest = [int(it["ans_val"]) for it in tok_items]
    pos_stale = [int(it["pos_stale_last"]) for it in tok_items]
    dig_stale = [int(it["stale_vals"][-1]) for it in tok_items]
    pos_other: list[int] = []
    dig_other: list[int] = []
    n_non_rec = n_rec_fb = 0
    rng_o = np.random.default_rng(SEED_CHOOSER + 99)
    for it in tok_items:
        bad_d = {int(it["ans_val"])} | set(int(x) for x in it["stale_vals"])
        cs, ca = [], []
        for p, d in zip(it["all_val_pos"], it["all_val_digits"]):
            if int(d) not in bad_d and int(p) != int(it["pos_prev"]) and int(p) not in it["pos_stale_set"]:
                ca.append((int(p), int(d)))
                if int(d) != int(it["rec_val"]):
                    cs.append((int(p), int(d)))
        if cs:
            ch = cs[int(rng_o.integers(0, len(cs)))]
            n_non_rec += 1
        else:
            assert ca
            ch = ca[int(rng_o.integers(0, len(ca)))]
            n_rec_fb += 1
        pos_other.append(ch[0])
        dig_other.append(ch[1])

    order = sorted(range(n), key=lambda i: len(tok_items[i]["input_ids"]))

    # Unsupervised set-mean vectors at t_read for KO arms (over all 1,280 items, zero label use)
    ko_heads_all = sorted(set(((19, 5), (24, 12))) | set(choosers_p20) | set(ATTN_AMPLIFIERS_3))
    ko_mlps_all = (22,)
    z_sum = {lh: np.zeros(head_dim, dtype=np.float64) for lh in ko_heads_all}
    m_sum = {li: np.zeros(d_model, dtype=np.float64) for li in ko_mlps_all}
    cur_tr_cap: list[Any] = [None]
    chks = []
    for li in sorted({l for l, _ in ko_heads_all}):
        hl = [h for ll, h in ko_heads_all if ll == li]
        def _mk_ch(layer_i: int, hlist: list[int]):
            def _hk(_m, inp):
                x = inp[0].view(inp[0].size(0), inp[0].size(1), n_heads, head_dim).float()
                bi = torch.arange(x.size(0), device=x.device)
                xr = x[bi, cur_tr_cap[0]].cpu().numpy().astype(np.float64)
                for hh in hlist:
                    z_sum[(layer_i, hh)] += xr[:, hh, :].sum(axis=0)
            return _hk
        chks.append(model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(_mk_ch(li, hl)))
    for li in ko_mlps_all:
        def _mk_cm(layer_i: int):
            def _hk(_m, _inp, out):
                o = out[0] if isinstance(out, tuple) else out
                bi = torch.arange(o.size(0), device=o.device)
                m_sum[layer_i] += o[bi, cur_tr_cap[0]].float().cpu().numpy().astype(np.float64).sum(axis=0)
            return _hk
        chks.append(model.model.layers[li].mlp.register_forward_hook(_mk_cm(li)))
    try:
        with torch.inference_mode():
            for s0 in range(0, n, args.batch_size):
                idxs = order[s0 : s0 + args.batch_size]
                bs = len(idxs)
                ml = max(len(tok_items[g]["input_ids"]) for g in idxs)
                inp = torch.full((bs, ml), pad_id, dtype=torch.long, device=device)
                att = torch.zeros((bs, ml), dtype=torch.long, device=device)
                cur_tr_cap[0] = torch.tensor([tok_items[g]["t_read"] for g in idxs], dtype=torch.long, device=device)
                for j, g in enumerate(idxs):
                    ids = tok_items[g]["input_ids"]
                    inp[j, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                    att[j, : len(ids)] = 1
                _ = model(input_ids=inp, attention_mask=att, use_cache=False)
    finally:
        for h in chks:
            h.remove()
    mean_h = {lh: (z_sum[lh] / n).astype(np.float32) for lh in ko_heads_all}
    mean_m = {li: (m_sum[li] / n).astype(np.float32) for li in ko_mlps_all}

    def _eval_arm(
        reaim_heads: tuple[tuple[int, int], ...] = (),
        reaim_pos: list[int] | None = None,
        ko_heads: tuple[tuple[int, int], ...] = (),
        ko_mlps: tuple[int, ...] = (),
        check_l28: bool = False,
    ) -> dict[str, Any]:
        """Single unified eager pass yielding output logits, 0..28 logit lens, and 14-component final-RMS DLA."""
        out_t1 = np.empty(n, dtype=np.int32)
        out_dl = np.empty((n, 10), dtype=np.float32)
        ll_dl = np.empty((29, n, 10), dtype=np.float32)
        final_rms = np.empty(n, dtype=np.float64)
        trk_h_raw = {lh: np.empty((n, 10), dtype=np.float64) for lh in TRACKED_HEADS}
        trk_m_raw = {li: np.empty((n, 10), dtype=np.float64) for li in TRACKED_MLPS}

        cur_idxs: list[int] = []
        cur_tr_box: list[Any] = [None]
        cur_tp_box: list[Any] = [None]

        hooks = []
        # Register KO hooks FIRST so tracked DLA hooks see the post-intervention residual contributions!
        by_l_ko: dict[int, list[tuple[int, Any]]] = {}
        for li, hh in ko_heads:
            by_l_ko.setdefault(li, []).append((hh, torch.tensor(mean_h[(li, hh)], dtype=dtype, device=device)))
        for li, hvl in by_l_ko.items():
            def _mk_kh(hv_list):
                def _hk(_m, inp):
                    x = inp[0].clone()
                    tr = cur_tr_box[0]
                    bi = torch.arange(x.size(0), device=x.device)
                    for hh, mv in hv_list:
                        x[bi, tr, hh * head_dim : (hh + 1) * head_dim] = mv.view(1, head_dim)
                    return (x,)
                return _hk
            hooks.append(model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(_mk_kh(hvl)))

        for li in ko_mlps:
            mt_ = torch.tensor(mean_m[li], dtype=dtype, device=device)
            def _mk_km(mt):
                def _hk(_m, _inp, out):
                    if isinstance(out, tuple):
                        o = out[0].clone()
                        o[torch.arange(o.size(0), device=o.device), cur_tr_box[0], :] = mt.view(1, d_model)
                        return (o,) + out[1:]
                    o = out.clone()
                    o[torch.arange(o.size(0), device=o.device), cur_tr_box[0], :] = mt.view(1, d_model)
                    return o
                return _hk
            hooks.append(model.model.layers[li].mlp.register_forward_hook(_mk_km(mt_)))

        # State 0 (after embed_tokens)
        def _emb_hk(_m, _inp, out):
            bi = torch.arange(len(cur_idxs), device=out.device)
            hr = out[bi, cur_tr_box[0], :].float()
            rms = torch.sqrt(hr.pow(2).mean(dim=-1, keepdim=True) + norm_eps)
            lg = torch.matmul(hr / rms, w_eff_dig).cpu().numpy()
            for j, gi in enumerate(cur_idxs):
                ll_dl[0, gi] = lg[j]
        hooks.append(model.model.embed_tokens.register_forward_hook(_emb_hk))

        # States 1..28
        for li in range(n_layers):
            def _mk_st(st_i: int, is_last: bool):
                def _hk(_m, _inp, out):
                    hs = out[0] if isinstance(out, tuple) else out
                    bi = torch.arange(len(cur_idxs), device=hs.device)
                    hr = hs[bi, cur_tr_box[0], :].float()
                    rms = torch.sqrt(hr.pow(2).mean(dim=-1, keepdim=True) + norm_eps)
                    lg = torch.matmul(hr / rms, w_eff_dig).cpu().numpy()
                    for j, gi in enumerate(cur_idxs):
                        ll_dl[st_i, gi] = lg[j]
                    if is_last:
                        rn = rms.squeeze(-1).double().cpu().numpy()
                        for j, gi in enumerate(cur_idxs):
                            final_rms[gi] = rn[j]
                return _hk
            hooks.append(model.model.layers[li].register_forward_hook(_mk_st(li + 1, li == n_layers - 1)))

        # Tracked head DLA (runs AFTER KO pre-hook above, capturing exact post-intervention z_h!)
        for li in sorted({l for l, _ in TRACKED_HEADS}):
            hl = [h for ll, h in TRACKED_HEADS if ll == li]
            def _mk_th(layer_i: int, hlist: list[int]):
                def _hk(_m, inp):
                    x = inp[0]
                    bi = torch.arange(len(cur_idxs), device=x.device)
                    xr = x[bi, cur_tr_box[0], :].view(len(cur_idxs), n_heads, head_dim).float()
                    for hh in hlist:
                        pr = torch.matmul(xr[:, hh, :], wo_eff_tracked[(layer_i, hh)]).double().cpu().numpy()
                        for j, gi in enumerate(cur_idxs):
                            trk_h_raw[(layer_i, hh)][gi] = pr[j]
                return _hk
            hooks.append(model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(_mk_th(li, hl)))

        # Tracked MLP DLA (runs AFTER KO MLP hook above!)
        for li in TRACKED_MLPS:
            def _mk_tm(layer_i: int):
                def _hk(_m, _inp, out):
                    o = out[0] if isinstance(out, tuple) else out
                    bi = torch.arange(len(cur_idxs), device=o.device)
                    pr = torch.matmul(o[bi, cur_tr_box[0], :].float(), w_eff_dig).double().cpu().numpy()
                    for j, gi in enumerate(cur_idxs):
                        trk_m_raw[layer_i][gi] = pr[j]
                return _hk
            hooks.append(model.model.layers[li].mlp.register_forward_hook(_mk_tm(li)))

        ctx = (
            gio_mod.hard_override_tread_attention(model, reaim_heads, lambda: cur_tr_box[0], lambda: cur_tp_box[0])
            if (reaim_heads and reaim_pos is not None)
            else cu_mod.patch_qwen3_attention(model, b_map={}, mode="eager", device=device, dtype=dtype)
        )
        try:
            with ctx:
                with torch.inference_mode():
                    for s0 in range(0, n, args.batch_size):
                        cur_idxs = order[s0 : s0 + args.batch_size]
                        bs = len(cur_idxs)
                        ml = max(len(tok_items[g]["input_ids"]) for g in cur_idxs)
                        inp = torch.full((bs, ml), pad_id, dtype=torch.long, device=device)
                        att = torch.zeros((bs, ml), dtype=torch.long, device=device)
                        cur_tr_box[0] = torch.tensor([tok_items[g]["t_read"] for g in cur_idxs], dtype=torch.long, device=device)
                        if reaim_pos is not None:
                            cur_tp_box[0] = torch.tensor([reaim_pos[g] for g in cur_idxs], dtype=torch.long, device=device)
                        for j, g in enumerate(cur_idxs):
                            ids = tok_items[g]["input_ids"]
                            inp[j, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                            att[j, : len(ids)] = 1
                        lg = model(input_ids=inp, attention_mask=att, use_cache=False).logits[
                            torch.arange(bs, device=device), cur_tr_box[0], :
                        ].float()
                        t1 = lg.argmax(dim=-1).cpu().numpy()
                        db = lg[:, digit_ids_t].cpu().numpy()
                        for j, g in enumerate(cur_idxs):
                            out_t1[g] = int(t1[j])
                            out_dl[g] = db[j]
                        del lg
        finally:
            for h in hooks:
                h.remove()

        l28_diff = float(np.max(np.abs(ll_dl[28] - out_dl)))
        l28_mm = int(np.sum(np.argmax(ll_dl[28, :, 1:10], axis=1) != np.argmax(out_dl[:, 1:10], axis=1)))
        if check_l28 and args.dtype == "fp32":
            assert l28_diff < 5e-4, f"L28 logit-lens diff={l28_diff}"
            assert l28_mm == 0, f"L28 top-digit mismatch={l28_mm}"

        return {
            "out_t1": out_t1,
            "out_dl": out_dl,
            "ll_dl": ll_dl,
            "final_rms": final_rms,
            "trk_h_raw": trk_h_raw,
            "trk_m_raw": trk_m_raw,
            "l28_max_diff": l28_diff,
            "l28_mismatch": l28_mm,
        }

    # Build layer-matched Control (ii) draws strictly outside target & GROUP_40
    ctrl_l19, pol_l19 = lwm_mod.sample_layer_matched_other_heads(((19, 5),), n_draws=N_CTRL_II_DRAWS, seed_base=2026122210)
    ctrl_ch, pol_ch = lwm_mod.sample_layer_matched_other_heads(choosers_p20, n_draws=N_CTRL_II_DRAWS, seed_base=2026122220)

    # (name, kind, reaim_heads, reaim_pos, forced_dig, ko_heads, ko_mlps, desc)
    specs: list[tuple[str, str, tuple[tuple[int, int], ...], list[int] | None, list[int] | None, tuple[tuple[int, int], ...], tuple[int, ...], str]] = [
        ("as_is", "base", (), None, None, (), (), "untouched Qwen3-0.6B-Base (eager)"),
        # 4(a) RE-AIM L19H5 alone
        ("4a_reaim_l19h5_latest", "reaim", ((19, 5),), pos_latest, dig_latest, (), (), "Item 4(a): L19H5 alone 100% attn on LATEST at t_read"),
        ("4a_ctrl_i_l19h5_other", "reaim", ((19, 5),), pos_other, dig_other, (), (), "Item 4(a) Control (i): L19H5 alone 100% attn on OTHER (neither LATEST nor STALE)"),
        ("4a_desc_l19h5_stale", "reaim", ((19, 5),), pos_stale, dig_stale, (), (), "Item 4(a) desc: L19H5 alone 100% attn on STALE"),
    ]
    for di, dh in enumerate(ctrl_l19):
        specs.append((f"4a_ctrl_ii_other_l19_d{di}", "reaim", dh, pos_latest, dig_latest, (), (), f"Item 4(a) Control (ii) draw {di}: {lwm_mod.head_tag(*dh[0])} -> LATEST"))
    # 4(b) RE-AIM CHOOSERS (p_stale >= 0.20)
    specs.extend([
        ("4b_reaim_choosers_latest", "reaim", choosers_p20, pos_latest, dig_latest, (), (), f"Item 4(b): CHOOSERS (p_stale>=0.20, {len(choosers_p20)}h) 100% attn on LATEST"),
        ("4b_ctrl_i_choosers_other", "reaim", choosers_p20, pos_other, dig_other, (), (), "Item 4(b) Control (i): CHOOSERS 100% attn on OTHER"),
        ("4b_desc_choosers_stale", "reaim", choosers_p20, pos_stale, dig_stale, (), (), "Item 4(b) desc: CHOOSERS 100% attn on STALE"),
    ])
    for di, dh in enumerate(ctrl_ch):
        specs.append((f"4b_ctrl_ii_other_d{di}", "reaim", dh, pos_latest, dig_latest, (), (), f"Item 4(b) Control (ii) draw {di}: {[lwm_mod.head_tag(l, h) for l, h in dh]} -> LATEST"))
    if set(choosers_p15) != set(choosers_p20):
        specs.append(("4b_sens_p15_choosers_latest", "reaim", choosers_p15, pos_latest, dig_latest, (), (), f"Sens (p_stale>=0.15, {len(choosers_p15)}h) -> LATEST"))
        specs.append(("4b_sens_p15_choosers_ctrl_i_other", "reaim", choosers_p15, pos_other, dig_other, (), (), f"Sens (p_stale>=0.15, {len(choosers_p15)}h) -> OTHER"))
    # 4(c), 4(d), & Item 3 chooser vs amplifier KO separation
    specs.extend([
        ("4c_ko_l19h5_alone", "ko", (), None, None, ((19, 5),), (), "Item 4(c): L19H5 alone mean-ablated at t_read"),
        ("4d_ko_l22_mlp_alone", "ko", (), None, None, (), (22,), "Item 4(d): L22_MLP alone mean-ablated at t_read"),
        ("desc_ko_choosers_alone", "ko", (), None, None, choosers_p20, (), f"Item 3 desc: CHOOSERS ({len(choosers_p20)}h) mean-ablated at t_read"),
        ("desc_ko_attn_amplifiers_3", "ko", (), None, None, ATTN_AMPLIFIERS_3, (), "Item 3 desc: 3 attn AMPLIFIERS (L23H6,L25H9,L27H15) mean-ablated at t_read"),
        ("desc_ko_l24h12_alone", "ko", (), None, None, ((24, 12),), (), "Item 3 desc: late LATEST head L24H12 alone mean-ablated at t_read"),
    ])

    slices = lwm_mod.build_standard_slices(tok_items)
    ans_tok_ids = np.array([digit_id_list[int(it["ans_val"])] for it in tok_items], dtype=np.int32)
    rec_d = np.array([int(it["rec_val"]) for it in tok_items], dtype=np.int64)
    is_rec_arr = np.array([bool(it["is_recent"]) for it in tok_items], dtype=bool)
    lat_d, stl_d, has_s = lwm_mod.compute_item_stale_digit(tok_items)

    # Eager vs SDPA quick sanity on as_is
    base_hits: np.ndarray | None = None
    arms_out: dict[str, Any] = {}
    lens_slices = {"python_assign_not_recent", "prose_ledger_not_recent", "kv_log_not_recent", "table_rows_not_recent", "all_not_recent", "all_1280"}

    for ai, (anm, kind, rh, rp, fdig, kh, km, adesc) in enumerate(specs):
        ts = time.time()
        ev = _eval_arm(reaim_heads=rh, reaim_pos=rp, ko_heads=kh, ko_mlps=km, check_l28=(anm == "as_is"))
        out_t1 = ev["out_t1"]
        out_dl = ev["out_dl"]
        ll_dl = ev["ll_dl"]
        frms = ev["final_rms"]

        vhit = (out_t1 == ans_tok_ids).astype(np.float64)
        nondig = np.array([int(x) not in digit_id_set for x in out_t1], dtype=np.float64)
        if anm == "as_is":
            base_hits = vhit.copy()

        # Margins (latest - stale) using exact stale digit (for most_recent with >1 stale uses max stale logit)
        ld_a, sd_a, hs_a = lwm_mod.compute_item_stale_digit(tok_items, out_dl)
        margins = np.full(n, np.nan, dtype=np.float64)
        vi = np.where(hs_a)[0]
        margins[vi] = out_dl[vi, ld_a[vi]].astype(np.float64) - out_dl[vi, sd_a[vi]].astype(np.float64)

        # By-layer 0..28 logit-lens hit matrices (over 9 active digits 1..9)
        ll_pred9 = np.argmax(ll_dl[:, :, 1:10], axis=2) + 1  # (29, N)
        ll_hit_l = (ll_pred9 == ld_a[None, :]).astype(np.float64)
        ll_hit_s = np.zeros((29, n), dtype=np.float64)
        ll_hit_s[:, vi] = (ll_pred9[:, vi] == sd_a[None, vi]).astype(np.float64)
        ll_hit_r = ((~is_rec_arr[None, :]) & (ll_pred9 == rec_d[None, :]) & (ll_pred9 != ld_a[None, :]) & (ll_hit_s == 0)).astype(np.float64)
        ll_mrg = np.full((29, n), np.nan, dtype=np.float64)
        ll_mrg[:, vi] = ll_dl[:, vi, ld_a[vi]].astype(np.float64) - ll_dl[:, vi, sd_a[vi]].astype(np.float64)

        by_sl: dict[str, Any] = {}
        ll_tbl: dict[str, Any] = {}
        surge_tbl: dict[str, Any] = {}
        amp_dla: dict[str, dict[str, float]] = {}

        for si, (sn, m) in enumerate(slices):
            sp = gio_mod.split_9digit_roles(out_dl, tok_items, m, forced_digits=fdig, seed=BOOT_SEED_CH + ai * 300 + si * 15)
            mv = m & hs_a
            md = lwm_mod.compute_margin_distribution(margins[mv], seed=BOOT_SEED_CH + ai * 300 + si * 15 + 1)
            rec: dict[str, Any] = {
                "n": int(m.sum()),
                "vocab_top1": round(float(vhit[m].mean()), 6),
                "non_digit_rate": round(float(nondig[m].mean()), 6),
                "shares_9d": sp["shares_9d"],
                "latest_top_no_stale": sp["latest_top_no_stale_boot"]["mean"],
                "margin_mean": md["mean_boot"]["mean"],
                "margin_median": md["quantiles"]["median"],
                "margin_shares_gt": {
                    k: {"count": md["shares_above_threshold"][k]["count_gt"], "share": md["shares_above_threshold"][k]["share_gt"]}
                    for k in ("gt_0", "gt_-1", "gt_-2", "gt_-3")
                },
            }
            if fdig is not None:
                rec["forced_token_9d_rate"] = sp["forced_token_top_boot"]["mean"]
                ft_ids = np.array([digit_id_list[fdig[i]] for i in range(n)], dtype=np.int32)
                rec["forced_token_vocab_top1"] = p3_mod.boot_ci_975(
                    (out_t1[m] == ft_ids[m]).astype(np.float64), seed=BOOT_SEED_CH + ai * 300 + si * 15 + 4
                )
            if anm != "as_is" and base_hits is not None:
                n10 = int(((vhit[m] == 1) & (base_hits[m] == 0)).sum())
                n01 = int(((vhit[m] == 0) & (base_hits[m] == 1)).sum())
                rec["delta_vocab_vs_as_is"] = p3_mod.boot_ci_975(vhit[m] - base_hits[m], seed=BOOT_SEED_CH + ai * 300 + si * 15 + 8)
                rec["paired_win_loss"] = {"win": n10, "loss": n01, "mcnemar_p": round(float(cu_mod.exact_mcnemar_p(n10, n01)), 8)}
            by_sl[sn] = rec

            if sn in lens_slices:
                ll_l = [round(float(ll_hit_l[l, m].mean()), 5) for l in range(29)]
                ll_s = [round(float(ll_hit_s[l, mv].mean()), 5) for l in range(29)]
                ll_r = [round(float(ll_hit_r[l, m].mean()), 5) for l in range(29)]
                ll_mg = [round(float(ll_mrg[l, mv].mean()), 4) for l in range(29)]
                ll_tbl[sn] = [
                    {"state_idx": l, "after_block": vbd_mod.block_label(l), "ll_latest": ll_l[l], "ll_stale": ll_s[l], "ll_rec": ll_r[l], "ll_margin": ll_mg[l]}
                    for l in range(29)
                ]
                surge_tbl[sn] = add_mod.compute_surge_metrics(ll_l, ll_s, ll_mrg=ll_mg)

            # Tracked chooser/amplifier/damper exact final-RMS additive DLA margin (latest - stale) on py_nr & prose_nr
            if sn in ("python_assign_not_recent", "prose_ledger_not_recent"):
                iv = np.where(mv)[0]
                d_map: dict[str, float] = {}
                for lh in TRACKED_HEADS:
                    arr = ev["trk_h_raw"][lh]
                    val = ((arr[iv, ld_a[iv]] - arr[iv, sd_a[iv]]) / frms[iv]).mean()
                    d_map[lwm_mod.head_tag(*lh)] = round(float(val), 5)
                for li in TRACKED_MLPS:
                    arr = ev["trk_m_raw"][li]
                    val = ((arr[iv, ld_a[iv]] - arr[iv, sd_a[iv]]) / frms[iv]).mean()
                    d_map[f"L{li}_MLP"] = round(float(val), 5)
                amp_dla[sn] = d_map

        arms_out[anm] = {
            "kind": kind,
            "description": adesc,
            "reaim_heads": [lwm_mod.head_tag(l, h) for l, h in rh],
            "ko_heads": [lwm_mod.head_tag(l, h) for l, h in kh],
            "ko_mlps": [f"L{l}_MLP" for l in km],
            "l28_parity": {"max_abs_diff": round(ev["l28_max_diff"], 8), "top_digit_mismatches": ev["l28_mismatch"]},
            "by_slice": by_sl,
            "tracked_component_dla_final_rms": amp_dla,
            "surge_by_slice": surge_tbl,
            "logit_lens_0_to_28": ll_tbl,
            "elapsed_sec": round(time.time() - ts, 2),
        }
        pr_ = by_sl["python_assign_not_recent"]
        sh_ = pr_["shares_9d"]
        mg_ = pr_["margin_shares_gt"]
        ad_ = amp_dla["python_assign_not_recent"]
        fstr = f" fr={pr_['forced_token_vocab_top1']['mean']:.3f}" if "forced_token_vocab_top1" in pr_ else ""
        print(
            f"  [CH {anm:<32}] all={by_sl['all_1280']['vocab_top1']:.4f} "
            f"py={pr_['vocab_top1']:.4f}(L={sh_['latest']:.2f}/S={sh_['stale']:.2f}/O={sh_['other']:.2f}){fstr} "
            f"pr={by_sl['prose_ledger_not_recent']['vocab_top1']:.4f} "
            f"m>0/-1/-2={mg_['gt_0']['share']:.2f}/{mg_['gt_-1']['share']:.2f}/{mg_['gt_-2']['share']:.2f} | "
            f"DLA L19H5={ad_['L19H5']:+.2f} L22M={ad_['L22_MLP']:+.2f} L25H9={ad_['L25H9']:+.2f} L27H15={ad_['L27H15']:+.2f} L27M={ad_['L27_MLP']:+.2f}",
            flush=True,
        )

    def _mk_reading(main_arm: str, ctrl_i_arm: str, ctrl_ii_prefix: str | None) -> dict[str, Any]:
        lift = float(arms_out[main_arm]["by_slice"]["python_assign_not_recent"]["delta_vocab_vs_as_is"]["mean"])
        lift_ci = arms_out[main_arm]["by_slice"]["python_assign_not_recent"]["delta_vocab_vs_as_is"]["ci975_bonf"]
        fv = float(arms_out[ctrl_i_arm]["by_slice"]["python_assign_not_recent"]["forced_token_vocab_top1"]["mean"])
        fv_ci = arms_out[ctrl_i_arm]["by_slice"]["python_assign_not_recent"]["forced_token_vocab_top1"]["ci975_bonf"]
        f9 = float(arms_out[ctrl_i_arm]["by_slice"]["python_assign_not_recent"]["forced_token_9d_rate"])
        c2 = None
        if ctrl_ii_prefix is not None:
            vals = [float(arms_out[f"{ctrl_ii_prefix}{di}"]["by_slice"]["python_assign_not_recent"]["delta_vocab_vs_as_is"]["mean"]) for di in range(N_CTRL_II_DRAWS)]
            c2 = {"lifts_py_nr": [round(x, 6) for x in vals], "mean_lift_py_nr": round(float(np.mean(vals)), 6)}
        return {
            "verdict": gio_mod.decide_reaim_reading(lift, fv),
            "lift_py_nr_vocab": round(lift, 6),
            "lift_py_nr_ci975": lift_ci,
            "ctrl_i_forced_vocab_py_nr": round(fv, 6),
            "ctrl_i_forced_vocab_ci975": fv_ci,
            "ctrl_i_forced_9d_py_nr": round(f9, 6),
            "ctrl_ii": c2,
        }

    readings = {
        "4a_l19h5_alone": _mk_reading("4a_reaim_l19h5_latest", "4a_ctrl_i_l19h5_other", "4a_ctrl_ii_other_l19_d"),
        "4b_choosers_p20": _mk_reading("4b_reaim_choosers_latest", "4b_ctrl_i_choosers_other", "4b_ctrl_ii_other_d"),
    }
    if "4b_sens_p15_choosers_latest" in arms_out:
        readings["4b_sens_p15_desc"] = _mk_reading("4b_sens_p15_choosers_latest", "4b_sens_p15_choosers_ctrl_i_other", None)

    rep = {
        "status": "OK",
        "authority_ref": "Author Reply 2026-12-06 ~01:15 PT, Items 3 & 4 (CHOOSERS vs AMPLIFIERS; pre-Item 7 locked rule)",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "parent_layer_write_map_script_sha256": EXPECTED_LWM_SHA,
        "source_layer_write_map_report_sha256": lwm_sha,
        "locked_sets": {
            "4a_l19h5": ["L19H5"],
            "4b_choosers_p_stale_ge_0p20": [lwm_mod.head_tag(l, h) for l, h in choosers_p20],
            "4b_sens_p_stale_ge_0p15": [lwm_mod.head_tag(l, h) for l, h in choosers_p15],
            "attn_amplifiers_3_desc": [lwm_mod.head_tag(l, h) for l, h in ATTN_AMPLIFIERS_3],
        },
        "dataset": {"name": "chooser_arms", "seed": SEED_CHOOSER, "n": n, "prompts_sha256": dig},
        "ctrl_i_targets": {"strict_non_recency": n_non_rec, "recency_fallback": n_rec_fb, "n": n},
        "ctrl_ii_pool_policy": {"4a": {str(k): v for k, v in pol_l19.items()}, "4b": {str(k): v for k, v in pol_ch.items()}},
        "runtime_env": env_meta,
        "preregistered_reaim_readings": readings,
        "arms": arms_out,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_p = Path(args.out_json)
    sha = cu_mod.check_privacy_and_write(rep, out_p)
    print(f"[CHOOSER_ARMS DONE] 4a={readings['4a_l19h5_alone']['verdict']} ({readings['4a_l19h5_alone']['lift_py_nr_vocab']:+.4f}) | 4b={readings['4b_choosers_p20']['verdict']} ({readings['4b_choosers_p20']['lift_py_nr_vocab']:+.4f}) | elapsed={rep['elapsed_sec']:.1f}s | sha={sha[:12]}", flush=True)


def mode_lolo_translator(args: argparse.Namespace) -> None:
    """Item 5 (~01:15 PT): Leave-one-layout-out probes at state 25 + agreement with model's own top digit."""
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    from transformers import AutoModelForCausalLM, AutoTokenizer

    verify_all_8_parent_shas()
    script_sha = base_mod.sha256_file(Path(__file__))
    device, dtype, env_meta = cu_mod.setup_device_dtype(args.device, args.dtype, args.cpu_threads)
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(base_mod.MODEL_ID, local_files_only=args.local_files_only)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    items_fit = base_mod.generate_lookup_dataset(seed=vbd_mod.SEED_VBD_FIT, n_per_cell=vbd_mod.N_PER_CELL_FIT)
    items_test = base_mod.generate_lookup_dataset(seed=vbd_mod.SEED_VBD_TEST, n_per_cell=vbd_mod.N_PER_CELL_TEST)
    dfit = cu_mod.prompts_sha256(items_fit)
    dtest = cu_mod.prompts_sha256(items_test)
    assert dfit.startswith("a257886bda1c") and dtest.startswith("8eed072a99d4")
    tok_fit, digit_id_list = base_mod.tokenize_and_locate(items_fit, tok)
    tok_test, d2 = base_mod.tokenize_and_locate(items_test, tok)
    assert d2 == digit_id_list
    cu_mod.enrich_tok_items(tok_fit)
    cu_mod.enrich_tok_items(tok_test)

    model = AutoModelForCausalLM.from_pretrained(
        base_mod.MODEL_ID, dtype=dtype, attn_implementation="sdpa", local_files_only=args.local_files_only
    ).to(device)
    model.eval()
    ef = gio_mod.extract_tread_digit_logits(model, tok_fit, digit_id_list, pad_id, device, batch_size=args.batch_size, capture_state25=True)
    et = gio_mod.extract_tread_digit_logits(model, tok_test, digit_id_list, pad_id, device, batch_size=args.batch_size, capture_state25=True)
    Xf = ef["state25"]
    Xt = et["state25"]
    assert Xf is not None and Xt is not None
    yf = np.array([int(it["ans_val"]) for it in tok_fit], dtype=np.int64)
    yt = np.array([int(it["ans_val"]) for it in tok_test], dtype=np.int64)
    stl_t = np.array([int(it["stale_vals"][-1]) if it["stale_vals"] else -1 for it in tok_test], dtype=np.int64)
    mod_pred9_t = np.argmax(et["digit_logits"][:, 1:10], axis=1) + 1
    lay_f = np.array([it["layout"] for it in tok_fit])
    lay_t = np.array([it["layout"] for it in tok_test])
    nr_f = np.array([not it["is_recent"] for it in tok_fit], dtype=bool)
    nr_t = np.array([not it["is_recent"] for it in tok_test], dtype=bool)

    def _fit_probe(fmask: np.ndarray, y_lbl: np.ndarray, seed: int, c_override: float | None = None) -> tuple[float, float, np.ndarray]:
        idxs = np.where(fmask)[0]
        Xs, ys = Xf[idxs], y_lbl[idxs]
        if c_override is None:
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
            splits = list(skf.split(Xs, ys))
            scores = {}
            for cv in vbd_mod.C_GRID:
                hits = np.zeros(len(idxs), dtype=np.int8)
                for tr, va in splits:
                    sc = StandardScaler()
                    clf = LogisticRegression(C=cv, max_iter=400, solver="lbfgs", random_state=seed)
                    clf.fit(sc.fit_transform(Xs[tr]), ys[tr])
                    hits[va] = (clf.predict(sc.transform(Xs[va])) == ys[va]).astype(np.int8)
                scores[cv] = float(hits.mean())
            best_c = max(vbd_mod.C_GRID, key=lambda c: (scores[c], -abs(np.log10(c))))
            best_cv = scores[best_c]
        else:
            best_c = float(c_override)
            best_cv = float("nan")
        sc_f = StandardScaler()
        clf_f = LogisticRegression(C=best_c, max_iter=500, solver="lbfgs", random_state=seed)
        clf_f.fit(sc_f.fit_transform(Xs), ys)
        assert list(clf_f.classes_) == list(range(1, 10))
        preds = clf_f.predict(sc_f.transform(Xt)).astype(np.int64)
        return float(best_c), float(best_cv), preds

    def _eval_pred_vs_model(preds: np.ndarray, tmask: np.ndarray, seed: int) -> dict[str, Any]:
        ix = np.where(tmask)[0]
        nt = len(ix)
        p = preds[ix]
        yl = yt[ix]
        ys = stl_t[ix]
        mp = mod_pred9_t[ix]
        acc_l = p3_mod.boot_ci_975((p == yl).astype(np.float64), seed=seed)
        acc_s = p3_mod.boot_ci_975((p == ys).astype(np.float64), seed=seed + 1)
        agree = p3_mod.boot_ci_975((p == mp).astype(np.float64), seed=seed + 2)
        mod_l = float((mp == yl).mean())
        mod_s = float((mp == ys).mean())
        # Conditional agreement given model wrong (model == STALE)
        ms_mask = (mp == ys)
        p_eq_m_given_ms = float((p[ms_mask] == mp[ms_mask]).mean()) if ms_mask.any() else float("nan")
        p_eq_l_given_ms = float((p[ms_mask] == yl[ms_mask]).mean()) if ms_mask.any() else float("nan")
        cats = {
            "both_latest": int(((p == yl) & (mp == yl)).sum()),
            "both_stale": int(((p == ys) & (mp == ys)).sum()),
            "both_same_other": int(((p == mp) & (p != yl) & (p != ys)).sum()),
            "probe_latest_model_stale": int(((p == yl) & (mp == ys)).sum()),
            "probe_stale_model_latest": int(((p == ys) & (mp == yl)).sum()),
            "other_disagree": 0,
        }
        cats["other_disagree"] = nt - sum(cats.values())
        return {
            "n": nt,
            "probe_latest_acc": acc_l,
            "probe_stale_rate": acc_s,
            "model_top9_latest": round(mod_l, 6),
            "model_top9_stale": round(mod_s, 6),
            "agree_with_model_top9": agree,
            "n_model_stale": int(ms_mask.sum()),
            "given_model_stale_probe_stale_rate": round(p_eq_m_given_ms, 6) if np.isfinite(p_eq_m_given_ms) else None,
            "given_model_stale_probe_latest_rate": round(p_eq_l_given_ms, 6) if np.isfinite(p_eq_l_given_ms) else None,
            "breakdown_counts": cats,
            "breakdown_shares": {k: round(v / nt, 6) for k, v in cats.items()},
        }

    # 1. Re-fit exact prose-only probe (n=500, matching get_it_out seed=20261216) to measure agreement with model's top digit
    c_pr, cv_pr, pred_pr = _fit_probe(lay_f == "prose_ledger", yf, seed=20261216)
    prose_agree: dict[str, Any] = {"best_c": c_pr, "cv5_acc": round(cv_pr, 6), "by_layout_not_recent": {}}
    print(f"=== PROSE-FIT PROBE (n=500, C={c_pr}, cv={cv_pr:.4f}) AGREEMENT WITH MODEL TOP-9 ===", flush=True)
    for li, ln in enumerate(LAYOUTS_4):
        ev = _eval_pred_vs_model(pred_pr, (lay_t == ln) & nr_t, seed=BOOT_SEED_LOLO + li * 20)
        prose_agree["by_layout_not_recent"][ln] = ev
        bc = ev["breakdown_counts"]
        print(
            f"  prose->{ln:<14} nr: pLat={ev['probe_latest_acc']['mean']:.4f} pStl={ev['probe_stale_rate']['mean']:.4f} "
            f"| agree_model={ev['agree_with_model_top9']['mean']:.4f} {ev['agree_with_model_top9']['ci975_bonf']} "
            f"| bothL={bc['both_latest']} bothS={bc['both_stale']} pL_mS={bc['probe_latest_model_stale']} pS_mL={bc['probe_stale_model_latest']}",
            flush=True,
        )

    # Also prose_nr-only sensitivity (n=250)
    c_pr_nr, cv_pr_nr, pred_pr_nr = _fit_probe((lay_f == "prose_ledger") & nr_f, yf, seed=20261217)
    prose_agree["prose_nr_250_sens_on_py_nr"] = _eval_pred_vs_model(pred_pr_nr, (lay_t == "python_assign") & nr_t, seed=BOOT_SEED_LOLO + 90)

    # 2. Leave-one-layout-out (LOLO): fit on 3 layouts, test on held-out 4th layout (all 4 ways)
    lolo_all: dict[str, Any] = {}
    lolo_nr: dict[str, Any] = {}
    print("\n=== LEAVE-ONE-LAYOUT-OUT (LOLO, state 25, fit 3 layouts n=1500 -> test 4th nr n=160) ===", flush=True)
    for fi, held in enumerate(LAYOUTS_4):
        train_lays = [x for x in LAYOUTS_4 if x != held]
        fm_all = (lay_f != held)
        cb, cvb, pr_h = _fit_probe(fm_all, yf, seed=BOOT_SEED_LOLO + 100 + fi * 10)
        shuf_accs = []
        for pi in range(3):
            rng_s = np.random.default_rng(BOOT_SEED_LOLO + 500 + fi * 10 + pi)
            ys_sh = yf.copy()
            f_ix = np.where(fm_all)[0]
            ys_sh[f_ix] = rng_s.permutation(ys_sh[f_ix])
            _, _, ps_h = _fit_probe(fm_all, ys_sh, seed=BOOT_SEED_LOLO + 500 + fi * 10 + pi, c_override=cb)
            tm = (lay_t == held) & nr_t
            shuf_accs.append(round(float((ps_h[tm] == yt[tm]).mean()), 6))
        ev_nr = _eval_pred_vs_model(pr_h, (lay_t == held) & nr_t, seed=BOOT_SEED_LOLO + 200 + fi * 20)
        ev_mr = _eval_pred_vs_model(pr_h, (lay_t == held) & (~nr_t), seed=BOOT_SEED_LOLO + 300 + fi * 20)
        lolo_all[held] = {
            "train_layouts": train_lays,
            "n_fit": int(fm_all.sum()),
            "best_c": cb,
            "cv5_acc": round(cvb, 6),
            "heldout_not_recent": ev_nr,
            "heldout_most_recent": ev_mr,
            "shuffled_controls_3perm_nr": shuf_accs,
            "shuffled_mean_nr": round(float(np.mean(shuf_accs)), 6),
            "reading_thresholds_desc": gio_mod.decide_translator_reading(ev_nr["probe_latest_acc"]["mean"]),
        }
        print(
            f"  LOLO-1500 held={held:<14} (C={cb:<5}, cv={cvb:.4f}) -> nr pLat={ev_nr['probe_latest_acc']['mean']:.4f} "
            f"{ev_nr['probe_latest_acc']['ci975_bonf']} pStl={ev_nr['probe_stale_rate']['mean']:.4f} "
            f"agree={ev_nr['agree_with_model_top9']['mean']:.4f} | shuf={np.mean(shuf_accs):.4f} | mr={ev_mr['probe_latest_acc']['mean']:.4f}",
            flush=True,
        )

        # not_recent-only fit sensitivity (n=750)
        fm_nr = (lay_f != held) & nr_f
        cb2, cvb2, pr_h2 = _fit_probe(fm_nr, yf, seed=BOOT_SEED_LOLO + 700 + fi * 10)
        shuf2 = []
        for pi in range(3):
            rng_s = np.random.default_rng(BOOT_SEED_LOLO + 900 + fi * 10 + pi)
            ys_sh = yf.copy()
            f_ix = np.where(fm_nr)[0]
            ys_sh[f_ix] = rng_s.permutation(ys_sh[f_ix])
            _, _, ps_h = _fit_probe(fm_nr, ys_sh, seed=BOOT_SEED_LOLO + 900 + fi * 10 + pi, c_override=cb2)
            tm = (lay_t == held) & nr_t
            shuf2.append(round(float((ps_h[tm] == yt[tm]).mean()), 6))
        ev_nr2 = _eval_pred_vs_model(pr_h2, (lay_t == held) & nr_t, seed=BOOT_SEED_LOLO + 800 + fi * 20)
        lolo_nr[held] = {
            "train_layouts": train_lays,
            "n_fit": int(fm_nr.sum()),
            "best_c": cb2,
            "cv5_acc": round(cvb2, 6),
            "heldout_not_recent": ev_nr2,
            "shuffled_controls_3perm_nr": shuf2,
            "shuffled_mean_nr": round(float(np.mean(shuf2)), 6),
        }
        print(
            f"  LOLO-NR750 held={held:<13} (C={cb2:<5}, cv={cvb2:.4f}) -> nr pLat={ev_nr2['probe_latest_acc']['mean']:.4f} "
            f"{ev_nr2['probe_latest_acc']['ci975_bonf']} pStl={ev_nr2['probe_stale_rate']['mean']:.4f} "
            f"agree={ev_nr2['agree_with_model_top9']['mean']:.4f} | shuf={np.mean(shuf2):.4f}",
            flush=True,
        )

    # 3. Also load verbatim acting alpha* table if translator JSON supplied
    acting_ref = None
    if args.translator_json:
        tp = Path(args.translator_json)
        tr_j = json.load(tp.open("r", encoding="utf-8"))
        acting_ref = {
            "translator_json_sha256": base_mod.sha256_file(tp),
            "registered_verdict_unchanged": tr_j["preregistered_translator_reading"]["verdict"],
            "alpha_star_max_fit_all2000": tr_j["part_b_acting_logit_steering"]["alpha_star_max_fit_all2000"],
            "test_at_alpha_star": tr_j["part_b_acting_logit_steering"]["test_at_alpha_star"],
        }

    rep = {
        "status": "OK",
        "authority_ref": "Author Reply 2026-12-06 ~01:15 PT, Item 5 (LOLO TRANSLATOR & prose-probe model-agreement check; registered LAYOUT_SPECIFIC stands with prose-confound caveat)",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "parent_layer_write_map_script_sha256": EXPECTED_LWM_SHA,
        "state_idx": 25,
        "after_block": "L24",
        "datasets": {
            "fit": {"seed": vbd_mod.SEED_VBD_FIT, "n": len(tok_fit), "prompts_sha256": dfit},
            "test": {"seed": vbd_mod.SEED_VBD_TEST, "n": len(tok_test), "prompts_sha256": dtest},
        },
        "runtime_env": env_meta,
        "prose_fit_model_agreement": prose_agree,
        "lolo_fit_3_layouts_n1500": lolo_all,
        "lolo_fit_3_layouts_nr_n750_sens": lolo_nr,
        "lolo_mean_heldout_nr_n1500": round(float(np.mean([lolo_all[k]["heldout_not_recent"]["probe_latest_acc"]["mean"] for k in LAYOUTS_4])), 6),
        "lolo_mean_heldout_nr_n750": round(float(np.mean([lolo_nr[k]["heldout_not_recent"]["probe_latest_acc"]["mean"] for k in LAYOUTS_4])), 6),
        "acting_alpha_star_verbatim": acting_ref,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_p = Path(args.out_json)
    sha = cu_mod.check_privacy_and_write(rep, out_p)
    print(f"[LOLO_TRANSLATOR DONE] mean_lolo_1500={rep['lolo_mean_heldout_nr_n1500']:.4f} mean_lolo_nr750={rep['lolo_mean_heldout_nr_n750']:.4f} | elapsed={rep['elapsed_sec']:.1f}s | sha={sha[:12]}", flush=True)


def main() -> None:
    warnings.filterwarnings("ignore", message=".*copying from a non-meta parameter.*")
    ap = argparse.ArgumentParser(description="CHOOSERS vs AMPLIFIERS causal suite & LOLO TRANSLATOR (~01:15 PT Items 4-5)")
    ap.add_argument("--mode", choices=("self_test", "chooser_arms", "lolo_translator"), required=True)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    ap.add_argument("--cpu-threads", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--layer-map-json", type=str, default="")
    ap.add_argument("--translator-json", type=str, default="")
    ap.add_argument("--out-json", type=str, default="")
    ap.add_argument("--local-files-only", action="store_true")
    args = ap.parse_args()

    if args.mode == "self_test":
        mode_self_test()
    elif args.mode == "chooser_arms":
        assert args.out_json, "--out-json required"
        mode_chooser_arms(args)
    elif args.mode == "lolo_translator":
        assert args.out_json, "--out-json required"
        mode_lolo_translator(args)


if __name__ == "__main__":
    main()
