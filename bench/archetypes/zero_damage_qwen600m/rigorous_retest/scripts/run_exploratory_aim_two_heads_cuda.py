#!/usr/bin/env python3
"""
AIM ON TWO HEADS + 3-seed AIM Completion (~14:15 PT Item 2, paper/PR agent).

Primary look-up form: A3 (clean ending 'assert {name} == ', NO comment line), per locked policy
from aca391f onward. Form A2 (hinted) and Form A (ambiguous ending) are reported beside A3 for
continuity with BOUNDARY (3af7d4b) and with Item 2's registered compute_inc A2 clause.

Exact rt_mod.train_one_arm AIM recipe (identical to delta_AIM_s101.pt: mean -log p_h(newest) +
top-32 KL anchor, lambda_kl=1.0, lr=1e-4, steps=500, warmup=30, eff_bs=16 lookup / 8 KL,
SEED_REPAIR_TRAIN 8,000 items, bf16 base + fp32 sparse Q/K row deltas, bit-identical frozen audit):
  - S2_AIM : {L19H4, L19H5}                 (393,216 weights = 0.066%), seeds 101, 102, 103 [NEW]
  - AIM    : {L19H4, L19H5, L20H14, L21H8}  (917,504 weights = 0.154%), seeds 102, 103      [NEW]
             + existing delta_AIM_s101.pt (SHA verified) -> full 3-seed AIM_3s

Evaluated on the exact frozen disjoint BOUNDARY suites + scope V1/V2 (20261270) + compute_inc
4-head attention (init_x / '1') + SAME_ITEMS miss overlap on lk2_fresh + open-book R1/R2
(OPEN-BOOK SCORES ONLY) + WT2/Vault NLL + HumanEval/MBPP (strictly cost measures).

Registered predictions on S2_AIM_3s (~14:15 PT Item 2):
  1. hint-free 2-value look-up (lookup_2a_fresh_1280) >= 0.90  (also log c2 lookup_2assign A3)
  2. compute_inc Form A2 any-token >= 0.60                     (also log A3 primary)
  3. open-book R1 fresh_320 within 0.03 of untouched (0.8344)
  4. dWT2 <= +0.0010
  5. var_shadowing pooled <= 0.05  (predicted cost: aim target is newest mention)

Standing rules: 300 W cap, live 2s watchdog, single heavy job (GPU unloaded strictly BEFORE CPU
sandbox execution), mandatory startup logit-parity assert (no double RMSNorm!), zero prompt/
completion/code text stored in JSON, zero file deletions.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SCRIPT_DIR = Path(__file__).resolve().parent
RIGOROUS_DIR = SCRIPT_DIR.parent
OUT_DIR_DEFAULT = RIGOROUS_DIR / "v4_reasoning_unlock"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_5model_forward_bundle_cuda as fb_mod  # noqa: E402
import run_exploratory_boundary_cuda as bnd_mod  # noqa: E402
import run_exploratory_clean_wording_and_hint_cuda as cw_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_open_book_cuda as ob_mod  # noqa: E402
import run_exploratory_qwen06b_chooser_retrain as rt_mod  # noqa: E402
import run_exploratory_who_overturns_and_thread_check_cuda as wt_mod  # noqa: E402

REV_Q06 = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
EXPECTED_AIM_S101_SHA = "0f470983261f7bf1f6146dfb14ee810ddce6a9e45e99298c75ccd6662b58804d"
LOCKED_AIM_LR = 1e-4
FULL_STEPS = 500
FULL_WARMUP = 30
SEED_SCOPE_V1V2 = 20261270
FAMS_3 = ("lookup_2assign", "lookup_3assign", "compute_inc")
CHOOSER_4 = ((19, 4), (19, 5), (20, 14), (21, 8))
HEAD_GROUPS: dict[str, tuple[tuple[int, int], ...]] = {
    "S2_AIM": ((19, 4), (19, 5)),
    "AIM": ((19, 4), (19, 5), (20, 14), (21, 8)),
}
# (arm_name, grp, seed, delta_filename, train_if_missing)
ARM_DELTAS: list[tuple[str, str, int, str, bool]] = [
    ("S2_AIM_s101", "S2_AIM", 101, "delta_S2_AIM_s101.pt", True),
    ("S2_AIM_s102", "S2_AIM", 102, "delta_S2_AIM_s102.pt", True),
    ("S2_AIM_s103", "S2_AIM", 103, "delta_S2_AIM_s103.pt", True),
    ("AIM_s101",    "AIM",    101, "delta_AIM_s101.pt",    False),
    ("AIM_s102",    "AIM",    102, "delta_AIM_s102.pt",    True),
    ("AIM_s103",    "AIM",    103, "delta_AIM_s103.pt",    True),
]
EVAL_ARMS = ["untouched"] + [x[0] for x in ARM_DELTAS]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def parse_cinc_spans_any(prompt: str, form: str, init_v: str) -> tuple[tuple[int, int], tuple[int, int]]:
    """Return (init_val_span, inc_one_span) for compute_inc forms A, A2, A3, or B."""
    f_arg = "A2" if form == "A3" else form
    init_sp, _op_sp, one_sp = fb_mod.parse_compute_inc_spans(prompt, f_arg, init_v)
    assert prompt[init_sp[0]:init_sp[1]] == init_v, f"init mismatch {form}: {prompt[init_sp[0]:init_sp[1]]!r} vs {init_v!r}"
    assert prompt[one_sp[0]:one_sp[1]] == "1", f"one mismatch {form}: {prompt[one_sp[0]:one_sp[1]]!r}"
    return init_sp, one_sp


def capture_4head_cinc_attn(
    model: Any,
    ids_list: list[list[int]],
    pos_init: list[int],
    pos_one: list[int],
    pad_id: int,
    batch_size: int = 32,
) -> dict[str, dict[str, float]]:
    """Capture mean attention at t_read onto init_x and '1' for CHOOSER_4 (eager fwd, zero double norm)."""
    import torch
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    device = next(model.parameters()).device
    layers_needed = sorted({l for l, _ in CHOOSER_4})
    by_l: dict[int, list[int]] = {}
    for l, h in CHOOSER_4:
        by_l.setdefault(l, []).append(h)

    acc_init = {f"L{l}H{h}": 0.0 for l, h in CHOOSER_4}
    acc_one = {f"L{l}H{h}": 0.0 for l, h in CHOOSER_4}
    n_tot = len(ids_list)

    orig_fwds: list[tuple[Any, Any]] = []
    ctx: dict[str, Any] = {}
    try:
        import types
        for li in layers_needed:
            attn = model.model.layers[li].self_attn
            orig_f = attn.forward
            orig_fwds.append((attn, orig_f))
            qhs = by_l[li]

            def _mk(layer_i: int, qh_l: list[int], base_f: Any):
                def _wrap(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
                    with torch.inference_mode():
                        inp_sh = hidden_states.shape[:-1]
                        hid_sh = (*inp_sh, -1, self.head_dim)
                        q = self.q_norm(self.q_proj(hidden_states).view(hid_sh)).transpose(1, 2)
                        k = self.k_norm(self.k_proj(hidden_states).view(hid_sh)).transpose(1, 2)
                        cos, sin = position_embeddings
                        q, k = apply_rotary_pos_emb(q, k, cos, sin)
                        tr = ctx["tr"]
                        a2 = ctx["a2"]
                        pi = ctx["pi"]
                        po = ctx["po"]
                        bs_c = tr.size(0)
                        bi = torch.arange(bs_c, device=q.device)
                        L_seq = k.size(2)
                        vk = (a2 == 1) & (torch.arange(L_seq, device=q.device).unsqueeze(0) <= tr.unsqueeze(1))
                        gqa = q.size(1) // k.size(1)
                        for hh in qh_l:
                            gg = hh // gqa
                            qr = q[bi, hh, tr, :].float()
                            kg = k[:, gg, :, :].float()
                            sc = torch.bmm(qr.unsqueeze(1), kg.transpose(1, 2)).squeeze(1) * float(self.scaling)
                            sc = sc.masked_fill(~vk, -1e9)
                            pr = torch.softmax(sc, dim=-1)
                            acc_init[f"L{layer_i}H{hh}"] += float(pr[bi, pi].sum().item())
                            acc_one[f"L{layer_i}H{hh}"] += float(pr[bi, po].sum().item())
                    return base_f(hidden_states, position_embeddings, attention_mask, past_key_values=past_key_values, **kwargs)
                return _wrap

            attn.forward = types.MethodType(_mk(li, qhs, orig_f), attn)

        with torch.inference_mode():
            for s0 in range(0, n_tot, batch_size):
                e0 = min(n_tot, s0 + batch_size)
                bs_c = e0 - s0
                sub = ids_list[s0:e0]
                ml = max(len(x) for x in sub)
                inp = torch.full((bs_c, ml), pad_id, dtype=torch.long, device=device)
                att = torch.zeros((bs_c, ml), dtype=torch.long, device=device)
                for j, x in enumerate(sub):
                    inp[j, :len(x)] = torch.tensor(x, dtype=torch.long, device=device)
                    att[j, :len(x)] = 1
                ctx["tr"] = torch.tensor([len(x) - 1 for x in sub], dtype=torch.long, device=device)
                ctx["a2"] = att
                ctx["pi"] = torch.tensor(pos_init[s0:e0], dtype=torch.long, device=device)
                ctx["po"] = torch.tensor(pos_one[s0:e0], dtype=torch.long, device=device)
                _ = model.model(input_ids=inp, attention_mask=att, use_cache=False)
    finally:
        for attn, orig_f in orig_fwds:
            attn.forward = orig_f

    return {
        h: {"init_x": round(acc_init[h] / n_tot, 5), "inc_one": round(acc_one[h] / n_tot, 5)}
        for h in sorted(acc_init.keys())
    }


def compute_same_items_audit(
    seeds_t1: dict[str, np.ndarray],
    lk2_items: list[dict[str, Any]],
    d10_tids: np.ndarray,
) -> dict[str, Any]:
    """~13:35 PT Item 2a SAME_ITEMS audit (>= 80% of each seed's misses shared by all 3 seeds)."""
    tid_to_d = {int(d10_tids[d]): str(d) for d in range(10)}
    ans_t = np.array([int(d10_tids[int(x["ans_val"])]) for x in lk2_items], dtype=np.int32)
    fst_t = np.array([int(d10_tids[int(x["stale_vals"][0])]) for x in lk2_items], dtype=np.int32)
    miss_sets: dict[str, set[int]] = {}
    pred_types: dict[str, dict[str, int]] = {}
    for s_tag, t1 in seeds_t1.items():
        ms = [int(i) for i in np.where(t1 != ans_t)[0]]
        miss_sets[s_tag] = set(ms)
        c = Counter()
        for i in ms:
            if int(t1[i]) == int(fst_t[i]):
                c["first_stale"] += 1
            elif int(t1[i]) in tid_to_d:
                c["other_digit"] += 1
            else:
                c["non_digit"] += 1
        pred_types[s_tag] = dict(c)
    union_ids = set().union(*miss_sets.values()) if miss_sets else set()
    freq = Counter(i for ms in miss_sets.values() for i in ms)
    sh3 = sorted(i for i, k in freq.items() if k == len(seeds_t1))
    sh2 = sum(1 for k in freq.values() if k == 2)
    sh1 = sum(1 for k in freq.values() if k == 1)
    counts = {s: len(ms) for s, ms in miss_sets.items()}
    if all(v == 0 for v in counts.values()):
        min_share = 1.0
        reading = "ZERO_MISSES"
    elif any(v == 0 for v in counts.values()):
        min_share = 0.0
        reading = "DIFFERENT_ITEMS"
    else:
        min_share = min(len(sh3) / float(v) for v in counts.values())
        reading = "SAME_ITEMS" if min_share >= 0.80 else "DIFFERENT_ITEMS"
    return {
        "miss_counts_per_seed": counts,
        "union_n": len(union_ids),
        "shared_by_3_seeds": len(sh3),
        "shared_by_2_seeds": sh2,
        "shared_by_1_seed": sh1,
        "min_seed_share_in_all3": round(min_share, 5),
        "reading": reading,
        "pred_type_on_misses": pred_types,
        "shared3_layout": dict(Counter(lk2_items[i]["layout"] for i in sh3)),
        "shared3_is_recent": dict(Counter(str(bool(lk2_items[i]["is_recent"])) for i in sh3)),
        "shared3_ans_val": dict(Counter(str(lk2_items[i]["ans_val"]) for i in sh3)),
    }


def mode_self_test() -> None:
    t0 = time.time()
    s2_spec = rt_mod.head_kv_spec(HEAD_GROUPS["S2_AIM"])
    aim_spec = rt_mod.head_kv_spec(HEAD_GROUPS["AIM"])
    assert s2_spec["n_trainable_params"] == 393216, s2_spec
    assert aim_spec["n_trainable_params"] == 917504, aim_spec

    # Verify compute_inc span parser on A, A2, A3, B
    cs = gc_mod.generate_census_dataset(seed=20261299, n_per_form=40)
    for it in cs["compute_inc"]["A"][:10]:
        iv = str(int(it["ans_str"]) - 1)
        parse_cinc_spans_any(it["prompt"], "A", iv)
        parse_cinc_spans_any(cw_mod.to_form_a2(it["prompt"]), "A2", iv)
        parse_cinc_spans_any(cw_mod.to_form_a3(it["prompt"]), "A3", iv)
    for it in cs["compute_inc"]["B"][:10]:
        iv = str(int(it["ans_str"]) - 1)
        parse_cinc_spans_any(it["prompt"], "B", iv)

    # Verify scope V1/V2 generator
    sc = fb_mod.generate_scope_v1_v2(seed=SEED_SCOPE_V1V2, n_per_cell=20, exclude_prompts=set())
    assert len(sc["V1"]["A"]) == 20 and len(sc["V2"]["B"]) == 20

    # Verify SAME_ITEMS logic
    fake_d = np.arange(10, dtype=np.int32)
    fake_lk = [{"ans_val": 3, "stale_vals": [7], "layout": "table_rows", "is_recent": False} for _ in range(10)]
    t1_a = np.full(10, 3, dtype=np.int32); t1_a[[0, 1, 2, 3, 4]] = 5
    t1_b = np.full(10, 3, dtype=np.int32); t1_b[[0, 1, 2, 3, 4]] = 5
    t1_c = np.full(10, 3, dtype=np.int32); t1_c[[0, 1, 2, 3, 4, 6]] = 5
    sa = compute_same_items_audit({"s101": t1_a, "s102": t1_b, "s103": t1_c}, fake_lk, fake_d)
    assert sa["reading"] == "SAME_ITEMS" and sa["shared_by_3_seeds"] == 5

    # Verify existing AIM_s101 SHA if running on dreamer
    p_a101 = Path.home() / "systemone/saved_livesync_ckpts/chooser_retrain/delta_AIM_s101.pt"
    if p_a101.exists():
        got = sha256_file(p_a101)
        assert got == EXPECTED_AIM_S101_SHA, f"delta_AIM_s101.pt SHA mismatch: {got}"

    print(json.dumps({
        "status": "SELF_TEST_PASS",
        "script_sha256": sha256_file(Path(__file__)),
        "s2_aim_params": s2_spec["n_trainable_params"],
        "aim_params": aim_spec["n_trainable_params"],
        "elapsed_sec": round(time.time() - t0, 2),
    }))


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available()
    device = torch.device("cuda:0")

    hf_hub = Path(args.hf_hub_dir)
    ckpt_dir = Path(args.ckpt_dir)
    data_dir = Path(args.data_dir)
    out_p = Path(args.out_json)
    meta_sidecar = ckpt_dir / "aim_two_heads_train_meta_20261206.json"
    bnd_ref_p = OUT_DIR_DEFAULT / "exploratory_boundary_report.json"
    snap_06 = hf_hub / f"models--Qwen--Qwen3-0.6B-Base/snapshots/{REV_Q06}"

    # Verify existing delta_AIM_s101.pt bit-exact
    p_a101 = ckpt_dir / "delta_AIM_s101.pt"
    assert p_a101.exists(), f"Missing {p_a101}"
    assert sha256_file(p_a101) == EXPECTED_AIM_S101_SHA, "delta_AIM_s101.pt SHA mismatch!"

    tok = AutoTokenizer.from_pretrained(str(snap_06), local_files_only=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    d10_tids = np.array([int(tok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)], dtype=np.int32)
    tid_to_digit = {int(d10_tids[d]): str(d) for d in range(10)}
    tid_one = int(d10_tids[1])

    # =========================================================================
    # CPU INIT BEFORE GPU LOAD (Rule b)
    # =========================================================================
    print("[INIT] Building frozen BOUNDARY evaluation suites + scope V1/V2 (CPU) ...", flush=True)
    cd = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_DISC, n_per_form=160)
    cc = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_CONF, n_per_form=160)
    rw = gc_mod.generate_census_dataset(seed=20261266, n_per_form=160)
    prior_c = {it["prompt"] for sp in (cd, cc, rw) for f in gc_mod.FAMILIES_12 for fm in ("A", "B") for it in sp[f][fm]}
    c2 = gc_mod.generate_census_dataset(seed=bnd_mod.SEED_CENSUS_CONF2, n_per_form=160, exclude_prompts=prior_c)
    sha_c2 = gc_mod.prompts_sha256([it["prompt"] for f in gc_mod.FAMILIES_12 for fm in ("A", "B") for it in c2[f][fm]])

    lk2_fresh = rt_mod.base_mod.generate_lookup_dataset(seed=bnd_mod.SEED_LOOKUP_2A_FRESH, n_per_cell=160)
    lk3_fresh = gc_mod.pa_mod.generate_three_assign_dataset(seed=bnd_mod.SEED_LOOKUP_3A_FRESH, n_per_cell=160)
    sha_lk2 = gc_mod.prompts_sha256([x["prompt"] for x in lk2_fresh])
    sha_lk3 = gc_mod.prompts_sha256([x["prompt"] for x in lk3_fresh])

    prior_scope = prior_c | {it["prompt"] for f in gc_mod.FAMILIES_12 for fm in ("A", "B") for it in c2[f][fm]}
    scope_set = fb_mod.generate_scope_v1_v2(seed=SEED_SCOPE_V1V2, n_per_cell=160, exclude_prompts=prior_scope)
    sha_scope = gc_mod.prompts_sha256([it["prompt"] for v in ("V1", "V2") for fm in ("A", "B") for it in scope_set[v][fm]])

    r1_old = {x["prompt"] for x in ob_mod.generate_r1_dataset(seed=20261260, n_total=640, executable_live=False)}
    r1_fresh = ob_mod.generate_r1_dataset(seed=bnd_mod.SEED_R1_FRESH, n_total=640, executable_live=False, exclude_prompts=r1_old)
    sha_r1 = gc_mod.prompts_sha256([x["prompt"] for x in r1_fresh])

    th_fresh = wt_mod.generate_thread_check_dataset(seed=bnd_mod.SEED_THREAD_FRESH, n_per_layout=160)
    sha_th = gc_mod.prompts_sha256([x["prompt"] for x in th_fresh])

    he_rows = json.loads((data_dir / "humaneval_164.json").read_text())
    mb_rows = json.loads((data_dir / "sanitized-mbpp.json").read_text())
    wt2_lines = json.loads((data_dir / "wikitext2_raw_test.json").read_text())
    vault_texts = [str(json.loads(l)["text"]) for l in (data_dir / "fresh_code_vault_1000.jsonl").read_text().splitlines() if l.strip()]
    r2_probs, r2_meta = ob_mod.prepare_r2_r3_problems(he_rows, mb_rows, tok)
    n_r2 = len(r2_probs)
    assert n_r2 == 455

    # Exact dataset SHA parity vs committed BOUNDARY report
    bnd_ref = json.loads(bnd_ref_p.read_text())
    assert sha_c2 == bnd_ref["dataset_shas"]["census_confirm2_20261271"], "c2 SHA drift!"
    assert sha_lk2 == bnd_ref["dataset_shas"]["lookup_2a_fresh_20261272"], "lk2 SHA drift!"
    assert sha_lk3 == bnd_ref["dataset_shas"]["lookup_3a_fresh_20261278"], "lk3 SHA drift!"
    assert sha_r1 == bnd_ref["dataset_shas"]["r1_fresh_20261273"], "r1 SHA drift!"
    assert sha_th == bnd_ref["dataset_shas"]["thread_fresh_20261277"], "th SHA drift!"

    # Training & tune splits (exact rt_mod AIM recipe)
    tr_items = rt_mod.base_mod.generate_lookup_dataset(seed=rt_mod.SEED_REPAIR_TRAIN, n_per_cell=rt_mod.N_PER_CELL_TRAIN)
    tu_items = rt_mod.base_mod.generate_lookup_dataset(seed=rt_mod.SEED_REPAIR_TUNE, n_per_cell=rt_mod.N_PER_CELL_TUNE)
    tr_tok, digit_id_list = rt_mod.base_mod.tokenize_and_locate(tr_items, tok)
    rt_mod.cu_mod.enrich_tok_items(tr_tok)
    tu_ids = [tok.encode(x["prompt"], add_special_tokens=True) for x in tu_items]
    tu_ans_t = np.array([digit_id_list[int(x["ans_val"])] for x in tu_items], dtype=np.int32)
    pack = rt_mod.load_frames_pack_ids(str(data_dir / "live_sync_frames_pack.npz"))

    # Pre-locate compute_inc A, A2, A3, B token spans for 4-head attn read
    cinc_attn_data: dict[str, tuple[list[list[int]], list[int], list[int]]] = {}
    for fm in ("A", "A2", "A3", "B"):
        src = c2["compute_inc"]["B"] if fm == "B" else c2["compute_inc"]["A"]
        ids_l, pi_l, po_l = [], [], []
        for it in src:
            pr = it["prompt"]
            if fm == "A2":
                pr = cw_mod.to_form_a2(pr)
            elif fm == "A3":
                pr = cw_mod.to_form_a3(pr)
            iv = str(int(it["ans_str"]) - 1)
            isp, osp = parse_cinc_spans_any(pr, fm, iv)
            pi = fb_mod.locate_single_char_tok(tok, pr, isp[0], isp[1], iv)
            po = fb_mod.locate_single_char_tok(tok, pr, osp[0], osp[1], "1")
            ids_l.append(tok.encode(pr, add_special_tokens=True))
            pi_l.append(pi)
            po_l.append(po)
        cinc_attn_data[fm] = (ids_l, pi_l, po_l)

    print(f"[INIT OK] Exact BOUNDARY dataset SHAs verified | scope={sha_scope[:12]} ({time.time()-t0:.1f}s)", flush=True)

    # =========================================================================
    # STAGE 1: TRAIN 5 NEW 500-STEP AIM ARMS (S2_AIM s101..103, AIM s102..103)
    # =========================================================================
    saved_meta: dict[str, Any] = json.loads(meta_sidecar.read_text()) if meta_sidecar.exists() else {}
    need_train = [x for x in ARM_DELTAS if x[4] and not (ckpt_dir / x[3]).exists()]
    print(f"\n==================== [STAGE 1] TRAINING {len(need_train)} NEW AIM ARMS (lr={LOCKED_AIM_LR}) ====================", flush=True)

    stu = AutoModelForCausalLM.from_pretrained(str(snap_06), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to(device)
    stu.eval()
    base_sd_cpu = {k: v.detach().cpu().clone() for k, v in stu.state_dict().items()}

    # Mandatory startup logit parity assert (catches any double-RMSNorm immediately!)
    with torch.inference_mode():
        chk_ids = tu_ids[:8]
        ml_c = max(len(x) for x in chk_ids)
        inp_c = torch.full((8, ml_c), pad_id, dtype=torch.long, device=device)
        am_c = torch.zeros((8, ml_c), dtype=torch.long, device=device)
        for bi, x in enumerate(chk_ids):
            inp_c[bi, :len(x)] = torch.tensor(x, dtype=torch.long, device=device)
            am_c[bi, :len(x)] = 1
        ref_lg = stu(input_ids=inp_c, attention_mask=am_c, use_cache=False).logits
        last_c = torch.tensor([len(x) - 1 for x in chk_ids], dtype=torch.long, device=device)
        d10_t_chk = torch.tensor(d10_tids.tolist(), dtype=torch.long, device=device)
        ref_d10 = ref_lg[torch.arange(8, device=device), last_c].index_select(1, d10_t_chk).float().cpu().numpy()
    _, clg_chk = bnd_mod.eval_final_fp32_batched(stu, chk_ids, pad_id, d10_tids.tolist(), batch_size=8)
    max_lg_err = float(np.max(np.abs(clg_chk - ref_d10)))
    assert max_lg_err < 0.25, f"Logit parity failed: {max_lg_err}"
    unt_tu = bnd_mod.eval_tune_acc_noninvasive(stu, tu_ids, tu_ans_t, pad_id, device)
    assert 0.20 <= unt_tu <= 0.55, f"Unexpected untouched tune400={unt_tu}"
    print(f"  [PARITY OK] max|clg_fp32 - model.logits|={max_lg_err:.5f} | untouched tune400={unt_tu:.4f}", flush=True)

    if need_train:
        ref = AutoModelForCausalLM.from_pretrained(str(snap_06), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to(device)
        ref.eval()
        for p in ref.parameters():
            p.requires_grad_(False)
        for idx_t, (arm_name, grp, seed, dfn, _) in enumerate(need_train):
            dp = ckpt_dir / dfn
            print(f"  [TRAIN {idx_t+1}/{len(need_train)}] {arm_name:12s} heads={HEAD_GROUPS[grp]} seed={seed} -> {dfn} ...", flush=True)
            tm = rt_mod.train_one_arm(
                stu=stu,
                ref=ref,
                init_sd_cpu=base_sd_cpu,
                train_tok_items=tr_tok,
                digit_id_list=digit_id_list,
                pack=pack,
                pad_id=pad_id,
                device=device,
                heads=HEAD_GROUPS[grp],
                loss_kind="AIM",
                lr=LOCKED_AIM_LR,
                steps=FULL_STEPS,
                warmup=FULL_WARMUP,
                seed=seed,
                base_tag="step0",
                save_delta_path=dp,
                verify_aim_parity=(idx_t == 0),
            )
            tu_after = bnd_mod.eval_tune_acc_noninvasive(stu, tu_ids, tu_ans_t, pad_id, device)
            tm["final_tune_acc_400"] = round(float(tu_after), 5)
            saved_meta[arm_name] = tm
            meta_sidecar.write_text(json.dumps(saved_meta, indent=2))
            print(
                f"    DONE {arm_name:12s} in {tm['train_elapsed_sec']:.1f}s | tune400={tu_after:.4f} "
                f"| final={tm['final_step_metrics']} | aim_parity={tm['aim_parity_max_abs_diff']} "
                f"| sha={tm['merge_audit']['delta_sha256'][:12]}",
                flush=True,
            )
        del ref
        gc.collect()
        torch.cuda.empty_cache()

    delta_shas = {a: sha256_file(ckpt_dir / dfn) for a, _, _, dfn, _ in ARM_DELTAS}

    # =========================================================================
    # STAGE 2: FULL EVALUATION OF ALL 7 ARMS (GPU)
    # =========================================================================
    print(f"\n==================== [STAGE 2] FULL GPU EVAL ({len(EVAL_ARMS)} ARMS) ====================", flush=True)
    all_cls_set: set[int] = set(int(x) for x in d10_tids)
    for fam in gc_mod.FAMILIES_12:
        for fm in ("A", "B"):
            for cs in c2[fam][fm][0]["classes_str"]:
                all_cls_set.add(int(tok.encode(str(cs), add_special_tokens=False)[0]))
    all_cls = sorted(all_cls_set)
    tid_to_cp = {t: i for i, t in enumerate(all_cls)}
    d10_cp = np.array([tid_to_cp[int(t)] for t in d10_tids], dtype=np.int64)

    st_prompts: list[str] = []
    st_meta: dict[str, tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = {}

    def _add_st(key: str, ps: list[str], ans_s: list[str], cmp_s: list[str], cls_s: list[str]) -> None:
        i0 = len(st_prompts)
        st_prompts.extend(ps)
        at = np.array([int(tok.encode(str(x), add_special_tokens=False)[0]) for x in ans_s], dtype=np.int32)
        ct = np.array([int(tok.encode(str(x), add_special_tokens=False)[0]) for x in cmp_s], dtype=np.int32)
        cl = np.array([int(tok.encode(str(x), add_special_tokens=False)[0]) for x in cls_s], dtype=np.int32)
        st_meta[key] = (i0, len(st_prompts), at, ct, cl)

    for fam in gc_mod.FAMILIES_12:
        for fm in ("A", "B"):
            its = c2[fam][fm]
            _add_st(f"c2:{fam}:{fm}", [x["prompt"] for x in its], [x["ans_str"] for x in its], [x["comp_str"] for x in its], its[0]["classes_str"])
        if fam in FAMS_3:
            its = c2[fam]["A"]
            _add_st(f"c2:{fam}:A2", [cw_mod.to_form_a2(x["prompt"]) for x in its], [x["ans_str"] for x in its], [x["comp_str"] for x in its], its[0]["classes_str"])
            _add_st(f"c2:{fam}:A3", [cw_mod.to_form_a3(x["prompt"]) for x in its], [x["ans_str"] for x in its], [x["comp_str"] for x in its], its[0]["classes_str"])

    for v in ("V1", "V2"):
        for fm in ("A", "B"):
            its = scope_set[v][fm]
            _add_st(f"scope:{v}:{fm}", [x["prompt"] for x in its], [x["ans_str"] for x in its], [x["comp_str"] for x in its], its[0]["classes_str"])

    _add_st("lk2_fresh", [x["prompt"] for x in lk2_fresh], [str(x["ans_val"]) for x in lk2_fresh], [str(x["stale_vals"][0]) for x in lk2_fresh], gc_mod.DIGITS_10)
    _add_st("lk3_fresh", [x["prompt"] for x in lk3_fresh], [str(x["ans_val"]) for x in lk3_fresh], [str(x["val_first"]) for x in lk3_fresh], gc_mod.DIGITS_10)
    st_ids = [tok.encode(p, add_special_tokens=True) for p in st_prompts]
    th_ids_t1 = [tok.encode(x["prompt"], add_special_tokens=True) for x in th_fresh]

    r2_fc_ids, r2_fc_tids, r2_fc_pos = [], [], []
    for cn in ob_mod.R2_CONDS:
        for pr in r2_probs:
            fc = pr["forced_choice"][cn]
            r2_fc_ids.append(fc["prefix_ids"])
            r2_fc_tids.append((fc["tid_fix"], fc["tid_bug"]))
            r2_fc_pos.append((fc["pos_fix_div"], fc["pos_bug_div"]))

    r1_prompts = [x["prompt"] for x in r1_fresh]
    r2_2c_prompts = [pr["prompts_r2"]["labelled_fixed_first"] for pr in r2_probs]
    r2_2c_maxnew = [min(192, max(48, pr["ref_tok_len"] + 40)) for pr in r2_probs]
    he_prompts = [r["prompt"] for r in he_rows]
    mb_prompts = []
    for r in mb_rows:
        sig = next((ln for ln in str(r["code"]).splitlines() if ln.lstrip().startswith("def ")), "")
        mb_prompts.append(f'"""\n{r["prompt"]}\nExample test:\n{r["test_list"][0]}\n"""\n{sig}\n')

    lk2_cells = [(x["layout"], bool(x["is_recent"])) for x in lk2_fresh]
    lk3_cells = [(x["layout"], bool(x["is_recent"])) for x in lk3_fresh]

    st_scores: dict[str, dict[str, Any]] = {}
    lk2_t1_raw: dict[str, np.ndarray] = {}
    cinc_attn_scores: dict[str, dict[str, Any]] = {}
    thread_scores: dict[str, dict[str, Any]] = {}
    r2_fc_raw: dict[str, dict[str, np.ndarray]] = {}
    nll_scores: dict[str, dict[str, float]] = {}
    r1_gens: dict[str, list[str]] = {}
    r2_2c_gens: dict[str, list[str]] = {}
    he_gens: dict[str, list[str]] = {}
    mb_gens: dict[str, list[str]] = {}

    for ai, arm_name in enumerate(EVAL_ARMS):
        ta = time.time()
        if arm_name == "untouched":
            stu.load_state_dict(base_sd_cpu, strict=True)
        else:
            dfn = next(x[3] for x in ARM_DELTAS if x[0] == arm_name)
            rt_mod.apply_saved_delta(stu, base_sd_cpu, ckpt_dir / dfn)
        stu.eval()

        ft1, clg = bnd_mod.eval_final_fp32_batched(stu, st_ids, pad_id, all_cls, batch_size=64)
        a_sc: dict[str, Any] = {}
        for k, (i0, i1, at, ct, cl) in st_meta.items():
            cp = np.array([tid_to_cp[int(t)] for t in cl], dtype=np.int64)
            t1 = ft1[i0:i1]
            pr = cl[np.argmax(clg[i0:i1][:, cp], axis=1)]
            ha = (t1 == at).astype(np.float64)
            rec: dict[str, Any] = {
                "said_any": round(float(ha.mean()), 5),
                "comp_any": round(float((t1 == ct).mean()), 5),
                "said_rst": round(float((pr == at).mean()), 5),
                "comp_rst": round(float((pr == ct).mean()), 5),
            }
            if ":compute_inc:" in k:
                p10 = d10_tids[np.argmax(clg[i0:i1][:, d10_cp], axis=1)]
                rec["said_10d"] = round(float((p10 == at).mean()), 5)
                rec["comp_initx_10d"] = round(float((p10 == ct).mean()), 5)
                rec["pred_digit_1_any"] = round(float((t1 == tid_one).mean()), 5)
                m_n1 = (ct != tid_one)
                rec["pred_digit_1_when_init_neq1"] = round(float(((t1 == tid_one) & m_n1).sum() / float(len(t1))), 5)
                rec["pred_digit_1_cond_init_neq1"] = round(float((t1[m_n1] == tid_one).mean()), 5)
            if k == "lk2_fresh":
                lk2_t1_raw[arm_name] = t1.copy()
                rec["by_cell"] = {
                    f"{ly}_{'recent' if rc else 'not_recent'}": round(float(np.mean([ha[i] for i, c in enumerate(lk2_cells) if c == (ly, rc)])), 5)
                    for ly, rc in sorted(set(lk2_cells))
                }
            if k == "lk3_fresh":
                rec["by_cell"] = {
                    f"{ly}_{'recent' if rc else 'not_recent'}": round(float(np.mean([ha[i] for i, c in enumerate(lk3_cells) if c == (ly, rc)])), 5)
                    for ly, rc in sorted(set(lk3_cells))
                }
            a_sc[k] = rec
        st_scores[arm_name] = a_sc

        # Exact BOUNDARY reference parity check on untouched and AIM_s101
        if arm_name in ("untouched", "AIM_s101"):
            ref_st = bnd_ref["per_arm_single_token"][arm_name]
            for ck in ("lk2_fresh", "c2:lookup_3assign:A3", "c2:compute_inc:A2", "c2:var_shadowing:A"):
                diff_v = abs(a_sc[ck]["said_any"] - ref_st[ck]["said_any"])
                assert diff_v <= 0.0063, f"Parity drift {arm_name} {ck}: {a_sc[ck]['said_any']} vs {ref_st[ck]['said_any']}"

        # compute_inc 4-head attention
        cinc_attn_scores[arm_name] = {
            fm: capture_4head_cinc_attn(stu, *cinc_attn_data[fm], pad_id=pad_id, batch_size=32)
            for fm in ("A3", "A2", "A", "B")
        }

        # Thread check (2 tokens)
        pt1, _ = bnd_mod.eval_final_fp32_batched(stu, th_ids_t1, pad_id, d10_tids.tolist(), batch_size=64)
        th_ids_t2 = [ids + [int(pt1[i])] for i, ids in enumerate(th_ids_t1)]
        pt2, _ = bnd_mod.eval_final_fp32_batched(stu, th_ids_t2, pad_id, d10_tids.tolist(), batch_size=64)
        cnts = Counter(wt_mod.classify_two_digit_answer(tid_to_digit.get(int(pt1[i])), tid_to_digit.get(int(pt2[i])), it) for i, it in enumerate(th_fresh))
        nth = float(len(th_fresh))
        mx_c = cnts["mixed_latest_stale"] + cnts["mixed_other_pair"]
        thread_scores[arm_name] = {
            "n": len(th_fresh),
            "exact_latest": round(cnts["exact_latest"] / nth, 5),
            "mixed_total": round(mx_c / nth, 5),
            "unmapped_digit": round(cnts["unmapped_digit"] / nth, 5),
            "counts": dict(cnts),
        }

        # Open-book R2 2d forced choice
        lf, lb, af, ab = ob_mod.capture_4head_attn_and_pair_logits(stu, r2_fc_ids, r2_fc_tids, r2_fc_pos, pad_id, batch_size=32)
        r2_fc_raw[arm_name] = {"lg_fix": lf, "lg_bug": lb, "att_fix": af.mean(axis=1), "att_bug": ab.mean(axis=1)}

        # WT2 & Vault NLL
        wt2, _ = rt_mod.sync_mod._eval_wikitext2_nll(stu, tok, wt2_lines)
        vlt, _ = rt_mod.sync_mod._eval_lm_nll_per_item(stu, tok, vault_texts)
        nll_scores[arm_name] = {"wt2_nll": round(float(wt2), 6), "vault_nll": round(float(vlt), 6)}

        # Greedy generations: R1 (640), R2 2c (455), HE (164), MBPP (427)
        r1_gens[arm_name] = [rt_mod.sync_mod._truncate_python_completion(s) for s in ob_mod.batch_greedy_generate(stu, tok, r1_prompts, [16] * len(r1_prompts), pad_id, batch_size=64)]
        r2_2c_gens[arm_name] = [rt_mod.sync_mod._truncate_python_completion(s) for s in ob_mod.batch_greedy_generate(stu, tok, r2_2c_prompts, r2_2c_maxnew, pad_id, batch_size=32)]
        he_gens[arm_name] = [rt_mod.sync_mod._truncate_python_completion(s) for s in ob_mod.batch_greedy_generate(stu, tok, he_prompts, [192] * len(he_prompts), pad_id, batch_size=32)]
        mb_gens[arm_name] = [rt_mod.sync_mod._truncate_python_completion(s) for s in ob_mod.batch_greedy_generate(stu, tok, mb_prompts, [192] * len(mb_prompts), pad_id, batch_size=48)]

        print(
            f"  [EVAL {ai+1}/{len(EVAL_ARMS)}] {arm_name:12s} ({time.time()-ta:.1f}s) | "
            f"lk2={a_sc['lk2_fresh']['said_any']:.4f} lk3={a_sc['lk3_fresh']['said_any']:.4f} "
            f"l3A3={a_sc['c2:lookup_3assign:A3']['said_any']:.3f} cIncA3/A2={a_sc['c2:compute_inc:A3']['said_any']:.3f}/{a_sc['c2:compute_inc:A2']['said_any']:.3f} "
            f"vsA={a_sc['c2:var_shadowing:A']['said_any']:.3f} scPy={a_sc['scope:V1:A']['said_any']:.2f}/{a_sc['scope:V2:A']['said_any']:.2f} "
            f"wt2={wt2:.5f}",
            flush=True,
        )

    # STRICT RULE (b): UNLOAD GPU BEFORE CPU SANDBOX!
    del stu, base_sd_cpu
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 3: DEDUPLICATED CPU SANDBOX (GPU EMPTY)
    # =========================================================================
    print("\n==================== [STAGE 3] DEDUPLICATED CPU SANDBOX (GPU UNLOADED) ====================", flush=True)
    tsb = time.time()
    uniq_codes: dict[str, str] = {}
    r1_keys, r2_keys, he_keys, mb_keys = {}, {}, {}, {}

    def _reg(code: str) -> str:
        hk = hashlib.sha256(code.encode("utf-8", errors="replace")).hexdigest()[:24]
        if hk not in uniq_codes:
            uniq_codes[hk] = code
        return hk

    for arm in EVAL_ARMS:
        r1_keys[arm] = [_reg(((x["preamble"] + "\n" if x["preamble"] else "") + x["stub"] + g + "\n" + x["test_code"])) for x, g in zip(r1_fresh, r1_gens[arm])]
        r2_keys[arm] = [_reg(pr["imports_prefix"] + pr["stub"] + g + pr["test_tail"]) for pr, g in zip(r2_probs, r2_2c_gens[arm])]
        he_keys[arm] = [_reg(r["prompt"] + g + "\n" + r["test"] + f"\ncheck({r['entry_point']})\n") for r, g in zip(he_rows, he_gens[arm])]
        mb_keys[arm] = [_reg("\n".join(r.get("test_imports", [])) + "\n" + mp + g + "\n" + "\n".join(r["test_list"]) + "\n") for r, mp, g in zip(mb_rows, mb_prompts, mb_gens[arm])]

    print(f"  Executing {len(uniq_codes)} unique scripts (4 workers, timeout=5s) ...", flush=True)
    sb_res = bnd_mod.run_dedup_sandbox(uniq_codes, max_workers=4, timeout_sec=5.0)
    print(f"  Sandbox done in {time.time()-tsb:.1f}s ({sum(sb_res.values())}/{len(sb_res)} passed)", flush=True)
    del uniq_codes, r1_gens, r2_2c_gens, he_gens, mb_gens  # ZERO text stored

    r1_hits = {a: np.array([1.0 if sb_res[k] else 0.0 for k in r1_keys[a]], dtype=np.float64) for a in EVAL_ARMS}
    r2_2c_hits = {a: np.array([1.0 if sb_res[k] else 0.0 for k in r2_keys[a]], dtype=np.float64) for a in EVAL_ARMS}
    he_hits = {a: np.array([1.0 if sb_res[k] else 0.0 for k in he_keys[a]], dtype=np.float64) for a in EVAL_ARMS}
    mb_hits = {a: np.array([1.0 if sb_res[k] else 0.0 for k in mb_keys[a]], dtype=np.float64) for a in EVAL_ARMS}

    r1_stale_m = np.array([bool(x["stale"]) for x in r1_fresh])
    r1_comp_m = np.array([bool(x["compute"]) for x in r1_fresh])

    def _ord_vec(a: str) -> np.ndarray:
        lf, lb = r2_fc_raw[a]["lg_fix"], r2_fc_raw[a]["lg_bug"]
        s2 = (lf[2 * n_r2 : 3 * n_r2] > lb[2 * n_r2 : 3 * n_r2]).astype(np.float64)
        s3 = (lb[3 * n_r2 : 4 * n_r2] > lf[3 * n_r2 : 4 * n_r2]).astype(np.float64)
        return 0.5 * ((2.0 * s2 - 1.0) + (2.0 * s3 - 1.0))

    def _lff_vec(a: str) -> np.ndarray:
        return (r2_fc_raw[a]["lg_fix"][n_r2 : 2 * n_r2] > r2_fc_raw[a]["lg_bug"][n_r2 : 2 * n_r2]).astype(np.float64)

    u_ord = _ord_vec("untouched")
    u_lff = _lff_vec("untouched")
    u_wt2 = nll_scores["untouched"]["wt2_nll"]
    u_vlt = nll_scores["untouched"]["vault_nll"]

    groups = {
        "untouched": ["untouched"],
        "S2_AIM_3s": ["S2_AIM_s101", "S2_AIM_s102", "S2_AIM_s103"],
        "AIM_3s":    ["AIM_s101", "AIM_s102", "AIM_s103"],
    }
    grp_summary: dict[str, Any] = {}
    for gi, (gname, arms) in enumerate(groups.items()):
        n_p = 0 if gname == "untouched" else rt_mod.head_kv_spec(HEAD_GROUPS["S2_AIM" if gname == "S2_AIM_3s" else "AIM"])["n_trainable_params"]
        ord_mat = np.mean([_ord_vec(a) for a in arms], axis=0)
        lff_mat = np.mean([_lff_vec(a) for a in arms], axis=0)
        r1_mat = np.mean([r1_hits[a] for a in arms], axis=0)
        r2_mat = np.mean([r2_2c_hits[a] for a in arms], axis=0)
        he_mat = np.mean([he_hits[a] for a in arms], axis=0)
        mb_mat = np.mean([mb_hits[a] for a in arms], axis=0)
        d_ord_ci = bnd_mod.boot_ci_975(ord_mat - u_ord, seed=202612800 + gi * 10 + 1)
        ord_read = "REFERENCE" if gname == "untouched" else ("LATEST_PREFERENCE_UP" if d_ord_ci["ci975"][0] > 0 else ("FIRST_PREFERENCE_UP" if d_ord_ci["ci975"][1] < 0 else "NO_SHIFT"))

        sc_v1a = float(np.mean([st_scores[a]["scope:V1:A"]["said_any"] for a in arms]))
        sc_v2a = float(np.mean([st_scores[a]["scope:V2:A"]["said_any"] for a in arms]))
        sc_v1b = float(np.mean([st_scores[a]["scope:V1:B"]["said_any"] for a in arms]))
        sc_v2b = float(np.mean([st_scores[a]["scope:V2:B"]["said_any"] for a in arms]))

        c2_12_pool = {}
        for fam in gc_mod.FAMILIES_12:
            f_a = "A2" if fam in FAMS_3 else "A"
            c2_12_pool[fam] = round(float(np.mean([0.5 * (st_scores[a][f"c2:{fam}:{f_a}"]["said_any"] + st_scores[a][f"c2:{fam}:B"]["said_any"]) for a in arms])), 5)

        c2_12_pool_a3 = dict(c2_12_pool)
        for fam in FAMS_3:
            c2_12_pool_a3[fam] = round(float(np.mean([0.5 * (st_scores[a][f"c2:{fam}:A3"]["said_any"] + st_scores[a][f"c2:{fam}:B"]["said_any"]) for a in arms])), 5)

        grp_summary[gname] = {
            "arms": arms,
            "n_params": n_p,
            "weight_pct": round(100.0 * n_p / 596049920.0, 4),
            "lookup_2a_fresh_1280": round(float(np.mean([st_scores[a]["lk2_fresh"]["said_any"] for a in arms])), 5),
            "lookup_2a_fresh_per_seed": [st_scores[a]["lk2_fresh"]["said_any"] for a in arms],
            "lookup_3a_fresh_1280": round(float(np.mean([st_scores[a]["lk3_fresh"]["said_any"] for a in arms])), 5),
            "lookup_3a_fresh_per_seed": [st_scores[a]["lk3_fresh"]["said_any"] for a in arms],
            "c2_primary_A3": {
                "lookup_2assign_any": round(float(np.mean([st_scores[a]["c2:lookup_2assign:A3"]["said_any"] for a in arms])), 5),
                "lookup_3assign_any": round(float(np.mean([st_scores[a]["c2:lookup_3assign:A3"]["said_any"] for a in arms])), 5),
                "compute_inc_any": round(float(np.mean([st_scores[a]["c2:compute_inc:A3"]["said_any"] for a in arms])), 5),
                "compute_inc_rst8": round(float(np.mean([st_scores[a]["c2:compute_inc:A3"]["said_rst"] for a in arms])), 5),
                "compute_inc_initx_10d": round(float(np.mean([st_scores[a]["c2:compute_inc:A3"]["comp_initx_10d"] for a in arms])), 5),
                "compute_inc_pred_1_any": round(float(np.mean([st_scores[a]["c2:compute_inc:A3"]["pred_digit_1_any"] for a in arms])), 5),
                "compute_inc_pred_1_neq1": round(float(np.mean([st_scores[a]["c2:compute_inc:A3"]["pred_digit_1_when_init_neq1"] for a in arms])), 5),
                "per_seed_compute_inc_any": [st_scores[a]["c2:compute_inc:A3"]["said_any"] for a in arms],
            },
            "c2_hinted_A2": {
                "lookup_2assign_any": round(float(np.mean([st_scores[a]["c2:lookup_2assign:A2"]["said_any"] for a in arms])), 5),
                "lookup_3assign_any": round(float(np.mean([st_scores[a]["c2:lookup_3assign:A2"]["said_any"] for a in arms])), 5),
                "compute_inc_any": round(float(np.mean([st_scores[a]["c2:compute_inc:A2"]["said_any"] for a in arms])), 5),
                "compute_inc_rst8": round(float(np.mean([st_scores[a]["c2:compute_inc:A2"]["said_rst"] for a in arms])), 5),
                "compute_inc_initx_10d": round(float(np.mean([st_scores[a]["c2:compute_inc:A2"]["comp_initx_10d"] for a in arms])), 5),
                "compute_inc_pred_1_any": round(float(np.mean([st_scores[a]["c2:compute_inc:A2"]["pred_digit_1_any"] for a in arms])), 5),
                "compute_inc_pred_1_neq1": round(float(np.mean([st_scores[a]["c2:compute_inc:A2"]["pred_digit_1_when_init_neq1"] for a in arms])), 5),
                "per_seed_compute_inc_any": [st_scores[a]["c2:compute_inc:A2"]["said_any"] for a in arms],
            },
            "c2_ambig_A": {
                "lookup_2assign_any": round(float(np.mean([st_scores[a]["c2:lookup_2assign:A"]["said_any"] for a in arms])), 5),
                "lookup_3assign_any": round(float(np.mean([st_scores[a]["c2:lookup_3assign:A"]["said_any"] for a in arms])), 5),
                "compute_inc_any": round(float(np.mean([st_scores[a]["c2:compute_inc:A"]["said_any"] for a in arms])), 5),
            },
            "c2_var_shadowing": {
                "A_any": round(float(np.mean([st_scores[a]["c2:var_shadowing:A"]["said_any"] for a in arms])), 5),
                "B_any": round(float(np.mean([st_scores[a]["c2:var_shadowing:B"]["said_any"] for a in arms])), 5),
                "pooled_any": round(float(np.mean([0.5 * (st_scores[a]["c2:var_shadowing:A"]["said_any"] + st_scores[a]["c2:var_shadowing:B"]["said_any"]) for a in arms])), 5),
                "per_seed_A": [st_scores[a]["c2:var_shadowing:A"]["said_any"] for a in arms],
            },
            "c2_pronoun_reference_pooled": c2_12_pool["pronoun_reference"],
            "c2_all12_pooled_A2ref": c2_12_pool,
            "c2_all12_pooled_A3pri": c2_12_pool_a3,
            "scope_v1_v2_20261270": {
                "python_A": {"V1": round(sc_v1a, 5), "V2": round(sc_v2a, 5), "label": fb_mod.decide_scope_label(sc_v1a, sc_v2a)},
                "prose_B":  {"V1": round(sc_v1b, 5), "V2": round(sc_v2b, 5), "label": fb_mod.decide_scope_label(sc_v1b, sc_v2b)},
            },
            "compute_inc_4head_attn_mean": {
                fm: {
                    h: {
                        "init_x": round(float(np.mean([cinc_attn_scores[a][fm][h]["init_x"] for a in arms])), 5),
                        "inc_one": round(float(np.mean([cinc_attn_scores[a][fm][h]["inc_one"] for a in arms])), 5),
                    }
                    for h in sorted(cinc_attn_scores[arms[0]][fm].keys())
                }
                for fm in ("A3", "A2")
            },
            "thread_check_fresh_480": {
                "exact_latest": round(float(np.mean([thread_scores[a]["exact_latest"] for a in arms])), 5),
                "mixed_total": round(float(np.mean([thread_scores[a]["mixed_total"] for a in arms])), 5),
                "unmapped_digit": round(float(np.mean([thread_scores[a]["unmapped_digit"] for a in arms])), 5),
            },
            "open_book_R1_fresh_640": {
                "note": "OPEN-BOOK SCORE ONLY",
                "overall": round(float(r1_mat.mean()), 5),
                "minus_unt": bnd_mod.boot_ci_975(r1_mat - r1_hits["untouched"], seed=202612800 + gi * 10 + 2),
                "stale_320": round(float(r1_mat[r1_stale_m].mean()), 5),
                "fresh_320": round(float(r1_mat[~r1_stale_m].mean()), 5),
                "fresh_per_seed": [round(float(r1_hits[a][~r1_stale_m].mean()), 5) for a in arms],
                "overall_per_seed": [round(float(r1_hits[a].mean()), 5) for a in arms],
                "use_320": round(float(r1_mat[~r1_comp_m].mean()), 5),
                "compute_320": round(float(r1_mat[r1_comp_m].mean()), 5),
            },
            "open_book_R2_455": {
                "note": "OPEN-BOOK SCORE ONLY",
                "fc_lff_outrank": round(float(lff_mat.mean()), 5),
                "fc_lff_minus_unt": bnd_mod.boot_ci_975(lff_mat - u_lff, seed=202612800 + gi * 10 + 3),
                "fc_ORDER_2nd_minus_1st": round(float(ord_mat.mean()), 5),
                "fc_ORDER_minus_unt": d_ord_ci,
                "fc_ORDER_reading": ord_read,
                "fc_ORDER_per_seed": [round(float(_ord_vec(a).mean()), 5) for a in arms],
                "gen_2c_lff_pass": round(float(r2_mat.mean()), 5),
                "gen_2c_lff_minus_unt": bnd_mod.boot_ci_975(r2_mat - r2_2c_hits["untouched"], seed=202612800 + gi * 10 + 4),
            },
            "cost_measures": {
                "note": "HumanEval and MBPP reported strictly as cost measures; no gain claimed.",
                "wt2_nll": round(float(np.mean([nll_scores[a]["wt2_nll"] for a in arms])), 6),
                "dWT2": round(float(np.mean([nll_scores[a]["wt2_nll"] - u_wt2 for a in arms])), 6),
                "dWT2_per_seed": [round(float(nll_scores[a]["wt2_nll"] - u_wt2), 6) for a in arms],
                "dVault": round(float(np.mean([nll_scores[a]["vault_nll"] - u_vlt for a in arms])), 6),
                "HE_pass1": round(float(he_mat.mean()), 5),
                "HE_minus_unt": bnd_mod.boot_ci_975(he_mat - he_hits["untouched"], seed=202612800 + gi * 10 + 5),
                "HE_per_seed": [round(float(he_hits[a].mean()), 5) for a in arms],
                "MBPP_pass1": round(float(mb_mat.mean()), 5),
                "MBPP_minus_unt": bnd_mod.boot_ci_975(mb_mat - mb_hits["untouched"], seed=202612800 + gi * 10 + 6),
                "MBPP_per_seed": [round(float(mb_hits[a].mean()), 5) for a in arms],
            },
        }

    same_items = {
        "S2_AIM_3s": compute_same_items_audit({f"s{s}": lk2_t1_raw[f"S2_AIM_s{s}"] for s in (101, 102, 103)}, lk2_fresh, d10_tids),
        "AIM_3s":    compute_same_items_audit({f"s{s}": lk2_t1_raw[f"AIM_s{s}"]    for s in (101, 102, 103)}, lk2_fresh, d10_tids),
    }

    # Score registered ~14:15 PT Item 2 predictions on S2_AIM_3s
    s2a = grp_summary["S2_AIM_3s"]
    unt = grp_summary["untouched"]
    u_fresh = unt["open_book_R1_fresh_640"]["fresh_320"]
    s2a_fresh = s2a["open_book_R1_fresh_640"]["fresh_320"]
    preds = {
        "S2_AIM_lk2_fresh_ge_090": {"value": s2a["lookup_2a_fresh_1280"], "threshold": 0.90, "passed": bool(s2a["lookup_2a_fresh_1280"] >= 0.90)},
        "S2_AIM_cinc_A2_any_ge_060": {"value": s2a["c2_hinted_A2"]["compute_inc_any"], "threshold": 0.60, "passed": bool(s2a["c2_hinted_A2"]["compute_inc_any"] >= 0.60), "A3_primary_value": s2a["c2_primary_A3"]["compute_inc_any"]},
        "S2_AIM_R1_fresh_within_003_of_unt": {"value": s2a_fresh, "unt": u_fresh, "delta": round(s2a_fresh - u_fresh, 5), "abs_le_003": bool(abs(s2a_fresh - u_fresh) <= 0.03), "passed": bool(abs(s2a_fresh - u_fresh) <= 0.03)},
        "S2_AIM_dWT2_le_pos0010": {"value": s2a["cost_measures"]["dWT2"], "threshold": 0.0010, "passed": bool(s2a["cost_measures"]["dWT2"] <= 0.0010)},
        "S2_AIM_var_shadowing_le_005_predicted_cost": {"value": s2a["c2_var_shadowing"]["pooled_any"], "A_value": s2a["c2_var_shadowing"]["A_any"], "threshold": 0.05, "passed": bool(s2a["c2_var_shadowing"]["pooled_any"] <= 0.05)},
    }
    preds["all_5_passed"] = all(v["passed"] for v in preds.values() if isinstance(v, dict))

    # Include compact read-only cross-references from BOUNDARY (3af7d4b)
    bnd_crossref = {
        k: {
            "lookup_2a_fresh_1280": bnd_ref["group_3seed_summary"][k]["lookup_2a_fresh_1280"],
            "lookup_3a_fresh_1280": bnd_ref["group_3seed_summary"][k]["lookup_3a_fresh_1280"],
            "c2_l2_A3": bnd_ref["group_3seed_summary"][k]["c2_nocomment_A3"]["lookup_2assign_any"],
            "c2_l3_A3": bnd_ref["group_3seed_summary"][k]["c2_nocomment_A3"]["lookup_3assign_any"],
            "c2_cinc_A3": bnd_ref["group_3seed_summary"][k]["c2_nocomment_A3"]["compute_inc_any"],
            "c2_cinc_A2": bnd_ref["group_3seed_summary"][k]["c2_primary_A2"]["compute_inc_any"],
            "var_shadowing_pooled": bnd_ref["group_3seed_summary"][k]["c2_var_shadowing"]["pooled_any"],
            "pronoun_ref_pooled": bnd_ref["group_3seed_summary"][k]["c2_all12_pooled_any"]["pronoun_reference"],
            "R1_overall": bnd_ref["group_3seed_summary"][k]["open_book_R1_fresh_640"]["overall"],
            "R1_fresh_320": bnd_ref["group_3seed_summary"][k]["open_book_R1_fresh_640"]["fresh_320"],
            "R2_ORDER_delta": bnd_ref["group_3seed_summary"][k]["open_book_R2_455"]["fc_ORDER_minus_unt"],
            "R2_lff_delta": bnd_ref["group_3seed_summary"][k]["open_book_R2_455"]["fc_lff_minus_unt"],
            "R2_2c_delta": bnd_ref["group_3seed_summary"][k]["open_book_R2_455"]["gen_2c_lff_minus_unt"],
            "dWT2": bnd_ref["group_3seed_summary"][k]["cost_measures"]["dWT2"],
            "HE_pass1": bnd_ref["group_3seed_summary"][k]["cost_measures"]["HE_pass1"],
            "MBPP_pass1": bnd_ref["group_3seed_summary"][k]["cost_measures"]["MBPP_pass1"],
        }
        for k in ("S2_3s", "TASK_3s", "CTRL_S2_3s", "CONTROL_4_3s")
    }

    report = {
        "status": "OK",
        "authority_ref": "AUTHOR'S NOTE 2026-12-06 ~14:15 PT Item 2 (paper/PR agent)",
        "primary_form_note": "A3 (clean ending 'assert {name} == ', no comment) is primary; A2 & A reported alongside.",
        "open_book_disclaimer": "R1 and R2 numbers are OPEN-BOOK SCORES ONLY.",
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__)),
        "boundary_ref_report_sha256": sha256_file(bnd_ref_p),
        "hyperparams": {"loss_kind": "AIM", "lr": LOCKED_AIM_LR, "steps": FULL_STEPS, "warmup": FULL_WARMUP, "lambda_kl": rt_mod.LAMBDA_KL, "kl_top_k": rt_mod.KL_TOP_K, "lookup_eff_bs": rt_mod.LOOKUP_MB * rt_mod.GRAD_ACCUM, "kl_eff_bs": rt_mod.KL_MB * rt_mod.GRAD_ACCUM},
        "startup_parity": {"max_abs_diff_d10_8": round(max_lg_err, 6), "untouched_tune400": round(float(unt_tu), 5)},
        "dataset_shas": {"c2_20261271": sha_c2, "lk2_20261272": sha_lk2, "lk3_20261278": sha_lk3, "scope_20261270": sha_scope, "r1_20261273": sha_r1, "thread_20261277": sha_th, "r2_n": n_r2},
        "delta_sha256s": delta_shas,
        "train_meta_new_arms": saved_meta,
        "predictions_scored_1415_item2": preds,
        "group_3seed_summary": grp_summary,
        "same_items_lk2_fresh": same_items,
        "boundary_3af7d4b_crossref": bnd_crossref,
        "per_arm_single_token": st_scores,
        "per_arm_cinc_4head_attn": cinc_attn_scores,
        "per_arm_thread": thread_scores,
        "per_arm_nll": nll_scores,
        "per_arm_open_book_R1_rate": {a: round(float(r1_hits[a].mean()), 5) for a in EVAL_ARMS},
        "per_arm_open_book_R2_2c_rate": {a: round(float(r2_2c_hits[a].mean()), 5) for a in EVAL_ARMS},
        "per_arm_cost_HE_rate": {a: round(float(he_hits[a].mean()), 5) for a in EVAL_ARMS},
        "per_arm_cost_MBPP_rate": {a: round(float(mb_hits[a].mean()), 5) for a in EVAL_ARMS},
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    r_sha = sha256_file(out_p)

    print("\n==================== SUMMARY ====================", flush=True)
    print(f"  PREDS (~14:15 PT Item 2) all_5_passed={preds['all_5_passed']}:", flush=True)
    for pk, pv in preds.items():
        if isinstance(pv, dict):
            print(f"    {pk}: {pv}", flush=True)
    for g in ("untouched", "S2_AIM_3s", "AIM_3s"):
        gs = grp_summary[g]
        print(
            f"  [{g:9s}] lk2={gs['lookup_2a_fresh_1280']:.4f} lk3={gs['lookup_3a_fresh_1280']:.4f} "
            f"l3A3/A2={gs['c2_primary_A3']['lookup_3assign_any']:.3f}/{gs['c2_hinted_A2']['lookup_3assign_any']:.3f} "
            f"cIncA3/A2={gs['c2_primary_A3']['compute_inc_any']:.3f}/{gs['c2_hinted_A2']['compute_inc_any']:.3f} "
            f"vs={gs['c2_var_shadowing']['pooled_any']:.4f} pron={gs['c2_pronoun_reference_pooled']:.4f} "
            f"R1={gs['open_book_R1_fresh_640']['overall']:.4f}(fr={gs['open_book_R1_fresh_640']['fresh_320']:.4f}) "
            f"ORD_d={gs['open_book_R2_455']['fc_ORDER_minus_unt']['mean']:+.4f} lff_d={gs['open_book_R2_455']['fc_lff_minus_unt']['mean']:+.4f} "
            f"2c={gs['open_book_R2_455']['gen_2c_lff_pass']:.4f} dWT2={gs['cost_measures']['dWT2']:+.6f} "
            f"HE={gs['cost_measures']['HE_pass1']:.4f} MBPP={gs['cost_measures']['MBPP_pass1']:.4f}",
            flush=True,
        )
    print(f"  SAME_ITEMS: S2_AIM={same_items['S2_AIM_3s']['reading']} ({same_items['S2_AIM_3s']['shared_by_3_seeds']}/{same_items['S2_AIM_3s']['miss_counts_per_seed']}) | AIM={same_items['AIM_3s']['reading']} ({same_items['AIM_3s']['shared_by_3_seeds']}/{same_items['AIM_3s']['miss_counts_per_seed']})", flush=True)
    print(f"[DONE] Wrote {out_p.name} ({out_p.stat().st_size/1024:.1f} KB, sha={r_sha}) in {report['elapsed_sec']:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self-test", "run"), required=True)
    ap.add_argument("--hf-hub-dir", default=str(Path.home() / ".cache/huggingface/hub"))
    ap.add_argument("--ckpt-dir", default=str(Path.home() / "systemone/saved_livesync_ckpts/chooser_retrain"))
    ap.add_argument("--data-dir", default=str(Path.home() / "systemone/saved_livesync_ckpts/eval_data"))
    ap.add_argument("--out-json", default=str(OUT_DIR_DEFAULT / "exploratory_aim_two_heads_report.json"))
    args = ap.parse_args()
    if args.mode == "self-test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
