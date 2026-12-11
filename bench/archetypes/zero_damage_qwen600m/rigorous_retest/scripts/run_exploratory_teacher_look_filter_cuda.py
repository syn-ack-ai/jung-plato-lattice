#!/usr/bin/env python3
"""
TEACHER LOOKS, FILTERED BY LOOK (`R2_LOOK` & `R3_LOOK`, ~19:45 PT Item 5)
=========================================================================
Authority: Author Note 2026-12-06 ~19:45 PT Item 5 + Item 1e (explicit WORSE label)
           + ~17:05 PT Item 1b (par_err + fp32 attention / bf16 forward disclosure).

Design:
  Same 4 chooser heads {L19H4, L19H5, L20H14, L21H8} (917,504 params), exact same
  `5f5641d5...` 8,000-item guarded mix (for controlled isolation against Part 2 R2 & R3
  in d0b1217; note compute_inc items are identical in 5f5641d5 and c67f00ed), exact same
  hyperparams (3 seeds 101..103, 500 steps, warmup=30, lr=1e-4, lambda_kl=1.0, kl_top_k=32,
  TEACHER_KL computed in fp32 attention while forward pass is bf16 via p2_mod.train_p2_arm).

Stage 0 filter change (vs Part 2 top-1 correct):
  - Value-copy items (6,000: lk2, lk3, scope V1/V2 A & B): keep iff Qwen3-8B-Base 4-head
    {L23H4, L29H11, L24H23, L28H0} mean t_read attention on `right_value` >= 0.50
    (ignoring 8B top-1 token!).
  - Compute items (2,000: compute_inc A3 & B, where x+1 is NOT in the prompt): keep iff
    8B top-1 token == ans_tid (1,999/2,000).
  - Unloads Qwen3-8B-Base strictly BEFORE loading Qwen3-0.6B-Base (power rule b).
  - Reports per-cell kept counts & mean 8B right-value attention BEFORE training starts.

Verdict (R2_LOOK vs Part 2 R2 d0b1217 on lk2_fresh kv/tbl cells; WORSE checked first):
  - WORSE                : Py_NoCmt V1 < 0.80
  - FILTER_WAS_THE_LIMIT : all 4 (kv_nr, kv_r, tbl_nr, tbl_r) lk2_fresh cells rise >= +0.30
                           over Part 2 R2 AND Py_NoCmt V1 >= 0.90 and V2 >= 0.90
  - TEACHER_IS_THE_LIMIT : all 4 cells rise < +0.10 over Part 2 R2
  - PARTIAL              : otherwise
  (Also reports `mean_4_label` using mean rise across the 4 kv/tbl cells and R3_LOOK vs R3!)
Prediction logged first: FILTER_WAS_THE_LIMIT.

Zero prompt or completion text is stored in the output JSON.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
import types
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

SCRIPT_DIR = Path(__file__).resolve().parent
V4_DIR = SCRIPT_DIR.parent / "v4_reasoning_unlock"
OUT_DIR_DEFAULT = V4_DIR
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_5model_forward_bundle_cuda as fb_mod  # noqa: E402
import run_exploratory_aim_two_heads_cuda as aim_mod  # noqa: E402
import run_exploratory_boundary_cuda as bnd_mod  # noqa: E402
import run_exploratory_clean_wording_and_hint_cuda as cw_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_live_shape_sync_qwen06b_cuda as sync_mod  # noqa: E402
import run_exploratory_open_book_cuda as ob_mod  # noqa: E402
import run_exploratory_qwen06b_chooser_retrain as rt_mod  # noqa: E402
import run_exploratory_selective_repair_part1_cuda as sr1_mod  # noqa: E402
p1_mod = sr1_mod
import run_exploratory_who_overturns_and_thread_check_cuda as wt_mod  # noqa: E402
import run_exploratory_selective_repair_part2_cuda as p2_mod  # noqa: E402

LOOK_THR = 0.50
SEEDS_3 = (101, 102, 103)
KV_TBL_CELLS = ("kv_log_nr", "kv_log_r", "table_rows_nr", "table_rows_r")

# Exact Part 2 (d0b1217) 3-seed baseline means on lk2_fresh
REF_P2_R2_LK2 = {
    "kv_log_nr": 0.14167, "kv_log_r": 0.07917,
    "prose_ledger_nr": 0.83125, "prose_ledger_r": 0.96875,
    "python_assign_nr": 0.97708, "python_assign_r": 1.0,
    "table_rows_nr": 0.07292, "table_rows_r": 0.03125,
}
REF_P2_R3_LK2 = {
    "kv_log_nr": 0.41875, "kv_log_r": 0.66667,
    "prose_ledger_nr": 1.0, "prose_ledger_r": 1.0,
    "python_assign_nr": 1.0, "python_assign_r": 1.0,
    "table_rows_nr": 0.14375, "table_rows_r": 0.20625,
}

DEFAULT_OUT = V4_DIR / "exploratory_teacher_look_filter_report.json"


def default_data_dir() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts" / "dreamer_data_backup" / "data"


def default_ckpt_dir() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts" / "selective_repair"


def default_hf_hub() -> Path:
    return Path.home() / ".cache" / "huggingface" / "hub"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def decide_look_filter_verdict(
    arm_cells: dict[str, float],
    ref_cells: dict[str, float],
    v1_nc: float,
    v2_nc: float,
) -> dict[str, Any]:
    deltas = {c: round(float(arm_cells[c] - ref_cells[c]), 5) for c in KV_TBL_CELLS}
    d_vals = [deltas[c] for c in KV_TBL_CELLS]
    mean_d = float(np.mean(d_vals))

    if v1_nc < 0.80:
        lbl = "WORSE"
        lbl_m = "WORSE"
    else:
        scope_ok = (v1_nc >= 0.90 and v2_nc >= 0.90)
        if all(dv >= 0.30 for dv in d_vals) and scope_ok:
            lbl = "FILTER_WAS_THE_LIMIT"
        elif all(dv < 0.10 for dv in d_vals):
            lbl = "TEACHER_IS_THE_LIMIT"
        else:
            lbl = "PARTIAL"

        if mean_d >= 0.30 and scope_ok:
            lbl_m = "FILTER_WAS_THE_LIMIT"
        elif mean_d < 0.10:
            lbl_m = "TEACHER_IS_THE_LIMIT"
        else:
            lbl_m = "PARTIAL"

    return {
        "label": lbl,
        "label_mean4": lbl_m,
        "prediction": "FILTER_WAS_THE_LIMIT",
        "kv_tbl_deltas_vs_p2": deltas,
        "min_kv_tbl_delta": round(float(min(d_vals)), 5),
        "max_kv_tbl_delta": round(float(max(d_vals)), 5),
        "mean_kv_tbl_delta": round(mean_d, 5),
        "py_nocmt_V1": round(float(v1_nc), 5),
        "py_nocmt_V2": round(float(v2_nc), 5),
    }


def build_or_load_8b_look_cache(
    cache_path: Path,
    snap_8b: Path,
    train_items: list[dict[str, Any]],
    pad_id: int,
    device: Any,
    look_thr: float = LOOK_THR,
    batch_size: int = 32,
) -> tuple[list[int], list[np.ndarray], dict[str, Any]]:
    """
    Filter 8,000 guarded mix (5f5641d5) with Qwen3-8B-Base 4-head mean attention:
      - Value-copy (6,000: lk2, lk3, scope V1/V2 A&B): keep iff attn[pos_right] >= look_thr (ignore top-1!)
      - Compute_inc (2,000: cinc_A3, cinc_B): keep iff top-1 == ans_tid (x+1 not in prompt!)
    Unloads 8B model strictly before returning.
    """
    import torch
    from transformers import AutoModelForCausalLM
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    if cache_path.exists():
        pl = torch.load(cache_path, map_location="cpu", weights_only=False)
        if pl.get("mix_sha256") == p2_mod.EXPECTED_MIX_SHA and abs(float(pl.get("look_thr", -1)) - look_thr) < 1e-9:
            print(f"  [8B LOOK CACHE HIT] {cache_path.name}: kept={len(pl['kept_indices'])}/{len(train_items)}", flush=True)
            return pl["kept_indices"], [x.numpy() for x in pl["probs_fp16"]], pl["filter_report"]

    # Assert exact right-value token alignment on all 6,000 value-copy items
    n_vc = 0
    for x in train_items:
        if not x["group_tag"].startswith("cinc"):
            assert x["pos_aim_one"] == x["pos_aim_init"], f"Mismatch pos in {x['group_tag']}"
            pos_r = int(x["pos_aim_one"])
            assert int(x["input_ids"][pos_r]) == int(x["ans_tid"]), f"Token mismatch at pos_right in {x['family_tag']}"
            n_vc += 1
    assert n_vc == 6000, f"Expected 6000 value-copy items, got {n_vc}"

    t0 = time.time()
    print(f"\n==================== [STAGE 0] Qwen3-8B-Base LOOK FILTER (thr={look_thr:.2f}, N={len(train_items)}) ====================", flush=True)
    m8 = AutoModelForCausalLM.from_pretrained(str(snap_8b), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to(device)
    m8.eval()
    W_fp32 = m8.lm_head.weight.detach().float()

    by_l: dict[int, list[int]] = {}
    for l, h in p2_mod.TEACHER_8B_HEADS:
        by_l.setdefault(l, []).append(h)
    ctx_t: dict[str, Any] = {}
    saved_f = []
    N = len(train_items)
    n_h_t = float(len(p2_mod.TEACHER_8B_HEADS))

    kept_idx: list[int] = []
    kept_probs: list[Any] = []
    tot_by_grp: Counter[str] = Counter()
    ok_by_grp: Counter[str] = Counter()
    top1_by_fam: Counter[str] = Counter()
    tot_by_fam: Counter[str] = Counter()
    ok_by_fam: Counter[str] = Counter()
    thr_grid = (0.30, 0.40, 0.50, 0.60, 0.70)
    ok_thr_by_fam: dict[str, Counter[str]] = {f"{th:.2f}": Counter() for th in thr_grid}
    attn_sum_by_fam: dict[str, float] = {}
    max_sum_err = 0.0

    try:
        for li in sorted(by_l.keys()):
            attn = m8.model.layers[li].self_attn
            orig_f = attn.forward
            saved_f.append((attn, orig_f))
            qhs = by_l[li]

            def _mk_t(qhl: list[int], bf: Any):
                def _wrap(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
                    with torch.inference_mode():
                        inp_sh = hidden_states.shape[:-1]
                        hid_sh = (*inp_sh, -1, self.head_dim)
                        q = self.q_norm(self.q_proj(hidden_states).view(hid_sh)).transpose(1, 2)
                        k = self.k_norm(self.k_proj(hidden_states).view(hid_sh)).transpose(1, 2)
                        cos, sin = position_embeddings
                        q, k = apply_rotary_pos_emb(q, k, cos, sin)
                        tr, a2 = ctx_t["tr"], ctx_t["a2"]
                        bi = torch.arange(tr.size(0), device=q.device)
                        L_seq = k.size(2)
                        vk = (a2 == 1) & (torch.arange(L_seq, device=q.device).unsqueeze(0) <= tr.unsqueeze(1))
                        gqa = q.size(1) // k.size(1)
                        for hh in qhl:
                            gg = hh // gqa
                            sc = torch.bmm(q[bi, hh, tr, :].float().unsqueeze(1), k[:, gg, :, :].float().transpose(1, 2)).squeeze(1) * float(self.scaling)
                            sc = sc.masked_fill(~vk, -1e9)
                            ctx_t["sum_p"] += torch.softmax(sc, dim=-1)
                    return bf(hidden_states, position_embeddings, attention_mask, past_key_values=past_key_values, **kwargs)
                return _wrap
            attn.forward = types.MethodType(_mk_t(qhs, orig_f), attn)

        with torch.inference_mode():
            for s0 in range(0, N, batch_size):
                e0 = min(N, s0 + batch_size)
                sub = train_items[s0:e0]
                bs = len(sub)
                ml = max(len(x["input_ids"]) for x in sub)
                inp = torch.full((bs, ml), pad_id, dtype=torch.long, device=device)
                am = torch.zeros((bs, ml), dtype=torch.long, device=device)
                for j, x in enumerate(sub):
                    L_j = len(x["input_ids"])
                    inp[j, :L_j] = torch.tensor(x["input_ids"], dtype=torch.long, device=device)
                    am[j, :L_j] = 1
                tr = torch.tensor([x["t_read"] for x in sub], dtype=torch.long, device=device)
                ctx_t["tr"] = tr; ctx_t["a2"] = am
                ctx_t["sum_p"] = torch.zeros((bs, ml), dtype=torch.float32, device=device)
                hl = m8.model(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state[torch.arange(bs, device=device), tr].float()
                top1 = (hl @ W_fp32.T).argmax(dim=-1).cpu().numpy()
                mp = (ctx_t["sum_p"] / n_h_t).cpu()
                for j, x in enumerate(sub):
                    g = x["group_tag"]; fm = x["family_tag"]
                    tot_by_grp[g] += 1; tot_by_fam[fm] += 1
                    is_t1 = int(top1[j]) == int(x["ans_tid"])
                    if is_t1:
                        top1_by_fam[fm] += 1
                    L_j = len(x["input_ids"])
                    pv = mp[j, :L_j]
                    if g.startswith("cinc"):
                        keep = is_t1
                    else:
                        a_right = float(pv[int(x["pos_aim_one"])].item())
                        attn_sum_by_fam[fm] = attn_sum_by_fam.get(fm, 0.0) + a_right
                        for th in thr_grid:
                            if a_right >= th:
                                ok_thr_by_fam[f"{th:.2f}"][fm] += 1
                        keep = (a_right >= look_thr)
                    if keep:
                        ok_by_grp[g] += 1; ok_by_fam[fm] += 1
                        err = abs(float(pv.sum().item()) - 1.0)
                        if err > max_sum_err:
                            max_sum_err = err
                        kept_idx.append(s0 + j)
                        kept_probs.append(pv.to(torch.float16).clone())
                if (s0 // batch_size) % 50 == 0:
                    print(f"    8B look cache {e0:4d}/{N} ({time.time()-t0:5.1f}s) kept={len(kept_idx)}", flush=True)
    finally:
        for attn, orig_f in saved_f:
            attn.forward = orig_f
        del W_fp32, m8
        gc.collect()
        torch.cuda.empty_cache()

    assert max_sum_err < 1e-3, f"Teacher attention sum err: {max_sum_err}"
    by_fam_rep: dict[str, Any] = {}
    print("\n  [STAGE 0 PER-CELL KEPT COUNTS (BEFORE TRAINING)]", flush=True)
    for fm in sorted(tot_by_fam):
        tt = tot_by_fam[fm]; kp = ok_by_fam[fm]; t1 = top1_by_fam[fm]
        is_ci = fm.startswith("cinc")
        rec: dict[str, Any] = {
            "total": tt,
            "rule": "top1_correct" if is_ci else f"attn_right_ge_{look_thr:.2f}",
            "kept": kp,
            "removed": tt - kp,
            "kept_share": round(kp / float(tt), 5),
            "ref_8b_top1_kept": t1,
            "ref_8b_top1_acc": round(t1 / float(tt), 5),
        }
        if not is_ci:
            rec["mean_8b_attn_right"] = round(attn_sum_by_fam.get(fm, 0.0) / float(tt), 5)
            rec["kept_by_thr"] = {tk: int(ok_thr_by_fam[tk][fm]) for tk in sorted(ok_thr_by_fam)}
            print(f"    {fm:22s}: kept={kp:4d}/{tt:4d} ({kp/tt:.3f}) | mean_attn={rec['mean_8b_attn_right']:.3f} | p2_top1={t1:4d}/{tt:4d} | thrs={rec['kept_by_thr']}", flush=True)
        else:
            print(f"    {fm:22s}: kept={kp:4d}/{tt:4d} ({kp/tt:.3f}) [top1 rule]", flush=True)
        by_fam_rep[fm] = rec

    filter_rep = {
        "teacher_model": f"Qwen/Qwen3-8B-Base@{p2_mod.REV_Q8B[:12]}",
        "teacher_heads": [f"L{l}H{h}" for l, h in p2_mod.TEACHER_8B_HEADS],
        "filter_rule": f"value_copy (6,000): mean 4-head attn on right_value >= {look_thr:.2f} (ignoring top-1); compute_inc (2,000): 8B top-1 == ans_tid.",
        "look_thr": float(look_thr),
        "n_input": N,
        "n_kept": len(kept_idx),
        "n_removed": N - len(kept_idx),
        "kept_share": round(len(kept_idx) / float(N), 5),
        "max_prob_sum_err": round(max_sum_err, 7),
        "by_group": {
            g: {"total": tot_by_grp[g], "kept": ok_by_grp[g], "removed": tot_by_grp[g] - ok_by_grp[g], "kept_share": round(ok_by_grp[g] / float(tot_by_grp[g]), 5)}
            for g in sorted(tot_by_grp)
        },
        "by_family_cell": by_fam_rep,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"mix_sha256": p2_mod.EXPECTED_MIX_SHA, "look_thr": float(look_thr), "kept_indices": kept_idx, "probs_fp16": kept_probs, "filter_report": filter_rep}, cache_path)
    print(f"  [8B LOOK CACHE DONE] total kept={len(kept_idx)}/{N} ({filter_rep['kept_share']:.4f}) in {filter_rep['elapsed_sec']:.1f}s", flush=True)
    return kept_idx, [x.numpy() for x in kept_probs], filter_rep


def mode_self_test() -> None:
    t0 = time.time()
    good = {c: REF_P2_R2_LK2[c] + 0.35 for c in KV_TBL_CELLS}
    bad_low = {c: REF_P2_R2_LK2[c] + 0.05 for c in KV_TBL_CELLS}
    mix_c = {"kv_log_nr": 0.60, "kv_log_r": 0.60, "table_rows_nr": 0.15, "table_rows_r": 0.15}
    assert decide_look_filter_verdict(good, REF_P2_R2_LK2, 0.75, 0.99)["label"] == "WORSE"
    assert decide_look_filter_verdict(good, REF_P2_R2_LK2, 0.94, 0.96)["label"] == "FILTER_WAS_THE_LIMIT"
    assert decide_look_filter_verdict(bad_low, REF_P2_R2_LK2, 0.94, 0.96)["label"] == "TEACHER_IS_THE_LIMIT"
    assert decide_look_filter_verdict(mix_c, REF_P2_R2_LK2, 0.94, 0.96)["label"] == "PARTIAL"
    assert decide_look_filter_verdict(mix_c, REF_P2_R2_LK2, 0.94, 0.96)["label_mean4"] == "PARTIAL"
    print(json.dumps({"status": "SELF_TEST_PASS", "script_sha256": sha256_file(Path(__file__).resolve()), "elapsed_sec": round(time.time() - t0, 3)}))


def mode_run(args: argparse.Namespace) -> None:
    t0 = time.time()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    device = torch.device("cuda")
    hf_hub = Path(args.hf_hub)
    data_dir = Path(args.data_dir)
    out_ckpt_dir = Path(args.ckpt_dir)
    out_ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_p = Path(args.out)

    snap_06 = hf_hub / "models--Qwen--Qwen3-0.6B-Base" / "snapshots" / p2_mod.REV_Q06
    snap_8b = hf_hub / "models--Qwen--Qwen3-8B-Base" / "snapshots" / p2_mod.REV_Q8B
    tok = AutoTokenizer.from_pretrained(str(snap_06), local_files_only=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    d10_tids = np.array([int(tok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)], dtype=np.int32)
    bnd_ref = json.loads((OUT_DIR_DEFAULT / "exploratory_boundary_report.json").read_text())
    tid_to_digit = {int(d10_tids[d]): str(d) for d in range(10)}
    tid_one = int(d10_tids[1])

    excl_prompts, eval_bank = sr1_mod.collect_all_eval_prompts()
    c2 = eval_bank["c2"]
    lk2_fresh = eval_bank["lk2_fresh"]
    lk3_fresh = eval_bank["lk3_fresh"]
    tu_items = eval_bank["tu_items"]
    scope_eval = eval_bank["scope_eval"]
    th_fresh = eval_bank["th_fresh"]
    r1_fresh = eval_bank["r1_fresh"]

    train_items, mix_meta = sr1_mod.build_guarded_train_mix_20261280(tok, excl_prompts)
    assert mix_meta["mix_prompts_sha256"] == p2_mod.EXPECTED_MIX_SHA, f"Mix SHA drift: {mix_meta['mix_prompts_sha256']}"

    pack = rt_mod.load_frames_pack_ids(str(data_dir / "live_sync_frames_pack.npz"))
    he_rows = json.loads((data_dir / "humaneval_164.json").read_text())
    mb_rows = json.loads((data_dir / "sanitized-mbpp.json").read_text())
    wt2_lines = json.loads((data_dir / "wikitext2_raw_test.json").read_text())
    vault_texts = [str(json.loads(l)["text"]) for l in (data_dir / "fresh_code_vault_1000.jsonl").read_text().splitlines() if l.strip()]
    r2_probs, _ = ob_mod.prepare_r2_r3_problems(he_rows, mb_rows, tok)
    n_r2 = len(r2_probs); assert n_r2 == 455

    cinc_attn_data = {}
    for fm in ("A3", "A2"):
        ids_l, pi_l, po_l = [], [], []
        for it in c2["compute_inc"]["A"]:
            pr = cw_mod.to_form_a3(it["prompt"]) if fm == "A3" else cw_mod.to_form_a2(it["prompt"])
            iv = str(int(it["ans_str"]) - 1)
            isp, osp = aim_mod.parse_cinc_spans_any(pr, fm, iv)
            ids_l.append(tok.encode(pr, add_special_tokens=True))
            pi_l.append(fb_mod.locate_single_char_tok(tok, pr, isp[0], isp[1], iv))
            po_l.append(fb_mod.locate_single_char_tok(tok, pr, osp[0], osp[1], "1"))
        cinc_attn_data[fm] = (ids_l, pi_l, po_l)

    tu_ids = [tok.encode(x["prompt"], add_special_tokens=True) for x in tu_items]

    # STAGE 0: Qwen3-8B-Base look-filtered cache (strictly unloaded before loading 0.6B!)
    cache_p = out_ckpt_dir / "teacher_8b_attn_cache_look050_20261280.pt"
    kept_idx, kept_probs, filter_rep = build_or_load_8b_look_cache(cache_p, snap_8b, train_items, pad_id, device, LOOK_THR, batch_size=32)
    look_items = [train_items[i] for i in kept_idx]

    # STAGE 1: LOAD 0.6B + TRAIN 6 ARMS (R2_LOOK x 3, R3_LOOK x 3)
    stu = AutoModelForCausalLM.from_pretrained(str(snap_06), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to(device)
    stu.eval()
    base_sd_cpu = {k: v.detach().cpu().clone() for k, v in stu.state_dict().items()}

    with torch.inference_mode():
        chk = tu_ids[:8]; ml = max(len(x) for x in chk)
        ic = torch.full((8, ml), pad_id, dtype=torch.long, device=device)
        ac = torch.zeros((8, ml), dtype=torch.long, device=device)
        for j, x in enumerate(chk):
            ic[j, : len(x)] = torch.tensor(x, dtype=torch.long, device=device); ac[j, : len(x)] = 1
        rl = stu(input_ids=ic, attention_mask=ac, use_cache=False).logits
        lc = torch.tensor([len(x) - 1 for x in chk], dtype=torch.long, device=device)
        rd10 = rl[torch.arange(8, device=device), lc].index_select(1, torch.tensor(d10_tids.tolist(), device=device)).float().cpu().numpy()
    _, c10 = bnd_mod.eval_final_fp32_batched(stu, chk, pad_id, d10_tids.tolist(), batch_size=8)
    par_diff = float(np.max(np.abs(c10 - rd10)))
    assert par_diff < 0.25, f"Startup parity fail: {par_diff}"
    print(f"  [STARTUP PARITY OK] max|diff|={par_diff:.5f}", flush=True)

    meta_sidecar = out_ckpt_dir / "teacher_look_filter_train_meta.json"
    saved_meta: dict[str, Any] = json.loads(meta_sidecar.read_text()) if meta_sidecar.exists() else {}

    ref = AutoModelForCausalLM.from_pretrained(str(snap_06), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to(device)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    arm_jobs = []
    for gn, mk in [("R2_LOOK", "TEACHER_KL"), ("R3_LOOK", "R3_CE_PLUS_TKL")]:
        for sd in SEEDS_3:
            arm_jobs.append({
                "arm": f"{gn}_s{sd}",
                "group": gn,
                "mode_kind": mk,
                "lr": p2_mod.LR_AIM,
                "seed": sd,
                "heads": p2_mod.CHOOSER_4,
                "delta_path": out_ckpt_dir / f"delta_{gn}_s{sd}.pt",
            })

    print(f"\n==================== [STAGE 1] TRAINING {len(arm_jobs)} ARMS ====================", flush=True)
    for ji, jb in enumerate(arm_jobs, 1):
        an = jb["arm"]; dp = jb["delta_path"]
        if dp.exists() and an in saved_meta:
            print(f"  [SKIP {ji}/{len(arm_jobs)}] {an} (exists)", flush=True)
            continue
        # Run exact TEACHER_KL parity assert on ALL 3 R2_LOOK seeds (R3_LOOK uses the exact same hook path!)
        vp = (jb["mode_kind"] == "TEACHER_KL")
        tm = p2_mod.train_p2_arm(
            stu, ref, base_sd_cpu, jb["mode_kind"], look_items, kept_probs,
            pack, pad_id, device, jb["heads"], jb["lr"], jb["seed"], dp, verify_parity=vp,
        )
        saved_meta[an] = tm
        meta_sidecar.write_text(json.dumps(saved_meta, indent=2))
        print(f"  [TRAIN {ji}/{len(arm_jobs)}] {an} done in {tm.get('elapsed_sec', 0):.1f}s par_err={tm.get('par_err')}", flush=True)

    del ref
    gc.collect()
    torch.cuda.empty_cache()

    eval_list = ["untouched"] + [j["arm"] for j in arm_jobs]
    job_by_arm = {j["arm"]: j for j in arm_jobs}

    # STAGE 2: EXACT PART 1 / PART 2 EVAL SUITE (10 arms)
    all_cls_set: set[int] = set(int(x) for x in d10_tids)
    for fam in gc_mod.FAMILIES_12:
        for fm in ("A", "B"):
            for cs in c2[fam][fm][0]["classes_str"]:
                all_cls_set.add(int(tok.encode(str(cs), add_special_tokens=False)[0]))
    all_cls = sorted(all_cls_set)
    tid_to_cp = {t: i for i, t in enumerate(all_cls)}
    d10_cp = np.array([tid_to_cp[int(t)] for t in d10_tids], dtype=np.int64)

    st_prompts: list[str] = []
    st_meta: dict[str, Any] = {}
    def _add_st(key: str, ps: list[str], ans_s: list[str], cmp_s: list[str], cls_s: list[str]) -> None:
        i0 = len(st_prompts); st_prompts.extend(ps)
        st_meta[key] = (
            i0, len(st_prompts),
            np.array([int(tok.encode(str(x), add_special_tokens=False)[0]) for x in ans_s], dtype=np.int32),
            np.array([int(tok.encode(str(x), add_special_tokens=False)[0]) for x in cmp_s], dtype=np.int32),
            np.array([int(tok.encode(str(x), add_special_tokens=False)[0]) for x in cls_s], dtype=np.int32),
        )

    for fam in gc_mod.FAMILIES_12:
        for fm in ("A", "B"):
            its = c2[fam][fm]
            _add_st(f"c2:{fam}:{fm}", [x["prompt"] for x in its], [x["ans_str"] for x in its], [x["comp_str"] for x in its], its[0]["classes_str"])
        if fam in p1_mod.FAMS_3:
            its = c2[fam]["A"]
            _add_st(f"c2:{fam}:A2", [cw_mod.to_form_a2(x["prompt"]) for x in its], [x["ans_str"] for x in its], [x["comp_str"] for x in its], its[0]["classes_str"])
            _add_st(f"c2:{fam}:A3", [cw_mod.to_form_a3(x["prompt"]) for x in its], [x["ans_str"] for x in its], [x["comp_str"] for x in its], its[0]["classes_str"])
    for v in ("V1", "V2"):
        for fm in ("A", "B"):
            its = scope_eval[v][fm]
            _add_st(f"scope:{v}:{fm}", [x["prompt"] for x in its], [x["ans_str"] for x in its], [x["comp_str"] for x in its], its[0]["classes_str"])
        its_a = scope_eval[v]["A"]
        _add_st(f"scope:{v}:A_nocomment", [p1_mod.strip_scope_comment_py(x["prompt"]) for x in its_a], [x["ans_str"] for x in its_a], [x["comp_str"] for x in its_a], its_a[0]["classes_str"])
    _add_st("lk2_fresh", [x["prompt"] for x in lk2_fresh], [str(x["ans_val"]) for x in lk2_fresh], [str(x["stale_vals"][0]) for x in lk2_fresh], gc_mod.DIGITS_10)
    _add_st("lk3_fresh", [x["prompt"] for x in lk3_fresh], [str(x["ans_val"]) for x in lk3_fresh], [str(x["val_first"]) for x in lk3_fresh], gc_mod.DIGITS_10)
    st_ids = [tok.encode(p, add_special_tokens=True) for p in st_prompts]
    th_ids_t1 = [tok.encode(x["prompt"], add_special_tokens=True) for x in th_fresh]

    r2_fc_ids, r2_fc_tids, r2_fc_pos = [], [], []
    for cn in ob_mod.R2_CONDS:
        for pr in r2_probs:
            fc = pr["forced_choice"][cn]
            r2_fc_ids.append(fc["prefix_ids"]); r2_fc_tids.append((fc["tid_fix"], fc["tid_bug"])); r2_fc_pos.append((fc["pos_fix_div"], fc["pos_bug_div"]))

    r1_prompts = [x["prompt"] for x in r1_fresh]
    r2_2c_prompts = [pr["prompts_r2"]["labelled_fixed_first"] for pr in r2_probs]
    r2_2c_maxnew = [min(192, max(48, pr["ref_tok_len"] + 40)) for pr in r2_probs]
    he_prompts = [r["prompt"] for r in he_rows]
    mb_prompts = [f'"""\n{r["prompt"]}\nExample test:\n{r["test_list"][0]}\n"""\n{next((ln for ln in str(r["code"]).splitlines() if ln.lstrip().startswith("def ")), "")}\n' for r in mb_rows]
    lk2_cells = [(x["layout"], bool(x["is_recent"])) for x in lk2_fresh]
    lk3_cells = [(x["layout"], bool(x["is_recent"])) for x in lk3_fresh]

    eval_list = ["untouched"] + [j["arm"] for j in arm_jobs]
    job_by_arm = {j["arm"]: j for j in arm_jobs}
    st_scores, cinc_attn_sc, thread_scores, r2_fc_raw, nll_scores = {}, {}, {}, {}, {}
    r1_gens, r2_2c_gens, he_gens, mb_gens = {}, {}, {}, {}

    print(f"\n==================== [STAGE 2] FULL GPU EVAL ({len(eval_list)} ARMS) ====================", flush=True)
    for ai, arm_name in enumerate(eval_list):
        ta = time.time()
        if arm_name == "untouched":
            stu.load_state_dict(base_sd_cpu, strict=True)
        else:
            rt_mod.apply_saved_delta(stu, base_sd_cpu, job_by_arm[arm_name]["delta_path"])
        stu.eval()

        ft1, clg = bnd_mod.eval_final_fp32_batched(stu, st_ids, pad_id, all_cls, batch_size=64)
        a_sc: dict[str, Any] = {}
        for k, (i0, i1, at, ct, cl) in st_meta.items():
            cp = np.array([tid_to_cp[int(t)] for t in cl], dtype=np.int64)
            t1 = ft1[i0:i1]; pr = cl[np.argmax(clg[i0:i1][:, cp], axis=1)]; ha = (t1 == at).astype(np.float64)
            rec: dict[str, Any] = {"said_any": round(float(ha.mean()), 5), "comp_any": round(float((t1 == ct).mean()), 5), "said_rst": round(float((pr == at).mean()), 5), "comp_rst": round(float((pr == ct).mean()), 5)}
            if ":compute_inc:" in k:
                p10 = d10_tids[np.argmax(clg[i0:i1][:, d10_cp], axis=1)]
                rec["said_10d"] = round(float((p10 == at).mean()), 5)
                rec["comp_initx_10d"] = round(float((p10 == ct).mean()), 5)
                rec["pred_digit_1_any"] = round(float((t1 == tid_one).mean()), 5)
                rec["pred_digit_1_when_init_neq1"] = round(float(((t1 == tid_one) & (ct != tid_one)).sum() / float(len(t1))), 5)
            if k == "lk2_fresh":
                rec["by_cell"] = {f"{ly}_{'r' if rc else 'nr'}": round(float(np.mean([ha[i] for i, c in enumerate(lk2_cells) if c == (ly, rc)])), 5) for ly, rc in sorted(set(lk2_cells))}
            if k == "lk3_fresh":
                rec["by_cell"] = {f"{ly}_{'r' if rc else 'nr'}": round(float(np.mean([ha[i] for i, c in enumerate(lk3_cells) if c == (ly, rc)])), 5) for ly, rc in sorted(set(lk3_cells))}
            a_sc[k] = rec
        st_scores[arm_name] = a_sc
        cinc_attn_sc[arm_name] = {fm: aim_mod.capture_4head_cinc_attn(stu, *cinc_attn_data[fm], pad_id=pad_id, batch_size=32) for fm in ("A3", "A2")}

        pt1, _ = bnd_mod.eval_final_fp32_batched(stu, th_ids_t1, pad_id, d10_tids.tolist(), batch_size=64)
        pt2, _ = bnd_mod.eval_final_fp32_batched(stu, [ids + [int(pt1[i])] for i, ids in enumerate(th_ids_t1)], pad_id, d10_tids.tolist(), batch_size=64)
        cnts = Counter(wt_mod.classify_two_digit_answer(tid_to_digit.get(int(pt1[i])), tid_to_digit.get(int(pt2[i])), it) for i, it in enumerate(th_fresh))
        nth = float(len(th_fresh))
        thread_scores[arm_name] = {"exact_latest": round(cnts["exact_latest"] / nth, 5), "mixed_total": round((cnts["mixed_latest_stale"] + cnts["mixed_other_pair"]) / nth, 5), "unmapped_digit": round(cnts["unmapped_digit"] / nth, 5)}

        lf, lb, _, _ = ob_mod.capture_4head_attn_and_pair_logits(stu, r2_fc_ids, r2_fc_tids, r2_fc_pos, pad_id, batch_size=32)
        r2_fc_raw[arm_name] = {"lg_fix": lf, "lg_bug": lb}
        wt2, _ = rt_mod.sync_mod._eval_wikitext2_nll(stu, tok, wt2_lines)
        vlt, _ = rt_mod.sync_mod._eval_lm_nll_per_item(stu, tok, vault_texts)
        nll_scores[arm_name] = {"wt2_nll": round(float(wt2), 6), "vault_nll": round(float(vlt), 6)}

        r1_gens[arm_name] = [rt_mod.sync_mod._truncate_python_completion(s) for s in ob_mod.batch_greedy_generate(stu, tok, r1_prompts, [16]*len(r1_prompts), pad_id, batch_size=64)]
        r2_2c_gens[arm_name] = [rt_mod.sync_mod._truncate_python_completion(s) for s in ob_mod.batch_greedy_generate(stu, tok, r2_2c_prompts, r2_2c_maxnew, pad_id, batch_size=48)]
        he_gens[arm_name] = [rt_mod.sync_mod._truncate_python_completion(s) for s in ob_mod.batch_greedy_generate(stu, tok, he_prompts, [192]*len(he_prompts), pad_id, batch_size=48)]
        mb_gens[arm_name] = [rt_mod.sync_mod._truncate_python_completion(s) for s in ob_mod.batch_greedy_generate(stu, tok, mb_prompts, [192]*len(mb_prompts), pad_id, batch_size=64)]

        print(f"  [EVAL {ai+1:2d}/{len(eval_list)}] {arm_name:17s} ({time.time()-ta:4.1f}s) | lk2={a_sc['lk2_fresh']['said_any']:.3f} l3A3={a_sc['c2:lookup_3assign:A3']['said_any']:.3f} cIncA3={a_sc['c2:compute_inc:A3']['said_any']:.3f} Py={a_sc['scope:V1:A']['said_any']:.2f}/{a_sc['scope:V2:A']['said_any']:.2f} nc={a_sc['scope:V1:A_nocomment']['said_any']:.2f}/{a_sc['scope:V2:A_nocomment']['said_any']:.2f} wt2={wt2:.4f}", flush=True)

    # STRICT RULE (b): unload GPU before CPU sandbox
    del stu, base_sd_cpu
    gc.collect()
    torch.cuda.empty_cache()

    print("\n==================== [STAGE 3] CPU SANDBOX (GPU UNLOADED) ====================", flush=True)
    tsb = time.time()
    uniq_codes: dict[str, str] = {}
    def _reg(code: str) -> str:
        k = hashlib.sha256(code.encode("utf-8", errors="replace")).hexdigest()[:24]
        if k not in uniq_codes:
            uniq_codes[k] = code
        return k
    r1_keys, r2_keys, he_keys, mb_keys = {}, {}, {}, {}
    for arm in eval_list:
        r1_keys[arm] = [_reg(((x["preamble"] + "\n" if x["preamble"] else "") + x["stub"] + g + "\n" + x["test_code"])) for x, g in zip(r1_fresh, r1_gens[arm])]
        r2_keys[arm] = [_reg(pr["imports_prefix"] + pr["stub"] + g + pr["test_tail"]) for pr, g in zip(r2_probs, r2_2c_gens[arm])]
        he_keys[arm] = [_reg(r["prompt"] + g + "\n" + r["test"] + f"\ncheck({r['entry_point']})\n") for r, g in zip(he_rows, he_gens[arm])]
        mb_keys[arm] = [_reg("\n".join(r.get("test_imports", [])) + "\n" + mp + g + "\n" + "\n".join(r["test_list"]) + "\n") for r, mp, g in zip(mb_rows, mb_prompts, mb_gens[arm])]
    sb_res = bnd_mod.run_dedup_sandbox(uniq_codes, max_workers=4, timeout_sec=5.0)
    print(f"  Sandbox done in {time.time()-tsb:.1f}s ({sum(sb_res.values())}/{len(sb_res)} passed)", flush=True)
    del uniq_codes, r1_gens, r2_2c_gens, he_gens, mb_gens

    r1_hits = {a: np.array([1.0 if sb_res[k] else 0.0 for k in r1_keys[a]], dtype=np.float64) for a in eval_list}
    r2_hits = {a: np.array([1.0 if sb_res[k] else 0.0 for k in r2_keys[a]], dtype=np.float64) for a in eval_list}
    he_hits = {a: np.array([1.0 if sb_res[k] else 0.0 for k in he_keys[a]], dtype=np.float64) for a in eval_list}
    mb_hits = {a: np.array([1.0 if sb_res[k] else 0.0 for k in mb_keys[a]], dtype=np.float64) for a in eval_list}
    r1_stale_m = np.array([bool(x["stale"]) for x in r1_fresh])

    def _ord_vec(a: str) -> np.ndarray:
        lf, lb = r2_fc_raw[a]["lg_fix"], r2_fc_raw[a]["lg_bug"]
        s2 = (lf[2*n_r2:3*n_r2] > lb[2*n_r2:3*n_r2]).astype(np.float64)
        s3 = (lb[3*n_r2:4*n_r2] > lf[3*n_r2:4*n_r2]).astype(np.float64)
        return 0.5 * ((2.0*s2 - 1.0) + (2.0*s3 - 1.0))

    def _lff_vec(a: str) -> np.ndarray:
        return (r2_fc_raw[a]["lg_fix"][n_r2:2*n_r2] > r2_fc_raw[a]["lg_bug"][n_r2:2*n_r2]).astype(np.float64)

    u_ord = _ord_vec("untouched"); u_lff = _lff_vec("untouched")
    u_wt2 = nll_scores["untouched"]["wt2_nll"]; u_vlt = nll_scores["untouched"]["vault_nll"]
    r0_bnd = bnd_ref["group_3seed_summary"]["TASK_3s"]
    r0_a2_pool = r0_bnd["c2_all12_pooled_any"]
    r0_a3_pool = dict(r0_a2_pool)
    for f3 in p1_mod.FAMS_3:
        r0_a3_pool[f3] = 0.5 * (r0_bnd["c2_nocomment_A3"][f"{f3}_any"] + r0_bnd["c2_all12_per_form"][f3]["B"]["any"])
    r0_help_a3 = float(np.mean([r0_a3_pool[f] for f in p1_mod.HELP_5_FAMS]))
    r0_help_a2 = float(np.mean([r0_a2_pool[f] for f in p1_mod.HELP_5_FAMS]))

    def _p12(arms: list[str], use_a3: bool) -> dict[str, float]:
        out = {}
        for fam in gc_mod.FAMILIES_12:
            fa = ("A3" if use_a3 else "A2") if fam in p1_mod.FAMS_3 else "A"
            out[fam] = round(float(np.mean([0.5 * (st_scores[a][f"c2:{fam}:{fa}"]["said_any"] + st_scores[a][f"c2:{fam}:B"]["said_any"]) for a in arms])), 5)
        return out

    unt_a3 = _p12(["untouched"], True); unt_a2 = _p12(["untouched"], False)
    grp_map = {"untouched": ["untouched"], **{gn: [f"{gn}_s{s}" for s in SEEDS_3] for gn in ("R2_LOOK", "R3_LOOK")}}
    grp_summary: dict[str, Any] = {}
    for gi, (gn, arms) in enumerate(grp_map.items()):
        p_n = 0 if gn == "untouched" else 393216
        p3 = _p12(arms, True); p2 = _p12(arms, False)
        sv3 = p1_mod.decide_selective_label(float(np.mean([p3[f] for f in p1_mod.HELP_5_FAMS])), r0_help_a3, {k: p3[k] for k in p1_mod.GUARD_3_FAMS}, {k: unt_a3[k] for k in p1_mod.GUARD_3_FAMS})
        sv2 = p1_mod.decide_selective_label(float(np.mean([p2[f] for f in p1_mod.HELP_5_FAMS])), r0_help_a2, {k: p2[k] for k in p1_mod.GUARD_3_FAMS}, {k: unt_a2[k] for k in p1_mod.GUARD_3_FAMS})
        v1a = float(np.mean([st_scores[a]["scope:V1:A"]["said_any"] for a in arms]))
        v2a = float(np.mean([st_scores[a]["scope:V2:A"]["said_any"] for a in arms]))
        v1nc = float(np.mean([st_scores[a]["scope:V1:A_nocomment"]["said_any"] for a in arms]))
        v2nc = float(np.mean([st_scores[a]["scope:V2:A_nocomment"]["said_any"] for a in arms]))
        v1b = float(np.mean([st_scores[a]["scope:V1:B"]["said_any"] for a in arms]))
        v2b = float(np.mean([st_scores[a]["scope:V2:B"]["said_any"] for a in arms]))
        om = np.mean([_ord_vec(a) for a in arms], axis=0)
        lm = np.mean([_lff_vec(a) for a in arms], axis=0)
        r1m = np.mean([r1_hits[a] for a in arms], axis=0)
        r2m = np.mean([r2_hits[a] for a in arms], axis=0)
        hem = np.mean([he_hits[a] for a in arms], axis=0)
        mbm = np.mean([mb_hits[a] for a in arms], axis=0)
        def _sc_lbl(x1: float, x2: float) -> str:
            if x1 >= 0.80 and x2 >= 0.80: return "TRACKS_SCOPE"
            if x1 <= 0.20 and x2 >= 0.80: return "NEWEST_RULE"
            if x1 >= 0.80 and x2 <= 0.20: return "FIRST_RULE"
            return "MIXED"
        cs2 = sorted(st_scores[arms[0]]["lk2_fresh"]["by_cell"])
        grp_summary[gn] = {
            "arms": arms, "n_trainable_params": p_n, "trainable_weight_pct": round(100.0*p_n/596049920.0, 4),
            "lookup_2a_fresh_1280": round(float(np.mean([st_scores[a]["lk2_fresh"]["said_any"] for a in arms])), 5),
            "lookup_3a_fresh_1280": round(float(np.mean([st_scores[a]["lk3_fresh"]["said_any"] for a in arms])), 5),
            "lookup_2a_by_cell": {c: round(float(np.mean([st_scores[a]["lk2_fresh"]["by_cell"][c] for a in arms])), 4) for c in cs2},
            "lookup_3a_by_cell": {c: round(float(np.mean([st_scores[a]["lk3_fresh"]["by_cell"][c] for a in arms])), 4) for c in cs2},
            "c2_primary_A3": {
                "lookup_2assign_any": round(float(np.mean([st_scores[a]["c2:lookup_2assign:A3"]["said_any"] for a in arms])), 5),
                "lookup_3assign_any": round(float(np.mean([st_scores[a]["c2:lookup_3assign:A3"]["said_any"] for a in arms])), 5),
                "compute_inc_any": round(float(np.mean([st_scores[a]["c2:compute_inc:A3"]["said_any"] for a in arms])), 5),
                "compute_inc_rst8": round(float(np.mean([st_scores[a]["c2:compute_inc:A3"]["said_rst"] for a in arms])), 5),
                "compute_inc_initx_10d": round(float(np.mean([st_scores[a]["c2:compute_inc:A3"]["comp_initx_10d"] for a in arms])), 5),
                "compute_inc_pred_1_any": round(float(np.mean([st_scores[a]["c2:compute_inc:A3"]["pred_digit_1_any"] for a in arms])), 5),
                "compute_inc_pred_1_neq1": round(float(np.mean([st_scores[a]["c2:compute_inc:A3"]["pred_digit_1_when_init_neq1"] for a in arms])), 5),
            },
            "c2_hinted_A2": {
                "compute_inc_any": round(float(np.mean([st_scores[a]["c2:compute_inc:A2"]["said_any"] for a in arms])), 5),
                "compute_inc_initx_10d": round(float(np.mean([st_scores[a]["c2:compute_inc:A2"]["comp_initx_10d"] for a in arms])), 5),
                "compute_inc_pred_1_any": round(float(np.mean([st_scores[a]["c2:compute_inc:A2"]["pred_digit_1_any"] for a in arms])), 5),
            },
            "scope_v1_v2_20261270": {
                "python_A": {"V1": round(v1a, 5), "V2": round(v2a, 5), "label": _sc_lbl(v1a, v2a)},
                "python_A_nocomment_diag": {"V1": round(v1nc, 5), "V2": round(v2nc, 5), "label": _sc_lbl(v1nc, v2nc)},
                "prose_B": {"V1": round(v1b, 5), "V2": round(v2b, 5), "label": _sc_lbl(v1b, v2b)},
            },
            "c2_var_shadowing": {
                "A_any": round(float(np.mean([st_scores[a]["c2:var_shadowing:A"]["said_any"] for a in arms])), 5),
                "B_any": round(float(np.mean([st_scores[a]["c2:var_shadowing:B"]["said_any"] for a in arms])), 5),
                "pooled_any": p3["var_shadowing"],
            },
            "held_out_pooled": {f: p3[f] for f in ("instruction_override", "pronoun_reference", "alias_chain")},
            "c2_all12_pooled_A3": p3, "c2_all12_pooled_A2": p2,
            "selective_verdict_A3": sv3, "selective_verdict_A2": sv2,
            "compute_inc_4head_attn_mean": {fm: {h: {"init_x": round(float(np.mean([cinc_attn_sc[a][fm][h]["init_x"] for a in arms])), 4), "inc_one": round(float(np.mean([cinc_attn_sc[a][fm][h]["inc_one"] for a in arms])), 4)} for h in sorted(cinc_attn_sc[arms[0]][fm])} for fm in ("A3", "A2")},
            "thread_check_fresh_480": {k: round(float(np.mean([thread_scores[a][k] for a in arms])), 5) for k in ("exact_latest", "mixed_total", "unmapped_digit")},
            "open_book_R1_fresh_640": {"note": "OPEN-BOOK SCORE ONLY", "overall": round(float(r1m.mean()), 5), "minus_unt": bnd_mod.boot_ci_975(r1m - r1_hits["untouched"], seed=202613020+gi*10+1), "stale_320": round(float(r1m[r1_stale_m].mean()), 5), "fresh_320": round(float(r1m[~r1_stale_m].mean()), 5)},
            "open_book_R2_455": {"note": "OPEN-BOOK SCORE ONLY", "fc_lff_outrank": round(float(lm.mean()), 5), "fc_lff_minus_unt": bnd_mod.boot_ci_975(lm - u_lff, seed=202613020+gi*10+2), "fc_ORDER_2nd_minus_1st": round(float(om.mean()), 5), "fc_ORDER_minus_unt": bnd_mod.boot_ci_975(om - u_ord, seed=202613020+gi*10+3), "gen_2c_lff_pass": round(float(r2m.mean()), 5), "gen_2c_lff_minus_unt": bnd_mod.boot_ci_975(r2m - r2_hits["untouched"], seed=202613020+gi*10+4)},
            "cost_measures": {"note": "HumanEval and MBPP reported strictly as cost measures; no gain claimed.", "wt2_nll": round(float(np.mean([nll_scores[a]["wt2_nll"] for a in arms])), 6), "dWT2": round(float(np.mean([nll_scores[a]["wt2_nll"] - u_wt2 for a in arms])), 6), "dVault": round(float(np.mean([nll_scores[a]["vault_nll"] - u_vlt for a in arms])), 6), "HE_pass1": round(float(hem.mean()), 5), "HE_minus_unt": bnd_mod.boot_ci_975(hem - he_hits["untouched"], seed=202613020+gi*10+5), "MBPP_pass1": round(float(mbm.mean()), 5), "MBPP_minus_unt": bnd_mod.boot_ci_975(mbm - mb_hits["untouched"], seed=202613020+gi*10+6)},
        }


    r2l_g = grp_summary["R2_LOOK"]
    r3l_g = grp_summary["R3_LOOK"]
    ver_r2 = decide_look_filter_verdict(
        r2l_g["lookup_2a_by_cell"], REF_P2_R2_LK2,
        r2l_g["scope_v1_v2_20261270"]["python_A_nocomment_diag"]["V1"],
        r2l_g["scope_v1_v2_20261270"]["python_A_nocomment_diag"]["V2"],
    )
    ver_r3 = decide_look_filter_verdict(
        r3l_g["lookup_2a_by_cell"], REF_P2_R3_LK2,
        r3l_g["scope_v1_v2_20261270"]["python_A_nocomment_diag"]["V1"],
        r3l_g["scope_v1_v2_20261270"]["python_A_nocomment_diag"]["V2"],
    )

    report = {
        "status": "OK",
        "experiment": "TEACHER_LOOKS_FILTERED_BY_LOOK",
        "authority_ref": "Author Note 2026-12-06 ~19:45 PT Item 5 + Item 1e (explicit WORSE) + ~17:05 PT Item 1b (par_err).",
        "fp32_readout_note": "Single-token accuracy uses the fp32 read-out, which matches fp64 on 400 of 400 items; the bf16 read-out matches on 379 (bs=32).",
        "teacher_kl_precision_note": "The TEACHER_KL loss uses fp32 attention while the forward pass is bf16 (exact same p2_mod.train_p2_arm helper as Part 2 c453a099...).",
        "mix_choice_note": "Uses exact Part 2 guarded mix 5f5641d5... (N=8,000) to isolate the Stage 0 filter change (attn_right>=0.50 vs top-1 correct) against Part 2 R2 and R3 (d0b1217); compute_inc, lk2, lk3, and prose scope are identical to c67f00ed...",
        "open_book_disclaimer": "R1 and R2 numbers are OPEN-BOOK SCORES ONLY.",
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "p2_mod_script_sha256": sha256_file(SCRIPT_DIR / "run_exploratory_selective_repair_part2_cuda.py"),
        "startup_logit_parity_max_abs_diff": round(par_diff, 6),
        "guarded_train_mix_meta": mix_meta,
        "teacher_8b_look_filter_report": filter_rep,
        "ref_part2_d0b1217_lk2_cells": {"R2": REF_P2_R2_LK2, "R3": REF_P2_R3_LK2},
        "primary_verdict": ver_r2,
        "verdicts": {"R2_LOOK": ver_r2, "R3_LOOK": ver_r3},
        "delta_sha256s": {j["arm"]: sha256_file(j["delta_path"]) for j in arm_jobs},
        "train_meta": saved_meta,
        "group_3seed_summary": grp_summary,
        "per_arm_single_token": st_scores,
        "per_arm_cinc_4head_attn": cinc_attn_sc,
        "per_arm_thread": thread_scores,
        "per_arm_nll": nll_scores,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    r_sha = sha256_file(out_p)
    print(f"\n=== VERDICTS ===\n  R2_LOOK (primary): {ver_r2}\n  R3_LOOK (ref)    : {ver_r3}", flush=True)
    print(f"[DONE] Wrote {out_p.name} ({out_p.stat().st_size/1024:.1f} KB, sha={r_sha}) in {report['elapsed_sec']:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self-test", "run"), required=True)
    ap.add_argument("--hf-hub", type=str, default=str(default_hf_hub()))
    ap.add_argument("--data-dir", type=str, default=str(default_data_dir()))
    ap.add_argument("--ckpt-dir", type=str, default=str(default_ckpt_dir()))
    ap.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    args = ap.parse_args()
    if args.mode == "self-test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
