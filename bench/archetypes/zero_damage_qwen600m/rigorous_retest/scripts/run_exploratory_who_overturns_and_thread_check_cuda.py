#!/usr/bin/env python3
"""
Exploratory GPU Forward-Only Study — AUTHOR'S NOTE 2026-12-06 ~10:50 PT, Items 2 & 3:
  - Item 2: WHO OVERTURNS (diagnostic ONLY; NEVER reported as a repair! Untouched Qwen3-0.6B-Base):
      On the 3 LATE_LOSS slices of census_conf (20261248):
        * lookup_2assign Form A
        * instruction_override Form B
        * compute_inc Form A (+ 10-digit restricted sensitivity)
      Mean-ablate ONE component at a time at t_read (primary mean: leak-free census_disc 3,840-item
      read-position mean; sensitivity: within-slice 160-item read-position mean):
        Heads (8): L21H10, L22H7, L22H8, L23H6, L23H7, L24H12, L25H9, L27H15
        MLPs  (3): L22_MLP, L26_MLP, L27_MLP
      (Plus diagnostic layer-22 group L22H7+L22H8+L22_MLP noted separately!)
      Reports share of untouched lost-late (RW) items that keep the right lead at L28, share of
      untouched right-to-right (RR) items that break, net L28 accuracy shift, and margin shift.
      Registered predictions (~10:50 PT): layer-22 parts account for most of the look-up loss;
      L24H12 or L25H9 for most of the compute_inc loss.
      Redirect-before-remove note: head switch-off is diagnostic only; retired a2 8-head switch-off
      dropped HumanEval to 24.4% (-4.3 pp) and MBPP to 34.4% (-12.6 pp).

  - Item 3: THREAD CHECK (forward-only, fresh disjoint seed = 20261265, two-digit look-up, 2 answer tokens):
      3 layouts x 160 items = 480 items (python_assign `assert v == `, kv_log `QUERY v -> `,
      prose_ledger `value of v is `), ALL not_recent with 2 assignments to queried variable + 2
      distractor variables = 4 assignments per prompt, whose 4 tens digits (1..9) are ALL PAIRWISE
      DISTINCT and whose 4 ones digits (0..9) are ALL PAIRWISE DISTINCT!
      Every 2-digit number tokenizes into EXACTLY 2 single-digit tokens in Qwen3 (asserted 100%).
      Thus every generated 2-digit answer `ab` maps UNAMBIGUOUSLY to source(a) and source(b)!
      Arms: untouched, TASK s101-s103 (+ 3-seed mean), S2_L19_KV2_s101, AIM_s101, CONTROL s101-s103.
      Reports:
        * exact_latest, exact_stale, exact_distractor, mixed_latest_stale, mixed_other_pair,
          mixed_total, non_mapped_or_non_digit.
        * 4 chooser heads' exact attention at token 1 (tens) & token 2 (ones, both greedy-decoded
          and teacher-forced gold d1!) on pos(latest_d1/d2), pos(stale_d1/d2), and distractors,
          plus `same_source_assignment_rate` (peak value-slot assignment at t1 == at t2!).
      Reading (~10:50 PT Item 3): THREAD_HELD if mixed_total < 0.05 in repaired models; else THREAD_BREAKS.

Zero prompt/completion text stored. Zero PII. Offline local_files_only=True. bf16, TF32 OFF.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import run_exploratory_first_readable_and_late_loss_cuda as fr_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_qwen06b_chooser_retrain as rt_mod  # noqa: E402

REV_Q06 = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
EXPECTED_SHAS = {
    "census_disc_20261247": "a06ea7eff906860d",
    "census_conf_20261248": "07c3add06e68ab54",
}
SEED_THREAD = 20261265
CHOOSER_HEADS = [(19, 4), (19, 5), (20, 14), (21, 8)]

PARTS_11 = (
    ("L21H10", "head", 21, 10),
    ("L22H7", "head", 22, 7),
    ("L22H8", "head", 22, 8),
    ("L22_MLP", "mlp", 22, -1),
    ("L23H6", "head", 23, 6),
    ("L23H7", "head", 23, 7),
    ("L24H12", "head", 24, 12),
    ("L25H9", "head", 25, 9),
    ("L26_MLP", "mlp", 26, -1),
    ("L27H15", "head", 27, 15),
    ("L27_MLP", "mlp", 27, -1),
)
EXTRA_GROUPS = (
    ("GROUP_L22_all3", ("L22H7", "L22H8", "L22_MLP")),
    ("GROUP_L24H12_L25H9", ("L24H12", "L25H9")),
)
TARGET_SLICES = (
    ("lookup_2assign", "A"),
    ("instruction_override", "B"),
    ("compute_inc", "A"),
)
DELTA_SPECS = (
    ("TASK_s101", "delta_TASK_s101.pt"),
    ("TASK_s102", "delta_TASK_s102.pt"),
    ("TASK_s103", "delta_TASK_s103.pt"),
    ("S2_L19_KV2_s101", "delta_S2_L19_KV2_s101.pt"),
    ("AIM_s101", "delta_AIM_s101.pt"),
    ("CONTROL_s101", "delta_CONTROL_s101.pt"),
    ("CONTROL_s102", "delta_CONTROL_s102.pt"),
    ("CONTROL_s103", "delta_CONTROL_s103.pt"),
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def generate_thread_check_dataset(seed: int, n_per_layout: int = 160) -> list[dict[str, Any]]:
    """
    Fresh two-digit look-up dataset (3 layouts x n_per_layout, all not_recent, 4 assignments):
      slots: 0=stale (qv), 1=dist1 (v1), 2=latest (qv), 3=dist2 (v2) [plus optional dist0 before stale]
      We use 4 statements with ALL 4 tens digits distinct (from 1..9) AND ALL 4 ones digits distinct (from 0..9)!
    """
    rng = random.Random(seed)
    vars_pool = ("alpha", "beta", "gamma", "delta", "kappa", "omega", "sigma", "theta", "zeta", "lambda_v")
    days = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
    seen: set[str] = set()
    items: list[dict[str, Any]] = []
    idx = 0
    for layout in ("python_assign", "kv_log", "prose_ledger"):
        for _ in range(n_per_layout):
            for _att in range(200):
                qv, v1, v2 = rng.sample(vars_pool, 3)
                # 4 pairwise-distinct tens digits (1..9) and 4 pairwise-distinct ones digits (0..9)
                tens = rng.sample([str(d) for d in range(1, 10)], 4)
                ones = rng.sample([str(d) for d in range(0, 10)], 4)
                nums = [tens[i] + ones[i] for i in range(4)]
                # Order: (qv, stale=0), (v1, d1=1), (qv, latest=2), (v2, d2=3) — or swap v1 before stale 50% of time
                if rng.random() < 0.5:
                    stmts = [("stale", qv, nums[0]), ("dist1", v1, nums[1]), ("latest", qv, nums[2]), ("dist2", v2, nums[3])]
                else:
                    stmts = [("dist1", v1, nums[1]), ("stale", qv, nums[0]), ("latest", qv, nums[2]), ("dist2", v2, nums[3])]
                spans: dict[str, tuple[int, int]] = {}
                if layout == "python_assign":
                    cur = "# values\n"
                    for role, vn, nv in stmts:
                        line_pre = f"{vn} = "
                        s0 = len(cur) + len(line_pre)
                        spans[role] = (s0, s0 + 2)
                        cur += f"{line_pre}{nv}\n"
                    cur += f"assert {qv} == "
                elif layout == "kv_log":
                    cur = "LOG START\n"
                    for role, vn, nv in stmts:
                        line_pre = f"SET {vn} = "
                        s0 = len(cur) + len(line_pre)
                        spans[role] = (s0, s0 + 2)
                        cur += f"{line_pre}{nv}\n"
                    cur += f"QUERY {qv} -> "
                else:
                    ds = rng.sample(days, 4)
                    cur = ""
                    for si, (role, vn, nv) in enumerate(stmts):
                        pre = f"On {ds[si]}, {vn} was set to "
                        s0 = len(cur) + len(pre)
                        spans[role] = (s0, s0 + 2)
                        cur += f"{pre}{nv}. "
                    cur += f"Now the value of {qv} is "
                if cur not in seen:
                    seen.add(cur)
                    break
            else:
                raise RuntimeError("Failed unique thread prompt")
            for role, (s0, s1) in spans.items():
                nv_exp = {"stale": nums[0], "dist1": nums[1], "latest": nums[2], "dist2": nums[3]}[role]
                assert cur[s0:s1] == nv_exp
            items.append({
                "item_id": f"thr_{idx:04d}",
                "layout": layout,
                "prompt": cur,
                "latest": nums[2],
                "stale": nums[0],
                "dist1": nums[1],
                "dist2": nums[3],
                "tens_to_role": {tens[0]: "stale", tens[1]: "dist1", tens[2]: "latest", tens[3]: "dist2"},
                "ones_to_role": {ones[0]: "stale", ones[1]: "dist1", ones[2]: "latest", ones[3]: "dist2"},
                "spans": spans,
            })
            idx += 1
    return items


def classify_two_digit_answer(d1_s: str | None, d2_s: str | None, it: dict[str, Any]) -> str:
    if d1_s is None or d2_s is None:
        return "non_digit"
    r1 = it["tens_to_role"].get(d1_s)
    r2 = it["ones_to_role"].get(d2_s)
    if r1 is None or r2 is None:
        return "unmapped_digit"
    if r1 == r2:
        if r1 == "latest":
            return "exact_latest"
        if r1 == "stale":
            return "exact_stale"
        return "exact_distractor"
    if {r1, r2} == {"latest", "stale"}:
        return "mixed_latest_stale"
    return "mixed_other_pair"


def capture_part_means_tread(model: Any, id_lists: list[list[int]], pad_id: int, batch_size: int = 64) -> dict[str, Any]:
    """Capture exact fp32 mean activation at t_read for all 11 parts in PARTS_11."""
    import torch

    layers = model.model.layers
    hd = int(model.config.head_dim)
    d_mod = int(model.config.hidden_size)
    sums = {nm: torch.zeros(hd if kind == "head" else d_mod, dtype=torch.float64, device="cuda") for nm, kind, _, _ in PARTS_11}
    n_tot = len(id_lists)
    cur_last: Any = None
    hooks = []
    by_head_l: dict[int, list[tuple[str, int]]] = {}
    for nm, kind, li, hi in PARTS_11:
        if kind == "head":
            by_head_l.setdefault(li, []).append((nm, hi))
        else:
            def _make_mlp(name: str):
                def _post(_m, _i, o):
                    t = o[0] if isinstance(o, tuple) else o
                    v = t[torch.arange(t.shape[0], device=t.device), cur_last].double()
                    sums[name] += v.sum(dim=0)
                return _post
            hooks.append(layers[li].mlp.register_forward_hook(_make_mlp(nm)))
    for li, hlist in by_head_l.items():
        def _make_o(hl):
            def _pre(_m, args):
                x = args[0]  # [B, L, n_q * hd]
                v = x[torch.arange(x.shape[0], device=x.device), cur_last].double()
                for name, hi in hl:
                    sums[name] += v[:, hi * hd : (hi + 1) * hd].sum(dim=0)
            return _pre
        hooks.append(layers[li].self_attn.o_proj.register_forward_pre_hook(_make_o(hlist)))

    order = sorted(range(n_tot), key=lambda i: len(id_lists[i]))
    try:
        with torch.inference_mode():
            for s0 in range(0, n_tot, batch_size):
                bidxs = order[s0 : s0 + batch_size]
                lens = [len(id_lists[i]) for i in bidxs]
                ml = max(lens)
                inp = torch.full((len(bidxs), ml), pad_id, dtype=torch.long, device="cuda")
                msk = torch.zeros((len(bidxs), ml), dtype=torch.long, device="cuda")
                for bi, oi in enumerate(bidxs):
                    ln = len(id_lists[oi])
                    inp[bi, :ln] = torch.tensor(id_lists[oi], dtype=torch.long, device="cuda")
                    msk[bi, :ln] = 1
                cur_last = torch.tensor([ln - 1 for ln in lens], dtype=torch.long, device="cuda")
                _ = model.model(input_ids=inp, attention_mask=msk, use_cache=False)
    finally:
        for hh in hooks:
            hh.remove()
    return {nm: (sums[nm] / float(n_tot)).to(torch.bfloat16).detach() for nm in sums}


def run_ablated_cls_logits_tread(
    model: Any,
    id_lists: list[list[int]],
    pad_id: int,
    all_class_tids: list[int],
    ablate_names: tuple[str, ...],
    means: dict[str, Any],
    batch_size: int = 64,
) -> np.ndarray:
    """Run forward pass with exact t_read mean-ablation of `ablate_names`; return exact fp32 L28 class logits [N, C]."""
    import torch

    layers = model.model.layers
    norm = model.model.norm
    hd = int(model.config.head_dim)
    cls_t = torch.tensor(all_class_tids, dtype=torch.long, device="cuda")
    W_cls = model.lm_head.weight.index_select(0, cls_t).float().T.contiguous()
    b_cls = model.lm_head.bias.index_select(0, cls_t).float() if model.lm_head.bias is not None else None
    part_map = {nm: (kind, li, hi) for nm, kind, li, hi in PARTS_11}

    N = len(id_lists)
    out_lg = np.empty((N, len(all_class_tids)), dtype=np.float32)
    cur_bidxs: list[int] = []
    cur_last: Any = None
    hooks = []

    by_head_l: dict[int, list[tuple[str, int]]] = {}
    for nm in ablate_names:
        kind, li, hi = part_map[nm]
        if kind == "head":
            by_head_l.setdefault(li, []).append((nm, hi))
        else:
            mv = means[nm]
            def _make_mlp(mvec):
                def _post(_m, _i, o):
                    t = o[0] if isinstance(o, tuple) else o
                    t2 = t.clone()
                    t2[torch.arange(t.shape[0], device=t.device), cur_last] = mvec.to(t.dtype)
                    return (t2,) + o[1:] if isinstance(o, tuple) else t2
                return _post
            hooks.append(layers[li].mlp.register_forward_hook(_make_mlp(mv)))

    for li, hl in by_head_l.items():
        def _make_o(hlist):
            def _pre(_m, args):
                x = args[0].clone()
                bar = torch.arange(x.shape[0], device=x.device)
                for name, hi in hlist:
                    x[bar, cur_last, hi * hd : (hi + 1) * hd] = means[name].to(x.dtype)
                return (x,) + args[1:]
            return _pre
        hooks.append(layers[li].self_attn.o_proj.register_forward_pre_hook(_make_o(hl)))

    def _fin(_m, _i, o):
        hs = (o[0] if isinstance(o, tuple) else o).detach()
        v = hs[torch.arange(hs.shape[0], device=hs.device), cur_last]
        lg = torch.matmul(norm(v).float(), W_cls)
        if b_cls is not None:
            lg = lg + b_cls
        out_lg[cur_bidxs] = lg.cpu().numpy()

    hooks.append(layers[-1].register_forward_hook(_fin))

    order = sorted(range(N), key=lambda i: len(id_lists[i]))
    try:
        with torch.inference_mode():
            for s0 in range(0, N, batch_size):
                bidxs = order[s0 : s0 + batch_size]
                lens = [len(id_lists[i]) for i in bidxs]
                ml = max(lens)
                inp = torch.full((len(bidxs), ml), pad_id, dtype=torch.long, device="cuda")
                msk = torch.zeros((len(bidxs), ml), dtype=torch.long, device="cuda")
                for bi, oi in enumerate(bidxs):
                    ln = len(id_lists[oi])
                    inp[bi, :ln] = torch.tensor(id_lists[oi], dtype=torch.long, device="cuda")
                    msk[bi, :ln] = 1
                cur_bidxs = bidxs
                cur_last = torch.tensor([ln - 1 for ln in lens], dtype=torch.long, device="cuda")
                _ = model.model(input_ids=inp, attention_mask=msk, use_cache=False)
    finally:
        for hh in hooks:
            hh.remove()
    return out_lg


def mode_self_test() -> None:
    t0 = time.time()
    ds = generate_thread_check_dataset(SEED_THREAD, n_per_layout=4)
    assert len(ds) == 12
    it = ds[0]
    assert classify_two_digit_answer(it["latest"][0], it["latest"][1], it) == "exact_latest"
    assert classify_two_digit_answer(it["stale"][0], it["stale"][1], it) == "exact_stale"
    assert classify_two_digit_answer(it["dist1"][0], it["dist1"][1], it) == "exact_distractor"
    assert classify_two_digit_answer(it["latest"][0], it["stale"][1], it) == "mixed_latest_stale"
    assert classify_two_digit_answer(it["latest"][0], it["dist1"][1], it) == "mixed_other_pair"
    assert classify_two_digit_answer(None, "3", it) == "non_digit"
    print(json.dumps({
        "status": "SELF_TEST_PASS",
        "n_thread_sample": len(ds),
        "script_sha256": sha256_file(Path(__file__)),
        "elapsed_sec": round(time.time() - t0, 3),
    }))


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available()

    hf_hub = Path(args.hf_hub_dir)
    delta_dir = Path(args.delta_dir)
    out_p = Path(args.out_json)

    snap = hf_hub / "models--Qwen--Qwen3-0.6B-Base" / "snapshots" / REV_Q06
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    # Verify exact 2-token digitization of ALL 2-digit numbers 10..99 in Qwen3!
    for n2 in range(10, 100):
        e = tok.encode(str(n2), add_special_tokens=False)
        assert len(e) == 2 and tok.decode([e[0]]) == str(n2)[0] and tok.decode([e[1]]) == str(n2)[1], f"Unexpected 2-digit tok for {n2}: {e}"
    print("[TOK OK] Verified all 90 two-digit integers (10..99) tokenize as exact [tens, ones] 2 tokens.", flush=True)

    cd = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_DISC, n_per_form=gc_mod.N_PER_FORM_CENSUS)
    cc = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_CONF, n_per_form=gc_mod.N_PER_FORM_CENSUS)
    sha_d = gc_mod.prompts_sha256([it["prompt"] for f in gc_mod.FAMILIES_12 for fm in ("A", "B") for it in cd[f][fm]])
    sha_c = gc_mod.prompts_sha256([it["prompt"] for f in gc_mod.FAMILIES_12 for fm in ("A", "B") for it in cc[f][fm]])
    assert sha_d.startswith(EXPECTED_SHAS["census_disc_20261247"]) and sha_c.startswith(EXPECTED_SHAS["census_conf_20261248"])

    d10_tids = np.array([int(tok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)], dtype=np.int32)
    tid_to_digit = {int(d10_tids[d]): str(d) for d in range(10)}
    all_class_tids = sorted({int(t) for t in d10_tids.tolist()})
    tid_to_cpos = {tid: i for i, tid in enumerate(all_class_tids)}

    model = AutoModelForCausalLM.from_pretrained(str(snap), dtype=torch.bfloat16, local_files_only=True).to("cuda").eval()
    base_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # =========================================================================
    # ITEM 2: WHO OVERTURNS (diagnostic ONLY, untouched 0.6B, t_read single-part mean KO)
    # =========================================================================
    print("\n==================== [ITEM 2] WHO OVERTURNS (diagnostic only; never a repair) ====================", flush=True)
    disc_all_ids = [tok.encode(it["prompt"], add_special_tokens=True) for f in gc_mod.FAMILIES_12 for fm in ("A", "B") for it in cd[f][fm]]
    means_disc = capture_part_means_tread(model, disc_all_ids, pad_id, batch_size=64)

    who_overturns: dict[str, Any] = {}
    for fam, fm in TARGET_SLICES:
        items = cc[fam][fm]
        ids_sl = [tok.encode(it["prompt"], add_special_tokens=True) for it in items]
        means_within = capture_part_means_tread(model, ids_sl, pad_id, batch_size=64)
        cls_tids = np.array([int(tok.encode(cs, add_special_tokens=False)[0]) for cs in items[0]["classes_str"]], dtype=np.int32)
        cls_cpos = np.array([tid_to_cpos[int(t)] for t in cls_tids], dtype=np.int64)
        ans_t = np.array([int(tok.encode(it["ans_str"], add_special_tokens=False)[0]) for it in items], dtype=np.int32)

        # Baseline L22 & L28 exact K-class restricted logit lens
        clg_base, _ = fr_mod.extract_logit_lens_states(model, ids_sl, pad_id, 64, [22, 28], all_class_tids, want_full_vocab=False)
        # Verify empty ablation matches L28 baseline to < 1e-4
        chk0 = run_ablated_cls_logits_tread(model, ids_sl, pad_id, all_class_tids, (), means_disc, 64)
        assert float(np.max(np.abs(chk0 - clg_base[1]))) < 1e-4

        def _eval_grid(restrict_tids: np.ndarray, restrict_cpos: np.ndarray, means_dict: dict[str, Any]) -> dict[str, Any]:
            p22 = restrict_tids[np.argmax(clg_base[0][:, restrict_cpos], axis=1)]
            p28 = restrict_tids[np.argmax(clg_base[1][:, restrict_cpos], axis=1)]
            ok22, ok28 = (p22 == ans_t), (p28 == ans_t)
            rr_m = ok22 & ok28
            rw_m = ok22 & (~ok28)
            wr_m = (~ok22) & ok28
            ww_m = (~ok22) & (~ok28)
            rows = {}
            all_targets = [(nm, (nm,)) for nm, _, _, _ in PARTS_11] + list(EXTRA_GROUPS)
            for label, names_t in all_targets:
                lg_a = run_ablated_cls_logits_tread(model, ids_sl, pad_id, all_class_tids, names_t, means_dict, 64)
                pa = restrict_tids[np.argmax(lg_a[:, restrict_cpos], axis=1)]
                oka = (pa == ans_t)
                rw_kept = int((rw_m & oka).sum())
                rr_brk = int((rr_m & (~oka)).sum())
                wr_lost = int((wr_m & (~oka)).sum())
                ww_won = int((ww_m & oka).sum())
                rows[label] = {
                    "note": "diagnostic only; never reported as a repair",
                    "rw_kept_count": rw_kept,
                    "rw_kept_share": round(rw_kept / max(1, int(rw_m.sum())), 5),
                    "rr_broken_count": rr_brk,
                    "rr_broken_share": round(rr_brk / max(1, int(rr_m.sum())), 5),
                    "ww_rescued_count": ww_won,
                    "wr_broken_count": wr_lost,
                    "acc_L28_ablated": round(float(oka.mean()), 5),
                    "delta_acc_L28": round(float(oka.mean() - ok28.mean()), 5),
                }
            return {
                "baseline_counts": {"RR": int(rr_m.sum()), "RW_lost_late": int(rw_m.sum()), "WR": int(wr_m.sum()), "WW": int(ww_m.sum())},
                "baseline_acc_L22": round(float(ok22.mean()), 5),
                "baseline_acc_L28": round(float(ok28.mean()), 5),
                "by_component": rows,
            }

        sl_key = f"{fam}_form_{fm}"
        prim = _eval_grid(cls_tids, cls_cpos, means_disc)
        sens = _eval_grid(cls_tids, cls_cpos, means_within)
        rec = {"primary_census_disc_mean": prim, "sensitivity_within_slice_mean": sens}
        if fam == "compute_inc":
            d10_cpos = np.array([tid_to_cpos[int(t)] for t in d10_tids], dtype=np.int64)
            rec["primary_10digit_restricted_incl_init1"] = _eval_grid(d10_tids, d10_cpos, means_disc)
        who_overturns[sl_key] = rec

        print(f"  [{sl_key}] base L22={prim['baseline_acc_L22']:.3f} -> L28={prim['baseline_acc_L28']:.3f} | counts={prim['baseline_counts']}", flush=True)
        for nm, rv in prim["by_component"].items():
            sv = sens["by_component"][nm]
            print(
                f"    {nm:18s} | disc_mean: RW_kept={rv['rw_kept_count']:2d}/{prim['baseline_counts']['RW_lost_late']} ({rv['rw_kept_share']:.3f}) "
                f"RR_brk={rv['rr_broken_count']:2d}/{prim['baseline_counts']['RR']} ({rv['rr_broken_share']:.3f}) dAcc={rv['delta_acc_L28']:+.3f} "
                f"| within_RW={sv['rw_kept_share']:.3f}",
                flush=True,
            )

    # =========================================================================
    # ITEM 3: THREAD CHECK (fresh 2-digit look-up, N=480, 2 exact answer tokens!)
    # =========================================================================
    print("\n==================== [ITEM 3] THREAD CHECK (2-digit look-up, seed=20261265, N=480) ====================", flush=True)
    thr_items = generate_thread_check_dataset(SEED_THREAD, n_per_layout=160)
    thr_sha = gc_mod.prompts_sha256([it["prompt"] for it in thr_items])
    # Verify exact token positions of BOTH tens & ones digit of every role (stale, dist1, latest, dist2)!
    thr_ids: list[list[int]] = []
    thr_pos: list[dict[str, tuple[int, int]]] = []
    for it in thr_items:
        enc = tok(it["prompt"], add_special_tokens=True, return_offsets_mapping=True)
        ids = enc["input_ids"]
        offs = enc["offset_mapping"]
        rmap: dict[str, tuple[int, int]] = {}
        for role in ("stale", "dist1", "latest", "dist2"):
            cs, ce = it["spans"][role]
            t_idxs = [ti for ti, (a, b) in enumerate(offs) if b > cs and a < ce]
            assert len(t_idxs) == 2, f"Expected 2 digit tokens for {role}, got {t_idxs}"
            assert tok.decode([ids[t_idxs[0]]]) == it[role][0] and tok.decode([ids[t_idxs[1]]]) == it[role][1]
            rmap[role] = (t_idxs[0], t_idxs[1])
        thr_ids.append(ids)
        thr_pos.append(rmap)
    print(f"  [THREAD OK] N={len(thr_items)} (sha={thr_sha[:16]}), 100% exact 2-token spans verified.", flush=True)

    roles_4 = ("latest", "stale", "dist1", "dist2")

    def _eval_thread_arm(arm_name: str) -> dict[str, Any]:
        # Step 1: exact chunked fp32 full-vocab top-1 at t1 + 4-head attention at t1
        _, ft1_step1 = fr_mod.extract_logit_lens_states(model, thr_ids, pad_id, 64, [28], all_class_tids, want_full_vocab=True)
        pred_t1 = ft1_step1[0]  # [N]
        att_t1 = gc_mod.qwen3_capture_tread_attn(model, thr_ids, pad_id, 64, keep_heads=CHOOSER_HEADS)

        # Step 2 (greedy-decoded prefix: prompt + pred_t1)
        ids_step2_g = [thr_ids[i] + [int(pred_t1[i])] for i in range(len(thr_items))]
        _, ft1_step2 = fr_mod.extract_logit_lens_states(model, ids_step2_g, pad_id, 64, [28], all_class_tids, want_full_vocab=True)
        pred_t2 = ft1_step2[0]
        att_t2_g = gc_mod.qwen3_capture_tread_attn(model, ids_step2_g, pad_id, 64, keep_heads=CHOOSER_HEADS)

        # Step 2 (teacher-forced gold tens digit: prompt + gold_d1)
        ids_step2_tf = [thr_ids[i] + [int(tok.encode(thr_items[i]["latest"][0], add_special_tokens=False)[0])] for i in range(len(thr_items))]
        att_t2_tf = gc_mod.qwen3_capture_tread_attn(model, ids_step2_tf, pad_id, 64, keep_heads=CHOOSER_HEADS)

        cats = ("exact_latest", "exact_stale", "exact_distractor", "mixed_latest_stale", "mixed_other_pair", "unmapped_digit", "non_digit")

        def _summ_idxs(idxs: list[int]) -> dict[str, Any]:
            n = len(idxs)
            cnts = {c: 0 for c in cats}
            # Attention stats: mean 4-head attn on latest/stale tens & ones at t1 and t2, plus same-source-slot match!
            t1_lat_d1, t1_stl_d1 = [], []
            t2g_lat_d2, t2g_lat_d1, t2g_stl_d2 = [], [], []
            t2tf_lat_d2, t2tf_stl_d2 = [], []
            same_src_mean_g, same_src_mean_tf = [], []
            same_src_per_h_g = [[] for _ in range(4)]
            src_lat_both_g = []
            for i in idxs:
                it = thr_items[i]
                pm = thr_pos[i]
                d1_s = tid_to_digit.get(int(pred_t1[i]))
                d2_s = tid_to_digit.get(int(pred_t2[i]))
                cnts[classify_two_digit_answer(d1_s, d2_s, it)] += 1
                a1 = att_t1[i].astype(np.float32)       # [4, L]
                a2g = att_t2_g[i].astype(np.float32)    # [4, L+1]
                a2t = att_t2_tf[i].astype(np.float32)   # [4, L+1]
                a1m, a2gm, a2tm = a1.mean(axis=0), a2g.mean(axis=0), a2t.mean(axis=0)
                t1_lat_d1.append(float(a1m[pm["latest"][0]]))
                t1_stl_d1.append(float(a1m[pm["stale"][0]]))
                t2g_lat_d2.append(float(a2gm[pm["latest"][1]]))
                t2g_lat_d1.append(float(a2gm[pm["latest"][0]]))
                t2g_stl_d2.append(float(a2gm[pm["stale"][1]]))
                t2tf_lat_d2.append(float(a2tm[pm["latest"][1]]))
                t2tf_stl_d2.append(float(a2tm[pm["stale"][1]]))
                # Argmax over 4 source assignments (t1 on tens slot, t2 on ones slot!)
                s1 = max(roles_4, key=lambda r: float(a1m[pm[r][0]]))
                s2g = max(roles_4, key=lambda r: float(a2gm[pm[r][1]]))
                s2t = max(roles_4, key=lambda r: float(a2tm[pm[r][1]]))
                same_src_mean_g.append(1.0 if s1 == s2g else 0.0)
                same_src_mean_tf.append(1.0 if s1 == s2t else 0.0)
                src_lat_both_g.append(1.0 if (s1 == "latest" and s2g == "latest") else 0.0)
                for hk in range(4):
                    h1 = max(roles_4, key=lambda r: float(a1[hk, pm[r][0]]))
                    h2 = max(roles_4, key=lambda r: float(a2g[hk, pm[r][1]]))
                    same_src_per_h_g[hk].append(1.0 if h1 == h2 else 0.0)
            mix_tot = (cnts["mixed_latest_stale"] + cnts["mixed_other_pair"]) / float(n)
            return {
                "n": n,
                "counts": cnts,
                "shares": {c: round(cnts[c] / float(n), 5) for c in cats},
                "mixed_total_rate": round(mix_tot, 5),
                "reading": "THREAD_HELD" if mix_tot < 0.05 else "THREAD_BREAKS",
                "attn_4head_mean": {
                    "t1_on_latest_d1": round(float(np.mean(t1_lat_d1)), 5),
                    "t1_on_stale_d1": round(float(np.mean(t1_stl_d1)), 5),
                    "t2_greedy_on_latest_d2": round(float(np.mean(t2g_lat_d2)), 5),
                    "t2_greedy_on_latest_d1": round(float(np.mean(t2g_lat_d1)), 5),
                    "t2_greedy_on_stale_d2": round(float(np.mean(t2g_stl_d2)), 5),
                    "t2_gold_on_latest_d2": round(float(np.mean(t2tf_lat_d2)), 5),
                    "t2_gold_on_stale_d2": round(float(np.mean(t2tf_stl_d2)), 5),
                    "same_source_assignment_rate_greedy": round(float(np.mean(same_src_mean_g)), 5),
                    "same_source_assignment_rate_gold_t1": round(float(np.mean(same_src_mean_tf)), 5),
                    "both_on_latest_rate_greedy": round(float(np.mean(src_lat_both_g)), 5),
                    "same_source_per_head_greedy": {
                        f"L{l}H{h}": round(float(np.mean(same_src_per_h_g[hk])), 5) for hk, (l, h) in enumerate(CHOOSER_HEADS)
                    },
                },
            }

        out_a = {"all_480": _summ_idxs(list(range(len(thr_items))))}
        for lay in ("python_assign", "kv_log", "prose_ledger"):
            out_a[lay] = _summ_idxs([i for i, it in enumerate(thr_items) if it["layout"] == lay])
        return out_a

    thread_by_arm: dict[str, Any] = {}
    thread_by_arm["untouched"] = _eval_thread_arm("untouched")
    for aname, dfn in DELTA_SPECS:
        rt_mod.apply_saved_delta(model, base_sd, delta_dir / dfn)
        thread_by_arm[aname] = _eval_thread_arm(aname)
    model.load_state_dict(base_sd, strict=True)

    # 3-seed means for TASK and CONTROL
    task_mix3 = float(np.mean([thread_by_arm[f"TASK_s{s}"]["all_480"]["mixed_total_rate"] for s in (101, 102, 103)]))
    task_lat3 = float(np.mean([thread_by_arm[f"TASK_s{s}"]["all_480"]["shares"]["exact_latest"] for s in (101, 102, 103)]))
    ctrl_mix3 = float(np.mean([thread_by_arm[f"CONTROL_s{s}"]["all_480"]["mixed_total_rate"] for s in (101, 102, 103)]))
    ctrl_lat3 = float(np.mean([thread_by_arm[f"CONTROL_s{s}"]["all_480"]["shares"]["exact_latest"] for s in (101, 102, 103)]))
    for aname in ("untouched", "TASK_s101", "TASK_s102", "TASK_s103", "S2_L19_KV2_s101", "AIM_s101", "CONTROL_s101"):
        a = thread_by_arm[aname]["all_480"]
        at = a["attn_4head_mean"]
        print(
            f"  [THREAD {aname:16s}] lat={a['shares']['exact_latest']:.3f} stl={a['shares']['exact_stale']:.3f} "
            f"mix={a['mixed_total_rate']:.4f} (ls={a['shares']['mixed_latest_stale']:.4f} oth={a['shares']['mixed_other_pair']:.4f}) "
            f"[{a['reading']:13s}] | same_src={at['same_source_assignment_rate_greedy']:.3f} "
            f"t1_lat1={at['t1_on_latest_d1']:.3f} t2_lat2={at['t2_greedy_on_latest_d2']:.3f}",
            flush=True,
        )

    rep = {
        "status": "OK",
        "authority_ref": "AUTHOR'S NOTE 2026-12-06 ~10:50 PT, Items 2 (WHO OVERTURNS) & 3 (THREAD CHECK)",
        "zero_text_stored": True,
        "redirect_before_remove_note": (
            "Item 2 single-component mean ablations are strictly diagnostic and never reported as a repair. "
            "For reference, retired 8-head all-position switch-off a2 dropped HumanEval to 24.4% (-4.3 pp) and MBPP to 34.4% (-12.6 pp)."
        ),
        "script_sha256": sha256_file(Path(__file__)),
        "model_id": "Qwen/Qwen3-0.6B-Base",
        "revision": REV_Q06,
        "dtype": "bfloat16",
        "lm_head_precision": "exact_chunked_fp32",
        "tf32_enabled": False,
        "item2_registered_prediction": "layer-22 parts account for most of the look-up loss; L24H12 or L25H9 for most of the compute_inc loss.",
        "item2_who_overturns_diagnostic": who_overturns,
        "item3_thread_check": {
            "seed": SEED_THREAD,
            "n_total": len(thr_items),
            "prompts_sha256": thr_sha,
            "TASK_3seed_mean_exact_latest": round(task_lat3, 5),
            "TASK_3seed_mean_mixed_total": round(task_mix3, 5),
            "TASK_3seed_reading": "THREAD_HELD" if task_mix3 < 0.05 else "THREAD_BREAKS",
            "S2_mixed_total": thread_by_arm["S2_L19_KV2_s101"]["all_480"]["mixed_total_rate"],
            "S2_reading": thread_by_arm["S2_L19_KV2_s101"]["all_480"]["reading"],
            "CONTROL_3seed_mean_exact_latest": round(ctrl_lat3, 5),
            "CONTROL_3seed_mean_mixed_total": round(ctrl_mix3, 5),
            "by_arm": thread_by_arm,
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
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        for k in ("hf_hub_dir", "delta_dir", "out_json"):
            assert getattr(args, k), f"Missing --{k.replace('_','-')}"
        mode_run(args)


if __name__ == "__main__":
    main()
