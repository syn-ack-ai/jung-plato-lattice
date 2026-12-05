r"""Exploratory Part B — Teacher Skill Census on ARN (Referee Note Part B1–B2 + Combined Note Item 8a–8f; Mac MLX, Eval Only).

STATUS: EXPLORATORY_UNREGISTERED (dated pre-run amendments committed BEFORE execution).
Zero ARN narrative text or generated reasoning ever enters git, output JSON, notes, or logs.

Conditions:
  - Condition 1 (`zero_shot_raw`, all 8 models): locked Test R R2 prompt (`R2_PROMPT_TEMPLATE`), both option orders,
    order-averaged accuracy & log-prob margin, 10k item-bootstrap CIs.
  - Condition 1b (`zero_shot_chat`, all 8 models): same R2 question inside each model's chat template (user turn =
    R2 text through options/question; assistant turn prefilled with `"Answer: Option"`, `continue_final_message=True`,
    `enable_thinking=False` where supported; `n/a` if no chat template), both option orders.
  - Condition 2 (`three_demo_no_reasoning_on_test`, 5 teachers only — relabelled per Item 8d): 3 fixed worked
    examples (excluded from scoring, leaving n=1,092 all / n=394 clean intact) followed by test prompt ending
    `"Answer: Option"` (no reasoning generated on the test item; NOT comparable to ARN paper's CoT).
      * Worked example metadata (no text): `id="9"` (`far_vs_near`, `Option A`), `id="15"` (`far_vs_far`, `Option B`),
        `id="2"` (`near_vs_near`, `Option A`).
      * `LOCKED_EXAMPLE_IDS_SHA256   = 0c3e242ca409c04d9becf378dc49c8ed676e72a987843bc3f450f65108e7ff51`
      * `LOCKED_EXAMPLES_FILE_SHA256 = 7a7b8096a2863d366ac991049d74f3f05c72ddd14666aa872d539ff45639eb41`
  - Condition 3 (`reason_then_answer`, Item 8e — `llama31_8b`, `mistral7b`, `student_qwen06b` on fixed 100/partition
    = 400-triple subsample, lowest SHA-256 of `id` among non-example triples):
      * `LOCKED_COND3_IDS_JSON_SHA256 = 60ea794a457e00a04354aa8a77079dc82fd2d1814b903536b3a0249ef988a9c6`
      * `LOCKED_COND3_IDS_FLAT_SHA256 = 617818ae1fac180f442f41c8b218c660e85ce7f7ae6d5a8e39f9317e18b94ddd`
      * Prompt = 3-shot prefix + test item ending `"Reasoning:"`; greedy up to 160 new tokens stopping at `"Answer:"`;
        then append `"Answer: Option"` and score `A` vs `B` in both option orders. Generated reasoning saved strictly
        outside git (`--cond3-reasoning-jsonl`). Reports Conditions 1, 1b, 2, and 3 side by side on that subsample.
  - Pre-stated Instrument Check (Item 8c):
      A format (`1` or `1b`) is valid iff >= 1 text-cluster teacher (`llama31_8b`, `mistral7b`, `qwen38_27b`) reaches
      accuracy >= 0.75 on `near_vs_far` (`all_excl_3ex`, n=294). B2 (>= 20 pp teacher-minus-student gap) is evaluated
      in the valid format with higher text-cluster mean on `near_vs_far` (chosen on `near_vs_far` only), with
      `teacher - student` computed within that format. If neither is valid -> `"forced-choice format does not elicit
      the skill"` and B2 is NOT evaluated.
  - Truncation check (Item 8f): logs exact `n_truncated` per model & condition; no prompt is truncated (full sequence
    passed without capping).
  - Item 44a ("Three rungs", pre-run amendment before census starts):
      During the exact Condition 1 and Condition 1b forward passes (ZERO extra forward passes for Cond 1 / 1b),
      captures the final prompt position hidden state (where A / B logits are read) at `30 / 50 / 70 / 85%` depth
      (Inkling at structural rule visits `v17 / v29 / v41 / v47`; `student_qwen06b` at blocks `8 / 14 / 19 / 23 / 27`)
      for both option orders (`AB`, `BA`), PLUS the Item 44c blanked-query control prompts (`anchor=""`) in the same
      model load. Saved strictly outside git (`--save-rung1-states-dir`), `float16`, IDs and option order ONLY (zero text).
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import zlib

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(SCRIPT_DIR.parents[4].parent)))
E264_DIR = SYS_ROOT / "exp264_world_myth_jung"

for p in (str(SCRIPT_DIR), str(E264_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from run_exploratory_test_r1_rep_arn_cuda_mlx import load_arn_csv  # noqa: E402
from run_exploratory_test_r_relational_structure_cuda import R2_PROMPT_TEMPLATE  # noqa: E402

TEACHERS_5 = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b")
TEXT_CLUSTER_3 = ("llama31_8b", "mistral7b", "qwen38_27b")
BLINDS_2 = ("phi4_mini", "olmo3_7b")
ALL_8 = TEACHERS_5 + BLINDS_2 + ("student_qwen06b",)
COND3_MODELS = ("llama31_8b", "mistral7b", "student_qwen06b")
PARTITIONS = ("far_vs_near", "far_vs_far", "near_vs_near", "near_vs_far")

MODEL_BUILD_TYPE = {
    "gemma4_31b": "instruction-tuned (gemma-4-31b-it-4bit)",
    "qwen38_27b": "instruction-tuned (Qwen3.8-27B-MLX-8bit)",
    "inkling2_mini": "instruction-tuned (Inkling-2-Mini-4bit)",
    "llama31_8b": "instruction-tuned (Meta-Llama-3.1-8B-Instruct-4bit)",
    "mistral7b": "instruction-tuned (Mistral-7B-Instruct-v0.3-4bit)",
    "phi4_mini": "instruction-tuned (Phi-4-mini-instruct-4bit)",
    "olmo3_7b": "instruction-tuned (Olmo-3-7B-Instruct-4bit)",
    "student_qwen06b": "instruction-tuned (Qwen/Qwen3-0.6B unified post-trained, non-Base)",
}

LOCKED_EXAMPLE_IDS = ["9", "15", "2"]
LOCKED_EXAMPLE_METADATA_NO_TEXT = [
    {"id": "9", "partition": "far_vs_near", "correct_letter": "A"},
    {"id": "15", "partition": "far_vs_far", "correct_letter": "B"},
    {"id": "2", "partition": "near_vs_near", "correct_letter": "A"},
]
LOCKED_EXAMPLE_IDS_SHA256 = "0c3e242ca409c04d9becf378dc49c8ed676e72a987843bc3f450f65108e7ff51"
LOCKED_EXAMPLES_FILE_SHA256 = "7a7b8096a2863d366ac991049d74f3f05c72ddd14666aa872d539ff45639eb41"

LOCKED_COND3_IDS_JSON_SHA256 = "60ea794a457e00a04354aa8a77079dc82fd2d1814b903536b3a0249ef988a9c6"
LOCKED_COND3_IDS_FLAT_SHA256 = "617818ae1fac180f442f41c8b218c660e85ce7f7ae6d5a8e39f9317e18b94ddd"

R2_USER_TEMPLATE = (
    "Read the reference passage and the two candidate passages below. "
    "Which candidate shares the same underlying structure or pattern as the reference passage, "
    "Option A or Option B?\n\n"
    "Reference: {anchor}\n\n"
    "Option A: {cand_a}\n\n"
    "Option B: {cand_b}"
)

R2_REASONING_TEMPLATE = (
    "Read the reference passage and the two candidate passages below. "
    "Which candidate shares the same underlying structure or pattern as the reference passage, "
    "Option A or Option B?\n\n"
    "Reference: {anchor}\n\n"
    "Option A: {cand_a}\n\n"
    "Option B: {cand_b}\n\n"
    "Reasoning:"
)


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _boot_mean(vals: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    v = np.asarray(vals, dtype=np.float64)
    n = len(v)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bm = v[idx].mean(axis=1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    return {
        "n": int(n),
        "mean": round(float(v.mean()), 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "se": round(float(bm.std(ddof=1)), 5),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "sig_gt_0": bool(lo > 0.0),
        "sig_lt_0": bool(hi < 0.0),
    }


def _boot_paired_diff(a: np.ndarray, b: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    assert len(va) == len(vb)
    res = _boot_mean(va - vb, seed=seed, n_boot=n_boot)
    res["mean_a"] = round(float(va.mean()), 5)
    res["mean_b"] = round(float(vb.mean()), 5)
    res["diff"] = res.pop("mean")
    return res


def _build_3shot_prefix(examples_json: Path) -> tuple:
    raw_bytes = examples_json.read_bytes()
    file_sha = hashlib.sha256(raw_bytes).hexdigest()
    assert file_sha == LOCKED_EXAMPLES_FILE_SHA256, f"Worked-examples SHA-256 mismatch: {file_sha}"
    data = json.loads(raw_bytes.decode("utf-8"))
    ex_ids = [str(x) for x in data["example_ids"]]
    ids_sha = hashlib.sha256(json.dumps(ex_ids).encode("utf-8")).hexdigest()
    assert ex_ids == LOCKED_EXAMPLE_IDS and ids_sha == LOCKED_EXAMPLE_IDS_SHA256
    blocks = []
    for ex in data["examples"]:
        blocks.append(
            "Read the reference passage and the two candidate passages below. "
            "Which candidate shares the same underlying structure or pattern as the reference passage, "
            "Option A or Option B?\n\n"
            f"Reference: {ex['reference']}\n\n"
            f"Option A: {ex['option_a']}\n\n"
            f"Option B: {ex['option_b']}\n\n"
            f"Reasoning: {ex['reasoning']}\n"
            f"Answer: Option {ex['correct_letter']}"
        )
    prefix = "\n\n---\n\n".join(blocks) + "\n\n---\n\n"
    meta = {
        "example_ids": ex_ids,
        "examples_meta_no_text": LOCKED_EXAMPLE_METADATA_NO_TEXT,
        "example_ids_sha256": ids_sha,
        "examples_file_sha256": file_sha,
    }
    return prefix, set(ex_ids), meta


def _select_cond3_subsample(triples: list, ex_id_set: set) -> tuple:
    cond3_by_cat = {}
    flat_ids = []
    for cat in PARTITIONS:
        cands = [it["id"] for it in triples if it["category"] == cat and it["id"] not in ex_id_set]
        chosen = sorted(cands, key=lambda x: hashlib.sha256(str(x).encode("utf-8")).hexdigest())[:100]
        cond3_by_cat[cat] = chosen
        flat_ids.extend(chosen)
    j_sha = hashlib.sha256(json.dumps(cond3_by_cat, sort_keys=True).encode("utf-8")).hexdigest()
    f_sha = hashlib.sha256("\n".join(flat_ids).encode("utf-8")).hexdigest()
    assert j_sha == LOCKED_COND3_IDS_JSON_SHA256 and f_sha == LOCKED_COND3_IDS_FLAT_SHA256, (
        f"Condition 3 subsample SHA mismatch: json={j_sha}, flat={f_sha}"
    )
    id_set = set(flat_ids)
    sub_items = [it for it in triples if it["id"] in id_set]
    return sub_items, cond3_by_cat, {
        "n_per_partition": {k: len(v) for k, v in cond3_by_cat.items()},
        "n_total": len(flat_ids),
        "ids_json_sha256": j_sha,
        "ids_flat_sha256": f_sha,
    }


def _eval_model_mlx(
    model_name: str,
    model_path: str,
    triples: list,
    prefix_3shot: str,
    ex_id_set: set,
    cond3_items: list,
    run_cond2: bool,
    run_cond3: bool,
    cond3_reasoning_jsonl: Path = None,
    save_rung1_states_dir: Path = None,
):
    import mlx.core as mx
    from mlx_lm import load as mlx_load
    from mlx_lm.models.cache import make_prompt_cache

    e258_dir = SYS_ROOT / "exp258_code_lattice"
    if str(e258_dir) not in sys.path:
        sys.path.insert(0, str(e258_dir))
    import extract_and_align_code_lattice as cl  # noqa: E402

    t0 = time.time()
    print(f"[ARN-CENSUS] Loading {model_name} ({model_path})...", flush=True)
    model, tok = mlx_load(model_path)
    hf_tok = getattr(tok, "_tokenizer", tok)

    # Item 44a: Attach lightweight final-position state capture hook at 30/50/70/85% (Inkling at rule visits v17/v29/v41/v47;
    # student_qwen06b at blocks 8/14/19/23/27). Active ONLY during Cond 1 / 1b / blanked-query passes (ZERO extra passes for Cond 1/1b!).
    capture_enabled = [False]
    rec_buf = {}
    visit_ctr = [0]
    patched_classes = {}
    depth_tags_order = []
    depth_layer_map = {}
    n_visits = None
    if save_rung1_states_dir is not None:
        layers = cl._find_layers(model)
        layer_ids = {id(blk) for blk in layers}
        is_ink = (model_name == "inkling2_mini")
        n_visits = 48 if is_ink else len(layers)
        if is_ink:
            # Item 44a: Inkling at structural rule loop-exit visits v17/v29/v41/v47
            tag_to_v = {"d30": 17, "d50": 29, "d70": 41, "d85": 47}
        elif model_name == "student_qwen06b":
            # Blocks 8/14/19/23 (30/50/70/85%) plus block 27 matching Item 44b
            tag_to_v = {"d30": 8, "d50": 14, "d70": 19, "d85": 23, "L27": 27}
        else:
            tag_to_v = {
                f"d{dp}": max(1, min(n_visits - 2, int(round((dp / 100.0) * (n_visits - 1)))))
                for dp in (30, 50, 70, 85)
            }
        depth_tags_order = list(tag_to_v.keys())
        depth_layer_map = dict(tag_to_v)
        v_to_tags = {}
        for tg, vi in tag_to_v.items():
            v_to_tags.setdefault(vi, []).append(tg)

        for blk in layers:
            cls = type(blk)
            if cls not in patched_classes:
                orig_fn = cls.__call__
                patched_classes[cls] = orig_fn

                def _make_hk(fn):
                    def _hk(self, *a, **k):
                        out = fn(self, *a, **k)
                        if capture_enabled[0] and id(self) in layer_ids:
                            vi = visit_ctr[0]
                            visit_ctr[0] = vi + 1
                            tgs = v_to_tags.get(vi)
                            if tgs:
                                h = out[0] if isinstance(out, tuple) else out
                                h_last = h[0, -1]
                                for tg in tgs:
                                    rec_buf[tg] = h_last
                        return out
                    return _hk

                cls.__call__ = _make_hk(orig_fn)

    def _restore_hooks():
        for cls, orig_fn in patched_classes.items():
            cls.__call__ = orig_fn
        patched_classes.clear()

    has_ct = bool(getattr(hf_tok, "chat_template", None))
    ct_str = str(getattr(hf_tok, "chat_template", "") or "")
    has_think = ("enable_thinking" in ct_str) or ("<think>" in ct_str)

    # Context-verified single-token IDs for " A" and " B" following "Answer: Option"
    p_base = "Answer: Option"
    ids_p = hf_tok.encode(p_base, add_special_tokens=False)
    ids_pA = hf_tok.encode(p_base + " A", add_special_tokens=False)
    ids_pB = hf_tok.encode(p_base + " B", add_special_tokens=False)
    assert ids_pA[: len(ids_p)] == ids_p and len(ids_pA) == len(ids_p) + 1, f"Non-single A token on {model_name}"
    assert ids_pB[: len(ids_p)] == ids_p and len(ids_pB) == len(ids_p) + 1, f"Non-single B token on {model_name}"
    tok_A, tok_B = int(ids_pA[-1]), int(ids_pB[-1])

    bos_id = getattr(hf_tok, "bos_token_id", None)
    bos_tok_str = getattr(hf_tok, "bos_token", None)

    def _encode_no_trunc(text: str, add_special: bool = True, force_bos: bool = False) -> list:
        ids = hf_tok.encode(text, add_special_tokens=add_special)
        if force_bos and bos_id is not None and (len(ids) == 0 or int(ids[0]) != int(bos_id)):
            ids = [int(bos_id)] + ids
        return ids

    rung1_state_pack = {}

    def _score_prompt_pair_fn(
        items_subset: list,
        make_prompts_fn,
        label: str,
        add_special: bool = True,
        force_bos: bool = False,
        capture_key: str = None,
    ):
        n = len(items_subset)
        m1 = np.zeros(n, dtype=np.float64)
        m2 = np.zeros(n, dtype=np.float64)
        p1 = np.zeros(n, dtype=np.float64)
        p2 = np.zeros(n, dtype=np.float64)
        max_len_seen = 0
        n_truncated = 0
        first_tok_ids_seen = set()
        first_tok_id_sample = None
        n_began_with_bos = 0
        do_cap = bool(capture_key is not None and save_rung1_states_dir is not None and depth_tags_order)
        cap_bufs = {tg: [None, None] for tg in depth_tags_order} if do_cap else None
        if do_cap:
            for tg in depth_tags_order:
                cap_bufs[tg] = [[], []]
        capture_enabled[0] = do_cap
        try:
            for i, it in enumerate(items_subset):
                p_ab, p_ba = make_prompts_fn(it)
                for order_idx, ptxt in enumerate((p_ab, p_ba)):
                    ids = _encode_no_trunc(ptxt, add_special=add_special, force_bos=force_bos)
                    if ids:
                        ft = int(ids[0])
                        if first_tok_id_sample is None:
                            first_tok_id_sample = ft
                        first_tok_ids_seen.add(ft)
                        if bos_id is not None and ft == int(bos_id):
                            n_began_with_bos += 1
                    if len(ids) > max_len_seen:
                        max_len_seen = len(ids)
                    rec_buf.clear()
                    visit_ctr[0] = 0
                    logits = model(mx.array([ids], dtype=mx.int32))[0, -1].astype(mx.float32)
                    la = logits[tok_A]
                    lb = logits[tok_B]
                    if do_cap:
                        if i == 0 and order_idx == 0:
                            assert visit_ctr[0] == n_visits, (
                                f"[ITEM44A] Expected {n_visits} layer visits on {model_name}, got {visit_ctr[0]}"
                            )
                            assert len(rec_buf) == len(depth_tags_order), (
                                f"[ITEM44A] Missing captured depths on {model_name}: got {list(rec_buf.keys())}"
                            )
                        cap_arrs = [rec_buf[tg].astype(mx.float32) for tg in depth_tags_order]
                        mx.eval(la, lb, *cap_arrs)
                        for tg, ca in zip(depth_tags_order, cap_arrs):
                            v_np = np.asarray(ca, dtype=np.float32)
                            if not np.isfinite(v_np).all():
                                raise ValueError(f"[ITEM44:NON_FINITE] {model_name} {capture_key} {tg} item={i} ord={order_idx}")
                            cap_bufs[tg][order_idx].append(v_np.astype(np.float16))
                        rec_buf.clear()
                    else:
                        mx.eval(la, lb)
                    diff_ab = float(la.item()) - float(lb.item())
                    if order_idx == 0:
                        m1[i] = diff_ab
                        p1[i] = 1.0 / (1.0 + np.exp(-np.clip(diff_ab, -40.0, 40.0)))
                    else:
                        m2[i] = -diff_ab
                        p2[i] = 1.0 / (1.0 + np.exp(-np.clip(-diff_ab, -40.0, 40.0)))
                if (i + 1) % 250 == 0 or (i + 1) == n:
                    avg_m = 0.5 * (m1[: i + 1] + m2[: i + 1])
                    print(
                        f"  [{model_name}:{label}] {i+1}/{n} | acc={float(np.mean(avg_m > 0)):.4f} "
                        f"margin={float(avg_m.mean()):+.4f} max_len={max_len_seen} first_tok={first_tok_id_sample} ({time.time()-t0:.1f}s)",
                        flush=True,
                    )
        finally:
            capture_enabled[0] = False
            rec_buf.clear()
        if do_cap:
            for tg in depth_tags_order:
                arr0 = np.stack(cap_bufs[tg][0], axis=0)  # (N, D) float16
                arr1 = np.stack(cap_bufs[tg][1], axis=0)  # (N, D) float16
                rung1_state_pack[f"{capture_key}__{tg}"] = np.stack([arr0, arr1], axis=1)  # (N, 2, D) float16
            rung1_state_pack[f"{capture_key}__diff_ab_orders"] = np.stack([m1, -m2], axis=1).astype(np.float32)  # raw (A-B) for AB & BA
        margins = 0.5 * (m1 + m2)
        return {
            "ids": [it["id"] for it in items_subset],
            "margins": margins.tolist(),
            "hits": (margins > 0.0).astype(np.float64).tolist(),
            "ptrue": (0.5 * (p1 + p2)).tolist(),
            "order1_acc": round(float(np.mean(m1 > 0.0)), 5),
            "order2_acc": round(float(np.mean(m2 > 0.0)), 5),
            "max_prompt_tokens": int(max_len_seen),
            "n_truncated": int(n_truncated),
            "first_token_id": first_tok_id_sample,
            "n_unique_first_token_ids": int(len(first_tok_ids_seen)),
            "began_with_bos": bool(bos_id is not None and n_began_with_bos == 2 * n),
        }

    # Condition 1 & 1b (plus blanked-query control when capturing Item 44a/44c states); always restore hooks via finally.
    try:
        # Condition 1: zero-shot raw R2 prompt (Item 30: explicit BOS where defined; Item 44a: capture 4-depth states in same pass)
        def _mk_cond1(it):
            return (
                R2_PROMPT_TEMPLATE.format(anchor=it["query"], cand_a=it["analogy"], cand_b=it["distractor"]),
                R2_PROMPT_TEMPLATE.format(anchor=it["query"], cand_a=it["distractor"], cand_b=it["analogy"]),
            )

        cond1 = _score_prompt_pair_fn(
            triples, _mk_cond1, "cond1_raw0", add_special=True, force_bos=True, capture_key="cond1"
        )

        # Item 44c blanked-query control for Condition 1 (anchor="" with identical Option A / Option B)
        if save_rung1_states_dir is not None:
            def _mk_cond1_blank(it):
                return (
                    R2_PROMPT_TEMPLATE.format(anchor="", cand_a=it["analogy"], cand_b=it["distractor"]),
                    R2_PROMPT_TEMPLATE.format(anchor="", cand_a=it["distractor"], cand_b=it["analogy"]),
                )
            _ = _score_prompt_pair_fn(
                triples, _mk_cond1_blank, "cond1_blanked_q", add_special=True, force_bos=True, capture_key="cond1_blanked_query"
            )

        # Condition 1b: zero-shot chat template (Item 30 BOS; Item 44a: capture 4-depth states in same pass)
        cond1b = None
        if has_ct:
            def _fmt_chat(anchor, ca, cb):
                msgs = [
                    {"role": "user", "content": R2_USER_TEMPLATE.format(anchor=anchor, cand_a=ca, cand_b=cb)},
                    {"role": "assistant", "content": "Answer: Option"},
                ]
                kw = {"tokenize": False, "continue_final_message": True}
                if has_think:
                    kw["enable_thinking"] = False
                return hf_tok.apply_chat_template(msgs, **kw)

            def _mk_cond1b(it):
                return (
                    _fmt_chat(it["query"], it["analogy"], it["distractor"]),
                    _fmt_chat(it["query"], it["distractor"], it["analogy"]),
                )

            cond1b = _score_prompt_pair_fn(
                triples, _mk_cond1b, "cond1b_chat0", add_special=False, force_bos=False, capture_key="cond1b"
            )
            # Item 44c blanked-query control for Condition 1b
            if save_rung1_states_dir is not None:
                def _mk_cond1b_blank(it):
                    return (
                        _fmt_chat("", it["analogy"], it["distractor"]),
                        _fmt_chat("", it["distractor"], it["analogy"]),
                    )
                _ = _score_prompt_pair_fn(
                    triples, _mk_cond1b_blank, "cond1b_blanked_q", add_special=False, force_bos=False, capture_key="cond1b_blanked_query"
                )

        # Save Item 44a/44c float16 states strictly outside git (IDs & option orders only; ZERO text!)
        rung1_saved_meta = None
        if save_rung1_states_dir is not None and rung1_state_pack:
            save_rung1_states_dir.mkdir(parents=True, exist_ok=True)
            out_npz = save_rung1_states_dir / f"arn_census_rung1_states_{model_name}.npz"
            rung1_state_pack["ids"] = np.array([str(it["id"]) for it in triples], dtype=object)
            rung1_state_pack["categories"] = np.array([str(it["category"]) for it in triples], dtype=object)
            rung1_state_pack["is_clean"] = np.array([bool(it["is_clean"]) for it in triples], dtype=bool)
            rung1_state_pack["option_orders"] = np.array(["AB_analogy_is_A", "BA_analogy_is_B"], dtype=object)
            rung1_state_pack["meta_json"] = np.array(json.dumps({
                "model_name": model_name,
                "depth_layer_or_visit_map": depth_layer_map,
                "is_inkling_rule_visits": bool(model_name == "inkling2_mini"),
                "n_items": len(triples),
                "dtype": "float16",
                "zero_arn_text_stored": True,
            }))
            tmp_r1 = out_npz.with_suffix(".tmp.npz")
            np.savez(tmp_r1, **rung1_state_pack)
            tmp_r1.replace(out_npz)
            sz_mb = round(out_npz.stat().st_size / 1e6, 2)
            print(f"  [ITEM44A:SAVED] {out_npz.name} ({sz_mb} MB, layers/visits={depth_layer_map})", flush=True)
            rung1_saved_meta = {
                "filename": out_npz.name,
                "size_mb": sz_mb,
                "depth_layer_or_visit_map": depth_layer_map,
                "conditions_captured": sorted({k.split("__")[0] for k in rung1_state_pack if "__" in k and not k.endswith("diff_ab_orders")}),
            }
            rung1_state_pack.clear()
    finally:
        # Restore original layer __call__ before Cond 2 & Cond 3 generation (zero overhead!)
        _restore_hooks()

    # Condition 2: 3 demonstrations, no reasoning on the test item (5 teachers only; raw format -> explicit BOS if defined)
    cond2 = None
    if run_cond2:
        non_ex = [it for it in triples if it["id"] not in ex_id_set]

        def _mk_cond2(it):
            return (
                prefix_3shot + R2_PROMPT_TEMPLATE.format(anchor=it["query"], cand_a=it["analogy"], cand_b=it["distractor"]),
                prefix_3shot + R2_PROMPT_TEMPLATE.format(anchor=it["query"], cand_a=it["distractor"], cand_b=it["analogy"]),
            )

        cond2 = _score_prompt_pair_fn(non_ex, _mk_cond2, "cond2_3demo_noreason", add_special=True, force_bos=True)

    # Condition 3: reason, then answer (Item 8e: greedy <= 160 new tokens stopping at "Answer:", then score Option A vs B)
    cond3 = None
    if run_cond3:
        n3 = len(cond3_items)
        m1 = np.zeros(n3, dtype=np.float64)
        m2 = np.zeros(n3, dtype=np.float64)
        p1 = np.zeros(n3, dtype=np.float64)
        p2 = np.zeros(n3, dtype=np.float64)
        max_len_seen = 0
        n_hit_answer_stop = 0
        gen_lens = []
        c3_first_tok = None
        eos_ids = set()
        if getattr(hf_tok, "eos_token_id", None) is not None:
            if isinstance(hf_tok.eos_token_id, list):
                eos_ids.update(int(x) for x in hf_tok.eos_token_id)
            else:
                eos_ids.add(int(hf_tok.eos_token_id))
        r_fh = None
        if cond3_reasoning_jsonl is not None:
            cond3_reasoning_jsonl.parent.mkdir(parents=True, exist_ok=True)
            r_fh = open(cond3_reasoning_jsonl, "a", encoding="utf-8")
        try:
            for i, it in enumerate(cond3_items):
                p_ab = prefix_3shot + R2_REASONING_TEMPLATE.format(anchor=it["query"], cand_a=it["analogy"], cand_b=it["distractor"])
                p_ba = prefix_3shot + R2_REASONING_TEMPLATE.format(anchor=it["query"], cand_a=it["distractor"], cand_b=it["analogy"])
                for order_idx, ptxt in enumerate((p_ab, p_ba)):
                    ids_pref = _encode_no_trunc(ptxt, add_special=True, force_bos=True)
                    if c3_first_tok is None and ids_pref:
                        c3_first_tok = int(ids_pref[0])
                    cache = make_prompt_cache(model)
                    logits = model(mx.array([ids_pref], dtype=mx.int32), cache=cache)[0, -1]
                    next_tok = int(mx.argmax(logits).item())
                    gen_ids = []
                    stopped_at_ans = False
                    for _step in range(160):
                        if next_tok in eos_ids:
                            break
                        gen_ids.append(next_tok)
                        # Check stop string every 4 tokens (and on newline/colon tokens) for speed
                        if len(gen_ids) % 4 == 0 or _step == 159:
                            dec = hf_tok.decode(gen_ids, skip_special_tokens=True)
                            if "Answer:" in dec:
                                stopped_at_ans = True
                                break
                        logits = model(mx.array([[next_tok]], dtype=mx.int32), cache=cache)[0, -1]
                        next_tok = int(mx.argmax(logits).item())
                    dec_full = hf_tok.decode(gen_ids, skip_special_tokens=True)
                    if "Answer:" in dec_full:
                        stopped_at_ans = True
                        reasoning_clean = dec_full.split("Answer:")[0].rstrip()
                    else:
                        reasoning_clean = dec_full.rstrip()
                    if stopped_at_ans:
                        n_hit_answer_stop += 1
                    gen_lens.append(len(gen_ids))

                    # Score exact "Answer: Option" A vs B after generated reasoning
                    score_txt = ptxt + " " + reasoning_clean.lstrip() + "\nAnswer: Option"
                    ids_sc = _encode_no_trunc(score_txt, add_special=True, force_bos=True)
                    if len(ids_sc) > max_len_seen:
                        max_len_seen = len(ids_sc)
                    s_logits = model(mx.array([ids_sc], dtype=mx.int32))[0, -1].astype(mx.float32)
                    la = s_logits[tok_A]
                    lb = s_logits[tok_B]
                    mx.eval(la, lb)
                    diff_ab = float(la.item()) - float(lb.item())
                    if order_idx == 0:
                        m1[i] = diff_ab
                        p1[i] = 1.0 / (1.0 + np.exp(-np.clip(diff_ab, -40.0, 40.0)))
                    else:
                        m2[i] = -diff_ab
                        p2[i] = 1.0 / (1.0 + np.exp(-np.clip(-diff_ab, -40.0, 40.0)))
                    if r_fh is not None:
                        r_fh.write(json.dumps({
                            "model": model_name,
                            "id": it["id"],
                            "category": it["category"],
                            "order": "AB" if order_idx == 0 else "BA",
                            "n_gen_toks": len(gen_ids),
                            "stopped_at_answer": stopped_at_ans,
                            "diff_ab": round(diff_ab, 5),
                            "reasoning": reasoning_clean,
                        }) + "\n")
                if (i + 1) % 50 == 0 or (i + 1) == n3:
                    avg_m = 0.5 * (m1[: i + 1] + m2[: i + 1])
                    print(
                        f"  [{model_name}:cond3_reason] {i+1}/{n3} | acc={float(np.mean(avg_m > 0)):.4f} "
                        f"margin={float(avg_m.mean()):+.4f} mean_gen={float(np.mean(gen_lens)):.1f} ({time.time()-t0:.1f}s)",
                        flush=True,
                    )
        finally:
            if r_fh is not None:
                r_fh.close()
        margins3 = 0.5 * (m1 + m2)
        cond3 = {
            "ids": [it["id"] for it in cond3_items],
            "margins": margins3.tolist(),
            "hits": (margins3 > 0.0).astype(np.float64).tolist(),
            "ptrue": (0.5 * (p1 + p2)).tolist(),
            "order1_acc": round(float(np.mean(m1 > 0.0)), 5),
            "order2_acc": round(float(np.mean(m2 > 0.0)), 5),
            "max_prompt_tokens": int(max_len_seen),
            "n_truncated": 0,
            "mean_gen_tokens": round(float(np.mean(gen_lens)), 2),
            "frac_stopped_at_answer": round(float(n_hit_answer_stop / max(1, 2 * n3)), 5),
            "first_token_id": c3_first_tok,
            "began_with_bos": bool(bos_id is not None and c3_first_tok == int(bos_id)),
        }

    del model, tok
    mx.clear_cache()
    gc.collect()
    return {
        "model_name": model_name,
        "build_type": MODEL_BUILD_TYPE[model_name],
        "has_chat_template": has_ct,
        "has_thinking_mode": has_think,
        "thinking_disabled_in_cond1b": bool(has_ct and has_think),
        "tokenizer_bos_token_id": int(bos_id) if bos_id is not None else None,
        "tokenizer_bos_token": str(bos_tok_str) if bos_tok_str is not None else None,
        "cond1_first_token_id": cond1["first_token_id"],
        "cond1_began_with_bos": cond1["began_with_bos"],
        "cond1b_first_token_id": cond1b["first_token_id"] if cond1b is not None else None,
        "cond1b_began_with_bos": cond1b["began_with_bos"] if cond1b is not None else None,
        "tok_A": tok_A,
        "tok_B": tok_B,
        "cond1_zero_shot_raw": cond1,
        "cond1b_zero_shot_chat": cond1b,
        "cond2_three_demo_no_reasoning_on_test": cond2,
        "cond3_reason_then_answer": cond3,
        "item44a_rung1_states_meta": rung1_saved_meta,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arn-csv", type=Path, required=True)
    ap.add_argument("--examples-json", type=Path, required=True)
    ap.add_argument("--checkpoint-json", type=Path, required=True, help="Outside-git partial checkpoint per model (zero text)")
    ap.add_argument("--cond3-reasoning-jsonl", type=Path, required=True, help="Outside-git JSONL for Condition 3 generated reasoning")
    ap.add_argument(
        "--save-rung1-states-dir",
        type=Path,
        default=None,
        help="Outside-git directory for Item 44a/44c float16 final-position states (Cond 1, 1b, & blanked-query control; zero text)",
    )
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "exploratory_arn_skill_census_report.json")
    args = ap.parse_args()

    t0 = time.time()
    import extract_world_myth_5fam_mlx as e264  # noqa: E402

    model_paths = {k: e264.MODEL_SPECS[k] for k in TEACHERS_5 + BLINDS_2}
    model_paths["student_qwen06b"] = "Qwen/Qwen3-0.6B"

    prefix_3shot, ex_id_set, ex_meta = _build_3shot_prefix(args.examples_json)
    triples, arn_meta = load_arn_csv(args.arn_csv)
    audit = json.loads((JPL_V4 / "exploratory_test_r1_rep_arn_leak_audit.json").read_text())
    dropped_ids = {str(r["id"]) for r in audit["dropped_triples"]}
    for it in triples:
        it["is_clean"] = it["id"] not in dropped_ids
    assert all(eid in dropped_ids for eid in ex_id_set)

    cond3_items, _cond3_by_cat, cond3_meta = _select_cond3_subsample(triples, ex_id_set)
    cond3_id_set = {it["id"] for it in cond3_items}

    ckpt = json.loads(args.checkpoint_json.read_text()) if args.checkpoint_json.exists() else {}
    for mname in ALL_8:
        need2 = mname in TEACHERS_5
        need3 = mname in COND3_MODELS
        rec = ckpt.get(mname, {})
        need_r1 = args.save_rung1_states_dir is not None
        have_r1 = (not need_r1) or ((args.save_rung1_states_dir / f"arn_census_rung1_states_{mname}.npz").exists() and rec.get("item44a_rung1_states_meta") is not None)
        have = (
            ("cond1_zero_shot_raw" in rec)
            and ("cond1b_zero_shot_chat" in rec)
            and ((not need2) or (rec.get("cond2_three_demo_no_reasoning_on_test") is not None))
            and ((not need3) or (rec.get("cond3_reason_then_answer") is not None))
            and have_r1
        )
        if not have:
            ckpt[mname] = _eval_model_mlx(
                mname, model_paths[mname], triples, prefix_3shot, ex_id_set, cond3_items,
                run_cond2=need2, run_cond3=need3, cond3_reasoning_jsonl=args.cond3_reasoning_jsonl,
                save_rung1_states_dir=args.save_rung1_states_dir,
            )
            args.checkpoint_json.parent.mkdir(parents=True, exist_ok=True)
            tmp_c = args.checkpoint_json.with_suffix(".tmp.json")
            tmp_c.write_text(json.dumps(ckpt))
            tmp_c.replace(args.checkpoint_json)

    def _to_map(rec):
        if rec is None:
            return None
        return {tid: (m, h, p) for tid, m, h, p in zip(rec["ids"], rec["margins"], rec["hits"], rec["ptrue"])}

    c1_maps = {m: _to_map(ckpt[m]["cond1_zero_shot_raw"]) for m in ALL_8}
    c1b_maps = {m: _to_map(ckpt[m]["cond1b_zero_shot_chat"]) for m in ALL_8}
    c2_maps = {m: _to_map(ckpt[m]["cond2_three_demo_no_reasoning_on_test"]) for m in TEACHERS_5}
    c3_maps = {m: _to_map(ckpt[m]["cond3_reason_then_answer"]) for m in COND3_MODELS}

    model_info_table = {
        m: {
            "build_type": ckpt[m]["build_type"],
            "has_chat_template": ckpt[m]["has_chat_template"],
            "has_thinking_mode": ckpt[m]["has_thinking_mode"],
            "thinking_disabled_in_cond1b": ckpt[m]["thinking_disabled_in_cond1b"],
            "tokenizer_bos_token_id": ckpt[m].get("tokenizer_bos_token_id"),
            "tokenizer_bos_token": ckpt[m].get("tokenizer_bos_token"),
            "first_token_id_by_cond": {
                "cond1_raw": ckpt[m]["cond1_zero_shot_raw"].get("first_token_id"),
                "cond1b_chat": ckpt[m]["cond1b_zero_shot_chat"].get("first_token_id") if ckpt[m]["cond1b_zero_shot_chat"] else None,
                "cond2_3demo": ckpt[m]["cond2_three_demo_no_reasoning_on_test"].get("first_token_id") if ckpt[m]["cond2_three_demo_no_reasoning_on_test"] else None,
                "cond3_reason": ckpt[m]["cond3_reason_then_answer"].get("first_token_id") if ckpt[m]["cond3_reason_then_answer"] else None,
            },
            "began_with_bos_by_cond": {
                "cond1_raw": ckpt[m]["cond1_zero_shot_raw"].get("began_with_bos"),
                "cond1b_chat": ckpt[m]["cond1b_zero_shot_chat"].get("began_with_bos") if ckpt[m]["cond1b_zero_shot_chat"] else None,
                "cond2_3demo": ckpt[m]["cond2_three_demo_no_reasoning_on_test"].get("began_with_bos") if ckpt[m]["cond2_three_demo_no_reasoning_on_test"] else None,
                "cond3_reason": ckpt[m]["cond3_reason_then_answer"].get("began_with_bos") if ckpt[m]["cond3_reason_then_answer"] else None,
            },
            "max_prompt_tokens": {
                "cond1_raw": ckpt[m]["cond1_zero_shot_raw"]["max_prompt_tokens"],
                "cond1b_chat": ckpt[m]["cond1b_zero_shot_chat"]["max_prompt_tokens"] if ckpt[m]["cond1b_zero_shot_chat"] else None,
                "cond2_3demo": ckpt[m]["cond2_three_demo_no_reasoning_on_test"]["max_prompt_tokens"] if ckpt[m]["cond2_three_demo_no_reasoning_on_test"] else None,
                "cond3_reason": ckpt[m]["cond3_reason_then_answer"]["max_prompt_tokens"] if ckpt[m]["cond3_reason_then_answer"] else None,
            },
            "n_truncated": {
                "cond1_raw": ckpt[m]["cond1_zero_shot_raw"]["n_truncated"],
                "cond1b_chat": ckpt[m]["cond1b_zero_shot_chat"]["n_truncated"] if ckpt[m]["cond1b_zero_shot_chat"] else None,
                "cond2_3demo": ckpt[m]["cond2_three_demo_no_reasoning_on_test"]["n_truncated"] if ckpt[m]["cond2_three_demo_no_reasoning_on_test"] else None,
                "cond3_reason": ckpt[m]["cond3_reason_then_answer"]["n_truncated"] if ckpt[m]["cond3_reason_then_answer"] else None,
            },
            "item44a_rung1_states_meta": ckpt[m].get("item44a_rung1_states_meta"),
        }
        for m in ALL_8
    }

    def _score_format_on_ids(maps_by_m: dict, ids_c: list, stu_map: dict, tag: str, models_list: tuple):
        stu_m = np.array([stu_map[tid][0] for tid in ids_c], dtype=np.float64)
        stu_h = np.array([stu_map[tid][1] for tid in ids_c], dtype=np.float64)
        out = {}
        for m in models_list:
            if maps_by_m.get(m) is None:
                out[m] = "n/a"
                continue
            mm = np.array([maps_by_m[m][tid][0] for tid in ids_c], dtype=np.float64)
            mh = np.array([maps_by_m[m][tid][1] for tid in ids_c], dtype=np.float64)
            mp = np.array([maps_by_m[m][tid][2] for tid in ids_c], dtype=np.float64)
            out[m] = {
                "accuracy": _boot_mean(mh, _det_seed(f"{tag}|{m}|acc")),
                "logp_margin": _boot_mean(mm, _det_seed(f"{tag}|{m}|mrg")),
                "ptrue": _boot_mean(mp, _det_seed(f"{tag}|{m}|pt")),
                "minus_student_same_format_acc": _boot_paired_diff(mh, stu_h, _det_seed(f"{tag}|{m}|dacc")) if m != "student_qwen06b" else None,
                "minus_student_same_format_margin": _boot_paired_diff(mm, stu_m, _det_seed(f"{tag}|{m}|dmrg")) if m != "student_qwen06b" else None,
            }
        return out

    # Full dataset strata (`all_excl_3ex`, `clean`, `all_1095_cond1_1b_only`)
    strata_defs = {
        "all_excl_3ex": lambda it: it["id"] not in ex_id_set,
        "clean": lambda it: bool(it["is_clean"]),
        "all_1095_cond1_1b_only": lambda it: True,
    }
    by_stratum = {}
    for st_name, pred in strata_defs.items():
        st_out = {}
        for cat in PARTITIONS:
            ids_c = [it["id"] for it in triples if it["category"] == cat and pred(it)]
            c1_sc = _score_format_on_ids(c1_maps, ids_c, c1_maps["student_qwen06b"], f"c1|{st_name}|{cat}", ALL_8)
            c1b_sc = _score_format_on_ids(c1b_maps, ids_c, c1b_maps["student_qwen06b"], f"c1b|{st_name}|{cat}", ALL_8)
            c2_sc = (
                _score_format_on_ids(c2_maps, ids_c, c1_maps["student_qwen06b"], f"c2|{st_name}|{cat}", TEACHERS_5)
                if st_name != "all_1095_cond1_1b_only"
                else None
            )
            st_out[cat] = {
                "n_items": len(ids_c),
                "cond1_zero_shot_raw": c1_sc,
                "cond1b_zero_shot_chat": c1b_sc,
                "cond2_three_demo_no_reasoning_on_test": c2_sc,
            }
        by_stratum[st_name] = st_out

    # Side-by-side Conditions 1, 1b, 2, 3 on the exact locked 400-triple Condition 3 subsample (Item 8e)
    cond3_side_by_side = {}
    for cat in PARTITIONS:
        ids_c = [it["id"] for it in triples if it["category"] == cat and it["id"] in cond3_id_set]
        cond3_side_by_side[cat] = {
            "n_items": len(ids_c),
            "cond1_zero_shot_raw": _score_format_on_ids(c1_maps, ids_c, c1_maps["student_qwen06b"], f"s3c1|{cat}", COND3_MODELS),
            "cond1b_zero_shot_chat": _score_format_on_ids(c1b_maps, ids_c, c1b_maps["student_qwen06b"], f"s3c1b|{cat}", COND3_MODELS),
            "cond2_three_demo_no_reasoning_on_test": _score_format_on_ids(c2_maps, ids_c, c1_maps["student_qwen06b"], f"s3c2|{cat}", ("llama31_8b", "mistral7b")),
            "cond3_reason_then_answer": _score_format_on_ids(c3_maps, ids_c, c3_maps["student_qwen06b"], f"s3c3|{cat}", COND3_MODELS),
            "cond3_gen_meta": {
                m: {
                    "mean_gen_tokens": ckpt[m]["cond3_reason_then_answer"]["mean_gen_tokens"],
                    "frac_stopped_at_answer": ckpt[m]["cond3_reason_then_answer"]["frac_stopped_at_answer"],
                }
                for m in COND3_MODELS
            },
        }

    # Item 8c pre-stated instrument check on near_vs_far (all_excl_3ex, n=294)
    nvf_cell = by_stratum["all_excl_3ex"]["near_vs_far"]
    fmt_checks = {}
    for fkey in ("cond1_zero_shot_raw", "cond1b_zero_shot_chat"):
        accs = {t: nvf_cell[fkey][t]["accuracy"]["mean"] for t in TEXT_CLUSTER_3}
        valid = bool(any(v >= 0.75 for v in accs.values()))
        fmt_checks[fkey] = {
            "text_cluster_near_vs_far_acc": accs,
            "text_cluster_near_vs_far_mean": round(float(np.mean(list(accs.values()))), 5),
            "valid_ge_075": valid,
        }
    valid_fmts = [fk for fk, info in fmt_checks.items() if info["valid_ge_075"]]
    if not valid_fmts:
        chosen_fmt = None
        inst_verdict = "forced-choice format does not elicit the skill"
        b2_eval = {"evaluated": False, "reason": inst_verdict}
    else:
        chosen_fmt = max(valid_fmts, key=lambda fk: fmt_checks[fk]["text_cluster_near_vs_far_mean"])
        inst_verdict = f"VALID_FORMAT_SELECTED:{chosen_fmt}"
        b2_eval = {"evaluated": True, "selected_format": chosen_fmt, "by_stratum": {}}
        for st_name in ("all_excl_3ex", "clean"):
            b2_eval["by_stratum"][st_name] = {}
            for cat in PARTITIONS:
                fcell = by_stratum[st_name][cat][chosen_fmt]
                gaps = {t: fcell[t]["minus_student_same_format_acc"]["diff"] for t in TEXT_CLUSTER_3}
                b2_eval["by_stratum"][st_name][cat] = {
                    "text_cluster_minus_student_acc": gaps,
                    "any_text_cluster_ge_20pp": bool(any(v >= 0.20 for v in gaps.values())),
                }

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "test": "PART_B_ARN_TEACHER_SKILL_CENSUS_MLX_V2",
        "zero_arn_text_stored": True,
        "item44a_rung1_states_captured": bool(args.save_rung1_states_dir is not None),
        "arn_meta": arn_meta,
        "model_info_and_truncation": model_info_table,
        "three_shot_examples_meta": ex_meta,
        "cond3_subsample_meta": cond3_meta,
        "r2_prompt_template": R2_PROMPT_TEMPLATE,
        "instrument_check_8c_near_vs_far": {
            "rule": "Format valid iff >= 1 text-cluster teacher reaches acc >= 0.75 on near_vs_far (all_excl_3ex); choose higher text-cluster mean on near_vs_far only.",
            "by_format": fmt_checks,
            "verdict": inst_verdict,
            "selected_format_for_B2": chosen_fmt,
        },
        "pre_stated_question_B2": (
            "In the selected valid format, in which ARN partitions does at least one text-cluster teacher "
            "(llama31_8b, mistral7b, qwen38_27b) exceed the base student by >= 20 points (+0.20 accuracy)?"
        ),
        "pre_stated_answer_B2": b2_eval,
        "by_stratum": by_stratum,
        "cond3_400_subsample_side_by_side": cond3_side_by_side,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2))
    print(f"[ARN-CENSUS DONE] instrument_check={inst_verdict} | saved -> {args.out_json} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
