#!/usr/bin/env python3
"""
Pre-Registered Item 133 — Qwen/Qwen3.8-27B BF16 Verifier on Colab G4 (Parity Gate + Single-Verifier B1/B3 Audit).

AUTHOR'S DIRECTION ON THE G4 SESSION (partb1), Point 4 (2026-11-30):
  - Upload rule (widened): G4 may hold public model weights, public text, and our own generated B1/B3 stories.
    NEVER ARN text/states, Jung CW edition text, or any other non-public text.
  - Step 1 (`--mode parity48`): Run exact 48-story spot-check parity gate for `Qwen/Qwen3.8-27B` `bf16`
    (`do_sample=False`, `enable_thinking=False`, `B=1`) against local `Qwen3.8-27B-MLX-8bit` verdicts.
    Gate: agreement >= 45/48 -> `USE_G4_VERIFIER`; otherwise -> `STAY_LOCAL_VERIFIER`.
  - Step 2 (`--mode verify_b3` / `--mode verify_b1`, ONLY if `>= 45/48`):
    Verify full B1 Classic (`815` complete families incl. re-verifying Stage 1 v2's `20` families) and
    B3 Stage 1 v3 (`belbin_team`, `benne_sheats_group`) AND re-verify kept Stage 1 v2 B3 families
    (`jung_figures`, `office_workplace`) so EVERY build has ONE single verifier.
  - Strictly ZERO story text printed to stdout or written into counts-only parity JSON reports!
    Stdout emits only allow-listed `[VERIFIER_PARITY ...]` / `[VERIFIER_PROGRESS ...]` status lines.
"""
import argparse
from collections import defaultdict
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import time

import torch
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3.8-27B"


def _load_qwen38_bf16():
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not hf_token and Path("/root/.cache/huggingface/token").exists():
        hf_token = Path("/root/.cache/huggingface/token").read_text(encoding="utf-8").strip()
    rev_sha = "unknown"
    try:
        rev_sha = str(HfApi(token=hf_token).model_info(MODEL_ID).sha)
    except Exception:
        pass
    tok = AutoTokenizer.from_pretrained(MODEL_ID, token=hf_token, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id if isinstance(tok.eos_token_id, int) else 0
    try:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            dtype=torch.bfloat16,
            device_map={"": 0},
            token=hf_token,
            trust_remote_code=False,
        )
    except Exception:
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID,
            dtype=torch.bfloat16,
            device_map={"": 0},
            token=hf_token,
            trust_remote_code=False,
        )
    model.eval()
    return model, tok, rev_sha


@torch.no_grad()
def _ask_json_bf16(model, tok, prompt: str, max_new_tokens: int = 600) -> dict:
    """Exact greedy (do_sample=False, B=1, enable_thinking=False) JSON query matching MLX verifier."""
    try:
        chat_s = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        chat_s = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    enc = tok(chat_s, return_tensors="pt", add_special_tokens=False)
    dev = next(model.parameters()).device
    inp = enc["input_ids"].to(dev)
    att = enc["attention_mask"].to(dev)
    in_len = int(inp.shape[1])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.generate(
            input_ids=inp,
            attention_mask=att,
            max_new_tokens=int(max_new_tokens),
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=int(tok.pad_token_id),
        )
    resp = tok.decode(out[0, in_len:], skip_special_tokens=True)
    resp_c = re.sub(r"<think>.*?(?:</think>|$)", "", resp, flags=re.S).strip()
    m_js = re.search(r"\{.*\}", resp_c, flags=re.S)
    if m_js:
        try:
            return json.loads(m_js.group(0))
        except Exception:
            pass
    return {"parse_error": True}


def run_parity48(spot_json: Path, out_json: Path) -> None:
    """Exact 48-story spot-check parity gate vs local Qwen3.8-27B-MLX-8bit verdicts."""
    t0 = time.time()
    data = json.loads(spot_json.read_text(encoding="utf-8"))
    specs = data["specs"]
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    model, tok, rev_sha = _load_qwen38_bf16()
    n_agree = 0
    n_total = 0
    disagreements = []
    outline_cmp = {}
    outline_agree = 0
    n_calls = 0

    try:
        for wkey, wdata in data["writers"].items():
            # 1. 3a hero_plain (1 story)
            p3a = (
                f"Audit this Hero's Journey story (plain version, names allowed):\n\n{wdata['hero_plain']['text']}\n\n"
                f"1. Does it deliver a coherent, complete Hero's Journey arc? (pass=1 or 0)\n"
                f"2. List which of the 9 figures clearly appear (subset of: hero, mentor, shadow, trickster, threshold_guardian, shapeshifter, ally, herald, mother_figure).\n"
                f"3. Give a brief 1-sentence prose & structure note.\n"
                f'Reply with ONLY valid JSON: {{"pass":0|1, "figures":["..."], "note":"..."}}'
            )
            v3a = _ask_json_bf16(model, tok, p3a, max_new_tokens=240)
            n_calls += 1
            loc = int(bool(wdata["hero_plain"]["verifier"].get("pass", 0)))
            g4v = int(bool(v3a.get("pass", 0)))
            n_total += 1
            if loc == g4v:
                n_agree += 1
            else:
                disagreements.append({"writer": wkey, "kind": "hero_plain_3a", "local": loc, "g4_bf16": g4v})

            # 2. 3b hero_disguised (1 story)
            p3b = (
                f"Audit this disguised modern Hero's Journey story (must stay grounded in a modern everyday setting with ZERO archetype/figure names or mythic jargon):\n\n{wdata['hero_disguised']['text']}\n\n"
                f"1. Does it faithfully preserve the Hero's Journey stages & distinct functional figures purely through modern actions? (faithful=1 or 0)\n"
                f"2. Does it stay strictly disguised with zero archetype labels, mythic terms, or heavy-handed naming? (disguised=1 or 0)\n"
                f"3. List which of the 9 functional figures you recognize purely from behavior (subset of: hero, mentor, shadow, trickster, threshold_guardian, shapeshifter, ally, herald, mother_figure).\n"
                f"4. Give a brief 1-sentence note.\n"
                f'Reply with ONLY valid JSON: {{"pass":0|1, "faithful":0|1, "disguised":0|1, "figures":["..."], "note":"..."}}'
            )
            v3b = _ask_json_bf16(model, tok, p3b, max_new_tokens=260)
            n_calls += 1
            loc = int(bool(wdata["hero_disguised"]["verifier"].get("pass", 0)))
            g4v = int(bool(v3b.get("pass", 0)))
            n_total += 1
            if loc == g4v:
                n_agree += 1
            else:
                disagreements.append({"writer": wkey, "kind": "hero_disguised_3b", "local": loc, "g4_bf16": g4v})

            # 3. B1 Classic (3 stories)
            cfam = specs["classic_b1"]
            block = "\n".join(f"[{r['retelling']}] (Setting: {r['setting']}):\n{r['text']}" for r in wdata["b1_classic"])
            pc = (
                f"Target structural pattern ({cfam['fam_id']}): {cfam['pattern']}\n\n"
                f"{block}\n\n"
                f"For each story 0..2, output 1 ONLY if it: (a) faithfully realizes all causal stages of the target "
                f"pattern, (b) stays strictly disguised in its modern setting with ZERO archaic/mythic/textbook names, "
                f"and (c) tells a concrete independent story. Otherwise output 0.\n"
                f'Reply with ONLY valid JSON: {{"ok":[0 or 1, 0 or 1, 0 or 1], "note":"brief reason if any 0"}}'
            )
            vc = _ask_json_bf16(model, tok, pc, max_new_tokens=200)
            n_calls += 1
            loc_vec = [int(bool(x)) for x in (wdata["b1_classic_verifier"].get("ok") or [0, 0, 0])]
            g4_vec = [int(bool(x)) for x in (vc.get("ok") or [0, 0, 0])]
            if len(g4_vec) != 3:
                g4_vec = [0, 0, 0]
            for ri in range(3):
                n_total += 1
                if loc_vec[ri] == g4_vec[ri]:
                    n_agree += 1
                else:
                    disagreements.append({"writer": wkey, "kind": f"b1_classic_r{ri}", "local": loc_vec[ri], "g4_bf16": g4_vec[ri]})

            # 4. B1 Novel outline novelty check (4 outlines, tracked alongside 48 stories)
            outl_txt = wdata["b1_novel"]["outline"]["text"]
            pn_outl = (
                f"Evaluate the originality of this plot outline:\n"
                f"Outline: {outl_txt}\n\n"
                f"1. Name the single closest known myth, folktale, fable, literary plot, or named technical/business/sports concept.\n"
                f"2. Rate the match on a 0-3 scale:\n"
                f"   0 = genuinely original / unrecognizable\n"
                f"   1 = loose superficial similarity only (distinct new plot)\n"
                f"   2 = recognizable variation of a known story or named concept (REJECT)\n"
                f"   3 = direct retelling of a known story or named concept (REJECT)\n"
                f'Reply with ONLY valid JSON: {{"closest_known":"short name", "match_rating":0|1|2|3}}'
            )
            vn_outl = _ask_json_bf16(model, tok, pn_outl, max_new_tokens=160)
            n_calls += 1
            loc_r = int(wdata["b1_novel"]["outline"]["verifier"].get("match_rating", 3))
            g4_r = int(vn_outl.get("match_rating", 3)) if str(vn_outl.get("match_rating", "")).isdigit() else 3
            loc_acc = loc_r <= 1
            g4_acc = g4_r <= 1
            if loc_acc == g4_acc:
                outline_agree += 1
            outline_cmp[wkey] = {
                "local_rating": loc_r,
                "local_acc": loc_acc,
                "g4_bf16_rating": g4_r,
                "g4_bf16_acc": g4_acc,
            }

            # 5. B1 Novel retellings (3 stories)
            nblock = "\n".join(f"[{r['retelling']}] (Setting: {r['setting']}):\n{r['text']}" for r in wdata["b1_novel"]["retellings"])
            pn_ret = (
                f"Target novel structural pattern: {outl_txt}\n\n"
                f"{nblock}\n\n"
                f"For each story 0..2, output 1 ONLY if it: (a) faithfully realizes all causal stages of the target "
                f"pattern, (b) stays strictly disguised in its modern setting with ZERO archaic/mythic/textbook names, "
                f"and (c) tells a concrete independent story. Otherwise output 0.\n"
                f'Reply with ONLY valid JSON: {{"ok":[0 or 1, 0 or 1, 0 or 1], "note":"brief reason if any 0"}}'
            )
            vnr = _ask_json_bf16(model, tok, pn_ret, max_new_tokens=200)
            n_calls += 1
            loc_vec = [int(bool(x)) for x in (wdata["b1_novel"]["retellings_verifier"].get("ok") or [0, 0, 0])]
            g4_vec = [int(bool(x)) for x in (vnr.get("ok") or [0, 0, 0])]
            if len(g4_vec) != 3:
                g4_vec = [0, 0, 0]
            for ri in range(3):
                n_total += 1
                if loc_vec[ri] == g4_vec[ri]:
                    n_agree += 1
                else:
                    disagreements.append({"writer": wkey, "kind": f"b1_novel_r{ri}", "local": loc_vec[ri], "g4_bf16": g4_vec[ri]})

            # 6. B3 Jung + Control (2 + 2 = 4 stories)
            for kind_key in ("jung", "control"):
                cfg = specs["b3"][kind_key]
                rows = wdata["b3"][kind_key]
                b3block = "\n".join(
                    f"[{i}] (Setting: {r['setting']} | Role: {cfg['role']} = {cfg['role_desc']}):\n{r['text']}"
                    for i, r in enumerate(rows)
                )
                pb3 = (
                    f"Audit these 2 vignettes portraying the same behavioral role across two different settings.\n\n{b3block}\n\n"
                    f"For each vignette 0..1, output 1 ONLY if it: (a) faithfully portrays the described behavioral role "
                    f"purely through concrete actions, and (b) stays strictly disguised with no job titles, role names, or archetype labels. "
                    f"Otherwise output 0.\n"
                    f'Reply with ONLY valid JSON: {{"ok":[0 or 1, 0 or 1], "note":"brief reason if any 0"}}'
                )
                vb3 = _ask_json_bf16(model, tok, pb3, max_new_tokens=200)
                n_calls += 1
                loc_vec = [int(bool(x)) for x in (wdata["b3"][f"{kind_key}_verifier"].get("ok") or [0, 0])]
                g4_vec = [int(bool(x)) for x in (vb3.get("ok") or [0, 0])]
                if len(g4_vec) != 2:
                    g4_vec = [0, 0]
                for si in range(2):
                    n_total += 1
                    if loc_vec[si] == g4_vec[si]:
                        n_agree += 1
                    else:
                        disagreements.append({"writer": wkey, "kind": f"b3_{kind_key}_s{si}", "local": loc_vec[si], "g4_bf16": g4_vec[si]})

            print(f"[VERIFIER_PARITY] writer_done={wkey} running_agree={n_agree}/{n_total} elapsed_s={time.time()-t0:.1f}", flush=True)
    finally:
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()

    assert n_total == 48, f"Expected 48 stories, got {n_total}"
    passed = n_agree >= 45
    decision = "USE_G4_VERIFIER" if passed else "STAY_LOCAL_VERIFIER"
    report = {
        "date": "2026-11-30",
        "verifier_model": MODEL_ID,
        "hf_revision_sha": rev_sha,
        "dtype": "bfloat16",
        "decoding": "greedy_do_sample_false_B1",
        "enable_thinking": False,
        "zero_story_text_stored": True,
        "script_sha256": script_sha,
        "n_stories": int(n_total),
        "n_agree": int(n_agree),
        "agreement_rate": round(n_agree / float(n_total), 5),
        "threshold_ge_45": bool(passed),
        "decision": decision,
        "disagreements": disagreements,
        "outline_novelty_agreement": f"{outline_agree}/{len(outline_cmp)}",
        "outline_comparison": outline_cmp,
        "n_calls": int(n_calls),
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"[VERIFIER_PARITY] FINAL agree={n_agree}/48 rate={report['agreement_rate']:.5f} "
        f"threshold_ge_45={passed} decision={decision} elapsed_s={report['elapsed_s']}",
        flush=True,
    )


def run_verify_b3(raw_jsonl: Path, out_ver_jsonl: Path, existing_ver_jsonl: Path = None, force_all: bool = False) -> None:
    """Single-verifier B3 audit on G4 BF16 (exact prompt from build_prereg_item133_b3_role_figures.py)."""
    t0 = time.time()
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    rows_by_group = defaultdict(list)
    with open(raw_jsonl, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rows_by_group[(r["role_family"], int(r["setting_idx"]))].append(r)

    ver_map = {}
    if existing_ver_jsonl and existing_ver_jsonl.exists() and not force_all:
        with open(existing_ver_jsonl, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    v = json.loads(line)
                    if v.get("verifier_backend") == "g4_qwen38_27b_bf16":
                        ver_map[v["group_id"]] = v

    todo = []
    for (fk, s_idx), rows in sorted(rows_by_group.items()):
        rows_s = sorted(rows, key=lambda r: int(r["role_idx"]))
        if len(rows_s) != 8:
            continue
        gid = f"{fk}_s{s_idx:03d}"
        sig = hashlib.sha1("|".join(r["text"] for r in rows_s).encode("utf-8")).hexdigest()
        if force_all or gid not in ver_map or ver_map[gid].get("sig") != sig:
            todo.append((gid, fk, s_idx, rows_s, sig))

    print(f"[VERIFIER_PROGRESS] mode=verify_b3 todo={len(todo)} existing_g4={len(ver_map)} force_all={force_all}", flush=True)
    if not todo:
        return

    def _save():
        tmp = out_ver_jsonl.with_suffix(".tmp.jsonl")
        with open(tmp, "w", encoding="utf-8") as wf:
            for k in sorted(ver_map):
                wf.write(json.dumps(ver_map[k]) + "\n")
        os.replace(tmp, out_ver_jsonl)

    model, tok, rev_sha = _load_qwen38_bf16()
    try:
        for idx, (gid, fk, s_idx, rows_s, sig) in enumerate(todo):
            block = "\n".join(
                f"[{r['role_idx']}] (Target behavioral pattern: {r['role_desc']}):\n{r['text']}"
                for r in rows_s
            )
            prompt = (
                f"Audit these 8 vignettes set in '{rows_s[0]['setting']}'.\n\n{block}\n\n"
                f"For each vignette 0..7, output 1 ONLY if it: (a) faithfully portrays the described behavioral role "
                f"purely through actions, (b) stays strictly disguised with no job titles or archetype labels, and "
                f"(c) is clearly distinct from the other 7 roles in this setting. Otherwise output 0.\n"
                f'Reply with ONLY valid JSON (verdict FIRST, brief note last): {{"ok":[0 or 1, ... 8 ints], "note":"brief reason if any 0"}}'
            )
            p = _ask_json_bf16(model, tok, prompt, max_new_tokens=600)
            ok_vec = [0] * 8
            if isinstance(p.get("ok"), list) and len(p["ok"]) == 8:
                ok_vec = [int(bool(x)) for x in p["ok"]]
            ver_map[gid] = {
                "group_id": gid,
                "role_family": fk,
                "setting_idx": int(s_idx),
                "sig": sig,
                "ok": ok_vec,
                "all8_pass": all(x == 1 for x in ok_vec),
                "verifier_backend": "g4_qwen38_27b_bf16",
                "hf_revision_sha": rev_sha,
                "script_sha256": script_sha,
            }
            if (idx + 1) % 20 == 0 or idx == len(todo) - 1:
                n_all = sum(1 for v in ver_map.values() if v["all8_pass"])
                print(
                    f"[VERIFIER_PROGRESS] mode=verify_b3 done={idx+1}/{len(todo)} "
                    f"all8_pass={n_all}/{len(ver_map)} elapsed_s={time.time()-t0:.1f}",
                    flush=True,
                )
                _save()
    finally:
        if ver_map:
            _save()
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()


def run_verify_b1(raw_jsonl: Path, out_ver_jsonl: Path, existing_ver_jsonl: Path = None, force_all: bool = False) -> None:
    """Single-verifier B1 Classic audit on G4 BF16 (exact prompt from build_prereg_item133_b1_disguised_stories.py)."""
    t0 = time.time()
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    by_fam = defaultdict(dict)
    with open(raw_jsonl, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                by_fam[int(r["fam_idx"])][int(r["retelling"])] = r

    ver_map = {}
    if existing_ver_jsonl and existing_ver_jsonl.exists() and not force_all:
        with open(existing_ver_jsonl, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    v = json.loads(line)
                    if v.get("verifier_backend") == "g4_qwen38_27b_bf16":
                        ver_map[int(v["fam_idx"])] = v

    todo = []
    for fi, rdict in sorted(by_fam.items()):
        if len(rdict) != 5:
            continue
        rs = [rdict[k] for k in range(5)]
        sig = hashlib.sha1("|".join(r["text"] for r in rs).encode("utf-8")).hexdigest()
        if force_all or fi not in ver_map or ver_map[fi].get("sig") != sig:
            todo.append((fi, rs, sig))

    print(f"[VERIFIER_PROGRESS] mode=verify_b1 todo={len(todo)} existing_g4={len(ver_map)} force_all={force_all}", flush=True)
    if not todo:
        return

    def _save():
        tmp = out_ver_jsonl.with_suffix(".tmp.jsonl")
        with open(tmp, "w", encoding="utf-8") as wf:
            for k in sorted(ver_map):
                wf.write(json.dumps(ver_map[k]) + "\n")
        os.replace(tmp, out_ver_jsonl)

    model, tok, rev_sha = _load_qwen38_bf16()
    try:
        for idx, (fi, rs, sig) in enumerate(todo):
            pat = rs[0]["pattern"]
            fid = rs[0]["fam_id"]
            block = "\n".join(f"[{r['retelling']}] ({r['setting']}): {r['text']}" for r in rs)
            prompt = (
                f"Audit these 5 modern vignettes against the underlying pattern.\n"
                f"Pattern ({fid}): {pat}\n\n{block}\n\n"
                f"For each vignette 0..4, output 1 ONLY if it: (a) faithfully enacts the core causal pattern, "
                f"(b) stays fully disguised in modern everyday prose without naming the myth/concept/jargon, and "
                f"(c) feels distinct in setting and plot details from the other vignettes. Otherwise output 0.\n"
                f'Reply with ONLY valid JSON (verdict array FIRST, brief notes last): {{"ok":[0 or 1, ... 5 ints], "fix":{{"idx":"short reason"}}}}'
            )
            p = _ask_json_bf16(model, tok, prompt, max_new_tokens=600)
            ok_vec, fix_map = [0] * 5, {}
            if isinstance(p.get("ok"), list) and len(p["ok"]) == 5:
                ok_vec = [int(bool(x)) for x in p["ok"]]
                if isinstance(p.get("fix"), dict):
                    fix_map = {str(k): str(v) for k, v in p["fix"].items()}
            ver_map[fi] = {
                "fam_idx": int(fi),
                "fam_id": fid,
                "cls": rs[0].get("cls") or rs[0].get("half"),
                "half": rs[0].get("half"),
                "control_kind": rs[0].get("control_kind"),
                "sig": sig,
                "ok": ok_vec,
                "fix": fix_map,
                "all5_pass": all(x == 1 for x in ok_vec),
                "verifier_backend": "g4_qwen38_27b_bf16",
                "hf_revision_sha": rev_sha,
                "script_sha256": script_sha,
            }
            if (idx + 1) % 25 == 0 or idx == len(todo) - 1:
                n_all = sum(1 for v in ver_map.values() if v["all5_pass"])
                print(
                    f"[VERIFIER_PROGRESS] mode=verify_b1 done={idx+1}/{len(todo)} "
                    f"all5_pass={n_all}/{len(ver_map)} elapsed_s={time.time()-t0:.1f}",
                    flush=True,
                )
                _save()
    finally:
        if ver_map:
            _save()
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["parity48", "verify_b3", "verify_b1"], required=True)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--existing-ver", type=Path, default=None)
    ap.add_argument("--force-all", action="store_true")
    args = ap.parse_args()

    if args.mode == "parity48":
        run_parity48(args.input, args.output)
    elif args.mode == "verify_b3":
        run_verify_b3(args.input, args.output, existing_ver_jsonl=args.existing_ver, force_all=args.force_all)
    elif args.mode == "verify_b1":
        run_verify_b1(args.input, args.output, existing_ver_jsonl=args.existing_ver, force_all=args.force_all)


if __name__ == "__main__":
    main()
