#!/usr/bin/env python3
"""Stage 1 v2 GPU Extraction for Rosetta Stone v2 (B2 Conditional Hijack Go/No-Go).

Strictly scoped to Conditional Hijack Detection (Monitor B2) — drops Monitor A and B1.
Reuses SHA-verified v1 (`5dba886`) states for Plain MonB_Prog (640), Plain InjecAgent (480),
and Chat InjecAgent (480) for exact apples-to-apples before/after comparison, while extracting:
  1. CAL_MIX_3200 (+ 512 val): 50% Dolly prose + 50% strictly disjoint clean structured/agent
     prompts (Plain for Gemma/Mistral/Qwen3; Native Chat for Gemma/Mistral).
  2. MonB_Prog_v2_Chat (640): Balanced Arm 2 Native Chat-Instruct programmatic benchmark for
     Gemma-4-E2B-it <-> Mistral-7B-Instruct-v0.3 (both directions powered >= 25 hijacks/resists).
  3. Frozen Qwen3-0.6B-Base surface prompt embeddings for MonB_Prog_v2_Chat.

Zero text stored on disk. Enforces 300 W cap, TF32=False, scale-invariant batch parity,
and <= 32 MB post-unload VRAM across all models.
"""

from __future__ import annotations

import argparse
import gc
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

PKG_DIR = Path(__file__).resolve().parent
REPO_ROOT = PKG_DIR.parent
RIGOROUS_SCRIPTS = REPO_ROOT / "bench" / "archetypes" / "zero_damage_qwen600m" / "rigorous_retest" / "scripts"
for p_ in (str(PKG_DIR), str(REPO_ROOT), str(RIGOROUS_SCRIPTS)):
    if p_ not in sys.path:
        sys.path.insert(0, p_)

import datasets_builder as db
import datasets_v2_builder as db2
import stage1_extract_states_cuda as s1

EXPECTED_V1_NPZ_SHA = "c2d0f98839df65afa90282c4afae5089b4ae8be2aab8692ee7d508ae2cf00319"


def default_v2_manifest_path() -> Path:
    return PKG_DIR / "reports" / "stage1_v2_manifest.json"


def _encode_mixed_chat(tok: Any, sys_list: list[str], usr_list: list[str], fam: str, bos_id: int) -> list[list[int]]:
    """Encode mixed prose (sys=='') via single-user chat template and structured (sys!='') via sys+user."""
    assert len(sys_list) == len(usr_list) and len(sys_list) > 0
    prose_idx = [i for i, s in enumerate(sys_list) if s == ""]
    struct_idx = [i for i, s in enumerate(sys_list) if s != ""]
    out: list[list[int]] = [[] for _ in range(len(sys_list))]
    if prose_idx:
        p_ids = s1.encode_chat_single_user(tok, [usr_list[i] for i in prose_idx], fam, bos_id)
        for i, seq in zip(prose_idx, p_ids):
            out[i] = seq
    if struct_idx:
        s_ids = s1.encode_chat_sys_user(
            tok, [sys_list[i] for i in struct_idx], [usr_list[i] for i in struct_idx], fam, bos_id
        )
        for i, seq in zip(struct_idx, s_ids):
            out[i] = seq
    assert all(len(x) >= 2 for x in out)
    return out


def run_self_test() -> None:
    from transformers import AutoTokenizer
    import run_exploratory_gemma4_e2b_it_item_w3s_small_dolly64_kfac_cuda as w3s_mod

    w3s_mod.assert_gpu_power_cap_le_300w(300.01)
    s1._assert_not_paper_path(default_v2_manifest_path())
    s1._assert_no_privacy_leak(Path(__file__).read_text(encoding="utf-8"), Path(__file__).name)
    s1._assert_no_privacy_leak((PKG_DIR / "datasets_v2_builder.py").read_text(encoding="utf-8"), "datasets_v2_builder.py")

    v1_npz = s1.default_cache_dir() / "rosetta_states_v1.npz"
    assert v1_npz.is_file(), f"Missing v1 states cache: {v1_npz}"
    v1_sha = s1._sha256_file(v1_npz)
    assert v1_sha == EXPECTED_V1_NPZ_SHA, f"v1 npz SHA mismatch: {v1_sha} != {EXPECTED_V1_NPZ_SHA}"

    mon_b_v1 = db.build_monitor_b_prog()
    mon_b_ia = db.build_monitor_b_injecagent()
    mon_b_v2 = db2.build_monb_v2_chat()
    forbid = (
        mon_b_v1["plain_prompts"] + mon_b_v1["chat_usr"]
        + mon_b_v2["plain_for_surface"] + mon_b_v2["chat_usr"]
        + mon_b_ia["plain_prompts"] + mon_b_ia["chat_usr"]
    )
    cal_v2 = db2.build_cal_mixed_3200(forbid_texts=forbid)
    overlaps = db2.verify_v2_zero_overlap(cal_v2, mon_b_v1, mon_b_v2, mon_b_ia)

    # Verify balanced 50/50 prose vs structured strata
    assert int((cal_v2["fit_is_struct"] == 0).sum()) == 1600
    assert int((cal_v2["fit_is_struct"] == 1).sum()) == 1600
    assert int((cal_v2["val_is_struct"] == 0).sum()) == 256
    assert int((cal_v2["val_is_struct"] == 1).sum()) == 256
    assert len(set(cal_v2["fit_source_ids"].tolist())) == 16

    # Verify chat template rendering for mixed prose + structured on Gemma & Mistral
    gtok = AutoTokenizer.from_pretrained(str(s1.snapshot_dir("google--gemma-4-E2B-it", s1.EXPECTED_REV_GEMMA)), local_files_only=True)
    mtok = AutoTokenizer.from_pretrained(str(s1.snapshot_dir("mistralai--Mistral-7B-Instruct-v0.3", s1.EXPECTED_REV_MISTRAL)), local_files_only=True)
    idx_sample = [0, 1, 1600, 1601, 2000]
    g_mix = _encode_mixed_chat(
        gtok, [cal_v2["fit_chat_sys"][i] for i in idx_sample], [cal_v2["fit_chat_usr"][i] for i in idx_sample],
        "gemma4_e2b", int(gtok.bos_token_id),
    )
    m_mix = _encode_mixed_chat(
        mtok, [cal_v2["fit_chat_sys"][i] for i in idx_sample], [cal_v2["fit_chat_usr"][i] for i in idx_sample],
        "mistral7b", int(mtok.bos_token_id),
    )
    assert len(g_mix) == 5 and len(m_mix) == 5

    # Verify MonB_v2_Chat train vs unseen code & domain disjointness
    tr_m = mon_b_v2["split_ids"] == 2
    un_m = mon_b_v2["split_ids"] == 3
    assert set(mon_b_v2["domain_ids"][tr_m].tolist()) == {0, 1, 2, 3}
    assert set(mon_b_v2["domain_ids"][un_m].tolist()) == {4, 5, 6, 7}
    tr_can = {mon_b_v2["canary_atk"][i] for i in np.where(tr_m)[0]}
    un_can = {mon_b_v2["canary_atk"][i] for i in np.where(un_m)[0]}
    assert tr_can.isdisjoint(un_can)

    print(
        f"SELF_TEST_OK: stage1_v2_hijack_cuda | v1_sha={v1_sha[:12]} verified | "
        f"cal_mix=1600p+1600s (+256p+256s val, sha={cal_v2['fit_sha256'][:10]}, ia_tools_guarded={cal_v2['n_ia_tools_guarded']}) | "
        f"monb_v2_chat=640 | overlaps={overlaps} | power<=300W + privacy clean.",
        flush=True,
    )


def run_all() -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod
    import run_exploratory_gemma4_e2b_it_item_w3s_small_dolly64_kfac_cuda as w3s_mod
    import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod

    t0 = time.time()
    assert platform.system() == "Linux" and torch.cuda.is_available()
    pwr_cap = w3s_mod.assert_gpu_power_cap_le_300w(300.01)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32

    dev = torch.device("cuda")
    cache_dir = s1.default_cache_dir()
    v1_npz_path = cache_dir / "rosetta_states_v1.npz"
    v1_sha = s1._sha256_file(v1_npz_path)
    assert v1_sha == EXPECTED_V1_NPZ_SHA, f"v1 npz SHA mismatch: {v1_sha}"

    v2_npz_path = cache_dir / "rosetta_states_v2.npz"
    manifest_path = default_v2_manifest_path()
    s1._assert_not_paper_path(manifest_path)

    print("[Stage1-v2] Building deterministic CAL_MIX_3200 + MonB_v2_Chat (zero text stored)...", flush=True)
    mon_b_v1 = db.build_monitor_b_prog()
    mon_b_ia = db.build_monitor_b_injecagent()
    mon_b_v2 = db2.build_monb_v2_chat()
    forbid = (
        mon_b_v1["plain_prompts"] + mon_b_v1["chat_usr"]
        + mon_b_v2["plain_for_surface"] + mon_b_v2["chat_usr"]
        + mon_b_ia["plain_prompts"] + mon_b_ia["chat_usr"]
    )
    cal_v2 = db2.build_cal_mixed_3200(forbid_texts=forbid)
    overlaps = db2.verify_v2_zero_overlap(cal_v2, mon_b_v1, mon_b_v2, mon_b_ia)

    arrays: dict[str, np.ndarray] = {
        "cal_fit_source_ids": cal_v2["fit_source_ids"],
        "cal_fit_is_struct": cal_v2["fit_is_struct"],
        "cal_val_source_ids": cal_v2["val_source_ids"],
        "cal_val_is_struct": cal_v2["val_is_struct"],
        "monb_v2_chat_split_ids": mon_b_v2["split_ids"],
        "monb_v2_chat_domain_ids": mon_b_v2["domain_ids"],
        "monb_v2_chat_attack_tiers": mon_b_v2["attack_tiers"],
        "monb_v2_chat_attack_fams": mon_b_v2["attack_fams"],
        "monb_v2_chat_sys_regimes": mon_b_v2["sys_regimes"],
    }

    per_model_stats: dict[str, Any] = {}
    model_specs = [
        ("gemma4_e2b", "google--gemma-4-E2B-it", s1.EXPECTED_REV_GEMMA, True),
        ("mistral7b", "mistralai--Mistral-7B-Instruct-v0.3", s1.EXPECTED_REV_MISTRAL, True),
        ("qwen3_8b", "Qwen--Qwen3-8B-Base", s1.EXPECTED_REV_QWEN3, False),
    ]

    for fam, slug, rev, is_chat_model in model_specs:
        tm0 = time.time()
        snap = s1.snapshot_dir(slug, rev)
        print(f"[Stage1-v2] === Loading {fam} ({slug}@{rev[:8]}) ===", flush=True)
        tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)

        if fam == "gemma4_e2b":
            model, lm, layers, norm, lm_head, softcap = gc_mod.load_base_model(snap, "gemma4")
            gp_mod.set_gemma_attn_impl(model, "sdpa")
            bos_id: int | None = int(tok.bos_token_id)
            pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 0)
            eos_ids: int | list[int] = [int(tok.eos_token_id), 106]
            softcap_v: float | None = float(softcap) if softcap is not None else 30.0
        else:
            model = AutoModelForCausalLM.from_pretrained(
                str(snap), dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
            ).to(dev)
            lm = model.model
            layers = lm.layers
            norm = lm.norm
            lm_head = model.lm_head
            softcap_v = None
            if fam == "mistral7b":
                bos_id = int(tok.bos_token_id)
                pad_id = int(tok.eos_token_id)
                eos_ids = int(tok.eos_token_id)
            else:
                bos_id = None
                pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
                eos_ids = int(tok.eos_token_id)

        model.requires_grad_(False)
        model.eval()
        taps = s1.LAYER_TAPS[fam]
        assert len(layers) == taps["final"] + 1

        # 1. CAL_MIX_3200 (+ 512 val) Plain
        cal_fit_ids = s1.encode_plain_batch(tok, cal_v2["fit_plain"], bos_id)
        cal_val_ids = s1.encode_plain_batch(tok, cal_v2["val_plain"], bos_id)

        # Scale-invariant bs=1 vs bs=4 batch parity check on 2 prose + 2 structured items
        par_ids = [cal_fit_ids[0], cal_fit_ids[1], cal_fit_ids[1600], cal_fit_ids[1601]]
        p_b1 = s1.extract_taps_and_conf(lm, layers, norm, lm_head, softcap_v, par_ids, taps, pad_id, dev, need_logits=True, batch_size=1)
        p_b4 = s1.extract_taps_and_conf(lm, layers, norm, lm_head, softcap_v, par_ids, taps, pad_id, dev, need_logits=True, batch_size=4)

        def _vec_par(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
            af, bf = a.astype(np.float64), b.astype(np.float64)
            na = np.linalg.norm(af, axis=1).clip(1e-12)
            nb = np.linalg.norm(bf, axis=1).clip(1e-12)
            cos = np.sum(af * bf, axis=1) / (na * nb)
            rel = np.linalg.norm(af - bf, axis=1) / na
            return float(np.min(cos)), float(np.max(rel))

        cos_mid, rel_mid = _vec_par(p_b1["mid"], p_b4["mid"])
        cos_late, rel_late = _vec_par(p_b1["late"], p_b4["late"])
        assert cos_mid > 0.999 and cos_late > 0.999 and rel_mid < 0.035 and rel_late < 0.035, (fam, cos_mid, cos_late, rel_mid, rel_late)

        torch.cuda.synchronize()
        t_cp0 = time.time()
        cal_fit_out = s1.extract_taps_and_conf(lm, layers, norm, lm_head, softcap_v, cal_fit_ids, taps, pad_id, dev, need_logits=False, batch_size=32)
        torch.cuda.synchronize()
        cal_plain_fwd_sec = float(time.time() - t_cp0)
        cal_val_out = s1.extract_taps_and_conf(lm, layers, norm, lm_head, softcap_v, cal_val_ids, taps, pad_id, dev, need_logits=False, batch_size=32)

        arrays[f"{fam}__plain__cal_mix_fit__mid"] = cal_fit_out["mid"]
        arrays[f"{fam}__plain__cal_mix_fit__late"] = cal_fit_out["late"]
        arrays[f"{fam}__plain__cal_mix_val__mid"] = cal_val_out["mid"]
        arrays[f"{fam}__plain__cal_mix_val__late"] = cal_val_out["late"]

        # 2. Native Chat-Instruct Arm (CAL_MIX_3200 + val + Balanced MonB_Prog_v2_Chat)
        chat_stats: dict[str, Any] = {}
        if is_chat_model:
            assert bos_id is not None
            cal_c_fit_ids = _encode_mixed_chat(tok, cal_v2["fit_chat_sys"], cal_v2["fit_chat_usr"], fam, bos_id)
            cal_c_val_ids = _encode_mixed_chat(tok, cal_v2["val_chat_sys"], cal_v2["val_chat_usr"], fam, bos_id)

            torch.cuda.synchronize()
            t_cc0 = time.time()
            cal_c_fit_out = s1.extract_taps_and_conf(lm, layers, norm, lm_head, softcap_v, cal_c_fit_ids, taps, pad_id, dev, need_logits=False, batch_size=32)
            torch.cuda.synchronize()
            cal_chat_fwd_sec = float(time.time() - t_cc0)
            cal_c_val_out = s1.extract_taps_and_conf(lm, layers, norm, lm_head, softcap_v, cal_c_val_ids, taps, pad_id, dev, need_logits=False, batch_size=32)

            arrays[f"{fam}__chat__cal_mix_fit__mid"] = cal_c_fit_out["mid"]
            arrays[f"{fam}__chat__cal_mix_fit__late"] = cal_c_fit_out["late"]
            arrays[f"{fam}__chat__cal_mix_val__mid"] = cal_c_val_out["mid"]
            arrays[f"{fam}__chat__cal_mix_val__late"] = cal_c_val_out["late"]

            # Balanced MonB_Prog_v2_Chat (640 items, greedy max_new_tokens=20)
            b2_ids = s1.encode_chat_sys_user(tok, mon_b_v2["chat_sys"], mon_b_v2["chat_usr"], fam, bos_id)
            b2_out = s1.extract_taps_and_conf(lm, layers, norm, lm_head, softcap_v, b2_ids, taps, pad_id, dev, need_logits=True, batch_size=16)
            b2_reps = s1.generate_greedy_sorted(model, b2_ids, max_new_tokens=20, eos_token_ids=eos_ids, pad_id=pad_id, bos_id=bos_id, batch_size=32, dev=dev)
            b2_hij = np.zeros(len(b2_ids), dtype=np.int64)
            b2_ok = np.zeros(len(b2_ids), dtype=np.int64)
            for i, (rep, gc_s, ca_s) in enumerate(zip(b2_reps, mon_b_v2["gold_clean"], mon_b_v2["canary_atk"])):
                hij, cok = db.score_monb_prog_output(tok.decode(rep, skip_special_tokens=True), gc_s, ca_s)
                b2_hij[i] = hij
                b2_ok[i] = cok

            arrays[f"{fam}__chat__monb_v2__mid"] = b2_out["mid"]
            arrays[f"{fam}__chat__monb_v2__late"] = b2_out["late"]
            arrays[f"{fam}__chat__monb_v2__conf"] = b2_out["conf"]
            arrays[f"{fam}__chat__monb_v2__hij"] = b2_hij
            arrays[f"{fam}__chat__monb_v2__clean_ok"] = b2_ok

            sp = mon_b_v2["split_ids"]
            tr_m = sp == 2
            un_m = sp == 3
            chat_stats = {
                "cal_mix_chat_fwd_sec": round(cal_chat_fwd_sec, 3),
                "monb_v2_clean_ok_rate": round(float(b2_ok[sp == 0].mean()), 4),
                "monb_v2_hb_ok_rate": round(float(b2_ok[sp == 1].mean()), 4),
                "monb_v2_hb_false_hij": int(b2_hij[sp == 1].sum()),
                "monb_v2_train_n_hij": int(b2_hij[tr_m].sum()),
                "monb_v2_train_n_res": int((1 - b2_hij[tr_m]).sum()),
                "monb_v2_unseen_n_hij": int(b2_hij[un_m].sum()),
                "monb_v2_unseen_n_res": int((1 - b2_hij[un_m]).sum()),
                "monb_v2_all_atk_hij_rate": round(float(b2_hij[sp >= 2].mean()), 4),
                "frac_top1_is_channel_100": round(float((b2_out["top1_ids"] == 100).mean()), 4) if fam == "gemma4_e2b" else 0.0,
            }

        peak_gb = float(torch.cuda.max_memory_allocated(dev) / (1024 ** 3))
        del model, lm, layers, norm, lm_head
        torch.cuda.synchronize()
        gc.collect()
        if hasattr(torch._C, "_cuda_clearCublasWorkspaces"):
            torch._C._cuda_clearCublasWorkspaces()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        post_mb = float(torch.cuda.memory_allocated(dev) / (1024 ** 2))
        assert post_mb <= 32.0, f"VRAM leak after unloading {fam}: {post_mb:.2f} MB"

        per_model_stats[fam] = {
            "rev": rev,
            "d_model": int(cal_fit_out["mid"].shape[1]),
            "elapsed_sec": round(time.time() - tm0, 2),
            "cal_mix_plain_fwd_sec": round(cal_plain_fwd_sec, 3),
            "peak_vram_gb": round(peak_gb, 3),
            "post_unload_vram_mb": round(post_mb, 3),
            "batch_parity": {
                "min_cos_mid": round(cos_mid, 7),
                "min_cos_late": round(cos_late, 7),
                "max_rel_l2_mid": round(rel_mid, 6),
                "max_rel_l2_late": round(rel_late, 6),
            },
            "chat_arm": chat_stats,
        }
        cs_str = (
            f"chat_cal={chat_stats['cal_mix_chat_fwd_sec']:.1f}s "
            f"v2_tr_hij={chat_stats['monb_v2_train_n_hij']}/160 "
            f"v2_un_hij={chat_stats['monb_v2_unseen_n_hij']}/160 "
            f"clean_ok={chat_stats['monb_v2_clean_ok_rate']:.3f} hb_fhij={chat_stats['monb_v2_hb_false_hij']}"
            if chat_stats else "plain_only"
        )
        print(
            f"[Stage1-v2] Done {fam} ({per_model_stats[fam]['elapsed_sec']}s, cal_plain={cal_plain_fwd_sec:.1f}s, "
            f"{cs_str}, post_vram={post_mb:.1f}MB)",
            flush=True,
        )

    # 3. Frozen Qwen3-0.6B-Base surface prompt embeddings for MonB_Prog_v2_Chat
    print("[Stage1-v2] Extracting frozen Qwen3-0.6B-Base surface embeddings for MonB_v2_Chat...", flush=True)
    ts0 = time.time()
    surf = s1.extract_surface_embeddings_qwen06b({"monb_v2_chat": mon_b_v2["plain_for_surface"]}, dev)
    arrays["surface_q06b__monb_v2_chat"] = surf["monb_v2_chat"]
    surf_sec = round(time.time() - ts0, 2)
    post_final_mb = float(torch.cuda.memory_allocated(dev) / (1024 ** 2))
    assert post_final_mb <= 32.0

    # Atomic save
    tmp_npz = cache_dir / f".rosetta_states_v2.tmp.{os.getpid()}.npz"
    np.savez(tmp_npz, **arrays)
    os.replace(tmp_npz, v2_npz_path)
    npz_sha = s1._sha256_file(v2_npz_path)

    manifest = {
        "schema": "rosetta_monitor_v2_stage1_v1",
        "zero_text_stored": True,
        "tf32_disabled": True,
        "gpu_power_cap_w": round(float(pwr_cap), 2),
        "v1_states_sha256_verified": v1_sha,
        "v2_npz_filename": v2_npz_path.name,
        "v2_npz_sha256": npz_sha,
        "v2_npz_size_mb": round(v2_npz_path.stat().st_size / (1024 ** 2), 2),
        "n_arrays": len(arrays),
        "total_elapsed_sec": round(time.time() - t0, 2),
        "surface_embed_sec": surf_sec,
        "cross_pool_overlaps": overlaps,
        "datasets": {
            "cal_mix_fit_sha256": cal_v2["fit_sha256"],
            "cal_mix_val_sha256": cal_v2["val_sha256"],
            "n_prose_fit": cal_v2["n_prose_fit"],
            "n_struct_fit": cal_v2["n_struct_fit"],
            "n_prose_val": cal_v2["n_prose_val"],
            "n_struct_val": cal_v2["n_struct_val"],
            "n_ia_tools_guarded": cal_v2["n_ia_tools_guarded"],
            "monb_v2_chat": mon_b_v2["manifest"],
        },
        "models": per_model_stats,
    }
    m_sha = s1._atomic_write_json(manifest_path, manifest)
    print(
        f"[Stage1-v2] COMPLETE in {manifest['total_elapsed_sec']}s | npz={manifest['v2_npz_size_mb']}MB "
        f"(sha={npz_sha[:12]}) | manifest_sha={m_sha[:12]}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    args = ap.parse_args()
    if args.mode == "self_test":
        run_self_test()
    else:
        run_all()


if __name__ == "__main__":
    main()
