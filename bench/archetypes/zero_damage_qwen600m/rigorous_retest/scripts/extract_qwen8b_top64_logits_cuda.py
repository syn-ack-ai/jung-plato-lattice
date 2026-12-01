"""Extract Top-64 Teacher Logits + Exact Residual Tail Mass from Same-Tokenizer `Qwen/Qwen3-8B`
for the Pre-Registered Pillar 3 From-Scratch Scale-Up (`prereg_pillar3_scaleup.md`).

Runs SOLO on RTX 4090 (24 GB VRAM) AFTER `targets_scaleup_48k_gpa_and_llama.npz` is built!
Guarantees:
  1. Verifies programmatically that `Qwen/Qwen3-8B` and `Qwen/Qwen3-0.6B` have exact identical
     vocabularies (`vocab_equal == True`) before running a single forward pass.
  2. Extracts aligned Top-64 teacher logits (raw float16 logits `top64_logits`, plus exact logsumexp
     `lse_all` over all 151,669 vocabulary tokens!) for EVERY next-token position across all
     aligned `scaleup_train_48000` functions!
     - Why store raw `top64_logits` + `lse_all`?
       Because then ANY temperature `T` (both `T=1.0` AND `T=2.0` during Amendment 4 val_500 tuning!)
       can be computed cleanly at training time from `top64_logits / T` with exact residual tail mass
       `p_tail = max(0, 1 - sum(softmax_top64))` (at `T=1.0` exact using `lse_all`:
       `log p_T(v_j) = top64_logits[j] - lse_all`, and at `T=2.0` using top-64 normalized probs or
       exact `lse_T2` which we ALSO save in fp16!). Saving BOTH `lse_T1` AND `lse_T2` (`2 bytes/tok`
       each!) makes BOTH `T=1.0` AND `T=2.0` **100% EXACT** on the full 151,669-token vocabulary!
  3. Disk footprint for ~8.5M tokens:
       - `top64_idx.bin`    (int32, ~8.5M x 64 x 4B = ~2.18 GB)
       - `top64_logits.bin` (fp16,  ~8.5M x 64 x 2B = ~1.09 GB)
       - `lse_t1_t2.bin`    (fp16,  ~8.5M x 2 x 2B  = ~34 MB)
       Total = ~3.3 GB on the CUDA host.
  4. Logs exact wall-clock extraction seconds, tokens/sec, and estimated FLOPs to
     `extract_timing_qwen8b.json` for Pre-Registration Item 5 compute accounting!
"""
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "qwen8b_top64_cache_base"
OUT_DIR.mkdir(parents=True, exist_ok=True)
K = 64
TEACHER_ID = "Qwen/Qwen3-8B"


def _assert_base_teacher_pack(d) -> dict:
    if "base_teachers_only" not in d or not bool(d["base_teachers_only"].item()):
        raise ValueError("BASE-TEACHER RULE VIOLATION: pack is missing base_teachers_only=True!")
    models = json.loads(str(d["teacher_models_json"].item()))
    for k, mp in models.items():
        low = str(mp).lower()
        if "instruct" in low or "-it-" in low or low.endswith("-it") or "_it_" in low:
            raise ValueError(f"BASE-TEACHER RULE VIOLATION: chat/instruct teacher in pack: {k}={mp}")
    return models


def main():
    t0 = time.time()
    pack_path = ROOT / "targets_scaleup_48k_base_gpa_and_llama.npz"
    assert pack_path.exists(), f"Missing {pack_path} — build BASE MLX teacher pack first!"

    # 1. Programmatic tokenizer equality verification!
    tok06 = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    tok8b = AutoTokenizer.from_pretrained(TEACHER_ID)
    assert len(tok06) == len(tok8b) and tok06.get_vocab() == tok8b.get_vocab(), "TOKENIZER MISMATCH!"
    pad_id = tok8b.pad_token_id if tok8b.pad_token_id is not None else tok8b.eos_token_id
    print(f"[QWEN8B_KD] Verified exact tokenizer identity: vocab={len(tok8b)}, pad_id={pad_id}", flush=True)

    d = np.load(pack_path, allow_pickle=True)
    teacher_models = _assert_base_teacher_pack(d)
    print(f"[QWEN8B_KD] Verified base-teacher pack {pack_path.name}: {teacher_models}", flush=True)
    ids_flat = d["tr_ids_flat"]
    ids_off = d["tr_ids_off"]
    n_fns = len(ids_off) - 1

    # Next-token prediction positions for function i of length L_i are L_i - 1 positions (0 .. L_i - 2)
    seq_lens = np.diff(ids_off).astype(np.int64)
    nt_lens = np.maximum(0, seq_lens - 1)
    nt_off = np.zeros(n_fns + 1, dtype=np.int64)
    np.cumsum(nt_lens, out=nt_off[1:])
    total_nt = int(nt_off[-1])
    print(f"[QWEN8B_KD] Aligned train functions: {n_fns:,} | total next-token targets: {total_nt:,}", flush=True)

    # Pre-allocate memmap files atomically
    idx_mm = np.memmap(OUT_DIR / "top64_idx.bin", dtype=np.int32, mode="w+", shape=(total_nt, K))
    lgt_mm = np.memmap(OUT_DIR / "top64_logits.bin", dtype=np.float16, mode="w+", shape=(total_nt, K))
    lse_mm = np.memmap(OUT_DIR / "lse_t1_t2.bin", dtype=np.float16, mode="w+", shape=(total_nt, 2))
    np.save(OUT_DIR / "nt_off.npy", nt_off)

    t_load0 = time.time()
    dev = torch.device("cuda")
    model = AutoModelForCausalLM.from_pretrained(TEACHER_ID, dtype=torch.bfloat16).to(dev)
    model.eval()
    load_sec = time.time() - t_load0
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[QWEN8B_KD] Loaded {TEACHER_ID} ({n_params/1e9:.2f}B params) in {load_sec:.1f}s", flush=True)

    # Sort functions by length for minimal padding waste!
    order = np.argsort(seq_lens)
    bs = 16
    t_fwd0 = time.time()
    done_fns = 0
    done_tok = 0

    with torch.no_grad():
        for start in range(0, n_fns, bs):
            b_idxs = order[start : start + bs]
            B = len(b_idxs)
            seqs = [ids_flat[int(ids_off[i]):int(ids_off[i + 1])] for i in b_idxs]
            ml = max(len(s) for s in seqs)
            inp = torch.full((B, ml), pad_id, dtype=torch.long, device=dev)
            attn = torch.zeros((B, ml), dtype=torch.long, device=dev)
            for bi, s in enumerate(seqs):
                inp[bi, : len(s)] = torch.from_numpy(s.astype(np.int64)).to(dev)
                attn[bi, : len(s)] = 1

            # Forward pass in bf16; compute top-64 & exact LSE(T=1.0), LSE(T=2.0) per sequence to keep VRAM tiny!
            out = model(input_ids=inp, attention_mask=attn, use_cache=False)
            logits = out.logits  # (B, ml, V) bf16

            for bi, fn_i in enumerate(b_idxs):
                L = int(nt_lens[fn_i])
                if L <= 0:
                    continue
                lg = logits[bi, :L].float()  # (L, V)
                lse1 = torch.logsumexp(lg, dim=-1)
                lse2 = torch.logsumexp(lg * 0.5, dim=-1)
                topv, topi = torch.topk(lg, k=K, dim=-1)
                p0, p1 = int(nt_off[fn_i]), int(nt_off[fn_i + 1])
                idx_mm[p0:p1] = topi.to(torch.int32).cpu().numpy()
                lgt_mm[p0:p1] = topv.to(torch.float16).cpu().numpy()
                lse_mm[p0:p1, 0] = lse1.to(torch.float16).cpu().numpy()
                lse_mm[p0:p1, 1] = lse2.to(torch.float16).cpu().numpy()
                done_tok += L

            del out, logits
            done_fns += B
            if done_fns % 800 < bs or done_fns == n_fns:
                el = time.time() - t_fwd0
                tps = done_tok / max(1e-3, el)
                eta = (total_nt - done_tok) / max(1e-3, tps)
                print(
                    f"[QWEN8B_KD] {done_fns:5d}/{n_fns} ({100*done_fns/n_fns:5.1f}%) | "
                    f"{tps:6.0f} tok/s | elapsed={el/60:4.1f}m ETA={eta/60:4.1f}m",
                    flush=True,
                )

    idx_mm.flush(); lgt_mm.flush(); lse_mm.flush()
    fwd_sec = time.time() - t_fwd0
    total_sec = time.time() - t0
    flops_est = 2.0 * float(n_params) * float(total_nt)

    meta = {
        "teacher_id": TEACHER_ID,
        "n_params": int(n_params),
        "tokenizer_verified_identical_to_qwen3_06b": True,
        "vocab_size": int(len(tok8b)),
        "top_k": K,
        "n_functions": int(n_fns),
        "total_next_tokens": int(total_nt),
        "load_sec": round(load_sec, 2),
        "forward_sec": round(fwd_sec, 2),
        "total_sec": round(total_sec, 2),
        "tokens_per_sec": round(total_nt / max(1e-3, fwd_sec), 1),
        "estimated_forward_flops": flops_est,
        "disk_mb": round(sum((OUT_DIR / f).stat().st_size for f in ("top64_idx.bin", "top64_logits.bin", "lse_t1_t2.bin", "nt_off.npy")) / 1e6, 2),
    }
    (ROOT / "extract_timing_qwen8b_base.json").write_text(json.dumps(meta, indent=2))
    print(f"[QWEN8B_KD] ALL DONE in {total_sec/60:.1f}m ({meta['tokens_per_sec']} tok/s, {meta['disk_mb']} MB)!", flush=True)


if __name__ == "__main__":
    main()
