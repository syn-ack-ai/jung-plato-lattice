"""Fast (~6s) FP32 extraction of Base Qwen3-0.6B student hidden states at matching depths for Section 2.1 Follow-Up 1(b).

Extracts exact residual-stream hidden states of unmodified `Qwen/Qwen3-0.6B` (28 layers) on:
  1. Exp 258 Code eval (399 functions, 2,951 AST checkpoints) at depths 30%, 50%, 70% -> layers 8, 14, 19.
  2. Exp 264 World Myth eval (380 passages, 2,750 checkpoints) at depths 15%, 30%, 50%, 70%, 85%, 90% -> layers 4, 8, 14, 19, 23, 25.

Saves `qwen06b_eval_states_code_and_myth.npz` so `run_section2_1_lexical_lattice_baselines.py` evaluates
the base student row under the IDENTICAL 2-fold grouped OOF + 3-fold inner group CV Ridge protocol!
"""
from pathlib import Path
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
EXP258_DIR = ROOT.parent / "exp258_code_lattice"

MODEL_ID = "Qwen/Qwen3-0.6B"
DEPTH_TO_LAYER = {15: 4, 30: 8, 50: 14, 70: 19, 85: 23, 90: 24}  # exact int(round(frac * (28 - 1))) matching teacher extraction formula


@torch.no_grad()
def extract_eval_npz(model, pad_id, dev, npz_path: Path, prefix: str, depths: tuple, batch_size=8):
    d = np.load(npz_path, allow_pickle=True)
    ev_if, ev_io = d["ev_ids_flat"], d["ev_ids_off"]
    ev_pf, ev_po = d["ev_pts_flat"], d["ev_pts_off"]
    n_seq = len(ev_io) - 1
    n_pts = len(ev_pf)
    layers = [DEPTH_TO_LAYER[dep] for dep in depths]
    out_bufs = {dep: [] for dep in depths}

    cap = {}
    hooks = []
    for dep in depths:
        li = DEPTH_TO_LAYER[dep]
        hooks.append(
            model.model.layers[li].register_forward_hook(
                lambda _m, _i, out, idx=li: cap.__setitem__(idx, out[0] if isinstance(out, tuple) else out)
            )
        )
    try:
        for s in range(0, n_seq, batch_size):
            e = min(n_seq, s + batch_size)
            seqs = [ev_if[int(ev_io[i]):int(ev_io[i + 1])].astype(np.int64) for i in range(s, e)]
            ptss = [ev_pf[int(ev_po[i]):int(ev_po[i + 1])].astype(np.int64) for i in range(s, e)]
            ml = max(len(x) for x in seqs)
            inp = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device=dev)
            attn = torch.zeros((len(seqs), ml), dtype=torch.long, device=dev)
            for bi, ids in enumerate(seqs):
                inp[bi, : len(ids)] = torch.from_numpy(ids).to(dev)
                attn[bi, : len(ids)] = 1
            cap.clear()
            _ = model(input_ids=inp, attention_mask=attn, use_cache=False)
            for dep in depths:
                h = cap[DEPTH_TO_LAYER[dep]].float()
                for bi, (ids, pts) in enumerate(zip(seqs, ptss)):
                    idx_t = torch.tensor([min(int(p), len(ids) - 1) for p in pts], dtype=torch.long, device=dev)
                    out_bufs[dep].append(h[bi, idx_t].cpu().numpy().astype(np.float32))
            del inp, attn
            cap.clear()
    finally:
        for hk in hooks:
            hk.remove()
    res = {}
    for dep in depths:
        arr = np.concatenate(out_bufs[dep], axis=0)
        assert arr.shape == (n_pts, 1024), f"{prefix}_{dep} shape mismatch {arr.shape}"
        res[f"{prefix}_{dep}"] = arr
    return res


def main():
    t0 = time.time()
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()

    pack = {}
    pack.update(extract_eval_npz(model, pad_id, dev, EXP258_DIR / "targets_qwen600m_code_lattice_30_50_70.npz", "exp258_code", (15, 30, 50, 70, 85, 90)))
    pack.update(extract_eval_npz(model, pad_id, dev, CACHE / "targets_code_5fam_6depth_gcca_gpa.npz", "exp267_code", (15, 30, 50, 70, 85, 90)))
    pack.update(extract_eval_npz(model, pad_id, dev, CACHE / "targets_world_myth_5fam_gcca_gpa.npz", "exp264_myth", (15, 30, 50, 70, 85, 90)))
    out_p = CACHE / "qwen06b_eval_states_code_and_myth.npz"
    np.savez(out_p, **pack)
    print(f"[QWEN06B_LADDER] Extracted all 18 depth tensors in {time.time()-t0:.1f}s -> {out_p} ({out_p.stat().st_size/1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
