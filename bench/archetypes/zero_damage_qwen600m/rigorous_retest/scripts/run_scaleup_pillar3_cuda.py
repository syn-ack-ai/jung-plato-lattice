"""Pre-Registered Pillar 3 From-Scratch Scale-Up Training & Evaluation Engine
(`prereg_pillar3_scaleup.md` — ALL 6 Referee Amendments Integrated).

Modes:
  1. `--mode tune_val500`:
       Equalized tuning on `fresh_code_val_500` ONLY at `1,000` steps, seed `101`:
         - `lr in {0.75e-3, 1.5e-3, 3.0e-3}` for EVERY arm
         - `alpha in {0.25, 0.50}` x `T in {1.0, 2.0}` x `lr` for `qwen8b_logit_kd`
       NEVER loads or scores `fresh_code_vault_1000`! Saves `scaleup_val500_tuning.json`.

  2. `--mode run_grid`:
       Reads frozen per-arm hyperparams from `scaleup_val500_tuning.json`, verifies exact SHA-256
       hashes of all splits via frozen `score_scaleup_vault.py`, and runs:
         - Arms: `ce_only`, `true_consensus_3fam`, `matched_shuf_within_position` (PRIMARY placebo),
           `matched_shuf_global` (secondary placebo), `llama_only_teacher`, `qwen8b_logit_kd`,
           `ce_cm_train` (training-wall-clock matched CE at each S)
         - Dedicated budgets: `S in {1000, 2000, 5000, 10000, 20000}` x 5 paired seeds `101..105`
         - Plus `ce_cm_total` (unamortized total-compute matched CE at 20k, 5 seeds)
       Evaluates BOTH final checkpoint and best `fresh_code_val_500` checkpoint on
       `fresh_code_vault_1000` (primary), `code_eval` (399 cross-source secondary), and
       canonical `WikiText-2` (62 articles) using frozen `score_scaleup_vault.py`.
"""
import argparse
import copy
import gc
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results_scaleup_base"
RESULTS.mkdir(parents=True, exist_ok=True)
EXP257_DATA = ROOT.parent / "exp257_rigorous" / "data"
EXP258_DIR = ROOT.parent / "exp258_code_lattice"

for p in (str(ROOT), str(ROOT.parent / "exp263_reasoning_unlock")):
    if p not in sys.path:
        sys.path.insert(0, p)

import score_scaleup_vault as sv  # noqa: E402

DEPTHS = (30, 50, 70)
SCRATCH_LAYERS = {30: 1, 50: 3, 70: 4}
SEEDS = [101, 102, 103, 104, 105]
STEP_BUDGETS = [1000, 2000, 5000, 10000, 20000]
K_KD = 64
TEACHER_PARAMS_APPROX = {
    "llama31_8b_base": 8.03e9,
    "mistral7b_base": 7.25e9,
    "gemma4_31b_base": 30.70e9,
}
RTX4090_DENSE_BF16_FLOPS_PER_SEC = 165.2e12


ALLOWED_BASE_TEACHER_REPOS = {
    "google/gemma-4-31B": None,
    "meta-llama/Llama-3.1-8B": None,
    "mistralai/Mistral-7B-v0.3": None,
    "Qwen/Qwen3-8B-Base": None,
    "mlx-community/gemma-4-31b-4bit": "e236b3eb2f9567ded5875cfa89f1666afa1acbf1",
    "mlx-community/Meta-Llama-3.1-8B-4bit": "c95a5b8ed0cf27f85f2a25021eeedc5d2266ec8a",
    "mlx-community/Mistral-7B-v0.3-4bit": "5e8b40756eaa1cb5131715937c77107b4421c3a5",
}


def _assert_allowed_base_teacher(repo_id: str, revision: str | None = None) -> None:
    if repo_id not in ALLOWED_BASE_TEACHER_REPOS:
        raise ValueError(f"ALLOW-LIST VIOLATION: teacher repo not in base allow-list: {repo_id!r}")
    pinned = ALLOWED_BASE_TEACHER_REPOS[repo_id]
    if pinned is not None and revision != pinned:
        raise ValueError(f"ALLOW-LIST VIOLATION: {repo_id} requires pinned revision {pinned}, got {revision!r}")


def _assert_base_teacher_pack(pack: dict) -> tuple[dict, dict]:
    if "base_teachers_only" not in pack or not bool(pack["base_teachers_only"].item()):
        raise ValueError("ALLOW-LIST VIOLATION: pack missing base_teachers_only=True!")
    models = json.loads(str(pack["teacher_models_json"].item()))
    revs = json.loads(str(pack["teacher_revisions_json"].item())) if "teacher_revisions_json" in pack else {}
    for k, mp in models.items():
        _assert_allowed_base_teacher(str(mp), revs.get(k))
    return models, revs


def _assert_allowed_kd_cache(kd_dir: Path) -> dict:
    meta_p = kd_dir / "meta.json"
    if not meta_p.exists():
        raise FileNotFoundError(f"ALLOW-LIST VIOLATION: missing {meta_p} proving logit teacher identity!")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    tid = str(meta.get("teacher_id", ""))
    _assert_allowed_base_teacher(tid)
    if tid != "Qwen/Qwen3-8B-Base":
        raise ValueError(f"DEVIATION 2 VIOLATION: logit KD teacher must be Qwen/Qwen3-8B-Base, got {tid!r}")
    return meta


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


class CausalBlock(nn.Module):
    def __init__(self, d=384, n_heads=6, d_ff=1024, dropout=0.05):
        super().__init__()
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.ln1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.ln2 = RMSNorm(d)
        self.w1 = nn.Linear(d, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d, bias=False)
        self.w3 = nn.Linear(d, d_ff, bias=False)
        self.drop = dropout

    def forward(self, x):
        B, T, C = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.hd).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.hd).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.hd).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.drop if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.o(y)
        h2 = self.ln2(x)
        x = x + self.w2(F.silu(self.w1(h2)) * self.w3(h2))
        return x


class FreshTinyLM(nn.Module):
    """Exact 30.53M-param FreshTinyLM from Pillar 3 (`pillar3_pretrain_scratch.py`)."""
    def __init__(self, vocab_size=151669, d_emb=128, d=384, n_layers=6, n_heads=6, max_len=1024):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_emb)
        self.emb_up = nn.Linear(d_emb, d, bias=False)
        self.pos_emb = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList([CausalBlock(d=d, n_heads=n_heads, d_ff=1024) for _ in range(n_layers)])
        self.ln_f = RMSNorm(d)
        self.head_down = nn.Linear(d, d_emb, bias=False)
        self.max_len = max_len
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, input_ids, capture_layers=None, return_hidden=False):
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0)
        x = self.emb_up(self.tok_emb(input_ids)) + self.pos_emb(pos)
        caps = {}
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if capture_layers and i in capture_layers:
                caps[i] = x
        h = self.head_down(self.ln_f(x))
        if return_hidden:
            return h, caps
        logits = F.linear(h, self.tok_emb.weight)
        return logits, caps


class DiscardableScaffoldMLP(nn.Module):
    def __init__(self, d_in=384, d_hid=512, d_out=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, d_hid),
            nn.GELU(),
            nn.Linear(d_hid, d_out),
        )

    def forward(self, x):
        return self.net(x)


def permute_within_position(arr: np.ndarray, pts_off: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Amendment 3: Permute targets ACROSS functions at the EXACT SAME checkpoint index `pos`!

    Position-in-function distribution (header=0, def=1, body=2..k-1, final=k) is 100% preserved;
    only the function-content correspondence is broken.
    """
    out = arr.copy()
    n_fns = len(pts_off) - 1
    by_pos = {}
    for fi in range(n_fns):
        p0, p1 = int(pts_off[fi]), int(pts_off[fi + 1])
        for pos, gidx in enumerate(range(p0, p1)):
            by_pos.setdefault(pos, []).append(gidx)
    for pos, idxs in by_pos.items():
        idxs_arr = np.asarray(idxs, dtype=np.int64)
        perm_idx = idxs_arr[rng.permutation(len(idxs_arr))]
        out[idxs_arr] = arr[perm_idx]
    return out


class Qwen8BTop64Store:
    def __init__(self, cache_dir: Path):
        self.nt_off = np.load(cache_dir / "nt_off.npy")
        total_nt = int(self.nt_off[-1])
        self.idx = np.memmap(cache_dir / "top64_idx.bin", dtype=np.int32, mode="r", shape=(total_nt, K_KD))
        self.lgt = np.memmap(cache_dir / "top64_logits.bin", dtype=np.float16, mode="r", shape=(total_nt, K_KD))
        self.lse = np.memmap(cache_dir / "lse_t1_t2.bin", dtype=np.float16, mode="r", shape=(total_nt, 2))


def compute_exact_top64_kl(student_logits_f32: torch.Tensor, top_idx: torch.Tensor, top_lgt: torch.Tensor,
                           lse_t: torch.Tensor, valid_mask: torch.Tensor, T: float,
                           return_sum: bool = False) -> torch.Tensor:
    """Exact 65-bin (Top-64 + exact full-vocab residual tail) forward KL(p_T(T) || p_S(T)) * T^2."""
    # student_logits_f32: (B, L, V), top_idx/top_lgt: (B, L, 64), lse_t: (B, L), valid_mask: (B, L)
    s_scaled = student_logits_f32 / T
    s_lse = torch.logsumexp(s_scaled, dim=-1)  # (B, L)
    s_top_logp = torch.gather(s_scaled, dim=-1, index=top_idx) - s_lse.unsqueeze(-1)  # (B, L, 64)
    s_top_p = s_top_logp.exp()
    s_tail_p = (1.0 - s_top_p.sum(dim=-1)).clamp(min=1e-7)
    s_tail_logp = s_tail_p.log()

    t_top_logp = (top_lgt / T) - lse_t.unsqueeze(-1)
    t_top_p = t_top_logp.exp().clamp(min=0.0, max=1.0)
    # Guard fp16 rounding so sum(t_top_p) <= 1.0
    sum_tp = t_top_p.sum(dim=-1, keepdim=True)
    over = sum_tp > 1.0
    t_top_p = torch.where(over, t_top_p / sum_tp.clamp_min(1e-7), t_top_p)
    t_top_logp = t_top_p.clamp_min(1e-12).log()
    t_tail_p = (1.0 - t_top_p.sum(dim=-1)).clamp(min=1e-7)
    t_tail_logp = t_tail_p.log()

    kl_top = (t_top_p * (t_top_logp - s_top_logp)).sum(dim=-1)
    kl_tail = t_tail_p * (t_tail_logp - s_tail_logp)
    kl_tok = (kl_top + kl_tail).clamp(min=0.0) * (T * T)
    kl_sum = (kl_tok * valid_mask).sum()
    if return_sum:
        return kl_sum
    return kl_sum / valid_mask.sum().clamp_min(1.0)


def _chunked_ce_and_top64_kl(
    h_pred: torch.Tensor,
    tok_emb_weight: torch.Tensor,
    targets: torch.Tensor,
    top_idx: torch.Tensor,
    top_lgt: torch.Tensor,
    lse_t: torch.Tensor,
    valid_mask: torch.Tensor,
    kd_alpha: float,
    kd_temp: float,
    chunk_b: int = 2,
    use_bf16_autocast: bool = True,
) -> torch.Tensor:
    """Memory-equivalent chunked (CE + exact Top-64 KL) over batch dim to avoid >24 GB full-batch logit OOM.

    Mathematically identical to full-batch bf16 F.linear(h, tok_emb.weight).float() followed by
    `(1 - kd_alpha) * CE + kd_alpha * compute_exact_top64_kl`, while reducing peak VRAM from >30 GB to <6 GB.
    """
    B = h_pred.shape[0]
    total_weighted = h_pred.new_zeros((), dtype=torch.float32)

    def _chunk_fn(hc, w, tgt_c, tidx_c, tlgt_c, lse_c, val_c):
        if use_bf16_autocast and hc.is_cuda:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg_c = F.linear(hc, w)
        else:
            lg_c = F.linear(hc, w)
        lg_f = lg_c.float()
        bc, L, V = lg_f.shape
        tok_ce = F.cross_entropy(lg_f.reshape(-1, V), tgt_c.reshape(-1), reduction="none").reshape(bc, L)
        ce_sum = (tok_ce * val_c).sum()
        kl_sum = compute_exact_top64_kl(lg_f, tidx_c, tlgt_c, lse_c, val_c, kd_temp, return_sum=True)
        return (1.0 - kd_alpha) * ce_sum + kd_alpha * kl_sum

    for a in range(0, B, chunk_b):
        b = min(B, a + chunk_b)
        part = torch.utils.checkpoint.checkpoint(
            _chunk_fn,
            h_pred[a:b],
            tok_emb_weight,
            targets[a:b],
            top_idx[a:b],
            top_lgt[a:b],
            lse_t[a:b],
            valid_mask[a:b],
            use_reentrant=False,
        )
        total_weighted = total_weighted + part
    return total_weighted / valid_mask.sum().clamp_min(1.0)


def train_single_run(
    arm: str,
    seed: int,
    steps: int,
    lr: float,
    pack: dict,
    val_seqs: list,
    tok,
    dev,
    kd_store: Qwen8BTop64Store = None,
    kd_alpha: float = 0.5,
    kd_temp: float = 1.0,
    eval_vault_seqs: list = None,
    eval_code399_seqs: list = None,
    eval_wt2: bool = False,
    save_ckpt_prefix: Path = None,
):
    """Run one exact paired `(arm, seed, steps)` training job; track best val_500 checkpoint."""
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    model = FreshTinyLM(vocab_size=len(tok), d_emb=128, d=384, n_layers=6, n_heads=6, max_len=1024).to(dev)
    n_params = sum(p.numel() for p in model.parameters())

    use_scaf = arm in (
        "true_consensus_3fam", "matched_shuf_within_position", "matched_shuf_global",
        "llama_only_teacher", "kd_plus_consensus", "kd_plus_within_pos_shuffled",
    )
    use_kd = arm in ("qwen8b_logit_kd", "kd_plus_consensus", "kd_plus_within_pos_shuffled")
    scaf_mlps, tgts = {}, {}
    params = list(model.parameters())

    ids_f, ids_o = pack["tr_ids_flat"], pack["tr_ids_off"]
    pts_f, pts_o = pack["tr_pts_flat"], pack["tr_pts_off"]
    n_tot = len(ids_o) - 1

    if use_scaf:
        pref = "llama" if arm == "llama_only_teacher" else "gpa3"
        for dep in DEPTHS:
            arr = pack[f"{pref}_{dep}_tr"].astype(np.float32)
            arr = (arr - arr.mean(0, keepdims=True)) / (arr.std(0, keepdims=True) + 1e-6)
            if arm in ("matched_shuf_within_position", "kd_plus_within_pos_shuffled"):
                arr = permute_within_position(arr, pts_o, np.random.default_rng(seed * 100 + dep))
            elif arm == "matched_shuf_global":
                rng_s = np.random.default_rng(seed * 100 + dep)
                arr = arr[rng_s.permutation(len(arr))]
            tgts[dep] = arr
            mlp = DiscardableScaffoldMLP(d_in=384, d_hid=512, d_out=arr.shape[1]).to(dev)
            scaf_mlps[dep] = mlp
            params.extend(list(mlp.parameters()))

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.05, betas=(0.9, 0.95))
    rng = np.random.default_rng(seed)
    perm, cur = rng.permutation(n_tot), 0
    cap_set = set(SCRATCH_LAYERS.values()) if use_scaf else None
    val_every = 500 if steps <= 5000 else 1000
    best_val_nll = 1e9
    best_val_step = 0
    best_state = None
    val_curve = []

    # Time training steps cleanly (excluding val_500 eval time!)
    train_sec_accum = 0.0
    step_times_ms = []
    batch_size = 12
    scaffold_w = 1.20 if use_scaf else 0.0
    lse_col = 0 if abs(kd_temp - 1.0) < 1e-6 else 1

    model.train()
    for step in range(steps):
        ts_step = time.perf_counter()
        frac = step / max(1, steps - 1)
        lr_mul = min(1.0, (step + 1) / 40.0) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        opt.param_groups[0]["lr"] = lr * lr_mul
        scaf_mul = 1.0 - 0.8 * frac

        batch = []
        while len(batch) < batch_size:
            if cur >= n_tot:
                perm, cur = rng.permutation(n_tot), 0
            pi = int(perm[cur]); cur += 1
            ids = ids_f[int(ids_o[pi]):int(ids_o[pi + 1])].astype(np.int64)
            pts = pts_f[int(pts_o[pi]):int(pts_o[pi + 1])].astype(np.int64)
            if len(ids) >= 8 and len(pts) >= 3:
                ts_d = {dep: tgts[dep][int(pts_o[pi]):int(pts_o[pi + 1])] for dep in DEPTHS} if use_scaf else None
                batch.append((pi, ids[:1024], np.clip(pts, 0, min(len(ids), 1024) - 1), ts_d))

        ml = max(len(b[1]) for b in batch)
        B = len(batch)
        inp = torch.full((B, ml), pad_id, dtype=torch.long, device=dev)
        valid = torch.zeros((B, ml - 1), dtype=torch.float32, device=dev)
        for bi, (_, ids, _, _) in enumerate(batch):
            inp[bi, : len(ids)] = torch.from_numpy(ids).to(dev)
            valid[bi, : len(ids) - 1] = 1.0

        opt.zero_grad(set_to_none=True)
        if use_kd:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h_out, caps = model(inp, capture_layers=cap_set, return_hidden=True)
            top_idx_np = np.zeros((B, ml - 1, K_KD), dtype=np.int64)
            top_lgt_np = np.zeros((B, ml - 1, K_KD), dtype=np.float32)
            lse_np = np.zeros((B, ml - 1), dtype=np.float32)
            for bi, (pi, ids, _, _) in enumerate(batch):
                L = len(ids) - 1
                p0 = int(kd_store.nt_off[pi])
                p1 = p0 + L
                top_idx_np[bi, :L] = kd_store.idx[p0:p1]
                top_lgt_np[bi, :L] = kd_store.lgt[p0:p1]
                lse_np[bi, :L] = kd_store.lse[p0:p1, lse_col]
            base_loss = _chunked_ce_and_top64_kl(
                h_out[:, :-1],
                model.tok_emb.weight,
                inp[:, 1:],
                torch.from_numpy(top_idx_np).to(dev),
                torch.from_numpy(top_lgt_np).to(dev),
                torch.from_numpy(lse_np).to(dev),
                valid,
                kd_alpha,
                kd_temp,
                chunk_b=2,
                use_bf16_autocast=True,
            )
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, caps = model(inp, capture_layers=cap_set)
            lg_f = logits[:, :-1].float()
            tok_ce = F.cross_entropy(lg_f.reshape(-1, lg_f.shape[-1]), inp[:, 1:].reshape(-1), reduction="none").reshape(B, ml - 1)
            ce_loss = (tok_ce * valid).sum() / valid.sum().clamp_min(1.0)
            base_loss = ce_loss

        if use_scaf:
            scaf_loss = base_loss.new_tensor(0.0)
            for dep in DEPTHS:
                li = SCRATCH_LAYERS[dep]
                hs, zs = [], []
                for bi, (_, _, pts, ts_d) in enumerate(batch):
                    h_s = caps[li][bi, pts, :].float()
                    z_s = torch.from_numpy(ts_d[dep]).to(dev)
                    hs.append(h_s[1:] - h_s[:-1])
                    zs.append(z_s[1:] - z_s[:-1])
                H_cat, Z_cat = torch.cat(hs, dim=0), torch.cat(zs, dim=0)
                pred = scaf_mlps[dep](H_cat)
                c_l = 1.0 - F.cosine_similarity(pred, Z_cat, dim=-1).mean()
                m_l = F.mse_loss(F.normalize(pred, dim=-1), F.normalize(Z_cat, dim=-1))
                scaf_loss = scaf_loss + (c_l + m_l) / float(len(DEPTHS))
            loss = base_loss + (scaffold_w * scaf_mul) * scaf_loss
        else:
            loss = base_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        dt_step = time.perf_counter() - ts_step
        train_sec_accum += dt_step
        if step >= 20 and step < 520:
            step_times_ms.append(dt_step * 1000.0)

        if (step + 1) % val_every == 0 or (step + 1) == steps:
            v_res = sv.score_token_sequences_fp32(model, val_seqs, dev)
            vn = v_res["nll"]
            val_curve.append({"step": step + 1, "val500_nll": vn})
            if vn < best_val_nll:
                best_val_nll = vn
                best_val_step = step + 1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.train()

    del scaf_mlps, opt
    gc.collect()
    torch.cuda.empty_cache()

    out = {
        "arm": arm, "seed": seed, "steps": steps, "lr": lr, "n_params": n_params,
        "kd_alpha": kd_alpha if use_kd else None, "kd_temp": kd_temp if use_kd else None,
        "train_gpu_sec": round(train_sec_accum, 2),
        "median_ms_per_step": round(float(np.median(step_times_ms)), 3) if step_times_ms else None,
        "total_wall_sec": round(time.time() - t0, 2),
        "val500_final_nll": val_curve[-1]["val500_nll"],
        "val500_best_nll": best_val_nll,
        "val500_best_step": best_val_step,
        "val_curve": val_curve,
    }

    # Score vault / code_eval / canonical WT2 ONLY when requested (NEVER during val500 tuning!)
    if eval_vault_seqs is not None:
        if save_ckpt_prefix is not None:
            save_ckpt_prefix.parent.mkdir(parents=True, exist_ok=True)
            torch.save({k: v.detach().cpu().to(torch.bfloat16) for k, v in model.state_dict().items()}, f"{save_ckpt_prefix}_final.pt")
        out["final_ckpt"] = {
            "fresh_code_vault_1000": sv.score_token_sequences_fp32(model, eval_vault_seqs, dev),
            "code_eval_399": sv.score_token_sequences_fp32(model, eval_code399_seqs, dev) if eval_code399_seqs else None,
            "wikitext2_canonical": sv.score_wikitext2_canonical_fp32(model, tok, EXP257_DATA / "wikitext2_raw_test.json", dev) if eval_wt2 else None,
        }
        if best_val_step == steps:
            out["best_val_ckpt"] = out["final_ckpt"]
        else:
            model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
            if save_ckpt_prefix is not None:
                torch.save({k: v.detach().cpu().to(torch.bfloat16) for k, v in best_state.items()}, f"{save_ckpt_prefix}_bestval.pt")
            out["best_val_ckpt"] = {
                "fresh_code_vault_1000": sv.score_token_sequences_fp32(model, eval_vault_seqs, dev),
                "code_eval_399": sv.score_token_sequences_fp32(model, eval_code399_seqs, dev) if eval_code399_seqs else None,
                "wikitext2_canonical": sv.score_wikitext2_canonical_fp32(model, tok, EXP257_DATA / "wikitext2_raw_test.json", dev) if eval_wt2 else None,
            }
    del model, best_state
    gc.collect()
    torch.cuda.empty_cache()
    return out


def unpack_ragged(flat, off):
    return [flat[int(off[i]):int(off[i + 1])].tolist() for i in range(len(off) - 1)]


def _self_test() -> None:
    """CPU mathematical-equivalence self-test: chunked (CE + exact Top-64 KL) vs unchunked reference."""
    torch.manual_seed(2026)
    V, B, T = 512, 6, 17
    for kd_alpha, kd_temp in ((0.25, 1.0), (0.50, 2.0)):
        m_ref = FreshTinyLM(vocab_size=V, d_emb=32, d=64, n_layers=2, n_heads=2, max_len=64)
        m_chk = copy.deepcopy(m_ref)
        m_ref.eval(); m_chk.eval()  # disable dropout for exact deterministic equivalence check
        inp = torch.randint(0, V, (B, T), dtype=torch.long)
        valid = torch.ones((B, T - 1), dtype=torch.float32)
        valid[0, -4:] = 0.0
        valid[3, -2:] = 0.0
        t_logits = torch.randn((B, T - 1, V), dtype=torch.float32)
        top_lgt, top_idx = torch.topk(t_logits, k=K_KD, dim=-1)
        lse_t = torch.logsumexp(t_logits / kd_temp, dim=-1)

        logits_ref, _ = m_ref(inp)
        lg_ref = logits_ref[:, :-1].float()
        tok_ce_ref = F.cross_entropy(lg_ref.reshape(-1, V), inp[:, 1:].reshape(-1), reduction="none").reshape(B, T - 1)
        ce_ref = (tok_ce_ref * valid).sum() / valid.sum().clamp_min(1.0)
        kl_ref = compute_exact_top64_kl(lg_ref, top_idx, top_lgt, lse_t, valid, kd_temp)
        loss_ref = (1.0 - kd_alpha) * ce_ref + kd_alpha * kl_ref
        loss_ref.backward()

        h_chk, _ = m_chk(inp, return_hidden=True)
        loss_chk = _chunked_ce_and_top64_kl(
            h_chk[:, :-1], m_chk.tok_emb.weight, inp[:, 1:], top_idx, top_lgt, lse_t, valid,
            kd_alpha, kd_temp, chunk_b=2, use_bf16_autocast=False,
        )
        loss_chk.backward()

        loss_diff = abs(float(loss_ref.item()) - float(loss_chk.item()))
        max_gdiff = 0.0
        for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_chk.named_parameters()):
            assert n1 == n2
            gd = float((p1.grad - p2.grad).abs().max().item())
            if gd > max_gdiff:
                max_gdiff = gd
        assert loss_diff < 1e-6, f"Loss mismatch ({kd_alpha}, {kd_temp}): {loss_diff}"
        assert max_gdiff < 1e-5, f"Grad mismatch ({kd_alpha}, {kd_temp}): {max_gdiff}"
    print(f"SCALEUP_PILLAR3_SELF_TEST_OK loss_diff={loss_diff:.2e} max_grad_diff={max_gdiff:.2e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--mode", choices=["tune_val500", "run_grid", "run_ce_cm_total"], default=None)
    ap.add_argument("--hashes-json", default=str(DATA / "scaleup_split_hashes.json"))
    ap.add_argument("--pack-npz", default=str(ROOT / "targets_scaleup_48k_base_gpa_and_llama.npz"))
    ap.add_argument("--kd-cache-dir", default=str(ROOT / "qwen8b_top64_cache_base"))
    ap.add_argument("--extract-timing-json", default=str(ROOT / "extract_timing_mlx_base.json"))
    ap.add_argument("--arms", default="", help="Optional comma-separated arms subset for resumable execution")
    ap.add_argument("--steps-list", default="", help="Optional comma-separated step budgets")
    ap.add_argument("--seeds", default="", help="Optional comma-separated seeds subset")
    ap.add_argument("--no-save-20k-ckpts", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return
    if args.mode is None:
        ap.error("--mode is required unless --self-test is passed")

    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")

    # ALWAYS verify committed SHA-256 hashes before touching any data!
    manifest = sv.verify_split_hashes(DATA, Path(args.hashes_json))
    print(f"[SCALEUP] Verified SHA-256 hashes of all 3 splits ({list(manifest['splits'].keys())})!", flush=True)

    pack_path = Path(args.pack_npz)
    assert pack_path.exists(), f"Missing base-teacher pack {pack_path}"
    pack = dict(np.load(pack_path, allow_pickle=True))
    teacher_models, teacher_revs = _assert_base_teacher_pack(pack)
    print(f"[SCALEUP] Verified Deviation-1/2 allow-listed BASE pack {pack_path.name}: {teacher_models} revs={teacher_revs}", flush=True)

    val_seqs = unpack_ragged(pack["val_ids_flat"], pack["val_ids_off"])
    kd_dir = Path(args.kd_cache_dir)
    kd_meta = None
    if (kd_dir / "nt_off.npy").exists():
        kd_meta = _assert_allowed_kd_cache(kd_dir)
        kd_store = Qwen8BTop64Store(kd_dir)
        print(f"[SCALEUP] Verified Deviation-2 logit KD cache: teacher={kd_meta['teacher_id']} rev={kd_meta.get('teacher_revision')}", flush=True)
    else:
        kd_store = None
    run_seeds = [int(x) for x in args.seeds.split(",") if x.strip()] if args.seeds else SEEDS

    if args.mode == "tune_val500":
        # Amendment 4: Equalized tuning on fresh_code_val_500 ONLY at 1,000 steps, seed 101!
        # NEVER loads fresh_code_vault_1000!
        lrs = [0.75e-3, 1.5e-3, 3.0e-3]
        tuning = {
            "deviation_id": "deviation_1_2_2026-12-01_base_teachers_allowlist",
            "teacher_models": teacher_models,
            "teacher_revisions": teacher_revs,
            "logit_kd_teacher": kd_meta["teacher_id"] if kd_meta else None,
            "logit_kd_teacher_revision": kd_meta.get("teacher_revision") if kd_meta else None,
            "pack_filename": pack_path.name,
            "steps": 1000, "seed": 101, "val_split": "fresh_code_val_500", "trials": {}, "frozen_best": {},
        }
        base_arms = ["ce_only", "true_consensus_3fam", "matched_shuf_within_position", "matched_shuf_global", "llama_only_teacher"]
        for arm in base_arms:
            trials = []
            for lr in lrs:
                r = train_single_run(arm, 101, 1000, lr, pack, val_seqs, tok, dev)
                trials.append({"lr": lr, "val500_best_nll": r["val500_best_nll"], "val500_final_nll": r["val500_final_nll"], "median_ms_per_step": r["median_ms_per_step"]})
                print(f"[TUNE:{arm}] lr={lr:.4g} | val500_best={r['val500_best_nll']:.5f} final={r['val500_final_nll']:.5f} ms/step={r['median_ms_per_step']}", flush=True)
            best = min(trials, key=lambda x: x["val500_best_nll"])
            tuning["trials"][arm] = trials
            entry = {"lr": best["lr"], "val500_best_nll": best["val500_best_nll"]}
            if arm in ("matched_shuf_within_position", "matched_shuf_global"):
                true_lr = tuning["frozen_best"]["true_consensus_3fam"]["lr"]
                entry["matches_true_consensus_lr"] = bool(best["lr"] == true_lr)
                entry["stronger_placebo_lr_used"] = bool(best["lr"] != true_lr)
            tuning["frozen_best"][arm] = entry

        assert kd_store is not None, f"Missing {kd_dir} for KD tuning!"
        kd_trials = []
        for lr in lrs:
            for alpha in (0.25, 0.50):
                for temp in (1.0, 2.0):
                    r = train_single_run("qwen8b_logit_kd", 101, 1000, lr, pack, val_seqs, tok, dev, kd_store=kd_store, kd_alpha=alpha, kd_temp=temp)
                    kd_trials.append({
                        "lr": lr, "alpha": alpha, "temp": temp,
                        "val500_best_nll": r["val500_best_nll"], "val500_final_nll": r["val500_final_nll"],
                        "median_ms_per_step": r["median_ms_per_step"],
                    })
                    print(f"[TUNE:qwen8b_logit_kd] lr={lr:.4g} a={alpha} T={temp} | val500_best={r['val500_best_nll']:.5f}", flush=True)
        best_kd = min(kd_trials, key=lambda x: x["val500_best_nll"])
        tuning["trials"]["qwen8b_logit_kd"] = kd_trials
        tuning["frozen_best"]["qwen8b_logit_kd"] = {
            "lr": best_kd["lr"], "alpha": best_kd["alpha"], "temp": best_kd["temp"], "val500_best_nll": best_kd["val500_best_nll"]
        }

        # Experiment B addition: tune lr in {0.75e-3, 1.5e-3, 3.0e-3} for kd_plus_consensus & kd_plus_within_pos_shuffled
        for arm in ("kd_plus_consensus", "kd_plus_within_pos_shuffled"):
            trials = []
            for lr in lrs:
                r = train_single_run(
                    arm, 101, 1000, lr, pack, val_seqs, tok, dev,
                    kd_store=kd_store, kd_alpha=float(best_kd["alpha"]), kd_temp=float(best_kd["temp"]),
                )
                trials.append({
                    "lr": lr, "alpha": best_kd["alpha"], "temp": best_kd["temp"],
                    "val500_best_nll": r["val500_best_nll"], "val500_final_nll": r["val500_final_nll"],
                    "median_ms_per_step": r["median_ms_per_step"],
                })
                print(f"[TUNE:{arm}] lr={lr:.4g} | val500_best={r['val500_best_nll']:.5f}", flush=True)
            best_c = min(trials, key=lambda x: x["val500_best_nll"])
            tuning["trials"][arm] = trials
            entry = {
                "lr": best_c["lr"], "alpha": best_kd["alpha"], "temp": best_kd["temp"], "val500_best_nll": best_c["val500_best_nll"]
            }
            if arm == "kd_plus_within_pos_shuffled":
                kdc_lr = tuning["frozen_best"]["kd_plus_consensus"]["lr"]
                entry["matches_kd_plus_consensus_lr"] = bool(best_c["lr"] == kdc_lr)
                entry["stronger_placebo_lr_used"] = bool(best_c["lr"] != kdc_lr)
            tuning["frozen_best"][arm] = entry

        # Overhead ratio r = ms/step(true_consensus) / ms/step(ce_only) at frozen LRs
        ms_true = [t["median_ms_per_step"] for t in tuning["trials"]["true_consensus_3fam"] if t["lr"] == tuning["frozen_best"]["true_consensus_3fam"]["lr"]][0]
        ms_ce = [t["median_ms_per_step"] for t in tuning["trials"]["ce_only"] if t["lr"] == tuning["frozen_best"]["ce_only"]["lr"]][0]
        tuning["median_ms_per_step_ce_only"] = float(ms_ce)
        tuning["median_ms_per_step_true_consensus"] = float(ms_true)
        tuning["overhead_ratio_true_over_ce"] = round(float(ms_true / max(1e-6, ms_ce)), 4)

        out_p = RESULTS / "scaleup_val500_tuning.json"
        out_p.write_text(json.dumps(tuning, indent=2))
        print(f"\n[TUNE] DONE! Frozen hyperparams saved to {out_p} (overhead_ratio={tuning['overhead_ratio_true_over_ce']}x)!", flush=True)
        return

    # ================= MODE 2 & 3: FROZEN FULL GRID OR CE_CM_TOTAL =================
    tune_p = RESULTS / "scaleup_val500_tuning.json"
    assert tune_p.exists(), f"Must run --mode tune_val500 and commit {tune_p} FIRST!"
    tuning = json.loads(tune_p.read_text())
    frozen = tuning["frozen_best"]
    ratio_r = float(tuning["overhead_ratio_true_over_ce"])

    vault_seqs = unpack_ragged(pack["vault_ids_flat"], pack["vault_ids_off"])
    d_c = dict(np.load(EXP258_DIR / "targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
    code399_seqs = unpack_ragged(d_c["ev_ids_flat"], d_c["ev_ids_off"])

    if args.mode == "run_ce_cm_total":
        ext_p = Path(args.extract_timing_json)
        assert ext_p.exists(), f"Missing {ext_p} for ce_cm_total compute conversion!"
        ext = json.loads(ext_p.read_text())
        direct_wall_sec = float(ext["sum_3teacher_extract_sec"])
        total_flops = 0.0
        for tk, tinfo in ext["teachers"].items():
            total_flops += 2.0 * TEACHER_PARAMS_APPROX[tk] * float(tinfo["n_teacher_tokens"])
        tflops_parity_sec = total_flops / RTX4090_DENSE_BF16_FLOPS_PER_SEC
        extract_eq_sec = max(direct_wall_sec, tflops_parity_sec)
        ce_sec_per_step = float(tuning["median_ms_per_step_ce_only"]) / 1000.0
        # Also include 20k training overhead of true_consensus vs ce_only
        base_cm_steps = int(round(20000 * max(1.0, ratio_r)))
        extra_steps_extract = int(round(extract_eq_sec / max(1e-6, ce_sec_per_step)))
        total_steps = base_cm_steps + extra_steps_extract
        print(
            f"[CE_CM_TOTAL] direct_wall_sec={direct_wall_sec:.1f}s tflops_parity_sec={tflops_parity_sec:.1f}s "
            f"-> extract_eq_sec={extract_eq_sec:.1f}s | ce_ms/step={ce_sec_per_step*1000:.3f} "
            f"-> S_cm_total={total_steps:,} steps (base_cm={base_cm_steps:,} + extract={extra_steps_extract:,})",
            flush=True,
        )
        hp = frozen["ce_only"]
        for sd in run_seeds:
            out_f = RESULTS / f"scaleup_ce_cm_total_S20000_s{sd}.json"
            if out_f.exists():
                continue
            ckpt_p = None if args.no_save_20k_ckpts else (RESULTS / "ckpts_20k" / f"ce_cm_total_s{sd}")
            r = train_single_run(
                "ce_only", sd, total_steps, float(hp["lr"]), pack, val_seqs, tok, dev,
                eval_vault_seqs=vault_seqs, eval_code399_seqs=code399_seqs, eval_wt2=True,
                save_ckpt_prefix=ckpt_p,
            )
            r["reported_arm"] = "ce_cm_total"
            r["nominal_steps"] = 20000
            r["ce_cm_total_accounting"] = {
                "direct_wall_sec": round(direct_wall_sec, 2),
                "tflops_parity_sec": round(tflops_parity_sec, 2),
                "extract_eq_sec": round(extract_eq_sec, 2),
                "ce_ms_per_step": round(ce_sec_per_step * 1000.0, 3),
                "base_cm_steps": base_cm_steps,
                "extra_steps_extract": extra_steps_extract,
                "total_steps": total_steps,
            }
            out_f.write_text(json.dumps(r))
            print(
                f"[GRID:ce_cm_total] S=20000 (act={total_steps}) s={sd} | "
                f"vault1000(best)={r['best_val_ckpt']['fresh_code_vault_1000']['nll']:.5f} "
                f"final={r['final_ckpt']['fresh_code_vault_1000']['nll']:.5f} | t={r['train_gpu_sec']:.1f}s",
                flush=True,
            )
        return

    all_arms = [
        "ce_only", "true_consensus_3fam", "matched_shuf_within_position",
        "matched_shuf_global", "llama_only_teacher", "qwen8b_logit_kd",
        "kd_plus_consensus", "kd_plus_within_pos_shuffled", "ce_cm_train",
    ]
    run_arms = [a.strip() for a in args.arms.split(",") if a.strip()] if args.arms else all_arms
    budgets = [int(x) for x in args.steps_list.split(",") if x.strip()] if args.steps_list else STEP_BUDGETS

    for S in budgets:
        for arm in run_arms:
            actual_arm = "ce_only" if arm == "ce_cm_train" else arm
            actual_steps = int(round(S * max(1.0, ratio_r))) if arm == "ce_cm_train" else S
            hp = frozen[actual_arm]
            for sd in run_seeds:
                out_f = RESULTS / f"scaleup_{arm}_S{S}_s{sd}.json"
                if out_f.exists():
                    continue
                ckpt_p = None if (args.no_save_20k_ckpts or S != 20000) else (RESULTS / "ckpts_20k" / f"{arm}_s{sd}")
                r = train_single_run(
                    actual_arm, sd, actual_steps, float(hp["lr"]), pack, val_seqs, tok, dev,
                    kd_store=kd_store,
                    kd_alpha=float(hp.get("alpha", 0.5)),
                    kd_temp=float(hp.get("temp", 1.0)),
                    eval_vault_seqs=vault_seqs,
                    eval_code399_seqs=code399_seqs,
                    eval_wt2=(S in (1000, 20000)),
                    save_ckpt_prefix=ckpt_p,
                )
                r["reported_arm"] = arm
                r["nominal_steps"] = S
                out_f.write_text(json.dumps(r))
                print(
                    f"[GRID:{arm}] S={S:5d} (act={actual_steps:5d}) s={sd} | "
                    f"vault1000(best)={r['best_val_ckpt']['fresh_code_vault_1000']['nll']:.5f} "
                    f"final={r['final_ckpt']['fresh_code_vault_1000']['nll']:.5f} | "
                    f"code399={r['best_val_ckpt']['code_eval_399']['nll']:.5f} | t={r['train_gpu_sec']:.1f}s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
