"""Exploratory Middle-of-Network Measurements: Tuned-Lens Readout, Linear Probes (+ Control Tasks), & L15..27 Unlock Test.

STATUS: EXPLORATORY_UNREGISTERED. Committed prior to execution. Queued behind Phase A Tier 1.

Implements all three parts of the referee's direct middle-of-network measurement proposal on Qwen3-0.6B:

  Part 1 — Fresh Readout (Tuned-Lens Style) at L8, L14, L20:
    Arms evaluated in FP32 across all 5 seeds (`101..105`) plus deterministic `base`:
      - `base` (unadapted)
      - Stage 1 `pure_jpl_all4_mega_4d`
      - Stage 1 `pure_shuf_all4_mega_4d`
      - Stage 1 `plain_ce_all4_norm054_matched`
      - Exp 257 `true_stratified_r3` (`a_all_on` [as trained] AND `b_zero_L15_20` [post-hoc configuration])
      - Exp 257 `shuffle_within_domain` (`a_all_on` [as trained] AND `b_zero_L15_20` [post-hoc configuration])
    For every arm, seed, and layer l in {8, 14, 20}:
      - Fits an affine translator `h'_l = h_l + A_l h_l + b_l` (zero-initialized -> starts at logit lens)
        followed by the FROZEN base `RMSNorm` and FROZEN base `lm_head`, trained with next-token CE on
        strictly disjoint neutral text (`Salesforce/wikitext` `wikitext-2-raw-v1` `train` split, articles
        0..239), 2-fold by article, with IDENTICAL capacity (1,049,600 params), optimizer, LR schedule,
        step budget, and batch order for every arm.
      - Reports 2-fold OOF NLL on the neutral fit split AND held-out raw T=1 & 2-fold cv2 NLL on
        `held_myth`, `held_gut_unseen_books`, `wikitext2`, and `code_eval`, plus `arm - base` (5-seed
        paired t-CI + 10k item-bootstrap CI) at L8, L14, L20 right beside the full model's (L27) delta.
      - Mathematical check: verifies that Exp 257 `a_all_on` and `b_zero_L15_20` produce bit-identical
        states at L8 and L14 (since L15..20 is strictly downstream), and fits L20 separately for a & b.

  Part 2 — Linear Probes + Control-Task Baselines (Hewitt & Liang 2019) on L8, L14, L20:
    Same residual states (L8, L14, L20) on held-out passages (`held_myth` and `held_gut_unseen_books`
    separately, 2-fold by passage), using pure-PyTorch L2-regularized linear logistic probes (identical
    architecture & budget across all arms, real & control) for 4 deterministic linguistic/discourse tasks:
      1. `clause_boundary`: binary — does a clause/sentence boundary (`, ; : — . ! ?`) immediately follow
         current non-punct token `t`? (Control: fixed random binary label per token ID, matched prior.)
      2. `quote_speech_span`: binary — is non-quote token `t` inside direct quotation/speech?
         (Control: fixed random binary label per token ID, matched prior.)
      3. `part_of_speech`: 6-class deterministic coarse POS (`FUNC`, `PRON`, `AUX`, `VERB`, `ADJ_ADV`,
         `NOUN_PROPN`) at word-final tokens. (Control: fixed random class per lowercased word type,
         matched empirical class prior.)
      4. `entity_mention_identity`:
         - `entity_remention_id` (both `held_myth` & `held_gut_unseen_books`): binary — at the final
           token of a mid-sentence capitalized entity mention, has this exact entity already appeared
           earlier in the passage (1) vs. first mention (0)? (Control: fixed random binary label per
           lowercased entity string, matched prior.)
         - `entity_topK_next_id` (`held_myth` recurring entities): 12-class — from token `t-1` immediately
           preceding a top-12 recurring named entity, predict which entity is about to be named.
           (Control: fixed random class per preceding token ID `tid`, matched prior.)
    Reports real accuracy / macro-F1 / NLL, control score, selectivity (`real - control`), and
    `arm - base` with 5-seed paired t-CI & 10k passage-grouped paired bootstrap CI.

  Part 3 — L15..27 Unlock Test (`base`, `pure_jpl`, `pure_shuf`, 5 paired seeds `101..105`):
    - Freezes L0..14 INCLUDING each arm's Stage 1 L2..14 adapters (`base`: none; `pure_jpl`/`pure_shuf`:
      Stage 1 L2..14 adapters ON and frozen; Stage 1 L15..27 adapters NOT loaded so L15..27 starts
      strictly identical at base weights across all 3 arms).
    - Attaches a fresh `r=16, alpha=16` LoRA on `L15..27` (`o_proj`/`down_proj`) with BIT-IDENTICAL
      initialization (`lora_A`, zero `lora_B`) across `base`, `pure_jpl`, and `pure_shuf` per seed.
    - Trains ONLY L15..27 LoRA with plain CE on strictly disjoint neutral text (`wikitext-2-raw-v1`
      `train` articles 240..539, zero overlap with Part 1 or any eval set) for a fixed small step
      budget (40 steps, batch 4, max 512 tok), IDENTICAL batch order across all 3 arms per seed.
    - Evaluates final loss across all 13 Stage 1 views in canonical FP32 under `verify_lora_toggle_guard`,
      comparing `diff_after = (aligned_then_tuned - base_then_tuned)` against BOTH:
        (i)  `diff_before_L0_14 = (aligned_L0_14 - base)` (exact step-0 baseline before L15..27 tuning), and
        (ii) `diff_before_full  = (aligned_full_L2_27 - base)` (full Stage 1 as-trained baseline).
    - Pre-stated decision rule:
      A latent benefit is supported ONLY IF `diff_after - diff_before < 0` (i.e. aligned-over-base gain
      after tuning strictly exceeds aligned-over-base gain before tuning) with BOTH 5-seed & 10k item
      CIs excluding 0, AND `pure_jpl` strictly beats `pure_shuf` both in post-tuning loss AND in
      difference-in-differences unlock delta with CIs excluding 0.
"""
import argparse
from collections import Counter
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys
import time
import unicodedata

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
OUT_DIR = ROOT / "results_phase_a_isolation"
S1_ADAPTER_DIR = OUT_DIR / "adapters"
EXP258_DIR = ROOT.parent / "exp258_code_lattice"
EXP257_DIR = ROOT.parent / "exp257_rigorous"
EXP257_ADAPTER_DIR = EXP257_DIR / "results_cancellation_diag" / "adapters"
for p in (str(ROOT), str(EXP258_DIR), str(EXP257_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_rigorous as ev  # noqa: E402
import pillar2_grpo_transition_mlp as p2  # noqa: E402
import recipe_rigorous as rec  # noqa: E402
import run_dev_code_cuda as base258  # noqa: E402
import run_exploratory_bias_gain_radial_and_e1_cuda as ex  # noqa: E402
import run_phase_a_isolation_stage1_cuda as s1  # noqa: E402

SEEDS = s1.SEEDS
PROBE_LAYERS = (8, 14, 20)
T_GRID = s1.T_GRID
T1_IDX = s1.T1_IDX

# Readout (Part 1) fixed training budget — identical for every arm, layer, fold
READOUT_N_ARTICLES = 240
READOUT_MAX_LEN = 256
READOUT_STEPS = 150
READOUT_BATCH_TOK = 1024
READOUT_LR = 3e-3
READOUT_WD = 1e-2
READOUT_SEED = 2026

# Linear probe (Part 2) fixed training budget — identical for every arm, layer, task, real & control
PROBE_STEPS = 200
PROBE_LR = 1e-2
PROBE_WD = 1e-2
PROBE_SEED = 2027

# Unlock test (Part 3) fixed training budget — identical for base, pure_jpl, pure_shuf per seed
UNLOCK_ART_START = 240
UNLOCK_ART_END = 540
UNLOCK_STEPS = 40
UNLOCK_BATCH = 4
UNLOCK_MAX_LEN = 512
UNLOCK_LR = 1.5e-4
UNLOCK_WD = 0.01
UNLOCK_LAYERS = list(range(15, 28))

# Deterministic English closed-class lexicons for coarse 6-class POS probing (zero external NLP deps)
POS_NAMES = ("FUNC", "PRON", "AUX", "VERB", "ADJ_ADV", "NOUN_PROPN")
POS_PRON = {
    "i", "me", "my", "mine", "myself", "you", "your", "yours", "yourself", "yourselves",
    "he", "him", "his", "himself", "she", "her", "hers", "herself", "it", "its", "itself",
    "we", "us", "our", "ours", "ourselves", "they", "them", "their", "theirs", "themselves",
    "thou", "thee", "thy", "thine", "thyself", "ye", "who", "whom", "whose", "which", "what",
    "whoever", "whomever", "whichever", "whatever", "someone", "somebody", "something",
    "anyone", "anybody", "anything", "everyone", "everybody", "everything", "nobody", "nothing",
    "none", "one", "ones", "other", "others", "another",
}
POS_AUX = {
    "am", "is", "are", "was", "were", "be", "been", "being", "art", "wert",
    "have", "has", "had", "having", "hast", "hath", "do", "does", "did", "doing", "dost", "doth",
    "will", "would", "shall", "should", "can", "could", "may", "might", "must", "ought", "wilt", "shalt",
}
POS_FUNC = {
    "the", "a", "an", "this", "that", "these", "those", "some", "any", "no", "every", "each",
    "either", "neither", "all", "both", "half", "many", "much", "few", "several", "such",
    "and", "or", "but", "nor", "for", "yet", "so", "if", "unless", "until", "till", "while",
    "when", "where", "whereas", "whereby", "wherein", "wherefore", "although", "though",
    "because", "since", "as", "than", "whether", "lest", "ere", "how", "why",
    "in", "on", "at", "to", "from", "by", "with", "of", "off", "into", "onto", "upon", "out",
    "over", "under", "below", "beneath", "above", "across", "through", "throughout", "around",
    "about", "against", "along", "among", "amongst", "between", "betwixt", "beyond", "beside",
    "besides", "behind", "before", "after", "during", "within", "without", "toward", "towards",
    "unto", "near", "past", "since", "through", "up", "down", "not", "there", "here", "then",
}
POS_COMMON_VERBS = {
    "say", "said", "says", "saying", "tell", "told", "tells", "speak", "spoke", "spoken", "spake",
    "go", "went", "gone", "goes", "going", "come", "came", "comes", "coming", "see", "saw", "seen",
    "know", "knew", "known", "think", "thought", "take", "took", "taken", "give", "gave", "given",
    "make", "made", "makes", "find", "found", "get", "got", "gotten", "keep", "kept", "let",
    "put", "set", "sit", "sat", "stand", "stood", "lie", "lay", "lain", "fall", "fell", "fallen",
    "rise", "rose", "risen", "run", "ran", "walk", "walked", "look", "looked", "turn", "turned",
    "hear", "heard", "feel", "felt", "leave", "left", "bring", "brought", "hold", "held",
    "begin", "began", "begun", "write", "wrote", "written", "read", "eat", "ate", "eaten",
    "drink", "drank", "drunk", "sleep", "slept", "die", "died", "live", "lived", "love", "loved",
    "want", "wanted", "need", "needed", "seem", "seemed", "call", "called", "ask", "asked",
    "answer", "answered", "reply", "replied", "cry", "cried", "weep", "wept", "laugh", "laughed",
    "send", "sent", "draw", "drew", "drawn", "break", "broke", "broken", "cut", "strike", "struck",
    "throw", "threw", "thrown", "catch", "caught", "fight", "fought", "slay", "slew", "slain",
    "bear", "bore", "borne", "wear", "wore", "worn", "sing", "sang", "sung", "fly", "flew", "flown",
    "grow", "grew", "grown", "lose", "lost", "win", "won", "meet", "met", "pay", "paid", "buy", "bought",
    "sell", "sold", "lead", "led", "build", "built", "burn", "burnt", "burned", "learn", "learned",
    "show", "showed", "shown", "open", "opened", "close", "closed", "move", "moved", "play", "played",
    "work", "worked", "help", "helped", "follow", "followed", "wait", "waited", "watch", "watched",
    "stop", "stopped", "pass", "passed", "reach", "reached", "remain", "remained", "appear", "appeared",
    "enter", "entered", "return", "returned", "carry", "carried", "kill", "killed", "save", "saved",
}
POS_COMMON_ADJ_ADV = {
    "good", "better", "best", "bad", "worse", "worst", "great", "greater", "greatest", "small",
    "little", "less", "least", "large", "big", "long", "short", "high", "low", "old", "young",
    "new", "fair", "dark", "bright", "light", "heavy", "strong", "weak", "deep", "wide", "broad",
    "narrow", "thick", "thin", "hard", "soft", "cold", "hot", "warm", "cool", "dry", "wet", "sweet",
    "bitter", "sharp", "dull", "wild", "strange", "true", "false", "right", "wrong", "dead", "alive",
    "full", "empty", "rich", "poor", "free", "clear", "pure", "white", "black", "red", "blue",
    "green", "gold", "golden", "silver", "grey", "gray", "brown", "pale", "sad", "glad", "happy",
    "wise", "brave", "bold", "fierce", "gentle", "kind", "cruel", "proud", "humble", "silent", "loud",
    "still", "quiet", "fast", "slow", "quick", "early", "late", "soon", "now", "never", "always",
    "often", "ever", "already", "almost", "only", "just", "very", "too", "quite", "rather", "well",
    "far", "away", "back", "again", "once", "twice", "thus", "therefore", "however", "moreover",
    "indeed", "perhaps", "maybe", "surely", "truly", "forth", "hither", "thither", "hence", "thence",
    "first", "second", "third", "last", "next", "own", "same", "whole", "mere", "certain", "dear",
}


def stable_hash_float(key: str) -> float:
    """Deterministic uniform float in [0, 1) from SHA-256."""
    h = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") / float(1 << 64)


def load_or_fetch_wikitext2_train_articles(cache_path: Path, test_articles_path: Path):
    """Load strictly neutral `Salesforce/wikitext` `wikitext-2-raw-v1` TRAIN articles, caching locally
    and asserting ZERO article-title overlap with canonical `wikitext2_raw_test.json`."""
    if cache_path.exists():
        lines = json.loads(cache_path.read_text())
    else:
        from huggingface_hub import hf_hub_download
        import pyarrow.parquet as pq

        pq_file = hf_hub_download(
            repo_id="Salesforce/wikitext",
            filename="wikitext-2-raw-v1/train-00000-of-00001.parquet",
            repo_type="dataset",
        )
        tbl = pq.read_table(pq_file)
        lines = tbl.column("text").to_pylist()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(lines))

    def parse_articles(raw_lines):
        arts, titles, cur = [], [], []
        for ln in raw_lines:
            if re.match(r"^\s*=\s[^=]+=\s*$", ln) and cur:
                txt = "".join(cur).strip()
                if len(txt) >= 100:
                    arts.append(txt)
                    titles.append(cur[0].strip().lower())
                cur = [ln]
            else:
                cur.append(ln)
        if cur:
            txt = "".join(cur).strip()
            if len(txt) >= 100:
                arts.append(txt)
                titles.append(cur[0].strip().lower())
        return arts, titles

    test_lines = json.loads(test_articles_path.read_text())
    _, test_titles = parse_articles(test_lines)
    test_title_set = set(test_titles)

    tr_arts, tr_titles = parse_articles(lines)
    clean_arts = []
    skipped = 0
    for art, tit in zip(tr_arts, tr_titles):
        if tit in test_title_set:
            skipped += 1
            continue
        clean_arts.append(art)
    print(
        f"[NEUTRAL_WT2_TRAIN] loaded {len(clean_arts)} disjoint Wikipedia train articles "
        f"(skipped {skipped} title overlaps with wt2_test)",
        flush=True,
    )
    assert len(clean_arts) >= UNLOCK_ART_END, f"Need >= {UNLOCK_ART_END} neutral articles, got {len(clean_arts)}"
    return clean_arts


def load_held_gut_unseen_books(tok, paths, d_c):
    """Load exact `held_gut_unseen_books` (427 passages from 162 unseen Gutenberg books) from Exp 257."""
    book_split = json.loads((EXP257_DIR / "held_gut_enlarged_book_split.json").read_text())
    unseen_idx = book_split["unseen_indices"]
    d_t = dict(np.load(paths["targets_npz"], allow_pickle=True))
    fit_idx, _ = rec.select_stratified_indices(d_t["tr_domains"], n_fit=1200, seed=2026)
    raw_sets, _ = ex.build_enlarged_eval_sets(tok, paths, d_t, d_c, fit_idx)
    enl_seqs = raw_sets["held_gut_enlarged"][0]
    unseen_seqs = [enl_seqs[i] for i in unseen_idx]
    return unseen_seqs, list(range(len(unseen_seqs)))


# ==============================================================================
# Unified Wrapper Management (Stage 1 ToggleLoRALinear vs Exp 257 LoRALinearWrap)
# ==============================================================================
def attach_exp257_wrappers(model, rank=24):
    wrappers = []
    for li in rec.ACTIVE_LAYERS:
        layer = model.model.layers[li]
        for mname, parent, attr in (("o_proj", layer.self_attn, "o_proj"), ("down_proj", layer.mlp, "down_proj")):
            w = rec.LoRALinearWrap(getattr(parent, attr), r=rank, alpha=float(rank))
            setattr(parent, attr, w)
            wrappers.append((f"L{li}.{mname}", li, parent, attr, w))
    return wrappers


def detach_wrappers(wrappers):
    for _, _, parent, attr, w in wrappers:
        setattr(parent, attr, w.base)


def load_exp257_state(wrappers, state_dict, dev, cond: str):
    assert cond in ("a_all_on", "b_zero_L15_20")
    with torch.no_grad():
        for tag, li, _, _, w in wrappers:
            st = state_dict[tag]
            w.lora_A.copy_(st["lora_A"].to(dev))
            w.lora_B.copy_(st["lora_B"].to(dev))
            w.scale = float(st["scale"])
            w.active = True if cond == "a_all_on" else bool(li <= 14)


@torch.no_grad()
def verify_exp257_toggle_guard(model, wrappers, guard_tuple, dev, label=""):
    """Verify Exp 257 LoRALinearWrap (.active) all-OFF matches unwrapped base and all-ON has KL > 0."""
    model.eval()
    inp_cpu, attn_cpu, base_lg_cpu = guard_tuple
    inp, attn, base_lg = inp_cpu.to(dev), attn_cpu.to(dev), base_lg_cpu.to(dev)
    mask = attn.bool()
    lp_b = F.log_softmax(base_lg[mask], dim=-1)
    p_b = lp_b.exp()

    saved_active = [w.active for _, _, _, _, w in wrappers]
    for _, _, _, _, w in wrappers:
        w.active = False
    off_lg = model(input_ids=inp, attention_mask=attn, use_cache=False).logits.float()
    max_diff = float((off_lg[mask] - base_lg[mask]).abs().max().item())
    kl_off = float((p_b * (lp_b - F.log_softmax(off_lg[mask], dim=-1))).sum(dim=-1).mean().item())
    assert max_diff < 1e-5 and abs(kl_off) < 1e-10, f"[EXP257_GUARD FAIL:{label}] diff={max_diff} kl_off={kl_off}"

    for (_, _, _, _, w), act in zip(wrappers, saved_active):
        w.active = act
    on_lg = model(input_ids=inp, attention_mask=attn, use_cache=False).logits.float()
    kl_on = float((p_b * (lp_b - F.log_softmax(on_lg[mask], dim=-1))).sum(dim=-1).mean().item())
    assert kl_on > 1e-8, f"[EXP257_GUARD FAIL:{label}] kl_on={kl_on}"
    del inp, attn, base_lg, off_lg, on_lg, lp_b, p_b
    torch.cuda.empty_cache()
    print(f"[EXP257_GUARD PASS:{label}] off_max_diff={max_diff:.2e} kl_on={kl_on:.6f}", flush=True)
    return {"verified": True, "label": label, "off_max_abs_diff": float(f"{max_diff:.3e}"), "on_kl": round(kl_on, 8)}


# ==============================================================================
# PART 1: Fresh Readout (Tuned-Lens Style) at L8, L14, L20
# ==============================================================================
@torch.no_grad()
def extract_layer_states_for_seqs(model, seqs, layers, pad_id, dev, batch_size=8, return_targets=True):
    """Extract residual stream states after each layer in `layers` for positions 0..len(seq)-2 (aligned with
    next-token targets ids[1:]), returning CPU float16 tensors concatenated across sequences + offsets."""
    model.eval()
    cap = {}
    hks = [
        model.model.layers[li].register_forward_hook(
            lambda _m, _i, out, idx=li: cap.__setitem__(idx, out[0] if isinstance(out, tuple) else out)
        )
        for li in layers
    ]
    bufs = {li: [] for li in layers}
    tgts = []
    lens = []
    try:
        for s0 in range(0, len(seqs), batch_size):
            batch = seqs[s0 : s0 + batch_size]
            ml = max(len(x) for x in batch)
            inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
            attn = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
            for bi, ids in enumerate(batch):
                inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
                attn[bi, : len(ids)] = 1
            cap.clear()
            _ = model.model(input_ids=inp, attention_mask=attn, use_cache=False)
            for bi, ids in enumerate(batch):
                L = len(ids) - 1
                lens.append(L)
                if return_targets:
                    tgts.append(torch.tensor(ids[1:], dtype=torch.long))
                for li in layers:
                    bufs[li].append(cap[li][bi, :L].to(dtype=torch.float16).cpu())
            del inp, attn
    finally:
        for h in hks:
            h.remove()
    torch.cuda.empty_cache()
    out_h = {li: torch.cat(bufs[li], dim=0) for li in layers}
    out_y = torch.cat(tgts, dim=0) if return_targets else None
    offs = np.zeros(len(lens) + 1, dtype=np.int64)
    offs[1:] = np.cumsum(lens)
    return out_h, out_y, offs


def fit_tuned_lens_affine_2fold(H_cpu: torch.Tensor, Y_cpu: torch.Tensor, offs: np.ndarray, norm_fn, lm_head, dev):
    """Fit 2-fold-by-article tuned-lens affine map `h' = h + A h + b` -> frozen `norm_fn` -> frozen `lm_head`
    with IDENTICAL capacity, initialization (zero -> logit lens), LR schedule, steps, and batch order."""
    d = int(H_cpu.shape[1])
    n_art = len(offs) - 1
    H_gpu = H_cpu.to(dev, dtype=torch.float32)
    Y_gpu = Y_cpu.to(dev, dtype=torch.long)

    # Build article-level fold masks (fold 0 = even articles, fold 1 = odd articles)
    tok_fold = np.empty(int(offs[-1]), dtype=np.int8)
    for ai in range(n_art):
        tok_fold[offs[ai] : offs[ai + 1]] = ai % 2

    translators = []
    oof_item_nll = np.zeros(n_art, dtype=np.float64)
    oof_item_tok = np.diff(offs)

    for f in (0, 1):
        tr_idx = torch.from_numpy(np.where(tok_fold != f)[0]).to(dev, dtype=torch.long)
        n_tr = int(tr_idx.numel())

        # Exact zero initialization -> starts at logit lens identity map!
        trans = nn.Linear(d, d, bias=True, device=dev, dtype=torch.float32)
        nn.init.zeros_(trans.weight)
        nn.init.zeros_(trans.bias)
        opt = torch.optim.AdamW(trans.parameters(), lr=READOUT_LR, weight_decay=READOUT_WD, betas=(0.9, 0.95))

        # Deterministic identical batch order across EVERY arm for fold f!
        gen = torch.Generator(device=dev)
        gen.manual_seed(READOUT_SEED + 100 * f)

        trans.train()
        for step in range(1, READOUT_STEPS + 1):
            frac = (step - 1) / max(1, READOUT_STEPS - 1)
            lr_mul = min(1.0, step / 10.0) * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            opt.param_groups[0]["lr"] = READOUT_LR * lr_mul
            opt.zero_grad(set_to_none=True)

            pick = tr_idx[torch.randint(0, n_tr, (READOUT_BATCH_TOK,), generator=gen, device=dev)]
            hb = H_gpu[pick]
            yb = Y_gpu[pick]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hp = hb + trans(hb)
                lg = lm_head(norm_fn(hp))
            loss = F.cross_entropy(lg.float(), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trans.parameters(), 1.0)
            opt.step()

        trans.eval()
        # Exact FP32 OOF neutral NLL on held-out fold f articles
        with torch.no_grad():
            for ai in range(f, n_art, 2):
                a0, a1 = int(offs[ai]), int(offs[ai + 1])
                ha = H_gpu[a0:a1]
                ya = Y_gpu[a0:a1]
                lg = lm_head(norm_fn(ha + trans(ha))).float()
                oof_item_nll[ai] = float(F.cross_entropy(lg, ya, reduction="sum").item())

        translators.append({"W": trans.weight.detach().cpu().clone(), "b": trans.bias.detach().cpu().clone()})
        del trans, opt

    del H_gpu, Y_gpu
    torch.cuda.empty_cache()
    oof_nll = round(float(oof_item_nll.sum() / max(1, int(oof_item_tok.sum()))), 6)
    return translators, oof_nll


@torch.no_grad()
def score_readout_and_full_on_set_fp32(
    model, seqs, groups, translators_by_layer: dict, layers, pad_id, dev, batch_size=4, chunk_tok=64
):
    """ONE exact FP32 forward pass over an eval set simultaneously scoring:
       - full model output (`L27_full`)
       - 2-fold tuned-lens readouts at each layer in `layers` (averaging fold-0 & fold-1 per-item NLL grids
         so every item is scored strictly out-of-sample with minimal readout variance!).
    Returns dict[layer_key -> {nll_T1, cv2_nll, cv2_T, item_raw_sum, item_cv2_sum, item_tok}]."""
    model.eval()
    norm_fn = model.model.norm
    lm_head = model.lm_head

    # Move 2 fold translators per layer to GPU once
    t_gpu = {
        li: [(d["W"].to(dev, dtype=torch.float32), d["b"].to(dev, dtype=torch.float32)) for d in translators_by_layer[li]]
        for li in layers
    }
    keys = [f"L{li}" for li in layers] + ["L27_full"]
    uniq_g = sorted(set(groups))
    g_to_i = {g: i for i, g in enumerate(uniq_g)}
    n_items = len(uniq_g)
    nT = len(T_GRID)
    inv_t = torch.tensor([1.0 / float(T) for T in T_GRID], dtype=torch.float32, device=dev)

    # For layer readouts, store per-fold grids (2, n_items, nT) so cv2 picks fold-specific T*, then average folds!
    nll_layer_f = {li: np.zeros((2, n_items, nT), dtype=np.float64) for li in layers}
    nll_full = np.zeros((n_items, nT), dtype=np.float64)
    item_tok = np.zeros(n_items, dtype=np.int64)

    cap = {}
    hks = [
        model.model.layers[li].register_forward_hook(
            lambda _m, _i, out, idx=li: cap.__setitem__(idx, out[0] if isinstance(out, tuple) else out)
        )
        for li in layers
    ]

    def _accum_tgrid(lg: torch.Tensor, tgt: torch.Tensor) -> np.ndarray:
        L = int(lg.shape[0])
        acc = np.zeros(nT, dtype=np.float64)
        for c0 in range(0, L, chunk_tok):
            c1 = min(L, c0 + chunk_tok)
            sl = lg[c0:c1]
            tg = sl.gather(1, tgt[c0:c1].unsqueeze(1)).squeeze(1)
            mx = sl.max(dim=-1, keepdim=True).values
            sh = sl - mx
            tgs = tg - mx.squeeze(-1)
            for ti in range(nT):
                it = inv_t[ti]
                acc[ti] += float((torch.log(torch.exp(sh * it).sum(dim=-1)) - tgs * it).sum().item())
        return acc

    try:
        for s0 in range(0, len(seqs), batch_size):
            batch = seqs[s0 : s0 + batch_size]
            b_g = groups[s0 : s0 + batch_size]
            ml = max(len(x) for x in batch)
            inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
            attn = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
            for bi, ids in enumerate(batch):
                inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
                attn[bi, : len(ids)] = 1
            cap.clear()
            lg_full = model(input_ids=inp, attention_mask=attn, use_cache=False).logits
            for bi, (ids, grp) in enumerate(zip(batch, b_g)):
                L = len(ids) - 1
                gi = g_to_i[grp]
                tgt = inp[bi, 1 : L + 1]
                item_tok[gi] += L
                nll_full[gi] += _accum_tgrid(lg_full[bi, :L].float(), tgt)
                for li in layers:
                    hl = cap[li][bi, :L].float()
                    for fi, (W, b) in enumerate(t_gpu[li]):
                        hp = hl + F.linear(hl, W, b)
                        lg_l = lm_head(norm_fn(hp)).float()
                        nll_layer_f[li][fi, gi] += _accum_tgrid(lg_l, tgt)
                        del hp, lg_l
                    del hl
            del lg_full, inp, attn
    finally:
        for h in hks:
            h.remove()
    del t_gpu
    torch.cuda.empty_cache()

    def _finalize_grid(mat: np.ndarray):
        folds = np.array([i % 2 for i in range(n_items)], dtype=np.int32)
        tot_tok = int(item_tok.sum())
        raw_s = mat[:, T1_IDX]
        cv2_s = np.zeros(n_items, dtype=np.float64)
        cv2_T = []
        for f in (0, 1):
            tr_m, te_m = folds != f, folds == f
            ti = int(np.argmin(mat[tr_m].sum(axis=0) / max(1, int(item_tok[tr_m].sum()))))
            cv2_T.append(T_GRID[ti])
            cv2_s[te_m] = mat[te_m, ti]
        return {
            "nll_T1": round(float(raw_s.sum() / max(1, tot_tok)), 6),
            "cv2_nll": round(float(cv2_s.sum() / max(1, tot_tok)), 6),
            "cv2_T": cv2_T,
            "n_items": int(n_items),
            "n_tokens": tot_tok,
            "item_raw_sum": raw_s.tolist(),
            "item_cv2_sum": cv2_s.tolist(),
            "item_tok": item_tok.tolist(),
        }

    out = {"L27_full": _finalize_grid(nll_full)}
    for li in layers:
        r0 = _finalize_grid(nll_layer_f[li][0])
        r1 = _finalize_grid(nll_layer_f[li][1])
        avg_raw = [0.5 * (a + b) for a, b in zip(r0["item_raw_sum"], r1["item_raw_sum"])]
        avg_cv2 = [0.5 * (a + b) for a, b in zip(r0["item_cv2_sum"], r1["item_cv2_sum"])]
        tot_tok = int(item_tok.sum())
        out[f"L{li}"] = {
            "nll_T1": round(float(sum(avg_raw) / max(1, tot_tok)), 6),
            "cv2_nll": round(float(sum(avg_cv2) / max(1, tot_tok)), 6),
            "cv2_T_fold0": r0["cv2_T"],
            "cv2_T_fold1": r1["cv2_T"],
            "n_items": int(n_items),
            "n_tokens": tot_tok,
            "item_raw_sum": avg_raw,
            "item_cv2_sum": avg_cv2,
            "item_tok": item_tok.tolist(),
        }
    return out


# ==============================================================================
# PART 2: Deterministic Linguistic + Discourse Probing Datasets & Control Tasks
# ==============================================================================
def classify_word_pos(word_raw: str, prev_sent_end: bool) -> int:
    """Deterministic 6-class coarse English POS:
       0=FUNC, 1=PRON, 2=AUX, 3=VERB, 4=ADJ_ADV, 5=NOUN_PROPN."""
    w = re.sub(r"^[^A-Za-z]+|[^A-Za-z']+$", "", word_raw)
    if not w:
        return 5
    wl = w.lower()
    if wl in POS_PRON:
        return 1
    if wl in POS_AUX:
        return 2
    if wl in POS_FUNC:
        return 0
    if (not prev_sent_end) and len(w) >= 3 and w[0].isupper() and any(c.islower() for c in w[1:]) and w not in s1.CAP_STOP:
        return 5  # proper noun
    if wl in POS_COMMON_VERBS:
        return 3
    if wl in POS_COMMON_ADJ_ADV:
        return 4
    # Productive English morphological suffixes
    if len(wl) >= 5:
        if wl.endswith(("tion", "sion", "ment", "ness", "ity", "ship", "hood", "ance", "ence", "ism", "ist")):
            return 5
        if wl.endswith(("ly", "ous", "ful", "less", "able", "ible", "ive", "ish", "ic")):
            return 4
        if wl.endswith(("ing", "ed", "ize", "ise", "ify", "ate")):
            return 3
    return 5


def build_probe_annotations(tok, seqs, set_name: str, include_topk_entity: bool = False):
    """Build deterministic token-aligned probe datasets + Hewitt & Liang (2019) word-type control labels
    for all 4 probing tasks across a list of passages `seqs`."""
    tok_cache = {}
    def dec(tid: int) -> str:
        if tid not in tok_cache:
            tok_cache[tid] = tok.decode([tid], clean_up_tokenization_spaces=False)
        return tok_cache[tid]

    # Collect per-task lists of (global_pos_idx, item_idx, label, type_key)
    clause_pts, quote_pts, pos_pts, rement_pts, ent_cand = [], [], [], [], []
    ent_counts = Counter()

    g_off = 0
    for pi, ids in enumerate(seqs):
        L = len(ids) - 1  # state index t in 0..L-1 corresponds to token ids[t]
        strs = [dec(int(tid)) for tid in ids]
        # Track quote state across characters of the passage
        in_quote = False
        quote_at_tok = []
        for t in range(L):
            s = strs[t]
            is_q_tok = any(ch in ('"', "\u201c", "\u201d") for ch in s)
            quote_at_tok.append((in_quote, is_q_tok))
            for ch in s:
                if ch == "\u201c":
                    in_quote = True
                elif ch == "\u201d":
                    in_quote = False
                elif ch == '"':
                    in_quote = not in_quote

        # Task 1 (clause_boundary) & Task 2 (quote_speech_span) at non-punct/alnum tokens
        for t in range(L - 1):
            s_cur = strs[t]
            if not any(c.isalnum() for c in s_cur):
                continue
            # Look at immediate next non-whitespace character in strs[t+1]
            s_nxt = strs[t + 1].lstrip()
            is_bnd = 1 if (len(s_nxt) > 0 and s_nxt[0] in (",", ";", ":", "\u2014", "-", ".", "!", "?")) else 0
            clause_pts.append((g_off + t, pi, is_bnd, int(ids[t])))

            iq, is_qt = quote_at_tok[t]
            if not is_qt:
                quote_pts.append((g_off + t, pi, 1 if iq else 0, int(ids[t])))

        # Reconstruct full words across subwords for Task 3 (POS) & Task 4 (entity_mention_identity)
        seen_entities = set()
        pos = 0
        while pos < L:
            s_cur = strs[pos]
            if pos == 0 or (len(s_cur) > 0 and (s_cur[0].isspace() or unicodedata.category(s_cur[0])[0] == "P")):
                end = pos + 1
                while end < L:
                    nxt = strs[end]
                    if len(nxt) > 0 and (not nxt[0].isspace()) and re.match(r"^[A-Za-z']+$", nxt):
                        end += 1
                    else:
                        break
                full_w = "".join(strs[k] for k in range(pos, end)).strip()
                core = re.sub(r"^[^A-Za-z]+|[^A-Za-z']+$", "", full_w)
                prev_end = (pos == 0) or bool(re.search(r"[.!?\n\"\u201c\u201d]\s*$", strs[pos - 1]))
                if len(core) >= 2 and core.isalpha():
                    w_end_tok = end - 1
                    y_pos = classify_word_pos(core, prev_end)
                    pos_pts.append((g_off + w_end_tok, pi, y_pos, core.lower()))

                    # Mid-sentence capitalized entity mention (exact Stage 1 CAP_STOP convention)
                    if (
                        (not prev_end)
                        and len(core) >= 3
                        and core[0].isupper()
                        and any(c.islower() for c in core[1:])
                        and core not in s1.CAP_STOP
                    ):
                        el = core.lower()
                        is_re = 1 if el in seen_entities else 0
                        seen_entities.add(el)
                        rement_pts.append((g_off + w_end_tok, pi, is_re, el))
                        ent_counts[el] += 1
                        if pos >= 1:
                            ent_cand.append((g_off + (pos - 1), pi, el, int(ids[pos - 1])))
                pos = end
            else:
                pos += 1
        g_off += L

    def _pack_task(pts, task_name: str, n_classes: int):
        idx = np.array([p[0] for p in pts], dtype=np.int64)
        itm = np.array([p[1] for p in pts], dtype=np.int32)
        y_real = np.array([p[2] for p in pts], dtype=np.int64)
        # Empirical class distribution for Hewitt & Liang control-task random word-type assignment
        counts = np.bincount(y_real, minlength=n_classes).astype(np.float64)
        probs = counts / max(1.0, counts.sum())
        cdf = np.cumsum(probs)
        y_ctrl = np.empty_like(y_real)
        for i, (_, _, _, tkey) in enumerate(pts):
            u = stable_hash_float(f"hl_ctrl:{set_name}:{task_name}:{tkey}")
            y_ctrl[i] = int(np.searchsorted(cdf, u, side="right"))
            if y_ctrl[i] >= n_classes:
                y_ctrl[i] = n_classes - 1
        return {
            "idx": idx,
            "item": itm,
            "y_real": y_real,
            "y_ctrl": y_ctrl,
            "n_classes": int(n_classes),
            "n_examples": int(len(idx)),
            "class_counts": [int(c) for c in counts],
        }

    tasks = {
        "clause_boundary": _pack_task(clause_pts, "clause_boundary", 2),
        "quote_speech_span": _pack_task(quote_pts, "quote_speech_span", 2),
        "part_of_speech": _pack_task(pos_pts, "part_of_speech", len(POS_NAMES)),
        "entity_remention_id": _pack_task(rement_pts, "entity_remention_id", 2),
    }

    if include_topk_entity:
        top12 = [w for w, cnt in ent_counts.most_common(12) if cnt >= 15]
        if len(top12) >= 4:
            e_map = {w: i for i, w in enumerate(top12)}
            topk_pts = [(gpos, pi, e_map[el], prev_tid) for (gpos, pi, el, prev_tid) in ent_cand if el in e_map]
            tasks["entity_topK_next_id"] = _pack_task(topk_pts, "entity_topK_next_id", len(top12))
            tasks["entity_topK_next_id"]["entities"] = top12

    for tn, td in tasks.items():
        print(
            f"[PROBE_DATA {set_name:22s} {tn:20s}] n={td['n_examples']} K={td['n_classes']} counts={td['class_counts']}",
            flush=True,
        )
    return tasks


def fit_eval_linear_probe_2fold(H_cpu: torch.Tensor, task_d: dict, dev, n_items: int):
    """Fit 2-fold-by-passage L2-regularized linear logistic probe on standardized states for BOTH real labels
    and Hewitt & Liang random-label control task. Returns overall OOF accuracy, macro-F1, NLL, selectivity,
    and per-item correct/count arrays for 10k passage-grouped paired bootstrap CIs."""
    idx = task_d["idx"]
    itm = task_d["item"]
    K = int(task_d["n_classes"])
    X_all = H_cpu[idx].to(dev, dtype=torch.float32)  # (N, 1024)
    folds = itm % 2

    def _run_one(y_np: np.ndarray, seed_off: int):
        Y_all = torch.from_numpy(y_np).to(dev, dtype=torch.long)
        preds = np.empty(len(y_np), dtype=np.int64)
        nlls = np.empty(len(y_np), dtype=np.float64)
        for f in (0, 1):
            tr_m = folds != f
            te_m = folds == f
            tr_i = torch.from_numpy(np.where(tr_m)[0]).to(dev, dtype=torch.long)
            te_i = torch.from_numpy(np.where(te_m)[0]).to(dev, dtype=torch.long)

            Xtr = X_all[tr_i]
            mu = Xtr.mean(dim=0, keepdim=True)
            sd = Xtr.std(dim=0, keepdim=True).clamp_min(1e-5)
            Xtr_n = (Xtr - mu) / sd
            Xte_n = (X_all[te_i] - mu) / sd
            Ytr = Y_all[tr_i]
            Yte = Y_all[te_i]

            torch.manual_seed(PROBE_SEED + seed_off + 10 * f)
            head = nn.Linear(Xtr_n.shape[1], K, bias=True, device=dev, dtype=torch.float32)
            opt = torch.optim.AdamW(head.parameters(), lr=PROBE_LR, weight_decay=PROBE_WD)
            for step in range(1, PROBE_STEPS + 1):
                frac = (step - 1) / max(1, PROBE_STEPS - 1)
                opt.param_groups[0]["lr"] = PROBE_LR * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(head(Xtr_n), Ytr)
                loss.backward()
                opt.step()

            with torch.no_grad():
                lg = head(Xte_n)
                preds[te_m] = lg.argmax(dim=-1).cpu().numpy()
                nlls[te_m] = F.cross_entropy(lg, Yte, reduction="none").cpu().numpy()
            del head, opt, Xtr, Xtr_n, Xte_n

        corr = (preds == y_np).astype(np.float64)
        acc = float(corr.mean())
        nll = float(nlls.mean())
        # Macro-F1
        f1s = []
        for c in range(K):
            tp = float(np.sum((preds == c) & (y_np == c)))
            fp = float(np.sum((preds == c) & (y_np != c)))
            fn = float(np.sum((preds != c) & (y_np == c)))
            f1s.append((2.0 * tp) / max(1e-12, 2.0 * tp + fp + fn))
        mf1 = float(np.mean(f1s))

        # Per-passage sums for exact passage-grouped bootstrap CIs
        item_corr = np.bincount(itm, weights=corr, minlength=n_items)
        item_nll = np.bincount(itm, weights=nlls, minlength=n_items)
        item_cnt = np.bincount(itm, minlength=n_items).astype(np.float64)
        return {
            "acc": round(acc, 6),
            "macro_f1": round(mf1, 6),
            "nll": round(nll, 6),
            "item_corr": item_corr.tolist(),
            "item_nll": item_nll.tolist(),
            "item_cnt": item_cnt.tolist(),
        }

    real_r = _run_one(task_d["y_real"], seed_off=0)
    ctrl_r = _run_one(task_d["y_ctrl"], seed_off=1000)
    del X_all
    torch.cuda.empty_cache()

    sel_item_corr = [r - c for r, c in zip(real_r["item_corr"], ctrl_r["item_corr"])]
    sel_item_nll = [c - r for r, c in zip(real_r["item_nll"], ctrl_r["item_nll"])]  # positive = real has lower NLL than control
    return {
        "real": real_r,
        "control": ctrl_r,
        "selectivity_acc": round(real_r["acc"] - ctrl_r["acc"], 6),
        "selectivity_macro_f1": round(real_r["macro_f1"] - ctrl_r["macro_f1"], 6),
        "selectivity_nll_gain": round(ctrl_r["nll"] - real_r["nll"], 6),
        "sel_item_corr": sel_item_corr,
        "sel_item_nll": sel_item_nll,
        "item_cnt": real_r["item_cnt"],
    }


# ==============================================================================
# PART 3: L15..27 Neutral-Text Unlock Test
# ==============================================================================
def build_fixed_neutral_batches(tok, articles: list, seed: int):
    """Build exact deterministic sequence of neutral-text batches (UNLOCK_STEPS x UNLOCK_BATCH) for `seed`."""
    seqs = []
    for art in articles:
        ids = tok.encode(art, add_special_tokens=False)[:UNLOCK_MAX_LEN]
        if len(ids) >= 32:
            seqs.append(ids)
    rng = np.random.default_rng(seed + 7777)
    perm = rng.permutation(len(seqs))
    cur = 0
    batches = []
    for _ in range(UNLOCK_STEPS):
        b = []
        while len(b) < UNLOCK_BATCH:
            if cur >= len(perm):
                perm, cur = rng.permutation(len(seqs)), 0
            b.append(seqs[int(perm[cur])])
            cur += 1
        batches.append(b)
    return batches


def train_unlock_L15_27_neutral_ce(model, s1_state_or_none, batches, pad_id, dev, seed: int):
    """Freeze L0..14 (WITH Stage 1 L2..14 adapters active if provided; OFF if base), keep L15..27 at exact base,
    attach fresh identical-init r=16 LoRA on L15..27, train plain CE on fixed `batches`."""
    t0 = time.time()
    for prm in model.parameters():
        prm.requires_grad_(False)

    # 1. Attach frozen L2..14 adapters (if non-base)
    frozen_low = []
    if s1_state_or_none is not None:
        for li in range(2, 15):
            layer = model.model.layers[li]
            for mname, parent, attr in (("o_proj", layer.self_attn, "o_proj"), ("down_proj", layer.mlp, "down_proj")):
                tag = f"L{li}.{mname}"
                w = p2.ToggleLoRALinear(getattr(parent, attr), r=16, alpha=16.0)
                with torch.no_grad():
                    w.lora_A.copy_(s1_state_or_none[tag]["lora_A"].to(dev))
                    w.lora_B.copy_(s1_state_or_none[tag]["lora_B"].to(dev))
                    w.scale = float(s1_state_or_none[tag]["scale"])
                    w.enabled = True
                w.lora_A.requires_grad_(False)
                w.lora_B.requires_grad_(False)
                setattr(parent, attr, w)
                frozen_low.append((tag, li, parent, attr, w))

    # 2. Attach fresh r=16 LoRA on L15..27 with BIT-IDENTICAL init across base, pure_jpl, pure_shuf for `seed`!
    torch.manual_seed(seed + 9000)
    np.random.seed(seed + 9000)
    random.seed(seed + 9000)
    train_hi, train_params = [], []
    for li in UNLOCK_LAYERS:
        layer = model.model.layers[li]
        for mname, parent, attr in (("o_proj", layer.self_attn, "o_proj"), ("down_proj", layer.mlp, "down_proj")):
            w = p2.ToggleLoRALinear(getattr(parent, attr), r=16, alpha=16.0)
            w.enabled = True
            setattr(parent, attr, w)
            train_hi.append((f"L{li}.{mname}", li, parent, attr, w))
            train_params.extend([w.lora_A, w.lora_B])
    n_train_params = int(sum(p.numel() for p in train_params))

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    opt = torch.optim.AdamW(train_params, lr=UNLOCK_LR, weight_decay=UNLOCK_WD, betas=(0.9, 0.95))
    tokens_seen = 0
    ce_first = ce_last = None

    try:
        model.train()
        for step, batch in enumerate(batches, start=1):
            frac = (step - 1) / max(1, UNLOCK_STEPS - 1)
            lr_mul = min(1.0, step / 4.0) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            opt.param_groups[0]["lr"] = UNLOCK_LR * lr_mul
            opt.zero_grad(set_to_none=True)

            ml = max(len(x) for x in batch)
            inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
            att = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
            lbl = torch.full((len(batch), ml), -100, dtype=torch.long, device=dev)
            for bi, ids in enumerate(batch):
                inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
                att[bi, : len(ids)] = 1
                lbl[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
                tokens_seen += len(ids)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(input_ids=inp, attention_mask=att, use_cache=False).logits
            loss = F.cross_entropy(lg[:, :-1, :].float().reshape(-1, lg.size(-1)), lbl[:, 1:].reshape(-1), ignore_index=-100)
            if step == 1:
                ce_first = round(float(loss.item()), 6)
            ce_last = round(float(loss.item()), 6)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            opt.step()
            del inp, att, lbl, lg

        peak_mb = round(float(torch.cuda.max_memory_allocated(dev) / 1e6), 2)
        # Pack combined L2..27 adapter state (frozen L2..14 [or zeros for base] + trained L15..27)
        full_state = {}
        fro_hi_sq = 0.0
        for li in range(2, 15):
            for mname in ("o_proj", "down_proj"):
                tag = f"L{li}.{mname}"
                if s1_state_or_none is not None:
                    full_state[tag] = {
                        "lora_A": s1_state_or_none[tag]["lora_A"].detach().cpu().clone(),
                        "lora_B": s1_state_or_none[tag]["lora_B"].detach().cpu().clone(),
                        "scale": float(s1_state_or_none[tag]["scale"]),
                    }
                else:
                    # Zero adapter on L2..14 for base_then_tuned so identical wrapper format loads cleanly
                    layer = model.model.layers[li]
                    base_lin = layer.self_attn.o_proj if mname == "o_proj" else layer.mlp.down_proj
                    full_state[tag] = {
                        "lora_A": torch.zeros((16, base_lin.in_features), dtype=torch.float32),
                        "lora_B": torch.zeros((base_lin.out_features, 16), dtype=torch.float32),
                        "scale": 1.0,
                    }
        for tag, _, _, _, w in train_hi:
            with torch.no_grad():
                dw = ((w.lora_B @ w.lora_A) * w.scale).detach().float()
                fro_hi_sq += float(torch.linalg.matrix_norm(dw).item() ** 2)
                full_state[tag] = {
                    "lora_A": w.lora_A.detach().cpu().clone(),
                    "lora_B": w.lora_B.detach().cpu().clone(),
                    "scale": float(w.scale),
                }
        diag = {
            "optimizer_steps": UNLOCK_STEPS,
            "tokens_seen": int(tokens_seen),
            "trainable_params_L15_27": n_train_params,
            "peak_gpu_mem_mb": peak_mb,
            "train_wall_sec": round(time.time() - t0, 3),
            "neutral_ce_step1": ce_first,
            "neutral_ce_final": ce_last,
            "fro_L15_27": round(math.sqrt(fro_hi_sq), 5),
        }
        return full_state, diag
    finally:
        detach_wrappers(train_hi)
        detach_wrappers(frozen_low)
        del train_hi, frozen_low, opt
        gc.collect()
        torch.cuda.empty_cache()


# ==============================================================================
# Statistical Helpers
# ==============================================================================
def dual_ci_nll(runs_a: list, runs_b: list, metric: str = "cv2"):
    """Paired 5-seed t-CI and 10k item-bootstrap 95% CI for `runs_a - runs_b` (or `runs_a - base_single`)."""
    scl_k = "cv2_nll" if metric == "cv2" else "nll_T1"
    sum_k = "item_cv2_sum" if metric == "cv2" else "item_raw_sum"
    if isinstance(runs_b, dict):
        b_list = [runs_b] * len(runs_a)
        b_sums = runs_b[sum_k]
        toks = runs_b["item_tok"]
    else:
        b_list = runs_b
        b_sums = [r[sum_k] for r in runs_b]
        toks = runs_b[0]["item_tok"]
    return {
        "mean_a": round(float(np.mean([r[scl_k] for r in runs_a])), 6),
        "mean_b": round(float(np.mean([r[scl_k] for r in b_list])), 6),
        "seed_ci": s1.sample_stats([a[scl_k] - b[scl_k] for a, b in zip(runs_a, b_list)]),
        "item_ci": s1.item_boot_nll([r[sum_k] for r in runs_a], b_sums, toks),
    }


def dual_ci_probe_metric(runs_a: list, base_r: dict, key: str):
    """Paired 5-seed t-CI and 10k passage-grouped paired bootstrap 95% CI for probe `arm - base`."""
    cnt = base_r["item_cnt"]
    if key == "real_acc":
        vals = [r["real"]["acc"] - base_r["real"]["acc"] for r in runs_a]
        ib = s1.item_boot_nll([r["real"]["item_corr"] for r in runs_a], base_r["real"]["item_corr"], cnt)
    elif key == "control_acc":
        vals = [r["control"]["acc"] - base_r["control"]["acc"] for r in runs_a]
        ib = s1.item_boot_nll([r["control"]["item_corr"] for r in runs_a], base_r["control"]["item_corr"], cnt)
    elif key == "selectivity_acc":
        vals = [r["selectivity_acc"] - base_r["selectivity_acc"] for r in runs_a]
        ib = s1.item_boot_nll([r["sel_item_corr"] for r in runs_a], base_r["sel_item_corr"], cnt)
    elif key == "selectivity_nll_gain":
        vals = [r["selectivity_nll_gain"] - base_r["selectivity_nll_gain"] for r in runs_a]
        ib = s1.item_boot_nll([r["sel_item_nll"] for r in runs_a], base_r["sel_item_nll"], cnt)
    elif key == "real_macro_f1":
        vals = [r["real"]["macro_f1"] - base_r["real"]["macro_f1"] for r in runs_a]
        return {"seed_ci": s1.sample_stats(vals)}
    elif key == "selectivity_macro_f1":
        vals = [r["selectivity_macro_f1"] - base_r["selectivity_macro_f1"] for r in runs_a]
        return {"seed_ci": s1.sample_stats(vals)}
    else:
        raise ValueError(key)
    return {"seed_ci": s1.sample_stats(vals), "item_ci": ib}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("all", "readout", "probes", "unlock"), default="all")
    args = ap.parse_args()
    t0 = time.time()

    s1_path = OUT_DIR / "phase_a_isolation_stage1_report.json"
    ref_path = OUT_DIR / "stage1_ref_cache.json"
    assert s1_path.exists() and ref_path.exists(), f"Requires completed Stage 1 report & ref cache in {OUT_DIR}!"
    ref = json.loads(ref_path.read_text())

    paths = ev.default_paths()
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(s1.MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    d_c = dict(np.load(EXP258_DIR / "targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
    d_m_eval = dict(np.load(CACHE / "targets_myth_epic_31b_gpa_gcca.npz", allow_pickle=True))
    sets = s1.load_all_5_sets(tok, base258.EXP257_DATA, paths["plato_dir"], d_c, d_m_eval)
    myth_views = s1.build_held_myth_views(tok, sets["held_myth"][0], d_m_eval)
    view_names = [vn for vn, _, _ in myth_views["views"]] + [sn for sn in sets if sn != "held_myth"]
    held_gut_unseen = load_held_gut_unseen_books(tok, paths, d_c)

    neutral_arts = load_or_fetch_wikitext2_train_articles(
        CACHE / "wikitext2_raw_train.json", base258.EXP257_DATA / "wikitext2_raw_test.json"
    )
    readout_fit_seqs = [
        tok.encode(art, add_special_tokens=False)[:READOUT_MAX_LEN]
        for art in neutral_arts[:READOUT_N_ARTICLES]
    ]
    readout_fit_seqs = [s for s in readout_fit_seqs if len(s) >= 16]
    unlock_neutral_arts = neutral_arts[UNLOCK_ART_START:UNLOCK_ART_END]

    # Eval sets for Part 1
    p1_eval_sets = {
        "held_myth": sets["held_myth"],
        "held_gut_unseen_books": held_gut_unseen,
        "wikitext2": sets["wikitext2"],
        "code_eval": sets["code_eval"],
    }
    # Eval sets for Part 2 probes
    p2_probe_sets = {
        "held_myth": sets["held_myth"][0],
        "held_gut_unseen_books": held_gut_unseen[0],
    }

    model = AutoModelForCausalLM.from_pretrained(s1.MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()
    guard_tuple = s1.capture_unwrapped_guard_logits(model, sets["held_myth"][0], pad_id, dev)

    # Pre-build probe annotations once (CPU, deterministic)
    probe_annots = None
    if args.part in ("all", "probes"):
        probe_annots = {
            "held_myth": build_probe_annotations(tok, p2_probe_sets["held_myth"], "held_myth", include_topk_entity=True),
            "held_gut_unseen_books": build_probe_annotations(
                tok, p2_probe_sets["held_gut_unseen_books"], "held_gut_unseen_books", include_topk_entity=False
            ),
        }

    # All arms for Parts 1 & 2 (always keeping Exp 257 a_all_on [as trained] beside b_zero_L15_20 [post hoc]!)
    MID_ARMS = (
        ("pure_jpl_all4_mega_4d", "s1", "pure_jpl_all4_mega_4d", "full"),
        ("pure_shuf_all4_mega_4d", "s1", "pure_shuf_all4_mega_4d", "full"),
        ("plain_ce_all4_norm054_matched", "s1", "plain_ce_all4_norm054_matched", "full"),
        ("exp257_true_a_all_on", "e257", "true_stratified_r3", "a_all_on"),
        ("exp257_true_b_zero_L15_20", "e257", "true_stratified_r3", "b_zero_L15_20"),
        ("exp257_shuf_a_all_on", "e257", "shuffle_within_domain", "a_all_on"),
        ("exp257_shuf_b_zero_L15_20", "e257", "shuffle_within_domain", "b_zero_L15_20"),
    )

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "part_requested": args.part,
        "probe_layers": list(PROBE_LAYERS),
        "stage1_module_sha256": hashlib.sha256(Path(s1.__file__).read_bytes()).hexdigest(),
        "neutral_corpus": {
            "source": "Salesforce/wikitext wikitext-2-raw-v1 train split (zero title overlap with wt2_test)",
            "part1_readout_articles": f"0..{READOUT_N_ARTICLES-1} ({len(readout_fit_seqs)} seqs <= {READOUT_MAX_LEN} tok)",
            "part3_unlock_articles": f"{UNLOCK_ART_START}..{UNLOCK_ART_END-1} ({len(unlock_neutral_arts)} articles)",
        },
        "toggle_guards": {},
    }

    # ==========================================================================
    # RUN PARTS 1 & 2 (sharing model state loading & toggle guards)
    # ==========================================================================
    if args.part in ("all", "readout", "probes"):
        do_p1 = args.part in ("all", "readout")
        do_p2 = args.part in ("all", "probes")

        def _eval_current_model_state(label: str, reuse_L8_14_trans=None, reuse_L8_14_probes=None):
            res_p1, res_p2 = None, None
            trans_out = {}
            probes_out = {}
            if do_p1:
                fit_layers = [20] if reuse_L8_14_trans is not None else list(PROBE_LAYERS)
                H_fit, Y_fit, offs_fit = extract_layer_states_for_seqs(
                    model, readout_fit_seqs, fit_layers, pad_id, dev, batch_size=8, return_targets=True
                )
                oof_neutral = {}
                for li in PROBE_LAYERS:
                    if reuse_L8_14_trans is not None and li in (8, 14):
                        trans_out[li] = reuse_L8_14_trans["trans"][li]
                        oof_neutral[f"L{li}"] = reuse_L8_14_trans["oof_neutral"][f"L{li}"]
                    else:
                        tr_l, oof_l = fit_tuned_lens_affine_2fold(
                            H_fit[li], Y_fit, offs_fit, model.model.norm, model.lm_head, dev
                        )
                        trans_out[li] = tr_l
                        oof_neutral[f"L{li}"] = oof_l
                del H_fit, Y_fit
                by_set = {}
                score_layers = [20] if reuse_L8_14_trans is not None else list(PROBE_LAYERS)
                for sn, (sq, gr) in p1_eval_sets.items():
                    sc_r = score_readout_and_full_on_set_fp32(
                        model, sq, gr, trans_out, score_layers, pad_id, dev, batch_size=4
                    )
                    if reuse_L8_14_trans is not None:
                        for lk in ("L8", "L14"):
                            sc_r[lk] = reuse_L8_14_trans["by_set"][sn][lk]
                    by_set[sn] = sc_r
                res_p1 = {"oof_neutral_fit_nll": oof_neutral, "by_set": by_set}
                print(
                    f"[P1:READOUT {label:32s}] myth cv2 L8/14/20/27="
                    f"{by_set['held_myth']['L8']['cv2_nll']:.4f}/"
                    f"{by_set['held_myth']['L14']['cv2_nll']:.4f}/"
                    f"{by_set['held_myth']['L20']['cv2_nll']:.4f}/"
                    f"{by_set['held_myth']['L27_full']['cv2_nll']:.4f} | "
                    f"gut L20/27={by_set['held_gut_unseen_books']['L20']['cv2_nll']:.4f}/"
                    f"{by_set['held_gut_unseen_books']['L27_full']['cv2_nll']:.4f}",
                    flush=True,
                )

            if do_p2:
                p_layers = [20] if reuse_L8_14_probes is not None else list(PROBE_LAYERS)
                for sn, sq in p2_probe_sets.items():
                    probes_out[sn] = {}
                    H_p, _, _ = extract_layer_states_for_seqs(
                        model, sq, p_layers, pad_id, dev, batch_size=8, return_targets=False
                    )
                    n_it = len(sq)
                    for li in PROBE_LAYERS:
                        lk = f"L{li}"
                        if reuse_L8_14_probes is not None and li in (8, 14):
                            probes_out[sn][lk] = reuse_L8_14_probes[sn][lk]
                        else:
                            probes_out[sn][lk] = {}
                            for tn, td in probe_annots[sn].items():
                                probes_out[sn][lk][tn] = fit_eval_linear_probe_2fold(H_p[li], td, dev, n_it)
                    del H_p
                res_p2 = probes_out
                m14 = res_p2["held_myth"]["L14"]
                print(
                    f"[P2:PROBES  {label:32s}] myth L14 sel_acc clause={m14['clause_boundary']['selectivity_acc']:+.4f} "
                    f"quote={m14['quote_speech_span']['selectivity_acc']:+.4f} "
                    f"pos={m14['part_of_speech']['selectivity_acc']:+.4f} "
                    f"rement={m14['entity_remention_id']['selectivity_acc']:+.4f}",
                    flush=True,
                )

            return res_p1, res_p2, {
                "trans": trans_out,
                "oof_neutral": res_p1["oof_neutral_fit_nll"] if res_p1 else {},
                "by_set": res_p1["by_set"] if res_p1 else {},
            }

        # 1. Base (unwrapped, deterministic)
        base_p1, base_p2, _ = _eval_current_model_state("base")

        # 2. Stage 1 arms (pure_jpl, pure_shuf, plain_ce_norm054_matched)
        arm_p1 = {name: [] for name, _, _, _ in MID_ARMS}
        arm_p2 = {name: [] for name, _, _, _ in MID_ARMS}

        wrappers_s1 = s1.attach_lora_wrappers(model, rank=16)
        try:
            tg_s1 = None
            for aname, kind, file_stem, _ in MID_ARMS:
                if kind != "s1":
                    continue
                for sd in SEEDS:
                    st = torch.load(S1_ADAPTER_DIR / f"{file_stem}_s{sd}.pt", map_location="cpu", weights_only=True)
                    b_sc = s1.load_adapter_into_wrappers(wrappers_s1, st, dev)
                    if tg_s1 is None:
                        tg_s1 = s1.verify_lora_toggle_guard(model, wrappers_s1, b_sc, guard_tuple, dev, label=f"MID_S1:{aname}_s{sd}")
                        report["toggle_guards"]["stage1"] = tg_s1
                    r1, r2, _ = _eval_current_model_state(f"{aname}_s{sd}")
                    if do_p1:
                        arm_p1[aname].append(r1)
                    if do_p2:
                        arm_p2[aname].append(r2)
                    del st
        finally:
            detach_wrappers(wrappers_s1)

        # 3. Exp 257 arms (`a_all_on` [as trained] AND `b_zero_L15_20` [post hoc])
        wrappers_e257 = attach_exp257_wrappers(model, rank=24)
        e257_L8_14_identity_verified = False
        try:
            tg_e257 = None
            for base_arm, file_stem in (("exp257_true", "true_stratified_r3"), ("exp257_shuf", "shuffle_within_domain")):
                a_name = f"{base_arm}_a_all_on"
                b_name = f"{base_arm}_b_zero_L15_20"
                for sd in SEEDS:
                    st = torch.load(EXP257_ADAPTER_DIR / f"{file_stem}_s{sd}.pt", map_location="cpu", weights_only=True)
                    load_exp257_state(wrappers_e257, st, dev, cond="a_all_on")
                    if tg_e257 is None:
                        tg_e257 = verify_exp257_toggle_guard(model, wrappers_e257, guard_tuple, dev, label=f"MID_E257:{a_name}_s{sd}")
                        report["toggle_guards"]["exp257"] = tg_e257

                    # Verify L8 & L14 bit-identity between a_all_on and b_zero_L15_20 once
                    if not e257_L8_14_identity_verified:
                        ha, _, _ = extract_layer_states_for_seqs(model, readout_fit_seqs[:2], [8, 14], pad_id, dev, batch_size=2, return_targets=False)
                        load_exp257_state(wrappers_e257, st, dev, cond="b_zero_L15_20")
                        hb, _, _ = extract_layer_states_for_seqs(model, readout_fit_seqs[:2], [8, 14], pad_id, dev, batch_size=2, return_targets=False)
                        d8 = float((ha[8].float() - hb[8].float()).abs().max().item())
                        d14 = float((ha[14].float() - hb[14].float()).abs().max().item())
                        assert d8 == 0.0 and d14 == 0.0, f"Expected exact L8/L14 identity, got d8={d8} d14={d14}"
                        e257_L8_14_identity_verified = True
                        load_exp257_state(wrappers_e257, st, dev, cond="a_all_on")
                        print(f"[E257_L8_14_IDENTITY PASS] max_abs_diff L8={d8} L14={d14}", flush=True)

                    r1_a, r2_a, trans_a = _eval_current_model_state(f"{a_name}_s{sd}")
                    if do_p1:
                        arm_p1[a_name].append(r1_a)
                    if do_p2:
                        arm_p2[a_name].append(r2_a)

                    # Now switch strictly to post-hoc b_zero_L15_20 (reusing verified bit-identical L8 & L14!)
                    load_exp257_state(wrappers_e257, st, dev, cond="b_zero_L15_20")
                    r1_b, r2_b, _ = _eval_current_model_state(
                        f"{b_name}_s{sd}", reuse_L8_14_trans=trans_a, reuse_L8_14_probes=r2_a
                    )
                    if do_p1:
                        arm_p1[b_name].append(r1_b)
                    if do_p2:
                        arm_p2[b_name].append(r2_b)
                    del st, trans_a
        finally:
            detach_wrappers(wrappers_e257)

        # Summarize Part 1 (compact, no raw item arrays in final JSON)
        if do_p1:
            p1_sum = {
                "config": {
                    "architecture": "h'_l = h_l + A_l h_l + b_l -> frozen base RMSNorm -> frozen base lm_head",
                    "readout_params_per_layer": 1024 * 1024 + 1024,
                    "steps": READOUT_STEPS,
                    "batch_tokens": READOUT_BATCH_TOK,
                    "lr": READOUT_LR,
                    "weight_decay": READOUT_WD,
                    "folds": 2,
                    "e257_L8_14_a_vs_b_bit_identical_verified": e257_L8_14_identity_verified,
                },
                "base": {
                    "oof_neutral_fit_nll": base_p1["oof_neutral_fit_nll"],
                    "by_set": {
                        sn: {
                            lk: {k: v for k, v in base_p1["by_set"][sn][lk].items() if not k.startswith("item_")}
                            for lk in ("L8", "L14", "L20", "L27_full")
                        }
                        for sn in p1_eval_sets
                    },
                },
                "by_arm": {},
                "true_minus_shuf": {},
            }
            for aname, _, _, _ in MID_ARMS:
                runs_a = arm_p1[aname]
                p1_sum["by_arm"][aname] = {
                    "label_note": "post_hoc_configuration" if "b_zero_L15_20" in aname else "as_trained",
                    "oof_neutral_fit_nll": {
                        f"L{li}": s1.sample_stats([r["oof_neutral_fit_nll"][f"L{li}"] for r in runs_a])
                        for li in PROBE_LAYERS
                    },
                    "by_set": {
                        sn: {
                            lk: {
                                "raw_T1_delta_vs_base": dual_ci_nll(
                                    [r["by_set"][sn][lk] for r in runs_a], base_p1["by_set"][sn][lk], metric="T1"
                                ),
                                "cv2_delta_vs_base": dual_ci_nll(
                                    [r["by_set"][sn][lk] for r in runs_a], base_p1["by_set"][sn][lk], metric="cv2"
                                ),
                            }
                            for lk in ("L8", "L14", "L20", "L27_full")
                        }
                        for sn in p1_eval_sets
                    },
                }
            for tag, a_true, a_shuf in (
                ("stage1_pure_jpl_minus_shuf", "pure_jpl_all4_mega_4d", "pure_shuf_all4_mega_4d"),
                ("exp257_a_all_on_true_minus_shuf", "exp257_true_a_all_on", "exp257_shuf_a_all_on"),
                ("exp257_b_zero_L15_20_true_minus_shuf", "exp257_true_b_zero_L15_20", "exp257_shuf_b_zero_L15_20"),
            ):
                p1_sum["true_minus_shuf"][tag] = {
                    sn: {
                        lk: dual_ci_nll(
                            [r["by_set"][sn][lk] for r in arm_p1[a_true]],
                            [r["by_set"][sn][lk] for r in arm_p1[a_shuf]],
                            metric="cv2",
                        )
                        for lk in ("L8", "L14", "L20", "L27_full")
                    }
                    for sn in p1_eval_sets
                }
            report["part1_fresh_readout"] = p1_sum

        # Summarize Part 2 (compact)
        if do_p2:
            p2_sum = {
                "config": {
                    "probe_model": "L2-regularized linear logistic regression on fold-standardized h_l (1024 -> K)",
                    "control_task": "Hewitt & Liang (2019) random word/token-type labels matched to empirical class prior",
                    "steps": PROBE_STEPS,
                    "lr": PROBE_LR,
                    "weight_decay": PROBE_WD,
                    "folds": 2,
                },
                "base": {
                    sn: {
                        f"L{li}": {
                            tn: {
                                "real_acc": base_p2[sn][f"L{li}"][tn]["real"]["acc"],
                                "real_macro_f1": base_p2[sn][f"L{li}"][tn]["real"]["macro_f1"],
                                "real_nll": base_p2[sn][f"L{li}"][tn]["real"]["nll"],
                                "control_acc": base_p2[sn][f"L{li}"][tn]["control"]["acc"],
                                "control_macro_f1": base_p2[sn][f"L{li}"][tn]["control"]["macro_f1"],
                                "control_nll": base_p2[sn][f"L{li}"][tn]["control"]["nll"],
                                "selectivity_acc": base_p2[sn][f"L{li}"][tn]["selectivity_acc"],
                                "selectivity_macro_f1": base_p2[sn][f"L{li}"][tn]["selectivity_macro_f1"],
                                "selectivity_nll_gain": base_p2[sn][f"L{li}"][tn]["selectivity_nll_gain"],
                            }
                            for tn in probe_annots[sn]
                        }
                        for li in PROBE_LAYERS
                    }
                    for sn in p2_probe_sets
                },
                "by_arm_delta_vs_base": {},
            }
            for aname, _, _, _ in MID_ARMS:
                runs_a = arm_p2[aname]
                p2_sum["by_arm_delta_vs_base"][aname] = {
                    "label_note": "post_hoc_configuration" if "b_zero_L15_20" in aname else "as_trained",
                    "by_set": {
                        sn: {
                            f"L{li}": {
                                tn: {
                                    "real_acc_delta": dual_ci_probe_metric([r[sn][f"L{li}"][tn] for r in runs_a], base_p2[sn][f"L{li}"][tn], "real_acc"),
                                    "control_acc_delta": dual_ci_probe_metric([r[sn][f"L{li}"][tn] for r in runs_a], base_p2[sn][f"L{li}"][tn], "control_acc"),
                                    "selectivity_acc_delta": dual_ci_probe_metric([r[sn][f"L{li}"][tn] for r in runs_a], base_p2[sn][f"L{li}"][tn], "selectivity_acc"),
                                    "selectivity_nll_gain_delta": dual_ci_probe_metric([r[sn][f"L{li}"][tn] for r in runs_a], base_p2[sn][f"L{li}"][tn], "selectivity_nll_gain"),
                                    "real_macro_f1_delta": dual_ci_probe_metric([r[sn][f"L{li}"][tn] for r in runs_a], base_p2[sn][f"L{li}"][tn], "real_macro_f1"),
                                    "selectivity_macro_f1_delta": dual_ci_probe_metric([r[sn][f"L{li}"][tn] for r in runs_a], base_p2[sn][f"L{li}"][tn], "selectivity_macro_f1"),
                                }
                                for tn in probe_annots[sn]
                            }
                            for li in PROBE_LAYERS
                        }
                        for sn in p2_probe_sets
                    },
                }
            report["part2_linear_probes"] = p2_sum

    # ==========================================================================
    # RUN PART 3: L15..27 Unlock Test (`base`, `pure_jpl`, `pure_shuf`, 5 seeds)
    # ==========================================================================
    if args.part in ("all", "unlock"):
        unlock_arms = ("base", "pure_jpl_all4_mega_4d", "pure_shuf_all4_mega_4d")
        unlock_states = {a: [] for a in unlock_arms}
        unlock_diags = {a: [] for a in unlock_arms}

        # 1. Train L15..27 LoRA with plain CE on identical neutral-text batches per seed
        for sd in SEEDS:
            batches_sd = build_fixed_neutral_batches(tok, unlock_neutral_arts, seed=sd)
            for aname in unlock_arms:
                s1_st = (
                    None
                    if aname == "base"
                    else torch.load(S1_ADAPTER_DIR / f"{aname}_s{sd}.pt", map_location="cpu", weights_only=True)
                )
                comb_st, dg = train_unlock_L15_27_neutral_ce(model, s1_st, batches_sd, pad_id, dev, seed=sd)
                ap = S1_ADAPTER_DIR / f"unlock_L15_27_{aname}_s{sd}.pt"
                torch.save(comb_st, ap)
                unlock_states[aname].append(comb_st)
                unlock_diags[aname].append({"seed": sd, **dg})
                del s1_st
                print(
                    f"[P3:UNLOCK_TRAIN {aname:24s} s={sd}] ce={dg['neutral_ce_step1']:.4f}->{dg['neutral_ce_final']:.4f} "
                    f"fro_hi={dg['fro_L15_27']:.5f} wall={dg['train_wall_sec']:.1f}s",
                    flush=True,
                )

        # 2. Evaluate step-0 (`L2..14` only, `L15..27` at base) AND post-tuning (`L2..14` frozen + trained `L15..27`)
        #    across ALL 13 Stage 1 views in canonical FP32 under `verify_lora_toggle_guard`!
        wrappers_u = s1.attach_lora_wrappers(model, rank=16)
        tg_u = None
        after_runs = {a: {vn: [] for vn in view_names} for a in unlock_arms}
        before_L0_14_runs = {a: {vn: [] for vn in view_names} for a in ("pure_jpl_all4_mega_4d", "pure_shuf_all4_mega_4d")}
        try:
            for si, sd in enumerate(SEEDS):
                for aname in unlock_arms:
                    b_sc = s1.load_adapter_into_wrappers(wrappers_u, unlock_states[aname][si], dev)
                    if tg_u is None:
                        tg_u = s1.verify_lora_toggle_guard(model, wrappers_u, b_sc, guard_tuple, dev, label=f"UNLOCK:{aname}_s{sd}")
                        report["toggle_guards"]["unlock"] = tg_u
                    cfgs = [("after_tuned", lambda li: 1.0)]
                    if aname != "base":
                        cfgs.append(("before_L0_14_only", lambda li: 1.0 if li <= 14 else 0.0))
                    ev_r = s1.eval_all_views_multi_configs_fp32(
                        model, wrappers_u, b_sc, sets, myth_views, pad_id, dev, cfgs, batch_size=4, need_kl=True
                    )
                    for vn in view_names:
                        after_runs[aname][vn].append({"seed": sd, **ev_r[vn]["after_tuned"]})
                        if aname != "base":
                            before_L0_14_runs[aname][vn].append({"seed": sd, **ev_r[vn]["before_L0_14_only"]})
                    print(
                        f"[P3:UNLOCK_EVAL  {aname:24s} s={sd}] myth_after={after_runs[aname]['held_myth'][-1]['cv2_nll']:.5f} "
                        f"wt2_after={after_runs[aname]['wikitext2'][-1]['cv2_nll']:.5f} "
                        f"code_after={after_runs[aname]['code_eval'][-1]['cv2_nll']:.5f}",
                        flush=True,
                    )
        finally:
            detach_wrappers(wrappers_u)

        # 3. Assemble Unlock Test contrasts & pre-stated latent-benefit decision rule
        base_ref = ref["base"]
        before_full_map = {"pure_jpl_all4_mega_4d": ref["true"], "pure_shuf_all4_mega_4d": ref["shuf"]}

        def _unlock_vs_before(aname: str, before_runs_dict: dict, vn: str):
            # diff_after  = aligned_then_tuned - base_then_tuned
            # diff_before = aligned_before     - base_before
            # unlock_change = diff_after - diff_before (NEGATIVE => latent benefit unlocked! advantage grew more negative!)
            ra = after_runs[aname][vn]
            rb = after_runs["base"][vn]
            ba = before_runs_dict[vn]
            bb = base_ref[vn]
            toks = bb["item_tok"]

            da_seed = [a["cv2_nll"] - b["cv2_nll"] for a, b in zip(ra, rb)]
            db_seed = [a["cv2_nll"] - bb["cv2_nll"] for a in ba]
            dd_seed = [da - db for da, db in zip(da_seed, db_seed)]

            # Item-level unlock change: (ra - rb) - (ba - bb) = (ra + bb) - (rb + ba)
            lhs_sums = [[x + y for x, y in zip(a["item_cv2_sum"], bb["item_cv2_sum"])] for a in ra]
            rhs_sums = [[x + y for x, y in zip(b["item_cv2_sum"], a0["item_cv2_sum"])] for b, a0 in zip(rb, ba)]
            return {
                "diff_after_aligned_minus_base_tuned": {
                    "seed_ci": s1.sample_stats(da_seed),
                    "item_ci": s1.item_boot_nll([a["item_cv2_sum"] for a in ra], [b["item_cv2_sum"] for b in rb], toks),
                },
                "diff_before_aligned_minus_base": {
                    "seed_ci": s1.sample_stats(db_seed),
                    "item_ci": s1.item_boot_nll([a["item_cv2_sum"] for a in ba], bb["item_cv2_sum"], toks),
                },
                "unlock_change_after_minus_before_neg_is_latent_benefit": {
                    "seed_ci": s1.sample_stats(dd_seed),
                    "item_ci": s1.item_boot_nll(lhs_sums, rhs_sums, toks),
                },
            }

        def _did_true_minus_shuf(before_true_d, before_shuf_d, vn: str):
            # True vs shuf post-tuning AND difference-in-differences unlock change
            tr_a, sh_a = after_runs["pure_jpl_all4_mega_4d"][vn], after_runs["pure_shuf_all4_mega_4d"][vn]
            tr_0, sh_0 = before_true_d[vn], before_shuf_d[vn]
            toks = base_ref[vn]["item_tok"]
            # Post-tuning true - shuf
            post_diff = {
                "seed_ci": s1.sample_stats([t["cv2_nll"] - s["cv2_nll"] for t, s in zip(tr_a, sh_a)]),
                "item_ci": s1.item_boot_nll([t["item_cv2_sum"] for t in tr_a], [s["item_cv2_sum"] for s in sh_a], toks),
            }
            # DiD: (tr_a - tr_0) - (sh_a - sh_0) = (tr_a + sh_0) - (tr_0 + sh_a); negative => true unlocked MORE than shuf
            did_seed = [(ta["cv2_nll"] - t0["cv2_nll"]) - (sa["cv2_nll"] - s0["cv2_nll"]) for ta, t0, sa, s0 in zip(tr_a, tr_0, sh_a, sh_0)]
            lhs = [[x + y for x, y in zip(ta["item_cv2_sum"], s0["item_cv2_sum"])] for ta, s0 in zip(tr_a, sh_0)]
            rhs = [[x + y for x, y in zip(t0["item_cv2_sum"], sa["item_cv2_sum"])] for t0, sa in zip(tr_0, sh_a)]
            return {
                "post_tuning_true_minus_shuf": post_diff,
                "did_unlock_true_minus_shuf_neg_favors_true": {
                    "seed_ci": s1.sample_stats(did_seed),
                    "item_ci": s1.item_boot_nll(lhs, rhs, toks),
                },
            }

        p3_by_view = {}
        pre_stated_calls = {}
        for vn in view_names:
            vs_L0_14 = {
                a: _unlock_vs_before(a, before_L0_14_runs[a], vn)
                for a in ("pure_jpl_all4_mega_4d", "pure_shuf_all4_mega_4d")
            }
            vs_full = {
                a: _unlock_vs_before(a, before_full_map[a], vn)
                for a in ("pure_jpl_all4_mega_4d", "pure_shuf_all4_mega_4d")
            }
            did_L0_14 = _did_true_minus_shuf(
                before_L0_14_runs["pure_jpl_all4_mega_4d"], before_L0_14_runs["pure_shuf_all4_mega_4d"], vn
            )
            did_full = _did_true_minus_shuf(
                before_full_map["pure_jpl_all4_mega_4d"], before_full_map["pure_shuf_all4_mega_4d"], vn
            )
            p3_by_view[vn] = {
                "final_cv2_nll_by_arm": {
                    a: s1.sample_stats([r["cv2_nll"] for r in after_runs[a][vn]]) for a in unlock_arms
                },
                "vs_before_L0_14_only": vs_L0_14,
                "vs_before_full_L2_27": vs_full,
                "true_minus_shuf_vs_L0_14": did_L0_14,
                "true_minus_shuf_vs_full": did_full,
            }
            # Pre-stated latent benefit check on each view (against step-0 L0..14 AND against full Stage 1)
            def _check_call(vs_d, did_d):
                u_tr = vs_d["pure_jpl_all4_mega_4d"]["unlock_change_after_minus_before_neg_is_latent_benefit"]
                ps = did_d["post_tuning_true_minus_shuf"]
                dd = did_d["did_unlock_true_minus_shuf_neg_favors_true"]
                first_gt_second = bool(u_tr["seed_ci"]["ci95_hi"] < 0.0 and u_tr["item_ci"]["boot_ci95_hi"] < 0.0)
                true_gt_shuf_post = bool(ps["seed_ci"]["ci95_hi"] < 0.0 and ps["item_ci"]["boot_ci95_hi"] < 0.0)
                true_gt_shuf_did = bool(dd["seed_ci"]["ci95_hi"] < 0.0 and dd["item_ci"]["boot_ci95_hi"] < 0.0)
                return {
                    "first_diff_exceeds_second_dual_ci": first_gt_second,
                    "true_exceeds_shuf_post_tuning_dual_ci": true_gt_shuf_post,
                    "true_exceeds_shuf_unlock_did_dual_ci": true_gt_shuf_did,
                    "latent_benefit_supported": bool(first_gt_second and true_gt_shuf_post and true_gt_shuf_did),
                }

            pre_stated_calls[vn] = {
                "vs_before_L0_14_only": _check_call(vs_L0_14, did_L0_14),
                "vs_before_full_L2_27": _check_call(vs_full, did_full),
            }

        report["part3_unlock_test"] = {
            "config": {
                "frozen_layers": "L0..14 (including Stage 1 L2..14 adapters for aligned/shuf; none for base)",
                "trained_layers": "L15..27 fresh r=16 LoRA (bit-identical init & neutral batch order across all 3 arms per seed)",
                "steps": UNLOCK_STEPS,
                "batch_size": UNLOCK_BATCH,
                "max_len": UNLOCK_MAX_LEN,
                "lr": UNLOCK_LR,
                "weight_decay": UNLOCK_WD,
            },
            "train_cost_and_diags": unlock_diags,
            "by_view": p3_by_view,
            "pre_stated_latent_benefit_calls": pre_stated_calls,
        }

    report["elapsed_sec"] = round(time.time() - t0, 1)
    out_p = OUT_DIR / f"exploratory_middle_network_{args.part}_report.json"
    out_p.write_text(json.dumps(report, separators=(",", ":")))
    print(f"\n[DONE] Wrote {out_p} ({out_p.stat().st_size / 1e6:.2f} MB) in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
