"""Exploratory Exp 257 Context-Length Truncation, Token-Class Split & dev_code Investigation.

STATUS: EXPLORATORY_UNREGISTERED. Committed prior to execution.
Implements Referee Items 2 and 3 on the exact saved Exp 257 LoRA adapters in FP32:

  Part 1 (Item 2a — Context-length ablation):
    Recomputes `true_stratified_r3` and `shuffle_within_domain` (all 5 seeds `101..105`,
    BOTH `a_all_on` [as trained] and `b_zero_L15_20` [post-hoc configuration]) with left context
    strictly truncated to `k = 1, 2, 4, 8, 16, 32, 64, full` tokens on `held_gut_unseen_books`
    (427 passages, 162 unseen books) and `wikitext2` (62 articles).
    - Exact receptive-field isolation: for every finite `k`, each target token `y = ids[t+1]` is
      scored from the standalone `k`-token prefix `ids[t-k+1 : t+1]` so NO token earlier than
      `t-k+1` enters any of the 28 layers.
    - Exact paired target set across ALL `k in {1, 2, 4, 8, 16, 32, 64, full}` (`t >= 64`:
      24 evenly spaced positions per passage on `held_gut_unseen_books`, 160 per article on
      `wikitext2`, split 50/50 into first-half vs second-half for exact 2-fold cross-fitted
      `within_passage_remainder_xfit_only`), eliminating position-distribution confounds.
    - Reports `full_edit`, `mean_vocab_only`, `residual_not_setwide_only`, `pmean_xfit`, and
      `within_xfit` (5-seed paired t-CI + 10k item-bootstrap CI, differences only).

  Part 2 (Item 2b — 100%-token class & passage-position breakdown):
    Splits `within_xfit` (and `full_edit`, `mean_vocab_only`, `residual_not_setwide_only`,
    `pmean_xfit`) across 100% of tokens on `held_gut_unseen_books` (84,410 tok) and `wikitext2`
    (298,263 tok) by:
      - Token class: `punct_quote_dash_ws` (plus sub-classes `quote_dash_punct`, `whitespace_only`),
        `word_initial`, `word_continuation`, `other_symbol`.
      - Position in passage/chunk: `0..3`, `4..15`, `16..63`, `64..127`, `128+` (and global article
        position on `wikitext2`).
    Reports both per-token mean delta_cv2 (nats) and exact contribution share of the total gain.

  Part 3 (Item 3 — Dedicated 5-seed `dev_code` investigation: `shuf(a) = -0.00652` vs `true(a) = +0.00001`):
    Evaluates ALL 5 seeds x 3 arms (`true_stratified_r3`, `shuffle_within_domain`, `kl_only`) x
    3 conditions (`a_all_on` [as trained], `b_zero_L15_20` [post hoc], `c_zero_L2_14` [L15..20 only])
    on `dev_code` (399 functions, 48,725 tokens), reporting:
      - T1 & cv2 NLL, fitted cv2_T, predictive entropy H, exact token KL from base, and Frobenius
        norms split by L2..14 vs L15..20.
      - Counterfactual decomposition (`full`, `mean`, `res`, `pmean_xfit`, `within_xfit`) split by
        code token class (`ws_indent`, `syntax_punct`, `py_keyword`, `docstring_comment`,
        `code_ident_initial`, `code_ident_cont`, `numeric_literal`, `other`) and position/section.
      - Per-function distribution across all 399 functions (fraction improved, quantiles, top-10
        improved/hurt functions) and top-30 individual target token strings ranked by total NLL
        contribution to `shuf(a) - base`, `true(a) - base`, `shuf(a) - true(a)`, and `shuf(c) - base`.
"""
import gc
import io
import json
import keyword
import math
from pathlib import Path
import sys
import time
import tokenize
import unicodedata

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
EXP258_DIR = ROOT.parent / "exp258_code_lattice"
for p in (str(ROOT), str(EXP258_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_exp257_cancellation_temp_and_entropy_cuda as eval_te  # noqa: E402
import eval_rigorous as ev  # noqa: E402
import recipe_rigorous as rec  # noqa: E402
import run_exp257_cancellation_diagnostic_cuda as diag257  # noqa: E402
import run_exploratory_bias_gain_radial_and_e1_cuda as ex  # noqa: E402
import run_exploratory_exp257_logit_decomp_5seed_cuda as d5  # noqa: E402

SEEDS = [101, 102, 103, 104, 105]
ARMS_2 = ("true_stratified_r3", "shuffle_within_domain")
ARMS_3 = ("true_stratified_r3", "shuffle_within_domain", "kl_only")
CONDS_2 = ("a_all_on", "b_zero_L15_20")
CONDS_3 = ("a_all_on", "b_zero_L15_20", "c_zero_L2_14")
K_LIST = (1, 2, 4, 8, 16, 32, 64)
CF_SUB = (
    "base",
    "temp_only",
    "mean_vocab_only",
    "temp_plus_mean_vocab",
    "residual_not_setwide_only",
    "passage_mean_residual_xfit_only",
    "within_passage_remainder_xfit_only",
    "full_edit",
)
ADAPTER_DIR = ROOT / "results_cancellation_diag" / "adapters"
OUT_DIR = ROOT / "results_exploratory_edits"
T_GRID = eval_te.T_GRID
T1_IDX = eval_te.T1_IDX
PY_KEYWORDS = set(keyword.kwlist) | {"None", "True", "False"}
POS_BINS = (
    ("pos_0_3", 0, 3),
    ("pos_4_15", 4, 15),
    ("pos_16_63", 16, 63),
    ("pos_64_127", 64, 127),
    ("pos_128_plus", 128, 10**9),
)
PROSE_CLASSES = (
    "punct_quote_dash_ws",
    "quote_dash_punct",
    "whitespace_only",
    "word_initial",
    "word_continuation",
    "other_symbol",
)
CODE_CLASSES = (
    "ws_indent",
    "syntax_punct",
    "py_keyword",
    "docstring_comment",
    "code_ident_initial",
    "code_ident_cont",
    "numeric_literal",
    "other",
)


def _is_punct_or_ws_char(ch: str) -> bool:
    if ch.isspace():
        return True
    cat = unicodedata.category(ch)
    return cat[0] in ("P", "Z", "C")


def _build_vocab_prose_flags(tok, V: int):
    """Precompute token-level prose class flags across the entire vocabulary once."""
    is_ws_only = np.zeros(V, dtype=np.bool_)
    is_punct_ws = np.zeros(V, dtype=np.bool_)
    has_alnum = np.zeros(V, dtype=np.bool_)
    starts_ws_or_punct = np.zeros(V, dtype=np.bool_)
    ends_ws_or_punct = np.zeros(V, dtype=np.bool_)
    tok_strs = [""] * V
    for i in range(V):
        s = tok.decode([i], clean_up_tokenization_spaces=False)
        tok_strs[i] = s
        if not s:
            continue
        if all(c.isspace() for c in s):
            is_ws_only[i] = True
            is_punct_ws[i] = True
        elif all(_is_punct_or_ws_char(c) for c in s):
            is_punct_ws[i] = True
        if any(c.isalnum() for c in s):
            has_alnum[i] = True
        if _is_punct_or_ws_char(s[0]):
            starts_ws_or_punct[i] = True
        if _is_punct_or_ws_char(s[-1]):
            ends_ws_or_punct[i] = True
    return {
        "tok_strs": tok_strs,
        "is_ws_only": is_ws_only,
        "is_punct_ws": is_punct_ws,
        "has_alnum": has_alnum,
        "starts_ws_or_punct": starts_ws_or_punct,
        "ends_ws_or_punct": ends_ws_or_punct,
    }


def classify_prose_sequence(ids: list, vflags: dict):
    """Classify each target position t=0..len(ids)-2 (predicting ids[t+1] given ids[t]).
    Returns integer class array (0=quote_dash_punct, 1=whitespace_only, 2=word_initial,
    3=word_continuation, 4=other_symbol); note `punct_quote_dash_ws` = union of 0 and 1."""
    L = len(ids) - 1
    out = np.empty(L, dtype=np.int8)
    is_ws = vflags["is_ws_only"]
    is_pw = vflags["is_punct_ws"]
    has_an = vflags["has_alnum"]
    st_pw = vflags["starts_ws_or_punct"]
    en_pw = vflags["ends_ws_or_punct"]
    for t in range(L):
        prev_id = ids[t]
        tid = ids[t + 1]
        if is_ws[tid]:
            out[t] = 1
        elif is_pw[tid]:
            out[t] = 0
        elif has_an[tid]:
            if st_pw[tid] or en_pw[prev_id]:
                out[t] = 2  # word_initial
            else:
                out[t] = 3  # word_continuation
        else:
            out[t] = 4  # other_symbol
    return out


def classify_code_sequence(ids: list, tok, vflags: dict):
    """Exact Python-aware token classification for dev_code target positions t=0..len(ids)-2.
    Uses stdlib `tokenize.generate_tokens` on the reconstructed source string to identify exact
    character spans of comments and string/docstring literals, then maps each target token's
    character span cleanly."""
    pieces = [vflags["tok_strs"][tid] for tid in ids]
    full_text = "".join(pieces)
    starts = []
    pos = 0
    for s in pieces:
        starts.append((pos, pos + len(s)))
        pos += len(s)

    # Identify comment and docstring spans via Python tokenizer (best-effort; falls back cleanly on truncated snippets)
    doc_comment_mask = np.zeros(max(1, len(full_text)), dtype=np.bool_)
    lines = full_text.splitlines(keepends=True)
    line_off = [0]
    for ln in lines:
        line_off.append(line_off[-1] + len(ln))

    def rc_to_off(r, c):
        idx = max(0, min(len(line_off) - 1, r - 1))
        return min(len(full_text), line_off[idx] + c)

    try:
        prev_sig_type = None
        for tinfo in tokenize.generate_tokens(io.StringIO(full_text).readline):
            ttype, tstr, (sr, sc), (er, ec), _ = tinfo
            a, b = rc_to_off(sr, sc), rc_to_off(er, ec)
            if ttype == tokenize.COMMENT:
                doc_comment_mask[a:b] = True
            elif ttype == tokenize.STRING:
                # Docstrings: triple-quoted strings or standalone statement strings after NEWLINE/INDENT/NL/start
                if tstr.startswith(('"""', "'''", 'r"""', "r'''", 'f"""', "f'''")) or prev_sig_type in (
                    None, tokenize.INDENT, tokenize.NEWLINE
                ):
                    doc_comment_mask[a:b] = True
            if ttype not in (tokenize.NL, tokenize.COMMENT, tokenize.ENCODING):
                prev_sig_type = ttype
    except (tokenize.TokenError, IndentationError, SyntaxError):
        # Handle truncated tail safely: still mark `# ...` comments line by line
        for li_i, ln in enumerate(lines):
            if "#" in ln:
                cpos = ln.index("#")
                a = line_off[li_i] + cpos
                b = line_off[li_i] + len(ln)
                doc_comment_mask[a:b] = True

    # Class index map matching CODE_CLASSES:
    # 0=ws_indent, 1=syntax_punct, 2=py_keyword, 3=docstring_comment,
    # 4=code_ident_initial, 5=code_ident_cont, 6=numeric_literal, 7=other
    L = len(ids) - 1
    out = np.empty(L, dtype=np.int8)
    is_ws = vflags["is_ws_only"]
    is_pw = vflags["is_punct_ws"]
    has_an = vflags["has_alnum"]
    st_pw = vflags["starts_ws_or_punct"]
    en_pw = vflags["ends_ws_or_punct"]
    for t in range(L):
        prev_id = ids[t]
        tid = ids[t + 1]
        s = pieces[t + 1]
        a, b = starts[t + 1]
        in_doc = bool(b > a and doc_comment_mask[a:b].mean() >= 0.5)
        if in_doc:
            out[t] = 3  # docstring_comment
        elif is_ws[tid]:
            out[t] = 0  # ws_indent
        elif is_pw[tid]:
            out[t] = 1  # syntax_punct
        else:
            st = s.strip()
            if st in PY_KEYWORDS and (st_pw[tid] or en_pw[prev_id]):
                out[t] = 2  # py_keyword
            elif st and all(c.isdigit() or c in "._xXoObB" for c in st) and any(c.isdigit() for c in st):
                out[t] = 6  # numeric_literal
            elif has_an[tid]:
                if st_pw[tid] or en_pw[prev_id]:
                    out[t] = 4  # code_ident_initial
                else:
                    out[t] = 5  # code_ident_cont
            else:
                out[t] = 7  # other
    return out


def build_matched_context_targets(seqs, groups, n_per_item: int, min_t: int = 64):
    """Choose the EXACT same target positions (with left context >= `min_t`) per item
    across ALL `k in (1, 2, 4, 8, 16, 32, 64, full)`.
    Returns list of item dicts with evenly spaced `(seq_idx, t)` split 50/50 into half 0 / half 1."""
    uniq_g = sorted(set(groups))
    g_to_seqs = {g: [] for g in uniq_g}
    for si, g in enumerate(groups):
        g_to_seqs[g].append(si)

    items = []
    for gi, g in enumerate(uniq_g):
        cand = []
        for si in g_to_seqs[g]:
            L = len(seqs[si]) - 1
            for t in range(min_t, L):
                cand.append((si, t))
        if len(cand) < 4:
            continue
        if len(cand) <= n_per_item:
            chosen = cand
        else:
            idx = np.linspace(0, len(cand) - 1, n_per_item).round().astype(int)
            idx = sorted(set(idx.tolist()))
            chosen = [cand[i] for i in idx]
        mid = len(chosen) // 2
        items.append({
            "orig_gi": gi,
            "grp": g,
            "targets": chosen,  # list of (seq_idx, t)
            "mid": mid,
        })
    return items


@torch.no_grad()
def forward_k_windows_logits_cpu(model, seqs, flat_targets, k: int, pad_id: int, dev, batch_size: int = 128):
    """Compute EXACT FP32 vocab-centered last-token logits for standalone `k`-token prefixes
    `seqs[si][t-k+1 : t+1]` on CPU RAM (zero receptive-field leakage beyond `k` tokens!)."""
    model.eval()
    N = len(flat_targets)
    V = int(model.config.vocab_size)
    out = torch.empty((N, V), dtype=torch.float32)  # CPU RAM
    for b0 in range(0, N, batch_size):
        b1 = min(N, b0 + batch_size)
        B = b1 - b0
        inp = torch.empty((B, k), dtype=torch.long, device=dev)
        for bi in range(B):
            si, t = flat_targets[b0 + bi]
            inp[bi] = torch.tensor(seqs[si][t - k + 1 : t + 1], dtype=torch.long, device=dev)
        lg = model(input_ids=inp, use_cache=False).logits[:, -1, :].float()
        lg = lg - lg.mean(dim=-1, keepdim=True)
        out[b0:b1].copy_(lg.cpu())
        del inp, lg
    torch.cuda.empty_cache()
    return out


@torch.no_grad()
def forward_full_matched_logits_cpu(model, seqs, flat_targets, pad_id: int, dev, batch_size: int = 4):
    """Extract EXACT FP32 vocab-centered logits at the matched `flat_targets` positions from full sequences."""
    model.eval()
    N = len(flat_targets)
    V = int(model.config.vocab_size)
    out = torch.empty((N, V), dtype=torch.float32)
    by_seq = {}
    for flat_i, (si, t) in enumerate(flat_targets):
        by_seq.setdefault(si, []).append((flat_i, t))
    seq_indices = sorted(by_seq.keys())
    for b0 in range(0, len(seq_indices), batch_size):
        bsi = seq_indices[b0 : b0 + batch_size]
        batch = [seqs[si] for si in bsi]
        ml = max(len(x) for x in batch)
        inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
        attn = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
        for bi, ids in enumerate(batch):
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
            attn[bi, : len(ids)] = 1
        lg = model(input_ids=inp, attention_mask=attn, use_cache=False).logits
        for bi, si in enumerate(bsi):
            pairs = by_seq[si]
            ts = [t for _, t in pairs]
            sl = lg[bi, ts, :].float()
            sl = sl - sl.mean(dim=-1, keepdim=True)
            sl_cpu = sl.cpu()
            for j, (flat_i, _) in enumerate(pairs):
                out[flat_i].copy_(sl_cpu[j])
            del sl, sl_cpu
        del inp, attn, lg
    torch.cuda.empty_cache()
    return out


@torch.no_grad()
def score_matched_decomp_from_cpu_logits(z0_cpu, ze_cpu, tgt_ids_arr, items, score_seq, dev):
    """Exact 2-fold passage-grouped OOF (v_bar, alpha) + 2-fold half-passage cross-fitted `within_xfit`
    computed directly from cached FP32 CPU logits `(z0_cpu, ze_cpu)` — zero redundant model forwards!"""
    n_items = len(items)
    V = int(z0_cpu.shape[1])
    item_fold = np.array([i % 2 for i in range(n_items)], dtype=np.int32)

    # Map each item to its contiguous slice [off0:off1] in z0_cpu/ze_cpu
    item_spans = []
    item_tok = np.zeros(n_items, dtype=np.int64)
    cur = 0
    for gi, it in enumerate(items):
        m = len(it["targets"])
        item_spans.append((cur, cur + m, it["mid"]))
        item_tok[gi] = m
        cur += m

    # Fold sufficient stats for OOF (v_bar, alpha)
    sum_dz = [torch.zeros(V, dtype=torch.float64, device=dev) for _ in (0, 1)]
    sum_z0 = [torch.zeros(V, dtype=torch.float64, device=dev) for _ in (0, 1)]
    sum_z0_sq = [0.0, 0.0]
    sum_z0_dz = [0.0, 0.0]
    n_tok_f = [0, 0]

    for gi, (a, b, _) in enumerate(item_spans):
        f = int(item_fold[gi])
        z0 = z0_cpu[a:b].to(dev)
        dz = ze_cpu[a:b].to(dev) - z0
        sum_dz[f] += dz.double().sum(dim=0)
        sum_z0[f] += z0.double().sum(dim=0)
        sum_z0_sq[f] += float((z0.double() ** 2).sum().item())
        sum_z0_dz[f] += float((z0.double() * dz.double()).sum().item())
        n_tok_f[f] += (b - a)
        del z0, dz

    v_bar = [(sum_dz[f] / max(1, n_tok_f[f])).float() for f in (0, 1)]
    alpha_f = []
    for f in (0, 1):
        num = sum_z0_dz[f] - float((v_bar[f].double() * sum_z0[f]).sum().item())
        alpha_f.append(float(num / max(1e-12, sum_z0_sq[f])))

    cf_nll = {c: np.zeros((n_items, len(T_GRID)), dtype=np.float64) for c in CF_SUB}
    for gi, (a, b, mid) in enumerate(item_spans):
        tr_f = 1 - int(item_fold[gi])
        vb = v_bar[tr_f].unsqueeze(0)
        al = alpha_f[tr_f]
        tgt = torch.from_numpy(tgt_ids_arr[a:b]).to(dev, dtype=torch.long)
        z0 = z0_cpu[a:b].to(dev)
        ze = ze_cpu[a:b].to(dev)
        dz = ze - z0

        cf_nll["base"][gi] = score_seq(z0, tgt)
        cf_nll["full_edit"][gi] = score_seq(ze, tgt)

        tmp = z0 * (1.0 + al)
        cf_nll["temp_only"][gi] = score_seq(tmp, tgt)
        tmp.add_(vb)
        cf_nll["temp_plus_mean_vocab"][gi] = score_seq(tmp, tgt)
        del tmp

        tmp = z0 + vb
        cf_nll["mean_vocab_only"][gi] = score_seq(tmp, tgt)
        del tmp

        dz_res = dz - vb - al * z0
        tmp = z0 + dz_res
        cf_nll["residual_not_setwide_only"][gi] = score_seq(tmp, tgt)
        del tmp

        # Exact 2-fold half-passage cross-fitting on the matched positions
        L = b - a
        rb_h0 = dz_res[:mid].mean(dim=0, keepdim=True)
        rb_h1 = dz_res[mid:].mean(dim=0, keepdim=True)
        rb_xf = torch.cat([rb_h1.expand(mid, -1), rb_h0.expand(L - mid, -1)], dim=0)
        del rb_h0, rb_h1

        tmp = z0 + rb_xf
        cf_nll["passage_mean_residual_xfit_only"][gi] = score_seq(tmp, tgt)
        del tmp

        tmp = z0 + (dz_res - rb_xf)
        cf_nll["within_passage_remainder_xfit_only"][gi] = score_seq(tmp, tgt)
        del tmp, rb_xf, dz_res, z0, ze, dz, tgt

    torch.cuda.empty_cache()
    return d5.finalize_cf_arrays(cf_nll, item_tok)


def nll_vec_at_T(lg: torch.Tensor, tgt: torch.Tensor, T: float, chunk_tok: int = 32) -> np.ndarray:
    """Exact per-token FP32 NLL vector at a single scalar temperature T."""
    L = int(lg.shape[0])
    invT = 1.0 / float(T)
    out = np.empty(L, dtype=np.float64)
    for c0 in range(0, L, chunk_tok):
        c1 = min(L, c0 + chunk_tok)
        sl = lg[c0:c1] * invT
        mx = sl.max(dim=-1, keepdim=True).values
        sh = sl - mx
        lse = torch.log(torch.exp(sh).sum(dim=-1))
        tg = sh.gather(1, tgt[c0:c1].unsqueeze(1)).squeeze(1)
        out[c0:c1] = (lse - tg).double().cpu().numpy()
    return out


def entropy_and_kl_vec(z0: torch.Tensor, ze: torch.Tensor, chunk_tok: int = 32):
    """Exact FP32 per-token base entropy, edit entropy, and KL(p_base || p_edit) at T=1."""
    L = int(z0.shape[0])
    h0_sum = he_sum = kl_sum = 0.0
    for c0 in range(0, L, chunk_tok):
        c1 = min(L, c0 + chunk_tok)
        lp0 = torch.log_softmax(z0[c0:c1], dim=-1)
        lpe = torch.log_softmax(ze[c0:c1], dim=-1)
        p0 = torch.exp(lp0)
        pe = torch.exp(lpe)
        h0_sum += float((-(p0 * lp0).sum(dim=-1)).double().sum().item())
        he_sum += float((-(pe * lpe).sum(dim=-1)).double().sum().item())
        kl_sum += float((p0 * (lp0 - lpe)).sum(dim=-1).double().sum().item())
    return h0_sum, he_sum, kl_sum


@torch.no_grad()
def full_token_class_and_pos_breakdown(
    model_base, model_edit, seqs, groups, base_nll_mat, base_tok_arr,
    seq_cls_list, class_names, score_seq, pad_id, dev,
    is_code: bool = False, collect_tok_contrib: bool = False, V: int = 151936, batch_size: int = 2,
):
    """Run exact 2-fold OOF set-wide + 2-fold half-passage cross-fitted decomposition on 100% of tokens,
    recording exact per-token cv2 delta NLL broken down by:
      - token class (`class_names`)
      - position bin (`POS_BINS`)
      - per-item sums (for 10k item bootstrap CIs on every class & position bin!)
      - optional token-id total contribution vector (for dev_code top-30 gaining tokens) & entropy/KL."""
    model_base.eval()
    model_edit.eval()
    uniq_g = sorted(set(groups))
    g_to_idx = {g: i for i, g in enumerate(uniq_g)}
    n_items = len(uniq_g)
    item_fold = np.array([i % 2 for i in range(n_items)], dtype=np.int32)
    is_multichunk = len(seqs) > n_items

    # Pass 1: OOF (v_bar, alpha) + multi-chunk half-article sums + full_edit/base/within_xfit temperature selection!
    sum_dz = [torch.zeros(V, dtype=torch.float64, device=dev) for _ in (0, 1)]
    sum_z0 = [torch.zeros(V, dtype=torch.float64, device=dev) for _ in (0, 1)]
    sum_z0_sq = [0.0, 0.0]
    sum_z0_dz = [0.0, 0.0]
    n_tok_f = [0, 0]

    art_sum_dz_h = [np.zeros((n_items, V), dtype=np.float64), np.zeros((n_items, V), dtype=np.float64)] if is_multichunk else None
    art_sum_z0_h = [np.zeros((n_items, V), dtype=np.float64), np.zeros((n_items, V), dtype=np.float64)] if is_multichunk else None
    art_tok_h = [np.zeros(n_items, dtype=np.int64), np.zeros(n_items, dtype=np.int64)] if is_multichunk else None
    art_mid = (base_tok_arr // 2) if is_multichunk else None
    art_cur1 = np.zeros(n_items, dtype=np.int64) if is_multichunk else None

    h0_tot = he_tot = kl_tot = 0.0
    for s in range(0, len(seqs), batch_size):
        batch = seqs[s : s + batch_size]
        b_grps = groups[s : s + batch_size]
        ml = max(len(x) for x in batch)
        inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
        attn = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
        for bi, ids in enumerate(batch):
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
            attn[bi, : len(ids)] = 1
        lg_b = model_base(input_ids=inp, attention_mask=attn, use_cache=False).logits
        lg_e = model_edit(input_ids=inp, attention_mask=attn, use_cache=False).logits
        for bi, (ids, grp) in enumerate(zip(batch, b_grps)):
            L = len(ids) - 1
            gi = g_to_idx[grp]
            f = int(item_fold[gi])
            z0c = lg_b[bi, :L].float()
            z0c = z0c - z0c.mean(dim=-1, keepdim=True)
            zec = lg_e[bi, :L].float()
            zec = zec - zec.mean(dim=-1, keepdim=True)
            if is_code:
                h0_s, he_s, kl_s = entropy_and_kl_vec(z0c, zec)
                h0_tot += h0_s
                he_tot += he_s
                kl_tot += kl_s
            dzc = zec - z0c
            sum_dz[f] += dzc.double().sum(dim=0)
            sum_z0[f] += z0c.double().sum(dim=0)
            sum_z0_sq[f] += float((z0c.double() ** 2).sum().item())
            sum_z0_dz[f] += float((z0c.double() * dzc.double()).sum().item())
            n_tok_f[f] += L
            if is_multichunk:
                c0 = int(art_cur1[gi])
                m_a = int(art_mid[gi])
                n0 = max(0, min(L, m_a - c0))
                if n0 > 0:
                    art_sum_dz_h[0][gi] += dzc[:n0].double().sum(dim=0).cpu().numpy()
                    art_sum_z0_h[0][gi] += z0c[:n0].double().sum(dim=0).cpu().numpy()
                    art_tok_h[0][gi] += n0
                if n0 < L:
                    art_sum_dz_h[1][gi] += dzc[n0:].double().sum(dim=0).cpu().numpy()
                    art_sum_z0_h[1][gi] += z0c[n0:].double().sum(dim=0).cpu().numpy()
                    art_tok_h[1][gi] += (L - n0)
                art_cur1[gi] += L
            del z0c, zec, dzc
        del lg_b, lg_e, inp, attn
    torch.cuda.empty_cache()

    v_bar = [(sum_dz[f] / max(1, n_tok_f[f])).float() for f in (0, 1)]
    alpha_f = []
    for f in (0, 1):
        num = sum_z0_dz[f] - float((v_bar[f].double() * sum_z0[f]).sum().item())
        alpha_f.append(float(num / max(1e-12, sum_z0_sq[f])))

    art_r_bar_h = None
    if is_multichunk:
        v_np = [v_bar[0].double().cpu().numpy(), v_bar[1].double().cpu().numpy()]
        art_r_bar_h = [np.zeros((n_items, V), dtype=np.float32), np.zeros((n_items, V), dtype=np.float32)]
        for gi in range(n_items):
            tr_f = 1 - int(item_fold[gi])
            for hf in (0, 1):
                Lh = max(1, int(art_tok_h[hf][gi]))
                art_r_bar_h[hf][gi] = ((art_sum_dz_h[hf][gi] / Lh) - v_np[tr_f] - alpha_f[tr_f] * (art_sum_z0_h[hf][gi] / Lh)).astype(np.float32)
        del art_sum_dz_h, art_sum_z0_h

    # Pass 2: compute exact 31-T grid for CF_SUB to get exact 2-fold cv2_T[0/1] for each counterfactual
    cf_nll = {c: np.zeros((n_items, len(T_GRID)), dtype=np.float64) for c in CF_SUB}
    cf_nll["base"] = base_nll_mat.copy()
    art_cur2 = np.zeros(n_items, dtype=np.int64) if is_multichunk else None

    for s in range(0, len(seqs), batch_size):
        batch = seqs[s : s + batch_size]
        b_grps = groups[s : s + batch_size]
        ml = max(len(x) for x in batch)
        inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
        attn = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
        for bi, ids in enumerate(batch):
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
            attn[bi, : len(ids)] = 1
        lg_b = model_base(input_ids=inp, attention_mask=attn, use_cache=False).logits
        lg_e = model_edit(input_ids=inp, attention_mask=attn, use_cache=False).logits
        for bi, (ids, grp) in enumerate(zip(batch, b_grps)):
            L = len(ids) - 1
            gi = g_to_idx[grp]
            tr_f = 1 - int(item_fold[gi])
            vb = v_bar[tr_f].unsqueeze(0)
            al = alpha_f[tr_f]
            tgt = inp[bi, 1 : L + 1]
            z0c = lg_b[bi, :L].float()
            z0c = z0c - z0c.mean(dim=-1, keepdim=True)
            zec = lg_e[bi, :L].float()
            zec = zec - zec.mean(dim=-1, keepdim=True)
            dzc = zec - z0c

            cf_nll["full_edit"][gi] += score_seq(zec, tgt)
            tmp = z0c * (1.0 + al)
            cf_nll["temp_only"][gi] += score_seq(tmp, tgt)
            tmp.add_(vb)
            cf_nll["temp_plus_mean_vocab"][gi] += score_seq(tmp, tgt)
            del tmp
            tmp = z0c + vb
            cf_nll["mean_vocab_only"][gi] += score_seq(tmp, tgt)
            del tmp
            dz_res = dzc - vb - al * z0c
            tmp = z0c + dz_res
            cf_nll["residual_not_setwide_only"][gi] += score_seq(tmp, tgt)
            del tmp

            if is_multichunk:
                c0 = int(art_cur2[gi])
                m_a = int(art_mid[gi])
                n0 = max(0, min(L, m_a - c0))
                art_cur2[gi] += L
                if n0 == L:
                    rb_xf = torch.from_numpy(art_r_bar_h[1][gi]).to(dev).unsqueeze(0).expand(L, -1)
                elif n0 == 0:
                    rb_xf = torch.from_numpy(art_r_bar_h[0][gi]).to(dev).unsqueeze(0).expand(L, -1)
                else:
                    rb_xf = torch.cat([
                        torch.from_numpy(art_r_bar_h[1][gi]).to(dev).unsqueeze(0).expand(n0, -1),
                        torch.from_numpy(art_r_bar_h[0][gi]).to(dev).unsqueeze(0).expand(L - n0, -1),
                    ], dim=0)
            else:
                mid = max(1, L // 2)
                if L >= 2:
                    rb_h0 = dz_res[:mid].mean(dim=0, keepdim=True)
                    rb_h1 = dz_res[mid:].mean(dim=0, keepdim=True)
                    rb_xf = torch.cat([rb_h1.expand(mid, -1), rb_h0.expand(L - mid, -1)], dim=0)
                    del rb_h0, rb_h1
                else:
                    rb_xf = torch.zeros_like(dz_res)

            tmp = z0c + rb_xf
            cf_nll["passage_mean_residual_xfit_only"][gi] += score_seq(tmp, tgt)
            del tmp
            tmp = z0c + (dz_res - rb_xf)
            cf_nll["within_passage_remainder_xfit_only"][gi] += score_seq(tmp, tgt)
            del tmp, rb_xf, dz_res, z0c, zec, dzc
        del lg_b, lg_e, inp, attn
    torch.cuda.empty_cache()

    cf_fin = d5.finalize_cf_arrays(cf_nll, base_tok_arr)
    T_base = cf_fin["base"]["cv2_T"]
    T_map = {c: cf_fin[c]["cv2_T"] for c in ("full_edit", "mean_vocab_only", "residual_not_setwide_only", "passage_mean_residual_xfit_only", "within_passage_remainder_xfit_only")}

    # Pass 3: exact per-token cv2 delta NLL at the fitted fold temperatures, grouped by class & position bin
    tracked_cfs = ("full_edit", "mean_vocab_only", "residual_not_setwide_only", "passage_mean_residual_xfit_only", "within_passage_remainder_xfit_only")
    cls_item_delta = {c: {cn: np.zeros(n_items, dtype=np.float64) for cn in class_names} for c in tracked_cfs}
    cls_item_tok = {cn: np.zeros(n_items, dtype=np.int64) for cn in class_names}
    pos_item_delta = {c: {pb[0]: np.zeros(n_items, dtype=np.float64) for pb in POS_BINS} for c in tracked_cfs}
    pos_item_tok = {pb[0]: np.zeros(n_items, dtype=np.int64) for pb in POS_BINS}
    tok_contrib_full = np.zeros(V, dtype=np.float64) if collect_tok_contrib else None
    tok_contrib_wx = np.zeros(V, dtype=np.float64) if collect_tok_contrib else None
    tok_counts = np.zeros(V, dtype=np.int64) if collect_tok_contrib else None

    art_cur3 = np.zeros(n_items, dtype=np.int64) if is_multichunk else None
    for s in range(0, len(seqs), batch_size):
        batch = seqs[s : s + batch_size]
        b_grps = groups[s : s + batch_size]
        ml = max(len(x) for x in batch)
        inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
        attn = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
        for bi, ids in enumerate(batch):
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
            attn[bi, : len(ids)] = 1
        lg_b = model_base(input_ids=inp, attention_mask=attn, use_cache=False).logits
        lg_e = model_edit(input_ids=inp, attention_mask=attn, use_cache=False).logits
        for bi, (ids, grp) in enumerate(zip(batch, b_grps)):
            seq_idx = s + bi
            L = len(ids) - 1
            gi = g_to_idx[grp]
            f = int(item_fold[gi])
            tr_f = 1 - f
            vb = v_bar[tr_f].unsqueeze(0)
            al = alpha_f[tr_f]
            tgt = inp[bi, 1 : L + 1]
            tgt_np = np.asarray(ids[1:], dtype=np.int64)
            z0c = lg_b[bi, :L].float()
            z0c = z0c - z0c.mean(dim=-1, keepdim=True)
            zec = lg_e[bi, :L].float()
            zec = zec - zec.mean(dim=-1, keepdim=True)
            dzc = zec - z0c
            dz_res = dzc - vb - al * z0c

            if is_multichunk:
                c0 = int(art_cur3[gi])
                m_a = int(art_mid[gi])
                n0 = max(0, min(L, m_a - c0))
                art_cur3[gi] += L
                if n0 == L:
                    rb_xf = torch.from_numpy(art_r_bar_h[1][gi]).to(dev).unsqueeze(0).expand(L, -1)
                elif n0 == 0:
                    rb_xf = torch.from_numpy(art_r_bar_h[0][gi]).to(dev).unsqueeze(0).expand(L, -1)
                else:
                    rb_xf = torch.cat([
                        torch.from_numpy(art_r_bar_h[1][gi]).to(dev).unsqueeze(0).expand(n0, -1),
                        torch.from_numpy(art_r_bar_h[0][gi]).to(dev).unsqueeze(0).expand(L - n0, -1),
                    ], dim=0)
            else:
                mid = max(1, L // 2)
                if L >= 2:
                    rb_h0 = dz_res[:mid].mean(dim=0, keepdim=True)
                    rb_h1 = dz_res[mid:].mean(dim=0, keepdim=True)
                    rb_xf = torch.cat([rb_h1.expand(mid, -1), rb_h0.expand(L - mid, -1)], dim=0)
                    del rb_h0, rb_h1
                else:
                    rb_xf = torch.zeros_like(dz_res)

            nll_base = nll_vec_at_T(z0c, tgt, T_base[f])
            deltas = {
                "full_edit": nll_vec_at_T(zec, tgt, T_map["full_edit"][f]) - nll_base,
                "mean_vocab_only": nll_vec_at_T(z0c + vb, tgt, T_map["mean_vocab_only"][f]) - nll_base,
                "residual_not_setwide_only": nll_vec_at_T(z0c + dz_res, tgt, T_map["residual_not_setwide_only"][f]) - nll_base,
                "passage_mean_residual_xfit_only": nll_vec_at_T(z0c + rb_xf, tgt, T_map["passage_mean_residual_xfit_only"][f]) - nll_base,
                "within_passage_remainder_xfit_only": nll_vec_at_T(z0c + (dz_res - rb_xf), tgt, T_map["within_passage_remainder_xfit_only"][f]) - nll_base,
            }
            cls_arr = seq_cls_list[seq_idx]
            if not is_code:
                # prose class index: 0=quote_dash_punct, 1=whitespace_only, 2=word_initial, 3=word_continuation, 4=other_symbol
                masks = {
                    "punct_quote_dash_ws": (cls_arr == 0) | (cls_arr == 1),
                    "quote_dash_punct": cls_arr == 0,
                    "whitespace_only": cls_arr == 1,
                    "word_initial": cls_arr == 2,
                    "word_continuation": cls_arr == 3,
                    "other_symbol": cls_arr == 4,
                }
            else:
                masks = {cn: (cls_arr == ci) for ci, cn in enumerate(CODE_CLASSES)}

            for cn, mk in masks.items():
                cnt = int(mk.sum())
                if cnt > 0:
                    cls_item_tok[cn][gi] += cnt
                    for cf_k in tracked_cfs:
                        cls_item_delta[cf_k][cn][gi] += float(deltas[cf_k][mk].sum())

            pos_idx = np.arange(L, dtype=np.int64)
            for pname, lo, hi in POS_BINS:
                mk = (pos_idx >= lo) & (pos_idx <= hi)
                cnt = int(mk.sum())
                if cnt > 0:
                    pos_item_tok[pname][gi] += cnt
                    for cf_k in tracked_cfs:
                        pos_item_delta[cf_k][pname][gi] += float(deltas[cf_k][mk].sum())

            if collect_tok_contrib:
                np.add.at(tok_contrib_full, tgt_np, deltas["full_edit"])
                np.add.at(tok_contrib_wx, tgt_np, deltas["within_passage_remainder_xfit_only"])
                np.add.at(tok_counts, tgt_np, 1)

            del rb_xf, dz_res, z0c, zec, dzc
        del lg_b, lg_e, inp, attn
    torch.cuda.empty_cache()

    tot_tok = int(base_tok_arr.sum())
    extra = {}
    if is_code:
        extra["entropy_base_T1"] = round(h0_tot / max(1, tot_tok), 6)
        extra["entropy_edit_T1"] = round(he_tot / max(1, tot_tok), 6)
        extra["token_kl_T1"] = round(kl_tot / max(1, tot_tok), 6)
    return {
        "cf": cf_fin,
        "cls_item_delta": cls_item_delta,
        "cls_item_tok": cls_item_tok,
        "pos_item_delta": pos_item_delta,
        "pos_item_tok": pos_item_tok,
        "tok_contrib_full": tok_contrib_full,
        "tok_contrib_wx": tok_contrib_wx,
        "tok_counts": tok_counts,
        **extra,
    }


def summarize_delta_item_arrays(runs_5_delta_arrs, tok_arr):
    """5-seed paired t-CI + 10k item-bootstrap CI for a delta sum array (n_items,) over token weights `tok_arr`."""
    tot = int(np.sum(tok_arr))
    if tot == 0:
        return {"n_tokens": 0, "mean_delta_nats": 0.0}
    seed_vals = [float(np.sum(a) / tot) for a in runs_5_delta_arrs]
    zeros = [np.zeros_like(runs_5_delta_arrs[0]).tolist() for _ in runs_5_delta_arrs]
    pos_lists = [a.tolist() for a in runs_5_delta_arrs]
    return {
        "n_tokens": tot,
        "paired_seed_ci95": diag257.sample_stats(seed_vals),
        "item_boot_ci95": diag257.item_bootstrap_nll(pos_lists, zeros, tok_arr.tolist()),
    }


def summarize_split_classes_and_pos(runs_5, class_names):
    """Aggregate class & position breakdowns across 5 seeds with mean delta AND contribution share."""
    out = {"by_class": {}, "by_position": {}}
    tot_tok = int(sum(runs_5[0]["cf"]["base"]["item_tok"]))
    for cf_k in ("full_edit", "mean_vocab_only", "residual_not_setwide_only", "passage_mean_residual_xfit_only", "within_passage_remainder_xfit_only"):
        tot_delta_5 = [
            float(runs_5[si]["cf"][cf_k]["cv2_nll"] - runs_5[si]["cf"]["base"]["cv2_nll"]) * tot_tok
            for si in range(len(runs_5))
        ]
        tot_delta_mean = float(np.mean(tot_delta_5))
        out["by_class"][cf_k] = {}
        for cn in class_names:
            tok_arr = runs_5[0]["cls_item_tok"][cn]
            d_list = [r["cls_item_delta"][cf_k][cn] for r in runs_5]
            st = summarize_delta_item_arrays(d_list, tok_arr)
            st["token_share"] = round(int(tok_arr.sum()) / max(1, tot_tok), 5)
            cls_tot_mean = float(np.mean([float(np.sum(a)) for a in d_list]))
            st["contrib_nats_of_total"] = round(cls_tot_mean / max(1, tot_tok), 6)
            st["contrib_share_of_total_delta"] = round(cls_tot_mean / tot_delta_mean, 4) if abs(tot_delta_mean) > 1e-9 else None
            out["by_class"][cf_k][cn] = st

        out["by_position"][cf_k] = {}
        for pname, _, _ in POS_BINS:
            tok_arr = runs_5[0]["pos_item_tok"][pname]
            d_list = [r["pos_item_delta"][cf_k][pname] for r in runs_5]
            st = summarize_delta_item_arrays(d_list, tok_arr)
            st["token_share"] = round(int(tok_arr.sum()) / max(1, tot_tok), 5)
            pos_tot_mean = float(np.mean([float(np.sum(a)) for a in d_list]))
            st["contrib_nats_of_total"] = round(pos_tot_mean / max(1, tot_tok), 6)
            st["contrib_share_of_total_delta"] = round(pos_tot_mean / tot_delta_mean, 4) if abs(tot_delta_mean) > 1e-9 else None
            out["by_position"][cf_k][pname] = st
    return out


def summarize_paired_class_diff(runs_a, runs_b, class_names):
    """5-seed paired difference `a - b` by class and position bin (dual CIs)."""
    out = {"by_class": {}, "by_position": {}}
    for cf_k in ("full_edit", "within_passage_remainder_xfit_only"):
        out["by_class"][cf_k] = {}
        for cn in class_names:
            tok_arr = runs_a[0]["cls_item_tok"][cn]
            diffs = [ra["cls_item_delta"][cf_k][cn] - rb["cls_item_delta"][cf_k][cn] for ra, rb in zip(runs_a, runs_b)]
            out["by_class"][cf_k][cn] = summarize_delta_item_arrays(diffs, tok_arr)
        out["by_position"][cf_k] = {}
        for pname, _, _ in POS_BINS:
            tok_arr = runs_a[0]["pos_item_tok"][pname]
            diffs = [ra["pos_item_delta"][cf_k][pname] - rb["pos_item_delta"][cf_k][pname] for ra, rb in zip(runs_a, runs_b)]
            out["by_position"][cf_k][pname] = summarize_delta_item_arrays(diffs, tok_arr)
    return out


def adapter_layer_norms(state: dict):
    sq_early = sq_late = 0.0
    for tag, st in state.items():
        li = int(tag.split(".")[0][1:])
        dw = (st["lora_B"].float() @ st["lora_A"].float()) * float(st["scale"])
        s2 = float((dw ** 2).sum().item())
        if li <= 14:
            sq_early += s2
        else:
            sq_late += s2
    return {
        "fro_L2_14": round(math.sqrt(sq_early), 5),
        "fro_L15_20": round(math.sqrt(sq_late), 5),
        "fro_total": round(math.sqrt(sq_early + sq_late), 5),
    }


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = ev.default_paths()
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(ev.MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    book_split = json.loads((ROOT / "held_gut_enlarged_book_split.json").read_text())
    unseen_idx = book_split["unseen_indices"]

    d_t = dict(np.load(paths["targets_npz"], allow_pickle=True))
    d_c = dict(np.load(EXP258_DIR / "targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
    fit_idx, _ = rec.select_stratified_indices(d_t["tr_domains"], n_fit=1200, seed=2026)
    raw_sets, _ = ex.build_enlarged_eval_sets(tok, paths, d_t, d_c, fit_idx)

    enl_seqs = raw_sets["held_gut_enlarged"][0]
    splits = {
        "held_gut_unseen_books": ([enl_seqs[i] for i in unseen_idx], list(range(len(unseen_idx)))),
        "wikitext2": raw_sets["wikitext2"],
        "dev_code": raw_sets["dev_code"],
    }

    model_base = AutoModelForCausalLM.from_pretrained(ev.MODEL_ID, dtype=torch.float32, attn_implementation="sdpa").to(dev)
    model_base.eval()
    model_edit = AutoModelForCausalLM.from_pretrained(ev.MODEL_ID, dtype=torch.float32, attn_implementation="sdpa").to(dev)
    model_edit.eval()
    V = int(model_base.config.vocab_size)
    score_seq = d5.make_tgrid_scorer(dev)

    print("[INIT] Precomputing vocabulary prose/code flags & token-class masks...", flush=True)
    vflags = _build_vocab_prose_flags(tok, V)
    cls_maps = {
        "held_gut_unseen_books": [classify_prose_sequence(ids, vflags) for ids in splits["held_gut_unseen_books"][0]],
        "wikitext2": [classify_prose_sequence(ids, vflags) for ids in splits["wikitext2"][0]],
        "dev_code": [classify_code_sequence(ids, tok, vflags) for ids in splits["dev_code"][0]],
    }

    # Attach Exp 257 LoRA wrappers ONCE (`LoRALinearWrap` uses `.active`)
    wrappers = []
    for li in rec.ACTIVE_LAYERS:
        layer = model_edit.model.layers[li]
        for mod_name, parent, attr in (("o_proj", layer.self_attn, "o_proj"), ("down_proj", layer.mlp, "down_proj")):
            w = rec.LoRALinearWrap(getattr(parent, attr), r=24, alpha=24.0)
            setattr(parent, attr, w)
            wrappers.append((f"L{li}.{mod_name}", li, parent, attr, w))

    # Preload all 15 adapter state dicts into CPU RAM (~25 MB total) + record layer norms
    adapters_cpu = {}
    layer_norm_summary = {}
    for arm in ARMS_3:
        adapters_cpu[arm] = {}
        norms = []
        for sd in SEEDS:
            ap = ADAPTER_DIR / f"{arm}_s{sd}.pt"
            assert ap.exists(), f"Missing adapter {ap}!"
            st = torch.load(ap, map_location="cpu", weights_only=True)
            adapters_cpu[arm][sd] = st
            norms.append(adapter_layer_norms(st))
        layer_norm_summary[arm] = {
            "fro_L2_14": diag257.sample_stats([x["fro_L2_14"] for x in norms]),
            "fro_L15_20": diag257.sample_stats([x["fro_L15_20"] for x in norms]),
            "fro_total": diag257.sample_stats([x["fro_total"] for x in norms]),
        }
    print("[INIT] Adapter norms (L2..14 / L15..20):", {a: (layer_norm_summary[a]["fro_L2_14"]["mean"], layer_norm_summary[a]["fro_L15_20"]["mean"]) for a in ARMS_3}, flush=True)

    def load_adapter_cond(arm: str, sd: int, cn: str):
        state = adapters_cpu[arm][sd]
        with torch.no_grad():
            for tag, li, _, _, w in wrappers:
                st = state[tag]
                w.lora_A.copy_(st["lora_A"].to(dev))
                w.lora_B.copy_(st["lora_B"].to(dev))
                w.scale = float(st["scale"])
                if cn == "a_all_on":
                    w.active = True
                elif cn == "b_zero_L15_20":
                    w.active = bool(li <= 14)
                elif cn == "c_zero_L2_14":
                    w.active = bool(li >= 15)
                else:
                    raise ValueError(f"Unknown cond {cn}")

    # =========================================================================
    # PART 1 (Item 2a): Context-length truncation k = 1, 2, 4, 8, 16, 32, 64, full
    # =========================================================================
    print("\n=== PART 1 (Item 2a): Context-Length Truncation k=1..64,full ===", flush=True)
    ctx_report = {}
    for sn, n_per in (("held_gut_unseen_books", 24), ("wikitext2", 160)):
        sq, gr = splits[sn]
        items = build_matched_context_targets(sq, gr, n_per_item=n_per, min_t=64)
        flat_targets = [pair for it in items for pair in it["targets"]]
        tgt_ids = np.array([sq[si][t + 1] for si, t in flat_targets], dtype=np.int64)
        print(f"[PART1:{sn}] items={len(items)} matched_targets={len(flat_targets)} (all t>=64)", flush=True)

        ctx_report[sn] = {
            "n_items": len(items),
            "n_matched_targets": len(flat_targets),
            "min_t": 64,
            "by_k": {},
        }
        for k_val in list(K_LIST) + ["full"]:
            tk0 = time.time()
            k_key = f"k_{k_val}" if isinstance(k_val, int) else "k_full"
            bs_k = 256 if (isinstance(k_val, int) and k_val <= 16) else (128 if (isinstance(k_val, int) and k_val <= 32) else 64)
            if isinstance(k_val, int):
                z0_cpu = forward_k_windows_logits_cpu(model_base, sq, flat_targets, k_val, pad_id, dev, batch_size=bs_k)
            else:
                z0_cpu = forward_full_matched_logits_cpu(model_base, sq, flat_targets, pad_id, dev, batch_size=4)

            k_runs = {arm: {cn: [] for cn in CONDS_2} for arm in ARMS_2}
            for arm in ARMS_2:
                for sd in SEEDS:
                    for cn in CONDS_2:
                        load_adapter_cond(arm, sd, cn)
                        if isinstance(k_val, int):
                            ze_cpu = forward_k_windows_logits_cpu(model_edit, sq, flat_targets, k_val, pad_id, dev, batch_size=bs_k)
                        else:
                            ze_cpu = forward_full_matched_logits_cpu(model_edit, sq, flat_targets, pad_id, dev, batch_size=4)
                        cf_fin = score_matched_decomp_from_cpu_logits(z0_cpu, ze_cpu, tgt_ids, items, score_seq, dev)
                        k_runs[arm][cn].append({"seed": sd, "cf": cf_fin})
                        del ze_cpu
            del z0_cpu
            gc.collect()

            # Summarize vs base AND true - shuf (differences only, dual CIs)
            k_summary = {
                "base_cv2_nll": k_runs["true_stratified_r3"]["a_all_on"][0]["cf"]["base"]["cv2_nll"],
                "base_raw_T1": k_runs["true_stratified_r3"]["a_all_on"][0]["cf"]["base"]["nll_T1"],
                "by_arm_and_cond": {},
                "true_minus_shuf": {},
            }
            for arm in ARMS_2:
                k_summary["by_arm_and_cond"][arm] = {}
                for cn in CONDS_2:
                    k_summary["by_arm_and_cond"][arm][cn] = {}
                    for cf_k in ("full_edit", "mean_vocab_only", "residual_not_setwide_only", "passage_mean_residual_xfit_only", "within_passage_remainder_xfit_only"):
                        k_summary["by_arm_and_cond"][arm][cn][cf_k] = {
                            "raw_T1": d5.paired_dual_ci(k_runs[arm][cn], k_runs[arm][cn], cf_k, "base", metric="raw"),
                            "temp_scaled_cv2": d5.paired_dual_ci(k_runs[arm][cn], k_runs[arm][cn], cf_k, "base", metric="cv2"),
                        }
            for cn in CONDS_2:
                k_summary["true_minus_shuf"][cn] = {}
                for cf_k in ("full_edit", "mean_vocab_only", "residual_not_setwide_only", "passage_mean_residual_xfit_only", "within_passage_remainder_xfit_only"):
                    k_summary["true_minus_shuf"][cn][cf_k] = {
                        "raw_T1": d5.paired_dual_ci(k_runs["true_stratified_r3"][cn], k_runs["shuffle_within_domain"][cn], cf_k, cf_k, metric="raw"),
                        "temp_scaled_cv2": d5.paired_dual_ci(k_runs["true_stratified_r3"][cn], k_runs["shuffle_within_domain"][cn], cf_k, cf_k, metric="cv2"),
                    }
            ctx_report[sn]["by_k"][k_key] = k_summary
            ta = k_summary["by_arm_and_cond"]["true_stratified_r3"]["a_all_on"]["within_passage_remainder_xfit_only"]["temp_scaled_cv2"]["paired_seed_ci95"]["mean"]
            tb = k_summary["by_arm_and_cond"]["true_stratified_r3"]["b_zero_L15_20"]["within_passage_remainder_xfit_only"]["temp_scaled_cv2"]["paired_seed_ci95"]["mean"]
            sa = k_summary["by_arm_and_cond"]["shuffle_within_domain"]["a_all_on"]["within_passage_remainder_xfit_only"]["temp_scaled_cv2"]["paired_seed_ci95"]["mean"]
            sb = k_summary["by_arm_and_cond"]["shuffle_within_domain"]["b_zero_L15_20"]["within_passage_remainder_xfit_only"]["temp_scaled_cv2"]["paired_seed_ci95"]["mean"]
            print(f"  [{sn} {k_key:6s}] ({time.time()-tk0:.1f}s) base={k_summary['base_cv2_nll']:.4f} | within_xfit: a(true={ta:+.5f}, shuf={sa:+.5f}) | b(true={tb:+.5f}, shuf={sb:+.5f})", flush=True)

    # =========================================================================
    # PART 2 (Item 2b): 100%-token class & position breakdown on unseen_gut & wikitext2
    # =========================================================================
    print("\n=== PART 2 (Item 2b): 100%-Token Class & Position Breakdown ===", flush=True)
    base_cache = {}
    for sn in ("held_gut_unseen_books", "wikitext2", "dev_code"):
        sq, gr = splits[sn]
        base_cache[sn] = d5.eval_base_once(model_base, sq, gr, score_seq, pad_id, dev, batch_size=4)

    prose_bd_report = {}
    for sn in ("held_gut_unseen_books", "wikitext2"):
        sq, gr = splits[sn]
        b_nll, b_tok = base_cache[sn]
        runs_p = {arm: {cn: [] for cn in CONDS_2} for arm in ARMS_2}
        for arm in ARMS_2:
            for sd in SEEDS:
                for cn in CONDS_2:
                    t_s = time.time()
                    load_adapter_cond(arm, sd, cn)
                    r = full_token_class_and_pos_breakdown(
                        model_base, model_edit, sq, gr, b_nll, b_tok,
                        cls_maps[sn], PROSE_CLASSES, score_seq, pad_id, dev,
                        is_code=False, collect_tok_contrib=False, V=V, batch_size=2,
                    )
                    runs_p[arm][cn].append(r)
                    print(f"  [PART2:{sn} {arm:21s} {cn:13s} s={sd}] ({time.time()-t_s:.1f}s) full={r['cf']['full_edit']['cv2_nll']-r['cf']['base']['cv2_nll']:+.5f} within_x={r['cf']['within_passage_remainder_xfit_only']['cv2_nll']-r['cf']['base']['cv2_nll']:+.5f}", flush=True)
        prose_bd_report[sn] = {
            "by_arm_and_cond": {
                arm: {cn: summarize_split_classes_and_pos(runs_p[arm][cn], PROSE_CLASSES) for cn in CONDS_2}
                for arm in ARMS_2
            },
            "true_minus_shuf": {
                cn: summarize_paired_class_diff(runs_p["true_stratified_r3"][cn], runs_p["shuffle_within_domain"][cn], PROSE_CLASSES)
                for cn in CONDS_2
            },
        }
        del runs_p
        gc.collect()

    # =========================================================================
    # PART 3 (Item 3): Dedicated 5-seed dev_code investigation (a, b, AND c_zero_L2_14)
    # =========================================================================
    print("\n=== PART 3 (Item 3): Dedicated 5-seed dev_code Investigation ===", flush=True)
    sq_c, gr_c = splits["dev_code"]
    b_nll_c, b_tok_c = base_cache["dev_code"]
    tot_tok_c = int(b_tok_c.sum())
    runs_c = {arm: {cn: [] for cn in CONDS_3} for arm in ARMS_3}
    for arm in ARMS_3:
        for sd in SEEDS:
            for cn in CONDS_3:
                load_adapter_cond(arm, sd, cn)
                r = full_token_class_and_pos_breakdown(
                    model_base, model_edit, sq_c, gr_c, b_nll_c, b_tok_c,
                    cls_maps["dev_code"], CODE_CLASSES, score_seq, pad_id, dev,
                    is_code=True, collect_tok_contrib=True, V=V, batch_size=2,
                )
                runs_c[arm][cn].append(r)
        print(
            f"  [PART3:dev_code {arm:21s}] "
            + " | ".join(
                f"{cn}: full={np.mean([r['cf']['full_edit']['cv2_nll']-r['cf']['base']['cv2_nll'] for r in runs_c[arm][cn]]):+.5f} "
                f"wx={np.mean([r['cf']['within_passage_remainder_xfit_only']['cv2_nll']-r['cf']['base']['cv2_nll'] for r in runs_c[arm][cn]]):+.5f} "
                f"KL={np.mean([r['token_kl_T1'] for r in runs_c[arm][cn]]):.5f}"
                for cn in CONDS_3
            ),
            flush=True,
        )

    def top_contrib_tokens(vec_5seed_mean: np.ndarray, counts_vec: np.ndarray, k: int = 30):
        # Most negative = largest NLL reduction (gain); most positive = largest NLL degradation
        gain_idx = np.argsort(vec_5seed_mean)[:k]
        hurt_idx = np.argsort(vec_5seed_mean)[-k:][::-1]
        def pack(idxs):
            return [
                {
                    "token_id": int(i),
                    "token": repr(vflags["tok_strs"][int(i)]),
                    "count": int(counts_vec[int(i)]),
                    "contrib_nats_of_total": round(float(vec_5seed_mean[int(i)] / max(1, tot_tok_c)), 6),
                    "mean_delta_per_occ": round(float(vec_5seed_mean[int(i)] / max(1, int(counts_vec[int(i)]))), 5),
                }
                for i in idxs if counts_vec[int(i)] > 0
            ]
        return {"top_gaining_tokens": pack(gain_idx), "top_hurting_tokens": pack(hurt_idx)}

    def per_item_dist(runs_5_a, runs_5_b, key_a, key_b):
        tok_arr = np.asarray(runs_5_a[0]["cf"]["base"]["item_tok"], dtype=np.float64)
        # 5-seed mean per-function delta (nats/token)
        diffs = np.mean(
            [
                (np.asarray(ra["cf"][key_a]["item_cv2_sum"]) - np.asarray(rb["cf"][key_b]["item_cv2_sum"])) / np.maximum(1.0, tok_arr)
                for ra, rb in zip(runs_5_a, runs_5_b)
            ],
            axis=0,
        )
        order = np.argsort(diffs)
        return {
            "n_functions": int(len(diffs)),
            "frac_improved_lt_0": round(float((diffs < 0).mean()), 4),
            "frac_improved_gt_0p01": round(float((diffs < -0.01).mean()), 4),
            "frac_hurt_gt_0p01": round(float((diffs > 0.01).mean()), 4),
            "quantiles": {
                "min": round(float(np.min(diffs)), 5),
                "p10": round(float(np.percentile(diffs, 10)), 5),
                "p25": round(float(np.percentile(diffs, 25)), 5),
                "median": round(float(np.median(diffs)), 5),
                "p75": round(float(np.percentile(diffs, 75)), 5),
                "p90": round(float(np.percentile(diffs, 90)), 5),
                "max": round(float(np.max(diffs)), 5),
            },
            "top10_improved_fn_idx_and_delta": [{"fn_idx": int(i), "n_tok": int(tok_arr[i]), "delta_cv2": round(float(diffs[i]), 5)} for i in order[:10]],
            "top10_hurt_fn_idx_and_delta": [{"fn_idx": int(i), "n_tok": int(tok_arr[i]), "delta_cv2": round(float(diffs[i]), 5)} for i in order[-10:][::-1]],
        }

    counts_c = runs_c["true_stratified_r3"]["a_all_on"][0]["tok_counts"]
    dev_code_report = {
        "n_functions": len(sq_c),
        "n_tokens": tot_tok_c,
        "base_T1": runs_c["true_stratified_r3"]["a_all_on"][0]["cf"]["base"]["nll_T1"],
        "base_cv2": runs_c["true_stratified_r3"]["a_all_on"][0]["cf"]["base"]["cv2_nll"],
        "base_cv2_T": runs_c["true_stratified_r3"]["a_all_on"][0]["cf"]["base"]["cv2_T"],
        "base_entropy_T1": runs_c["true_stratified_r3"]["a_all_on"][0]["entropy_base_T1"],
        "adapter_layer_norms": layer_norm_summary,
        "by_arm_and_cond": {},
        "paired_contrasts_true_minus_shuf": {},
        "per_function_distributions": {
            "shuf_a_minus_base_full": per_item_dist(runs_c["shuffle_within_domain"]["a_all_on"], runs_c["shuffle_within_domain"]["a_all_on"], "full_edit", "base"),
            "true_a_minus_base_full": per_item_dist(runs_c["true_stratified_r3"]["a_all_on"], runs_c["true_stratified_r3"]["a_all_on"], "full_edit", "base"),
            "shuf_a_minus_true_a_full": per_item_dist(runs_c["shuffle_within_domain"]["a_all_on"], runs_c["true_stratified_r3"]["a_all_on"], "full_edit", "full_edit"),
            "shuf_c_minus_base_full": per_item_dist(runs_c["shuffle_within_domain"]["c_zero_L2_14"], runs_c["shuffle_within_domain"]["c_zero_L2_14"], "full_edit", "base"),
        },
        "top30_token_contributions_full_cv2": {
            "shuf_a_minus_base": top_contrib_tokens(np.mean([r["tok_contrib_full"] for r in runs_c["shuffle_within_domain"]["a_all_on"]], axis=0), counts_c),
            "true_a_minus_base": top_contrib_tokens(np.mean([r["tok_contrib_full"] for r in runs_c["true_stratified_r3"]["a_all_on"]], axis=0), counts_c),
            "shuf_a_minus_true_a": top_contrib_tokens(
                np.mean([rs["tok_contrib_full"] - rt["tok_contrib_full"] for rs, rt in zip(runs_c["shuffle_within_domain"]["a_all_on"], runs_c["true_stratified_r3"]["a_all_on"])], axis=0),
                counts_c,
            ),
            "shuf_c_minus_base": top_contrib_tokens(np.mean([r["tok_contrib_full"] for r in runs_c["shuffle_within_domain"]["c_zero_L2_14"]], axis=0), counts_c),
        },
    }
    for arm in ARMS_3:
        dev_code_report["by_arm_and_cond"][arm] = {}
        for cn in CONDS_3:
            rr = runs_c[arm][cn]
            dev_code_report["by_arm_and_cond"][arm][cn] = {
                "entropy_edit_T1": diag257.sample_stats([r["entropy_edit_T1"] for r in rr]),
                "token_kl_T1": diag257.sample_stats([r["token_kl_T1"] for r in rr]),
                "fitted_cv2_T_full_by_seed": [r["cf"]["full_edit"]["cv2_T"] for r in rr],
                "counterfactuals_vs_base": {
                    cf_k: {
                        "raw_T1": d5.paired_dual_ci(rr, rr, cf_k, "base", metric="raw"),
                        "temp_scaled_cv2": d5.paired_dual_ci(rr, rr, cf_k, "base", metric="cv2"),
                    }
                    for cf_k in ("full_edit", "temp_only", "mean_vocab_only", "temp_plus_mean_vocab", "residual_not_setwide_only", "passage_mean_residual_xfit_only", "within_passage_remainder_xfit_only")
                },
                "breakdown": summarize_split_classes_and_pos(rr, CODE_CLASSES),
            }
    for cn in CONDS_3:
        dev_code_report["paired_contrasts_true_minus_shuf"][cn] = {
            "counterfactuals": {
                cf_k: {
                    "raw_T1": d5.paired_dual_ci(runs_c["true_stratified_r3"][cn], runs_c["shuffle_within_domain"][cn], cf_k, cf_k, metric="raw"),
                    "temp_scaled_cv2": d5.paired_dual_ci(runs_c["true_stratified_r3"][cn], runs_c["shuffle_within_domain"][cn], cf_k, cf_k, metric="cv2"),
                }
                for cf_k in ("full_edit", "mean_vocab_only", "residual_not_setwide_only", "passage_mean_residual_xfit_only", "within_passage_remainder_xfit_only")
            },
            "breakdown_diff": summarize_paired_class_diff(runs_c["true_stratified_r3"][cn], runs_c["shuffle_within_domain"][cn], CODE_CLASSES),
        }

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "interpretation_rule": (
            "Item 2 tests whether Exp 257's cross-fitted within-passage-varying gain (`within_xfit`) "
            "reflects local pattern learning vs longer-range context: a gain already present at k <= 4 "
            "or concentrated in punctuation/quote/dash/whitespace is local pattern learning. "
            "Both `a_all_on` (as trained) and `b_zero_L15_20` (post-hoc configuration) are reported side by side. "
            "Item 3 investigates why `shuf(a)` lowers `dev_code` loss by ~0.0065 while `true(a)` is null."
        ),
        "part1_context_length_ablation": ctx_report,
        "part2_token_class_and_position_breakdown": prose_bd_report,
        "part3_dev_code_shuf_a_investigation": dev_code_report,
        "elapsed_sec": round(time.time() - t0, 1),
    }

    out_path = OUT_DIR / "exploratory_exp257_context_length_and_devcode_report.json"
    out_path.write_text(json.dumps(report, separators=(",", ":")))
    print(f"\n[DONE] Wrote {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
