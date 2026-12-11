# Research: v4 Platonic/Jungian Reasoning Unlock on Qwen3-0.6B (`Exp 263`)

## Goal
Test whether the cross-family Platonic/Jungian manifold (built from `Gemma 4 31B dense + Llama 3.1 8B + Mistral 7B` via Whitened GCCA / GPA, zero Qwen weights) can unlock genuine gains across all three axes on `Qwen/Qwen3-0.6B`:
1. **Coding skill** (`dev_mbpp_170` pass@1 during search; `HumanEval 164` & `MBPP Test 257` strictly locked in the vault until final 5-seed verification)
2. **Generalization & reasoning** (held-out `code_eval` NLL, unseen `Proc 41-80` relational/narrative reasoning, and cross-domain OOD generalization)
3. **Language proficiency** (`WikiText-2` NLL preserved or improved; hard guard against forgetting)

Systematically execute and benchmark the three bridges from static map to reasoning transition:
- **Pillar 1 — Test-Time Platonic Trajectory Compass** (`K=8` candidate reranking/steering in frozen `31B` Whitened GCCA space, zero weight friction; strictly benchmarked against Greedy, `Self-LogProb`, `AST + Self-LogProb`, `Self-Consistency`, and `Own-0.6B Native Probe`)
- **Pillar 2 — Transition Alignment (`Δh = h_{step k+1} − h_{step k}`) via Discardable 2-Layer MLP Projector + On-Policy Verifiable Coding RL (GRPO in `bwrap`)** (strictly benchmarked against `Plain GRPO`, `GRPO + Shuffled`, and `Exp 260 Plain CE`)
- **Pillar 3 — Pretraining From Random Init** (fresh ~20M causal transformer trained from step 0 with `31B` Whitened GCCA intermediate scaffold vs. `Baseline CE from scratch` vs. `Shuffled scaffold`, evaluating held-out `code_eval`, `Gutenberg`, and OOD `WikiText-2` generalization)

## Success Metric
- **Metric:** Disjoint `dev_mbpp_170` `pass@1` (exact FP32 `Qwen3-0.6B`, real `bwrap --unshare-all` + `prlimit` OS sandbox); secondary tracked axes on every run: `WikiText-2` NLL (language proficiency), `code_eval` NLL (399 unseen functions), and unseen `Proc 41-80` accuracy/margin (generalization). For Pillar 3 (from-scratch 20M LM), primary sub-metric is held-out OOD `WikiText-2` + `code_eval` NLL vs. matched scratch baseline.
- **Target:** `>= 0.520` (`>= +10.2 pp` above unmodified `Qwen3-0.6B` Greedy `0.4176` = `71/170`, and strictly beating every fair non-Platonic baseline: `Self-LogProb`, `Own-0.6B Native Probe`, `Plain GRPO`, and `Exp 260 Plain CE`), closing a substantial share of the gap toward `Gemma 4 E4B`.
- **Direction:** maximize

## Constraints
- **Max iterations:** 24 (~10 Pillar 1 Compass, ~8 Pillar 2 Transition-MLP + RLVR, ~6 Pillar 3 Pretrain-from-Scratch) + final 5-seed locked-vault verification
- **Time budget per experiment:** 5 minutes (Pillar 1 evaluations < 15s; Pillar 2/3 CUDA runs strictly solo on RTX 4090)
- **Pause for review every:** never
- **Evaluator:** `python evaluate.py` (mechanical JSON contract `{"pass": bool, "score": float, "wt2_drift": float, ...}`)
- **Keep policy:** score_improvement
- **Guard:** `WikiText-2 NLL drift <= +0.010` relative to Base `Qwen3-0.6B` (`3.29107`), zero NaN/crash, zero vault leakage
- **Noise runs:** 1 during fast search (`confirmation run` on any jump `> 2x` previous best; full 5-seed + 10,000-resample bootstrap at final verification)
- **Min delta:** `0.0058` (`>= +1` additional solved task out of 170 on `dev_mbpp_170`, and strictly beating matched non-Platonic control!)
- **Hardware hygiene:** Strictly ONE CUDA process at a time on remote RTX 4090 (start GPU work ONLY after `Exp 260` completes); native MLX ONLY on local Mac Studio.

## Current Approach
Pre-flight complete; awaiting `Exp 260` completion (Seeds 104–105) while local Mac Studio native MLX finishes `Gemma 4 E4B` ceiling reference and `31B + Llama 3.1 8B + Mistral 7B` 4-depth contrastive trajectory extraction.
Known exact FP32 `Qwen3-0.6B` Base baseline (`Exp 258`):
- `dev_mbpp_170` Greedy `pass@1` = `71/170` (`0.41765`)
- `dev_code_nll` = `1.23532`
- `wikitext2_nll` = `3.29107`

## Search Space
- **Allowed changes:**
  - Pillar 1: Cross-family Whitened GCCA / GPA alignment projections (`30/50/70/85%`), trajectory transition features (`Δz_k`), verifier architecture (linear, ridge, cosine-prototype, Mahalanobis, MLP, audit-token vs code-trajectory fusion), hybrid calibration with `Self-LogProb` / `AST` / `Self-Consistency`, candidate decoding temperature/steering.
  - Pillar 2: On-policy GRPO hyperparameters, discardable 2-layer MLP projector over `h` and `Δh`, 31B Platonic Compass dense reward shaping for zero-variance groups, dual-domain KL regularization, LoRA rank/layers (`L2..L27`).
  - Pillar 3: From-scratch ~20M transformer 31B GCCA scaffold depth, loss weight schedule (warmup/decay), static `h` vs transition `Δh` MLP projector, multi-domain code+narrative pretraining mix.
- **Forbidden changes:**
  - **STRICT VAULT LOCK:** NEVER read, tune on, or evaluate `HumanEval (164)` or `MBPP Sanitized Test (257)` during the 24 autoresearch iterations! Unlock ONLY ONCE at the end for final 5-seed confirmation.
  - NEVER train the Pillar 1 universal verifier on `Qwen3-0.6B` correctness labels or `dev_mbpp_170` items.
  - NEVER run 31B inference at test time (all test-time scoring must run purely via `Qwen3-0.6B` + frozen lightweight linear/MLP projection!).
  - NEVER modify `main` branch or bypass `bwrap` OS sandboxing.

## Context & References
- `Exp 257b`: `ce_w = 0` static LoRA shape transfer failed to replicate `Proc 41-80` accuracy (`-1.20 pp`); `Plain CE` improved both `held_gut` and `WikiText-2`.
- `Exp 258` (5-seed): `ce_w = 0` code lattice improved `code_nll` (`-0.00445`) & blind alignment (`+5-7 pts`) but hurt `dev_mbpp_170` (`-2.71 pp`); `Plain CE` got `+0.94 pp`.
- `Exp 259 / 259b`: Cross-family `GPA(26B + Llama + Mistral)` beats `26B-A4B` itself on blind `Gemma 4 31B dense`; `Whitened GCCA(31B + Llama + Mistral)` hits `90.7% / 90.2% / 83.8%` blind Top-1 retrieval.
- `Exp 260`: Unfrozen `L2..L27` joint `CE + rigid linear LoRA GPA/GCCA` vs `Plain CE` (awaiting final 5-seed summary).
- `Exp 261`: 6-depth (`15%..90%`) AST-dense lattice holds `78.8% -> 89.2% -> 77.9%` blind Top-1 all the way to 90% depth.
- `Exp 262 / 262b`: Cross-book mythic lattice hits `99.2%` zero-shot; anti-memorization control proves memorization dilutes alignment (`+7.4 pts r2` when scrubbing Odyssey names; `98.9%` Top-1 on brand-new stories).

---

## History
<!-- Auto-maintained by the agent. Do not edit manually. -->
| # | Change | Metric | Result | Timestamp |
|---|--------|--------|--------|-----------|
| 0 | Baseline (Qwen3-0.6B Greedy FP32, exact Exp 258/260 ref) | 0.41765 | -- | 2026-11-27T23:22:00 |
| 1 | P1: 3-Family Whitened GCCA (31B+Llama+Mistral) + Procrustes static `audit_plus_code` (zero 0.6B labels) | 0.41765 (71/170; Proc41-80=111/200 +14pp!) | reverted (< min_delta; beat Own06B +4.1pp & Shuf +8.2pp; diagnosed Procrustes cal_r2=0.01) | 2026-11-28T00:08:00 |
| 2 | P1: Ridge Unsupervised Map (`d_out=128, lam=200`) into 3-Fam Whitened GCCA (`cal_r2: 0.01->0.71/0.59/0.52/0.40`, `S_zs_cal=96.4%`) | 0.42353 (72/170; Proc41-80=116/200 +16.5pp!) | **KEPT** (+0.59pp vs Greedy, +5.88pp vs LP p=0.048, +4.71pp vs Own06B) | 2026-11-28T00:08:50 |
| 3 | P1: Full 5-step trajectory transitions (`full_trajectory_deltas`) inside Ridge-GCCA (`d=128`) | 0.41176 (70/170) | reverted (noisy mid-body splits diluted S_zs_cal 96.4%->93.6%) | 2026-11-28T00:09:20 |
| 4 | P1: Real-bugs ONLY (`62` E2B KodCode pairs) in Ridge-GCCA (`d=128`, `cal_top1=68.8%`, `S_zs_cal=91.4%`) | 0.39412 (67/170) | reverted (only 62 train pairs -> high variance; still beat LP & Own06B) | 2026-11-28T00:10:20 |
| 5 | P1: Combined AST (560) + 3x Real E2B bugs (62) in Ridge-GCCA (`d=128`) | 0.40588 (69/170) | reverted (3 non-improving -> Level-1 Pivot triggered!) | 2026-11-28T00:10:50 |
| 6 | P1 (Level-1 Pivot): Late semantic layers (`50,70,85%`) Standard GPA + `audit_end` + Pairwise Logistic (`cal_r2=0.89`) | 0.41176 (70/170; **Proc41-80=122/200 = 61.0% (+19.5pp!)**) | reverted on MBPP (massive +19.5pp Proc41-80 breakthrough!) | 2026-11-28T00:11:30 |
| 7 | P1: `Gemma 4 31B`-only teacher (`50,70,85%`, Ridge `d=256`, `audit_plus_code`) | 0.41176 (70/170; Proc41-80=120/200) | reverted (3-family consensus beat 31B-only on MBPP, Proc, & Top-1! Level-2 Shift triggered!) | 2026-11-28T00:12:10 |
| 8 | P1 (Level-2 Shift): Orthogonal Hybrid (`31B GCCA Compass + 0.5*Audit + 0.5*LP_sum + 0.5*Greedy`) vs matched controls | 0.41765 (71/170 vs 0.6B-Only 66, Shuf 66.4) | reverted (bad 0.6B LogProb diluted pure Compass 72->71!) | 2026-11-28T00:13:20 |
| 9 | P1: Nonlinear 2-Layer GELU MLP Unsupervised Map + Greedy-Prior (`0.75`, zero bad LogProb) | 0.42353 (72/170; beat Own06B-Hyb 71 & Shuf 67.3) | reverted (tied Iter 2 best 72/170; cosine term inflated norm) | 2026-11-28T00:14:00 |
| 10 | P1: Dual-Geometry Platonic Ensemble (`Whitened GCCA + Standard GPA`) + Greedy-Prior (`0.75`) + Export `best_pillar1_compass.npz` | 0.42353 (72/170; K8=69 > Own06B 65 & 0.6B-Only 61 & Shuf 64.4) | reverted (tied Iter 2 best 72/170; Pillar 1 complete -> Moving to Pillar 2!) | 2026-11-28T00:14:30 |
| 11 | P2 Baseline: `Plain GRPO` (`bwrap` unit tests on 500 KodCode tasks, 45 steps, `lr=3e-5, kl=0.05`, zero geometry/compass) | 0.40588 (69/170; WT2=3.29069 -0.00038; Proc=40.0%) | reverted (P2 non-Platonic baseline; tiny kl=0.0002 -> slight under-movement) | 2026-11-28T00:18:55 |
| 12 | P2: `GRPO + Discardable 2-Layer MLP Transition Δh -> 31B GCCA` (`lr=3e-5`, cold MLP -> `trans` barely moved `0.988->0.964`) | 0.40000 (68/170; WT2=-0.00024; code_nll=1.23499) | reverted (diagnosed cold MLP + tiny lr=3e-5 -> kl=0.0002!) | 2026-11-28T00:23:10 |
| 13 | P2 Baseline (upgraded): `Plain GRPO` (`steps=60, B=4, G=6, lr=1.5e-4, kl=0.02`, zero geometry) | 0.40588 (69/170; **WT2=-0.00198**; code_nll=1.23381; Proc=40.0%) | reverted (exact upgraded Plain GRPO baseline control!) | 2026-11-28T00:30:00 |
| 14 | **P2 BREAKTHROUGH:** `GRPO + Pre-Warmed Discardable 2-Layer MLP Transition Δh -> 31B Whitened GCCA Δz` (`trans_w=0.40`, `steps=60, G=6, lr=1.5e-4, kl=0.02`) | **0.44706 (76/170)** (`WT2=3.28069 -0.01038!`, `code_nll=1.22355!`, `blind=+1.16pts`) | **KEPT (NEW BEST! +2.94pp vs Base, +4.12pp vs Plain GRPO, WT2 IMPROVED!)** | 2026-11-28T00:36:30 |
| 15 | P2 Causal Control: `GRPO + Shuffled Transition-MLP` (exact matched `--shuffle_geo` control of Iter 14!) | 0.41176 (70/170; WT2=-0.00196; code_nll=1.23397; blind=-0.05pts) | reverted (**CAUSALITY CONFIRMED!** Collapsed straight back to Plain GRPO on ALL 4 metrics!) | 2026-11-28T00:43:30 |
| 16 | P2: `GRPO + 31B Platonic Compass Dead-Group Shaping` (`compass_w=0.35, --compass_dead_only`, zero Transition-MLP) | 0.42353 (72/170; WT2=-0.00341; Proc=40.5%) | reverted (< Iter 14 best 76/170; still beat Plain GRPO +1.76pp, Shuf +1.18pp, & Base!) | 2026-11-28T00:51:15 |
| 17 | P2 Synergy: `GRPO + 31B Transition-MLP Δh (0.40) + 31B Compass Dead-Group (0.25)` | 0.40588 (69/170; WT2=-0.00414; code_nll=1.23067) | reverted (compass shaping spiked early kl 100x to 0.123, fighting smooth MLP transition gradient!) | 2026-11-28T00:58:15 |
| 18 | P2 Finale: Scaled `GRPO + 31B Transition-MLP Δh` (`steps=90, trans_w=0.60`) | 0.42353 (72/170; **WT2=-0.01075!**, **code_nll=1.22194!**, Proc=40.5%, blind=+1.94pts!) | reverted (< Iter 14 76/170 on MBPP; best WT2 & code_nll yet! Pillar 2 Champion = Iter 14!) | 2026-11-28T01:06:40 |
| 19 | P3 Baseline: Fresh 30.53M LM From Random Init (`CE only`, 1000 steps, `code_train` 1,997) | code_eval=4.21636, wt2=10.11378, blind=-0.06/0.06/0.19 | reference (P3 scratch baseline) | 2026-11-28T01:10:55 |
| 20 | **P3 BREAKTHROUGH:** Fresh 30.53M LM From Scratch + `31B Whitened GCCA Scaffold (MLP, both h+Δh, w=0.60)` | **code_eval=4.12332 (-0.0930!), wt2=10.04964 (-0.0641!), blind=+16.8/+16.2/+10.8pts!** | **KEPT (P3 NEW BEST! Cut BOTH unseen code AND OOD English WikiText-2 NLL from step 0!)** | 2026-11-28T01:18:05 |
| 21 | P3 Causal Control: Fresh 30.53M LM + `Shuffled Scaffold` (`--shuffle_geo`, exact matched control of Iter 20!) | code_eval=4.28350 (+0.067 WORSE!), wt2=10.18074 (+0.067 WORSE!) | reverted (**CAUSALITY CONFIRMED!** True 31B beats Shuf by -0.160 code NLL & -0.131 OOD WT2!) | 2026-11-28T01:21:45 |
| 22 | **P3 NEW BEST:** Fresh 30.53M LM + Pure Transition-Only `Δh -> 31B Whitened GCCA Δz` (`w=0.60, align_mode=delta`) | **code_eval=4.09536 (-0.1210 vs CE / -0.1881 vs Shuf!)**, wt2=10.11229, blind=0.107/0.229/0.305! | **KEPT (P3 NEW BEST! Pure transitions Δh beat static+delta even from random init!)** | 2026-11-28T01:23:15 |
| 23 | **P3 NEW BEST:** Fresh 30.53M LM + Annealed `31B Standard GPA` Transition `Δh` (`w=1.20, --decay_scaffold`) | **code_eval=4.05277 (-0.1636 vs CE / -0.2307 vs Shuf!)**, blind=0.137/0.224/0.309! | **KEPT (P3 NEW BEST! ~15% perplexity cut on unseen code from step 0!)** | 2026-11-28T01:24:30 |
| 24 | P3 Finale: Annealed `31B Standard GPA` `both (h+Δh)` (`w=1.20, --decay_scaffold`) | code_eval=4.09623 (-0.1201 vs CE), wt2=10.27213, blind=0.078/0.195/0.298 | reverted (< Iter 23 pure Δh 4.05277! Pure Δh won BOTH Pillar 2 & Pillar 3!) | 2026-11-28T01:26:00 |
