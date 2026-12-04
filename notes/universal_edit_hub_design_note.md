# Design Note: Universal Cross-Model Edit Hub ("On-the-Fly Shape Translation")

- **Status:** WORKING DESIGN NOTE — update with empirical Go/No-Go results once the active HF `rtx-pro-6000` Option B run (`6b1333545f905d9800574803`) and `dreamer` Qwen3 Size Ladder (`38871b7c`) complete. (Zero `paper/` edits.)
- **Date Created:** `2026-12-04`
- **Core Question:** Can a small non-LLM ML model map a representation edit made in one LLM into another LLM on the fly—and can new shapes/edits be discovered *after* initial calibration without retraining the alignment?

---

## 1. Core Architecture: Hub-and-Spoke via a Universal Shape `U`

Instead of training $O(N^2)$ pairwise translators between every model pair $(A, B)$, calibrate each model $m$ **once** to a shared universal representation frame $U \subset \mathbb{R}^k$ (generalizing the paper's `C5` consensus):

- **Encoder $E_m : \mathbb{R}^{d_m} \to \mathbb{R}^k$** maps Model $m$'s hidden state at matched depth(s) into the universal frame $U$.
- **Decoder / Lifter $D_m : \mathbb{R}^k \to \mathbb{R}^{d_m}$** lifts a universal edit vector $\Delta u \in U$ back into Model $m$'s native residual stream.
- **On-the-fly cross-model edit (`< 1 ms` runtime):**
  1. Discover or specify an edit $\Delta h_A$ in Model $A$ (or average across several models to cancel architecture noise).
  2. Project into the universal frame: $\Delta u = E_A(\Delta h_A)$.
  3. Lift and inject into any other calibrated Model $B$: $h_B \leftarrow h_B + \alpha \, D_B(\Delta u)$.

This reduces cross-model integration from $O(N^2)$ pairwise maps to **$O(N)$ one-time calibrations**, allowing any newly released model to inherit previously discovered edits immediately after a single neutral-text calibration pass.

---

## 2. Three Engineering Tiers (Difficulty & Runtime)

| Tier | What Transfers | Non-LLM Model | Runtime Overhead | Engineering Difficulty |
| :--- | :--- | :--- | :---: | :--- |
| **Tier 1: Matched-Layer Activation Edit** | Activation shift $\Delta h_A \to \Delta h_B$ at one pre-aligned depth | Whitened Ridge / Procrustes or small 2-layer MLP (`1M–10M` params) | `< 0.5 ms` | **Easy** (hours–days; currently tested in `run_exploratory_qwen3_size_ladder_cuda.py`, `38871b7c`) |
| **Tier 2: Cross-Layer Causal Edit Router** | Automatically predicts *which* layer band $\ell_B$, norm scale $\alpha$, and target vector $\Delta h_B$ | $L_A \times L_B$ whitened-CKA layer router + band-level MLP / MoE lifter with lightweight causal logit-matching loss | `< 1 ms` | **Medium** (1–2 weeks on one 4090) |
| **Tier 3: Permanent Weight Patch ($\Delta\theta_A \to \Delta\theta_B$)** | Turns a fine-tune / LoRA / fact edit in $A$ into a permanent weight change in $B$ | Direct weight hypernetwork (Hard) **or** Tier-2 activation translator + fast local closed-form / rank-4 LoRA bake-in (Practical bridge) | Seconds per edit (bridge) | **Hard** (direct) / **Medium** (activation-to-LoRA bridge) |

---

## 3. Zero-Shot Shape Discovery *After* Calibration

A translator fitted once on broad neutral text is **not** restricted to the specific concepts present in its calibration labels. New shapes can be discovered afterward and projected zero-shot through the frozen $(E_m, D_m)$ maps, provided the calibration text exercised the relevant representational subspace:

- **Existing empirical support in `paper/paper.md`:**
  - **Neutral-only zero-shot transfer (`Secs. 4.4.2–4.4.4`):** Rigid Procrustes rotations fitted strictly on neutral public prose transferred newly discovered directions (`SENT`, `HOUSE ⊥ VAL2`, compositional `bow_mirror_120`, 8 study-selected Jung-inspired roles, and 8 workplace roles) across 6 rival families (`94.7%–98.5%` top-1) with zero refitting.
  - **Cross-domain frame invariance (`Sec. 5.1b`, `formal_logic_and_jung_5fam_report.json`):** A 5-family frame fitted strictly on formal logic aligned held-out world myth at `0.574` blind $R^2_{\text{frob}}$ vs. `0.583` for a myth-fitted frame.
- **Where calibration coverage matters:**
  - If a post-hoc edit targets a narrow specialized sub-circuit (e.g., exact arithmetic registers or domain-specific syntax) that barely varied in prose-only calibration data, part of the edit can fall outside the fitted subspace.
  - **Recommended one-time "Universal Anchor Mix":** `5,000–20,000` public passages spanning prose, dialogue, source code, math/logic chains, and multilingual text, using **whitened** coordinates (`k = 512–1,024`) so high-variance prose axes do not drown out quiet reasoning directions.

---

## 4. Two Known Physical Catches to Design Around

1. **Bandwidth & Quiet-Direction Spread (`Sec. 4.1` PCA audit & `Item 167 R1c`):**
   - `k = 256` retains `57.2%–85.8%` of neutral-prose variance (sufficient for macro semantic/behavioral axes like completion, valence, roles, or persona).
   - `Item 167 R1c` showed running-value reasoning state is **spread** across both loud and quiet general-text PCs (`PCs 1..384+`). Surgical reasoning edits therefore benefit from whitened coordinates and/or wider $k$ (`512–1,024`).
2. **Geometric Readout $\ne$ Causal Steering Automatically (`Exp 241` null, `Sec. 4.8.4`):**
   - A linear probe direction that reads a concept accurately (`73%` on `bm_actor2x2_247`) can still fail to move outputs when added at a single layer, because downstream layers listen selectively across multiple adjacent layers.
   - **Mitigation for Tier 2 lifters $D_m$:** (a) inject across a matched **band of 3–5 adjacent mid-depth layers**, and (b) include a small **causal calibration loss** (matching downstream logit shifts on a handful of contrastive pairs) so $D_m(\Delta u)$ avoids Model $m$'s causal nullspace.

---

## 5. Pending Empirical Update Table (Fill After Active HF + `dreamer` Runs)

| Run / Artifact | Question Answered for the Edit Hub | Status | Result (To Fill) |
| :--- | :--- | :--- | :--- |
| **Qwen3 Size Ladder (`38871b7c`, `14B → 0.6B`) — Prose (`tok4`)** | Does a surgical `+1` edit survive downward linear translation fitted *only* on neutral prose (`>= 2×` random, CI `> 0`)? | Queued (`14B` on HF `rtx-pro-6000` Item 5; `<=8B` on `dreamer`) | *TBD* |
| **Qwen3 Size Ladder — Domain-Matched (`chain_allpos`) vs. Prose (`tok4`)** | How much does domain-matched calibration improve causal survival over prose-only calibration? | Queued (`38871b7c` amendment) | *TBD* |
| **Qwen3 Size Ladder — Stepwise vs. Direct** | Does chaining `14→8→4→1.7→0.6` beat direct `14→0.6`? *(Author prediction: no for linear maps.)* | Queued | *TBD* |
| **Qwen3 Size Ladder — Specificity (`1a` cov-rand, `1b` distractor, `-alpha*` flip)** | Is the translated edit causally specific to the *asked* running value rather than a generic on-manifold push? | Queued | *TBD* |
| **Item 167 `R1c --mode full_g4` (`E4B ↔ 31B`)** | Exact cross-scale depth alignment for reasoning state (`30/50/70/85%`) to inform Tier-2 layer routing | Extracting `31B` on HF `rtx-pro-6000` Item 4 | *TBD* |
| **Big-vs-Many (`1ee204fc`, `Gemma 4 31B` & `OLMo-3-32B`, muted-10 PCA)** | Whether top-10 outlier coordinates distort large-model Procrustes alignment & how much muting them sharpens the hub | Extracting on HF `rtx-pro-6000` Items 3A/3B | *TBD* |
| **Item 133 `B1` + `133z` (6 base vs. 6 chat twins)** | Stability of narrative/role subspaces across base vs. chat post-training | Extracting on HF `rtx-pro-6000` Items 1 & 2 | *TBD* |
