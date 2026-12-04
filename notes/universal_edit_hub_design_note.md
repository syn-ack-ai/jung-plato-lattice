# Design Note: Universal Cross-Model Edit Hub ("On-the-Fly Shape Translation")

- **Status:** WORKING DESIGN NOTE (revised per author's `2026-12-04 ~13:55 PT` corrections; update with empirical Go/No-Go results once the active HF `rtx-pro-6000` Option B run `6b1333545f905d9800574803` and `dreamer` Qwen3 Size Ladder `38871b7c` complete). **Notes only — zero `paper/` edits.**
- **Date Created / Revised:** `2026-12-04`
- **Core Question:** Can a small non-LLM ML model map a representation edit made in one LLM into another LLM on the fly—and can new shapes/edits be discovered *after* initial calibration without retraining the alignment?

---

## 1. Core Architecture: Hub-and-Spoke via a Universal Shape `U` (and Its Trade-Off)

Instead of training $O(N^2)$ pairwise translators between every model pair $(A, B)$, calibrate each model $m$ **once** to a shared universal representation frame $U \subset \mathbb{R}^k$ (generalizing the paper's `C5` consensus):

- **Encoder $E_m : \mathbb{R}^{d_m} \to \mathbb{R}^k$** maps Model $m$'s hidden state at matched depth(s) into the universal frame $U$.
- **Decoder / Lifter $D_m : \mathbb{R}^k \to \mathbb{R}^{d_m}$** lifts a universal edit vector $\Delta u \in U$ back into Model $m$'s native residual stream.
- **On-the-fly cross-model edit (estimated `< 1 ms` runtime):**
  1. Discover or specify an edit $\Delta h_A$ in Model $A$ (or average across several models to cancel architecture noise).
  2. Project into the universal frame: $\Delta u = E_A(\Delta h_A)$.
  3. Lift and inject into any other calibrated Model $B$: $h_B \leftarrow h_B + \alpha \, D_B(\Delta u)$.

- **Scaling hypothesis:** Reducing cross-model integration from $O(N^2)$ pairwise maps to $O(N)$ one-time calibrations *hypothesizes* that a newly released model could inherit previously discovered edits immediately after a single neutral-text calibration pass. That inheritance property is a **working hypothesis**, not yet empirically shown for causal edits.
- **Core architectural trade-off (Hub vs. Direct Pairwise):** Routing an edit through a hub stacks **two approximation maps** ($E_A$ followed by $D_B$) across a **$k$-dimensional bottleneck**, whereas a direct pairwise translator $W_{A \to B}$ pays only one map and no intermediate $k$-dim truncation. Whether the hub's $O(N)$ scaling advantage outweighs compounding projection error must be tested head-to-head against direct pairwise maps on the same edit (Pending Table row `a` below).

---

## 2. Three Engineering Tiers (Estimated Scope & Runtime)

*All parameter sizes, engineering timelines, and runtime latencies below are initial estimates, not measured benchmarks.*

| Tier | What Transfers | Non-LLM Model | Runtime Overhead *(Est.)* | Engineering Effort *(Est.)* |
| :--- | :--- | :--- | :---: | :--- |
| **Tier 1: Matched-Layer Activation Edit** | Activation shift $\Delta h_A \to \Delta h_B$ at one pre-aligned depth | Whitened Ridge / Procrustes or small 2-layer MLP (`~1M–10M` params, est.) | `< 0.5 ms` | **Low** (est. hours–days; pairwise version currently tested in `run_exploratory_qwen3_size_ladder_cuda.py`, `38871b7c`) |
| **Tier 2: Cross-Layer Causal Edit Router** | Predicts *which* layer band $\ell_B$, norm scale $\alpha$, and target vector $\Delta h_B$ | $L_A \times L_B$ whitened-CKA layer router + band-level MLP / MoE lifter with lightweight causal logit-matching loss | `< 1 ms` | **Medium** (est. 1–2 weeks on one 4090) |
| **Tier 3: Permanent Weight Patch ($\Delta\theta_A \to \Delta\theta_B$)** | Turns a fine-tune / LoRA / fact edit in $A$ into a permanent weight change in $B$ | Direct weight hypernetwork (Hard) **or** Tier-2 activation translator + fast local closed-form / rank-4 LoRA bake-in (untested bridge hypothesis) | Seconds per edit *(est., bridge)* | **High** (direct) / **Medium** (activation-to-LoRA bridge) |

---

## 3. Readout Transfer (Shown) vs. Causal Edit Transfer (Untested Beyond Null)

- **Readout transfer (shown in `paper/paper.md`):** Fitting rigid Procrustes rotations strictly on neutral public prose transferred linear probes discovered *after* alignment across 6 rival families with zero refitting:
  - `HOUSE ⊥ VAL2` (completion beyond 2D valence): **`94.7%–98.1%`** top-1 across 6 labs (Table 2c; `Sec. 4.4.3`).
  - `8` study-selected Jung-inspired narrative roles: **`85.9%–92.7%`** top-1 (Table 2e; `Sec. 4.4.4`).
  - `8` non-Jungian everyday workplace roles: **`94.3%–98.1%`** top-1 (Table 2f; `Sec. 4.4.4`) — **with TF-IDF Ridge (`99.4%`) beating neural transfer on every split for workplace roles (Table 2f)**.
  - Cross-domain frame invariance (`Sec. 5.1b`, `formal_logic_and_jung_5fam_report.json`): a 5-family consensus frame fitted strictly on formal logic aligned held-out world myth at `0.574` blind $R^2_{\text{frob}}$ vs. `0.583` for a myth-fitted frame. **Important hedge (`Sec. 5.1b`):** an equally viable alternative is that the top-256 principal subspace is generic to intermediate language-model hidden states rather than specific to narrative form.
- **Causal edit transfer (untested beyond null):** **Causal edit transfer through the frame is untested beyond Exp 241, which was null.** Showing that a neutral frame transfers passive *readout* probes does not establish that lifting a vector back through the frame causes targeted behavioral edits.
- **Calibration coverage hypothesis:** If a post-hoc edit targets a narrow specialized sub-circuit (e.g., arithmetic registers or domain-specific syntax) that barely varied in prose-only calibration text, part of the edit may lie outside the fitted subspace. A candidate one-time "Universal Anchor Mix" (`~5,000–20,000` public passages spanning prose, dialogue, source code, math/logic chains, and multilingual text, whitened across `k = 512–1,024`) is proposed as an empirical testbed, not an already-validated recipe.

---

## 4. Key Risks & Physical Constraints

1. **Direct Cross-Family Steering Null (`Exp 241`, `paper/paper.md` Sec. 4.8.4) — Primary Risk:**
   - Our paper's direct single-layer cross-family steering and ablation audit (`Exp 241`, `v6_dropped_and_depth_audits.json`) produced a **null causal effect** across three cross-family pairs: weak logit shifts (`+0.0258/+0.0227` Gemma→Qwen, `+0.0415/+0.0384` Gemma→Llama, `-0.0070/+0.0052` Qwen→OLMo), tiny answer flip rates (**`0.0%–2.5%`**), and a null centered-ablation interaction (`-0.0070 [-0.0156, +0.0019]`).
   - **Planned test of whether that null can be overturned:** Injecting lifted edits across a matched **3–5 layer mid-depth band** and adding a lightweight **causal calibration loss** (matching downstream logit shifts on a small set of contrastive pairs) are explicitly proposed as the **next experimental test** of whether the Exp 241 null is an artifact of single-layer uncalibrated lifting—not as an established fix (Pending Table row `b` below).
2. **Bandwidth & Quiet-Direction Spread (`Sec. 4.1` PCA audit & `Item 167 R1c`):**
   - `k = 256` retains `57.2%–85.8%` of neutral-prose variance across architectures (`Sec. 4.1`), leaving `14%–43%` outside the top-256 frame.
   - `Item 167 R1c` showed running-value reasoning state is **spread** across both loud and quiet general-text PCs (`PCs 1..384+`). Surgical reasoning edits therefore risk signal loss through an unwhitened low-$k$ hub bottleneck unless coordinates are whitened and/or $k$ is widened (`512–1,024`).

---

## 5. Related Work & Specific Novelty

- **Oozeer et al. (2025)** (*ICML 2025*, `arXiv:2503.04429`): Pairwise steering-vector transfer across models, including small-to-large transfer.
- **Chen, Merullo, Stolfo, & Pavlick (2025)** (*NeurIPS 2025*, `arXiv:2506.06609`): Affine model stitching across architectures, studying probe and steering transfer and documenting a bimodal transfer gap (readout transfer succeeding where causal steering can fail or split bimodally).
- **Thasarathan et al. (2025)** (*ICML 2025*, `arXiv:2502.03714`): Universal Sparse Autoencoders—per-model encoders and decoders mapping independent vision models into a single shared universal concept space.
- **Specific novelty proposed here:** Combining a **Generalized Procrustes Analysis (GPA) consensus hub across independent LLM families** with **causal band-level lifting** ($D_m$ trained/tested to overturn single-layer steering nulls) and **local weight bake-in** (bridging activation edits to permanent low-rank weight patches).

---

## 6. Pending Empirical Update Table (Fill After Active HF + `dreamer` Runs)

| Run / Artifact | Question Answered for the Edit Hub | Status | Result (To Fill) |
| :--- | :--- | :--- | :--- |
| **Qwen3 Size Ladder (`38871b7c`, `14B → 0.6B`) — Prose (`tok4`)** | Does a surgical `+1` edit survive downward direct/stepwise linear translation fitted *only* on neutral prose (`>= 2×` random, CI `> 0`)? | Active (`14B` in HF `rtx-pro-6000` job `6b1333545f905d9800574803` Item 5; `<=8B` queued on `dreamer`) | *TBD* |
| **Qwen3 Size Ladder — Domain-Matched (`chain_allpos`) vs. Prose (`tok4`)** | How much does domain-matched calibration improve causal survival over prose-only calibration? | Active (`38871b7c` amendment) | *TBD* |
| **Qwen3 Size Ladder — Stepwise vs. Direct** | Does chaining `14→8→4→1.7→0.6` beat direct `14→0.6`? *(Author prediction: no for linear maps.)* | Active | *TBD* |
| **Qwen3 Size Ladder — Specificity (`1a` cov-rand, `1b` distractor, `-alpha*` flip)** | Is the translated edit causally specific to the *asked* running value rather than a generic on-manifold push? | Active | *TBD* |
| **(a) Hub vs. Direct Pairwise on the Ladder `+1` Edit (Same Controls)** | Does routing `14B → U (k-dim GPA hub) → 0.6B` retain or lose causal power vs. direct pairwise `W_{14→0.6}` under the exact same isotropic random, covariance-matched random, and translated-distractor controls? | Planned follow-up (zero extra GPU captures once ladder states exist) | *TBD* |
| **(b) Exp 241 Rerun with 3–5 Layer Band Injection + Ladder Specificity Controls** | Can 3–5 layer band injection + causal calibration overturn the Exp 241 single-layer cross-family steering null (`0.0%–2.5%` flip) while passing covariance-matched random and translated-distractor specificity controls? | Planned follow-up | *TBD* |
| **Item 167 `R1c --mode full_g4` (`E4B ↔ 31B`)** | Exact cross-scale depth alignment for reasoning state (`30/50/70/85%`) to inform Tier-2 layer routing | Active (`31B` extract in HF `rtx-pro-6000` job `6b1333545f905d9800574803` Item 4) | *TBD* |
| **Big-vs-Many (`1ee204fc`, `Gemma 4 31B` & `OLMo-3-32B`, muted-10 PCA)** | Whether top-10 outlier coordinates distort large-model Procrustes alignment & how much muting them sharpens the hub | Active (HF `rtx-pro-6000` job `6b1333545f905d9800574803` Items 3A/3B) | *TBD* |
| **Item 133 `B1` + `133z` (6 base vs. 6 chat twins)** | Stability of narrative/role subspaces across base vs. chat post-training | Active (HF `rtx-pro-6000` job `6b1333545f905d9800574803` Items 1 & 2) | *TBD* |
