# Results Note: `ROLE ORDER`, `FIRST READABLE LAYER`, and `HOME ACROSS SIZES` (`Qwen3-0.6B-Base` / `Qwen3-8B-Base`, Zero Compute)

- **Authority:** Author's Notes `2026-12-06 ~09:40 PT` (Items 1, 2, 5), `~09:45 PT` (Item 1 wording locks), and `~09:55 PT` (Item 1 recording instructions & wording locks).
- **Zero new compute:** compiled strictly from committed reports in `bench/archetypes/zero_damage_qwen600m/rigorous_retest/v4_reasoning_unlock/` (`034b9d94` and earlier accepted runs; zero `paper/` edits; zero prompt/completion text stored).
- **Locked summary of the 4-head Q/K repair:** retraining the query/key rows of four heads (`L19H4, L19H5, L20H14, L21H8`, `0.15%` of weights, `917,504` parameters) acts as one rule — **"answer with the newest mention of the name"** (`all_1280` `0.3180 -> 0.9995` on `FINAL CONFIRM 20261227`, 3 seeds). It carries to `lookup_3assign`, `instruction_override`, `dict_lookup`, and `latest_status`. **HumanEval and MBPP are unchanged** (`NO_CHANGE`: `TASK` 3-seed `29.3–30.5%` / `46.4–46.8%` vs untouched `28.7%` / `47.1%`), **with census costs:** `var_shadowing` `0.572 -> 0.001` (`-0.571`), `compute_inc` `-0.135` (`0.553 -> 0.418`; `AIM` `0.287`; `S2` `0.559`), and `pronoun_reference` `-0.116` (`0.581 -> 0.466`). Unchanged HumanEval and MBPP do **not** imply no side effects.
- **Redirect-before-remove rule:** head knock-out / switch-off interventions below are **diagnostic only, one seed per knock-out**, and are never reported as repairs. Retired `a2` always carries its HumanEval and MBPP results beside it.

---

## 1. `ROLE ORDER` — `Qwen3-0.6B-Base` (`28` layers, `0`-indexed `L0..L27`)

**Verdict:** Suppression sits **both before and after choosing** (straddling `L19–L21`). Post-chooser `G3` (`L21–L22`, `+7.3 pp` on `all_1280`, diagnostic, one seed per knock-out — effect is **outside the Python layout**, `py_nr +0.6 pp`) is roughly twice as large as pre-chooser `G1` (`L17–L18`, `+3.8 pp` on `all_1280`, diagnostic, one seed per knock-out), while `G2` (`L19H4`, inside the chooser band) is `-0.8 pp` when knocked out alone. Sign-flipping **amplifiers** (`L22_MLP, L23H6, L25H9, L27H15`) and opposing **dampers** (`L23H7, L27_MLP`) sit **strictly after** choosing (`L22–L27`).

| Role / Group | Components | Layer(s) | Rel. depth `l/27` (`(l+1)/28`) | DLA `py_nr` / `prose_nr` (`latest - stale`, final-RMS) | Effect of removal (mean-KO, diagnostic, one seed per knock-out) or intervention |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Helpers** (group) | `nr200` 10 heads (`L13H15, L15H6, L16H7, L16H11, L18H4, L18H5, L18H13, L19H9, L23H1, L24H12`); `all400` 11 heads (+`L19H13, L20H14`, −`L19H9`) | `13–24` | `0.481–0.889` (`0.500–0.893`) | e.g. `L24H12`: `+0.3961 / +0.3621` | `t_read` KO (`getout_group_ko`, `s=20261220`, base `all=0.3109, py=0.2250`): `nr200` `all -> 0.2648 (-4.6 pp), py -> 0.1688 (-5.6 pp)`; `all400` `all -> 0.2328 (-7.8 pp), py -> 0.1875 (-3.8 pp)`. `L24H12` alone (`chooser_arms`, `s=20261222`): `all 0.3273 -> 0.2984 (-2.9 pp), py 0.2875 -> 0.2500 (-3.8 pp)`. |
| **Suppressor `G1`** *(pre-chooser)* | `L17H1, L17H2, L18H1, L18H2` (4 heads) | `17–18` | `0.630–0.667` (`0.643–0.679`) | `L17H1 +0.0032/+0.0225`, `L17H2 -0.0030/+0.0032`, `L18H1 -0.0004/+0.0008`, `L18H2 -0.0124/-0.0110` | All-pos `ordmean` KO (`addon_3a`, `s=20261229`, base `all=0.3117, all_nr=0.2750, py=0.2750`): `all -> 0.3500 (+3.8 pp, diagnostic, one seed per knock-out)`, `all_nr -> 0.2953 (+2.0 pp)`, `py -> 0.3063 (+3.1 pp)`. |
| **Suppressor `G2`** *(in chooser band)* | `L19H4` (1 head; also in 4-head chooser set) | `19` | `0.704` (`0.714`) | `-0.0932 / +0.1364` | All-pos `ordmean` KO (`addon_3a`, `s=20261229`): `all -> 0.3039 (-0.8 pp, diagnostic, one seed per knock-out)`, `all_nr -> 0.2672 (-0.8 pp)`, `py -> 0.2750 (0.0 pp)`. |
| **Choosers** *(core 2)* | `L19H5, L20H14` (`p_stale >= 0.20`) | `19–20` | `0.704–0.741` (`0.714–0.750`) | `L19H5 -0.2660/+0.5978`, `L20H14 -0.1370/+0.2385` | `t_read` KO (`chooser_arms`, `s=20261222`, base `all=0.3273, py=0.2875, prose=0.6750`, diagnostic, one seed per knock-out): `L19H5` alone `all -> 0.2656 (-6.2 pp), py -> 0.2562 (-3.1 pp), prose -> 0.5375 (-13.8 pp)`; pair `all -> 0.2344 (-9.3 pp), py -> 0.2687 (-1.9 pp), prose -> 0.4688 (-20.6 pp)`. Re-aim to `latest`: `L19H5` `py -> 0.6750 (+38.8 pp)`, pair `py -> 0.9688 (+68.1 pp), all -> 0.6789 (+35.2 pp)`. |
| **Choosers** *(4-head Q/K repair set + `L19H3`)* | `L19H4, L19H5, L20H14, L21H8` (`p_stale >= 0.15`, `0.15%` weights); non-22 copier `L19H3` | `19–21` | `0.704–0.778` (`0.714–0.786`) | `L21H8 -0.1016/+0.0190`, `L19H3 +0.0332/+0.1512` | Re-aim 4 heads (`s=20261222`): `py -> 1.0000, all -> 0.9555`. Q/K retrain (`TASK`, 3 seeds, `FINAL CONFIRM 20261227`): `all_1280 0.3180 -> 0.9995`; **HumanEval and MBPP unchanged** (`HE 29.3–30.5% [48–50/164]`, `MBPP 46.4–46.8% [198–200/427]` vs unt `28.7% [47/164] / 47.1% [201/427]`; `dWT2 +0.011..+0.013`, `dVault +0.002`; `S2_L19_KV2_s101`: `HE 29.3%, MBPP 47.1%`), **census costs:** `var_shadowing 0.572 -> 0.001`, `compute_inc -0.135`, `pronoun_reference -0.116`. |
| **Suppressor `G3`** *(post-chooser)* | `L21H10, L22H7, L22H8` (3 heads) | `21–22` | `0.778–0.815` (`0.786–0.821`) | `L21H10 -0.0047/+0.0055`, `L22H7 +0.0766/-0.2915`, `L22H8 -0.1055/-0.3022` | All-pos `ordmean` KO (`addon_3a`, `s=20261229`): `all -> 0.3844 (+7.3 pp, diagnostic, one seed per knock-out; effect is outside Python layout)`, `all_nr -> 0.3359 (+6.1 pp)`, **`py -> 0.2812 (+0.6 pp)`**. |
| **All 8 suppressors `a2`** *(diagnostic only — RETIRED, not a repair)* | `G1 ∪ G2 ∪ G3` (8 heads) | `17–22` | `0.630–0.815` (`0.643–0.821`) | *(above)* | All-pos `ordmean` KO (diagnostic, one seed per knock-out): `s=20261229` `all 0.3117 -> 0.4141 (+10.2 pp), py 0.2750 -> 0.3563 (+8.1 pp)`; `s=20261226` `all 0.3188 -> 0.4180 (+9.9 pp), py 0.2625 -> 0.3187 (+5.6 pp)`, `dWT2 +0.0394, dVault +0.0261`. **Coding check (why retired):** `HE = 24.4% (40/164, -4.3 pp)`, `MBPP = 34.4% (147/427, -12.6 pp)` vs unt `28.7% (47/164) / 47.1% (201/427)` (random 8-head controls: `HE 29.3–30.5%, MBPP 41.0–42.9%`). |
| **Amplifier MLP** *(post-chooser)* | `L22_MLP` *(plus `L26_MLP`, negative on both layouts `-0.3073 / -0.2628`, not layout-flipping)* | `22` (`26`) | `0.815` (`0.821`) | `-0.8246 / +0.9175` (flips `-0.61 -> +1.29` under 2-chooser re-aim) | `L22_MLP` KO alone (`s=20261222`, diagnostic, one seed per knock-out): `py 0.2875 -> 0.2875 (0.0 pp), prose 0.6750 -> 0.7063 (+3.1 pp), all 0.3273 -> 0.3422 (+1.5 pp)`. `[L22_MLP, L26_MLP]` KO (`s=20261220`): `py 0.2250 -> 0.2437 (+1.9 pp), prose 0.6687 -> 0.7250 (+5.6 pp), all 0.3109 -> 0.3375 (+2.7 pp)`. |
| **Amplifier heads** *(post-chooser)* | `L23H6, L25H9, L27H15` (3 heads; `p_lat, p_stl <= 0.009`) | `23, 25, 27` | `0.852, 0.926, 1.000` (`0.857, 0.929, 1.000`) | `L23H6 -0.1282/+0.1934`, `L25H9 -0.2266/+0.5244`, `L27H15 -0.1796/+0.1877` (`L25H9/L27H15` flip `+0.18/+0.13` under re-aim) | Joint 3-head KO (`s=20261222`, diagnostic, one seed per knock-out): `py 0.2875 -> 0.2625 (-2.5 pp), prose 0.6750 -> 0.6250 (-5.0 pp), all 0.3273 -> 0.3063 (-2.1 pp)`. |
| **Dampers** *(post-chooser, opposite sign flip)* | `L23H7`, `L27_MLP` | `23, 27` | `0.852, 1.000` (`0.857, 1.000`) | `L23H7 +0.2028/-0.2804`, `L27_MLP +1.0918/-1.1940` (flips `+0.92 -> -1.42` under re-aim) | Standalone KO not run (DLA only). |

---

## 2. `FIRST READABLE LAYER` — `Qwen3-0.6B-Base` (`034b9d94`, `census_disc`, residual states `0..28` where `l` = post-layer `l-1`)

`said_logitlens_by_layer` in `034b9d94` is restricted to the union of census class tokens. Columns `(a)` (answer token-type `>= 0.50`) and per-item `90%` logit-lens lock-in layer are added in the companion addendum `exploratory_first_readable_and_late_loss_report.json`. Note `compute_inc`'s cross-form probe at `L20` tracks `init_x` rather than `x+1` (verified across all 5 base models).

| Family | (b) First state `held >= 0.50` (peak) | (c) First state `logit_lens >= 0.50` (peak → final `L28`) | First `held - lens >= 0.20` |
| :--- | :---: | :---: | :---: |
| `func_arg_binding` | `L20` (`1.000 @ L21`) | `L20` (`0.988 @ L26 → 0.981`) | `L20` |
| `list_indexing` | `L20` (`0.916 @ L27`) | `L20` (`0.919 @ L25 → 0.906`) | `None` |
| `compute_inc` *(bijection: reads `init_x`)* | `L20` (`0.956 @ L20`) | `L22` (`0.644 @ L24 → 0.544`) | `L20` |
| `lookup_2assign` | `L21` (`0.597 @ L22`) | `L21` (`0.547 @ L22 → 0.291`) | `None` |
| `dict_lookup` | `L21` (`0.716 @ L25`) | `L21` (`0.713 @ L25 → 0.575`) | `None` |
| `pronoun_reference` | `L21` (`0.691 @ L26`) | `L27` (`0.562 @ L28 → 0.562`) | `L03` |
| `entity_in_box` | `L22` (`0.694 @ L26`) | `L22` (`0.806 @ L28 → 0.806`) | `L27` |
| `instruction_override` | `L24` (`0.613 @ L26`) | `L20` (`0.634 @ L25 → 0.597`) | `L18` |
| `lookup_3assign` | `None` (`0.241 @ L21`) | `L21` (`0.556 @ L21 → 0.509`) | `None` |
| `var_shadowing` | `None` (`0.459 @ L27`) | `L28` (`0.544 @ L28 → 0.544`) | `None` |
| `latest_status` | `None` (`0.331 @ L27`) | `None` (`0.425 @ L28 → 0.425`) | `L18` |
| `alias_chain` | `None` (`0.163 @ L27`) | `None` (`0.122 @ L16 → 0.000`) | `None` |

---

## 3. `HOME ACROSS SIZES` — `Qwen3-8B-Base` (`36L`) vs `Qwen3-0.6B-Base` (`28L`) (`034b9d94`)

**Reading:** `SAME_RELATIVE_DEPTH` — **scoped to: within Qwen3, one task, one layout (`python_assign_not_recent`), heads chosen by a `0.50` threshold**. Note that `Qwen3-8B-Base` is **"clean on two layouts"** (screen `python_assign` and `prose_ledger`; census Form A scores `0.525` on `lookup_2assign` and `0.331` on `lookup_3assign`). Because the `±0.075` window around `L19–L21` spans `0.63` to `0.85` of depth, specificity requires the control-target null and second-family (`Gemma 4 E2B/E4B`) screen (`~09:55 PT` Item 4).

- **`Qwen3-0.6B-Base` `L19–L21` (`28L`):** `l/27 = [0.7037, 0.7407, 0.7778]` (mean `0.7407`), `l/28 = [0.6786, 0.7143, 0.7500]` (mean `0.7143`), `(l+1)/28 = [0.7143, 0.7500, 0.7857]` (mean `0.7500`).

| `Qwen3-8B-Base` Head (`>= 0.50` `py_nr_2a`) | Layer | `l/35` | `l/36` | `(l+1)/36` | Dist. to `0.6B` `L19–L21` band (`l/(L-1)`) | Dist. to `0.6B` mean (`0.7407`) | `py_nr_2a` attn | `py_nr_3a` attn |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `L22H22` | `22` | `0.6286` | `0.6111` | `0.6389` | `-0.0751` | `-0.1121` | `0.5361` | `0.4145` |
| `L23H04` *(2a & 3a)* | `23` | `0.6571` | `0.6389` | `0.6667` | `-0.0466` | `-0.0836` | `0.5880` | `0.6650` |
| `L23H12` | `23` | `0.6571` | `0.6389` | `0.6667` | `-0.0466` | `-0.0836` | `0.5547` | `0.3751` |
| `L24H23` *(2a & 3a)* | `24` | `0.6857` | `0.6667` | `0.6944` | `-0.0180` | `-0.0550` | `0.6971` | `0.6465` |
| `L24H31` *(2a & 3a)* | `24` | `0.6857` | `0.6667` | `0.6944` | `-0.0180` | `-0.0550` | `0.5088` | `0.5310` |
| `L25H30` | `25` | `0.7143` | `0.6944` | `0.7222` | `0.0000` | `-0.0264` | `0.5302` | `0.4685` |
| `L28H00` *(2a & 3a)* | `28` | `0.8000` | `0.7778` | `0.8056` | `+0.0222` | `+0.0593` | `0.5537` | `0.5099` |
| `L28H23` *(2a & 3a)* | `28` | `0.8000` | `0.7778` | `0.8056` | `+0.0222` | `+0.0593` | `0.6425` | `0.5943` |
| `L29H11` | `29` | `0.8286` | `0.8056` | `0.8333` | `+0.0508` | `+0.0879` | `0.5673` | `0.4480` |
| **Mean (all 9)** | `25.11` | `0.7175` | `0.6975` | `0.7253` | `0.0000` | `-0.0232` | — | — |
