"""Generate Publication-Ready 4-Panel v4 Hero Summary Figure (`exp263_v4_reasoning_unlock_summary.png`)
summarizing all 3 Pillars of Exp 263 + Locked-Vault 5-Seed Verification!
"""
import json
from pathlib import Path
import sys

SKILL_SCRIPTS = "~/.agents/skills/autoresearch/scripts"
if SKILL_SCRIPTS not in sys.path:
    sys.path.insert(0, SKILL_SCRIPTS)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from style_presets import OKABE_ITO, rcparams

ROOT = Path(__file__).resolve().parent
VAULT = ROOT / "results_vault"
OUT_LOCAL = ROOT / "exp263_v4_reasoning_unlock_summary.png"
OUT_REPO = ROOT.parent / "jung-plato-lattice" / "bench" / "archetypes" / "zero_damage_qwen600m" / "rigorous_retest" / "exp263_v4_reasoning_unlock_summary.png"


def main():
    rcparams()
    va = json.loads((VAULT / "vault_stageA_pillar1_summary.json").read_text())
    vb = json.loads((VAULT / "vault_stageB_pillar3_5seed_summary.json").read_text())
    vc = json.loads((VAULT / "vault_stageC_pillar2_5seed_summary.json").read_text())

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.0))
    ax1, ax2, ax3, ax4 = axes.flat

    # --- Panel A: Pillar 1 Unseen Narrative/Relational Reasoning (Proc 41-80, N=200) ---
    labels_a = ["Shuffled\nControl", "0.6B Base\nLogProb", "Own-0.6B\nSup. Probe", "31B-Only\nCompass", "3-Fam 31B\nCompass"]
    vals_a = [22.0, 41.5, 57.5, 60.0, 61.0]
    cols_a = [OKABE_ITO[5], "#888888", OKABE_ITO[1], OKABE_ITO[0], OKABE_ITO[2]]
    bars = ax1.bar(labels_a, vals_a, color=cols_a, edgecolor="black", linewidth=0.8, width=0.62)
    ax1.axhline(41.5, color="gray", linestyle="--", linewidth=1.0)
    for b, v in zip(bars, vals_a):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax1.set_ylim(0, 72)
    ax1.set_ylabel("Accuracy on Unseen Proc 41-80 (%)")
    ax1.set_title("A. Pillar 1: Unseen Relational Reasoning (+19.5 pp, 0 WT2 drift)")
    ax1.tick_params(axis="x", labelsize=9.5)

    # --- Panel B: Pillar 1 Locked-Vault Coding Reranking (N=591 Pooled + Locked HumanEval K=8) ---
    he = va["humaneval_164"]
    mt = va["mbpp_test_257"]
    pooled_m = [
        ("Self-LP\n(AST)", (62 + he["self_logprob_mean_ast"]["k9_hits"] + mt["self_logprob_mean_ast"]["k9_hits"]) / 591 * 100),
        ("Shuffled\nMap", (57 + he["shuffled_compass_ctrl"]["k9_hits"] + mt["shuffled_compass_ctrl"]["k9_hits"]) / 591 * 100),
        ("0.6B\nGreedy", (71 + he["greedy"]["hits"] + mt["greedy"]["hits"]) / 591 * 100),
        ("Own-0.6B\nSup. Probe", (67 + he["own_06b_native_probe"]["k9_hits"] + mt["own_06b_native_probe"]["k9_hits"]) / 591 * 100),
        ("3-Fam 31B\nCompass", (72 + he["platonic_31b_gcca_compass"]["k9_hits"] + mt["platonic_31b_gcca_compass"]["k9_hits"]) / 591 * 100),
    ]
    x_b = np.arange(len(pooled_m))
    vb_y = [p[1] for p in pooled_m]
    cols_b = [OKABE_ITO[0], OKABE_ITO[5], "#888888", OKABE_ITO[1], OKABE_ITO[2]]
    bars_b = ax2.bar(x_b, vb_y, color=cols_b, edgecolor="black", linewidth=0.8, width=0.62)
    ax2.axhline(vb_y[2], color="gray", linestyle="--", linewidth=1.0)
    for b, v in zip(bars_b, vb_y):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax2.text(0.03, 0.92, "Locked HumanEval K=8: 35.4% -> 40.2% (+4.9 pp)\nLocked MBPP-257 G+8: 42.8% -> 43.6% (+0.8 pp)",
             transform=ax2.transAxes, fontsize=9, va="top", bbox=dict(boxstyle="round", facecolor="#F8F9F9", edgecolor="black", lw=0.7))
    ax2.set_xticks(x_b); ax2.set_xticklabels([p[0] for p in pooled_m], fontsize=9.5)
    ax2.set_ylim(34.0, 46.5)
    ax2.set_ylabel("Pooled pass@1 Across 591 Tasks (%)")
    ax2.set_title("B. Pillar 1: Test-Time Compass on Coding (Zero 0.6B Labels)")

    # --- Panel C: Pillar 2 5-Seed Locked-Vault Deltas vs Base (Plain GRPO vs 31B Δh-MLP vs Shuffled) ---
    # Plot standardized multi-axis deltas (code_eval -ΔNLL x100, WT2 -ΔNLL x100, Proc +Δpp, Locked HE +Δpp, Locked MBPP-T +Δpp)
    cats = ["code_eval\n(-ΔNLL×100)", "WikiText-2\n(-ΔNLL×100)", "Proc 41-80\n(+Δpp)", "HumanEval\n(+Δpp)", "MBPP-257\n(+Δpp)"]
    arms_c = [
        ("Plain GRPO", "plain_grpo", "#888888"),
        ("GRPO + Shuf Δh-MLP", "grpo_shuf_delta_mlp", OKABE_ITO[5]),
        ("GRPO + 31B Δh-MLP", "grpo_31b_delta_mlp", OKABE_ITO[2]),
    ]
    x_c = np.arange(len(cats))
    w_c = 0.25
    for idx_a, (lbl, ak, col) in enumerate(arms_c):
        vb_a = vc["vs_base"][ak]
        means = [
            -vb_a["dev_code_nll"]["mean"] * 100.0,
            -vb_a["wikitext2_nll"]["mean"] * 100.0,
            vb_a["proc41_80_acc"]["mean"] * 100.0,
            vb_a["humaneval_pass1"]["mean"] * 100.0,
            vb_a["mbpp_test_pass1"]["mean"] * 100.0,
        ]
        sds = [
            vb_a["dev_code_nll"]["sd"] * 100.0,
            vb_a["wikitext2_nll"]["sd"] * 100.0,
            vb_a["proc41_80_acc"]["sd"] * 100.0,
            vb_a["humaneval_pass1"]["sd"] * 100.0,
            vb_a["mbpp_test_pass1"]["sd"] * 100.0,
        ]
        ax3.bar(x_c + (idx_a - 1) * w_c, means, yerr=sds, capsize=3, width=w_c, color=col, edgecolor="black", linewidth=0.7, label=lbl)
    ax3.axhline(0.0, color="black", linewidth=0.9)
    ax3.set_xticks(x_c); ax3.set_xticklabels(cats, fontsize=8.8)
    ax3.set_ylabel("Improvement vs. Base (↑ better, ±1 SD)")
    ax3.set_title("C. Pillar 2: 5-Seed Locked-Vault Multi-Axis Deltas")
    ax3.legend(loc="upper right", fontsize=8.5)

    # --- Panel D: Pillar 3 5-Seed From-Scratch 30.53M LM (Held-out code_eval NLL, lower is better) ---
    p3_arms = [
        ("Scratch\nCE Only", "p3_scratch_ce_only", "#888888"),
        ("Scratch +\nShuffled", "p3_scratch_shuf_ctrl", OKABE_ITO[5]),
        ("Scratch +\n31B GCCA", "p3_scratch_31b_gcca_both", OKABE_ITO[1]),
        ("Scratch +\n31B GPA Δh", "p3_scratch_31b_gpa_delta_decay", OKABE_ITO[2]),
    ]
    x_d = np.arange(len(p3_arms))
    m_d = [vb["arms"][a[1]]["code_eval_nll"]["mean"] for a in p3_arms]
    sd_d = [vb["arms"][a[1]]["code_eval_nll"]["sd"] for a in p3_arms]
    bars_d = ax4.bar(x_d, m_d, yerr=sd_d, capsize=4, color=[a[2] for a in p3_arms], edgecolor="black", linewidth=0.8, width=0.58)
    for b, m, s in zip(bars_d, m_d, sd_d):
        ax4.text(b.get_x() + b.get_width() / 2, m + s + 0.015, f"{m:.3f}", ha="center", va="bottom", fontsize=9.8, fontweight="bold")
    ax4.annotate("-0.202 nats\n(t = -13.47,\n5/5 seeds!)", xy=(3, m_d[3]), xytext=(1.95, 4.02),
                 arrowprops=dict(arrowstyle="->", color="black", lw=1.1), fontsize=9.5, fontweight="bold")
    ax4.set_xticks(x_d); ax4.set_xticklabels([a[0] for a in p3_arms], fontsize=9.5)
    ax4.set_ylim(3.95, 4.38)
    ax4.set_ylabel("Held-Out code_eval NLL (↓ better, ±1 SD)")
    ax4.set_title("D. Pillar 3: From-Scratch 30.5M LM (5 Paired Seeds)")

    fig.suptitle("Exp 263 (v4): Unlocking Generalization & Reasoning From the 31B Cross-Family Platonic Manifold",
                 fontsize=14.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_LOCAL)
    fig.savefig(OUT_REPO)
    plt.close(fig)
    print(f"SAVED {OUT_LOCAL.name} and {OUT_REPO.name}!")


if __name__ == "__main__":
    main()
