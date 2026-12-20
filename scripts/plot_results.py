"""Generate summary figures for the ML-IDS-Benchmark README.

Usage (from repo root):
    python scripts/plot_results.py --results results --out results/figures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def configure_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def fmt_fa(v: float) -> str:
    if v < 10:
        return f"{v:.2f}"
    if v < 100:
        return f"{v:.1f}"
    return f"{v:.0f}"


def make_figures(results_dir: Path, out_dir: Path) -> None:
    configure_style()
    out_dir.mkdir(parents=True, exist_ok=True)

    df_full = pd.read_csv(results_dir / "extended_cv.csv").set_index("Algorithm")
    df_dedup = pd.read_csv(results_dir / "extended_cv_dedup.csv").set_index("Algorithm")
    df_noports = pd.read_csv(results_dir / "extended_cv_no_ports.csv").set_index("Algorithm")
    df_anom = pd.read_csv(results_dir / "anomaly_cv.csv")
    df_anom_np = pd.read_csv(results_dir / "anomaly_cv_no_ports.csv")
    cm_full = json.loads((results_dir / "confusion_matrices.json").read_text())["matrices"]

    bin_recall = {}
    for alg, mat in cm_full.items():
        m = np.array(mat)
        att_total = m[1:].sum()
        bin_recall[alg] = (att_total - m[1:, 0].sum()) / att_total

    # ------------------------------------------------------------------
    # Figure 1: Accuracy vs Macro-F1 + Binary vs Per-Class Attack Recall
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.8, 6.6), gridspec_kw={"width_ratios": [1.12, 1.0]}
    )

    algs_left = [
        "Decision Tree",
        "Random Forest",
        "k-NN (k=1)",
        "k-NN (k=2)",
        "k-NN (k=4)",
        "ANN",
        "Naive Bayes",
        "K-Means / EM / SOM",
        "Majority Baseline",
        "SVM (iter cap hit)",
    ]
    lookup_left = [
        "Decision Tree",
        "Random Forest",
        "k-NN (k=1)",
        "k-NN (k=2)",
        "k-NN (k=4)",
        "ANN",
        "Naive Bayes",
        "K-Means",
        "Majority class (always Benign)",
        "SVM",
    ]
    acc_vals = [df_full.loc[k, "Accuracy"] for k in lookup_left]
    mf1_vals = [df_full.loc[k, "Macro-F1"] for k in lookup_left]

    y_pos = np.arange(len(algs_left))[::-1]
    h = 0.36

    ax1.barh(y_pos + h / 2, [v * 100 for v in acc_vals], height=h, color="#94A3B8", label="Accuracy (%)")
    ax1.barh(y_pos - h / 2, [v * 100 for v in mf1_vals], height=h, color="#2563EB", label="Macro-F1 (%)")
    ax1.axvline(98.72, color="#DC2626", linestyle="--", linewidth=1.3, alpha=0.85, label="Always-Benign Baseline (98.72%)")

    for i, (a, f) in enumerate(zip(acc_vals, mf1_vals)):
        ax1.text(a * 100 + 1.1, y_pos[i] + h / 2, f"{a*100:.2f}%", va="center", ha="left", fontsize=8.4, color="#475569")
        ax1.text(f * 100 + 1.1, y_pos[i] - h / 2, f"{f*100:.1f}%", va="center", ha="left", fontsize=8.4, fontweight="bold", color="#1E40AF")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(algs_left)
    ax1.set_xlim(0, 118)
    ax1.set_xlabel("Score (%)")
    ax1.set_title("A. Accuracy vs. Macro-F1 (5-Fold Stratified CV)", pad=44)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.48, 1.015), ncol=2, frameon=False, fontsize=8.4)
    ax1.grid(axis="x", linestyle=":", alpha=0.4)

    algs_right = ["Decision Tree", "Random Forest", "k-NN (k=1)", "ANN", "Naive Bayes"]
    y_r = np.arange(len(algs_right))[::-1]
    bh = 0.19

    any_att = [bin_recall[a] * 100 for a in algs_right]
    bf_rec = [df_full.loc[a, "Recall Brute Force"] * 100 for a in algs_right]
    xss_rec = [df_full.loc[a, "Recall XSS"] * 100 for a in algs_right]
    sqli_rec = [df_full.loc[a, "Recall SQL Injection"] * 100 for a in algs_right]

    ax2.barh(y_r + 1.5 * bh, any_att, height=bh, color="#0F172A", label="Any-Attack (Binary)")
    ax2.barh(y_r + 0.5 * bh, bf_rec, height=bh, color="#2563EB", label="Brute Force (n=1,507)")
    ax2.barh(y_r - 0.5 * bh, xss_rec, height=bh, color="#F59E0B", label="XSS (n=652)")
    ax2.barh(y_r - 1.5 * bh, sqli_rec, height=bh, color="#10B981", label="SQLi (n=21, noisy)")

    for i in range(len(algs_right)):
        ax2.text(any_att[i] + 1.2, y_r[i] + 1.5 * bh, f"{any_att[i]:.1f}%", va="center", fontsize=8.2, fontweight="bold", color="#0F172A")
        ax2.text(xss_rec[i] + 1.2, y_r[i] - 0.5 * bh, f"{xss_rec[i]:.1f}%", va="center", fontsize=8.2, color="#B45309")

    ax2.set_yticks(y_r)
    ax2.set_yticklabels(algs_right)
    ax2.set_xlim(0, 118)
    ax2.set_xlabel("Recall (%)")
    ax2.set_title("B. Binary Attack Detection vs. Per-Class Recall", pad=44)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.48, 1.015), ncol=2, frameon=False, fontsize=8.3)
    ax2.grid(axis="x", linestyle=":", alpha=0.4)

    fig.suptitle(
        "CIC-IDS2017 Web Attacks (170,231 Flows): Why 99.6% Accuracy Hides Rare-Class & Clustering Failures",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.945])
    fig.savefig(out_dir / "fig1_accuracy_vs_macro_f1.png", dpi=200)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Ablation Stability + Benign-Only Isolation Forest Limits
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.8, 5.5), gridspec_kw={"width_ratios": [1.12, 1.0]}
    )

    algs_ab = ["Random Forest", "Decision Tree", "k-NN (k=1)", "ANN", "Naive Bayes"]
    x = np.arange(len(algs_ab))
    w = 0.25

    fa_full = [df_full.loc[a, "False Alerts / 10k Benign"] for a in algs_ab]
    fa_dedup = [df_dedup.loc[a, "False Alerts / 10k Benign"] for a in algs_ab]
    fa_np = [df_noports.loc[a, "False Alerts / 10k Benign"] for a in algs_ab]

    ax1.bar(x - w, fa_full, width=w, color="#2563EB", label="Full (78 features)")
    ax1.bar(x, fa_dedup, width=w, color="#64748B", label="Deduplicated (-6,052 rows)")
    ax1.bar(x + w, fa_np, width=w, color="#DC2626", label="No Destination Port (77 features)")

    ax1.set_yscale("log")
    ax1.set_ylim(0.03, 2800)
    ax1.axhline(10.0, color="#0F172A", linestyle="--", linewidth=1.0, alpha=0.6)
    ax1.text(0.02, 12.0, "0.1% FPR (10 alerts / 10k benign)", fontsize=8.5, color="#334155")

    for i in range(len(algs_ab)):
        ax1.text(x[i] - w, fa_full[i] * 1.18, fmt_fa(fa_full[i]), ha="center", va="bottom", fontsize=7.9, color="#1E40AF")
        ax1.text(x[i] + w, fa_np[i] * 1.18, fmt_fa(fa_np[i]), ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#991B1B")

    ax1.annotate(
        "22.8× surge\nwithout Dst Port",
        xy=(4 + w, fa_np[4]),
        xytext=(2.85, 460),
        arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.2),
        fontsize=8.8,
        fontweight="bold",
        color="#991B1B",
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(algs_ab, rotation=12, ha="right")
    ax1.set_ylabel("False Alerts per 10,000 Benign Flows (log scale)")
    ax1.set_title("A. False-Alarm Stability Across Dedupe & Port Ablations")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.5)
    ax1.grid(axis="y", linestyle=":", alpha=0.4)

    labels_r = [
        "Decision Tree\n(Supervised)",
        "Random Forest\n(Supervised)",
        "Isolation Forest\n(No-Ports, 1% FPR)",
        "Isolation Forest\n(Full, 1% FPR)",
        "Isolation Forest\n(Full, 0.1% FPR)",
    ]
    recall_r = [
        bin_recall["Decision Tree"] * 100,
        bin_recall["Random Forest"] * 100,
        df_anom_np.loc[df_anom_np["Target FPR"] == 0.01, "Recall Any Attack"].values[0] * 100,
        df_anom.loc[df_anom["Target FPR"] == 0.01, "Recall Any Attack"].values[0] * 100,
        df_anom.loc[df_anom["Target FPR"] == 0.001, "Recall Any Attack"].values[0] * 100,
    ]
    fa_r = [
        df_full.loc["Decision Tree", "False Alerts / 10k Benign"],
        df_full.loc["Random Forest", "False Alerts / 10k Benign"],
        df_anom_np.loc[df_anom_np["Target FPR"] == 0.01, "False Alerts / 10k Benign"].values[0],
        df_anom.loc[df_anom["Target FPR"] == 0.01, "False Alerts / 10k Benign"].values[0],
        df_anom.loc[df_anom["Target FPR"] == 0.001, "False Alerts / 10k Benign"].values[0],
    ]
    colors_r = ["#2563EB", "#1D4ED8", "#F97316", "#EA580C", "#DC2626"]
    y_rp = np.arange(len(labels_r))[::-1]

    ax2.barh(y_rp, recall_r, height=0.55, color=colors_r)
    for i, (rec, fa) in enumerate(zip(recall_r, fa_r)):
        txt = f"{rec:.2f}% recall  ({fa:.1f} FA/10k)" if fa >= 1 else f"{rec:.2f}% recall  ({fa:.2f} FA/10k)"
        ax2.text(
            rec + 1.5,
            y_rp[i],
            txt,
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold" if i >= 2 else "normal",
            color="#9A3412" if i >= 2 else "#1E293B",
        )

    ax2.set_yticks(y_rp)
    ax2.set_yticklabels(labels_r)
    ax2.set_xlim(0, 152)
    ax2.set_xlabel("Any-Attack Recall (%)")
    ax2.set_title("B. Supervised vs. Calibrated Benign-Only Anomaly Detection")
    ax2.grid(axis="x", linestyle=":", alpha=0.4)

    ax2.text(
        0.97,
        0.14,
        "Isolation Forest PR-AUC: 0.0218\n(Random baseline: 0.0128)\nSingle-flow L3/L4 features cannot\nisolate web attacks without labels.",
        transform=ax2.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#FFF7ED", edgecolor="#FDBA74"),
    )

    fig.suptitle(
        "Operational Tradeoffs: Shortcut Sensitivity & Single-Flow Anomaly Detection Limits",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.945])
    fig.savefig(out_dir / "fig2_ablation_and_anomaly.png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Generate ML-IDS-Benchmark figures.")
    ap.add_argument("--results", default="results", type=Path)
    ap.add_argument("--out", default="results/figures", type=Path)
    args = ap.parse_args()
    make_figures(args.results, args.out)
    print(f"Saved figures to {args.out.resolve()}")


if __name__ == "__main__":
    main()