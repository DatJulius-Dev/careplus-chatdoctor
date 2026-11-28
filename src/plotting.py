#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Publication-Grade 300 DPI Matplotlib Figure Generator (PNG + Vector PDF)
for CarePlus Telehealth & ChatDoctor Final Project (Master's Edition v2.0).
Returns clean relative paths so exported JSON never leaks container paths.
"""
from pathlib import Path
from typing import Dict, Any
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def generate_all_final_figures(
    out_dir: Path,
    df: pd.DataFrame,
    prob_res: Dict[str, Any],
    dec_res: Dict[str, Any],
    samp_res: Dict[str, Any],
    reg_res: Dict[str, Any],
) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 9.2,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.8,
        "figure.dpi": 300,
    })
    paths = {}

    # FIG 1: Real ChatDoctor Text Lengths & Mean CSAT by Specialty
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.6), constrained_layout=True)
    ax = axes[0]
    in_w = np.clip(df["patient_input_words"], 0, 320)
    out_w = np.clip(df["doctor_output_words"], 0, 320)
    ax.hist(in_w, bins=28, alpha=0.62, color="#0284c7", edgecolor="white", label=f"Patient Input (Mean {df['patient_input_words'].mean():.1f}w)")
    ax.hist(out_w, bins=28, alpha=0.62, color="#0f766e", edgecolor="white", label=f"Doctor Output (Mean {df['doctor_output_words'].mean():.1f}w)")
    ax.set_title("a. Real ChatDoctor Dialogue Word Counts (N=5,000)")
    ax.set_xlabel("Word Count (clipped at 320 for display)")
    ax.set_ylabel("Consultations")
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(loc="upper right")

    ax2 = axes[1]
    specs = ["Cardiology", "Neurology", "Respiratory", "OBGYN & Urology", "Gastroenterology", "Internal Medicine"]
    ai_m = [df[(df["specialty"] == s) & (df["is_ai_triage"] == 1)]["patient_csat_score"].mean() for s in specs]
    st_m = [df[(df["specialty"] == s) & (df["is_ai_triage"] == 0)]["patient_csat_score"].mean() for s in specs]
    yp = np.arange(len(specs))
    ax2.barh(yp - 0.18, ai_m, 0.36, color="#0f766e", label="AI-Assisted Triage")
    ax2.barh(yp + 0.18, st_m, 0.36, color="#d97706", label="Standard Manual Triage")
    ax2.set_yticks(yp)
    ax2.set_yticklabels([s.replace(" & ", "/") for s in specs])
    ax2.set_xlim(55, 96)
    ax2.set_xlabel("Mean Patient CSAT Score")
    ax2.set_title("b. Mean CSAT by Specialty & Triage Mode")
    ax2.grid(True, axis="x", ls="--", alpha=0.35)
    ax2.legend(loc="lower right")
    p1 = out_dir / "final_fig1_eda_distributions.png"
    plt.savefig(p1, dpi=300, bbox_inches="tight")
    plt.savefig(out_dir / "final_fig1_eda_distributions.pdf", bbox_inches="tight")
    plt.close(fig)
    paths["fig1"] = f"outputs/{p1.name}"

    # FIG 2: 4 Theoretical Probability Distributions
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 5.6), constrained_layout=True)
    ax = axes[0, 0]
    csat_v = df["patient_csat_score"].values
    ax.hist(csat_v, bins=26, density=True, color="#e0f2fe", edgecolor="#0284c7", alpha=0.85, label="Empirical")
    xg = np.linspace(csat_v.min(), csat_v.max(), 200)
    mu_n, sd_n = prob_res["normal_csat"]["mu"], prob_res["normal_csat"]["sigma"]
    ax.plot(xg, stats.norm.pdf(xg, mu_n, sd_n), color="#dc2626", lw=2.0, label=f"Normal(mu={mu_n}, sd={sd_n})")
    ax.set_title("a. Normal Fit: Patient CSAT Score")
    ax.legend(); ax.grid(True, ls="--", alpha=0.3)

    ax = axes[0, 1]
    arr_v = df["hourly_arrivals"].values
    kg = np.arange(4, 27)
    lam_p = prob_res["poisson_arrivals"]["lambda_mean"]
    ax.bar(kg - 0.18, [np.mean(arr_v == k) for k in kg], width=0.36, color="#0f766e", alpha=0.85, label="Observed")
    ax.plot(kg + 0.18, stats.poisson.pmf(kg, mu=lam_p), "o-", color="#d97706", lw=1.8, ms=4, label=f"Poisson(lam={lam_p:.2f})")
    ax.set_title("b. Poisson Fit: Hourly Consultation Arrivals")
    ax.legend(); ax.grid(True, ls="--", alpha=0.3)

    ax = axes[1, 0]
    p_b = prob_res["binomial_escalation"]["p"]
    kb = np.arange(0, 15)
    ax.bar(kb, stats.binom.pmf(kb, n=20, p=p_b), color=["#dc2626" if k >= 5 else "#2563eb" for k in kb], alpha=0.85, label=f"Binomial(n=20, p={p_b:.3f})")
    ax.set_title("c. Binomial: Escalations per 20-Case Shift")
    ax.legend(); ax.grid(True, ls="--", alpha=0.3)

    ax = axes[1, 1]
    wv = df["wait_time_min"].values
    beta_e = prob_res["exponential_wait"]["beta_mean_min"]
    ax.hist(wv, bins=28, density=True, color="#fef3c7", edgecolor="#d97706", alpha=0.85, label="Observed Wait")
    wg = np.linspace(0.5, 45.0, 200)
    ax.plot(wg, stats.expon.pdf(wg, scale=beta_e), color="#b91c1c", lw=2.0, label=f"Exp(beta={beta_e:.2f}m)")
    ax.axvline(15.0, color="#0f172a", ls="--", lw=1.3, label="SLA 15 min")
    ax.set_title("d. Exponential Fit: Patient Wait Time (min)")
    ax.legend(); ax.grid(True, ls="--", alpha=0.3)
    p2 = out_dir / "final_fig2_probability_distributions.png"
    plt.savefig(p2, dpi=300, bbox_inches="tight")
    plt.savefig(out_dir / "final_fig2_probability_distributions.pdf", bbox_inches="tight")
    plt.close(fig)
    paths["fig2"] = f"outputs/{p2.name}"

    # FIG 3: Decision Analysis (EMV, CE, Risk Premium & Sensitivity with Break-Even R*)
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.6), constrained_layout=True)
    ax = axes[0]
    alts = ["D1: Full AI", "D2: Hybrid AI", "D3: Manual"]
    xd = np.arange(len(alts))
    ax.bar(xd - 0.26, [r["EMV ($K)"] for r in dec_res["decision_table"]], 0.26, color="#2563eb", label="EMV ($K)")
    ax.bar(xd, [r["CE ($K)"] for r in dec_res["decision_table"]], 0.26, color="#0f766e", label="CE ($K)")
    ax.bar(xd + 0.26, [r["Risk Premium ($K)"] for r in dec_res["decision_table"]], 0.26, color="#d97706", label="Risk Premium ($K)")
    ax.set_xticks(xd); ax.set_xticklabels(alts)
    ax.set_ylabel("Value ($1,000 USD)")
    ax.set_title(f"a. EMV, CE & Risk Premium (R=${dec_res['risk_tolerance_R']:.0f}K)")
    ax.grid(True, axis="y", ls="--", alpha=0.35); ax.legend()

    ax2 = axes[1]
    rv = [r["R_tolerance_k"] for r in dec_res["ce_sensitivity"]]
    ax2.plot(rv, [r["CE_D1"] for r in dec_res["ce_sensitivity"]], "-s", color="#0f766e", lw=2.0, label="CE(D1: Full AI)")
    ax2.plot(rv, [r["CE_D2"] for r in dec_res["ce_sensitivity"]], "-o", color="#d97706", lw=2.0, label="CE(D2: Hybrid)")
    ax2.plot(rv, [r["CE_D3"] for r in dec_res["ce_sensitivity"]], "-^", color="#64748b", lw=1.8, label="CE(D3: Manual)")
    ax2.axvline(dec_res["risk_tolerance_R"], color="#dc2626", ls="--", lw=1.3, label=f"R=${dec_res['risk_tolerance_R']:.0f}K")
    if dec_res.get("breakeven_R_kUSD"):
        ax2.axvline(dec_res["breakeven_R_kUSD"], color="#4f46e5", ls=":", lw=1.4, label=f"R*=${dec_res['breakeven_R_kUSD']:.0f}K")
    ax2.set_title("b. CE Sensitivity to Risk Tolerance R")
    ax2.set_xlabel("Risk Tolerance R ($K)"); ax2.set_ylabel("Certainty Equivalent ($K)")
    ax2.grid(True, ls="--", alpha=0.35); ax2.legend()
    p3 = out_dir / "final_fig3_decision_utility.png"
    plt.savefig(p3, dpi=300, bbox_inches="tight")
    plt.savefig(out_dir / "final_fig3_decision_utility.pdf", bbox_inches="tight")
    plt.close(fig)
    paths["fig3"] = f"outputs/{p3.name}"

    # FIG 4: Sampling CLT Convergence
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.6), constrained_layout=True)
    ax = axes[0]
    for n_sz, clr in [(15, "#dc2626"), (60, "#2563eb"), (300, "#0f766e")]:
        ax.hist(samp_res["clt_distributions"][n_sz], bins=24, density=True, alpha=0.55, color=clr, label=f"n = {n_sz}")
    ax.axvline(samp_res["population_wait_mean"], color="#0f172a", ls="--", lw=1.5, label="Pop Mean")
    ax.set_title("a. CLT Convergence on Skewed Wait Time")
    ax.set_xlabel("Sample Mean Wait Time (min)"); ax.set_ylabel("Density")
    ax.legend(); ax.grid(True, ls="--", alpha=0.35)

    ax2 = axes[1]
    nl = [r["sample_size_n"] for r in samp_res["clt_verification_wait_time"]]
    ax2.plot(nl, [r["theoretical_se"] for r in samp_res["clt_verification_wait_time"]], "-o", color="#2563eb", lw=2.0, label="Theoretical SE")
    ax2.plot(nl, [r["empirical_se"] for r in samp_res["clt_verification_wait_time"]], "--s", color="#dc2626", lw=1.8, label="Empirical Monte Carlo SE")
    ax2.set_title("b. Standard Error Decay vs Sample Size (n)")
    ax2.set_xlabel("Sample Size (n)"); ax2.set_ylabel("Standard Error")
    ax2.legend(); ax2.grid(True, ls="--", alpha=0.35)
    p4 = out_dir / "final_fig4_sampling_clt.png"
    plt.savefig(p4, dpi=300, bbox_inches="tight")
    plt.savefig(out_dir / "final_fig4_sampling_clt.pdf", bbox_inches="tight")
    plt.close(fig)
    paths["fig4"] = f"outputs/{p4.name}"

    # FIG 5: OLS Regression Diagnostics
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 5.4), constrained_layout=True)
    yt, yp, res = reg_res["y_true"], reg_res["y_pred"], reg_res["residuals"]
    ax = axes[0, 0]
    ax.scatter(yp, yt, alpha=0.22, s=10, color="#0284c7")
    lims = [min(yp.min(), yt.min()), max(yp.max(), yt.max())]
    ax.plot(lims, lims, "--", color="#dc2626", lw=1.6, label=f"R2 = {reg_res['model_summary']['r_squared']:.4f}")
    ax.set_title("a. Actual vs Predicted CSAT"); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.legend(); ax.grid(True, ls="--", alpha=0.3)

    ax = axes[0, 1]
    ax.scatter(yp, res, alpha=0.22, s=10, color="#0f766e")
    ax.axhline(0.0, color="#dc2626", ls="--", lw=1.5)
    ax.set_title(f"b. Residuals vs Fitted (BP p={reg_res['diagnostic_tests']['breusch_pagan_p']:.3f})")
    ax.set_xlabel("Fitted"); ax.set_ylabel("Residuals"); ax.grid(True, ls="--", alpha=0.3)

    ax = axes[1, 0]
    ax.hist(res, bins=28, density=True, color="#e0f2fe", edgecolor="#0284c7", alpha=0.85, label="Residuals")
    rg = np.linspace(res.min(), res.max(), 200)
    ax.plot(rg, stats.norm.pdf(rg, 0.0, np.std(res, ddof=1)), color="#dc2626", lw=2.0, label="Normal PDF")
    ax.set_title(f"c. Residual Normality (JB p={reg_res['diagnostic_tests']['jarque_bera_p']:.3f})")
    ax.legend(); ax.grid(True, ls="--", alpha=0.3)

    ax = axes[1, 1]
    coefs = reg_res["coefficients"][1:]
    names_c = [c["Variable"] for c in coefs]
    sb = [c["Std Beta"] for c in coefs]
    yi = np.arange(len(names_c))
    ax.barh(yi, sb, color=["#0f766e" if v >= 0 else "#dc2626" for v in sb], alpha=0.88)
    ax.axvline(0.0, color="#0f172a", lw=1.1)
    ax.set_yticks(yi); ax.set_yticklabels(names_c, fontsize=7.8)
    ax.set_title("d. Standardized Beta Effects (OLS)")
    ax.set_xlabel("Standardized Beta"); ax.grid(True, axis="x", ls="--", alpha=0.3)
    p5 = out_dir / "final_fig5_regression_diagnostics.png"
    plt.savefig(p5, dpi=300, bbox_inches="tight")
    plt.savefig(out_dir / "final_fig5_regression_diagnostics.pdf", bbox_inches="tight")
    plt.close(fig)
    paths["fig5"] = f"outputs/{p5.name}"

    return paths
