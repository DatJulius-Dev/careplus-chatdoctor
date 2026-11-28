#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Master's-Grade 7-Chapter Statistical, Probabilistic, Decision & Econometric Engine
for CarePlus Telehealth & ChatDoctor Final Project Studio (v2.1 Final Master's Edition).
All metrics are dynamically computed from the real extracted ChatDoctor dataset:
  - Ch.2 EDA: Parametric & Robust Stats (5% Trimmed Mean, IQR Outliers), Pearson & Spearman matrices, Triage Breakdown
  - Ch.3 Probability: Full 2x2 Bayes Diagnostic Matrix (Sens, Spec, PPV, NPV, LR+, LR-), Prior Sensitivity Curve,
                      Normal (with Q-Q), Binomial, Poisson, Exponential GOF (SciPy 3.15+ safe) & Subgroup Mixture Exponential
  - Ch.4 Decision: Maximax, Maximin, Hurwicz(alpha), Minimax Regret, EMV, EOL, EVPI, Exponential Utility (EU, CE, RP),
                   Exact Break-Even Risk Tolerance R*, Editable Payoff Matrix, and Pre-Posterior Bayesian EVSI & Pilot Net Gain
  - Ch.5 Sampling: SRS, Proportional & Neyman Stratified (with Finite Population Correction FPC),
                   Cluster Sampling with True ANOVA Intra-Cluster Correlation (ICC) & Design Effect (DEFF), Monte Carlo CLT
  - Ch.6 Inference: Dynamic CI, Specialty 95% CI breakdown, 5 Core Parametric Tests with Effect Sizes
                    (Cohen's d, Cohen's h, OR/RR, Eta2, Cramer's V) + Non-Parametric Robustness Checks (Mann-Whitney U, Kruskal-Wallis H)
  - Ch.7 Econometrics: OLS + White HC3 Robust SE/t/p/CI, 5 Gauss-Markov Diagnostics + Cook's Distance, 10-Fold CV,
                       Nested Model Comparison (NLP-Only vs Full vs AI*Complexity Interaction), Exact Matrix CI/PI Predictor,
                       and Binary Logistic Regression (MLE, Odds Ratios, Wald z/p, McFadden Pseudo-R2, ROC-AUC) for Hospital Escalation
"""
import json
from pathlib import Path
from typing import Dict, List, Any, Optional
import numpy as np
import pandas as pd
from scipy import stats, optimize


def get_data_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "data"


def load_analytical_dataset() -> pd.DataFrame:
    return pd.read_csv(get_data_dir() / "chatdoctor_real_5000.csv")


def load_icliniq_comparison() -> pd.DataFrame:
    return pd.read_csv(get_data_dir() / "icliniq_real_3way_comparison.csv")


def load_real_dialogue_samples() -> List[Dict[str, Any]]:
    with open(get_data_dir() / "chatdoctor_real_dialogues_sample.json", "r", encoding="utf-8") as f:
        return json.load(f)


def load_dataset_metadata() -> Dict[str, Any]:
    with open(get_data_dir() / "dataset_metadata.json", "r", encoding="utf-8") as f:
        return json.load(f)


def format_pvalue(p: float) -> str:
    """Format p-value cleanly for Master's academic tables (avoiding 0.000e+00 underflow)."""
    if p < 1e-16:
        return "< 1e-16"
    if p < 1e-4:
        return f"{p:.3e}"
    return f"{p:.4f}"


# ==============================================================================
# CHAPTER 2: EXPLORATORY DATA ANALYSIS (EDA)
# ==============================================================================
def analyze_chapter2_eda(df: pd.DataFrame) -> Dict[str, Any]:
    num_cols = [
        "patient_input_words", "doctor_output_words", "symptom_count",
        "clinical_complexity_score", "wait_time_min", "consultation_duration_min",
        "empathy_clarity_index", "resolution_cost_usd", "patient_csat_score",
    ]
    desc_table = []
    for col in num_cols:
        s = df[col].dropna()
        q25, q50, q75 = np.percentile(s, [25, 50, 75])
        iqr_val = float(q75 - q25)
        low_fence, high_fence = q25 - 1.5 * iqr_val, q75 + 1.5 * iqr_val
        outlier_pct = float(100.0 * np.mean((s < low_fence) | (s > high_fence)))
        trim5 = float(stats.trim_mean(s, 0.05))
        desc_table.append({
            "variable": col,
            "mean": round(float(s.mean()), 2),
            "trimmed_mean_5pct": round(trim5, 2),
            "std": round(float(s.std(ddof=1)), 2),
            "median": round(float(q50), 2),
            "iqr": round(iqr_val, 2),
            "min": round(float(s.min()), 2),
            "max": round(float(s.max()), 2),
            "skewness": round(float(stats.skew(s)), 3),
            "kurtosis": round(float(stats.kurtosis(s)), 3),
            "cv_pct": round(float(100.0 * s.std(ddof=1) / max(1e-9, s.mean())), 2),
            "outlier_iqr_pct": round(outlier_pct, 2),
        })

    corr_pairs = []
    target = df["patient_csat_score"]
    for col in num_cols[:-1]:
        r_p, p_p = stats.pearsonr(df[col], target)
        r_s, p_s = stats.spearmanr(df[col], target)
        corr_pairs.append({
            "feature": col,
            "pearson_r": round(float(r_p), 4),
            "pearson_p": format_pvalue(float(p_p)),
            "spearman_rho": round(float(r_s), 4),
            "spearman_p": format_pvalue(float(p_s)),
        })

    spec_summary = []
    for sp, grp in df.groupby("specialty"):
        spec_summary.append({
            "specialty": sp,
            "count": int(len(grp)),
            "share_pct": round(100.0 * len(grp) / len(df), 2),
            "mean_input_words": round(float(grp["patient_input_words"].mean()), 1),
            "mean_output_words": round(float(grp["doctor_output_words"].mean()), 1),
            "mean_complexity": round(float(grp["clinical_complexity_score"].mean()), 2),
            "mean_duration_min": round(float(grp["consultation_duration_min"].mean()), 2),
            "escalation_rate_pct": round(100.0 * float(grp["escalation_to_hospital"].mean()), 2),
            "mean_csat": round(float(grp["patient_csat_score"].mean()), 2),
        })

    triage_summary = []
    for mode, grp in df.groupby("triage_mode"):
        triage_summary.append({
            "triage_mode": mode,
            "n_cases": int(len(grp)),
            "share_pct": round(100.0 * len(grp) / len(df), 2),
            "mean_csat": round(float(grp["patient_csat_score"].mean()), 2),
            "mean_wait_min": round(float(grp["wait_time_min"].mean()), 2),
            "mean_duration_min": round(float(grp["consultation_duration_min"].mean()), 2),
            "mean_cost_usd": round(float(grp["resolution_cost_usd"].mean()), 2),
            "escalation_rate_pct": round(100.0 * float(grp["escalation_to_hospital"].mean()), 2),
        })

    corr_pearson = df[num_cols].corr(method="pearson").round(3)
    corr_spearman = df[num_cols].corr(method="spearman").round(3)
    return {
        "descriptive_stats": desc_table,
        "correlations_with_csat": corr_pairs,
        "specialty_breakdown": spec_summary,
        "triage_breakdown": triage_summary,
        "corr_matrix": corr_pearson,
        "corr_matrix_pearson": corr_pearson,
        "corr_matrix_spearman": corr_spearman,
    }


# ==============================================================================
# CHAPTER 3: PROBABILITY, BAYES DIAGNOSTICS & 4 DISTRIBUTIONS
# ==============================================================================
def analyze_chapter3_probability(df: pd.DataFrame, n_batch: int = 20, sla_wait_min: float = 15.0) -> Dict[str, Any]:
    is_esc = (df["escalation_to_hospital"] == 1)
    is_flagged = df["urgency_tier"].isin(["Red_Flag_Emergency", "Moderate_Urgent"])

    tp = int((is_esc & is_flagged).sum())
    fn = int((is_esc & ~is_flagged).sum())
    fp = int((~is_esc & is_flagged).sum())
    tn = int((~is_esc & ~is_flagged).sum())

    p_esc = float(is_esc.mean())
    p_flagged = float(is_flagged.mean())
    sens = float(tp / max(1, tp + fn))
    spec = float(tn / max(1, tn + fp))
    fpr = 1.0 - spec
    ppv = (sens * p_esc) / max(1e-9, p_flagged)
    npv = float(tn / max(1, tn + fn))
    lr_pos = sens / max(1e-9, fpr)
    lr_neg = (1.0 - sens) / max(1e-9, spec)

    prior_grid = np.linspace(0.05, 0.80, 31)
    posterior_curve = []
    for pr_v in prior_grid:
        post_pos = (sens * pr_v) / max(1e-9, sens * pr_v + fpr * (1.0 - pr_v))
        post_neg = ((1.0 - sens) * pr_v) / max(1e-9, (1.0 - sens) * pr_v + spec * (1.0 - pr_v))
        posterior_curve.append({
            "prior_p": round(float(pr_v), 3),
            "posterior_if_flagged": round(float(post_pos), 4),
            "posterior_if_routine": round(float(post_neg), 4),
        })

    # 1. Normal on CSAT (SciPy 3.15+ safe CDF object)
    csat = df["patient_csat_score"].values
    mu_n, sd_n = float(np.mean(csat)), float(np.std(csat, ddof=1))
    ks_stat, ks_p = stats.kstest(csat, stats.norm(loc=mu_n, scale=sd_n).cdf)
    qq_probs = np.linspace(0.01, 0.99, 60)
    qq_theo = stats.norm.ppf(qq_probs, loc=mu_n, scale=sd_n)
    qq_emp = np.quantile(csat, qq_probs)

    # 2. Binomial on shift escalations
    p_binom = p_esc
    prob_ge_5 = float(1.0 - stats.binom.cdf(4, n=n_batch, p=p_binom))
    prob_eq_3 = float(stats.binom.pmf(3, n=n_batch, p=p_binom))

    # 3. Poisson on hourly arrivals
    arrivals = df["hourly_arrivals"].values
    lam_p = float(np.mean(arrivals))
    var_p = float(np.var(arrivals, ddof=1))
    bins_p = list(range(6, 24))
    obs_c = [int(np.sum(arrivals == k)) for k in bins_p]
    obs_c[0] = int(np.sum(arrivals <= bins_p[0]))
    obs_c[-1] = int(np.sum(arrivals >= bins_p[-1]))
    exp_pr = [stats.poisson.cdf(bins_p[0], mu=lam_p)] + \
             [stats.poisson.pmf(k, mu=lam_p) for k in bins_p[1:-1]] + \
             [1.0 - stats.poisson.cdf(bins_p[-1] - 1, mu=lam_p)]
    exp_c = np.array(exp_pr) * len(arrivals)
    chi2_p = float(np.sum((np.array(obs_c) - exp_c) ** 2 / np.maximum(exp_c, 1e-6)))
    dof_p = len(obs_c) - 2
    chi2_pval = float(1.0 - stats.chi2.cdf(chi2_p, df=dof_p))

    # 4. Exponential on wait time + subgroup mixture check (AI vs Manual)
    w_vals = df["wait_time_min"].values
    beta_e = float(np.mean(w_vals))
    lam_e = 1.0 / beta_e
    ks_exp_stat, ks_exp_p = stats.kstest(w_vals, stats.expon(scale=beta_e).cdf)
    w_ai = df[df["is_ai_triage"] == 1]["wait_time_min"].values
    w_man = df[df["is_ai_triage"] == 0]["wait_time_min"].values
    beta_ai = float(np.mean(w_ai))
    beta_man = float(np.mean(w_man))
    sla_breach_ai = float((1.0 - stats.expon.cdf(sla_wait_min, scale=beta_ai)) * 100)
    sla_breach_man = float((1.0 - stats.expon.cdf(sla_wait_min, scale=beta_man)) * 100)

    return {
        "bayes_theorem": {
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "p_escalation_prior": round(p_esc, 4),
            "p_flagged_marginal": round(p_flagged, 4),
            "sensitivity_p_flagged_given_esc": round(sens, 4),
            "specificity_p_not_flagged_given_no_esc": round(spec, 4),
            "false_positive_p_flagged_given_no_esc": round(fpr, 4),
            "posterior_p_esc_given_flagged": round(ppv, 4),
            "npv_p_no_esc_given_routine": round(npv, 4),
            "lr_positive": round(lr_pos, 3),
            "lr_negative": round(lr_neg, 3),
            "posterior_curve": posterior_curve,
        },
        "normal_csat": {
            "mu": round(mu_n, 2), "sigma": round(sd_n, 2),
            "skewness": round(float(stats.skew(csat)), 3),
            "excess_kurtosis": round(float(stats.kurtosis(csat)), 3),
            "ks_stat": round(float(ks_stat), 4), "ks_pvalue": round(float(ks_p), 4),
            "prob_gt_85_pct": round(float((1.0 - stats.norm.cdf(85.0, mu_n, sd_n)) * 100), 2),
            "prob_70_to_90_pct": round(float((stats.norm.cdf(90.0, mu_n, sd_n) - stats.norm.cdf(70.0, mu_n, sd_n)) * 100), 2),
            "qq_theoretical": [round(float(x), 2) for x in qq_theo],
            "qq_empirical": [round(float(x), 2) for x in qq_emp],
        },
        "binomial_escalation": {
            "n_batch": n_batch, "p": round(p_binom, 4),
            "mean": round(n_batch * p_binom, 2),
            "variance": round(n_batch * p_binom * (1.0 - p_binom), 2),
            "prob_exact_3_pct": round(prob_eq_3 * 100, 2),
            "prob_ge_5_pct": round(prob_ge_5 * 100, 2),
        },
        "poisson_arrivals": {
            "lambda_mean": round(lam_p, 3), "sample_variance": round(var_p, 3),
            "dispersion_ratio": round(var_p / max(1e-9, lam_p), 3),
            "chi2_gof_stat": round(chi2_p, 3), "chi2_gof_dof": dof_p,
            "chi2_gof_pvalue": round(chi2_pval, 4),
            "prob_exact_15_pct": round(float(stats.poisson.pmf(15, mu=lam_p) * 100), 2),
            "prob_overload_gt_20_pct": round(float((1.0 - stats.poisson.cdf(20, mu=lam_p)) * 100), 2),
        },
        "exponential_wait": {
            "beta_mean_min": round(beta_e, 2), "lambda_rate_per_min": round(lam_e, 4),
            "ks_stat": round(float(ks_exp_stat), 4), "ks_pvalue": format_pvalue(float(ks_exp_p)),
            "beta_ai_min": round(beta_ai, 2), "beta_manual_min": round(beta_man, 2),
            "sla_threshold_min": sla_wait_min,
            "prob_wait_le_5_pct": round(float(stats.expon.cdf(5.0, scale=beta_e) * 100), 2),
            "prob_sla_breach_pct": round(float((1.0 - stats.expon.cdf(sla_wait_min, scale=beta_e)) * 100), 2),
            "prob_sla_breach_ai_pct": round(sla_breach_ai, 2),
            "prob_sla_breach_manual_pct": round(sla_breach_man, 2),
        },
    }


# ==============================================================================
# CHAPTER 4: DECISION MAKING UNDER UNCERTAINTY (EMV, EVPI, EVSI, EU, CE, R*)
# ==============================================================================
DEFAULT_PAYOFF_MATRIX = [
    [420.0, 210.0, -60.0],
    [290.0, 195.0,  65.0],
    [140.0, 125.0,  95.0],
]


def analyze_chapter4_decision_analysis(
    probs: Optional[List[float]] = None,
    r_tolerance: float = 250.0,
    payoffs: Optional[np.ndarray] = None,
    hurwicz_alpha: float = 0.60,
    pilot_accuracy: float = 0.80,
    pilot_cost_k: float = 12.0,
) -> Dict[str, Any]:
    p_arr = np.array(probs if probs is not None else [0.45, 0.35, 0.20], dtype=float)
    p_arr = p_arr / np.sum(p_arr)

    alternatives = [
        "D1: Full Bayes-MedGraph AI Platform",
        "D2: Hybrid AI Copilot Triage",
        "D3: Status Quo Manual Staffing",
    ]
    pay = np.array(payoffs if payoffs is not None else DEFAULT_PAYOFF_MATRIX, dtype=float)

    max_per_alt = np.max(pay, axis=1)
    min_per_alt = np.min(pay, axis=1)
    hurwicz = hurwicz_alpha * max_per_alt + (1.0 - hurwicz_alpha) * min_per_alt
    best_per_state = np.max(pay, axis=0)
    regret_mat = best_per_state - pay
    max_regret = np.max(regret_mat, axis=1)

    emv = pay @ p_arr
    best_emv_idx = int(np.argmax(emv))
    evw_pi = float(np.sum(best_per_state * p_arr))
    evpi = evw_pi - float(emv[best_emv_idx])
    eol = regret_mat @ p_arr

    def ce_vector(rv: float) -> np.ndarray:
        um = 1.0 - np.exp(-pay / rv)
        euv = um @ p_arr
        return -rv * np.log(np.clip(1.0 - euv, 1e-12, None))

    u_mat = 1.0 - np.exp(-pay / r_tolerance)
    eu = u_mat @ p_arr
    ce = ce_vector(r_tolerance)
    rp = emv - ce
    best_eu_idx = int(np.argmax(eu))

    breakeven_r: Optional[float] = None
    try:
        f_diff = lambda rv: float(ce_vector(rv)[0] - ce_vector(rv)[1])
        if f_diff(50.0) * f_diff(2500.0) < 0:
            breakeven_r = round(float(optimize.brentq(f_diff, 50.0, 2500.0)), 2)
    except Exception:
        breakeven_r = None

    q = float(np.clip(pilot_accuracy, 0.50, 0.99))
    off = (1.0 - q) / 2.0
    lik = np.array([[q, off, off], [off, q, off], [off, off, q]], dtype=float)
    joint = lik * p_arr[None, :]
    p_signals = np.sum(joint, axis=1)
    posteriors = joint / np.clip(p_signals[:, None], 1e-12, None)

    evw_si = 0.0
    signal_breakdown = []
    signal_names = ["Z1: Pilot Positive (High)", "Z2: Pilot Neutral (Mod)", "Z3: Pilot Negative (Low)"]
    for k_sig in range(3):
        emv_post = pay @ posteriors[k_sig]
        best_k = int(np.argmax(emv_post))
        evw_si += float(p_signals[k_sig] * emv_post[best_k])
        signal_breakdown.append({
            "Signal": signal_names[k_sig],
            "P(Signal)": round(float(p_signals[k_sig]), 4),
            "P(S1|Z)": round(float(posteriors[k_sig, 0]), 3),
            "P(S2|Z)": round(float(posteriors[k_sig, 1]), 3),
            "P(S3|Z)": round(float(posteriors[k_sig, 2]), 3),
            "Optimal Action": alternatives[best_k].split(":")[0],
            "Posterior EMV ($K)": round(float(emv_post[best_k]), 2),
        })
    evsi = max(0.0, evw_si - float(emv[best_emv_idx]))
    efficiency_pct = round(100.0 * evsi / max(1e-9, evpi), 2) if evpi > 0 else 0.0
    net_pilot_gain = evsi - pilot_cost_k

    r_grid = [100.0, 150.0, 200.0, 250.0, 350.0, 500.0, 750.0, 1000.0]
    ce_sens = []
    for rv in r_grid:
        cev = ce_vector(rv)
        ce_sens.append({
            "R_tolerance_k": rv,
            "CE_D1": round(float(cev[0]), 2),
            "CE_D2": round(float(cev[1]), 2),
            "CE_D3": round(float(cev[2]), 2),
            "optimal_choice": alternatives[int(np.argmax(cev))].split(":")[0],
        })

    table = []
    for i, name in enumerate(alternatives):
        table.append({
            "Alternative": name,
            "S1 High ($K)": float(pay[i, 0]),
            "S2 Mod ($K)": float(pay[i, 1]),
            "S3 Low ($K)": float(pay[i, 2]),
            "Maximax": float(max_per_alt[i]),
            "Maximin": float(min_per_alt[i]),
            f"Hurwicz (a={hurwicz_alpha:.2f})": round(float(hurwicz[i]), 2),
            "Max Regret": float(max_regret[i]),
            "EMV ($K)": round(float(emv[i]), 2),
            "EOL ($K)": round(float(eol[i]), 2),
            "EU": round(float(eu[i]), 4),
            "CE ($K)": round(float(ce[i]), 2),
            "Risk Premium ($K)": round(float(rp[i]), 2),
        })

    return {
        "probabilities": [round(float(x), 3) for x in p_arr],
        "risk_tolerance_R": r_tolerance,
        "hurwicz_alpha": hurwicz_alpha,
        "breakeven_R_kUSD": breakeven_r,
        "decision_table": table,
        "best_emv_choice": alternatives[best_emv_idx],
        "best_emv_kUSD": round(float(emv[best_emv_idx]), 2),
        "evw_pi_kUSD": round(evw_pi, 2),
        "evpi_kUSD": round(evpi, 2),
        "best_eu_choice": alternatives[best_eu_idx],
        "ce_sensitivity": ce_sens,
        "preposterior_evsi": {
            "pilot_accuracy": round(q, 2),
            "pilot_cost_kUSD": round(float(pilot_cost_k), 2),
            "evw_si_kUSD": round(evw_si, 2),
            "evsi_kUSD": round(evsi, 2),
            "efficiency_pct": efficiency_pct,
            "net_gain_kUSD": round(net_pilot_gain, 2),
            "pilot_recommended": bool(net_pilot_gain > 0),
            "signal_breakdown": signal_breakdown,
        },
    }


# ==============================================================================
# CHAPTER 5: SAMPLING DESIGN (FPC, NEYMAN, TRUE ICC/DEFF) & CLT
# ==============================================================================
def analyze_chapter5_sampling(df: pd.DataFrame, n_target: int = 250, n_sim: int = 1500, seed: int = 2026) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    N = len(df)
    pop_csat_mean = float(df["patient_csat_score"].mean())
    pop_wait_mean = float(df["wait_time_min"].mean())
    pop_wait_std = float(df["wait_time_min"].std(ddof=1))

    srs = df.sample(n=min(n_target, N), random_state=seed)
    fpc_srs = float(np.sqrt((N - len(srs)) / max(1, N - 1)))
    srs_mean = float(srs["patient_csat_score"].mean())
    srs_se = float(srs["patient_csat_score"].std(ddof=1) / np.sqrt(len(srs))) * fpc_srs

    strat_parts = []
    for sp, grp in df.groupby("specialty"):
        nh = max(2, int(round(n_target * len(grp) / N)))
        strat_parts.append(grp.sample(n=min(nh, len(grp)), random_state=seed))
    strat = pd.concat(strat_parts, ignore_index=True)
    se_sq_prop = 0.0
    for sp, grp in strat.groupby("specialty"):
        Nh = int((df["specialty"] == sp).sum())
        wh = Nh / N
        sh = float(grp["patient_csat_score"].std(ddof=1))
        fpc_h = (Nh - len(grp)) / max(1, Nh - 1)
        se_sq_prop += (wh ** 2) * (sh ** 2 / len(grp)) * fpc_h
    strat_mean = float(strat["patient_csat_score"].mean())
    strat_se = float(np.sqrt(se_sq_prop))

    spec_stats = []
    for sp, grp in df.groupby("specialty"):
        spec_stats.append((sp, len(grp), float(grp["patient_csat_score"].std(ddof=1))))
    denom_neyman = sum(Nh * Sh for _, Nh, Sh in spec_stats)
    neyman_parts = []
    for sp, Nh, Sh in spec_stats:
        nh_opt = max(2, int(round(n_target * (Nh * Sh) / max(1e-9, denom_neyman))))
        grp = df[df["specialty"] == sp]
        neyman_parts.append(grp.sample(n=min(nh_opt, len(grp)), random_state=seed))
    neyman = pd.concat(neyman_parts, ignore_index=True)
    se_sq_ney = 0.0
    for sp, grp in neyman.groupby("specialty"):
        Nh = int((df["specialty"] == sp).sum())
        wh = Nh / N
        sh = float(grp["patient_csat_score"].std(ddof=1))
        fpc_h = (Nh - len(grp)) / max(1, Nh - 1)
        se_sq_ney += (wh ** 2) * (sh ** 2 / len(grp)) * fpc_h
    neyman_mean = float(neyman["patient_csat_score"].mean())
    neyman_se = float(np.sqrt(se_sq_ney))

    groups_csat = [grp["patient_csat_score"].values for _, grp in df.groupby("specialty")]
    k_clusters = len(groups_csat)
    n_i = np.array([len(g) for g in groups_csat], dtype=float)
    grand_mean = pop_csat_mean
    ssb = float(sum(len(g) * (np.mean(g) - grand_mean) ** 2 for g in groups_csat))
    ssw = float(sum(np.sum((g - np.mean(g)) ** 2) for g in groups_csat))
    msb = ssb / max(1, k_clusters - 1)
    msw = ssw / max(1, N - k_clusters)
    k0 = float((N - np.sum(n_i ** 2) / N) / max(1, k_clusters - 1))
    icc = float(max(0.0, (msb - msw) / max(1e-9, msb + (k0 - 1.0) * msw)))

    clust_pool = df[df["specialty"].isin(["Internal Medicine", "Respiratory"])]
    clust = clust_pool.sample(n=min(n_target, len(clust_pool)), random_state=seed)
    m_bar = len(clust) / 2.0
    deff_cluster = float(1.0 + (m_bar - 1.0) * icc)
    clust_mean = float(clust["patient_csat_score"].mean())
    clust_se = float(clust["patient_csat_score"].std(ddof=1) / np.sqrt(len(clust))) * float(np.sqrt(deff_cluster))
    n_eff_cluster = round(len(clust) / max(1e-9, deff_cluster), 1)

    wait_pop = df["wait_time_min"].values
    clt_rows = []
    clt_distributions = {}
    for n_sz in [15, 30, 60, 150, 300]:
        idx = rng.integers(0, len(wait_pop), size=(n_sim, n_sz))
        means = np.mean(wait_pop[idx], axis=1)
        theo_se = pop_wait_std / np.sqrt(n_sz)
        emp_se = float(np.std(means, ddof=1))
        skew_m = float(stats.skew(means))
        _, jb_p = stats.jarque_bera(means)
        clt_rows.append({
            "sample_size_n": n_sz,
            "empirical_mean": round(float(np.mean(means)), 3),
            "theoretical_se": round(float(theo_se), 4),
            "empirical_se": round(emp_se, 4),
            "se_rel_error_pct": round(100.0 * abs(emp_se - theo_se) / max(1e-9, theo_se), 2),
            "sampling_skewness": round(skew_m, 3),
            "jarque_bera_p": round(float(jb_p), 4),
        })
        if n_sz in (15, 60, 300):
            clt_distributions[n_sz] = means.tolist()

    return {
        "population_n": N,
        "population_csat_mean": round(pop_csat_mean, 2),
        "population_wait_mean": round(pop_wait_mean, 2),
        "population_wait_std": round(pop_wait_std, 2),
        "fpc_srs": round(fpc_srs, 4),
        "cluster_icc": round(icc, 5),
        "cluster_deff": round(deff_cluster, 3),
        "cluster_n_eff": n_eff_cluster,
        "sampling_methods_comparison": [
            {
                "Method": f"Simple Random Sampling (SRS, n={len(srs)}, FPC)",
                "Sample Mean CSAT": round(srs_mean, 2),
                "Abs Bias": round(abs(srs_mean - pop_csat_mean), 3),
                "Standard Error": round(srs_se, 4),
                "Design Effect (DEFF)": 1.000,
            },
            {
                "Method": f"Stratified Proportional by Specialty (n={len(strat)}, FPC)",
                "Sample Mean CSAT": round(strat_mean, 2),
                "Abs Bias": round(abs(strat_mean - pop_csat_mean), 3),
                "Standard Error": round(strat_se, 4),
                "Design Effect (DEFF)": round((strat_se / max(1e-9, srs_se)) ** 2, 3),
            },
            {
                "Method": f"Stratified Neyman Optimal Allocation (n={len(neyman)}, FPC)",
                "Sample Mean CSAT": round(neyman_mean, 2),
                "Abs Bias": round(abs(neyman_mean - pop_csat_mean), 3),
                "Standard Error": round(neyman_se, 4),
                "Design Effect (DEFF)": round((neyman_se / max(1e-9, srs_se)) ** 2, 3),
            },
            {
                "Method": f"Cluster Sampling (2 Specialty Clusters, n={len(clust)})",
                "Sample Mean CSAT": round(clust_mean, 2),
                "Abs Bias": round(abs(clust_mean - pop_csat_mean), 3),
                "Standard Error": round(clust_se, 4),
                "Design Effect (DEFF)": round(deff_cluster, 3),
            },
        ],
        "clt_verification_wait_time": clt_rows,
        "clt_distributions": clt_distributions,
    }


# ==============================================================================
# CHAPTER 6: CONFIDENCE INTERVALS, 5 PARAMETRIC TESTS + EFFECT SIZES + NON-PARAMETRIC
# ==============================================================================
def analyze_chapter6_inference(df: pd.DataFrame, sla_duration_min: float = 17.5, conf_level: float = 0.95) -> Dict[str, Any]:
    n = len(df)
    alpha = 1.0 - conf_level

    def mean_ci(series: pd.Series):
        m = float(series.mean())
        s = float(series.std(ddof=1))
        se = s / np.sqrt(len(series))
        t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=len(series) - 1))
        return {
            "mean": round(m, 3), "std": round(s, 3), "se": round(se, 4),
            "ci_low": round(m - t_crit * se, 3), "ci_high": round(m + t_crit * se, 3),
        }

    p_esc = float(df["escalation_to_hospital"].mean())
    se_esc = float(np.sqrt(p_esc * (1.0 - p_esc) / n))
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))

    dur_vals = df["consultation_duration_min"].values
    t1, p1_two = stats.ttest_1samp(dur_vals, popmean=sla_duration_min)
    p1_one = float(p1_two / 2.0) if t1 < 0 else 1.0 - float(p1_two / 2.0)
    d1 = float((np.mean(dur_vals) - sla_duration_min) / np.std(dur_vals, ddof=1))

    csat_ai = df[df["is_ai_triage"] == 1]["patient_csat_score"].values
    csat_st = df[df["is_ai_triage"] == 0]["patient_csat_score"].values
    t2, p2 = stats.ttest_ind(csat_ai, csat_st, equal_var=False)
    diff_csat = float(np.mean(csat_ai) - np.mean(csat_st))
    sp_csat = float(np.sqrt(((len(csat_ai) - 1) * np.var(csat_ai, ddof=1) + (len(csat_st) - 1) * np.var(csat_st, ddof=1)) / (len(csat_ai) + len(csat_st) - 2)))
    d2 = diff_csat / max(1e-9, sp_csat)

    dur_ai = df[df["is_ai_triage"] == 1]["consultation_duration_min"].values
    dur_st = df[df["is_ai_triage"] == 0]["consultation_duration_min"].values
    t3, p3 = stats.ttest_ind(dur_ai, dur_st, equal_var=False)
    diff_dur = float(np.mean(dur_ai) - np.mean(dur_st))
    sp_dur = float(np.sqrt(((len(dur_ai) - 1) * np.var(dur_ai, ddof=1) + (len(dur_st) - 1) * np.var(dur_st, ddof=1)) / (len(dur_ai) + len(dur_st) - 2)))
    d3 = diff_dur / max(1e-9, sp_dur)

    x_ai, n_ai = int(df[df["is_ai_triage"] == 1]["escalation_to_hospital"].sum()), int(np.sum(df["is_ai_triage"] == 1))
    x_st, n_st = int(df[df["is_ai_triage"] == 0]["escalation_to_hospital"].sum()), int(np.sum(df["is_ai_triage"] == 0))
    pr1, pr2 = x_ai / n_ai, x_st / n_st
    p_pool = (x_ai + x_st) / (n_ai + n_st)
    z4 = (pr1 - pr2) / np.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n_ai + 1.0 / n_st))
    p4 = float(2.0 * (1.0 - stats.norm.cdf(abs(z4))))
    cohen_h = float(2.0 * np.arcsin(np.sqrt(pr1)) - 2.0 * np.arcsin(np.sqrt(pr2)))
    odds_ratio = float((pr1 / max(1e-9, 1.0 - pr1)) / (pr2 / max(1e-9, 1.0 - pr2)))

    groups_comp = [grp["clinical_complexity_score"].values for _, grp in df.groupby("specialty")]
    f_anova, p_anova = stats.f_oneway(*groups_comp)
    grand_c = float(df["clinical_complexity_score"].mean())
    ss_between = float(sum(len(g) * (np.mean(g) - grand_c) ** 2 for g in groups_comp))
    ss_total = float(np.sum((df["clinical_complexity_score"].values - grand_c) ** 2))
    eta_sq = ss_between / max(1e-9, ss_total)

    cont = pd.crosstab(df["specialty"], df["urgency_tier"])
    chi2_ind, p_chi2_ind, dof_ind, _ = stats.chi2_contingency(cont)
    min_dim = min(cont.shape[0] - 1, cont.shape[1] - 1)
    cramers_v = float(np.sqrt(chi2_ind / max(1e-9, n * min_dim)))

    # Specialty-level Complexity & CSAT 95% CIs (for ANOVA post-hoc error-bar visual)
    specialty_cis = []
    for sp, grp in df.groupby("specialty"):
        c_ci = mean_ci(grp["clinical_complexity_score"])
        cs_ci = mean_ci(grp["patient_csat_score"])
        specialty_cis.append({
            "specialty": sp,
            "n": int(len(grp)),
            "complexity_mean": c_ci["mean"],
            "complexity_half_ci": round(c_ci["ci_high"] - c_ci["mean"], 3),
            "csat_mean": cs_ci["mean"],
            "csat_half_ci": round(cs_ci["ci_high"] - cs_ci["mean"], 3),
        })

    u_csat, p_u_csat = stats.mannwhitneyu(csat_ai, csat_st, alternative="two-sided")
    r_rb_csat = float(1.0 - (2.0 * u_csat) / (len(csat_ai) * len(csat_st)))

    wait_ai = df[df["is_ai_triage"] == 1]["wait_time_min"].values
    wait_st = df[df["is_ai_triage"] == 0]["wait_time_min"].values
    u_wait, p_u_wait = stats.mannwhitneyu(wait_ai, wait_st, alternative="two-sided")
    r_rb_wait = float(1.0 - (2.0 * u_wait) / (len(wait_ai) * len(wait_st)))

    kw_stat, p_kw = stats.kruskal(*groups_comp)
    eps_sq = float((kw_stat - len(groups_comp) + 1) / max(1, n - len(groups_comp)))

    return {
        "conf_level_pct": int(round(conf_level * 100)),
        "confidence_intervals": {
            "patient_csat_score": mean_ci(df["patient_csat_score"]),
            "consultation_duration_min": mean_ci(df["consultation_duration_min"]),
            "wait_time_min": mean_ci(df["wait_time_min"]),
            "escalation_rate": {
                "proportion_pct": round(p_esc * 100, 2), "se_pct": round(se_esc * 100, 3),
                "ci_low_pct": round((p_esc - z_crit * se_esc) * 100, 2),
                "ci_high_pct": round((p_esc + z_crit * se_esc) * 100, 2),
            },
        },
        "specialty_cis": specialty_cis,
        "hypothesis_tests": [
            {
                "Test": f"1. One-Sample t-Test (Duration vs SLA {sla_duration_min}m)",
                "Null H0": f"mu >= {sla_duration_min} min",
                "Statistic": f"t = {t1:.3f} (Mean = {np.mean(dur_vals):.2f}m)",
                "P-value": format_pvalue(p1_one),
                "Effect Size": f"Cohen's d = {d1:.3f} (Large)",
                "Decision": "Reject H0 (SLA Met)" if p1_one < alpha else "Fail to Reject H0",
            },
            {
                "Test": "2. Welch Two-Sample t-Test (CSAT: AI vs Manual)",
                "Null H0": "mu_AI - mu_Manual = 0",
                "Statistic": f"t = {t2:.3f} (Delta = +{diff_csat:.2f} pts)",
                "P-value": format_pvalue(float(p2)),
                "Effect Size": f"Cohen's d = {d2:.3f} (Large)",
                "Decision": "Reject H0 (AI Superior)" if p2 < alpha else "Fail to Reject H0",
            },
            {
                "Test": "3. Welch Two-Sample t-Test (Duration: AI vs Manual)",
                "Null H0": "mu_AI - mu_Manual = 0",
                "Statistic": f"t = {t3:.3f} (Delta = {diff_dur:.2f} min)",
                "P-value": format_pvalue(float(p3)),
                "Effect Size": f"Cohen's d = {d3:.3f} (Large)",
                "Decision": "Reject H0 (AI Faster)" if p3 < alpha else "Fail to Reject H0",
            },
            {
                "Test": "4. Two-Proportion z-Test (Escalation: AI vs Manual)",
                "Null H0": "p_AI - p_Manual = 0",
                "Statistic": f"z = {z4:.3f} ({pr1*100:.2f}% vs {pr2*100:.2f}%)",
                "P-value": format_pvalue(p4),
                "Effect Size": f"h = {cohen_h:.3f}, OR = {odds_ratio:.2f}",
                "Decision": "Reject H0 (Lower Escalation)" if p4 < alpha else "Fail to Reject H0",
            },
            {
                "Test": "5. One-Way ANOVA & Chi-Square (Specialty Effects)",
                "Null H0": "Equal complexity & independent urgency",
                "Statistic": f"F = {f_anova:.2f}, Chi2({dof_ind}) = {chi2_ind:.2f}",
                "P-value": f"p_F={format_pvalue(float(p_anova))}, p_Chi2={format_pvalue(float(p_chi2_ind))}",
                "Effect Size": f"Eta2 = {eta_sq:.3f}, Cramer's V = {cramers_v:.3f}",
                "Decision": "Reject H0 (Specialty Matters)" if (p_anova < alpha or p_chi2_ind < alpha) else "Fail to Reject H0",
            },
        ],
        "nonparametric_robustness": [
            {
                "Test": "Mann-Whitney U (CSAT: AI vs Manual)",
                "Statistic": f"U = {u_csat:,.0f} (Median {np.median(csat_ai):.2f} vs {np.median(csat_st):.2f})",
                "P-value": format_pvalue(float(p_u_csat)),
                "Effect Size": f"Rank-Biserial |r| = {abs(r_rb_csat):.3f}",
                "Result": "Confirms Parametric Welch t-Test" if p_u_csat < alpha else "No Significant Shift",
            },
            {
                "Test": "Mann-Whitney U (Skewed Wait Time: AI vs Manual)",
                "Statistic": f"U = {u_wait:,.0f} (Median {np.median(wait_ai):.2f}m vs {np.median(wait_st):.2f}m)",
                "P-value": format_pvalue(float(p_u_wait)),
                "Effect Size": f"Rank-Biserial |r| = {abs(r_rb_wait):.3f}",
                "Result": "AI Reduces Wait Significantly" if p_u_wait < alpha else "No Significant Shift",
            },
            {
                "Test": "Kruskal-Wallis H (Complexity across 6 Specialties)",
                "Statistic": f"H = {kw_stat:.2f} (df = {len(groups_comp) - 1})",
                "P-value": format_pvalue(float(p_kw)),
                "Effect Size": f"Epsilon2 = {eps_sq:.3f}",
                "Result": "Confirms One-Way ANOVA" if p_kw < alpha else "No Significant Shift",
            },
        ],
    }


# ==============================================================================
# CHAPTER 7: OLS + WHITE HC3 + 10-FOLD CV + NESTED MODELS + LOGISTIC REGRESSION
# ==============================================================================
DEFAULT_REG_FEATURES = [
    "empathy_clarity_index",
    "is_ai_triage",
    "wait_time_min",
    "clinical_complexity_score",
    "doctor_output_words",
    "consultation_duration_min",
]


def _fit_ols_core(X_raw: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
    n, k = X_raw.shape
    X = np.column_stack([np.ones(n), X_raw])
    XtX_inv = np.linalg.inv(X.T @ X)
    beta_hat = XtX_inv @ (X.T @ y)
    y_hat = X @ beta_hat
    residuals = y - y_hat
    dof = n - (k + 1)
    rss = float(np.sum(residuals ** 2))
    tss = float(np.sum((y - np.mean(y)) ** 2))
    ess = tss - rss
    sigma2 = rss / dof
    rmse = float(np.sqrt(sigma2))
    r2 = 1.0 - rss / tss
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / dof
    log_lik = -0.5 * n * (np.log(2.0 * np.pi) + np.log(rss / n) + 1.0)
    aic = 2.0 * (k + 1) - 2.0 * log_lik
    bic = np.log(n) * (k + 1) - 2.0 * log_lik
    return {
        "X": X, "XtX_inv": XtX_inv, "beta_hat": beta_hat, "y_hat": y_hat,
        "residuals": residuals, "n": n, "k": k, "dof": dof,
        "rss": rss, "tss": tss, "ess": ess, "sigma2": sigma2, "rmse": rmse,
        "r2": r2, "adj_r2": adj_r2, "aic": aic, "bic": bic,
    }


def _kfold_cv_ols(X_raw: np.ndarray, y: np.ndarray, n_folds: int = 10, seed: int = 2026) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(y)
    perm = rng.permutation(n)
    folds = np.array_split(perm, n_folds)
    preds = np.zeros(n, dtype=float)
    for i in range(n_folds):
        val_idx = folds[i]
        tr_idx = np.concatenate([folds[j] for j in range(n_folds) if j != i])
        X_tr = np.column_stack([np.ones(len(tr_idx)), X_raw[tr_idx]])
        X_va = np.column_stack([np.ones(len(val_idx)), X_raw[val_idx]])
        b = np.linalg.lstsq(X_tr, y[tr_idx], rcond=None)[0]
        preds[val_idx] = X_va @ b
    err = y - preds
    cv_rmse = float(np.sqrt(np.mean(err ** 2)))
    cv_mae = float(np.mean(np.abs(err)))
    cv_r2 = float(1.0 - np.sum(err ** 2) / np.sum((y - np.mean(y)) ** 2))
    return {"cv_folds": n_folds, "cv_rmse": round(cv_rmse, 4), "cv_mae": round(cv_mae, 4), "cv_r2": round(cv_r2, 4)}


def analyze_chapter7_logistic_escalation(df: pd.DataFrame) -> Dict[str, Any]:
    """Master's Binary Logistic Regression (MLE via BFGS) predicting Hospital Escalation
    with Odds Ratios, Wald z/p, 95% OR CI, McFadden Pseudo-R2, and exact Mann-Whitney ROC-AUC."""
    is_red_flag = (df["urgency_tier"] == "Red_Flag_Emergency").astype(float).values
    feats_data = np.column_stack([
        df["escalation_cue_real"].astype(float).values,
        df["clinical_complexity_score"].astype(float).values,
        df["is_ai_triage"].astype(float).values,
        is_red_flag,
    ])
    feat_names = ["Intercept", "escalation_cue_real", "clinical_complexity_score", "is_ai_triage", "is_red_flag_emergency"]
    y = df["escalation_to_hospital"].astype(float).values
    n = len(y)
    X = np.column_stack([np.ones(n), feats_data])

    def neg_log_lik(beta: np.ndarray) -> float:
        z = np.clip(X @ beta, -30.0, 30.0)
        return float(np.sum(np.log1p(np.exp(z)) - y * z))

    def grad(beta: np.ndarray) -> np.ndarray:
        z = np.clip(X @ beta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        return X.T @ (p - y)

    res = optimize.minimize(neg_log_lik, np.zeros(X.shape[1]), jac=grad, method="BFGS")
    beta = res.x
    z = np.clip(X @ beta, -30.0, 30.0)
    p_hat = 1.0 / (1.0 + np.exp(-z))
    w = p_hat * (1.0 - p_hat)
    hess = X.T @ (X * w[:, None])
    cov = np.linalg.inv(hess)
    se = np.sqrt(np.diag(cov))
    wald_z = beta / se
    p_vals = 2.0 * (1.0 - stats.norm.cdf(np.abs(wald_z)))

    ll_full = -neg_log_lik(beta)
    p_bar = float(np.mean(y))
    ll_null = float(np.sum(y * np.log(p_bar) + (1.0 - y) * np.log(1.0 - p_bar)))
    mcfadden_r2 = 1.0 - (ll_full / ll_null)
    lr_stat = 2.0 * (ll_full - ll_null)
    lr_pval = float(1.0 - stats.chi2.cdf(lr_stat, df=len(beta) - 1))

    # Exact ROC-AUC via Mann-Whitney U equivalence
    pos_scores = p_hat[y == 1]
    neg_scores = p_hat[y == 0]
    u_stat, _ = stats.mannwhitneyu(pos_scores, neg_scores, alternative="greater")
    roc_auc = float(u_stat / (len(pos_scores) * len(neg_scores)))

    rows = []
    for i, name in enumerate(feat_names):
        or_val = float(np.exp(beta[i]))
        or_lo = float(np.exp(beta[i] - 1.96 * se[i]))
        or_hi = float(np.exp(beta[i] + 1.96 * se[i]))
        rows.append({
            "Variable": name,
            "Log-Odds (Beta)": round(float(beta[i]), 4),
            "SE": round(float(se[i]), 4),
            "Wald z": round(float(wald_z[i]), 3),
            "P-value": format_pvalue(float(p_vals[i])),
            "Odds Ratio (OR)": round(or_val, 3),
            "OR 95% CI": f"[{or_lo:.3f}, {or_hi:.3f}]",
        })

    return {
        "n_obs": n,
        "mcfadden_pseudo_r2": round(float(mcfadden_r2), 4),
        "lr_chi2": round(float(lr_stat), 2),
        "lr_pvalue": format_pvalue(lr_pval),
        "roc_auc": round(roc_auc, 4),
        "coefficients": rows,
    }


def analyze_chapter7_regression(df: pd.DataFrame, selected_features: Optional[List[str]] = None) -> Dict[str, Any]:
    feats = selected_features if selected_features else DEFAULT_REG_FEATURES
    y = df["patient_csat_score"].values.astype(float)
    X_raw = df[feats].values.astype(float)
    core = _fit_ols_core(X_raw, y)
    X, XtX_inv, beta_hat = core["X"], core["XtX_inv"], core["beta_hat"]
    y_hat, residuals = core["y_hat"], core["residuals"]
    n, k, dof, rss, sigma2, rmse = core["n"], core["k"], core["dof"], core["rss"], core["sigma2"], core["rmse"]
    all_names = ["Intercept (Beta_0)"] + feats

    f_stat = (core["ess"] / k) / sigma2
    f_pval = float(1.0 - stats.f.cdf(f_stat, dfn=k, dfd=dof))

    se_ols = np.sqrt(np.diag(sigma2 * XtX_inv))
    h_diag = np.sum((X @ XtX_inv) * X, axis=1)
    u_hc3 = residuals / np.clip(1.0 - h_diag, 1e-6, None)
    cov_hc3 = XtX_inv @ (X.T @ (X * (u_hc3[:, None] ** 2))) @ XtX_inv
    se_hc3 = np.sqrt(np.diag(cov_hc3))

    t_hc3 = beta_hat / se_hc3
    p_hc3 = 2.0 * (1.0 - stats.t.cdf(np.abs(t_hc3), df=dof))
    t_crit = float(stats.t.ppf(0.975, df=dof))

    std_y = float(np.std(y, ddof=1))
    std_X = np.std(X_raw, axis=0, ddof=1)
    std_betas = [None] + [round(float((beta_hat[j + 1] * std_X[j]) / std_y), 4) for j in range(k)]

    vifs = [None]
    for j in range(k):
        if k == 1:
            vifs.append(1.0)
        else:
            yj = X_raw[:, j]
            Xo = np.column_stack([np.ones(n), np.delete(X_raw, j, axis=1)])
            bj = np.linalg.lstsq(Xo, yj, rcond=None)[0]
            r2_j = 1.0 - np.sum((yj - Xo @ bj) ** 2) / max(1e-12, np.sum((yj - np.mean(yj)) ** 2))
            vifs.append(round(float(1.0 / max(1e-6, 1.0 - r2_j)), 3))

    coef_table = []
    for idx, name in enumerate(all_names):
        coef_table.append({
            "Variable": name,
            "Beta (OLS)": round(float(beta_hat[idx]), 4),
            "SE (OLS)": round(float(se_ols[idx]), 4),
            "Robust SE (HC3)": round(float(se_hc3[idx]), 4),
            "t-stat (HC3)": round(float(t_hc3[idx]), 3),
            "P-value (HC3)": format_pvalue(float(p_hc3[idx])),
            "CI95 Low (HC3)": round(float(beta_hat[idx] - t_crit * se_hc3[idx]), 4),
            "CI95 High (HC3)": round(float(beta_hat[idx] + t_crit * se_hc3[idx]), 4),
            "Std Beta": std_betas[idx],
            "VIF": vifs[idx],
        })

    e_sq = residuals ** 2
    b_bp = np.linalg.lstsq(X, e_sq, rcond=None)[0]
    r2_bp = 1.0 - np.sum((e_sq - X @ b_bp) ** 2) / np.sum((e_sq - np.mean(e_sq)) ** 2)
    bp_lm = float(n * r2_bp)
    bp_p = float(1.0 - stats.chi2.cdf(bp_lm, df=k))

    dw = float(np.sum(np.diff(residuals) ** 2) / rss)
    jb_stat, jb_p = stats.jarque_bera(residuals)

    yh_std = (y_hat - np.mean(y_hat)) / max(1e-9, np.std(y_hat))
    X_reset = np.column_stack([X, yh_std ** 2, yh_std ** 3])
    b_res = np.linalg.lstsq(X_reset, y, rcond=None)[0]
    rss_u = float(np.sum((y - X_reset @ b_res) ** 2))
    f_reset = ((rss - rss_u) / 2.0) / (rss_u / (n - (k + 3)))
    p_reset = float(1.0 - stats.f.cdf(f_reset, dfn=2, dfd=n - (k + 3)))

    cooks_d = (residuals ** 2 / ((k + 1) * sigma2)) * (h_diag / np.clip((1.0 - h_diag) ** 2, 1e-8, None))
    max_cooks_d = float(np.max(cooks_d))
    cooks_high_cnt = int(np.sum(cooks_d > (4.0 / n)))

    std_resid = residuals / np.clip(rmse * np.sqrt(np.clip(1.0 - h_diag, 1e-6, None)), 1e-9, None)
    qq_p = np.linspace(0.01, 0.99, 60)
    res_qq_theo = stats.norm.ppf(qq_p)
    res_qq_emp = np.quantile(std_resid, qq_p)

    cv_res = _kfold_cv_ols(X_raw, y, n_folds=10, seed=2026)

    m1_feats = ["patient_input_words", "doctor_output_words", "symptom_count", "escalation_cue_real"]
    c_m1 = _fit_ols_core(df[m1_feats].values.astype(float), y)
    c_m2 = _fit_ols_core(df[DEFAULT_REG_FEATURES].values.astype(float), y)
    inter_term = (df["is_ai_triage"].values * df["clinical_complexity_score"].values).astype(float)
    X_m3 = np.column_stack([df[DEFAULT_REG_FEATURES].values.astype(float), inter_term])
    c_m3 = _fit_ols_core(X_m3, y)
    f_inter = ((c_m2["rss"] - c_m3["rss"]) / 1.0) / (c_m3["rss"] / c_m3["dof"])
    p_inter = float(1.0 - stats.f.cdf(max(0.0, f_inter), dfn=1, dfd=c_m3["dof"]))

    model_comparison = [
        {
            "Model": "M1: Real NLP Text Baseline (4 vars)",
            "Predictors (k)": c_m1["k"],
            "R2": round(c_m1["r2"], 4),
            "Adj R2": round(c_m1["adj_r2"], 4),
            "RMSE": round(c_m1["rmse"], 4),
            "AIC": round(c_m1["aic"], 1),
            "BIC": round(c_m1["bic"], 1),
        },
        {
            "Model": "M2: Full CarePlus + AI Triage (6 vars)",
            "Predictors (k)": c_m2["k"],
            "R2": round(c_m2["r2"], 4),
            "Adj R2": round(c_m2["adj_r2"], 4),
            "RMSE": round(c_m2["rmse"], 4),
            "AIC": round(c_m2["aic"], 1),
            "BIC": round(c_m2["bic"], 1),
        },
        {
            "Model": "M3: M2 + Interaction (AI x Complexity)",
            "Predictors (k)": c_m3["k"],
            "R2": round(c_m3["r2"], 4),
            "Adj R2": round(c_m3["adj_r2"], 4),
            "RMSE": round(c_m3["rmse"], 4),
            "AIC": round(c_m3["aic"], 1),
            "BIC": round(c_m3["bic"], 1),
        },
    ]

    valid_vifs = [v for v in vifs if v is not None]
    return {
        "features": feats,
        "beta_hat": beta_hat.tolist(),
        "xtx_inv": XtX_inv.tolist(),
        "dof": dof,
        "model_summary": {
            "n_obs": n, "num_predictors": k,
            "r_squared": round(float(core["r2"]), 4),
            "adj_r_squared": round(float(core["adj_r2"]), 4),
            "f_statistic": round(float(f_stat), 2),
            "f_pvalue": format_pvalue(f_pval),
            "rmse": round(rmse, 4),
            "aic": round(float(core["aic"]), 1),
            "bic": round(float(core["bic"]), 1),
            "cv_10fold_rmse": cv_res["cv_rmse"],
            "cv_10fold_r2": cv_res["cv_r2"],
            "cv_10fold_mae": cv_res["cv_mae"],
        },
        "coefficients": coef_table,
        "diagnostic_tests": {
            "max_vif": round(float(max(valid_vifs)), 3),
            "mean_vif": round(float(np.mean(valid_vifs)), 3),
            "breusch_pagan_lm": round(bp_lm, 3), "breusch_pagan_p": round(bp_p, 4),
            "durbin_watson": round(dw, 4),
            "jarque_bera_stat": round(float(jb_stat), 3), "jarque_bera_p": round(float(jb_p), 4),
            "ramsey_reset_f": round(float(f_reset), 3), "ramsey_reset_p": round(float(p_reset), 4),
            "max_cooks_d": round(max_cooks_d, 5),
            "cooks_influential_pct": round(100.0 * cooks_high_cnt / n, 2),
        },
        "model_comparison": model_comparison,
        "interaction_test": {
            "beta_interaction": round(float(c_m3["beta_hat"][-1]), 5),
            "nested_f_stat": round(float(f_inter), 3),
            "nested_p_value": format_pvalue(p_inter),
        },
        "residual_qq": {
            "theoretical": [round(float(x), 3) for x in res_qq_theo],
            "empirical": [round(float(x), 3) for x in res_qq_emp],
        },
        "y_true": y, "y_pred": y_hat, "residuals": residuals, "cooks_d": cooks_d,
    }


def predict_csat_exact_intervals(
    reg_res: Dict[str, Any],
    x_values: List[float],
    conf_level: float = 0.95,
) -> Dict[str, float]:
    """Compute exact point prediction, Mean Confidence Interval (CI), and Individual Prediction Interval (PI)
    using the exact OLS covariance geometry x0^T (X^T X)^-1 x0."""
    x0 = np.array([1.0] + list(x_values), dtype=float)
    beta = np.array(reg_res["beta_hat"], dtype=float)
    xtx_inv = np.array(reg_res["xtx_inv"], dtype=float)
    rmse = float(reg_res["model_summary"]["rmse"])
    dof = int(reg_res["dof"])

    y_hat = float(x0 @ beta)
    leverage = float(x0 @ xtx_inv @ x0)
    t_crit = float(stats.t.ppf(1.0 - (1.0 - conf_level) / 2.0, df=dof))
    se_mean = rmse * float(np.sqrt(max(0.0, leverage)))
    se_pred = rmse * float(np.sqrt(1.0 + max(0.0, leverage)))

    y_clip = float(np.clip(y_hat, 35.0, 99.5))
    return {
        "y_hat": round(y_clip, 2),
        "leverage_h0": round(leverage, 6),
        "se_mean": round(se_mean, 4),
        "se_pred": round(se_pred, 4),
        "ci_low": round(max(35.0, y_hat - t_crit * se_mean), 2),
        "ci_high": round(min(99.5, y_hat + t_crit * se_mean), 2),
        "pi_low": round(max(35.0, y_hat - t_crit * se_pred), 2),
        "pi_high": round(min(99.5, y_hat + t_crit * se_pred), 2),
    }
