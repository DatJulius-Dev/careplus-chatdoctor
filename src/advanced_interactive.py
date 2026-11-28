#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Advanced Master's Interactive Decision-Support Engines for CarePlus ChatDoctor Studio (v4.0):
  1. Exact Erlang-C M/M/c Queuing Theory & Physician Staffing Optimizer (Chapter 3 extension)
  2. 5,000-Run Financial Monte Carlo NPV/ROI, VaR(5%) & Tornado Sensitivity (Chapter 4 extension)
  3. Statistical Power & Minimum Sample Size Calculator (Chapter 5-6 extension)
  4. ROC Curve & Clinical Loss-Minimizing Threshold Optimizer (Chapter 3 & 7 Logistic extension)
  5. Explainable OLS CSAT Contribution Waterfall Decomposition (Module 08 extension)
"""
import math
from typing import Dict, List, Any
import numpy as np
import pandas as pd
from scipy import stats


# ==============================================================================
# 1. ERLANG-C M/M/c QUEUING THEORY & PHYSICIAN STAFFING OPTIMIZER
# ==============================================================================
def _erlang_c_metrics(lam_hr: float, mean_service_min: float, c: int, sla_min: float) -> Dict[str, float]:
    mu_hr = 60.0 / max(0.5, mean_service_min)
    a = lam_hr / mu_hr  # Offered load in Erlangs
    rho = a / max(1, c)
    if rho >= 0.995:
        return {
            "servers_c": c, "utilization_pct": round(min(99.9, rho * 100.0), 1),
            "prob_wait_pct": 100.0, "wq_min": 60.0, "w_total_min": round(60.0 + mean_service_min, 2),
            "lq_patients": 99.0, "sla_breach_pct": 100.0, "stable": False,
        }
    sum_terms = sum((a ** k) / math.factorial(k) for k in range(c))
    last_term = ((a ** c) / math.factorial(c)) * (1.0 / (1.0 - rho))
    p0 = 1.0 / (sum_terms + last_term)
    p_wait = last_term * p0
    wq_hr = p_wait / (c * mu_hr - lam_hr)
    wq_min = wq_hr * 60.0
    lq = lam_hr * wq_hr
    sla_breach = p_wait * math.exp(-(c * mu_hr - lam_hr) * (sla_min / 60.0))
    return {
        "servers_c": c,
        "utilization_pct": round(rho * 100.0, 1),
        "prob_wait_pct": round(p_wait * 100.0, 2),
        "wq_min": round(wq_min, 2),
        "w_total_min": round(wq_min + mean_service_min, 2),
        "lq_patients": round(lq, 2),
        "sla_breach_pct": round(sla_breach * 100.0, 2),
        "stable": True,
    }


def analyze_mmc_queue(
    lam_hr: float = 14.24,
    ai_service_min: float = 12.4,
    manual_service_min: float = 15.4,
    servers_c: int = 5,
    sla_wait_min: float = 15.0,
) -> Dict[str, Any]:
    ai_curr = _erlang_c_metrics(lam_hr, ai_service_min, servers_c, sla_wait_min)
    man_curr = _erlang_c_metrics(lam_hr, manual_service_min, servers_c, sla_wait_min)

    min_c_start = max(2, int(math.floor(lam_hr * min(ai_service_min, manual_service_min) / 60.0)) + 1)
    c_grid = list(range(min_c_start, min_c_start + 10))
    sweep = []
    opt_c_ai = None
    opt_c_man = None
    for c_val in c_grid:
        m_ai = _erlang_c_metrics(lam_hr, ai_service_min, c_val, sla_wait_min)
        m_man = _erlang_c_metrics(lam_hr, manual_service_min, c_val, sla_wait_min)
        if opt_c_ai is None and m_ai["stable"] and m_ai["sla_breach_pct"] <= 5.0:
            opt_c_ai = c_val
        if opt_c_man is None and m_man["stable"] and m_man["sla_breach_pct"] <= 5.0:
            opt_c_man = c_val
        sweep.append({
            "servers_c": c_val,
            "wq_ai_min": m_ai["wq_min"],
            "wq_manual_min": m_man["wq_min"],
            "sla_breach_ai_pct": m_ai["sla_breach_pct"],
            "sla_breach_manual_pct": m_man["sla_breach_pct"],
            "util_ai_pct": m_ai["utilization_pct"],
            "util_manual_pct": m_man["utilization_pct"],
        })

    return {
        "lam_hr": round(lam_hr, 2),
        "servers_c": servers_c,
        "sla_wait_min": sla_wait_min,
        "ai_current": ai_curr,
        "manual_current": man_curr,
        "optimal_c_ai": opt_c_ai or c_grid[-1],
        "optimal_c_manual": opt_c_man or c_grid[-1],
        "doctors_saved": max(0, (opt_c_man or c_grid[-1]) - (opt_c_ai or c_grid[-1])),
        "sweep_table": sweep,
    }


# ==============================================================================
# 2. FINANCIAL MONTE CARLO NPV/ROI, VaR(5%) & TORNADO SENSITIVITY
# ==============================================================================
def run_financial_monte_carlo(
    n_sim: int = 5000,
    capex_k: float = 180.0,
    annual_cases: int = 45000,
    saving_per_case: float = 7.5,
    retention_rev_k: float = 95.0,
    annual_opex_k: float = 65.0,
    discount_rate: float = 0.10,
    horizon_years: int = 3,
    seed: int = 2026,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    annuity_factor = sum(1.0 / ((1.0 + discount_rate) ** t) for t in range(1, horizon_years + 1))

    # Stochastic draws (realistic management uncertainty)
    sim_cases = rng.normal(annual_cases, annual_cases * 0.15, size=n_sim).clip(annual_cases * 0.45, None)
    sim_save = rng.triangular(saving_per_case * 0.65, saving_per_case, saving_per_case * 1.25, size=n_sim)
    sim_ret = rng.normal(retention_rev_k, retention_rev_k * 0.22, size=n_sim).clip(0.0, None)
    sim_opex = rng.normal(annual_opex_k, annual_opex_k * 0.12, size=n_sim).clip(annual_opex_k * 0.6, None)
    sim_capex = rng.triangular(capex_k * 0.90, capex_k, capex_k * 1.35, size=n_sim)

    annual_net_cf_k = (sim_cases * sim_save) / 1000.0 + sim_ret - sim_opex
    npv_k = annual_net_cf_k * annuity_factor - sim_capex

    var_5 = float(np.percentile(npv_k, 5))
    cvar_5 = float(np.mean(npv_k[npv_k <= var_5]))
    prob_loss = float(np.mean(npv_k < 0.0) * 100.0)

    def _base_npv(cases_v, save_v, ret_v, opex_v, capex_v) -> float:
        cf = (cases_v * save_v) / 1000.0 + ret_v - opex_v
        return float(cf * annuity_factor - capex_v)

    base_val = _base_npv(annual_cases, saving_per_case, retention_rev_k, annual_opex_k, capex_k)
    drivers = [
        ("Tiết kiệm Chi phí / Ca (+/-25%)", _base_npv(annual_cases, saving_per_case * 0.75, retention_rev_k, annual_opex_k, capex_k), _base_npv(annual_cases, saving_per_case * 1.25, retention_rev_k, annual_opex_k, capex_k)),
        ("Sản lượng Ca khám / Năm (+/-20%)", _base_npv(annual_cases * 0.80, saving_per_case, retention_rev_k, annual_opex_k, capex_k), _base_npv(annual_cases * 1.20, saving_per_case, retention_rev_k, annual_opex_k, capex_k)),
        ("Doanh thu Giữ chân CSAT (+/-25%)", _base_npv(annual_cases, saving_per_case, retention_rev_k * 0.75, annual_opex_k, capex_k), _base_npv(annual_cases, saving_per_case, retention_rev_k * 1.25, annual_opex_k, capex_k)),
        ("Chi phí Đầu tư CAPEX (+/-20%)", _base_npv(annual_cases, saving_per_case, retention_rev_k, annual_opex_k, capex_k * 1.20), _base_npv(annual_cases, saving_per_case, retention_rev_k, annual_opex_k, capex_k * 0.80)),
        ("Chi phí Vận hành OPEX (+/-20%)", _base_npv(annual_cases, saving_per_case, retention_rev_k, annual_opex_k * 1.20, capex_k), _base_npv(annual_cases, saving_per_case, retention_rev_k, annual_opex_k * 0.80, capex_k)),
    ]
    tornado = []
    for name, lo, hi in drivers:
        tornado.append({
            "Driver": name,
            "Low_NPV_k": round(lo, 2),
            "High_NPV_k": round(hi, 2),
            "Swing_k": round(abs(hi - lo), 2),
        })
    tornado.sort(key=lambda x: x["Swing_k"], reverse=True)

    return {
        "n_sim": n_sim,
        "base_npv_k": round(base_val, 2),
        "mean_npv_k": round(float(np.mean(npv_k)), 2),
        "median_npv_k": round(float(np.median(npv_k)), 2),
        "std_npv_k": round(float(np.std(npv_k, ddof=1)), 2),
        "var_5_k": round(var_5, 2),
        "cvar_5_k": round(cvar_5, 2),
        "prob_loss_pct": round(prob_loss, 2),
        "npv_samples": npv_k.tolist(),
        "tornado": tornado,
    }


# ==============================================================================
# 3. STATISTICAL POWER & MINIMUM SAMPLE SIZE CALCULATOR (A/B TESTING)
# ==============================================================================
def compute_power_analysis(
    alpha: float = 0.05,
    target_power: float = 0.80,
    mde_csat: float = 2.0,
    pooled_sd: float = 9.36,
) -> Dict[str, Any]:
    d = max(0.05, mde_csat / max(0.1, pooled_sd))
    z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z_beta = float(stats.norm.ppf(target_power))
    n_per_arm = int(math.ceil(2.0 * ((z_alpha + z_beta) / d) ** 2))
    total_n = 2 * n_per_arm

    max_n = max(500, int(n_per_arm * 1.8))
    n_grid = np.unique(np.linspace(20, max_n, 45).astype(int))
    curve_rows = []
    for n_val in n_grid:
        p_main = float(1.0 - stats.norm.cdf(z_alpha - d * math.sqrt(n_val / 2.0)))
        p_tight = float(1.0 - stats.norm.cdf(z_alpha - (d * 0.7) * math.sqrt(n_val / 2.0)))
        p_wide = float(1.0 - stats.norm.cdf(z_alpha - (d * 1.35) * math.sqrt(n_val / 2.0)))
        curve_rows.append({
            "n_per_arm": int(n_val),
            "power_target_mde": round(p_main, 4),
            "power_smaller_mde": round(p_tight, 4),
            "power_larger_mde": round(p_wide, 4),
        })

    return {
        "alpha": alpha,
        "target_power": target_power,
        "mde_csat": mde_csat,
        "pooled_sd": pooled_sd,
        "cohens_d": round(d, 4),
        "n_per_arm": n_per_arm,
        "total_n": total_n,
        "power_curve": curve_rows,
    }


# ==============================================================================
# 4. ROC CURVE & CLINICAL COST-OPTIMAL THRESHOLD OPTIMIZER (LOGISTIC REGRESSION)
# ==============================================================================
def analyze_roc_threshold_optimization(
    df: pd.DataFrame,
    logit_res: Dict[str, Any],
    fn_cost_usd: float = 450.0,
    fp_cost_usd: float = 45.0,
    threshold: float = 0.35,
) -> Dict[str, Any]:
    coefs = {r["Variable"]: r["Log-Odds (Beta)"] for r in logit_res["coefficients"]}
    is_rf = (df["urgency_tier"] == "Red_Flag_Emergency").astype(float).values
    z = (
        coefs["Intercept"]
        + coefs["escalation_cue_real"] * df["escalation_cue_real"].astype(float).values
        + coefs["clinical_complexity_score"] * df["clinical_complexity_score"].astype(float).values
        + coefs["is_ai_triage"] * df["is_ai_triage"].astype(float).values
        + coefs["is_red_flag_emergency"] * is_rf
    )
    p_hat = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
    y = df["escalation_to_hospital"].astype(int).values
    n = len(y)
    pos_total = max(1, int(np.sum(y == 1)))
    neg_total = max(1, int(np.sum(y == 0)))

    def _eval_tau(tau: float) -> Dict[str, Any]:
        pred = (p_hat >= tau).astype(int)
        tp = int(np.sum((pred == 1) & (y == 1)))
        fp = int(np.sum((pred == 1) & (y == 0)))
        fn = int(np.sum((pred == 0) & (y == 1)))
        tn = int(np.sum((pred == 0) & (y == 0)))
        tpr = tp / pos_total
        fpr = fp / neg_total
        prec = tp / max(1, tp + fp)
        cost_per_1k = (fn * fn_cost_usd + fp * fp_cost_usd) * (1000.0 / n)
        return {
            "threshold": round(tau, 3),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "sensitivity": round(tpr, 4),
            "specificity": round(1.0 - fpr, 4),
            "fpr": round(fpr, 4),
            "precision": round(prec, 4),
            "youden_j": round(tpr - fpr, 4),
            "cost_per_1k_usd": round(cost_per_1k, 2),
        }

    tau_grid = np.linspace(0.05, 0.90, 44)
    sweep = [_eval_tau(float(t)) for t in tau_grid]
    opt_cost_row = min(sweep, key=lambda r: r["cost_per_1k_usd"])
    opt_youden_row = max(sweep, key=lambda r: r["youden_j"])
    curr_row = _eval_tau(float(threshold))

    return {
        "roc_auc": logit_res["roc_auc"],
        "fn_cost_usd": fn_cost_usd,
        "fp_cost_usd": fp_cost_usd,
        "current": curr_row,
        "optimal_cost": opt_cost_row,
        "optimal_youden": opt_youden_row,
        "sweep": sweep,
    }


# ==============================================================================
# 5. EXPLAINABLE OLS CSAT CONTRIBUTION WATERFALL DECOMPOSITION
# ==============================================================================
def compute_csat_waterfall(
    reg_res: Dict[str, Any],
    x_values: List[float],
    labels: List[str],
) -> List[Dict[str, Any]]:
    betas = reg_res["beta_hat"]
    rows = [{"Factor": "Baseline (Intercept)", "Contribution": round(float(betas[0]), 2), "Measure": "absolute"}]
    running = float(betas[0])
    for lbl, b_val, x_val in zip(labels, betas[1:], x_values):
        contrib = float(b_val * x_val)
        running += contrib
        rows.append({"Factor": lbl, "Contribution": round(contrib, 2), "Measure": "relative"})
    rows.append({"Factor": "Predicted CSAT", "Contribution": round(float(np.clip(running, 35.0, 99.5)), 2), "Measure": "total"})
    return rows
