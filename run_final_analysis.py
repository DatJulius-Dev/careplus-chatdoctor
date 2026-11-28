#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CLI Runner for CarePlus Telehealth & ChatDoctor Final Data Analysis Project (Master's Final Defense Edition v2.1).
Executes all 7 Chapters on real extracted Kaggle ChatDoctor data (N=5,000),
exports CSV/JSON tables (with clean relative paths) and 5 publication-grade 300 DPI PNG + Vector PDF figures.
"""
import json
from pathlib import Path
import pandas as pd

from src.analytics import (
    load_analytical_dataset,
    load_icliniq_comparison,
    analyze_chapter2_eda,
    analyze_chapter3_probability,
    analyze_chapter4_decision_analysis,
    analyze_chapter5_sampling,
    analyze_chapter6_inference,
    analyze_chapter7_regression,
    analyze_chapter7_logistic_escalation,
)
from src.plotting import generate_all_final_figures


def main():
    root = Path(__file__).resolve().parent
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_analytical_dataset()
    icq_df = load_icliniq_comparison()
    eda = analyze_chapter2_eda(df)
    prob = analyze_chapter3_probability(df)
    dec = analyze_chapter4_decision_analysis()
    samp = analyze_chapter5_sampling(df)
    inf = analyze_chapter6_inference(df)
    reg = analyze_chapter7_regression(df)
    logit = analyze_chapter7_logistic_escalation(df)

    figs = generate_all_final_figures(out_dir, df, prob, dec, samp, reg)

    pd.DataFrame(eda["descriptive_stats"]).to_csv(out_dir / "ch2_descriptive_stats.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(dec["decision_table"]).to_csv(out_dir / "ch4_decision_matrix.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(samp["sampling_methods_comparison"]).to_csv(out_dir / "ch5_sampling_comparison.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(inf["hypothesis_tests"]).to_csv(out_dir / "ch6_hypothesis_tests.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(inf["nonparametric_robustness"]).to_csv(out_dir / "ch6_nonparametric_tests.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(reg["coefficients"]).to_csv(out_dir / "ch7_ols_hc3_coefficients.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(reg["model_comparison"]).to_csv(out_dir / "ch7_nested_model_comparison.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(logit["coefficients"]).to_csv(out_dir / "ch7_logistic_escalation_odds.csv", index=False, encoding="utf-8-sig")

    summary = {
        "version": "2.1.0",
        "n_records": len(df),
        "icliniq_3way_real": icq_df.to_dict(orient="records"),
        "probability": {
            "bayes_theorem": {k: v for k, v in prob["bayes_theorem"].items() if k != "posterior_curve"},
            "normal_csat": {k: v for k, v in prob["normal_csat"].items() if not k.startswith("qq_")},
            "binomial_escalation": prob["binomial_escalation"],
            "poisson_arrivals": prob["poisson_arrivals"],
            "exponential_wait": prob["exponential_wait"],
        },
        "decision": dec,
        "sampling": {k: v for k, v in samp.items() if k != "clt_distributions"},
        "inference": inf,
        "regression_summary": reg["model_summary"],
        "regression_diagnostics": reg["diagnostic_tests"],
        "model_comparison": reg["model_comparison"],
        "interaction_test": reg["interaction_test"],
        "logistic_escalation": logit,
        "figures": figs,
    }
    with open(out_dir / "final_project_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("=" * 88)
    print(f"MASTER'S FINAL DEFENSE PIPELINE v2.1 COMPLETE (REAL CHATDOCTOR N = {len(df):,})")
    print(f"  - Ch.2 Mean CSAT = {df['patient_csat_score'].mean():.2f}, Input = {df['patient_input_words'].mean():.1f}w, Output = {df['doctor_output_words'].mean():.1f}w")
    print(f"  - Ch.3 Bayes PPV = {prob['bayes_theorem']['posterior_p_esc_given_flagged']*100:.2f}% (LR+ = {prob['bayes_theorem']['lr_positive']}), Poisson GOF p = {prob['poisson_arrivals']['chi2_gof_pvalue']}")
    print(f"  - Ch.4 EVPI = ${dec['evpi_kUSD']}K, EVSI = ${dec['preposterior_evsi']['evsi_kUSD']}K, Break-Even R* = ${dec['breakeven_R_kUSD']}K")
    print(f"  - Ch.5 FPC = {samp['fpc_srs']}, ICC = {samp['cluster_icc']}, Cluster DEFF = {samp['cluster_deff']} (n_eff = {samp['cluster_n_eff']})")
    print(f"  - Ch.7 OLS R2 = {reg['model_summary']['r_squared']:.4f} (10-Fold CV R2 = {reg['model_summary']['cv_10fold_r2']:.4f}), Logit ROC-AUC = {logit['roc_auc']:.4f}")
    print(f"  - Exported 5 publication figures (300 DPI PNG + PDF) & 8 CSVs + JSON to: {out_dir}")
    print("=" * 88)


if __name__ == "__main__":
    main()
