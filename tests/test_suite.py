#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Automated Unit Test Suite for CarePlus Telehealth & ChatDoctor Final Studio (Master's Capstone v4.0).
Verifies real Kaggle dataset integrity, all 7 chapters' Master's-level statistics,
bilingual clinical simulator, batch CSV scoring, M/M/c Erlang-C Queueing,
Financial Monte Carlo + Tornado, Power Analysis, ROC Cost Threshold Optimizer,
OLS Waterfall Explainable AI, zero emojis, zero deprecated Streamlit APIs, and zero leaked paths.
"""
import re
import sys
import unittest
from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.analytics import (
    DEFAULT_REG_FEATURES,
    load_analytical_dataset,
    load_icliniq_comparison,
    load_real_dialogue_samples,
    analyze_chapter2_eda,
    analyze_chapter3_probability,
    analyze_chapter4_decision_analysis,
    analyze_chapter5_sampling,
    analyze_chapter6_inference,
    analyze_chapter7_regression,
    analyze_chapter7_logistic_escalation,
    predict_csat_exact_intervals,
)
from src.clinical_simulator import (
    PRESET_CLINICAL_CASES,
    analyze_custom_clinical_case,
    score_batch_clinical_dataframe,
)
from src.advanced_interactive import (
    analyze_mmc_queue,
    run_financial_monte_carlo,
    compute_power_analysis,
    analyze_roc_threshold_optimization,
    compute_csat_waterfall,
)


class TestRealChatDoctorData(unittest.TestCase):
    def test_real_dataset_shape_and_corpora(self):
        df = load_analytical_dataset()
        self.assertEqual(len(df), 5000)
        self.assertSetEqual(set(df["source_corpus"].unique()), {"HealthCareMagic_100k", "iCliniq_10k"})
        self.assertEqual(df["specialty"].nunique(), 6)

    def test_icliniq_3way_real(self):
        icq = load_icliniq_comparison()
        self.assertEqual(len(icq), 3)
        self.assertTrue((icq["n_dialogues"] == 7321).all())

    def test_real_dialogue_samples(self):
        samples = load_real_dialogue_samples()
        self.assertGreaterEqual(len(samples), 20)


class TestSevenChaptersAndAdvancedEngines(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_analytical_dataset()
        cls.samples = load_real_dialogue_samples()
        cls.prob = analyze_chapter3_probability(cls.df)
        cls.reg = analyze_chapter7_regression(cls.df, DEFAULT_REG_FEATURES)
        cls.logit = analyze_chapter7_logistic_escalation(cls.df)

    def test_ch2_eda_robust_and_spearman(self):
        eda = analyze_chapter2_eda(self.df)
        self.assertEqual(len(eda["descriptive_stats"]), 9)
        self.assertIn("trimmed_mean_5pct", eda["descriptive_stats"][0])
        self.assertEqual(eda["corr_matrix_spearman"].shape, (9, 9))

    def test_ch3_bayes_matrix_and_mmc_queue(self):
        bt = self.prob["bayes_theorem"]
        self.assertEqual(bt["tp"] + bt["fp"] + bt["fn"] + bt["tn"], 5000)
        self.assertGreater(bt["lr_positive"], 1.5)
        q = analyze_mmc_queue(lam_hr=14.24, ai_service_min=12.4, manual_service_min=15.4, servers_c=5)
        self.assertLessEqual(q["optimal_c_ai"], q["optimal_c_manual"])
        self.assertLess(q["ai_current"]["wq_min"], q["manual_current"]["wq_min"])

    def test_ch4_decision_evsi_and_monte_carlo_tornado(self):
        dec = analyze_chapter4_decision_analysis()
        self.assertGreater(dec["evpi_kUSD"], 0.0)
        self.assertGreater(dec["preposterior_evsi"]["evsi_kUSD"], 0.0)
        self.assertIsNotNone(dec["breakeven_R_kUSD"])
        mc = run_financial_monte_carlo(n_sim=2000)
        self.assertEqual(len(mc["tornado"]), 5)
        self.assertGreater(mc["mean_npv_k"], mc["var_5_k"])

    def test_ch5_sampling_fpc_neyman_icc_deff(self):
        samp = analyze_chapter5_sampling(self.df, n_target=250, n_sim=400)
        self.assertEqual(len(samp["sampling_methods_comparison"]), 4)
        self.assertLess(samp["fpc_srs"], 1.0)
        self.assertGreaterEqual(samp["cluster_deff"], 1.0)

    def test_ch6_inference_and_power_analysis(self):
        inf = analyze_chapter6_inference(self.df)
        self.assertEqual(len(inf["hypothesis_tests"]), 5)
        self.assertEqual(len(inf["nonparametric_robustness"]), 3)
        pw = compute_power_analysis(alpha=0.05, target_power=0.80, mde_csat=2.0, pooled_sd=9.36)
        self.assertGreater(pw["n_per_arm"], 200)
        self.assertEqual(pw["total_n"], 2 * pw["n_per_arm"])

    def test_ch7_ols_hc3_logit_and_roc_optimizer(self):
        self.assertGreater(self.reg["model_summary"]["r_squared"], 0.80)
        self.assertGreater(self.reg["model_summary"]["cv_10fold_r2"], 0.80)
        self.assertGreater(self.logit["roc_auc"], 0.70)
        roc = analyze_roc_threshold_optimization(self.df, self.logit, fn_cost_usd=450.0, fp_cost_usd=45.0, threshold=0.35)
        self.assertLessEqual(roc["optimal_cost"]["cost_per_1k_usd"], roc["current"]["cost_per_1k_usd"] + 1e-6)
        pred = predict_csat_exact_intervals(self.reg, [7.5, 1, 6.0, 45.0, 120, 14.0])
        self.assertLess(pred["pi_low"], pred["ci_low"])

    def test_ch8_bilingual_simulator_waterfall_and_batch(self):
        res_vi = analyze_custom_clinical_case(
            PRESET_CLINICAL_CASES[0]["text"], 58, 8.0, 120, self.prob, self.reg, self.logit, self.samples
        )
        self.assertEqual(res_vi["predicted_specialty"], "Cardiology")
        self.assertEqual(res_vi["urgency_tier"], "Red_Flag_Emergency")
        wf = compute_csat_waterfall(
            self.reg, [8.0, 1.0, 6.0, res_vi["clinical_complexity_score"], 120.0, 12.0],
            ["Empathy", "AI Triage", "Wait", "Complexity", "Doctor Words", "Duration"],
        )
        self.assertEqual(len(wf), 8)
        batch_in = pd.DataFrame([
            {"case_id": "T-01", "patient_age": 55, "patient_text": PRESET_CLINICAL_CASES[0]["text"]},
            {"case_id": "T-02", "patient_age": 30, "patient_text": PRESET_CLINICAL_CASES[2]["text"]},
        ])
        scored = score_batch_clinical_dataframe(batch_in, self.prob, self.reg, self.logit, self.samples)
        self.assertEqual(len(scored), 2)


class TestUIAndCodeQuality(unittest.TestCase):
    def test_strictly_zero_emojis(self):
        emoji_pattern = re.compile("[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0000FE0F]+", flags=re.UNICODE)
        for p in ROOT_DIR.rglob("*"):
            if p.is_file() and p.suffix in {".py", ".md", ".csv"} and "__pycache__" not in str(p):
                matches = emoji_pattern.findall(p.read_text(encoding="utf-8"))
                self.assertEqual(matches, [], f"Forbidden emoji {matches} in {p.relative_to(ROOT_DIR)}")

    def test_zero_deprecated_streamlit_apis_and_no_leaked_paths(self):
        app_txt = (ROOT_DIR / "app.py").read_text(encoding="utf-8")
        self.assertNotIn("use_container_width=", app_txt)
        self.assertNotIn("updatemenus=", app_txt)
        self.assertIn("_render_html_frame", app_txt)
        self.assertIn("dblclick", app_txt)
        self.assertIn("MSHV: 261805701", app_txt)
        self.assertNotIn("MSSV:", app_txt)
        self.assertIn("analyze_mmc_queue", app_txt)
        self.assertIn("run_financial_monte_carlo", app_txt)
        self.assertIn("compute_power_analysis", app_txt)
        self.assertIn("analyze_roc_threshold_optimization", app_txt)
        self.assertIn("compute_csat_waterfall", app_txt)

        etl_txt = (ROOT_DIR / "src" / "etl_chatdoctor.py").read_text(encoding="utf-8")
        self.assertNotIn("/working_dir/", etl_txt)


if __name__ == "__main__":
    unittest.main()
