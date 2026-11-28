#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Interactive Bilingual (Vietnamese + English) Clinical Triage & Econometric Live Simulator
for CarePlus Telehealth & ChatDoctor Master's Studio (v3.0).
Connects free-text patient symptom input directly to:
  1. Bilingual Specialty Classification & Red-Flag / Moderate / Routine Urgency Triage
  2. Chapter 3 Bayesian Posterior Escalation Risk & Exponential SLA Breach Probability
  3. Chapter 7 Binary Logistic Regression (MLE) Hospital Escalation Risk (AI vs Manual)
  4. Chapter 7 OLS + White HC3 Exact CSAT Forecast (95% CI & 95% PI) (AI vs Manual)
  5. Real Kaggle ChatDoctor Case Retrieval (Top-2 Similar Physician Consultations)
  6. Batch CSV Triage Scoring Engine
"""
from typing import Dict, List, Any, Tuple
import numpy as np
import pandas as pd
from scipy import stats

from src.analytics import (
    DEFAULT_REG_FEATURES,
    predict_csat_exact_intervals,
)

# Bilingual (EN + VI) Clinical Specialty Lexicon
BILINGUAL_SPECIALTY_LEXICON: Dict[str, List[str]] = {
    "Cardiology": [
        "chest pain", "heart", "palpitation", "blood pressure", "hypertension", "ecg", "ekg",
        "cardiac", "angina", "cholesterol", "arrhythmia", "tachycardia", "coronary", "pulse",
        "đau ngực", "đau thắt ngực", "tức ngực", "tim đập nhanh", "hồi hộp", "đánh trống ngực",
        "huyết áp", "tăng huyết áp", "mạch vành", "suy tim", "nhồi máu", "nhịp tim", "mỡ máu",
    ],
    "Respiratory": [
        "cough", "asthma", "shortness of breath", "breathing", "lung", "pneumonia", "sputum",
        "wheezing", "bronchitis", "throat", "sinus", "cold", "flu", "respiratory", "chest congestion",
        "ho kéo dài", "ho có đờm", "ho ra máu", "khó thở", "hụt hơi", "hen", "suyễn", "viêm phổi",
        "phế quản", "đau họng", "viêm xoang", "sổ mũi", "cảm cúm", "khò khè", "đờm", "phổi",
    ],
    "Gastroenterology": [
        "stomach", "abdomen", "abdominal", "nausea", "vomit", "diarrhea", "constipation", "acid",
        "reflux", "gerd", "ulcer", "liver", "gallbladder", "bowel", "gastric", "indigestion", "bloating",
        "đau bụng", "dạ dày", "thượng vị", "buồn nôn", "nôn", "tiêu chảy", "táo bón", "ợ chua",
        "trào ngược", "đầy hơi", "chướng bụng", "khó tiêu", "gan", "mật", "đại tràng", "đi ngoài",
    ],
    "Neurology": [
        "headache", "migraine", "dizzy", "dizziness", "vertigo", "seizure", "numbness", "tingling",
        "nerve", "stroke", "memory", "tremor", "neurolog", "brain", "fainting", "vision",
        "đau đầu", "đau nửa đầu", "chóng mặt", "tiền đình", "hoa mắt", "tê bì", "tê tay", "tê chân",
        "co giật", "động kinh", "đột quỵ", "mất ngủ", "ngất", "mờ mắt", "yếu liệt", "nói ngọng",
    ],
    "OBGYN & Urology": [
        "pregnant", "pregnancy", "period", "menstrual", "ovary", "uterus", "vaginal", "pelvic",
        "urine", "urinary", "kidney", "bladder", "prostate", "testicle", "testes", "uti", "flank",
        "mang thai", "thai kỳ", "kinh nguyệt", "trễ kinh", "buồng trứng", "tử cung", "phụ khoa",
        "tiểu buốt", "tiểu rắt", "tiểu đêm", "tiểu ra máu", "sỏi thận", "thận", "bàng quang", "tiết niệu",
    ],
    "Internal Medicine": [
        "diabetes", "thyroid", "fever", "fatigue", "weight", "blood sugar", "anemia", "joint",
        "infection", "vitamin", "rash", "allergy", "swelling", "pain", "medication", "blood test",
        "tiểu đường", "đái tháo đường", "đường huyết", "tuyến giáp", "sốt", "mệt mỏi", "sụt cân",
        "thiếu máu", "đau khớp", "viêm khớp", "dị ứng", "phát ban", "sưng", "khát nước", "xét nghiệm máu",
    ],
}

BILINGUAL_SYMPTOMS: List[Tuple[str, str]] = [
    ("chest pain", "Đau ngực"), ("đau ngực", "Đau ngực"), ("đau thắt ngực", "Đau thắt ngực"), ("tức ngực", "Tức ngực"),
    ("shortness of breath", "Khó thở"), ("khó thở", "Khó thở"), ("hụt hơi", "Hụt hơi"),
    ("palpitation", "Đánh trống ngực"), ("tim đập nhanh", "Tim đập nhanh"), ("hồi hộp", "Hồi hộp"),
    ("cough", "Ho"), ("ho kéo dài", "Ho kéo dài"), ("ho ra máu", "Ho ra máu"), ("đờm", "Có đờm"),
    ("fever", "Sốt"), ("sốt", "Sốt"), ("sốt cao", "Sốt cao"),
    ("headache", "Đau đầu"), ("đau đầu", "Đau đầu"), ("đau nửa đầu", "Đau nửa đầu"),
    ("dizzy", "Chóng mặt"), ("vertigo", "Chóng mặt tiền đình"), ("chóng mặt", "Chóng mặt"), ("hoa mắt", "Hoa mắt"),
    ("numbness", "Tê bì"), ("tê bì", "Tê bì"), ("tê tay", "Tê tay/chân"), ("yếu liệt", "Yếu liệt chi"), ("nói ngọng", "Nói ngọng"),
    ("fainting", "Ngất"), ("ngất", "Ngất"),
    ("nausea", "Buồn nôn"), ("buồn nôn", "Buồn nôn"), ("vomit", "Nôn ói"), ("nôn", "Nôn ói"),
    ("abdominal", "Đau bụng"), ("stomach", "Đau dạ dày"), ("đau bụng", "Đau bụng"), ("ợ chua", "Ợ chua / Trào ngược"),
    ("diarrhea", "Tiêu chảy"), ("tiêu chảy", "Tiêu chảy"), ("constipation", "Táo bón"), ("táo bón", "Táo bón"),
    ("fatigue", "Mệt mỏi"), ("mệt mỏi", "Mệt mỏi"), ("sweating", "Vã mồ hôi"), ("vã mồ hôi", "Vã mồ hôi"),
    ("rash", "Phát ban"), ("phát ban", "Phát ban"), ("swelling", "Sưng phù"), ("sưng", "Sưng phù"),
    ("bleeding", "Chảy máu"), ("chảy máu", "Chảy máu"), ("tiểu buốt", "Tiểu buốt"), ("tiểu đêm", "Tiểu đêm"),
    ("insomnia", "Mất ngủ"), ("mất ngủ", "Mất ngủ"), ("khát nước", "Khát nước nhiều"),
]

BILINGUAL_RED_FLAGS = [
    "chest pain", "can't breathe", "cannot breathe", "shortness of breath", "severe pain",
    "fainting", "coughing blood", "vomiting blood", "sudden", "unconscious", "slurred",
    "crushing", "emergency", "high fever",
    "đau thắt ngực", "đau ngực", "khó thở", "ho ra máu", "nôn ra máu", "ngất", "bất tỉnh",
    "nói ngọng", "yếu liệt", "đột quỵ", "sốt cao", "co giật", "vã mồ hôi lạnh", "cấp cứu", "tiểu ra máu",
]

BILINGUAL_MODERATE_CUES = [
    "persistent", "worsening", "weeks", "months", "swollen", "infection", "dizzy", "migraine",
    "bleeding", "fever", "vomiting", "abnormal",
    "kéo dài", "nặng hơn", "nhiều tuần", "nhiều tháng", "nhiễm trùng", "chóng mặt", "đau nửa đầu",
    "sốt", "nôn", "tiểu buốt", "trào ngược", "đờm xanh", "mờ mắt", "tê bì",
]

PRESET_CLINICAL_CASES = [
    {
        "title": "Ca 1 (Tim mạch — Cảnh báo đỏ / Tiếng Việt)",
        "age": 58,
        "text": "Tôi năm nay 58 tuổi, từ tối qua bị đau thắt ngực trái lan lên vai, kèm khó thở, hồi hộp tim đập nhanh và vã mồ hôi lạnh. Tôi có tiền sử tăng huyết áp 5 năm nay.",
    },
    {
        "title": "Ca 2 (Hô hấp — Ưu tiên trung bình / Tiếng Việt)",
        "age": 42,
        "text": "Tôi bị ho kéo dài gần 3 tuần nay, có đờm xanh vào buổi sáng, sốt nhẹ về chiều và cảm thấy mệt mỏi, hơi khò khè khi nằm ngủ.",
    },
    {
        "title": "Ca 3 (Tiêu hóa — Thường quy / Tiếng Việt)",
        "age": 31,
        "text": "Khoảng 1 tuần gần đây tôi hay bị đầy hơi, ợ chua sau bữa ăn tối và đau bụng âm ỉ vùng thượng vị khi đói, không sốt và không buồn nôn.",
    },
    {
        "title": "Ca 4 (Neurology — Red Flag / English)",
        "age": 64,
        "text": "Sudden severe headache with dizziness, blurred vision, and numbness on my right arm since this morning. I also felt close to fainting twice.",
    },
]

CLINICAL_GUIDANCE_VI = {
    "Red_Flag_Emergency": "CẢNH BÁO ĐỎ: Khuyến nghị chuyển tuyến cấp cứu (ER) hoặc kết nối bác sĩ chuyên khoa khẩn cấp ngay lập tức; không trì hoãn điều trị từ xa đơn thuần.",
    "Moderate_Urgent": "ƯU TIÊN TRUNG BÌNH: Cần bác sĩ chuyên khoa tư vấn trực tuyến sớm trong ca trực và chỉ định cận lâm sàng (xét nghiệm, chẩn đoán hình ảnh) để xác định nguyên nhân.",
    "Routine": "THƯỜNG QUY: Phù hợp giải quyết hoàn toàn qua nền tảng CarePlus Telehealth kèm hướng dẫn tự theo dõi và lịch tái khám định kỳ.",
}


def analyze_custom_clinical_case(
    patient_text: str,
    patient_age: float,
    empathy_level: float,
    doctor_words: int,
    prob_res: Dict[str, Any],
    reg_res: Dict[str, Any],
    logit_res: Dict[str, Any],
    sample_dialogues: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Run live bilingual clinical NLP triage + Bayes + Logistic + Exact OLS CI/PI on custom patient text."""
    text = (patient_text or "").strip()
    tl = text.lower()
    word_count = max(1, len(text.split()))

    # 1. Specialty classification with softmax-like confidence scores across all 6 specialties
    raw_scores: Dict[str, float] = {}
    for sp, kws in BILINGUAL_SPECIALTY_LEXICON.items():
        hits = sum(1 for kw in kws if kw in tl)
        raw_scores[sp] = float(hits)

    # Slight baseline for Internal Medicine if no specific organ keyword hits
    if sum(raw_scores.values()) == 0:
        raw_scores["Internal Medicine"] = 1.0

    # Convert to smooth probabilities (temperature-scaled softmax on hits)
    sps = list(BILINGUAL_SPECIALTY_LEXICON.keys())
    logits_sp = np.array([raw_scores[s] * 1.35 + (0.15 if s == "Internal Medicine" else 0.0) for s in sps])
    exp_sp = np.exp(logits_sp - np.max(logits_sp))
    probs_sp = exp_sp / np.sum(exp_sp)
    specialty_probs = [
        {"specialty": s, "hits": int(raw_scores[s]), "confidence_pct": round(float(p * 100), 1)}
        for s, p in zip(sps, probs_sp)
    ]
    specialty_probs.sort(key=lambda x: x["confidence_pct"], reverse=True)
    predicted_specialty = specialty_probs[0]["specialty"]

    # 2. Extract symptoms & urgency tier
    matched_symptoms = []
    for kw, label in BILINGUAL_SYMPTOMS:
        if kw in tl and label not in matched_symptoms:
            matched_symptoms.append(label)
    symptom_count = max(1, min(10, len(matched_symptoms)))

    rf_hits = [c for c in BILINGUAL_RED_FLAGS if c in tl]
    mod_hits = [c for c in BILINGUAL_MODERATE_CUES if c in tl]
    if len(rf_hits) >= 1:
        urgency_tier = "Red_Flag_Emergency"
        is_flagged = True
    elif len(mod_hits) >= 2 or symptom_count >= 4:
        urgency_tier = "Moderate_Urgent"
        is_flagged = True
    else:
        urgency_tier = "Routine"
        is_flagged = False

    # 3. Clinical Complexity Score (matching ETL structural formula)
    urg_bonus = 22.0 if urgency_tier == "Red_Flag_Emergency" else (10.0 if urgency_tier == "Moderate_Urgent" else 0.0)
    complexity = float(np.clip(
        18.0 + 5.2 * symptom_count + 0.065 * min(280, word_count) + 0.16 * float(patient_age) + urg_bonus,
        10.0, 98.0,
    ))

    # 4. Chapter 3 Bayesian Posterior Escalation Probability
    bt = prob_res["bayes_theorem"]
    bayes_post_esc = float(bt["posterior_p_esc_given_flagged"] if is_flagged else (1.0 - bt["npv_p_no_esc_given_routine"]))

    # 5. Chapter 7 Binary Logistic Regression (MLE) Escalation Probability: AI vs Manual
    logit_coefs = {r["Variable"]: r["Log-Odds (Beta)"] for r in logit_res["coefficients"]}
    esc_cue_proxy = 1.0 if urgency_tier == "Red_Flag_Emergency" else 0.0
    is_rf_bin = 1.0 if urgency_tier == "Red_Flag_Emergency" else 0.0

    def _logit_prob(is_ai: int) -> float:
        z = (
            logit_coefs["Intercept"]
            + logit_coefs["escalation_cue_real"] * esc_cue_proxy
            + logit_coefs["clinical_complexity_score"] * complexity
            + logit_coefs["is_ai_triage"] * float(is_ai)
            + logit_coefs["is_red_flag_emergency"] * is_rf_bin
        )
        return float(1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0))))

    p_esc_ai = _logit_prob(1)
    p_esc_man = _logit_prob(0)

    # 6. Operational Forecasts (AI-Assisted vs Standard Manual) + Exact OLS 95% CI & 95% PI
    beta_ai_wait = float(prob_res["exponential_wait"]["beta_ai_min"])
    beta_man_wait = float(prob_res["exponential_wait"]["beta_manual_min"])
    sla_ai_breach = float((1.0 - stats.expon.cdf(15.0, scale=beta_ai_wait)) * 100)
    sla_man_breach = float((1.0 - stats.expon.cdf(15.0, scale=beta_man_wait)) * 100)

    dur_ai = float(np.clip(8.8 + 0.135 * complexity + 0.014 * min(300, word_count) - 3.05, 4.0, 34.0))
    dur_man = float(np.clip(8.8 + 0.135 * complexity + 0.014 * min(300, word_count), 4.0, 34.0))

    cost_ai = round(12.50 + 1.85 * dur_ai + 28.0 * p_esc_ai - 2.40, 2)
    cost_man = round(12.50 + 1.85 * dur_man + 28.0 * p_esc_man, 2)

    csat_ai = predict_csat_exact_intervals(
        reg_res, [float(empathy_level), 1.0, beta_ai_wait, complexity, float(doctor_words), dur_ai], conf_level=0.95
    )
    csat_man = predict_csat_exact_intervals(
        reg_res, [max(2.0, float(empathy_level) - 1.15), 0.0, beta_man_wait, complexity, float(doctor_words), dur_man], conf_level=0.95
    )

    # 7. Retrieve Top-2 Most Similar Real Kaggle ChatDoctor Dialogues
    scored_refs = []
    input_tokens = set(tl.split())
    for s in sample_dialogues:
        score = 3.0 if s["specialty"] == predicted_specialty else 0.0
        if s["urgency_tier"] == urgency_tier:
            score += 1.5
        ref_tokens = set(str(s.get("patient_input", "")).lower().split())
        overlap = len(input_tokens & ref_tokens)
        score += 0.25 * overlap
        scored_refs.append((score, s))
    scored_refs.sort(key=lambda x: x[0], reverse=True)
    similar_cases = [item[1] for item in scored_refs[:2]]

    return {
        "input_text": text,
        "word_count": word_count,
        "patient_age": float(patient_age),
        "predicted_specialty": predicted_specialty,
        "specialty_probs": specialty_probs,
        "matched_symptoms": matched_symptoms if matched_symptoms else ["Triệu chứng tổng quát (chưa khớp từ khóa đặc hiệu)"],
        "symptom_count": symptom_count,
        "red_flag_hits": rf_hits,
        "urgency_tier": urgency_tier,
        "guidance_vi": CLINICAL_GUIDANCE_VI[urgency_tier],
        "clinical_complexity_score": round(complexity, 2),
        "bayes_posterior_esc_pct": round(bayes_post_esc * 100, 2),
        "comparison": {
            "ai": {
                "csat_hat": csat_ai["y_hat"],
                "csat_ci95": f"[{csat_ai['ci_low']:.2f}, {csat_ai['ci_high']:.2f}]",
                "csat_pi95": f"[{csat_ai['pi_low']:.2f}, {csat_ai['pi_high']:.2f}]",
                "logit_esc_pct": round(p_esc_ai * 100, 2),
                "expected_wait_min": round(beta_ai_wait, 2),
                "sla_breach_15m_pct": round(sla_ai_breach, 2),
                "expected_duration_min": round(dur_ai, 2),
                "expected_cost_usd": cost_ai,
            },
            "manual": {
                "csat_hat": csat_man["y_hat"],
                "csat_ci95": f"[{csat_man['ci_low']:.2f}, {csat_man['ci_high']:.2f}]",
                "csat_pi95": f"[{csat_man['pi_low']:.2f}, {csat_man['pi_high']:.2f}]",
                "logit_esc_pct": round(p_esc_man * 100, 2),
                "expected_wait_min": round(beta_man_wait, 2),
                "sla_breach_15m_pct": round(sla_man_breach, 2),
                "expected_duration_min": round(dur_man, 2),
                "expected_cost_usd": cost_man,
            },
            "delta_csat": round(csat_ai["y_hat"] - csat_man["y_hat"], 2),
            "delta_esc_pct": round((p_esc_ai - p_esc_man) * 100, 2),
            "delta_cost_usd": round(cost_ai - cost_man, 2),
        },
        "similar_real_cases": similar_cases,
    }


def score_batch_clinical_dataframe(
    upload_df: pd.DataFrame,
    prob_res: Dict[str, Any],
    reg_res: Dict[str, Any],
    logit_res: Dict[str, Any],
    sample_dialogues: List[Dict[str, Any]],
) -> pd.DataFrame:
    """Batch-score a dataframe containing `patient_text` (and optional `patient_age`) through the full pipeline."""
    rows = []
    for idx, r in upload_df.iterrows():
        txt = str(r.get("patient_text", "")).strip()
        if not txt:
            continue
        age = float(r.get("patient_age", 45.0)) if pd.notna(r.get("patient_age", 45.0)) else 45.0
        res = analyze_custom_clinical_case(
            patient_text=txt,
            patient_age=age,
            empathy_level=8.0,
            doctor_words=115,
            prob_res=prob_res,
            reg_res=reg_res,
            logit_res=logit_res,
            sample_dialogues=sample_dialogues,
        )
        rows.append({
            "case_id": str(r.get("case_id", f"SIM-{idx+1:03d}")),
            "patient_age": age,
            "predicted_specialty": res["predicted_specialty"],
            "urgency_tier": res["urgency_tier"],
            "symptom_count": res["symptom_count"],
            "complexity_score": res["clinical_complexity_score"],
            "bayes_esc_pct": res["bayes_posterior_esc_pct"],
            "logit_esc_ai_pct": res["comparison"]["ai"]["logit_esc_pct"],
            "logit_esc_manual_pct": res["comparison"]["manual"]["logit_esc_pct"],
            "pred_csat_ai": res["comparison"]["ai"]["csat_hat"],
            "pred_csat_manual": res["comparison"]["manual"]["csat_hat"],
            "est_cost_ai_usd": res["comparison"]["ai"]["expected_cost_usd"],
            "est_cost_manual_usd": res["comparison"]["manual"]["expected_cost_usd"],
        })
    return pd.DataFrame(rows)
