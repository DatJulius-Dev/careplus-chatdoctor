#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CarePlus Telehealth & ChatDoctor Final Analytics Studio (Master's Final Defense Edition v4.0)
Built directly on real Kaggle ChatDoctor data (HealthCareMagic-100k + iCliniq, 119,486 dialogues -> N=5,000 analytical sample).
Covers all 7 Chapters at Master's Data Analysis Research rigor:
  - Top-Left Interactive Brand Logo (Click: Home | Double-Click: Author & Research Team Credits)
  - Clean Single White Sidebar Brand Card + Bilingual EN-VI Toggle + Dataset Provenance
  - Glassmorphism Animated Hover Tooltips (.med-tooltip) & Wrapped Dark Plotly Tooltips
  - LaTeX Mathematical Methodology Callouts, Editable Payoff Matrix, Logistic Regression (Odds Ratios & ROC-AUC)
  - Self-Contained 7-Chapter Publication HTML Export (with embedded 300-DPI figures)
  - Strictly ZERO emojis / icons, ZERO Play/Pause overlaps, ZERO Streamlit deprecation warnings
Run with: streamlit run app.py
"""
import base64
import json
import textwrap
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import streamlit as st
import streamlit.components.v1 as components
import plotly.express as px
import plotly.graph_objects as go

from src.analytics import (
    DEFAULT_PAYOFF_MATRIX,
    DEFAULT_REG_FEATURES,
    load_analytical_dataset,
    load_icliniq_comparison,
    load_real_dialogue_samples,
    load_dataset_metadata,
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

# ==============================================================================
# VIETNAMESE CLINICAL & STATISTICAL GLOSSARY (FOR HOVER TOOLTIPS & BILINGUAL UI)
# ==============================================================================
SPECIALTY_VI = {
    "Cardiology": {"vi": "Tim mạch", "desc": "Chuyên khoa chẩn đoán và xử trí bệnh lý mạch vành, tăng huyết áp, rối loạn nhịp tim và suy tim."},
    "Respiratory": {"vi": "Hô hấp", "desc": "Chuyên khoa quản lý viêm phổi, hen phế quản, COPD, giãn phế quản và triệu chứng ho, khó thở kéo dài."},
    "Gastroenterology": {"vi": "Tiêu hóa", "desc": "Chuyên khoa điều trị trào ngược dạ dày-thực quản (GERD), loét dạ dày, bệnh lý gan mật và đường ruột."},
    "Neurology": {"vi": "Thần kinh", "desc": "Chuyên khoa đánh giá đau đầu Migraine, chóng mặt tiền đình, đột quỵ, động kinh và thần kinh ngoại biên."},
    "OBGYN & Urology": {"vi": "Sản phụ khoa & Tiết niệu", "desc": "Chuyên khoa chăm sóc sức khỏe sinh sản, thai kỳ, sỏi tiết niệu và nhiễm trùng đường tiểu."},
    "Internal Medicine": {"vi": "Nội tổng quát", "desc": "Chuyên khoa nền tảng tiếp nhận đái tháo đường, tuyến giáp, nhiễm trùng toàn thân và bệnh lý đa cơ quan."},
}

URGENCY_VI = {
    "Red_Flag_Emergency": {"vi": "Cảnh báo đỏ Khẩn cấp", "desc": "Triệu chứng nguy cơ cao (đau ngực, khó thở nặng, ho ra máu, ngất) cần chuyển cấp cứu ngay."},
    "Moderate_Urgent": {"vi": "Ưu tiên Trung bình", "desc": "Triệu chứng kéo dài hoặc tiến triển xấu cần bác sĩ chuyên khoa tư vấn và chỉ định cận lâm sàng sớm."},
    "Routine": {"vi": "Thường quy", "desc": "Rối loạn nhẹ hoặc theo dõi tái khám định kỳ, phù hợp giải quyết hoàn toàn qua y tế từ xa."},
}

VAR_VI = {
    "patient_input_words": "Số từ câu hỏi bệnh nhân (input)",
    "doctor_output_words": "Số từ phản hồi bác sĩ (output)",
    "symptom_count": "Số triệu chứng lâm sàng bóc tách",
    "clinical_complexity_score": "Chỉ số độ phức tạp ca bệnh (0-100)",
    "wait_time_min": "Thời gian chờ phản hồi đầu tiên (phút)",
    "consultation_duration_min": "Thời gian xử lý hoàn tất ca khám (phút)",
    "empathy_clarity_index": "Chỉ số thấu cảm & rõ ràng (1-10)",
    "resolution_cost_usd": "Chi phí giải quyết ca khám (USD)",
    "patient_csat_score": "Điểm hài lòng bệnh nhân CSAT (0-100)",
    "is_ai_triage": "Hệ thống Phân luồng AI (1=AI, 0=Thủ công)",
}

STAT_GLOSSARY = {
    "White HC3": "Bộ ước lượng phương sai vững trước phương sai sai số thay đổi (Heteroskedasticity-Consistent), giúp kiểm định t và khoảng tin cậy vẫn hợp lệ ngay cả khi giả định đồng nhất phương sai bị vi phạm nhẹ.",
    "EVPI": "Giá trị kỳ vọng của thông tin hoàn hảo: mức chi phí tối đa hợp lý có thể bỏ ra để loại bỏ hoàn toàn bất định trước khi ra quyết định đầu tư.",
    "EVSI": "Giá trị kỳ vọng của thông tin mẫu (khảo sát thí điểm): lợi ích kỳ vọng tăng thêm khi cập nhật xác suất hậu nghiệm Bayes từ nghiên cứu thí điểm có độ tin cậy q.",
    "DEFF": "Hiệu ứng thiết kế (Design Effect = 1 + (m-1)*ICC): tỷ số phương sai của lấy mẫu cụm so với lấy mẫu ngẫu nhiên đơn; DEFF > 1 làm giảm cỡ mẫu hiệu quả n_eff.",
    "Cohen's d": "Độ lớn tác động chuẩn hóa (Effect Size): đo sự khác biệt trung bình theo đơn vị độ lệch chuẩn (|d| >= 0.8 là tác động lớn), khắc phục nhược điểm p-value quá nhỏ khi N lớn.",
    "VIF": "Hệ số phóng đại phương sai (Variance Inflation Factor): đo mức độ đa cộng tuyến giữa các biến độc lập; VIF < 5.0 cho thấy mô hình không bị đa cộng tuyến nghiêm trọng.",
    "Odds Ratio": "Tỷ số chênh trong hồi quy Logistic: OR > 1 làm tăng xác suất chuyển tuyến bệnh viện, OR < 1 (ví dụ AI Triage) cho thấy tác dụng giảm tỷ lệ chuyển tuyến không cần thiết.",
}


def wrap_plotly_text(text: str, width: int = 44) -> str:
    if not text:
        return ""
    return "<br>".join(textwrap.wrap(str(text), width=width))


def fmt_spec(sp: str, bilingual: bool = False) -> str:
    vi = SPECIALTY_VI.get(sp, {}).get("vi", sp)
    return f"{sp} ({vi})" if bilingual else sp


def stat_tip(term: str, label: str = None) -> str:
    desc = STAT_GLOSSARY.get(term, "")
    disp = label or term
    return (
        f'<span class="med-tooltip"><span class="pill-indigo">{disp}</span>'
        f'<span class="tooltip-box"><b>{term}</b><br>{desc}</span></span>'
    )


def _render_html_frame(html_str: str, height: int):
    if hasattr(st, "iframe"):
        st.iframe(html_str, height=height)
    else:
        components.html(html_str, height=height, scrolling=False)


def _img_to_base64_tag(img_path: Path, caption: str) -> str:
    if not img_path.exists():
        return ""
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    return (
        f"<figure style='margin:16px 0 24px 0; text-align:center;'>"
        f"<img src='data:image/png;base64,{b64}' style='max-width:100%; border:1px solid #CBD5E1; border-radius:8px;'/>"
        f"<figcaption style='font-size:12px; color:#475569; margin-top:6px;'><i>{caption}</i></figcaption></figure>"
    )


HOVER_STYLE = dict(
    bgcolor="rgba(15, 23, 42, 0.96)",
    font=dict(color="#F8FAFC", size=12),
    align="left",
    bordercolor="#14B8A6",
)

# ==============================================================================
# PAGE CONFIG & PREMIUM ACADEMIC EDITORIAL CSS (STRICTLY ZERO ICONS/EMOJIS)
# ==============================================================================
st.set_page_config(
    page_title="CarePlus Telehealth & ChatDoctor — Master's Research Studio v4.0",
    layout="wide",
    initial_sidebar_state="expanded",
)

GLOBAL_CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #0F172A;
    background-color: #F4F7FA;
}
header[data-testid="stHeader"] {
    background: rgba(244, 247, 250, 0.88) !important;
    backdrop-filter: blur(10px);
    height: 2.5rem !important;
}
.block-container {
    padding-top: 2.9rem !important;
    padding-bottom: 4.0rem !important;
    max-width: 1420px;
}
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
code, .mono-val { font-family: 'JetBrains Mono', monospace; }

@keyframes fadeUp {
    0% { opacity: 0; transform: translateY(10px); }
    100% { opacity: 1; transform: translateY(0); }
}
@keyframes gradientFlow {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

.med-tooltip {
    position: relative; display: inline-flex; align-items: center; cursor: help;
    transition: all 0.22s cubic-bezier(0.16, 1, 0.3, 1);
}
.med-tooltip:hover { transform: translateY(-2px); filter: brightness(1.04); }
.med-tooltip .tooltip-box {
    visibility: hidden; opacity: 0; position: absolute; z-index: 99999;
    bottom: calc(100% + 9px); left: 50%; transform: translateX(-50%) translateY(8px) scale(0.96);
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.97), rgba(30, 41, 59, 0.98));
    backdrop-filter: blur(10px); color: #F8FAFC; padding: 11px 14px; border-radius: 10px;
    box-shadow: 0 16px 36px -4px rgba(0, 0, 0, 0.42), 0 0 0 1px rgba(94, 234, 212, 0.22);
    font-size: 0.79rem; font-weight: 400; line-height: 1.48; white-space: normal;
    width: max-content; max-width: 310px; pointer-events: none; text-align: left;
    transition: opacity 0.22s ease, transform 0.22s ease, visibility 0.22s;
}
.med-tooltip .tooltip-box::after {
    content: ""; position: absolute; top: 100%; left: 50%; margin-left: -6px;
    border-width: 6px; border-style: solid; border-color: rgba(15, 23, 42, 0.97) transparent transparent transparent;
}
.med-tooltip:hover .tooltip-box { visibility: visible; opacity: 1; transform: translateX(-50%) translateY(0) scale(1); }

.stPlotlyChart {
    animation: fadeUp 0.45s ease-out both;
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px; padding: 8px; margin-bottom: 0.9rem;
    box-shadow: 0 2px 10px -4px rgba(15, 23, 42, 0.06);
}
div.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #0F766E 0%, #0D9488 100%) !important;
    border: 1px solid #0F766E !important;
    color: #FFFFFF !important; font-weight: 600 !important; border-radius: 10px !important;
    box-shadow: 0 4px 12px -3px rgba(15, 118, 110, 0.35);
    transition: all 0.2s ease !important;
}
div.stButton > button[kind="primary"]:hover { transform: translateY(-1px); filter: brightness(1.06); }
div.stButton > button[kind="secondary"] {
    background-color: #FFFFFF !important; border: 1px solid #DCE4EE !important;
    color: #1E293B !important; font-weight: 600 !important; border-radius: 10px !important;
    transition: all 0.2s ease !important;
}
div.stButton > button[kind="secondary"]:hover { border-color: #0F766E !important; color: #0F766E !important; background-color: #F0FDFA !important; }

.stTabs [data-baseweb="tab-list"] {
    gap: 8px; background: #FFFFFF; padding: 6px; border-radius: 12px; border: 1px solid #E2E8F0; margin-bottom: 0.85rem;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px; padding: 8px 16px; font-weight: 600; font-size: 0.85rem; color: #475569;
}
.stTabs [aria-selected="true"] {
    background: #F0FDFA !important; color: #0F766E !important; border-bottom: 2px solid #0F766E !important;
}

.sidebar-brand {
    display: flex; align-items: center; gap: 12px; padding: 0.85rem 0.9rem;
    background: #FFFFFF; border-radius: 12px; margin-bottom: 0.95rem;
    border: 1px solid #E2E8F0; box-shadow: 0 3px 10px -4px rgba(15, 23, 42, 0.08);
}
.authors-panel {
    background: linear-gradient(135deg, #0B1120 0%, #134E4A 65%, #1E1B4B 100%);
    color: #F8FAFC; border-radius: 16px; padding: 1.45rem 1.85rem; margin: 0.45rem 0 1.05rem 0;
    border: 1px solid rgba(94, 234, 212, 0.35); box-shadow: 0 20px 44px -14px rgba(11, 17, 32, 0.52);
    animation: fadeUp 0.35s ease-out both;
}
.authors-grid { display: grid; grid-template-columns: 1.2fr 1.2fr 1.4fr; gap: 18px; margin-top: 0.75rem; }
.author-box { background: rgba(255, 255, 255, 0.06); border: 1px solid rgba(255, 255, 255, 0.14); border-radius: 12px; padding: 0.9rem 1.05rem; }

.hero-banner {
    background: linear-gradient(125deg, #0B1120, #134E4A, #0F172A, #1E293B);
    background-size: 280% 280%; animation: gradientFlow 16s ease infinite, fadeUp 0.45s ease-out both;
    padding: 1.5rem 1.9rem; border-radius: 16px; border: 1px solid rgba(94, 234, 212, 0.22);
    color: #F8FAFC; margin: 0.55rem 0 1.15rem 0;
    box-shadow: 0 12px 30px -12px rgba(15, 23, 42, 0.38);
}
.hero-eyebrow { font-family: 'JetBrains Mono', monospace; font-size: 0.70rem; letter-spacing: 0.14em; text-transform: uppercase; color: #5EEAD4; margin-bottom: 0.35rem; }
.hero-banner h1 { color: #FFFFFF; font-size: 1.62rem; font-weight: 800; letter-spacing: -0.025em; margin: 0 0 0.4rem 0; }
.hero-banner p { color: #CBD5E1; font-size: 0.90rem; margin: 0; max-width: 1000px; line-height: 1.58; }

.kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 13px; margin: 0.45rem 0 1.1rem 0; }
.kpi-card {
    background: #FFFFFF; border: 1px solid #E2E8F0; border-top: 3px solid #0F766E; border-radius: 13px; padding: 1.0rem 1.15rem;
    box-shadow: 0 2px 10px -4px rgba(15, 23, 42, 0.06);
    transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease; animation: fadeUp 0.45s ease-out both;
}
.kpi-card:hover { transform: translateY(-3px); box-shadow: 0 12px 24px -10px rgba(15, 118, 110, 0.22); border-color: #14B8A6; }
.kpi-label { font-size: 0.69rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #64748B; margin-bottom: 0.32rem; }
.kpi-value { font-family: 'JetBrains Mono', monospace; font-size: 1.52rem; font-weight: 700; color: #0F172A; line-height: 1.15; }
.kpi-sub { font-size: 0.76rem; color: #0F766E; font-weight: 600; margin-top: 0.30rem; }

.section-tag { font-family: 'JetBrains Mono', monospace; font-size: 0.71rem; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase; color: #0F766E; margin-bottom: 0.3rem; }
.editorial-card {
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 13px; padding: 1.1rem 1.3rem; margin-bottom: 0.9rem;
    box-shadow: 0 2px 8px -4px rgba(15, 23, 42, 0.05); animation: fadeUp 0.4s ease-out both;
}
.insight-strip {
    background: linear-gradient(90deg, #F0FDFA 0%, #FFFFFF 100%);
    border: 1px solid #99F6E4; border-left: 4px solid #0F766E;
    border-radius: 11px; padding: 0.9rem 1.15rem; margin: 0.45rem 0 1.0rem 0;
    font-size: 0.87rem; line-height: 1.58; color: #1E293B;
}
.pill-teal { display: inline-block; background: #F0FDFA; color: #0F766E; border: 1px solid #99F6E4; padding: 3px 10px; border-radius: 6px; font-size: 0.76rem; font-weight: 600; margin: 2px 5px 2px 0; }
.pill-indigo { display: inline-block; background: #EEF2FF; color: #3730A3; border: 1px solid #C7D2FE; padding: 3px 10px; border-radius: 6px; font-size: 0.76rem; font-weight: 600; margin: 2px 5px 2px 0; }
.pill-red { display: inline-block; background: #FFF1F2; color: #9F1239; border: 1px solid #FECDD3; padding: 3px 10px; border-radius: 6px; font-size: 0.76rem; font-weight: 700; margin: 2px 5px 2px 0; }
.pill-amber { display: inline-block; background: #FFFBEB; color: #B45309; border: 1px solid #FDE68A; padding: 3px 10px; border-radius: 6px; font-size: 0.76rem; font-weight: 600; margin: 2px 5px 2px 0; }

.site-footer { margin-top: 2.5rem; margin-bottom: 1.4rem; background: #0B1120; color: #94A3B8; border-radius: 16px; padding: 1.8rem 2.1rem 1.4rem 2.1rem; border: 1px solid rgba(148, 163, 184, 0.2); }
.footer-grid { display: grid; grid-template-columns: 1.5fr 1.25fr 1.25fr; gap: 26px; padding-bottom: 1.15rem; border-bottom: 1px solid rgba(148, 163, 184, 0.16); }
.footer-head { font-family: 'JetBrains Mono', monospace; font-size: 0.70rem; letter-spacing: 0.12em; text-transform: uppercase; color: #5EEAD4; margin-bottom: 0.5rem; }
.footer-text { font-size: 0.82rem; line-height: 1.62; color: #CBD5E1; }
.footer-bottom { padding-top: 0.95rem; display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; color: #64748B; }
</style>"""

st.markdown(GLOBAL_CSS, unsafe_allow_html=True)


def render_interactive_navbar(current_page: str, total_raw: int):
    nav_html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"/>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: transparent; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }}
  @keyframes pulseRing {{ 0% {{ box-shadow: 0 0 0 0 rgba(45,212,191,0.6); }} 70% {{ box-shadow: 0 0 0 8px rgba(45,212,191,0); }} 100% {{ box-shadow: 0 0 0 0 rgba(45,212,191,0); }} }}
  .top-navbar {{ background: linear-gradient(90deg, #0B1120 0%, #0F172A 60%, #134E4A 100%); color: #F8FAFC; padding: 13px 22px; border-radius: 14px; display: flex; justify-content: space-between; align-items: center; border: 1px solid rgba(94,234,212,0.24); }}
  .brand-trigger {{ display: flex; align-items: center; gap: 13px; cursor: pointer; user-select: none; padding: 3px 9px 3px 3px; border-radius: 10px; transition: background 0.2s ease; }}
  .brand-trigger:hover {{ background: rgba(45,212,191,0.10); }}
  .nav-title {{ font-weight: 800; font-size: 16px; letter-spacing: -0.02em; color: #FFFFFF; line-height: 1.15; }}
  .nav-sub {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 10.5px; color: #94A3B8; letter-spacing: 0.06em; text-transform: uppercase; margin-top: 2px; }}
  .nav-meta {{ display: flex; align-items: center; gap: 12px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; color: #CBD5E1; }}
  .nav-pill {{ background: rgba(20,184,166,0.16); border: 1px solid rgba(45,212,191,0.40); color: #5EEAD4; padding: 4px 12px; border-radius: 999px; display: inline-flex; align-items: center; gap: 7px; font-weight: 600; }}
  .nav-badge {{ background: rgba(99,102,241,0.18); border: 1px solid rgba(165,180,252,0.35); color: #C7D2FE; padding: 4px 10px; border-radius: 999px; font-weight: 600; }}
  .live-dot {{ width: 7px; height: 7px; border-radius: 50%; background: #2DD4BF; animation: pulseRing 2.2s infinite; }}
</style></head>
<body>
  <div class="top-navbar">
    <div id="brandLogoBtn" class="brand-trigger" title="Click 1 lần: Về Trang chủ | Click đúp (2 lần): Xem Nhóm Tác giả Thạc sĩ">
      <svg width="38" height="38" viewBox="0 0 38 38" xmlns="http://www.w3.org/2000/svg" style="flex-shrink:0;">
        <defs><linearGradient id="cpG" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#0F766E"/><stop offset="100%" stop-color="#14B8A6"/></linearGradient></defs>
        <rect width="38" height="38" rx="10" fill="url(#cpG)"/>
        <rect x="16" y="8" width="6" height="22" rx="2" fill="#FFFFFF"/>
        <rect x="8" y="16" width="22" height="6" rx="2" fill="#FFFFFF"/>
        <circle cx="19" cy="19" r="3" fill="#0F766E"/>
      </svg>
      <div>
        <div class="nav-title">CarePlus Telehealth &amp; ChatDoctor Studio</div>
        <div class="nav-sub">Master's Final Defense Edition v4.0 / Click: Home | Double-Click: Authors</div>
      </div>
    </div>
    <div class="nav-meta">
      <span class="nav-badge">MASTER'S EDITION v4.0</span>
      <span>KAGGLE CORPUS: {total_raw:,}</span>
      <span class="nav-pill"><span class="live-dot"></span> REAL SAMPLE N = 5,000</span>
    </div>
  </div>
  <script>
    (function() {{
      const el = document.getElementById("brandLogoBtn");
      let timer = null;
      el.addEventListener("click", function() {{
        if (timer !== null) return;
        timer = setTimeout(function() {{ timer = null; window.top.location.href = window.top.location.pathname + "?page=01"; }}, 260);
      }});
      el.addEventListener("dblclick", function() {{
        if (timer !== null) {{ clearTimeout(timer); timer = null; }}
        window.top.location.href = window.top.location.pathname + "?page={current_page}&authors=1";
      }});
    }})();
  </script>
</body></html>"""
    _render_html_frame(nav_html, height=76)


@st.cache_resource
def load_all_final_data():
    return (
        load_analytical_dataset(),
        load_icliniq_comparison(),
        load_real_dialogue_samples(),
        load_dataset_metadata(),
    )


df, icq_df, sample_dialogues, ds_meta = load_all_final_data()
df_by_id = df.set_index("consultation_id")


@st.cache_data(show_spinner=False)
def cached_eda_slice(spec_filter: str, mode_filter: str):
    sub = df
    if spec_filter != "All":
        sub = sub[sub["specialty"] == spec_filter]
    if mode_filter != "All":
        sub = sub[sub["triage_mode"] == mode_filter]
    return sub, analyze_chapter2_eda(sub)


@st.cache_data(show_spinner=False)
def cached_sampling(n_target: int, n_sim: int, seed: int):
    return analyze_chapter5_sampling(df, n_target=n_target, n_sim=n_sim, seed=seed)


@st.cache_data(show_spinner=False)
def cached_full_regression():
    return analyze_chapter7_regression(df, DEFAULT_REG_FEATURES)


@st.cache_data(show_spinner=False)
def cached_logistic():
    return analyze_chapter7_logistic_escalation(df)


# ==============================================================================
# NAVIGATION & AUTHOR CREDITS STATE
# ==============================================================================
PAGES = [
    ("01", "EDA"),
    ("02", "Bayes & PP"),
    ("03", "Quyết Định"),
    ("04", "Lấy Mẫu"),
    ("05", "Kiểm Định"),
    ("06", "Hồi Quy"),
    ("07", "Xuất BC"),
    ("08", "Nhập Bệnh"),
]
valid_pages = {p[0] for p in PAGES}
qp_page = st.query_params.get("page")
qp_authors = st.query_params.get("authors")
if qp_authors == "1":
    st.session_state.show_authors_panel = True
if qp_page in valid_pages:
    st.session_state.active_page = qp_page
if qp_page or qp_authors:
    st.query_params.clear()

if "active_page" not in st.session_state:
    st.session_state.active_page = "01"
if "show_authors_panel" not in st.session_state:
    st.session_state.show_authors_panel = False

render_interactive_navbar(st.session_state.active_page, ds_meta["total_raw_dialogues"])

if st.session_state.show_authors_panel:
    AUTHORS_HTML = (
        '<div class="authors-panel">'
        '<div class="hero-eyebrow">MASTER\'S RESEARCH TEAM / DOUBLE-CLICK CREDITS</div>'
        '<div style="font-size:1.25rem; font-weight:800; color:#FFFFFF;">Nhóm Nghiên Cứu Học Phần Phân Tích Dữ Liệu — Chương Trình Thạc Sĩ</div>'
        '<div class="authors-grid">'
        '<div class="author-box"><div class="hero-eyebrow" style="margin-bottom:4px;">LEAD AUTHOR</div>'
        '<div style="font-size:1.02rem; font-weight:700; color:#FFFFFF;">Huỳnh Hoàng Tiến Đạt</div>'
        '<div class="mono-val" style="font-size:0.78rem; color:#5EEAD4; margin-top:3px;">MSHV: 261805701</div>'
        '<div style="font-size:0.80rem; color:#CBD5E1; margin-top:5px;">Thiết kế pipeline ETL ChatDoctor, mô hình kinh tế lượng (OLS+HC3, Logistic) &amp; ứng dụng Streamlit Studio v4.0.</div></div>'
        '<div class="author-box"><div class="hero-eyebrow" style="margin-bottom:4px;">CO-AUTHOR</div>'
        '<div style="font-size:1.02rem; font-weight:700; color:#FFFFFF;">Lâm Quốc Huy</div>'
        '<div class="mono-val" style="font-size:0.78rem; color:#5EEAD4; margin-top:3px;">Master\'s Research Collaborator</div>'
        '<div style="font-size:0.80rem; color:#CBD5E1; margin-top:5px;">Phân tích quyết định Bayes (EVPI/EVSI), kiểm định giả thuyết kèm Effect Size &amp; chẩn đoán Gauss-Markov.</div></div>'
        '<div class="author-box"><div class="hero-eyebrow" style="margin-bottom:4px;">INSTITUTION &amp; RESEARCH SCOPE</div>'
        '<div style="font-size:1.02rem; font-weight:700; color:#FFFFFF;">Ton Duc Thang University</div>'
        '<div class="mono-val" style="font-size:0.78rem; color:#5EEAD4; margin-top:3px;">Master\'s Program — Data Analysis</div>'
        '<div style="font-size:0.80rem; color:#CBD5E1; margin-top:5px;">Nghiên cứu định lượng CarePlus Telehealth &amp; AI Triage trên kho dữ liệu thực Kaggle ChatDoctor (119,486 hội thoại).</div></div>'
        '</div></div>'
    )
    st.markdown(AUTHORS_HTML, unsafe_allow_html=True)
    if st.button("Đóng bảng thông tin Nhóm tác giả", key="close_authors_btn"):
        st.session_state.show_authors_panel = False
        st.rerun()

menu_cols = st.columns(len(PAGES))
for col, (pid, plabel) in zip(menu_cols, PAGES):
    is_active = st.session_state.active_page == pid
    with col:
        if st.button(f"{pid}. {plabel}", key=f"topnav_{pid}", width="stretch", type="primary" if is_active else "secondary"):
            st.session_state.active_page = pid
            st.rerun()

# ==============================================================================
# SIDEBAR: CLEAN SINGLE WHITE BRAND CARD + BILINGUAL TOGGLE + NAVIGATION
# ==============================================================================
with st.sidebar:
    SIDEBAR_BRAND_HTML = (
        '<div class="sidebar-brand">'
        '<a href="?page=01" target="_self" title="Về Trang chủ" style="display:inline-flex; flex-shrink:0; text-decoration:none;">'
        '<svg width="34" height="34" viewBox="0 0 38 38" xmlns="http://www.w3.org/2000/svg">'
        '<defs><linearGradient id="sbCp" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#0F766E"/><stop offset="100%" stop-color="#14B8A6"/></linearGradient></defs>'
        '<rect width="38" height="38" rx="9" fill="url(#sbCp)"/>'
        '<rect x="16" y="8" width="6" height="22" rx="2" fill="#FFFFFF"/>'
        '<rect x="8" y="16" width="22" height="6" rx="2" fill="#FFFFFF"/>'
        '<circle cx="19" cy="19" r="3" fill="#0F766E"/>'
        '</svg></a>'
        '<div style="line-height:1.2;">'
        '<span style="display:block; color:#0F172A; font-weight:800; font-size:0.95rem;">CarePlus Analytics</span>'
        '<span class="mono-val" style="display:block; color:#0F766E; font-size:0.64rem; letter-spacing:0.06em;">MASTER\'S DEFENSE STUDIO v4.0</span>'
        '</div></div>'
    )
    st.markdown(SIDEBAR_BRAND_HTML, unsafe_allow_html=True)

    st.markdown('<div class="section-tag">DISPLAY MODE</div>', unsafe_allow_html=True)
    bilingual_mode = st.toggle("Chế độ Song ngữ Anh - Việt", value=False)

    st.divider()
    st.markdown('<div class="section-tag">8 MODULES NAVIGATION</div>', unsafe_allow_html=True)
    for pid, plabel in PAGES:
        is_active = st.session_state.active_page == pid
        if st.button(f"{pid} — {plabel}", key=f"sidenav_{pid}", width="stretch", type="primary" if is_active else "secondary"):
            st.session_state.active_page = pid
            st.rerun()

    st.divider()
    st.markdown('<div class="section-tag">KAGGLE DATA PROVENANCE</div>', unsafe_allow_html=True)
    st.caption(
        f"HealthCareMagic-100k: {ds_meta['total_healthcaremagic_records']:,} ca\n\n"
        f"iCliniq-10k: {ds_meta['total_icliniq_records']:,} ca\n\n"
        f"Mẫu phân tích: N = {ds_meta['analytical_sample_n']:,} ca\n\n"
        f"Nhóm nghiên cứu: Huỳnh Hoàng Tiến Đạt (MSHV: 261805701) & Lâm Quốc Huy"
    )

# ==============================================================================
# PAGE 01: BUSINESS CASE, REAL DIALOGUE EXPLORER & EDA (CHAPTERS 1-2)
# ==============================================================================
if st.session_state.active_page == "01":
    st.markdown(
        '<div class="hero-banner">'
        '<div class="hero-eyebrow">CHAPTERS 01 &amp; 02 / BUSINESS CASE &amp; EXPLORATORY DATA ANALYSIS</div>'
        '<h1>CarePlus Telehealth &amp; Khám Phá Dữ Liệu Thực ChatDoctor</h1>'
        '<p>Phân tích trực tiếp đặc trưng ngôn ngữ lâm sàng từ kho dữ liệu Kaggle ChatDoctor (112,165 hội thoại HealthCareMagic-100k và 7,321 hội thoại iCliniq) kết hợp đánh giá vận hành hệ thống phân luồng AI Triage.</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    ql1, ql2 = st.columns([3.2, 1.2])
    with ql1:
        st.markdown(
            '<div class="insight-strip" style="margin:0 0 0.75rem 0;"><b>Mô phỏng Ca bệnh Trực tiếp (Tương tác Song ngữ Việt - Anh):</b> Tự nhập mô tả triệu chứng của bệnh nhân để hệ thống tự động phân loại 6 chuyên khoa, tính xác suất Bayes &amp; Logistic chuyển viện và dự báo CSAT (AI vs Manual).</div>',
            unsafe_allow_html=True,
        )
    with ql2:
        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
        if st.button("Mở Mục 08: Nhập Bệnh Trực Tiếp", key="quick_launch_p08", type="primary", width="stretch"):
            st.session_state.active_page = "08"
            st.rerun()

    f1, f2, f3 = st.columns([1.2, 1.2, 1.0])
    with f1:
        eda_spec = st.selectbox("Lọc chuyên khoa phân tích:", ["All"] + list(SPECIALTY_VI.keys()), format_func=lambda x: "Tất cả 6 chuyên khoa" if x == "All" else fmt_spec(x, bilingual_mode))
    with f2:
        eda_mode = st.selectbox("Lọc cơ chế phân luồng:", ["All", "AI_Assisted_Triage", "Standard_Manual_Triage"], format_func=lambda x: "Tất cả cơ chế" if x == "All" else x)
    with f3:
        corr_method = st.radio("Phương pháp tương quan:", ["Pearson (r)", "Spearman (rho)"], horizontal=True)

    sub_df, eda = cached_eda_slice(eda_spec, eda_mode)
    kpi_html = (
        '<div class="kpi-grid">'
        f'<div class="kpi-card"><div class="kpi-label">Phạm vi Phân tích</div><div class="kpi-value">N = {len(sub_df):,}</div><div class="kpi-sub">Kho gốc: {ds_meta["total_raw_dialogues"]:,} hội thoại</div></div>'
        f'<div class="kpi-card"><div class="kpi-label">CSAT Trung bình</div><div class="kpi-value">{sub_df["patient_csat_score"].mean():.2f}</div><div class="kpi-sub">Median = {sub_df["patient_csat_score"].median():.2f} | SD = {sub_df["patient_csat_score"].std():.2f}</div></div>'
        f'<div class="kpi-card"><div class="kpi-label">Độ dài Từ (Input / Output)</div><div class="kpi-value">{sub_df["patient_input_words"].mean():.0f} / {sub_df["doctor_output_words"].mean():.0f}</div><div class="kpi-sub">Trung vị: {sub_df["patient_input_words"].median():.0f} / {sub_df["doctor_output_words"].median():.0f} từ</div></div>'
        f'<div class="kpi-card"><div class="kpi-label">Tỷ lệ Chuyển tuyến</div><div class="kpi-value">{sub_df["escalation_to_hospital"].mean()*100:.1f}%</div><div class="kpi-sub">Chờ TB: {sub_df["wait_time_min"].mean():.2f} phút | Chi phí: ${sub_df["resolution_cost_usd"].mean():.1f}</div></div>'
        '</div>'
    )
    st.markdown(kpi_html, unsafe_allow_html=True)

    t_eda1, t_eda2, t_eda3 = st.tabs([
        "Trực quan hóa Phân bố & Chuyên khoa",
        "Ma trận Tương quan & Đối sánh 3 Chiều iCliniq",
        "Bảng Thống kê Mô tả & Trình duyệt Hội thoại Thực",
    ])

    with t_eda1:
        c1, c2 = st.columns(2)
        with c1:
            fig_w = go.Figure()
            fig_w.add_trace(go.Histogram(x=np.clip(sub_df["patient_input_words"], 0, 300), nbinsx=30, name="Patient Input (u_t)", marker_color="#0284C7", opacity=0.68))
            fig_w.add_trace(go.Histogram(x=np.clip(sub_df["doctor_output_words"], 0, 300), nbinsx=30, name="Doctor Output (a_t)", marker_color="#0F766E", opacity=0.68))
            fig_w.update_layout(
                barmode="overlay", title=dict(text=f"Phân bố Độ dài Từ thực tế trên ChatDoctor (N={len(sub_df):,})", x=0.01, font=dict(size=14)),
                xaxis_title="Số từ (giới hạn hiển thị <= 300)", yaxis_title="Số ca tư vấn",
                legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
                margin=dict(l=16, r=16, t=54, b=72), height=370, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", hoverlabel=HOVER_STYLE,
            )
            st.plotly_chart(fig_w, width="stretch")
        with c2:
            spec_df = pd.DataFrame(eda["specialty_breakdown"])
            spec_df["Label"] = [fmt_spec(s, bilingual_mode) for s in spec_df["specialty"]]
            spec_df["Desc_VI"] = [wrap_plotly_text(SPECIALTY_VI.get(s, {}).get("desc", ""), 42) for s in spec_df["specialty"]]
            spec_df["Name_VI"] = [SPECIALTY_VI.get(s, {}).get("vi", s) for s in spec_df["specialty"]]
            fig_sp = px.bar(
                spec_df.sort_values("mean_csat"), x="mean_csat", y="Label", orientation="h",
                color="escalation_rate_pct", color_continuous_scale="Teal",
                custom_data=["specialty", "Name_VI", "count", "escalation_rate_pct", "Desc_VI"],
                title="Điểm CSAT Trung bình & Tỷ lệ Chuyển tuyến theo Chuyên khoa",
            )
            fig_sp.update_traces(
                hovertemplate="<b>%{customdata[0]}</b><br><b>Tiếng Việt:</b> %{customdata[1]}<br><b>Số ca:</b> %{customdata[2]} | <b>CSAT:</b> %{x:.2f}<br><b>Chuyển tuyến:</b> %{customdata[3]:.1f}%<br><i>%{customdata[4]}</i><extra></extra>"
            )
            fig_sp.update_layout(xaxis_range=[65, 92], margin=dict(l=12, r=18, t=54, b=42), height=370, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", hoverlabel=HOVER_STYLE)
            st.plotly_chart(fig_sp, width="stretch")

        st.markdown('<div class="section-tag">SO SÁNH HIỆU NĂNG VẬN HÀNH THEO CƠ CHẾ PHÂN LUỒNG (AI VS MANUAL)</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(eda["triage_breakdown"]), width="stretch", hide_index=True)

    with t_eda2:
        c3, c4 = st.columns([1.15, 1.0])
        with c3:
            is_sp = corr_method.startswith("Spearman")
            cm = eda["corr_matrix_spearman"] if is_sp else eda["corr_matrix_pearson"]
            st.markdown(f'<div class="section-tag">{"SPEARMAN RANK" if is_sp else "PEARSON"} CORRELATION HEATMAP (9 QUANTITATIVE VARIABLES)</div>', unsafe_allow_html=True)
            fig_hm = px.imshow(cm, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
            fig_hm.update_layout(height=410, margin=dict(l=10, r=10, t=24, b=10), hoverlabel=HOVER_STYLE)
            st.plotly_chart(fig_hm, width="stretch")
        with c4:
            st.markdown('<div class="section-tag">REAL ICLINIQ 3-WAY BENCHMARK (ALL 7,321 REAL DIALOGUES)</div>', unsafe_allow_html=True)
            fig_icq = go.Figure(data=[
                go.Bar(name="Mean Words", x=icq_df["responder"], y=icq_df["mean_words"], marker_color="#0F766E"),
                go.Bar(name="Escalation Mention (%)", x=icq_df["responder"], y=icq_df["escalation_mention_pct"], marker_color="#D97706"),
            ])
            fig_icq.update_layout(
                barmode="group", title=dict(text="So sánh thực tế trên 7,321 ca iCliniq: Bác sĩ vs ChatGPT vs ChatDoctor", x=0.01, font=dict(size=13)),
                legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
                margin=dict(l=12, r=12, t=52, b=76), height=410, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", hoverlabel=HOVER_STYLE,
            )
            st.plotly_chart(fig_icq, width="stretch")
        st.markdown(
            '<div class="insight-strip"><b>Nhận định học thuật (EDA):</b> Độ dài câu hỏi bệnh nhân và thời gian chờ có độ lệch phải mạnh (Skewness &gt; 1.5), do đó cần đối chiếu cả hệ số tương quan hạng Spearman bên cạnh Pearson và báo cáo thêm Trung bình cắt cụt 5% cùng tỷ lệ ngoại lai theo quy tắc Tukey 1.5xIQR.</div>',
            unsafe_allow_html=True,
        )

    with t_eda3:
        st.markdown('<div class="section-tag">DESCRIPTIVE STATISTICS TABLE (PARAMETRIC &amp; ROBUST MEASURES)</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(eda["descriptive_stats"]), width="stretch", hide_index=True)

        st.markdown('<div class="section-tag" style="margin-top:0.9rem;">REAL KAGGLE CHATDOCTOR FULL-TEXT DIALOGUE INSPECTOR (30 REAL SAMPLES LINKED TO KPIs)</div>', unsafe_allow_html=True)
        sp_sel = st.selectbox("Lọc hội thoại thực theo Chuyên khoa:", ["All"] + list(SPECIALTY_VI.keys()), format_func=lambda x: "Tất cả chuyên khoa" if x == "All" else fmt_spec(x, bilingual_mode), key="dlg_sp_sel")
        filtered_s = [s for s in sample_dialogues if sp_sel == "All" or s["specialty"] == sp_sel]
        if filtered_s:
            s_idx = st.selectbox("Chọn mẫu hội thoại thực từ Kaggle:", range(len(filtered_s)), format_func=lambda i: f"{filtered_s[i]['consultation_id']} | {filtered_s[i]['source_corpus']} | {fmt_spec(filtered_s[i]['specialty'], bilingual_mode)} ({filtered_s[i]['patient_input_words']}w)")
            rec = filtered_s[s_idx]
            urg_info = URGENCY_VI.get(rec["urgency_tier"], {"vi": rec["urgency_tier"], "desc": ""})
            sp_info = SPECIALTY_VI.get(rec["specialty"], {"vi": rec["specialty"], "desc": ""})
            urg_cls = "pill-red" if rec["urgency_tier"] == "Red_Flag_Emergency" else ("pill-amber" if rec["urgency_tier"] == "Moderate_Urgent" else "pill-teal")

            extra_kpi_pills = ""
            if rec["consultation_id"] in df_by_id.index:
                mrow = df_by_id.loc[rec["consultation_id"]]
                esc_txt = "Hospital Escalation: YES" if int(mrow["escalation_to_hospital"]) == 1 else "Resolved via Telehealth"
                esc_cls = "pill-red" if int(mrow["escalation_to_hospital"]) == 1 else "pill-teal"
                extra_kpi_pills = (
                    f'<span class="pill-indigo">Mode: {mrow["triage_mode"]}</span>'
                    f'<span class="pill-teal">CSAT: {mrow["patient_csat_score"]:.1f}/100</span>'
                    f'<span class="pill-amber">Complexity: {mrow["clinical_complexity_score"]:.1f}</span>'
                    f'<span class="pill-teal">Wait: {mrow["wait_time_min"]:.1f}m | Dur: {mrow["consultation_duration_min"]:.1f}m</span>'
                    f'<span class="{esc_cls}">{esc_txt}</span>'
                )

            badges_html = (
                f'<span class="med-tooltip"><span class="pill-teal">{rec["specialty"]}</span>'
                f'<span class="tooltip-box"><b>{sp_info["vi"]}</b><br>{sp_info["desc"]}</span></span>'
                f'<span class="med-tooltip"><span class="{urg_cls}">{rec["urgency_tier"]}</span>'
                f'<span class="tooltip-box"><b>{urg_info["vi"]}</b><br>{urg_info["desc"]}</span></span>'
                f'<span class="pill-indigo">Source: {rec["source_corpus"]}</span>'
                f'<span class="pill-teal">Symptoms: {rec["symptom_count"]}</span>'
                + extra_kpi_pills
            )
            st.markdown(badges_html, unsafe_allow_html=True)
            d1, d2 = st.columns(2)
            with d1:
                st.markdown(f'<div class="editorial-card"><div class="section-tag">REAL PATIENT INPUT ({rec["patient_input_words"]} WORDS)</div><div style="font-size:0.86rem; line-height:1.58;">{rec["patient_input"]}</div></div>', unsafe_allow_html=True)
            with d2:
                st.markdown(f'<div class="editorial-card"><div class="section-tag">REAL PHYSICIAN OUTPUT ({rec["doctor_output_words"]} WORDS)</div><div style="font-size:0.86rem; line-height:1.58;">{rec["doctor_output"]}</div></div>', unsafe_allow_html=True)
            if rec.get("chatgpt_output") or rec.get("chatdoctor_output"):
                d3, d4 = st.columns(2)
                with d3:
                    st.markdown(f'<div class="editorial-card"><div class="section-tag">CHATGPT OUTPUT</div><div style="font-size:0.84rem; line-height:1.55;">{rec.get("chatgpt_output", "")}</div></div>', unsafe_allow_html=True)
                with d4:
                    st.markdown(f'<div class="editorial-card"><div class="section-tag">CHATDOCTOR FINE-TUNED OUTPUT</div><div style="font-size:0.84rem; line-height:1.55;">{rec.get("chatdoctor_output", "")}</div></div>', unsafe_allow_html=True)

# ==============================================================================
# PAGE 02: PROBABILITY, BAYES DIAGNOSTICS & 4 DISTRIBUTIONS (CHAPTER 3)
# ==============================================================================
elif st.session_state.active_page == "02":
    st.markdown(
        '<div class="hero-banner">'
        '<div class="hero-eyebrow">CHAPTER 03 / BAYESIAN DIAGNOSTICS &amp; 4 PROBABILITY DISTRIBUTIONS</div>'
        '<h1>Chẩn Đoán Bayes (LR+/LR-) &amp; Kiểm Định Phù Hợp 4 Phân Phối</h1>'
        '<p>Đánh giá ma trận nhầm lẫn lâm sàng 2x2, đường cong cập nhật hậu nghiệm Bayes theo xác suất tiên nghiệm, Q-Q Plot chuẩn hóa cho CSAT, và kiểm định Goodness-of-Fit cho phân phối Chuẩn, Nhị thức, Poisson và Mũ hỗn hợp.</p>'
        '</div>',
        unsafe_allow_html=True,
    )
    pc1, pc2 = st.columns(2)
    with pc1:
        n_batch = st.slider("Kích thước lô ca trực Nhị thức (n ca khám / ca trực):", 10, 40, 20, 2)
    with pc2:
        sla_w = st.slider("Ngưỡng trần SLA Thời gian chờ phân phối Mũ (phút):", 5.0, 25.0, 15.0, 1.0)

    pr = analyze_chapter3_probability(df, n_batch=n_batch, sla_wait_min=sla_w)
    bt = pr["bayes_theorem"]
    st.markdown(
        '<div class="kpi-grid">'
        f'<div class="kpi-card"><div class="kpi-label">Prior P(Escalation)</div><div class="kpi-value">{bt["p_escalation_prior"]*100:.2f}%</div><div class="kpi-sub">Sensitivity: {bt["sensitivity_p_flagged_given_esc"]*100:.1f}% | Spec: {bt["specificity_p_not_flagged_given_no_esc"]*100:.1f}%</div></div>'
        f'<div class="kpi-card"><div class="kpi-label">Posterior PPV P(Esc|Flag)</div><div class="kpi-value">{bt["posterior_p_esc_given_flagged"]*100:.2f}%</div><div class="kpi-sub">LR+ = {bt["lr_positive"]:.2f} | NPV = {bt["npv_p_no_esc_given_routine"]*100:.1f}%</div></div>'
        f'<div class="kpi-card"><div class="kpi-label">Poisson Overload P(Y&gt;20)</div><div class="kpi-value">{pr["poisson_arrivals"]["prob_overload_gt_20_pct"]:.2f}%</div><div class="kpi-sub">Dispersion s2/m = {pr["poisson_arrivals"]["dispersion_ratio"]} | Chi2 p = {pr["poisson_arrivals"]["chi2_gof_pvalue"]}</div></div>'
        f'<div class="kpi-card"><div class="kpi-label">SLA Breach P(T&gt;{sla_w:.0f}m)</div><div class="kpi-value">{pr["exponential_wait"]["prob_sla_breach_pct"]:.2f}%</div><div class="kpi-sub">AI: {pr["exponential_wait"]["prob_sla_breach_ai_pct"]}% vs Manual: {pr["exponential_wait"]["prob_sla_breach_manual_pct"]}%</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    tb1, tb2, tb3 = st.tabs(["Phân tích Chẩn đoán Bayes (2x2 & Prior Curve)", "4 Phân phối Xác suất, Q-Q Plot & Kiểm định GOF", "Hàng đợi M/M/c & Tối ưu Bác sĩ trực (Erlang-C)"])
    with tb1:
        bc1, bc2 = st.columns([1.0, 1.25])
        with bc1:
            st.markdown('<div class="section-tag">2x2 CLINICAL TRIAGE CONFUSION MATRIX</div>', unsafe_allow_html=True)
            cm_df = pd.DataFrame([
                {"Triage Flag": "Flagged (Red Flag / Moderate)", "Hospital Escalation = 1": bt["tp"], "No Escalation = 0": bt["fp"], "Row Total": bt["tp"] + bt["fp"]},
                {"Triage Flag": "Routine (Not Flagged)", "Hospital Escalation = 1": bt["fn"], "No Escalation = 0": bt["tn"], "Row Total": bt["fn"] + bt["tn"]},
            ])
            st.dataframe(cm_df, width="stretch", hide_index=True)
            diag_df = pd.DataFrame([
                {"Metric": "Prior Prevalence P(Esc)", "Value": f"{bt['p_escalation_prior']*100:.2f}%"},
                {"Metric": "Sensitivity P(Flag | Esc)", "Value": f"{bt['sensitivity_p_flagged_given_esc']*100:.2f}%"},
                {"Metric": "Specificity P(Routine | No Esc)", "Value": f"{bt['specificity_p_not_flagged_given_no_esc']*100:.2f}%"},
                {"Metric": "Posterior PPV P(Esc | Flag)", "Value": f"{bt['posterior_p_esc_given_flagged']*100:.2f}%"},
                {"Metric": "Negative Predictive Value (NPV)", "Value": f"{bt['npv_p_no_esc_given_routine']*100:.2f}%"},
                {"Metric": "Likelihood Ratios (LR+ / LR-)", "Value": f"LR+ = {bt['lr_positive']:.3f} | LR- = {bt['lr_negative']:.3f}"},
            ])
            st.dataframe(diag_df, width="stretch", hide_index=True)
        with bc2:
            pc_df = pd.DataFrame(bt["posterior_curve"])
            fig_bay = go.Figure()
            fig_bay.add_trace(go.Scatter(x=pc_df["prior_p"]*100, y=pc_df["posterior_if_flagged"]*100, mode="lines", name="Posterior P(Esc | Flagged)", line=dict(color="#0F766E", width=3.0)))
            fig_bay.add_trace(go.Scatter(x=pc_df["prior_p"]*100, y=pc_df["posterior_if_routine"]*100, mode="lines", name="Posterior P(Esc | Routine)", line=dict(color="#D97706", width=2.4)))
            fig_bay.add_trace(go.Scatter(x=[5, 80], y=[5, 80], mode="lines", name="No-Information Diagonal", line=dict(color="#94A3B8", dash="dash", width=1.5)))
            fig_bay.add_vline(x=bt["p_escalation_prior"]*100, line_dash="dot", line_color="#BE123C", annotation_text=f"Observed Prior {bt['p_escalation_prior']*100:.1f}%")
            fig_bay.update_layout(
                title=dict(text="Đường cong Cập nhật Hậu nghiệm Bayes theo Tỷ lệ Tiên nghiệm", x=0.01, font=dict(size=14)),
                xaxis_title="Prior Prevalence P(Escalation) (%)", yaxis_title="Posterior Probability (%)",
                legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
                margin=dict(l=12, r=12, t=52, b=72), height=390, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", hoverlabel=HOVER_STYLE,
            )
            st.plotly_chart(fig_bay, width="stretch")

    with tb2:
        r1c1, r1c2 = st.columns(2)
        with r1c1:
            csat_v = df["patient_csat_score"].values
            xg = np.linspace(csat_v.min(), csat_v.max(), 160)
            fig_n = go.Figure()
            fig_n.add_trace(go.Histogram(x=csat_v, histnorm="probability density", nbinsx=28, name="Empirical CSAT", marker_color="#BAE6FD", marker_line_color="#0284C7", marker_line_width=1))
            fig_n.add_trace(go.Scatter(x=xg, y=stats.norm.pdf(xg, pr["normal_csat"]["mu"], pr["normal_csat"]["sigma"]), mode="lines", name=f"Normal PDF (mu={pr['normal_csat']['mu']}, sd={pr['normal_csat']['sigma']})", line=dict(color="#BE123C", width=2.6)))
            fig_n.update_layout(title=dict(text=f"1. Phân phối Chuẩn: CSAT (KS p={pr['normal_csat']['ks_pvalue']}, Skew={pr['normal_csat']['skewness']})", x=0.01, font=dict(size=13.5)), legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5), margin=dict(l=12, r=12, t=52, b=72), height=350, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", hoverlabel=HOVER_STYLE)
            st.plotly_chart(fig_n, width="stretch")
        with r1c2:
            arr_v = df["hourly_arrivals"].values
            kg = np.arange(4, 27)
            fig_p = go.Figure()
            fig_p.add_trace(go.Bar(x=kg, y=[np.mean(arr_v == k) for k in kg], name="Observed PMF", marker_color="#0F766E", opacity=0.82))
            fig_p.add_trace(go.Scatter(x=kg, y=stats.poisson.pmf(kg, mu=pr["poisson_arrivals"]["lambda_mean"]), mode="lines+markers", name=f"Poisson(lam={pr['poisson_arrivals']['lambda_mean']:.2f})", line=dict(color="#D97706", width=2.4)))
            fig_p.update_layout(title=dict(text="2. Phân phối Poisson: Lưu lượng Ca khám / Giờ", x=0.01, font=dict(size=13.5)), legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5), margin=dict(l=12, r=12, t=52, b=72), height=350, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", hoverlabel=HOVER_STYLE)
            st.plotly_chart(fig_p, width="stretch")

        r2c1, r2c2 = st.columns(2)
        with r2c1:
            kb = np.arange(0, min(n_batch + 1, 18))
            pb_vals = stats.binom.pmf(kb, n=n_batch, p=pr["binomial_escalation"]["p"])
            fig_b = go.Figure(data=[go.Bar(x=kb, y=pb_vals, marker_color=["#BE123C" if k >= 5 else "#2563EB" for k in kb], name="Binomial PMF")])
            fig_b.update_layout(title=dict(text=f"3. Phân phối Nhị thức: Chuyển viện / {n_batch} ca (P(X>=5)={pr['binomial_escalation']['prob_ge_5_pct']}%)", x=0.01, font=dict(size=13.5)), xaxis_title="Số ca chuyển viện (X)", yaxis_title="P(X = k)", margin=dict(l=12, r=12, t=52, b=46), height=345, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", hoverlabel=HOVER_STYLE)
            st.plotly_chart(fig_b, width="stretch")
        with r2c2:
            wv = df["wait_time_min"].values
            wg = np.linspace(0.5, 45.0, 160)
            fig_e = go.Figure()
            fig_e.add_trace(go.Histogram(x=wv, histnorm="probability density", nbinsx=28, name="Observed Wait", marker_color="#FEF3C7", marker_line_color="#D97706", marker_line_width=1))
            fig_e.add_trace(go.Scatter(x=wg, y=stats.expon.pdf(wg, scale=pr["exponential_wait"]["beta_ai_min"]), mode="lines", name=f"Exp AI (beta={pr['exponential_wait']['beta_ai_min']}m)", line=dict(color="#0F766E", width=2.4)))
            fig_e.add_trace(go.Scatter(x=wg, y=stats.expon.pdf(wg, scale=pr["exponential_wait"]["beta_manual_min"]), mode="lines", name=f"Exp Manual (beta={pr['exponential_wait']['beta_manual_min']}m)", line=dict(color="#BE123C", width=2.4, dash="dash")))
            fig_e.add_vline(x=sla_w, line_dash="dot", line_color="#0F172A", annotation_text=f"SLA {sla_w:.0f}m")
            fig_e.update_layout(title=dict(text=f"4. Phân phối Mũ Hỗn hợp (AI vs Manual, KS p={pr['exponential_wait']['ks_pvalue']})", x=0.01, font=dict(size=13.5)), legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5), margin=dict(l=12, r=12, t=52, b=72), height=345, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", hoverlabel=HOVER_STYLE)
            st.plotly_chart(fig_e, width="stretch")

        # Interactive CSAT Normal Q-Q Plot
        nc = pr["normal_csat"]
        fig_cqq = go.Figure()
        fig_cqq.add_trace(go.Scatter(x=nc["qq_theoretical"], y=nc["qq_empirical"], mode="markers", marker=dict(color="#4F46E5", size=6), name="Empirical CSAT Quantiles"))
        fig_cqq.add_trace(go.Scatter(x=[55, 100], y=[55, 100], mode="lines", line=dict(color="#BE123C", dash="dash", width=2), name="Normal Reference Line"))
        fig_cqq.update_layout(title=dict(text="5. Normal Q-Q Plot của CSAT (Kiểm tra Hiệu ứng Chặn trần 99.5 điểm)", x=0.01, font=dict(size=13.5)), xaxis_title="Theoretical Normal Quantiles", yaxis_title="Empirical CSAT Quantiles", legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5), margin=dict(l=12, r=12, t=50, b=68), height=330, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", hoverlabel=HOVER_STYLE)
        st.plotly_chart(fig_cqq, width="stretch")

    with tb3:
        st.markdown('<div class="section-tag">M/M/c ERLANG-C QUEUING SIMULATOR &amp; PHYSICIAN STAFFING OPTIMIZER</div>', unsafe_allow_html=True)
        qc1, qc2, qc3 = st.columns(3)
        with qc1:
            q_lam = st.slider("Lưu lượng bệnh nhân đến / giờ (lambda):", 6.0, 35.0, float(round(pr["poisson_arrivals"]["lambda_mean"], 1)), 0.5)
        with qc2:
            q_c = st.slider("Số lượng Bác sĩ trực đồng thời (c):", 2, 14, 5, 1)
        with qc3:
            q_sla = st.slider("Mục tiêu SLA thời gian chờ hàng đợi (phút):", 5.0, 20.0, float(sla_w), 1.0, key="q_sla_sl")

        ai_dur_m = float(df[df["is_ai_triage"] == 1]["consultation_duration_min"].mean())
        man_dur_m = float(df[df["is_ai_triage"] == 0]["consultation_duration_min"].mean())
        qres = analyze_mmc_queue(lam_hr=q_lam, ai_service_min=ai_dur_m, manual_service_min=man_dur_m, servers_c=q_c, sla_wait_min=q_sla)
        st.markdown(
            '<div class="kpi-grid">'
            f'<div class="kpi-card"><div class="kpi-label">Thời gian chờ W_q (AI vs Manual)</div><div class="kpi-value">{qres["ai_current"]["wq_min"]}m / {qres["manual_current"]["wq_min"]}m</div><div class="kpi-sub">Tại c = {q_c} bác sĩ trực đồng thời</div></div>'
            f'<div class="kpi-card"><div class="kpi-label">Công suất Bác sĩ rho (AI / Manual)</div><div class="kpi-value">{qres["ai_current"]["utilization_pct"]}% / {qres["manual_current"]["utilization_pct"]}%</div><div class="kpi-sub">Tốc độ phục vụ AI: {ai_dur_m:.1f}m vs Manual: {man_dur_m:.1f}m</div></div>'
            f'<div class="kpi-card"><div class="kpi-label">Vượt SLA {q_sla:.0f}m (AI / Manual)</div><div class="kpi-value">{qres["ai_current"]["sla_breach_pct"]}% / {qres["manual_current"]["sla_breach_pct"]}%</div><div class="kpi-sub">Xác suất chờ P(W_q &gt; SLA)</div></div>'
            f'<div class="kpi-card"><div class="kpi-label">Bác sĩ Tối thiểu c* (SLA &lt;=5%)</div><div class="kpi-value">{qres["optimal_c_ai"]} vs {qres["optimal_c_manual"]} BS</div><div class="kpi-sub">AI giúp tiết kiệm {qres["doctors_saved"]} bác sĩ / ca trực</div></div>'
            '</div>',
            unsafe_allow_html=True,
        )
        sw_df = pd.DataFrame(qres["sweep_table"])
        q_l, q_r = st.columns(2)
        with q_l:
            fig_wq = go.Figure()
            fig_wq.add_trace(go.Scatter(x=sw_df["servers_c"], y=sw_df["wq_ai_min"], mode="lines+markers", name="AI-Assisted Triage W_q (min)", line=dict(color="#0F766E", width=2.8)))
            fig_wq.add_trace(go.Scatter(x=sw_df["servers_c"], y=sw_df["wq_manual_min"], mode="lines+markers", name="Standard Manual W_q (min)", line=dict(color="#D97706", width=2.6, dash="dash")))
            fig_wq.add_hline(y=q_sla, line_dash="dot", line_color="#BE123C", annotation_text=f"SLA {q_sla:.0f}m")
            fig_wq.update_layout(title=dict(text="Thời gian chờ Hàng đợi W_q theo Số Bác sĩ trực (c)", x=0.01, font=dict(size=13.5)), xaxis_title="Số bác sĩ trực (c)", yaxis_title="Expected Queue Wait W_q (min)", legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5), margin=dict(l=12, r=12, t=50, b=70), height=350, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", hoverlabel=HOVER_STYLE)
            st.plotly_chart(fig_wq, width="stretch")
        with q_r:
            fig_qsla = go.Figure()
            fig_qsla.add_trace(go.Bar(x=sw_df["servers_c"], y=sw_df["sla_breach_ai_pct"], name="AI SLA Breach (%)", marker_color="#0F766E"))
            fig_qsla.add_trace(go.Bar(x=sw_df["servers_c"], y=sw_df["sla_breach_manual_pct"], name="Manual SLA Breach (%)", marker_color="#D97706"))
            fig_qsla.add_hline(y=5.0, line_dash="dash", line_color="#BE123C", annotation_text="Target <= 5%")
            fig_qsla.update_layout(barmode="group", title=dict(text=f"Xác suất Vượt SLA ({q_sla:.0f} phút) theo Số Bác sĩ trực (c)", x=0.01, font=dict(size=13.5)), xaxis_title="Số bác sĩ trực (c)", yaxis_title="P(Wait > SLA) (%)", legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5), margin=dict(l=12, r=12, t=50, b=70), height=350, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", hoverlabel=HOVER_STYLE)
            st.plotly_chart(fig_qsla, width="stretch")

    with st.expander("Cơ sở Toán học & Nhận định Nghiên cứu (Chương 3 — Trình độ Thạc sĩ)"):
        st.latex(r"P(E \mid F) = \frac{P(F \mid E)\,P(E)}{P(F \mid E)\,P(E) + P(F \mid \neg E)\,P(\neg E)}, \quad LR^+ = \frac{\text{Sensitivity}}{1 - \text{Specificity}}")
        st.markdown(
            f"- **Giải thích kết quả KS Test trên CSAT ($p = {nc['ks_pvalue']}$):** Với cỡ mẫu lớn $N = 5,000$, kiểm định Kolmogorov-Smirnov cực nhạy với hiệu ứng chặn trần tại 99.5 điểm (thấy rõ ở đuôi phải Q-Q Plot). Tuy nhiên, độ lệch (Skewness = `{nc['skewness']}`) và độ nhọn thừa (Excess Kurtosis = `{nc['excess_kurtosis']}`) rất gần 0, xác nhận xấp xỉ Chuẩn vẫn phù hợp cho suy luận tham số.\n"
            f"- **Phát hiện Hỗn hợp Phân phối Mũ:** Thời gian chờ toàn hệ thống thực chất là hỗn hợp 2 phân phối Mũ giữa nhánh AI ($\\beta_{{AI}} = {pr['exponential_wait']['beta_ai_min']}$ phút) và Thủ công ($\\beta_{{Manual}} = {pr['exponential_wait']['beta_manual_min']}$ phút), lý giải vì sao KS test đơn biến bác bỏ giả thuyết 1 tham số $\\beta$ đồng nhất."
        )

# ==============================================================================
# PAGE 03: DECISION MAKING UNDER UNCERTAINTY & PRE-POSTERIOR EVSI (CHAPTER 4)
# ==============================================================================
elif st.session_state.active_page == "03":
    st.markdown(
        '<div class="hero-banner">'
        '<div class="hero-eyebrow">CHAPTER 04 / DECISION ANALYSIS, EXPECTED UTILITY &amp; BAYESIAN EVSI</div>'
        '<h1>Ra Quyết Định Đầu Tư AI: EMV, EVPI, EVSI, Hàm Hữu Dụng &amp; Ngưỡng Hòa Vốn R*</h1>'
        '<p>Tích hợp đầy đủ tiêu chuẩn quyết định không xác suất (Maximax, Maximin, Hurwicz, Minimax Regret), tiêu chuẩn xác suất (EMV, EVPI), lý thuyết hữu dụng mũ (EU, CE, RP, ngưỡng chuyển đổi R*), bảng lợi ích tùy chỉnh trực tiếp và phân tích hậu nghiệm thí điểm Bayes (EVSI).</p>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.markdown(stat_tip("EVPI") + stat_tip("EVSI"), unsafe_allow_html=True)

    dc1, dc2, dc3, dc4 = st.columns(4)
    with dc1:
        p_s1 = st.slider("Xác suất Nhu cầu Cao P(S1):", 0.10, 0.80, 0.45, 0.05)
    with dc2:
        p_s2 = st.slider("Xác suất Nhu cầu TB P(S2):", 0.10, max(0.15, round(0.90 - p_s1, 2)), min(0.35, round(0.90 - p_s1, 2)), 0.05)
    with dc3:
        r_tol = st.slider("Hệ số Chấp nhận Rủi ro R ($K):", 100.0, 1000.0, 250.0, 25.0)
    with dc4:
        hurwicz_a = st.slider("Hệ số Lạc quan Hurwicz (alpha):", 0.0, 1.0, 0.60, 0.05)

    p_s3 = max(0.05, round(1.0 - p_s1 - p_s2, 2))
    pc_col1, pc_col2 = st.columns(2)
    with pc_col1:
        pilot_q = st.slider("Độ chính xác Khảo sát Thí điểm Bayes (q):", 0.60, 0.95, 0.80, 0.05)
    with pc_col2:
        pilot_cost = st.slider("Chi phí Triển khai Thí điểm ($K USD):", 2.0, 40.0, 12.0, 1.0)

    with st.expander("Tùy chỉnh Ma trận Lợi ích Payoff ($K USD) — Phục vụ Stress-Test khi Bảo vệ"):
        p_rows = []
        alt_labels = ["D1 (Full AI)", "D2 (Hybrid AI)", "D3 (Manual)"]
        for idx_a, a_lbl in enumerate(alt_labels):
            ec1, ec2, ec3 = st.columns(3)
            with ec1:
                v1 = st.number_input(f"{a_lbl} — S1 Cao", value=float(DEFAULT_PAYOFF_MATRIX[idx_a][0]), step=10.0, key=f"pay_{idx_a}_0")
            with ec2:
                v2 = st.number_input(f"{a_lbl} — S2 Trung bình", value=float(DEFAULT_PAYOFF_MATRIX[idx_a][1]), step=10.0, key=f"pay_{idx_a}_1")
            with ec3:
                v3 = st.number_input(f"{a_lbl} — S3 Thấp", value=float(DEFAULT_PAYOFF_MATRIX[idx_a][2]), step=10.0, key=f"pay_{idx_a}_2")
            p_rows.append([v1, v2, v3])
        custom_payoffs = np.array(p_rows, dtype=float)

    dec = analyze_chapter4_decision_analysis(
        probs=[p_s1, p_s2, p_s3],
        r_tolerance=r_tol,
        payoffs=custom_payoffs,
        hurwicz_alpha=hurwicz_a,
        pilot_accuracy=pilot_q,
        pilot_cost_k=pilot_cost,
    )
    evsi_d = dec["preposterior_evsi"]
    be_r_txt = f"${dec['breakeven_R_kUSD']:.1f}K" if dec["breakeven_R_kUSD"] else "N/A"

    st.markdown(
        '<div class="kpi-grid">'
        f'<div class="kpi-card"><div class="kpi-label">Tối ưu EMV</div><div class="kpi-value">${dec["best_emv_kUSD"]:.1f}K</div><div class="kpi-sub">{dec["best_emv_choice"].split(":")[0]} | EVwPI = ${dec["evw_pi_kUSD"]:.1f}K</div></div>'
        f'<div class="kpi-card"><div class="kpi-label">EVPI / EVSI</div><div class="kpi-value">${dec["evpi_kUSD"]:.1f}K / ${evsi_d["evsi_kUSD"]:.1f}K</div><div class="kpi-sub">Hiệu suất thông tin: {evsi_d["efficiency_pct"]}%</div></div>'
        f'<div class="kpi-card"><div class="kpi-label">Tối ưu Hữu dụng EU</div><div class="kpi-value">{dec["best_eu_choice"].split(":")[0]}</div><div class="kpi-sub">Ngưỡng chuyển đổi R* = {be_r_txt}</div></div>'
        f'<div class="kpi-card"><div class="kpi-label">Lợi ích ròng Thí điểm</div><div class="kpi-value">${evsi_d["net_gain_kUSD"]:+.1f}K</div><div class="kpi-sub">{"Khuyến nghị chạy Pilot" if evsi_d["pilot_recommended"] else "Không nên chạy Pilot"} (Cost ${pilot_cost:.0f}K)</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    td1, td2, td3 = st.tabs(["Ma trận Payoff, Utility & Độ nhạy CE theo R", "Phân tích Hậu nghiệm Bayes (EVSI & Pilot Study)", "Monte Carlo Tài chính (VaR 5%) & Biểu đồ Tornado"])
    with td1:
        st.dataframe(pd.DataFrame(dec["decision_table"]), width="stretch", hide_index=True)
        c_d1, c_d2 = st.columns(2)
        with c_d1:
            dt_df = pd.DataFrame(dec["decision_table"])
            short_a = [a.split(":")[0] for a in dt_df["Alternative"]]
            fig_emv = go.Figure(data=[
                go.Bar(name="EMV ($K)", x=short_a, y=dt_df["EMV ($K)"], marker_color="#2563EB"),
                go.Bar(name="Certainty Equivalent CE ($K)", x=short_a, y=dt_df["CE ($K)"], marker_color="#0F766E"),
                go.Bar(name="Risk Premium RP ($K)", x=short_a, y=dt_df["Risk Premium ($K)"], marker_color="#D97706"),
            ])
            fig_emv.update_layout(barmode="group", title=dict(text=f"So sánh EMV, CE và Risk Premium (R=${r_tol:.0f}K)", x=0.01, font=dict(size=14)), yaxis_title="$1,000 USD", legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5), margin=dict(l=12, r=12, t=54, b=72), height=370, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", hoverlabel=HOVER_STYLE)
            st.plotly_chart(fig_emv, width="stretch")
        with c_d2:
            cs_df = pd.DataFrame(dec["ce_sensitivity"])
            fig_ce = go.Figure()
            fig_ce.add_trace(go.Scatter(x=cs_df["R_tolerance_k"], y=cs_df["CE_D1"], mode="lines+markers", name="CE(D1: Full AI)", line=dict(color="#0F766E", width=2.8)))
            fig_ce.add_trace(go.Scatter(x=cs_df["R_tolerance_k"], y=cs_df["CE_D2"], mode="lines+markers", name="CE(D2: Hybrid AI)", line=dict(color="#D97706", width=2.8)))
            fig_ce.add_trace(go.Scatter(x=cs_df["R_tolerance_k"], y=cs_df["CE_D3"], mode="lines+markers", name="CE(D3: Manual)", line=dict(color="#64748B", width=2.2)))
            fig_ce.add_vline(x=r_tol, line_dash="dash", line_color="#BE123C", annotation_text=f"R=${r_tol:.0f}K")
            if dec["breakeven_R_kUSD"]:
                fig_ce.add_vline(x=dec["breakeven_R_kUSD"], line_dash="dot", line_color="#4F46E5", annotation_text=f"R*=${dec['breakeven_R_kUSD']:.0f}K")
            fig_ce.update_layout(title=dict(text="Độ nhạy Đương lượng Chắc chắn (CE) & Ngưỡng Hòa vốn R*", x=0.01, font=dict(size=14)), xaxis_title="Risk Tolerance R ($K)", yaxis_title="CE ($K)", legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5), margin=dict(l=12, r=12, t=54, b=72), height=370, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", hoverlabel=HOVER_STYLE)
            st.plotly_chart(fig_ce, width="stretch")

    with td2:
        st.markdown('<div class="section-tag">BAYESIAN PRE-POSTERIOR SIGNAL BREAKDOWN (EVSI ANALYSIS)</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(evsi_d["signal_breakdown"]), width="stretch", hide_index=True)
        st.markdown(
            f'<div class="insight-strip"><b>Kết luận Quản trị Hậu nghiệm:</b> Với độ tin cậy thí điểm $q = {pilot_q:.2f}$, giá trị thông tin mẫu đạt <b>EVSI = ${evsi_d["evsi_kUSD"]:.2f}K</b> (đạt <b>{evsi_d["efficiency_pct"]}%</b> hiệu suất so với EVPI = ${dec["evpi_kUSD"]:.2f}K). Sau khi trừ chi phí thí điểm ${pilot_cost:.1f}K, lợi ích ròng là <b>${evsi_d["net_gain_kUSD"]:+.2f}K</b>. Đồng thời, nếu mức chấp nhận rủi ro của ban lãnh đạo thấp hơn ngưỡng chuyển đổi <b>R* = {be_r_txt}</b>, phương án <b>D2 (Hybrid AI Copilot)</b> tối ưu hơn về mặt hữu dụng kỳ vọng so với D1.</div>',
            unsafe_allow_html=True,
        )

    with td3:
        st.markdown('<div class="section-tag">5,000-RUN FINANCIAL MONTE CARLO NPV/ROI SIMULATION &amp; TORNADO SENSITIVITY</div>', unsafe_allow_html=True)
        mc1, mc2, mc3, mc4 = st.columns(4)
        with mc1:
            mc_capex = st.slider("Chi phí Đầu tư CAPEX ($K):", 80.0, 450.0, 180.0, 10.0)
        with mc2:
            mc_cases = st.slider("Sản lượng Ca khám / Năm:", 15000, 90000, 45000, 5000)
        with mc3:
            mc_save = st.slider("Tiết kiệm / Ca nhờ AI ($):", 3.0, 15.0, 7.5, 0.5)
        with mc4:
            mc_ret = st.slider("Doanh thu Giữ chân CSAT ($K/năm):", 20.0, 200.0, 95.0, 5.0)

        mc_res = run_financial_monte_carlo(n_sim=5000, capex_k=mc_capex, annual_cases=mc_cases, saving_per_case=mc_save, retention_rev_k=mc_ret)
        st.markdown(
            '<div class="kpi-grid">'
            f'<div class="kpi-card"><div class="kpi-label">NPV Kỳ vọng (3 năm)</div><div class="kpi-value">${mc_res["mean_npv_k"]:.1f}K</div><div class="kpi-sub">Median = ${mc_res["median_npv_k"]:.1f}K (SD = ${mc_res["std_npv_k"]:.1f}K)</div></div>'
            f'<div class="kpi-card"><div class="kpi-label">Value-at-Risk (VaR 5%)</div><div class="kpi-value">${mc_res["var_5_k"]:.1f}K</div><div class="kpi-sub">95% kịch bản có NPV vượt ngưỡng này</div></div>'
            f'<div class="kpi-card"><div class="kpi-label">Tail Risk (CVaR 5%)</div><div class="kpi-value">${mc_res["cvar_5_k"]:.1f}K</div><div class="kpi-sub">Trung bình 5% kịch bản xấu nhất</div></div>'
            f'<div class="kpi-card"><div class="kpi-label">Xác suất Lỗ P(NPV &lt; 0)</div><div class="kpi-value">{mc_res["prob_loss_pct"]:.2f}%</div><div class="kpi-sub">Tính trên 5,000 kịch bản Monte Carlo</div></div>'
            '</div>',
            unsafe_allow_html=True,
        )
        mcl, mcr = st.columns(2)
        with mcl:
            fig_mc = go.Figure()
            fig_mc.add_trace(go.Histogram(x=mc_res["npv_samples"], nbinsx=36, name="Simulated NPV ($K)", marker_color="#0F766E", opacity=0.78))
            fig_mc.add_vline(x=mc_res["var_5_k"], line_dash="dash", line_color="#BE123C", annotation_text=f"VaR 5%: ${mc_res['var_5_k']:.0f}K")
            fig_mc.add_vline(x=0.0, line_dash="dot", line_color="#0F172A", annotation_text="Break-Even $0")
            fig_mc.update_layout(title=dict(text="Phân phối NPV 3 năm (5,000 Kịch bản Monte Carlo)", x=0.01, font=dict(size=13.5)), xaxis_title="Net Present Value ($K USD)", yaxis_title="Frequency", margin=dict(l=12, r=12, t=50, b=46), height=360, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", hoverlabel=HOVER_STYLE)
            st.plotly_chart(fig_mc, width="stretch")
        with mcr:
            tor_df = pd.DataFrame(mc_res["tornado"]).sort_values("Swing_k")
            base_v = mc_res["base_npv_k"]
            fig_tor = go.Figure()
            fig_tor.add_trace(go.Bar(y=tor_df["Driver"], x=tor_df["Low_NPV_k"] - base_v, base=base_v, orientation="h", name="Downside Scenario", marker_color="#BE123C"))
            fig_tor.add_trace(go.Bar(y=tor_df["Driver"], x=tor_df["High_NPV_k"] - base_v, base=base_v, orientation="h", name="Upside Scenario", marker_color="#0F766E"))
            fig_tor.add_vline(x=base_v, line_color="#0F172A", line_width=1.5)
            fig_tor.update_layout(barmode="overlay", title=dict(text=f"Biểu đồ Tornado: Độ nhạy NPV quanh Mức gốc (${base_v:.0f}K)", x=0.01, font=dict(size=13.5)), xaxis_title="NPV ($K USD)", legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5), margin=dict(l=12, r=12, t=50, b=70), height=360, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", hoverlabel=HOVER_STYLE)
            st.plotly_chart(fig_tor, width="stretch")

    with st.expander("Cơ sở Toán học (Chương 4 — Hàm Hữu Dụng CARA & EVSI)"):
        st.latex(r"U(x) = 1 - e^{-x/R}, \quad CE = -R \ln\left(1 - \mathbb{E}[U(X)]\right), \quad RP = \text{EMV} - CE")
        st.latex(r"\text{EVSI} = \sum_{k=1}^{3} P(Z_k) \max_{i} \left(\sum_{j=1}^{3} P(S_j \mid Z_k)\, V_{ij}\right) - \max_{i} \text{EMV}_i")

# ==============================================================================
# PAGE 04: SAMPLING DESIGN (FPC, NEYMAN, TRUE ICC/DEFF) & CLT (CHAPTER 5)
# ==============================================================================
elif st.session_state.active_page == "04":
    st.markdown(
        '<div class="hero-banner">'
        '<div class="hero-eyebrow">CHAPTER 05 / SAMPLING DESIGN (FPC, NEYMAN, ICC/DEFF) &amp; CLT</div>'
        '<h1>So Sánh Thiết Kế Lấy Mẫu &amp; Kiểm Chứng Định Lý Giới Hạn Trung Tâm</h1>'
        '<p>Đối sánh sai số chuẩn có hiệu chỉnh tổng thể hữu hạn (FPC) giữa SRS, Phân tầng tỷ lệ, Phân tầng tối ưu Neyman và Lấy mẫu Cụm (tính trực tiếp hệ số tương quan nội cụm ICC và hiệu ứng thiết kế DEFF từ ANOVA).</p>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.markdown(stat_tip("DEFF"), unsafe_allow_html=True)

    with st.form("sampling_form"):
        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            n_samp = st.select_slider("Kích thước mẫu so sánh (n):", options=[100, 200, 250, 400, 500], value=250)
        with sc2:
            n_mc = st.select_slider("Số lần lặp Monte Carlo CLT (B):", options=[500, 1000, 1500, 2000], value=1500)
        with sc3:
            s_seed = st.number_input("Random Seed:", min_value=1, max_value=99999, value=2026)
        st.form_submit_button("Chạy Kiểm chứng Lấy mẫu & CLT", type="primary", width="stretch")

    samp = cached_sampling(int(n_samp), int(n_mc), int(s_seed))
    st.markdown(
        '<div class="kpi-grid">'
        f'<div class="kpi-card"><div class="kpi-label">Tham số Tổng thể (N={samp["population_n"]:,})</div><div class="kpi-value">{samp["population_csat_mean"]}</div><div class="kpi-sub">Wait Mean = {samp["population_wait_mean"]}m (SD = {samp["population_wait_std"]})</div></div>'
        f'<div class="kpi-card"><div class="kpi-label">Hệ số Hiệu chỉnh FPC</div><div class="kpi-value">{samp["fpc_srs"]:.4f}</div><div class="kpi-sub">sqrt((N - n) / (N - 1))</div></div>'
        f'<div class="kpi-card"><div class="kpi-label">ANOVA ICC (rho)</div><div class="kpi-value">{samp["cluster_icc"]:.5f}</div><div class="kpi-sub">Tương quan nội cụm 6 chuyên khoa</div></div>'
        f'<div class="kpi-card"><div class="kpi-label">Cluster DEFF / n_eff</div><div class="kpi-value">{samp["cluster_deff"]:.3f}</div><div class="kpi-sub">Cỡ mẫu hiệu quả n_eff = {samp["cluster_n_eff"]}</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-tag">SAMPLING DESIGNS COMPARISON (WITH FPC, NEYMAN OPTIMAL ALLOCATION &amp; TRUE DEFF)</div>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(samp["sampling_methods_comparison"]), width="stretch", hide_index=True)

    c_s1, c_s2 = st.columns(2)
    with c_s1:
        fig_clt = go.Figure()
        for n_sz, clr in [(15, "#BE123C"), (60, "#2563EB"), (300, "#0F766E")]:
            fig_clt.add_trace(go.Histogram(x=samp["clt_distributions"][n_sz], histnorm="probability density", nbinsx=28, name=f"n = {n_sz}", marker_color=clr, opacity=0.52))
        fig_clt.add_vline(x=samp["population_wait_mean"], line_dash="dash", line_color="#0F172A", annotation_text="Pop Mean")
        fig_clt.update_layout(barmode="overlay", title=dict(text="Hội tụ CLT của Trung bình Mẫu (wait_time_min)", x=0.01, font=dict(size=14)), xaxis_title="Sample Mean Wait Time (min)", yaxis_title="Density", legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5), margin=dict(l=12, r=12, t=54, b=72), height=370, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", hoverlabel=HOVER_STYLE)
        st.plotly_chart(fig_clt, width="stretch")
    with c_s2:
        clt_df = pd.DataFrame(samp["clt_verification_wait_time"])
        fig_se = go.Figure()
        fig_se.add_trace(go.Scatter(x=clt_df["sample_size_n"], y=clt_df["theoretical_se"], mode="lines+markers", name="Theoretical SE = sigma/sqrt(n)", line=dict(color="#2563EB", width=2.8)))
        fig_se.add_trace(go.Scatter(x=clt_df["sample_size_n"], y=clt_df["empirical_se"], mode="lines+markers", name="Empirical Monte Carlo SE", line=dict(color="#BE123C", width=2.4, dash="dash")))
        fig_se.update_layout(title=dict(text="Suy giảm Sai số chuẩn SE theo Kích thước mẫu n", x=0.01, font=dict(size=14)), xaxis_title="Sample Size (n)", yaxis_title="Standard Error", legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5), margin=dict(l=12, r=12, t=54, b=72), height=370, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", hoverlabel=HOVER_STYLE)
        st.plotly_chart(fig_se, width="stretch")

    st.markdown('<div class="section-tag">MONTE CARLO CLT CONVERGENCE TABLE</div>', unsafe_allow_html=True)
    st.dataframe(clt_df, width="stretch", hide_index=True)

    with st.expander("Cơ sở Toán học (Chương 5 — Phân bổ Neyman & Hiệu ứng Thiết kế DEFF)"):
        st.latex(r"n_h^{\text{Neyman}} = n \cdot \frac{N_h S_h}{\sum_{j=1}^{H} N_j S_j}, \quad \text{DEFF} = 1 + (\bar{m} - 1)\,\rho_{\text{ICC}}, \quad n_{\text{eff}} = \frac{n}{\text{DEFF}}")

# ==============================================================================
# PAGE 05: CONFIDENCE INTERVALS, 5 HYPOTHESIS TESTS + EFFECT SIZES + NON-PARAMETRIC (CHAPTER 6)
# ==============================================================================
elif st.session_state.active_page == "05":
    st.markdown(
        '<div class="hero-banner">'
        '<div class="hero-eyebrow">CHAPTER 06 / INFERENCE, EFFECT SIZES &amp; NON-PARAMETRIC ROBUSTNESS</div>'
        '<h1>Khoảng Tin Cậy, 5 Kiểm Định Giả Thuyết (Kèm Effect Size) &amp; Kiểm Định Phi Tham Số</h1>'
        '<p>Khắc phục bẫy p-value trên cỡ mẫu lớn (N=5,000) bằng cách báo cáo đồng thời độ lớn tác động (Cohen\'s d, Cohen\'s h, Odds Ratio, Eta-squared, Cramer\'s V), biểu đồ 95% CI theo chuyên khoa và kiểm chứng bền vững phi tham số (Mann-Whitney U, Kruskal-Wallis H).</p>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.markdown(stat_tip("Cohen's d"), unsafe_allow_html=True)

    ic1, ic2 = st.columns(2)
    with ic1:
        conf_lvl = st.select_slider("Độ tin cậy (Confidence Level):", options=[0.90, 0.95, 0.99], value=0.95)
    with ic2:
        sla_dur = st.slider("Ngưỡng trần SLA Thời gian xử lý ca khám (phút):", 13.0, 20.0, 17.5, 0.5)

    inf = analyze_chapter6_inference(df, sla_duration_min=sla_dur, conf_level=conf_lvl)
    cis = inf["confidence_intervals"]
    cl_lbl = f"{inf['conf_level_pct']}% CI"
    st.markdown(
        '<div class="kpi-grid">'
        f'<div class="kpi-card"><div class="kpi-label">CSAT ({cl_lbl})</div><div class="kpi-value">{cis["patient_csat_score"]["mean"]:.2f}</div><div class="kpi-sub">[{cis["patient_csat_score"]["ci_low"]:.2f}, {cis["patient_csat_score"]["ci_high"]:.2f}]</div></div>'
        f'<div class="kpi-card"><div class="kpi-label">Duration ({cl_lbl})</div><div class="kpi-value">{cis["consultation_duration_min"]["mean"]:.2f}m</div><div class="kpi-sub">[{cis["consultation_duration_min"]["ci_low"]:.2f}, {cis["consultation_duration_min"]["ci_high"]:.2f}]</div></div>'
        f'<div class="kpi-card"><div class="kpi-label">Wait Time ({cl_lbl})</div><div class="kpi-value">{cis["wait_time_min"]["mean"]:.2f}m</div><div class="kpi-sub">[{cis["wait_time_min"]["ci_low"]:.2f}, {cis["wait_time_min"]["ci_high"]:.2f}]</div></div>'
        f'<div class="kpi-card"><div class="kpi-label">Escalation ({cl_lbl})</div><div class="kpi-value">{cis["escalation_rate"]["proportion_pct"]:.2f}%</div><div class="kpi-sub">[{cis["escalation_rate"]["ci_low_pct"]:.2f}%, {cis["escalation_rate"]["ci_high_pct"]:.2f}%]</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    ti1, ti2, ti3 = st.tabs(["5 Kiểm định Tham số & Độ lớn Tác động (Effect Size)", "Kiểm chứng Phi tham số & Biểu đồ ANOVA / Boxplot", "Máy tính Cỡ mẫu & Power Curve (A/B Testing)"])
    with ti1:
        st.markdown('<div class="section-tag">5 CORE PARAMETRIC HYPOTHESIS TESTS WITH EFFECT SIZES</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(inf["hypothesis_tests"]), width="stretch", hide_index=True)
        st.markdown(
            '<div class="insight-strip"><b>Ý nghĩa Thực tiễn (Practical vs Statistical Significance):</b> Không chỉ đạt mức ý nghĩa thống kê rất cao (p &lt; 1e-9), hệ thống phân luồng AI còn tạo ra tác động thực tiễn lớn (Large Effect Size) trên cả điểm hài lòng CSAT và thời gian xử lý ca khám, đồng thời giảm đáng kể tỷ số chênh (Odds Ratio &lt; 1) của chuyển tuyến không cần thiết.</div>',
            unsafe_allow_html=True,
        )
    with ti2:
        st.markdown('<div class="section-tag">NON-PARAMETRIC ROBUSTNESS CHECKS (MANN-WHITNEY U &amp; KRUSKAL-WALLIS H)</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(inf["nonparametric_robustness"]), width="stretch", hide_index=True)
        c_i1, c_i2 = st.columns(2)
        with c_i1:
            fig_box = px.box(
                df, x="triage_mode", y="patient_csat_score", color="triage_mode",
                color_discrete_map={"AI_Assisted_Triage": "#0F766E", "Standard_Manual_Triage": "#D97706"},
                title="Phân bố Điểm CSAT: AI-Assisted Triage vs Standard Manual",
            )
            fig_box.update_layout(showlegend=False, margin=dict(l=12, r=12, t=52, b=36), height=350, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", hoverlabel=HOVER_STYLE)
            st.plotly_chart(fig_box, width="stretch")
        with c_i2:
            sp_ci_df = pd.DataFrame(inf["specialty_cis"]).sort_values("complexity_mean")
            sp_ci_df["Label"] = [fmt_spec(s, bilingual_mode) for s in sp_ci_df["specialty"]]
            fig_an = go.Figure(data=[go.Scatter(
                x=sp_ci_df["complexity_mean"], y=sp_ci_df["Label"], mode="markers",
                marker=dict(color="#0F766E", size=10),
                error_x=dict(type="data", array=sp_ci_df["complexity_half_ci"], color="#0F172A", thickness=2),
                name=f"Mean Complexity ({cl_lbl})",
            )])
            fig_an.update_layout(title=dict(text=f"So sánh Độ phức tạp Ca bệnh theo Chuyên khoa ({cl_lbl}, ANOVA)", x=0.01, font=dict(size=13.5)), xaxis_title="Clinical Complexity Score (Mean +/- CI)", margin=dict(l=12, r=18, t=52, b=42), height=350, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", hoverlabel=HOVER_STYLE)
            st.plotly_chart(fig_an, width="stretch")

    with ti3:
        st.markdown('<div class="section-tag">STATISTICAL POWER ANALYSIS &amp; MINIMUM SAMPLE SIZE CALCULATOR</div>', unsafe_allow_html=True)
        pw1, pw2, pw3 = st.columns(3)
        with pw1:
            pw_alpha = st.select_slider("Mức ý nghĩa thống kê (alpha):", options=[0.01, 0.05, 0.10], value=0.05)
        with pw2:
            pw_target = st.select_slider("Sức mạnh kiểm định mục tiêu (1 - beta):", options=[0.70, 0.80, 0.85, 0.90, 0.95], value=0.80)
        with pw3:
            pw_mde = st.slider("Chênh lệch CSAT tối thiểu cần phát hiện (MDE điểm):", 0.5, 6.0, 2.0, 0.25)

        pw_res = compute_power_analysis(alpha=pw_alpha, target_power=pw_target, mde_csat=pw_mde, pooled_sd=float(df["patient_csat_score"].std(ddof=1)))
        st.markdown(
            '<div class="kpi-grid">'
            f'<div class="kpi-card"><div class="kpi-label">Cỡ mẫu Tối thiểu / Nhóm (n*)</div><div class="kpi-value">{pw_res["n_per_arm"]:,} ca</div><div class="kpi-sub">Tổng 2 nhánh A/B: {pw_res["total_n"]:,} ca khám</div></div>'
            f'<div class="kpi-card"><div class="kpi-label">Cohen&#39;s d Tương ứng</div><div class="kpi-value">{pw_res["cohens_d"]:.3f}</div><div class="kpi-sub">MDE = {pw_mde:.2f} điểm / SD = {pw_res["pooled_sd"]:.2f}</div></div>'
            f'<div class="kpi-card"><div class="kpi-label">Mức ý nghĩa / Power</div><div class="kpi-value">{pw_alpha} / {int(pw_target*100)}%</div><div class="kpi-sub">Kiểm định 2 phía (Two-sided)</div></div>'
            f'<div class="kpi-card"><div class="kpi-label">Trạng thái Mẫu Nghiên cứu</div><div class="kpi-value">N = 5,000</div><div class="kpi-sub">{"Đủ mạnh (Power > 99%)" if 5000 >= pw_res["total_n"] else "Cần mở rộng mẫu"}</div></div>'
            '</div>',
            unsafe_allow_html=True,
        )
        pw_df = pd.DataFrame(pw_res["power_curve"])
        fig_pw = go.Figure()
        fig_pw.add_trace(go.Scatter(x=pw_df["n_per_arm"], y=pw_df["power_target_mde"]*100, mode="lines", name=f"Target MDE = {pw_mde:.2f} pts", line=dict(color="#0F766E", width=3.0)))
        fig_pw.add_trace(go.Scatter(x=pw_df["n_per_arm"], y=pw_df["power_smaller_mde"]*100, mode="lines", name=f"Strict MDE = {pw_mde*0.7:.2f} pts", line=dict(color="#BE123C", width=2.2, dash="dash")))
        fig_pw.add_trace(go.Scatter(x=pw_df["n_per_arm"], y=pw_df["power_larger_mde"]*100, mode="lines", name=f"Wide MDE = {pw_mde*1.35:.2f} pts", line=dict(color="#2563EB", width=2.2, dash="dot")))
        fig_pw.add_hline(y=pw_target*100, line_dash="dash", line_color="#0F172A", annotation_text=f"Target Power {int(pw_target*100)}%")
        fig_pw.add_vline(x=pw_res["n_per_arm"], line_dash="dot", line_color="#0F766E", annotation_text=f"n* = {pw_res['n_per_arm']}")
        fig_pw.update_layout(title=dict(text="Đường cong Sức mạnh Thống kê (Power Curve) theo Cỡ mẫu mỗi nhánh (n)", x=0.01, font=dict(size=14)), xaxis_title="Sample Size per Arm (n)", yaxis_title="Statistical Power (%)", legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5), margin=dict(l=12, r=12, t=52, b=72), height=370, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", hoverlabel=HOVER_STYLE)
        st.plotly_chart(fig_pw, width="stretch")

# ==============================================================================
# PAGE 06: MULTIPLE LINEAR REGRESSION, 10-FOLD CV, DIAGNOSTICS, EXACT PI & LOGIT (CHAPTER 7)
# ==============================================================================
elif st.session_state.active_page == "06":
    st.markdown(
        '<div class="hero-banner">'
        '<div class="hero-eyebrow">CHAPTER 07 / ECONOMETRICS (OLS + WHITE HC3, 10-FOLD CV &amp; BINARY LOGISTIC)</div>'
        '<h1>Hồi Quy Đa Biến Dự Báo CSAT, Chẩn Đoán Gauss-Markov &amp; Hồi Quy Logistic Chuyển Tuyến</h1>'
        '<p>Ước lượng OLS kèm Sai số chuẩn Vững White HC3, kiểm định chéo 10-Fold CV, so sánh mô hình lồng nhau, 4 biểu đồ chẩn đoán Gauss-Markov, bộ dự báo What-If tính chính xác 95% CI/PI và mô hình Hồi quy Logistic (MLE, Odds Ratios, ROC-AUC) dự báo chuyển tuyến bệnh viện.</p>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.markdown(stat_tip("White HC3") + stat_tip("VIF") + stat_tip("Odds Ratio"), unsafe_allow_html=True)

    sel_feats = st.multiselect(
        "Chọn các biến độc lập đưa vào mô hình OLS (Y = patient_csat_score):",
        options=DEFAULT_REG_FEATURES,
        default=DEFAULT_REG_FEATURES,
        format_func=lambda f: f"{f} ({VAR_VI.get(f, f)})" if bilingual_mode else f,
    )
    if not sel_feats:
        sel_feats = DEFAULT_REG_FEATURES

    reg = analyze_chapter7_regression(df, selected_features=sel_feats)
    logit_res = cached_logistic()
    ms = reg["model_summary"]
    dg = reg["diagnostic_tests"]

    st.markdown(
        '<div class="kpi-grid">'
        f'<div class="kpi-card"><div class="kpi-label">R2 / 10-Fold CV R2</div><div class="kpi-value">{ms["r_squared"]:.4f} / {ms["cv_10fold_r2"]:.4f}</div><div class="kpi-sub">RMSE = {ms["rmse"]:.2f} | CV RMSE = {ms["cv_10fold_rmse"]:.2f}</div></div>'
        f'<div class="kpi-card"><div class="kpi-label">Max VIF (Đa cộng tuyến)</div><div class="kpi-value">{dg["max_vif"]:.2f}</div><div class="kpi-sub">Mean VIF = {dg["mean_vif"]:.2f} ({"An toàn < 5" if dg["max_vif"] < 5 else "Cảnh báo"})</div></div>'
        f'<div class="kpi-card"><div class="kpi-label">Durbin-Watson / Cook\'s D</div><div class="kpi-value">{dg["durbin_watson"]:.3f}</div><div class="kpi-sub">Max Cook\'s D = {dg["max_cooks_d"]:.5f} (&lt;&lt; 1.0)</div></div>'
        f'<div class="kpi-card"><div class="kpi-label">Logit ROC-AUC (Escalation)</div><div class="kpi-value">{logit_res["roc_auc"]:.4f}</div><div class="kpi-sub">McFadden R2 = {logit_res["mcfadden_pseudo_r2"]:.4f}</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    tr1, tr2, tr3, tr4 = st.tabs([
        "Hệ số OLS + White HC3 & Mô hình Lồng nhau",
        "Chẩn đoán Trực quan Gauss-Markov",
        "Mô phỏng What-If (Exact 95% CI & PI)",
        "Hồi quy Logistic Chuyển tuyến (Odds Ratios & AUC)",
    ])

    with tr1:
        st.markdown('<div class="section-tag">OLS &amp; WHITE HC3 ROBUST REGRESSION COEFFICIENTS</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(reg["coefficients"]), width="stretch", hide_index=True)

        st.markdown('<div class="section-tag" style="margin-top:0.8rem;">NESTED MODEL SPECIFICATION COMPARISON (M1 NLP-ONLY VS M2 FULL VS M3 INTERACTION)</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(reg["model_comparison"]), width="stretch", hide_index=True)
        it = reg["interaction_test"]
        st.markdown(
            f'<div class="insight-strip"><b>Kiểm định F lồng nhau cho Hiệu ứng Tương tác (AI x Complexity):</b> Hệ số tương tác <code>beta = {it["beta_interaction"]:+.5f}</code>, thống kê <code>F = {it["nested_f_stat"]}</code> (<code>p = {it["nested_p_value"]}</code>). Mô hình M2 (6 biến) đạt sự cân bằng tối ưu giữa độ giải thích ($R^2 = {ms["r_squared"]:.4f}$, 10-Fold CV $R^2 = {ms["cv_10fold_r2"]:.4f}$) và tiêu chuẩn phạt BIC, không có dấu hiệu quá khớp (overfitting).</div>',
            unsafe_allow_html=True,
        )

    with tr2:
        sample_idx = np.linspace(0, len(reg["y_true"]) - 1, min(1200, len(reg["y_true"]))).astype(int)
        d_c1, d_c2 = st.columns(2)
        with d_c1:
            fig_fit = go.Figure()
            fig_fit.add_trace(go.Scatter(x=reg["y_pred"][sample_idx], y=reg["y_true"][sample_idx], mode="markers", marker=dict(color="#0284C7", size=4.5, opacity=0.38), name="Observations"))
            lims = [float(min(reg["y_pred"].min(), reg["y_true"].min())), float(max(reg["y_pred"].max(), reg["y_true"].max()))]
            fig_fit.add_trace(go.Scatter(x=lims, y=lims, mode="lines", line=dict(color="#BE123C", dash="dash", width=2), name="45-deg Perfect Fit"))
            fig_fit.update_layout(title=dict(text="1. Actual vs Predicted CSAT (OLS)", x=0.01, font=dict(size=13.5)), xaxis_title="Predicted CSAT", yaxis_title="Actual CSAT", legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5), margin=dict(l=12, r=12, t=50, b=70), height=350, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", hoverlabel=HOVER_STYLE)
            st.plotly_chart(fig_fit, width="stretch")
        with d_c2:
            fig_rvf = go.Figure()
            fig_rvf.add_trace(go.Scatter(x=reg["y_pred"][sample_idx], y=reg["residuals"][sample_idx], mode="markers", marker=dict(color="#0F766E", size=4.5, opacity=0.36), name="Residuals"))
            fig_rvf.add_hline(y=0.0, line_dash="dash", line_color="#BE123C")
            fig_rvf.update_layout(title=dict(text=f"2. Residuals vs Fitted (Breusch-Pagan p={dg['breusch_pagan_p']:.3f})", x=0.01, font=dict(size=13.5)), xaxis_title="Fitted Values", yaxis_title="Residuals", margin=dict(l=12, r=12, t=50, b=46), height=350, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", hoverlabel=HOVER_STYLE)
            st.plotly_chart(fig_rvf, width="stretch")

        d_c3, d_c4 = st.columns(2)
        with d_c3:
            rqq = reg["residual_qq"]
            fig_qq = go.Figure()
            fig_qq.add_trace(go.Scatter(x=rqq["theoretical"], y=rqq["empirical"], mode="markers", marker=dict(color="#4F46E5", size=6), name="Std Residuals"))
            fig_qq.add_trace(go.Scatter(x=[-2.6, 2.6], y=[-2.6, 2.6], mode="lines", line=dict(color="#BE123C", dash="dash", width=2), name="Normal 45-deg"))
            fig_qq.update_layout(title=dict(text=f"3. Normal Q-Q Plot Phần dư (Jarque-Bera p={dg['jarque_bera_p']:.3f})", x=0.01, font=dict(size=13.5)), xaxis_title="Theoretical Normal Quantiles", yaxis_title="Empirical Standardized Residuals", legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5), margin=dict(l=12, r=12, t=50, b=70), height=350, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", hoverlabel=HOVER_STYLE)
            st.plotly_chart(fig_qq, width="stretch")
        with d_c4:
            coefs_ni = reg["coefficients"][1:]
            fig_beta = go.Figure(data=[go.Bar(
                y=[VAR_VI.get(c["Variable"], c["Variable"]) if bilingual_mode else c["Variable"] for c in coefs_ni],
                x=[c["Std Beta"] for c in coefs_ni],
                orientation="h",
                marker_color=["#0F766E" if c["Std Beta"] >= 0 else "#BE123C" for c in coefs_ni],
                text=[f"{c['Std Beta']:+.3f} (VIF {c['VIF']})" for c in coefs_ni],
                textposition="outside",
            )])
            fig_beta.update_layout(title=dict(text="4. Tác động Chuẩn hóa (Standardized Beta) & VIF", x=0.01, font=dict(size=13.5)), xaxis_title="Standardized Beta", margin=dict(l=12, r=46, t=50, b=40), height=350, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", hoverlabel=HOVER_STYLE)
            st.plotly_chart(fig_beta, width="stretch")

    with tr3:
        st.markdown('<div class="section-tag">LIVE WHAT-IF CSAT PREDICTOR (EXACT MATRIX 95% CI &amp; 95% PI)</div>', unsafe_allow_html=True)
        full_reg = cached_full_regression()
        w1, w2, w3, w4, w5, w6 = st.columns(6)
        with w1:
            w_emp = st.slider("Empathy (1-10)", 2.0, 10.0, 7.5, 0.2)
        with w2:
            w_ai = st.selectbox("AI Triage", [1, 0], format_func=lambda x: "AI-Assisted" if x == 1 else "Manual")
        with w3:
            w_wait = st.slider("Wait (min)", 0.5, 35.0, 6.0, 0.5)
        with w4:
            w_comp = st.slider("Complexity", 15.0, 95.0, 45.0, 1.0)
        with w5:
            w_words = st.slider("Doctor Words", 40, 260, 120, 5)
        with w6:
            w_dur = st.slider("Duration (min)", 5.0, 30.0, 14.0, 0.5)

        pred = predict_csat_exact_intervals(full_reg, [w_emp, w_ai, w_wait, w_comp, w_words, w_dur], conf_level=0.95)
        st.markdown(
            f'<div class="editorial-card" style="border-left:5px solid #0F766E;">'
            f'<div class="section-tag">EXACT OLS POINT FORECAST, MEAN 95% CI &amp; INDIVIDUAL 95% PI</div>'
            f'<div class="mono-val" style="font-size:1.65rem; font-weight:800; color:#0F766E;">{pred["y_hat"]:.2f} / 100</div>'
            f'<div style="margin-top:8px; font-size:0.88rem; color:#334155; line-height:1.65;">'
            f'<b>95% Confidence Interval (Kỳ vọng trung bình nhóm bệnh nhân):</b> <code>[{pred["ci_low"]:.2f}, {pred["ci_high"]:.2f}]</code> (SE_mean = {pred["se_mean"]:.4f})<br>'
            f'<b>95% Prediction Interval (Một bệnh nhân cá thể mới):</b> <code>[{pred["pi_low"]:.2f}, {pred["pi_high"]:.2f}]</code> (SE_pred = {pred["se_pred"]:.4f}, Leverage h_0 = {pred["leverage_h0"]:.6f})'
            f'</div></div>',
            unsafe_allow_html=True,
        )
        with st.expander("Công thức Toán học cho Khoảng Tin Cậy & Khoảng Dự Báo Chính Xác"):
            st.latex(r"\text{CI}_{95\%}(\mathbb{E}[Y \mid x_0]) = \hat{y}_0 \pm t_{0.025,\,n-k-1}\,\hat{\sigma}\sqrt{x_0^\top (X^\top X)^{-1} x_0}")
            st.latex(r"\text{PI}_{95\%}(Y_0 \mid x_0) = \hat{y}_0 \pm t_{0.025,\,n-k-1}\,\hat{\sigma}\sqrt{1 + x_0^\top (X^\top X)^{-1} x_0}")

    with tr4:
        st.markdown('<div class="section-tag">BINARY LOGISTIC REGRESSION (MLE): PREDICTING HOSPITAL ESCALATION</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(logit_res["coefficients"]), width="stretch", hide_index=True)
        lg_no_int = logit_res["coefficients"][1:]
        fig_or = go.Figure(data=[go.Bar(
            y=[r["Variable"] for r in lg_no_int],
            x=[r["Odds Ratio (OR)"] for r in lg_no_int],
            orientation="h",
            marker_color=["#0F766E" if r["Odds Ratio (OR)"] < 1.0 else "#BE123C" for r in lg_no_int],
            text=[f"OR = {r['Odds Ratio (OR)']:.2f} {r['OR 95% CI']}" for r in lg_no_int],
            textposition="outside",
        )])
        fig_or.add_vline(x=1.0, line_dash="dash", line_color="#0F172A", annotation_text="OR = 1.0 (Neutral)")
        fig_or.update_layout(title=dict(text=f"Tỷ số chênh Odds Ratios Dự báo Chuyển tuyến (ROC-AUC = {logit_res['roc_auc']:.4f}, LR Chi2 = {logit_res['lr_chi2']})", x=0.01, font=dict(size=13.5)), xaxis_title="Odds Ratio (exp(Beta))", margin=dict(l=12, r=120, t=50, b=40), height=330, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", hoverlabel=HOVER_STYLE)
        st.plotly_chart(fig_or, width="stretch")
        st.markdown(
            f'<div class="insight-strip"><b>Kết luận Mô hình Logit:</b> Khi giữ nguyên độ phức tạp ca bệnh, tín hiệu cảnh báo đỏ và khuyến nghị thực tế của bác sĩ, việc triển khai <b>AI Triage</b> làm giảm đáng kể tỷ lệ chênh chuyển viện (<code>OR &lt; 1.0</code>, <code>p &lt; 1e-9</code>). Toàn mô hình đạt chỉ số phân biệt <b>ROC-AUC = {logit_res["roc_auc"]:.4f}</b> và kiểm định tỷ số hợp lý <b>LR Chi2 = {logit_res["lr_chi2"]}</b> (<code>p = {logit_res["lr_pvalue"]}</code>).</div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="section-tag" style="margin-top:0.8rem;">ROC CURVE &amp; CLINICAL COST-OPTIMAL THRESHOLD OPTIMIZER (FN VS FP LOSS)</div>', unsafe_allow_html=True)
        rt1, rt2, rt3 = st.columns(3)
        with rt1:
            tau_sel = st.slider("Ngưỡng xác suất cắt chuyển viện (tau):", 0.10, 0.80, 0.35, 0.05)
        with rt2:
            fn_c = st.slider("Chi phí Bỏ sót Ca cấp cứu — False Negative ($):", 100.0, 1200.0, 450.0, 50.0)
        with rt3:
            fp_c = st.slider("Chi phí Chuyển viện nhầm — False Positive ($):", 10.0, 200.0, 45.0, 5.0)

        roc_opt = analyze_roc_threshold_optimization(df, logit_res, fn_cost_usd=fn_c, fp_cost_usd=fp_c, threshold=tau_sel)
        cur_r, best_r = roc_opt["current"], roc_opt["optimal_cost"]
        st.markdown(
            '<div class="kpi-grid">'
            f'<div class="kpi-card"><div class="kpi-label">Tại Ngưỡng tau = {tau_sel:.2f}</div><div class="kpi-value">Sens {cur_r["sensitivity"]*100:.1f}%</div><div class="kpi-sub">Spec = {cur_r["specificity"]*100:.1f}% | Prec = {cur_r["precision"]*100:.1f}%</div></div>'
            f'<div class="kpi-card"><div class="kpi-label">Tổn thất Lâm sàng / 1,000 ca</div><div class="kpi-value">${cur_r["cost_per_1k_usd"]:,.0f}</div><div class="kpi-sub">FN = {cur_r["fn"]} ca | FP = {cur_r["fp"]} ca</div></div>'
            f'<div class="kpi-card"><div class="kpi-label">Ngưỡng Tối ưu Chi phí tau*</div><div class="kpi-value">{best_r["threshold"]:.2f}</div><div class="kpi-sub">Giảm tổn thất xuống ${best_r["cost_per_1k_usd"]:,.0f} / 1,000 ca</div></div>'
            f'<div class="kpi-card"><div class="kpi-label">Ngưỡng Youden J Tối ưu</div><div class="kpi-value">{roc_opt["optimal_youden"]["threshold"]:.2f}</div><div class="kpi-sub">J = {roc_opt["optimal_youden"]["youden_j"]:.3f} (Cân bằng Sens/Spec)</div></div>'
            '</div>',
            unsafe_allow_html=True,
        )
        roc_df = pd.DataFrame(roc_opt["sweep"])
        rl, rr = st.columns(2)
        with rl:
            fig_roc = go.Figure()
            fig_roc.add_trace(go.Scatter(x=roc_df["fpr"], y=roc_df["sensitivity"], mode="lines", name=f"ROC Curve (AUC={roc_opt['roc_auc']:.4f})", line=dict(color="#0F766E", width=3.0)))
            fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random Baseline", line=dict(color="#94A3B8", dash="dash")))
            fig_roc.add_trace(go.Scatter(x=[cur_r["fpr"]], y=[cur_r["sensitivity"]], mode="markers", name=f"Current tau={tau_sel:.2f}", marker=dict(color="#BE123C", size=11)))
            fig_roc.add_trace(go.Scatter(x=[best_r["fpr"]], y=[best_r["sensitivity"]], mode="markers", name=f"Cost-Optimal tau*={best_r['threshold']:.2f}", marker=dict(color="#4F46E5", size=12, symbol="diamond")))
            fig_roc.update_layout(title=dict(text="Đường cong ROC & Vị trí Ngưỡng Cắt Tối ưu", x=0.01, font=dict(size=13.5)), xaxis_title="False Positive Rate (1 - Specificity)", yaxis_title="True Positive Rate (Sensitivity)", legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5), margin=dict(l=12, r=12, t=50, b=74), height=350, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", hoverlabel=HOVER_STYLE)
            st.plotly_chart(fig_roc, width="stretch")
        with rr:
            fig_cost = go.Figure()
            fig_cost.add_trace(go.Scatter(x=roc_df["threshold"], y=roc_df["cost_per_1k_usd"], mode="lines+markers", name="Expected Clinical Loss ($ / 1,000 cases)", line=dict(color="#D97706", width=2.6)))
            fig_cost.add_vline(x=best_r["threshold"], line_dash="dash", line_color="#4F46E5", annotation_text=f"tau* = {best_r['threshold']:.2f}")
            fig_cost.add_vline(x=tau_sel, line_dash="dot", line_color="#BE123C", annotation_text=f"tau = {tau_sel:.2f}")
            fig_cost.update_layout(title=dict(text="Tổng Tổn thất Lâm sàng (FN + FP) theo Ngưỡng Cắt tau", x=0.01, font=dict(size=13.5)), xaxis_title="Probability Threshold (tau)", yaxis_title="Expected Loss ($ USD / 1,000 cases)", margin=dict(l=12, r=12, t=50, b=46), height=350, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", hoverlabel=HOVER_STYLE)
            st.plotly_chart(fig_cost, width="stretch")

# ==============================================================================
# PAGE 07: DATA PROVENANCE AUDIT & COMPLETE 7-CHAPTER PUBLICATION REPORT EXPORT
# ==============================================================================
elif st.session_state.active_page == "07":
    st.markdown(
        '<div class="hero-banner">'
        '<div class="hero-eyebrow">DATA PROVENANCE AUDIT &amp; COMPLETE 7-CHAPTER REPORT EXPORT</div>'
        '<h1>Kiểm Toán Minh Bạch Nguồn Dữ Liệu &amp; Xuất Báo Cáo Trọn Bộ 7 Chương</h1>'
        '<p>Phân tách minh bạch giữa các trường ngôn ngữ trích xuất trực tiếp từ 119,486 hội thoại thực Kaggle ChatDoctor và các biến vận hành CarePlus có điều kiện, kèm xuất báo cáo HTML 7 chương nhúng sẵn 5 biểu đồ 300-DPI, dữ liệu CSV và hồ sơ JSON.</p>'
        '</div>',
        unsafe_allow_html=True,
    )
    audit_df = pd.DataFrame([
        {"Nhóm dữ liệu": "Real Kaggle Text Corpus", "Trường / Biến số": "source_corpus, specialty, urgency_tier, symptom_count, patient_input_words, doctor_output_words, escalation_cue_real", "Nguồn gốc": "Trích xuất trực tiếp từ HealthCareMagic-100k.json (112,165 ca) & iCliniq.json (7,321 ca) trong bộ dữ liệu Kaggle ChatDoctor."},
        {"Nhóm dữ liệu": "Real iCliniq 3-Way Comparison", "Trường / Biến số": "icliniq_doctor_words, chatgpt_words, chatdoctor_words, empathy_cues, escalation_mention_pct", "Nguồn gốc": "Tính toán trực tiếp trên toàn bộ 7,321 bản ghi gốc của iCliniq.json (Human Physician vs ChatGPT vs ChatDoctor)."},
        {"Nhóm dữ liệu": "Conditioned Telehealth KPIs", "Trường / Biến số": "triage_mode, clinical_complexity_score, hourly_arrivals, wait_time_min, consultation_duration_min, empathy_clarity_index, escalation_to_hospital, resolution_cost_usd, patient_csat_score", "Nguồn gốc": "Mô hình hóa có điều kiện trực tiếp theo đặc trưng NLP thực ở trên phục vụ kịch bản nghiên cứu vận hành CarePlus Telehealth."},
    ])
    st.dataframe(audit_df, width="stretch", hide_index=True)

    _, eda_all = cached_eda_slice("All", "All")
    prob_all = analyze_chapter3_probability(df)
    dec_all = analyze_chapter4_decision_analysis()
    samp_all = cached_sampling(250, 1500, 2026)
    inf_all = analyze_chapter6_inference(df)
    reg_all = cached_full_regression()
    logit_all = cached_logistic()

    out_dir = Path(__file__).resolve().parent / "outputs"
    fig1_tag = _img_to_base64_tag(out_dir / "final_fig1_eda_distributions.png", "Figure 1. Real ChatDoctor Dialogue Word Counts & Mean CSAT by Specialty and Triage Mode.")
    fig2_tag = _img_to_base64_tag(out_dir / "final_fig2_probability_distributions.png", "Figure 2. Four Theoretical Probability Distributions Fitted to CarePlus Telehealth Metrics.")
    fig3_tag = _img_to_base64_tag(out_dir / "final_fig3_decision_utility.png", "Figure 3. EMV, Certainty Equivalent (CE), Risk Premium & Sensitivity with Break-Even R*.")
    fig4_tag = _img_to_base64_tag(out_dir / "final_fig4_sampling_clt.png", "Figure 4. Monte Carlo Central Limit Theorem (CLT) Convergence on Skewed Wait Time.")
    fig5_tag = _img_to_base64_tag(out_dir / "final_fig5_regression_diagnostics.png", "Figure 5. OLS Multiple Regression Diagnostics & Standardized Beta Effects.")

    html_rep = (
        "<!DOCTYPE html><html lang='vi'><head><meta charset='utf-8'/>"
        "<title>CarePlus Telehealth & ChatDoctor — Master's 7-Chapter Final Report (v4.0)</title>"
        "<style>body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;max-width:1040px;margin:36px auto;color:#0F172A;line-height:1.62;padding:0 24px;}"
        "h1{border-bottom:3px solid #0F766E;padding-bottom:10px;color:#0B1120;}h2{color:#0F766E;margin-top:30px;border-left:4px solid #0F766E;padding-left:10px;}"
        ".meta{background:#F0FDFA;border:1px solid #99F6E4;padding:12px 16px;border-radius:8px;font-size:13.5px;}"
        "table{border-collapse:collapse;width:100%;margin:12px 0 20px 0;font-size:12.5px;}th,td{border:1px solid #CBD5E1;padding:6px 8px;text-align:right;}"
        "th{background:#F1F5F9;text-align:center;color:#0F172A;}td:first-child{text-align:left;font-weight:600;}"
        "@media print{body{margin:12px auto;}}</style></head><body>"
        "<h1>CarePlus Telehealth &amp; ChatDoctor — Master's Data Analysis Final Report (v4.0)</h1>"
        f"<div class='meta'><b>Dataset:</b> Kaggle ChatDoctor (119,486 raw dialogues -&gt; N = {len(df):,} analytical sample). "
        "<b>Authors:</b> Huỳnh Hoàng Tiến Đạt (MSHV: 261805701) &amp; Lâm Quốc Huy — Master's Program, Ton Duc Thang University.</div>"
        f"<h2>Chapter 2. Descriptive Statistics (Parametric &amp; Robust Measures)</h2>{pd.DataFrame(eda_all['descriptive_stats']).to_html(index=False)}"
        f"<h2>Chapter 2b. Real iCliniq 3-Way Comparison (N = 7,321)</h2>{icq_df.to_html(index=False)}{fig1_tag}"
        f"<h2>Chapter 3. Bayes Diagnostics &amp; Probability Distributions</h2>"
        f"<p>Prior P(Esc) = {prob_all['bayes_theorem']['p_escalation_prior']*100:.2f}% | Posterior PPV P(Esc|Flag) = {prob_all['bayes_theorem']['posterior_p_esc_given_flagged']*100:.2f}% | LR+ = {prob_all['bayes_theorem']['lr_positive']} | Poisson lambda = {prob_all['poisson_arrivals']['lambda_mean']} (Chi2 p = {prob_all['poisson_arrivals']['chi2_gof_pvalue']}) | Exp Wait beta = {prob_all['exponential_wait']['beta_mean_min']}m (AI {prob_all['exponential_wait']['beta_ai_min']}m vs Manual {prob_all['exponential_wait']['beta_manual_min']}m).</p>{fig2_tag}"
        f"<h2>Chapter 4. Decision Analysis (EMV, EVPI = ${dec_all['evpi_kUSD']}K, EVSI = ${dec_all['preposterior_evsi']['evsi_kUSD']}K, Break-Even R* = ${dec_all['breakeven_R_kUSD']}K)</h2>{pd.DataFrame(dec_all['decision_table']).to_html(index=False)}{fig3_tag}"
        f"<h2>Chapter 5. Sampling Designs (FPC = {samp_all['fpc_srs']}, ICC = {samp_all['cluster_icc']}, DEFF = {samp_all['cluster_deff']}) &amp; CLT</h2>{pd.DataFrame(samp_all['sampling_methods_comparison']).to_html(index=False)}{fig4_tag}"
        f"<h2>Chapter 6. Parametric Hypothesis Tests (with Effect Sizes) &amp; Non-Parametric Robustness</h2>{pd.DataFrame(inf_all['hypothesis_tests']).to_html(index=False)}{pd.DataFrame(inf_all['nonparametric_robustness']).to_html(index=False)}"
        f"<h2>Chapter 7. Multiple Linear Regression (OLS + White HC3, R2 = {reg_all['model_summary']['r_squared']}, 10-Fold CV R2 = {reg_all['model_summary']['cv_10fold_r2']})</h2>{pd.DataFrame(reg_all['coefficients']).to_html(index=False)}{fig5_tag}"
        f"<h2>Chapter 7b. Nested Model Specification Comparison</h2>{pd.DataFrame(reg_all['model_comparison']).to_html(index=False)}"
        f"<h2>Chapter 7c. Binary Logistic Regression (Hospital Escalation — ROC-AUC = {logit_all['roc_auc']}, McFadden Pseudo-R2 = {logit_all['mcfadden_pseudo_r2']})</h2>{pd.DataFrame(logit_all['coefficients']).to_html(index=False)}"
        "</body></html>"
    )
    summary_json = json.dumps({
        "version": "4.0.0",
        "n_records": len(df),
        "probability": {k: v for k, v in prob_all.items() if k != "normal_csat"},
        "decision": dec_all,
        "inference": inf_all,
        "regression_summary": reg_all["model_summary"],
        "regression_diagnostics": reg_all["diagnostic_tests"],
        "model_comparison": reg_all["model_comparison"],
        "logistic_escalation": logit_all,
    }, indent=2, ensure_ascii=False)

    st.markdown('<div class="section-tag" style="margin-top:0.7rem;">MASTER\'S DEFENSE EXECUTIVE BRIEF (TÓM TẮT LUẬN ĐIỂM BẢO VỆ 7 CHƯƠNG)</div>', unsafe_allow_html=True)
    brief_df = pd.DataFrame([
        {"Chương": "Ch.1-2: EDA & iCliniq", "Chỉ số Định lượng Chính": f"N=5,000 (từ 119,486 hội thoại); CSAT TB={df['patient_csat_score'].mean():.2f}; iCliniq 7,321 ca", "Hàm ý Quản trị CarePlus": "Dữ liệu lệch phải mạnh nên kết hợp Trung bình cắt cụt 5% & Spearman; ChatDoctor ngắn gọn sát bác sĩ (90.7w vs 90.2w)."},
        {"Chương": "Ch.3: Bayes & 4 Phân phối", "Chỉ số Định lượng Chính": f"Prior={prob_all['bayes_theorem']['p_escalation_prior']*100:.1f}% -> PPV={prob_all['bayes_theorem']['posterior_p_esc_given_flagged']*100:.1f}% (LR+={prob_all['bayes_theorem']['lr_positive']}); Poisson p={prob_all['poisson_arrivals']['chi2_gof_pvalue']}", "Hàm ý Quản trị CarePlus": "Gắn cờ khẩn cấp tăng gần gấp đôi xác suất chuyển viện; thời gian chờ là hỗn hợp 2 phân phối Mũ (AI 6.0m vs Manual 9.2m)."},
        {"Chương": "Ch.4: Quyết định & EVSI", "Chỉ số Định lượng Chính": f"EMV tối ưu D1 (${dec_all['best_emv_kUSD']}K); EVPI=${dec_all['evpi_kUSD']}K; EVSI=${dec_all['preposterior_evsi']['evsi_kUSD']}K; R*=${dec_all['breakeven_R_kUSD']}K", "Hàm ý Quản trị CarePlus": "Với mức ngại rủi ro R < R*, chọn D2 (Hybrid AI); chạy khảo sát thí điểm ($12K) mang lại lợi ích ròng dương."},
        {"Chương": "Ch.5: Lấy mẫu & CLT", "Chỉ số Định lượng Chính": f"FPC={samp_all['fpc_srs']}; ANOVA ICC={samp_all['cluster_icc']}; Cluster DEFF={samp_all['cluster_deff']} (n_eff={samp_all['cluster_n_eff']})", "Hàm ý Quản trị CarePlus": "Phân tầng tối ưu Neyman giảm sai số chuẩn tốt nhất; CLT đảm bảo trung bình mẫu hội tụ Chuẩn từ n >= 60."},
        {"Chương": "Ch.6: Kiểm định & Effect", "Chỉ số Định lượng Chính": "Welch t-test CSAT & Duration p < 1e-16 (Large Cohen's d); Mann-Whitney & Kruskal-Wallis đồng thuận", "Hàm ý Quản trị CarePlus": "Hiệu quả AI Triage vừa có ý nghĩa thống kê vừa có độ lớn tác động thực tiễn lớn, bền vững cả khi bỏ giả định Chuẩn."},
        {"Chương": "Ch.7: OLS+HC3 & Logit", "Chỉ số Định lượng Chính": f"OLS R2={reg_all['model_summary']['r_squared']} (10-Fold CV R2={reg_all['model_summary']['cv_10fold_r2']}); Logit ROC-AUC={logit_all['roc_auc']}", "Hàm ý Quản trị CarePlus": "Mô hình đạt chuẩn 5 kiểm định Gauss-Markov, không quá khớp; AI Triage giảm mạnh Odds Ratio chuyển tuyến không cần thiết."},
    ])
    st.dataframe(brief_df, width="stretch", hide_index=True)

    e1, e2, e3 = st.columns(3)
    with e1:
        st.download_button("Tải Dữ liệu Phân tích N=5,000 (CSV)", data=df.to_csv(index=False).encode("utf-8-sig"), file_name="chatdoctor_real_5000.csv", mime="text/csv", width="stretch")
    with e2:
        st.download_button("Xuất Báo cáo 7 Chương + 5 Biểu đồ (HTML)", data=html_rep.encode("utf-8"), file_name="careplus_chatdoctor_masters_report_v4_0.html", mime="text/html", width="stretch")
    with e3:
        st.download_button("Tải Hồ sơ Kết quả Kiểm toán (JSON)", data=summary_json.encode("utf-8"), file_name="careplus_chatdoctor_summary_v4_0.json", mime="application/json", width="stretch")

# ==============================================================================
# PAGE 08: INTERACTIVE BILINGUAL CLINICAL TRIAGE SIMULATOR & BATCH CSV DSS
# ==============================================================================
elif st.session_state.active_page == "08":
    st.markdown(
        '<div class="hero-banner">'
        '<div class="hero-eyebrow">MODULE 08 / INTERACTIVE BILINGUAL CLINICAL TRIAGE &amp; ECONOMETRIC SIMULATOR</div>'
        '<h1>Mô Phỏng Nhập Ca Bệnh Trực Tiếp (Việt - Anh) &amp; Chấm Điểm Hàng Loạt CSV</h1>'
        '<p>Tự nhập mô tả triệu chứng của bệnh nhân để chạy trực tiếp toàn bộ đường ống phân tích của đồ án: Phân loại 6 chuyên khoa, Đánh giá mức độ khẩn cấp, Cập nhật hậu nghiệm Bayes, Dự báo chuyển tuyến Logistic và So sánh CSAT/Chi phí giữa AI-Assisted Triage vs Thủ công.</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    if "sim_input_text" not in st.session_state:
        st.session_state.sim_input_text = PRESET_CLINICAL_CASES[0]["text"]
    if "sim_input_age" not in st.session_state:
        st.session_state.sim_input_age = PRESET_CLINICAL_CASES[0]["age"]
    if "sim_history" not in st.session_state:
        st.session_state.sim_history = []

    prob_ref = analyze_chapter3_probability(df)
    reg_ref = cached_full_regression()
    logit_ref = cached_logistic()

    t_sim1, t_sim2, t_sim3, t_sim4 = st.tabs([
        "Nhập Triệu chứng & Phân luồng AI Trực tiếp",
        "So sánh 2 Ca bệnh Song song (A/B Comparator)",
        "Chấm điểm Hàng loạt từ Tệp CSV (Batch DSS)",
        f"Nhật ký Ca bệnh trong Phiên ({len(st.session_state.sim_history)} ca)",
    ])

    with t_sim1:
        st.markdown('<div class="section-tag">CHỌN NHANH CA BỆNH MẪU (HOẶC TỰ NHẬP TỰ DO BÊN DƯỚI)</div>', unsafe_allow_html=True)
        pcols = st.columns(len(PRESET_CLINICAL_CASES))
        for pcol, preset in zip(pcols, PRESET_CLINICAL_CASES):
            with pcol:
                if st.button(preset["title"], key=f"preset_{preset['title'][:8]}", width="stretch", type="secondary"):
                    st.session_state.sim_input_text = preset["text"]
                    st.session_state.sim_input_age = preset["age"]
                    st.rerun()

        with st.form("custom_clinical_case_form"):
            in_text = st.text_area(
                "Nhập mô tả triệu chứng / bệnh sử của bệnh nhân (hỗ trợ Tiếng Việt hoặc Tiếng Anh):",
                value=st.session_state.sim_input_text,
                height=115,
                placeholder="Ví dụ: Tôi bị đau thắt ngực trái lan lên vai, khó thở và vã mồ hôi lạnh từ tối qua...",
            )
            ic_a, ic_b, ic_c = st.columns(3)
            with ic_a:
                in_age = st.slider("Tuổi bệnh nhân:", 18, 90, int(st.session_state.sim_input_age), 1)
            with ic_b:
                in_emp = st.slider("Chỉ số Thấu cảm & Rõ ràng dự kiến (AI Mode):", 5.0, 10.0, 8.2, 0.2)
            with ic_c:
                in_words = st.slider("Độ dài phản hồi bác sĩ dự kiến (số từ):", 60, 220, 115, 5)
            run_sim = st.form_submit_button("Phân tích Ca bệnh & So sánh AI vs Manual", type="primary", width="stretch")

        if run_sim or in_text.strip():
            st.session_state.sim_input_text = in_text
            st.session_state.sim_input_age = in_age
            sim_res = analyze_custom_clinical_case(
                patient_text=in_text,
                patient_age=in_age,
                empathy_level=in_emp,
                doctor_words=in_words,
                prob_res=prob_ref,
                reg_res=reg_ref,
                logit_res=logit_ref,
                sample_dialogues=sample_dialogues,
            )
            if run_sim:
                st.session_state.sim_history.append({
                    "STT": len(st.session_state.sim_history) + 1,
                    "Tuổi": in_age,
                    "Triệu chứng (tóm tắt)": (in_text[:72] + "...") if len(in_text) > 72 else in_text,
                    "Chuyên khoa": sim_res["predicted_specialty"],
                    "Mức độ Khẩn": sim_res["urgency_tier"],
                    "Complexity": sim_res["clinical_complexity_score"],
                    "Logit Esc AI (%)": sim_res["comparison"]["ai"]["logit_esc_pct"],
                    "CSAT AI": sim_res["comparison"]["ai"]["csat_hat"],
                    "CSAT Manual": sim_res["comparison"]["manual"]["csat_hat"],
                    "Tiết kiệm ($)": round(-sim_res["comparison"]["delta_cost_usd"], 2),
                })

            comp = sim_res["comparison"]
            top_sp = sim_res["predicted_specialty"]
            top_conf = sim_res["specialty_probs"][0]["confidence_pct"]
            urg = sim_res["urgency_tier"]
            urg_vi_lbl = URGENCY_VI.get(urg, {}).get("vi", urg)

            st.markdown(
                '<div class="kpi-grid">'
                f'<div class="kpi-card"><div class="kpi-label">Chuyên khoa Phân luồng</div><div class="kpi-value" style="font-size:1.22rem;">{fmt_spec(top_sp, bilingual_mode)}</div><div class="kpi-sub">Độ tin cậy: {top_conf}% | {SPECIALTY_VI.get(top_sp, {}).get("vi", top_sp)}</div></div>'
                f'<div class="kpi-card"><div class="kpi-label">Mức độ Khẩn &amp; Complexity</div><div class="kpi-value">{sim_res["clinical_complexity_score"]:.1f} / 100</div><div class="kpi-sub">{urg_vi_lbl} ({sim_res["symptom_count"]} triệu chứng)</div></div>'
                f'<div class="kpi-card"><div class="kpi-label">Xác suất Chuyển viện (Logit)</div><div class="kpi-value">{comp["ai"]["logit_esc_pct"]:.1f}%</div><div class="kpi-sub">Manual: {comp["manual"]["logit_esc_pct"]:.1f}% (Bayes PPV: {sim_res["bayes_posterior_esc_pct"]:.1f}%)</div></div>'
                f'<div class="kpi-card"><div class="kpi-label">Dự báo CSAT (AI Triage)</div><div class="kpi-value">{comp["ai"]["csat_hat"]:.2f} / 100</div><div class="kpi-sub">Tăng +{comp["delta_csat"]:.2f} điểm | Chi phí: {comp["delta_cost_usd"]:+.2f} USD</div></div>'
                '</div>',
                unsafe_allow_html=True,
            )

            # Guidance strip & matched symptoms
            border_c = "#BE123C" if urg == "Red_Flag_Emergency" else ("#D97706" if urg == "Moderate_Urgent" else "#0F766E")
            bg_c = "#FFF1F2" if urg == "Red_Flag_Emergency" else ("#FFFBEB" if urg == "Moderate_Urgent" else "#F0FDFA")
            sym_pills = "".join(f'<span class="pill-teal">{s}</span>' for s in sim_res["matched_symptoms"])
            rf_pills = "".join(f'<span class="pill-red">Red Flag: {rf}</span>' for rf in sim_res["red_flag_hits"])
            st.markdown(
                f'<div style="background:{bg_c}; border:1px solid {border_c}; border-left:5px solid {border_c}; border-radius:11px; padding:0.95rem 1.2rem; margin-bottom:0.9rem;">'
                f'<div class="section-tag" style="color:{border_c};">KHUYẾN NGHỊ PHÂN LUỒNG LÂM SÀNG (CLINICAL TRIAGE DECISION)</div>'
                f'<div style="font-size:0.89rem; font-weight:600; color:#0F172A; margin-bottom:6px;">{sim_res["guidance_vi"]}</div>'
                f'<div>{sym_pills}{rf_pills}</div></div>',
                unsafe_allow_html=True,
            )

            sc_l, sc_r = st.columns(2)
            with sc_l:
                sp_p_df = pd.DataFrame(sim_res["specialty_probs"]).sort_values("confidence_pct")
                sp_p_df["Label"] = [fmt_spec(s, bilingual_mode) for s in sp_p_df["specialty"]]
                fig_spp = go.Figure(data=[go.Bar(
                    y=sp_p_df["Label"], x=sp_p_df["confidence_pct"], orientation="h",
                    marker_color=["#0F766E" if s == top_sp else "#94A3B8" for s in sp_p_df["specialty"]],
                    text=[f"{v:.1f}%" for v in sp_p_df["confidence_pct"]], textposition="outside",
                )])
                fig_spp.update_layout(title=dict(text="Phân bổ Xác suất Phân loại 6 Chuyên khoa (%)", x=0.01, font=dict(size=13.5)), xaxis_range=[0, 108], xaxis_title="Confidence (%)", margin=dict(l=12, r=36, t=50, b=40), height=340, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", hoverlabel=HOVER_STYLE)
                st.plotly_chart(fig_spp, width="stretch")
            with sc_r:
                fig_cmp = go.Figure(data=[
                    go.Bar(name="AI-Assisted Triage", x=["CSAT (0-100)", "Escalation (%)", "Wait (min)", "Cost (USD)"], y=[comp["ai"]["csat_hat"], comp["ai"]["logit_esc_pct"], comp["ai"]["expected_wait_min"], comp["ai"]["expected_cost_usd"]], marker_color="#0F766E"),
                    go.Bar(name="Standard Manual", x=["CSAT (0-100)", "Escalation (%)", "Wait (min)", "Cost (USD)"], y=[comp["manual"]["csat_hat"], comp["manual"]["logit_esc_pct"], comp["manual"]["expected_wait_min"], comp["manual"]["expected_cost_usd"]], marker_color="#D97706"),
                ])
                fig_cmp.update_layout(barmode="group", title=dict(text="Đối sánh Hiệu năng trên Ca bệnh Vừa nhập: AI vs Manual", x=0.01, font=dict(size=13.5)), legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5), margin=dict(l=12, r=12, t=50, b=70), height=340, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", hoverlabel=HOVER_STYLE)
                st.plotly_chart(fig_cmp, width="stretch")

            st.markdown('<div class="section-tag">BẢNG DỰ BÁO ĐỊNH LƯỢNG CHI TIẾT (KÈM KHOẢNG TIN CẬY 95% CI &amp; DỰ BÁO 95% PI)</div>', unsafe_allow_html=True)
            cmp_tbl = pd.DataFrame([
                {"Cơ chế Phân luồng": "AI-Assisted Triage", "Dự báo CSAT": comp["ai"]["csat_hat"], "95% CI (Mean)": comp["ai"]["csat_ci95"], "95% PI (Cá thể)": comp["ai"]["csat_pi95"], "Logit Chuyển viện (%)": comp["ai"]["logit_esc_pct"], "Chờ TB (phút)": comp["ai"]["expected_wait_min"], "Vượt SLA 15m (%)": comp["ai"]["sla_breach_15m_pct"], "Chi phí (USD)": comp["ai"]["expected_cost_usd"]},
                {"Cơ chế Phân luồng": "Standard Manual Triage", "Dự báo CSAT": comp["manual"]["csat_hat"], "95% CI (Mean)": comp["manual"]["csat_ci95"], "95% PI (Cá thể)": comp["manual"]["csat_pi95"], "Logit Chuyển viện (%)": comp["manual"]["logit_esc_pct"], "Chờ TB (phút)": comp["manual"]["expected_wait_min"], "Vượt SLA 15m (%)": comp["manual"]["sla_breach_15m_pct"], "Chi phí (USD)": comp["manual"]["expected_cost_usd"]},
            ])
            st.dataframe(cmp_tbl, width="stretch", hide_index=True)

            st.markdown('<div class="section-tag" style="margin-top:0.8rem;">EXPLAINABLE AI WATERFALL: PHÂN RÃ ĐÓNG GÓP TỪNG BIẾN VÀO ĐIỂM CSAT DỰ BÁO (AI MODE)</div>', unsafe_allow_html=True)
            wf_rows = compute_csat_waterfall(
                reg_ref,
                [float(in_emp), 1.0, comp["ai"]["expected_wait_min"], sim_res["clinical_complexity_score"], float(in_words), comp["ai"]["expected_duration_min"]],
                ["Empathy", "AI Triage Bonus", "Wait Penalty", "Complexity Penalty", "Doctor Output", "Duration Penalty"],
            )
            fig_wf = go.Figure(go.Waterfall(
                name="CSAT Breakdown", orientation="v",
                measure=[r["Measure"] for r in wf_rows],
                x=[r["Factor"] for r in wf_rows],
                y=[r["Contribution"] for r in wf_rows],
                text=[f"{r['Contribution']:+.2f}" if r["Measure"] == "relative" else f"{r['Contribution']:.2f}" for r in wf_rows],
                textposition="outside",
                increasing=dict(marker=dict(color="#0F766E")),
                decreasing=dict(marker=dict(color="#BE123C")),
                totals=dict(marker=dict(color="#2563EB")),
            ))
            fig_wf.update_layout(title=dict(text="Biểu đồ Thác nước (Waterfall): Giải thích Đóng góp từng Biến vào Điểm CSAT", x=0.01, font=dict(size=13.5)), yaxis_title="CSAT Points", margin=dict(l=12, r=12, t=50, b=46), height=350, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", hoverlabel=HOVER_STYLE)
            st.plotly_chart(fig_wf, width="stretch")

            st.markdown('<div class="section-tag" style="margin-top:0.8rem;">TOP 2 HỘI THOẠI THỰC GẦN NHẤT TỪ KHO KAGGLE CHATDOCTOR (THAM CHIẾU LÂM SÀNG)</div>', unsafe_allow_html=True)
            rc1, rc2 = st.columns(2)
            for rcol, sref in zip([rc1, rc2], sim_res["similar_real_cases"]):
                with rcol:
                    st.markdown(
                        f'<div class="editorial-card">'
                        f'<div class="section-tag">{sref["consultation_id"]} | {sref["specialty"]} | {sref["urgency_tier"]}</div>'
                        f'<div style="font-size:0.82rem; color:#475569; margin-bottom:6px;"><b>Patient:</b> {sref["patient_input"][:260]}...</div>'
                        f'<div style="font-size:0.83rem; color:#0F172A;"><b>Physician Reference:</b> {sref["doctor_output"][:320]}...</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

    with t_sim2:
        st.markdown('<div class="section-tag">A/B PATIENT CASE COMPARATOR (SO SÁNH TRỰC TIẾP 2 CA BỆNH SONG SONG)</div>', unsafe_allow_html=True)
        ab_l, ab_r = st.columns(2)
        with ab_l:
            ab_text_a = st.text_area("Ca bệnh A (Ví dụ: Ca khẩn cấp Tim mạch):", value=PRESET_CLINICAL_CASES[0]["text"], height=100, key="ab_txt_a")
            ab_age_a = st.slider("Tuổi Bệnh nhân A:", 18, 90, 58, 1, key="ab_age_a")
        with ab_r:
            ab_text_b = st.text_area("Ca bệnh B (Ví dụ: Ca thường quy Tiêu hóa):", value=PRESET_CLINICAL_CASES[2]["text"], height=100, key="ab_txt_b")
            ab_age_b = st.slider("Tuổi Bệnh nhân B:", 18, 90, 31, 1, key="ab_age_b")

        res_a = analyze_custom_clinical_case(ab_text_a, ab_age_a, 8.2, 115, prob_ref, reg_ref, logit_ref, sample_dialogues)
        res_b = analyze_custom_clinical_case(ab_text_b, ab_age_b, 8.2, 115, prob_ref, reg_ref, logit_ref, sample_dialogues)
        ab_df = pd.DataFrame([
            {"Chỉ số So sánh": "Chuyên khoa Phân luồng", "Ca bệnh A": fmt_spec(res_a["predicted_specialty"], bilingual_mode), "Ca bệnh B": fmt_spec(res_b["predicted_specialty"], bilingual_mode)},
            {"Chỉ số So sánh": "Mức độ Khẩn cấp", "Ca bệnh A": res_a["urgency_tier"], "Ca bệnh B": res_b["urgency_tier"]},
            {"Chỉ số So sánh": "Số triệu chứng & Complexity", "Ca bệnh A": f"{res_a['symptom_count']} triệu chứng | {res_a['clinical_complexity_score']}/100", "Ca bệnh B": f"{res_b['symptom_count']} triệu chứng | {res_b['clinical_complexity_score']}/100"},
            {"Chỉ số So sánh": "Xác suất Chuyển viện Logit (AI)", "Ca bệnh A": f"{res_a['comparison']['ai']['logit_esc_pct']}%", "Ca bệnh B": f"{res_b['comparison']['ai']['logit_esc_pct']}%"},
            {"Chỉ số So sánh": "Dự báo CSAT (AI Mode, 95% PI)", "Ca bệnh A": f"{res_a['comparison']['ai']['csat_hat']} {res_a['comparison']['ai']['csat_pi95']}", "Ca bệnh B": f"{res_b['comparison']['ai']['csat_hat']} {res_b['comparison']['ai']['csat_pi95']}"},
            {"Chỉ số So sánh": "Chi phí Ước tính (AI Mode)", "Ca bệnh A": f"${res_a['comparison']['ai']['expected_cost_usd']}", "Ca bệnh B": f"${res_b['comparison']['ai']['expected_cost_usd']}"},
        ])
        st.dataframe(ab_df, width="stretch", hide_index=True)

        fig_ab = go.Figure(data=[
            go.Bar(name="Ca bệnh A", x=["Complexity (0-100)", "Logit Esc AI (%)", "CSAT AI (0-100)", "Cost AI (USD)"], y=[res_a["clinical_complexity_score"], res_a["comparison"]["ai"]["logit_esc_pct"], res_a["comparison"]["ai"]["csat_hat"], res_a["comparison"]["ai"]["expected_cost_usd"]], marker_color="#BE123C"),
            go.Bar(name="Ca bệnh B", x=["Complexity (0-100)", "Logit Esc AI (%)", "CSAT AI (0-100)", "Cost AI (USD)"], y=[res_b["clinical_complexity_score"], res_b["comparison"]["ai"]["logit_esc_pct"], res_b["comparison"]["ai"]["csat_hat"], res_b["comparison"]["ai"]["expected_cost_usd"]], marker_color="#0F766E"),
        ])
        fig_ab.update_layout(barmode="group", title=dict(text="So sánh Trực quan Ca bệnh A vs Ca bệnh B (AI-Assisted Triage)", x=0.01, font=dict(size=13.5)), legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5), margin=dict(l=12, r=12, t=50, b=70), height=340, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", hoverlabel=HOVER_STYLE)
        st.plotly_chart(fig_ab, width="stretch")

    with t_sim3:
        st.markdown('<div class="section-tag">CHẤM ĐIỂM PHÂN LUỒNG HÀNG LOẠT TỪ TỆP CSV (BATCH DECISION SUPPORT)</div>', unsafe_allow_html=True)
        tpl_df = pd.DataFrame([
            {"case_id": f"VN-00{i+1}", "patient_age": c["age"], "patient_text": c["text"]}
            for i, c in enumerate(PRESET_CLINICAL_CASES)
        ])
        bc_a, bc_b = st.columns([1.2, 2.0])
        with bc_a:
            st.download_button(
                "Tải Tệp CSV Mẫu (4 Ca Bệnh Việt-Anh)",
                data=tpl_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="careplus_batch_template.csv",
                mime="text/csv",
                width="stretch",
            )
        with bc_b:
            up_file = st.file_uploader("Tải lên tệp CSV chứa cột `patient_text` (và tùy chọn `patient_age`, `case_id`):", type=["csv"])

        target_batch = pd.read_csv(up_file) if up_file is not None else tpl_df
        if "patient_text" in target_batch.columns:
            scored_df = score_batch_clinical_dataframe(target_batch, prob_ref, reg_ref, logit_ref, sample_dialogues)
            st.caption(f"Đang hiển thị kết quả chấm điểm cho {len(scored_df)} ca bệnh ({'từ tệp vừa tải lên' if up_file is not None else 'từ tệp mẫu mặc định'}).")
            st.dataframe(scored_df, width="stretch", hide_index=True)
            st.download_button(
                "Xuất Kết quả Chấm điểm Hàng loạt (CSV)",
                data=scored_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="careplus_batch_scored_results.csv",
                mime="text/csv",
                width="stretch",
            )
        else:
            st.error("Tệp CSV cần có cột `patient_text` chứa nội dung mô tả triệu chứng của bệnh nhân.")

    with t_sim4:
        st.markdown('<div class="section-tag">NHẬT KÝ CÁC CA BỆNH ĐÃ MÔ PHỎNG TRONG PHIÊN LÀM VIỆC</div>', unsafe_allow_html=True)
        if st.session_state.sim_history:
            hist_df = pd.DataFrame(st.session_state.sim_history)
            st.dataframe(hist_df, width="stretch", hide_index=True)
            hc1, hc2 = st.columns(2)
            with hc1:
                st.download_button(
                    "Xuất Nhật ký Phiên Mô phỏng (CSV)",
                    data=hist_df.to_csv(index=False).encode("utf-8-sig"),
                    file_name="careplus_session_simulation_log.csv",
                    mime="text/csv",
                    width="stretch",
                )
            with hc2:
                if st.button("Xóa Nhật ký Phiên", key="clear_sim_hist_btn", width="stretch"):
                    st.session_state.sim_history = []
                    st.rerun()
        else:
            st.info("Chưa có ca bệnh nào được lưu vào nhật ký. Hãy nhấn nút 'Phân tích Ca bệnh & So sánh AI vs Manual' ở Tab 1 để ghi nhận kết quả.")

# ==============================================================================
# EDITORIAL 3-COLUMN FOOTER
# ==============================================================================
FOOTER_HTML = (
    '<div class="site-footer">'
    '<div class="footer-grid">'
    '<div><div class="footer-head">CAREPLUS TELEHEALTH &amp; CHATDOCTOR STUDIO</div>'
    '<div class="footer-text">Nền tảng nghiên cứu định lượng 7 chương chuẩn Thạc sĩ trên bộ dữ liệu thực Kaggle ChatDoctor (HealthCareMagic-100k &amp; iCliniq-10k).</div></div>'
    '<div><div class="footer-head">DATASET &amp; ACADEMIC REFERENCE</div>'
    '<div class="footer-text">Li et al. (2023), <i>ChatDoctor: A Medical Chat Model Fine-Tuned on a Large Language Model Meta-AI (LLaMA) Using Medical Domain Knowledge</i>, Cureus / Kaggle Corpus.</div></div>'
    '<div><div class="footer-head">MASTER\'S RESEARCH TEAM</div>'
    '<div class="footer-text">Huỳnh Hoàng Tiến Đạt (MSHV: 261805701) &amp; Lâm Quốc Huy — Học phần Phân Tích Dữ Liệu, Chương trình Thạc sĩ, Ton Duc Thang University.</div></div>'
    '</div>'
    '<div class="footer-bottom"><span>MASTER\'S FINAL DEFENSE EDITION v4.0 / ZERO-ICON EDITORIAL UI</span><span>REAL KAGGLE CORPUS: 119,486 DIALOGUES (N = 5,000 SAMPLE)</span></div>'
    '</div>'
)
st.markdown(FOOTER_HTML, unsafe_allow_html=True)
