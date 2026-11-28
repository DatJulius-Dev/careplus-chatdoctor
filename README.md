# CarePlus Telehealth & ChatDoctor — Master's Capstone Interactive Studio (v4.0 Complete)

Ứng dụng Web tương tác **Streamlit** và hệ thống hỗ trợ ra quyết định y tế từ xa chuẩn **Thạc sĩ** cho học phần **Phân Tích Dữ Liệu** (Ton Duc Thang University — Nhóm nghiên cứu: **Huỳnh Hoàng Tiến Đạt (MSHV: 261805701)** & **Lâm Quốc Huy**), xây dựng trực tiếp trên kho dữ liệu thực **Kaggle ChatDoctor** (`HealthCareMagic-100k.json`: 112,165 hội thoại & `iCliniq.json`: 7,321 hội thoại).

## 1. Cấu trúc 8 Phân hệ Tương tác & 5 Động cơ Mở rộng Chuẩn Thạc sĩ (v4.0)

- **01. EDA (Chương 1–2):** Bộ lọc động chuyên khoa/cơ chế, thống kê mô tả tham số + bền vững (Trung bình cắt cụt 5%, ngoại lai Tukey 1.5xIQR), ma trận tương quan **Pearson vs Spearman**, đối sánh 3 chiều trên 7,321 ca iCliniq và trình duyệt 30 hội thoại thực liên kết KPI.
- **02. Bayes & Hàng đợi M/M/c (Chương 3):** Ma trận nhầm lẫn 2x2 (Sens, Spec, PPV, NPV, LR+/LR-), đường cong hậu nghiệm Bayes, Q-Q Plot CSAT, 4 phân phối lý thuyết và **Mô phỏng Hàng đợi Erlang-C M/M/c** tối ưu số lượng bác sĩ trực $c^*$ đạt chuẩn SLA.
- **03. Quyết Định, EVSI & Monte Carlo (Chương 4):** Maximax, Maximin, Hurwicz, Minimax Regret, EMV, EVPI, CARA Utility (EU, CE, RP, ngưỡng hòa vốn $R^*$), **Ma trận Payoff tùy chỉnh**, **EVSI thí điểm Bayes** và **Mô phỏng 5.000 kịch bản Monte Carlo NPV/ROI (VaR 5%, CVaR 5%) kèm Biểu đồ Tornado độ nhạy**.
- **04. Lấy Mẫu & CLT (Chương 5):** SRS, Phân tầng tỷ lệ, **Phân tầng tối ưu Neyman** (có FPC), Lấy mẫu Cụm với **ANOVA ICC**, **DEFF**, $n_{\text{eff}}$ và mô phỏng Monte Carlo CLT.
- **05. Kiểm Định & Power Analysis (Chương 6):** Khoảng tin cậy 90%/95%/99%, 5 kiểm định tham số kèm **Effect Size** (Cohen's d, Cohen's h, OR, Eta2, Cramer's V), 3 kiểm định phi tham số (Mann-Whitney U, Kruskal-Wallis H), biểu đồ 95% CI chuyên khoa và **Máy tính Cỡ mẫu & Đường cong Sức mạnh Thống kê (Power Curve)**.
- **06. Hồi Quy OLS, Logit & Tối ưu ROC (Chương 7):** OLS + **White HC3**, **10-Fold CV**, so sánh 3 mô hình lồng nhau + Nested F-test, 4 biểu đồ Gauss-Markov, What-If **Exact 95% CI & 95% PI**, **Hồi quy Logistic (Odds Ratios, ROC-AUC)** và **Tối ưu Ngưỡng cắt $\tau^*$ trên đường cong ROC theo chi phí lâm sàng (FN vs FP)**.
- **07. Xuất BC & Bảo vệ:** Kiểm toán nguồn dữ liệu, **Bảng Tóm tắt Luận điểm Bảo vệ 7 Chương**, xuất báo cáo HTML 7 chương nhúng sẵn 5 biểu đồ 300-DPI, CSV và JSON.
- **08. Nhập Bệnh Trực tiếp, Waterfall XAI & So sánh A/B:** Tự nhập mô tả triệu chứng Việt/Anh, **Biểu đồ Thác nước (Waterfall)** phân rã đóng góp từng biến vào CSAT, truy xuất 2 hội thoại thực gần nhất, **So sánh 2 ca bệnh song song (A/B Comparator)**, **Chấm điểm hàng loạt CSV** và **Nhật ký phiên mô phỏng**.

## 2. Hướng dẫn Cài đặt & Chạy Demo

```bash
pip install -r requirements.txt
streamlit run app.py
```

Hoặc nhấn đúp `run_demo.bat` (Windows) / chạy `./run_demo.sh` (macOS/Linux).
Chạy kiểm thử tự động:

```bash
python3 run_final_analysis.py
python3 tests/test_suite.py -v
```
