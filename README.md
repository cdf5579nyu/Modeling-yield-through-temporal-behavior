# Predictive Modeling of Student Non-Yield Through Temporal Behavioral Analysis, Financial-Aid Signals, and Unsupervised Anomaly Detection

**Author:** Carlos Figueroa  
**Course:** CISC 5800 — Machine Learning (Fall 2026)  
**Institution:** Department of Computer and Information Science, Fordham University  

The full title of the project is: Predictive Modeling of Student Non-Yield Through Temporal Behavioral Analysis, Financial-Aid Signals, and Unsupervised Anomaly Detection - It was done for my Machine Learning class at Fordham University - Masters in Data Science - Fall 2026

---

## Project Overview

Predicting whether an admitted student will submit and retain an enrollment deposit is a core challenge in higher education analytics. While enrollment CRM platforms like Technolutions Slate collect millions of web clickstream ("Ping") events, standard aggregate counters (total pageviews, time on site) rarely separate committed depositors from passive browsers.

This project evaluates whether **temporal engagement patterns**, **financial-aid browsing trajectories**, **geographic peer context**, and **unsupervised PCA + GMM anomaly features** improve the prediction of failure to retain an enrollment deposit (Non-Yield) using **3,309,578 Slate Ping records** from Fordham University's Fall 2026 admission cycle. After enforcing cohort-specific prediction cutoffs and removing pre-cutoff depositors to prevent target leakage, we construct an at-risk pool of **23,928 admitted students** and evaluate five model families across a four-stage ablation study on a strict chronological holdout split:

* **Training Set:** Early Action (EA) + Early Decision 2 (ED2) (`N = 14,096`, `92.25%` Non-Yield)
* **Holdout Test Set:** Regular Decision (RD) (`N = 9,832`, `90.98%` Non-Yield / `9.02%` Retained Yield)

---

## Repository Contents

| File | Description |
| :--- | :--- |
| `Code_final_project_ML_Carlos_Fig-Synthesized-...ipynb` | End-to-end Python notebook (EDA, leakage-free sessionization, feature engineering, OOF PCA+GMM, 4-stage ablation across 5 models, bootstrap testing, SHAP/permutation importance, and operational segmentation) configured to run on the synthetic dataset. |
| `Synthesizing Data.ipynb` | Reference notebook documenting how the synthetic Slate Ping dataset was generated from aggregate distributions without copying individual student records. |
| `synthetic_slate_pings.csv.gz` | Compressed synthetic event-log dataset (`196,465` pings across `12,000` synthetic students, `3.15 MB`) enabling full end-to-end execution of the pipeline. |
| `Final_Report.pdf` | *(Upload final compiled IEEE-format report)* Full research paper reporting all institutional dataset results, methodology, statistical tests, and operational recommendations. |
| `Slides - Ping Analytics - Machine Learning Fi...` | Final project presentation slides. |
| `Machine Learning Project Proposal.pdf` | Initial project proposal submitted for CISC 5800. |

---

## Key Empirical Findings (Institutional Dataset)

1. **Temporal & Financial-Aid Features Drive the Gain (H1 Supported):** Adding temporal decay, recency, stalling flags, directional browsing journeys, and financial-aid subtopics (**Exp B**) produced statistically significant ROC-AUC gains across all 5 models (`p < 0.001`) and significant minority-class Yield PR-AUC gains in 4 of 5 models:
   * **L1 Logistic Regression:** Yield PR-AUC rose from `0.2518` → `0.3290` (`+0.0768`, `p < 0.001`)
   * **CatBoost (Primary Operational Model):** Yield PR-AUC rose from `0.2470` → `0.3163` (`+0.0691`, `p < 0.001`), reaching `0.7874` ROC-AUC and `0.3321` Yield F1.
2. **Geographic Peer & GMM Features Do Not Improve Supervised Prediction (H2 & H3 Not Supported):**
   * **Exp C (+Geo/Peer):** No significant Yield PR-AUC lift due to a ceiling effect (`98.6%` median binary peer post-admit activity).
   * **Exp D (+OOF PCA/GMM):** No consistent supervised lift, though the unsupervised GMM clusters surface interpretable behavioral risk personas.
3. **Context-Dependent Financial-Aid Signals:** Financial-aid browsing signals strong intent when paired with active campus/academic exploration (e.g., Campus Life → Financial Aid yields at `28.31%`, a `3.77x` lift), but signals hesitation when followed by prolonged silence (`Cost-Stalled` yields at `2.55%`).
4. **Operational Lift & Calibration Caveat:** Exp B CatBoost achieves a **`35.77%` observed yield rate in the top predicted decile** (`3.97x` lift over the `9.02%` RD baseline) and separates yield rates by nearly **`8x` (`28.1%` vs. `3.6%`)** within the `Ready / Active (<14d)` segment. Because EA/RD window shift causes upper-decile probability overestimation, operational deployment should use rank-based propensity bands or cohort-specific recalibration.

---

## Data Privacy & Reproducibility Note

The raw Technolutions Slate Ping logs contain institutional data and Personally Identifiable Information (PII) and cannot be published publicly. All numbers, tables, and figures in the final report were generated from the real institutional dataset inside a secure Fordham University environment.

To make the codebase fully reproducible, `synthetic_slate_pings.csv.gz` is provided so anyone can execute the entire pipeline end-to-end without exposing student records.

---

## How to Run

### 1. Install Dependencies
```bash
pip install numpy pandas scikit-learn lightgbm catboost matplotlib seaborn scipy
