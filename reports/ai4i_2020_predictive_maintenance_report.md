# Machine Failure Prediction on the UCI AI4I 2020 Dataset: Technical Research Report

> **Synthetic Data Disclosure:** The UCI AI4I 2020 Predictive Maintenance Dataset is **synthetic** and does not contain real factory-collected operational records. All findings reflect simulated process behavior and are **not** evidence of production readiness in a real plant.

---

## 1. Executive Summary

Across **10,000** simulated milling observations (**339 failures**, **3.39%** prevalence, **28.5 : 1** negative-to-positive imbalance), tree-based ensembles substantially outperform both the majority-class baseline (`PR-AUC = 0.0340`) and **Logistic Regression** (`PR-AUC = 0.4411`, `5-fold CV PR-AUC = 0.4874 ± 0.0266`) under strict leakage-free evaluation. **Random Forest** achieves the highest held-out **PR-AUC (0.8912)** and **5-fold CV PR-AUC (0.8987 ± 0.0229)**, closely followed by **XGBoost** (`PR-AUC = 0.8906`, `CV PR-AUC = 0.8836 ± 0.0203`, `ROC-AUC = 0.9817`).

Two critical audit findings stand out:
1. **Threshold & rounding nuance:** Optimizing F1 on out-of-fold (OOF) training predictions locked Random Forest's threshold at **0.48** (`TP = 56`, `FP = 3`, `FN = 12`, `TN = 1929` on the 2,000-row test set → **Precision = 0.9492**, **Recall = 0.8235**, **F1 = 0.8819**, **Accuracy = 0.9925**), which is slightly *worse* on test F1/precision than the default **0.50** cutoff (`TP = 56`, `FP = 2`, `FN = 12`, `TN = 1930` → **Precision = 0.9655**, **Recall = 0.8235**, **F1 = 0.8889**, **Accuracy = 0.9930**).
2. **Failure-mode blind spot:** Random Forest catches almost all **HDF** (28/29), **PWF** (13/13), and **OSF** (16/16) test failures, but misses **9 of 10 TWF (Tool Wear Failure)** events—highlighting a clear domain limitation in cross-sectional operating-condition modeling.

---

## 2. Dataset, Imbalance, and Split Integrity

* **Data completeness:** All 10,000 rows have non-null values with physically plausible sensor ranges (`Air temperature` 295.3–304.5 K, `Process temperature` 305.7–313.8 K, `Rotational speed` 1,168–2,886 rpm, `Torque` 3.8–76.6 Nm, `Tool wear` 0–253 min).
* **Engineered features (leakage-free):** `Temp_Diff [K]` (mean 10.00, range 7.60–12.10), `Power [W]` (mean 6,279.74, range 1,148.44–10,469.92), and `Wear_Torque [min*Nm]` (mean 4,314.66, range 0.00–16,497.00) were computed strictly from raw operating telemetry without identifiers (`UDI`, `Product ID`) or failure-mode flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`).
* **Multicollinearity:** Strong correlations exist between `Air temperature [K]` and `Process temperature [K]` (`r = 0.876`), `Air temperature [K]` and `Temp_Diff [K]` (`r = -0.700`), and `Rotational speed [rpm]` and `Torque [Nm]` (`r = -0.875`).
* **Stratified split:** Train has **8,000 rows (271 failures, 3.388%)**; Test has **2,000 rows (68 failures, 3.400%)**.

---

## 3. Model Comparison: Test Performance, Calibration, and CV Stability

### 3.1 Held-Out Test Set (Default Threshold = 0.50)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **0.9930** | **0.9655** | 0.8235 | **0.8889** | 0.9746 | **0.8912** | 0.0080 |
| **XGBoost** | 0.9600 | 0.4559 | **0.9118** | 0.6078 | **0.9817** | 0.8906 | 0.0288 |
| **Decision Tree** | 0.9925 | 0.9492 | 0.8235 | 0.8819 | 0.9420 | 0.8410 | **0.0072** |
| **Logistic Regression** | 0.8450 | 0.1639 | 0.8676 | 0.2757 | 0.9278 | 0.4411 | 0.1122 |
| **Baseline (Dummy)** | 0.9660 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0340 | — |

### 3.2 5-Fold Stratified Cross-Validation (Training Set)

| Model | PR-AUC (mean ± std) | ROC-AUC (mean ± std) | F1 (mean ± std) | Precision (mean ± std) | Recall (mean ± std) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **0.8987 ± 0.0229** | 0.9788 ± 0.0141 | 0.8777 ± 0.0400 | 0.9518 ± 0.0180 | 0.8154 ± 0.0565 |
| **XGBoost** | 0.8836 ± 0.0203 | **0.9792 ± 0.0178** | 0.5922 ± 0.0190 | 0.4337 ± 0.0175 | **0.9337 ± 0.0184** |
| **Decision Tree** | 0.8763 ± 0.0237 | 0.9753 ± 0.0205 | **0.8912 ± 0.0158** | **0.9576 ± 0.0014** | 0.8339 ± 0.0266 |
| **Logistic Regression** | 0.4874 ± 0.0266 | 0.9129 ± 0.0148 | 0.2614 ± 0.0144 | 0.1551 ± 0.0090 | 0.8340 ± 0.0508 |

### 3.3 Key Model Takeaways
* **PR-AUC vs. threshold behavior:** Random Forest and XGBoost are effectively tied on ranking quality (`0.8912` vs. `0.8906` on test), but XGBoost's `scale_pos_weight` shifts its uncalibrated `0.50` predictions into heavy over-alerting (**74 FP**, **6 FN**, Precision **0.4559**, Brier **0.0288**).
* **Decision Tree vs. Random Forest:** The tuned Decision Tree has a slightly lower Brier score (`0.0072` vs. `0.0080`) and higher CV F1 (`0.8912` vs. `0.8777`), but trails Random Forest on test PR-AUC (`0.8410` vs. `0.8912`) and ROC-AUC (`0.9420` vs. `0.9746`).
* **Calibration:** Both Random Forest and Decision Tree track the diagonal well across the lower-to-mid probability bins, whereas XGBoost and especially Logistic Regression severely over-predict failure probabilities (`Brier = 0.1122`).

---

## 4. Threshold Selection & Consistency Audit

* **OOF selection (0.48):** Maximizing F1 on OOF training predictions yielded **0.48** (`Precision = 0.9421`, `Recall = 0.8413`, `F1 = 0.8889`, `predicted_positive_rate = 0.03025`); a recall-oriented option at **0.24** reached `Recall = 0.8524` with `Precision = 0.7700`.
* **Test set audit (0.48 vs. 0.50):** At the locked `0.48` threshold, Random Forest recorded **1 additional FP** (`FP = 3` vs. `2`, `TN = 1929` vs. `1930`) with identical `TP = 56` and `FN = 12`, lowering test Precision from `0.9655` to `0.9492` and F1 from `0.8889` to `0.8819`. This is a minor plateau effect and should be noted transparently rather than framed as a test-set gain.

---

## 5. Explainability (Permutation Importance & SHAP)

* **Global out-of-sample drivers (Permutation PR-AUC drop on Test):**
  1. `Rotational speed [rpm]`: **0.4756 ± 0.0401**
  2. `Temp_Diff [K]`: **0.3112 ± 0.0339**
  3. `Wear_Torque [min*Nm]`: **0.1470 ± 0.0072**
  4. `Power [W]`: **0.1353 ± 0.0079**
* **Near-zero / negative raw temperature deltas:** `Air temperature [K]` (`-0.0052 ± 0.0063`) and `Process temperature [K]` (`-0.0070 ± 0.0037`) contribute essentially nothing once `Temp_Diff [K]` is present, confirming collinear redundancy.
* **SHAP alignment & local caveat:** SHAP global rankings elevate `Rotational speed [rpm]`, `Power [W]`, `Torque [Nm]`, `Wear_Torque [min*Nm]`, and `Temp_Diff [K]`. In the individual waterfall explanation, `Power [W]` (`+0.39`) and `Torque [Nm]` (`+0.17`) push the prediction toward `1` from a base near `0.5`—confirm whether `TreeExplainer` was run on probability outputs and document the exact sample index in the notebook caption.

---

## 6. Post-Hoc Error Analysis (Test Set at Locked Threshold = 0.48)

* **By quality grade (`Type`):** `FN` counts are **6 in L** (of 38 failures), **4 in M** (of 25 failures), and **2 in H** (of 5 failures), with only **1 FP** in each grade.
* **By failure mode (58 mode flags in TP; 10 in FN; multi-label possible):**
  * **HDF:** 28 caught / 1 missed (96.6% recall)
  * **PWF:** 13 caught / 0 missed (100% recall)
  * **OSF:** 16 caught / 0 missed (100% recall)
  * **TWF:** 1 caught / 9 missed (10.0% recall)
  * **RNF:** 0 caught / 0 missed
* **Operating regime of missed failures (`FN`):** Mean `Tool wear` is **202.83 min** (vs. **142.71 min** for `TP` and **107.47 min** for `TN`), while mean `Torque` is **37.45 Nm** (vs. **52.88 Nm** for `TP`) and mean `Rotational speed` is **1,561.75 rpm**. High-wear, moderate-load `TWF` events are the primary blind spot.

---

## 7. Limitations & Recommended Next Steps

* **Limitations:** Synthetic AI4I 2020 physics; cross-sectional rows without run-to-failure histories or maintenance resets; asymmetric cost-unaware threshold optimization; and missing real-world vibration, drift, and downtime costs.
* **GitHub-ready follow-ups:**
  1. Add a short **OOF threshold tuning section for XGBoost** (and/or probability calibration) so its `0.50` `scale_pos_weight` artifact is compared fairly against Random Forest.
  2. Investigate **TWF-specific features** (e.g., high-wear indicators or threshold interactions) and verify the **SHAP waterfall base value (`E[f(X)] = 0.5`)** in the notebook.
  3. Frame the final deliverable explicitly as a **leakage-audited prototype benchmark**, not a deployable factory system.