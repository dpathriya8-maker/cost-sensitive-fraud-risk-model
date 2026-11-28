# Fraud Risk Model: knowledge pack (source of truth for doubt + interview chats)

**For the chat reading this:** answer DP's doubts and interview questions about this project FROM THIS DOC.
- Numbers: only the real ones here (full Kaggle run, 17 Nov 2026, `reports/metrics.json`). Never invent numbers; never quote `metrics_DEMO.json`.
- If something is not covered here, say "not in the pack". Then give general theory, clearly labelled as general.
- Explain plain words first, then the technical term, with a small-number example. Say WHY and why not the alternative. Short answers.
- Don't use tools, files, the laptop or web search unless DP asks. The exact code is in `fraud-code-reference.md`; DP attaches it only when needed.
- Repo: github.com/dpathriya8-maker/cost-sensitive-fraud-risk-model. The 9-page PDF guide is in `notes/` there.

## 1. Project, CVs, bullets
On 5 CVs: Data Analyst #2 · SDE-Backend #5 · AI Engineer #6 · GenAI-LLM #6 · ML Research #6. It is not on the Core Chemical CV.

Bullets, word for word:
1. Optuna-tuned LightGBM, XGBoost and CatBoost on 590K+ transactions with 390+ features under class imbalance
2. Calibrated outputs via isotonic regression, scored on PR-AUC and Brier, setting thresholds by expected monetary cost
3. Deployed PSI/KS drift detection and SHAP explainability as a containerised FastAPI scoring service on Docker. The Data Analyst CV says "drift monitoring" instead of "drift detection".

**Pitch:** three gradient-boosted tree models on 590K real card payments with a time split. The best one (LightGBM) was Optuna-tuned and isotonic-calibrated. Then flag a payment if p × amount > (1 − p) × $10. Test cost fell from $332K (threshold 0.5) to $161K. Every decision gets its top-3 SHAP reasons, PSI/KS watch for drift, and it is served by FastAPI in Docker.

**Pipeline:** data → merge → time split 70/15/15 → 3 boosters → Optuna (LightGBM) → isotonic → cost rule → SHAP → PSI/KS → export 4 files → FastAPI → Docker.

## 2. Step by step (what · why · alternatives · code · result)

**§1 Data + merge**
- IEEE-CIS (Kaggle, Vesta): the transaction table is LEFT-joined to the identity table on TransactionID. A left join keeps every payment; payments with no identity data get NaN there.
- Size: 590,540 rows, 434 columns after the merge, 182 days.
- Missing data: only 24.4% of rows have identity data, and 214 columns are more than half missing.
- Cleaning: float64 → float32 halves RAM. NaN is kept, because trees route missing values themselves, so no imputation. Text columns are turned into the pandas "category" type.
- Fraud rate is 3.50%, so "always legit" already gets 96.5% accuracy. That is why accuracy is useless here.
- Features = all columns minus TransactionID, isFraud, TransactionDT and day → **431 features** (the CV says 390+, which is true).

**§2 Time split**
- Quantiles 0.70 / 0.85 of TransactionDT → train 413,378 / valid 88,581 / test 88,581. Fraud rates 3.52 / 3.43 / 3.48%.
- Valid is used for early stopping, Optuna and calibration. Test is used once, at the end.
- Why: live models score the future; a random split leaks later payments of the same cards into training.
- Leakage demo (quick LightGBM: 300 trees, learning rate 0.05, 64 leaves): random-split AUC **0.9525** vs time-split **0.9204**.

**§3 Three boosters**
- Shared settings: FAST_MODE = True → learning rate 0.1, max 1,000 trees, early-stopping patience 100. All judged on valid PR-AUC.
- LightGBM: num_leaves 256, min_child_samples 100, subsample 0.8, colsample 0.5. Grows leaf-wise and uses histogram bins.
- XGBoost: tree_method="hist", max_depth 8, min_child_weight 5, enable_categorical, eval_metric "aucpr". early_stopping_rounds goes in the constructor in XGBoost ≥ 2.0. Grows level-wise.
- CatBoost: depth 8, cat_features, NaN in text columns becomes "missing", eval "PRAUC". Uses symmetric trees and ordered boosting.

| model | valid PR-AUC | ROC-AUC | recall @ 50% precision | trees used (cap 1,000) | time |
|---|---|---|---|---|---|
| LightGBM | **0.656** | 0.928 | 0.675 | 965 | 350 s |
| XGBoost | 0.599 | 0.915 | 0.602 | 775 | 954 s |
| CatBoost | 0.595 | 0.909 | 0.595 | 986 | 2,346 s |

- Imbalance is 1 fraud : 27.4 legit. USE_CLASS_WEIGHT = False (scale_pos_weight 1.0), so the natural ratio is kept.
- Why not SMOTE or weights: both distort the probabilities that the cost rule needs, and SMOTE interpolating across 431 half-missing mixed columns is shaky. The cost enters at decision time instead.
- Why boosted trees, not a neural net or logistic regression: tabular, mixed, NaN-heavy data with interactions. Trees need no scaling and handle NaN.

**§4 Metrics (valid, default LightGBM)**
- At threshold 0.5: TP 1,177, FP 129, FN 1,865, TN 85,410 → precision 0.90, recall 0.39.
- PR-AUC is used because ROC's false-positive rate stays tiny with 85K legit rows, so ROC looks great. A random PR-AUC equals the fraud rate (0.034), so 0.656 is about 19× random.

**§5 Optuna (TPE = Tree-structured Parzen Estimator)**
- Setup: TPESampler(seed=42), 20 trials, maximise valid PR-AUC, early stopping inside every trial.
- Search space: learning_rate 0.02–0.2 (log), num_leaves 16–512 (log), min_child_samples 20–500 (log), colsample 0.3–1, subsample 0.5–1, reg_lambda 1e-3–10 (log).
- How TPE works: 10 random start-up trials. Then it splits past trials into good (top ~10%) and bad, fits densities l(x) and g(x), and samples where l/g is high.
- Only LightGBM was tuned: TUNE_ALL_THREE = False, so XGBoost and CatBoost stayed at defaults. No pruner was used; pruning is only something to discuss.
- Best settings: learning rate 0.124, num_leaves 375, min_child_samples 24, colsample 0.96, subsample 0.67, reg_lambda 0.036. Best trial 0.658; the final model scored valid PR-AUC **0.660** (from 0.656) and has 887 trees. A small gain.

**§6 Calibration**
- Split valid at its median time: the earlier half (44,290 rows) fits the calibrator, the later half (44,291) checks it.
- Isotonic = IsotonicRegression(out_of_bounds="clip"), a non-decreasing step function. Platt = LogisticRegression on the score, a 2-number sigmoid.
- Not on training data: those scores are over-confident because the model has seen those rows.
- Reliability diagram: 10 quantile bins. The raw model under-predicts on later months: a bin at about 12% predicted was about 24% real. Default LightGBM's mean p was 0.0154 vs a true 0.034.
- The tuned model squashes raw scores toward 0 (SHAP base value −13.93 log-odds). Running the saved calibrator: raw 0.001 → 14.9%, raw 0.005 → 22.6%.

| version | check Brier | test Brier | test PR-AUC |
|---|---|---|---|
| raw | 0.02285 | 0.02355 | 0.562 |
| Platt | 0.0231 | 0.02362 | 0.562 |
| **isotonic** | **0.01967** | **0.02147** | 0.542 |
| always the base rate | 0.03166 | 0.03359 | – |

- Brier = mean (p − y)². Brier skill on test = 1 − 0.02147 / 0.03359 = 0.36 (raw 0.30).
- Isotonic loses a little PR-AUC because of ties; Platt keeps the ranking exactly.

**§7 Cost rule**
- FALSE_ALARM_COST = $10 per flagged good customer. This is a business ASSUMPTION; a missed fraud costs its full amount.
- The rule `probs * amounts > (1 - probs) * FALSE_ALARM_COST` is the same as p > 10 / (10 + amount), so each payment gets its own cut-off.
- Average fraud amount is $173.53 → formula cut-off 0.0545. A scan of 120 thresholds (0.005–0.6) on the check half found 0.055, which agrees.
- Max-F1 threshold (on calibrated p) = 0.2609.

| rule (test, 88,581 rows, ~3,080 frauds) | test cost | flagged | frauds caught | check-half cost |
|---|---|---|---|---|
| **cost rule, isotonic p** | **$161,369** | 7,008 | 2,011 | $77,126 |
| max-F1 threshold | $283,650 | 2,699 | 1,589 | $116,148 |
| cost rule, raw p | $309,568 | 1,684 | 1,251 | $129,706 |
| threshold 0.5 (isotonic p) | $332,344 | 1,758 | 1,301 | $141,977 |
| flag nothing | $469,608 | 0 | 0 | $220,472 |

- Compared with the cost rule: −51% vs 0.5, −43% vs max-F1, −66% vs flag nothing. Calibration alone takes $310K → $161K.
- The rule catches 65% of frauds by count and about 76% by dollars ($358K of $470K), because it is amount-aware.

**§8 SHAP**
- shap.TreeExplainer(final model) on 2,000 random test rows. Additivity error 0.00026, so base + pushes = log-odds.
- Base value −13.93 is the AVERAGE log-odds over the training data. It is very negative because most payments are scored as almost surely legit.
- Mean |SHAP| top 10: C13 .666, TransactionAmt .476, C1 .441, card1 .408, card2 .400, addr1 .351, D1 .281, C5 .273, C14 .271, C2 .260.
- Riskiest row's reasons: C1 = 16 (+4.37), V258 = 14 (+2.08), C11 = 17 (+1.31).
- SHAP vs split importance: SHAP has direction and works per row. Split counts are biased to many-valued features. SHAP is NOT causal.

**§9 Drift**
- Features: the top-10 SHAP features, compared **TRAIN → TEST**.
  - PSI uses train decile edges (10 bins), shares clipped at 1e-4: PSI = Σ (a − e) ln(a / e).
  - Categorical PSI uses each category as a bin.
  - KS = scipy ks_2samp, the largest gap between the two cumulative curves.
- Score: calibrated scores compared **VALID → TEST**. Not train, because train scores are in-sample.
- Rule of thumb: < 0.10 stable · 0.10–0.25 watch · > 0.25 major.
- Results: all stable. C13 0.0248, D1 0.0225, C2 0.0164, C1 0.0127, card2 0.0101, others < 0.01; score PSI 0.0108.
- KS p-values ≈ 0 only because n is huge (D1 KS = 0.086 is small). Judge by effect size.
- ⚠ The 19 Nov PDF says "valid → test" for the features; the correct wording is train → test.

**§10 Export**
- models/: final_lightgbm_tuned.joblib, isotonic_calibrator.joblib, feature_info.json (431 columns, text columns, $10, "lgbm-tuned-v1"), drift_reference.json (train inner_edges + expected_share).
- reports/serving_versions.txt holds the exact library versions.

**§11 Serving**
- `src/fraud_service.py`, FraudScorer:
  - loads everything once
  - to_table() reindexes to the 431 columns (missing → NaN, extra dropped); text → category; numbers → float32 (bad text → NaN)
  - score(): raw predict_proba → isotonic → cost rule → top-3 SHAP reasons
  - drift(): PSI against the saved train bins
- `api/main.py` (FastAPI):
  - lifespan loads FraudScorer once at startup
  - Pydantic Transaction: extra columns allowed; TransactionAmt must be > 0, else 422
  - POST /score → probability, raw score, FLAG/PASS, this amount's cut-off, top-3 reasons
  - POST /drift needs ≥ 50 rows; GET /health; GET / serves a phone demo page
- pytest: 4 tests pass with the real model.
- Latency in a test run: about 25 ms to predict, about 300 ms for SHAP, so SHAP dominates.
- Docker:
  - python:3.13-slim (the same Python as the Kaggle run) plus libgomp1, the OpenMP runtime LightGBM needs
  - pinned lightgbm 4.6.0, scikit-learn 1.6.1, numpy 2.1.3, pandas 2.3.3, shap 0.54.1
  - requirements are copied before the code so the pip layer is cached
  - non-root user, uvicorn on port 8000
- `deploy/huggingface/` has Space files (port 7860, user id 1000).

## 3. One real payment, traced (real model, test month)
- **Input:** TransactionID 3520360, day 162.7 of 182, $500, ProductCD H, Visa debit, gmail.com, mobile iOS 11.3.0. 299 of 431 columns are filled.
- **Raw score:** log-odds = −13.93 (base) + 4.06 (amount) − 0.73 (id_30 = iOS 11.3.0) + 0.68 (id_06 = −21) + 4.65 (other 428 features) = −5.27. So p = 1 / (1 + e^5.27) = 0.51%.
- **Calibrated:** isotonic maps it to **22.6%**.
- **Cut-off:** 10 / 510 = 1.96%.
- **Decision:** loss if PASS = 0.226 × 500 = $112.90 > cost if FLAG = 0.774 × 10 = $7.74 → **FLAG**. It was a real fraud, so it was caught.
- With raw p: $2.56 < $9.95 → PASS, a miss. With threshold 0.5: 22.6% < 50% → PASS, a miss.

## 4. Honest limits (what DP can and can't claim)
- Valid → test drop: PR-AUC 0.66 (valid) → 0.574 (later valid half) → 0.562 (test). Valid was reused for early stopping and tuning, and later months have more unseen cards. Quote the test number.
- FAST_MODE under-trained the models: LightGBM used 965 and CatBoost 986 of 1,000 trees.
- Optuna added only +0.004.
- No feature engineering. Top Kaggle teams built user-ID aggregates.
- PSI only watches inputs; concept drift needs labelled monitoring, and fraud labels arrive late.
- The Docker image and the Hugging Face Space have NOT been built or run yet (as of 19 Nov). DP should build them before claiming "deployed".
- The $10 cost is an assumption. With $25 the cut-off becomes 25 / (25 + amount).
- Next steps:
  - FAST_MODE off with 60+ trials
  - user-ID features
  - forward-chaining time folds
  - SHAP only for flagged payments
  - a monthly calibrator refit
  - alert on score PSI > 0.10

## 5. Fast interview answers
- **Why not accuracy?** 96.5% by always saying legit.
- **Why a time split?** Random AUC 0.9525 vs time 0.9204: a random split leaks the future.
- **Bagging vs boosting?** Bagging is parallel trees on bootstrap samples, cutting variance. Boosting is sequential trees fixing errors, cutting bias.
- **Why 3 libraries?** A fair bake-off on the same split; LightGBM won on quality and speed.
- **Early stopping vs pruning?** Early stopping stops one run's trees; pruning kills a bad Optuna trial.
- **Why calibrate?** The rule multiplies p by the amount, and raw p under-predicted (12% → 24%).
- **Isotonic vs Platt?** Isotonic is flexible but needs data (we had 44K rows); Platt is 2 parameters and keeps the ranking.
- **Threshold?** p > C_FP / (C_FP + amount).
- **What if score PSI = 0.3?** Check the pipeline for bugs → per-feature PSI → labelled performance → refit the calibrator → retrain on recent data, keeping the old model as fallback.
- **Container vs VM?** A container shares the host kernel and starts in seconds; a VM boots a whole OS.

## 6. Revisit list (DP's weak spots)
- function vs variable vs library when reading code
- PSI arithmetic
- axis=0/1
- Brier is a mean, not a sum
- ^ (XOR) vs ** (power)
- duplicate function names overwrite each other
- Optuna objective = suggest → train → return the score
- TPE models densities, not the score curve
- Pending: the 10-question mock OA and 5 mock-interview questions.
