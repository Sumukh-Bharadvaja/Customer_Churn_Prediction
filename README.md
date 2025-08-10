# Customer Churn Prediction Analysis & Strategy Development

### Executive Summary
- **Objective**: Predict which customers are likely to churn (lapse) so the business can target proactive retention actions.
- **Best overall model**: **Tuned XGBoost** with Test ROC AUC ≈ **0.9326** and strong cross-validated AUC ≈ **0.9116**.
- **Operational note**: **Random Forest** achieved the highest plain accuracy on the initial split (**0.86**), but XGBoost delivered the highest ranking quality (AUC), which is more aligned with targeted retention use-cases and threshold-based outreach.
- **Key drivers of churn**: Time since last transaction, redemption behavior, collected points, tenure, and spending features.

---

### Repository Contents
- Notebook: `Customer Churn Prediction Analysis/propensity_to_lapse_model_building.ipynb`
- Data (sample/demo):
  - `Customer Churn Prediction Analysis/CustomerChurnTrainingData.csv`
  - `Customer Churn Prediction Analysis/ScoreDataSource.csv`
  - `Customer Churn Prediction Analysis/ScoreDataSink.csv`

---

### Business Problem
Retention is typically more cost-effective than acquisition. By predicting churn risk for the next 12 months, the business can target high-risk customers with offers and engagement campaigns, improving **retention**, **LTV**, and **program activity**.

---

### Data Summary
- Context: Rewards/loyalty program transactional dataset
- Example features: `months_since_last_transaction`, `sum_collect` (points), `sum_redeem` (points), `total_spend`, `redeem_spend`, `years_in_program`, and related aggregated behaviors.
- Target: Binary indicator of whether the customer will lapse in the next 12 months.

---

### Methodology
1. Data understanding and EDA
2. Data cleaning and preprocessing
3. Feature engineering (aggregations, recency, frequency, spending, points activity)
4. Baseline modeling: Logistic Regression, Decision Tree, Random Forest
5. Model evaluation on a hold-out test set
6. Optimization:
   - Logistic Regression: scaling + hyperparameter tuning (C)
   - Random Forest: feature importance exploration
   - Gradient boosting: XGBoost with randomized search and cross-validation
   - Ensembling: Voting and Stacking
7. Business interpretation: feature importance and strategy mapping

All steps are implemented in the notebook: `Customer Churn Prediction Analysis/propensity_to_lapse_model_building.ipynb`.

---

### Results: Model Performance
The project evaluates both accuracy (for quick baselines) and ROC AUC (ranking quality for thresholded outreach). Reported highlights from the notebook:

- Logistic Regression (baseline)
  - Test Accuracy ≈ **0.826**
- Logistic Regression (tuned)
  - Test Accuracy ≈ **0.831**
- Decision Tree
  - Test Accuracy ≈ **0.786**
- Random Forest
  - Test Accuracy ≈ **0.860**
- XGBoost (baseline 5-fold CV)
  - Test AUC ≈ **0.9126**, OOF/CV AUC ≈ **0.8899**
- XGBoost (tuned, RandomizedSearchCV)
  - Test AUC ≈ **0.9326**, mean CV AUC ≈ **0.9116**
- Ensembles
  - Voting AUC ≈ **0.93** (example: 0.922–0.930 across runs)
  - Stacking AUC ≈ **0.93** (example: ~0.932)

Notes:
- Confusion matrices and classification reports for the classical models are provided in the notebook.
- AUC is preferred for prioritizing customers by risk score, which better matches retention capacity constraints.

---

### Chosen Model for Deployment
- **Primary choice**: **Tuned XGBoost** due to the highest Test AUC and robust CV performance.
- **Why XGBoost**:
  - Strong discrimination (AUC) for ranking customers by risk
  - Handles non-linearities and mixed feature scales well
  - Stable cross-validation performance and easy probabilistic scoring for thresholding
- **Alternative**: Random Forest is a solid baseline with strong accuracy and helpful feature importance visuals; it can be used where simplicity or no external dependencies are desired.

---

### Business KPIs & How to Operationalize the Model
Use probability scores from the chosen model to drive outreach, monitored by the following KPIs:

- **ROC AUC**: Overall ranking quality (already reported above)
- **Recall@K (capture rate)**: Fraction of actual churners captured when targeting the top K% highest-risk customers (align K to outreach capacity, e.g., 10–30%)
- **Precision@K**: Fraction of targeted customers who actually churn without intervention; higher precision improves campaign ROI
- **PR AUC**: Useful when the positive class (churn) is relatively infrequent
- **Lift@K**: Ratio of captured churners in top K% vs random; indicates targeting efficiency
- **Cost per save / ROI**:
  - Example framework: `Net Benefit = (Saves × LTV_saved) − (Contacts × Offer_Cost)`
  - Choose threshold to maximize expected net benefit subject to budget and capacity

Recommended operational steps:
- Calibrate probabilities (e.g., Platt scaling or isotonic) if needed
- Choose a probability threshold to meet target **Recall@K** or ROI constraint
- Run a holdout/A-B test to measure incremental lift and net retention impact

---

### Key Drivers and Insights
From feature importance analyses (Logistic Regression coefficients, Random Forest importances, boosted trees):
- **Recency**: `months_since_last_transaction` is highly predictive
- **Redemption behavior**: `sum_redeem`, `redeem_spend` relate to engagement/benefit usage
- **Earning and spend**: `sum_collect`, `total_spend` reflect ongoing activity
- **Tenure**: `years_in_program` captures lifecycle effects

These insights inform strategies such as:
- Reactivation nudges and bonus points after inactivity windows
- Simplified redemption and promotional redemption offers
- Tiered incentives for higher spend and sustained activity
- Loyalty benefits for tenure milestones

---

### Reproducibility & How to Run
1. Environment
   - Python 3.9+
   - Suggested packages: `pandas`, `numpy`, `scikit-learn`, `xgboost`, `matplotlib`, `seaborn`
   - Example install:
     ```bash
     pip install pandas numpy scikit-learn xgboost matplotlib seaborn
     ```
2. Open the notebook
   - `Customer Churn Prediction Analysis/propensity_to_lapse_model_building.ipynb`
3. Execute cells top-to-bottom; figures and metrics will be generated, including confusion matrices and ROC curves.

---

### Bringing this to the business
This work translates cleanly into a day‑to‑day retention capability:

- **Weekly risk scoring**: Refresh features and score all active customers with the tuned XGBoost model. Store `customer_id`, `churn_risk_proba`, and top reasons.

- **Targeting logic**: Prioritize the top K% by risk within budget. Add guardrails (recent complaints, recent conversions, VIP handling) and frequency caps.
- **Measurement**: Track Recall@K, Precision@K, Lift, saves, and net revenue impact by segment and treatment. Share simple dashboards with Marketing, CX, and Leadership.




