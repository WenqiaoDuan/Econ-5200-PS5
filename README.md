# Econ-5200-PS5
# Problem Set 5: The Model They Want to Act On

ECON 5200 — Causal Machine Learning & Applied Analytics

## Objective

I wanted to evaluate whether a model that predicts the risk of losing customers can also help decide which customers should receive a retention discount.

## Methodology

- I simulated 10000 customers in three groups with different responses to discounts and randomly assigned discounts to half of the customers.
- I built a scikit-learn pipeline for missing value imputation, scaling, and encoding, and compared it with versions that introduced data leakage.
- I used nested cross-validation and bootstrap confidence intervals to compare logistic regression and random forest based on average precision (AP).
- I evaluated the selected model on the test set using prediction metrics, calibration, top-decile lift, and expected net revenue at different targeting depths.
- I compared risk targeting with targeting based on the true discount effects and proposed a randomized controlled experiment.
- I created a reusable `src/churn_pipeline.py` module with a test to detect preprocessing leakage.
- With AI assistance in Phase 4, I implemented a T-learner and an S-learner, compared their Qini curves with risk targeting, and evaluated their estimated discount effects against the simulated truth.

## Key Findings

- Scaling and imputation before the split introduced almost no change in AP, while feature selection before the split increased AP from 0.217562 to 0.245416.
- I selected logistic regression because its test AP (0.4720) was higher than that of the random forest (0.4526). Its ROC AUC was 0.745, and its expected calibration error was 0.01069.
- The top 10% of customers ranked by predicted risk had an observed customer loss rate of 57.33%, compared with 22% overall, giving a lift of 2.606.
- Group B had the highest risk of losing customers without a discount but did not respond to the discount. Group C had the strongest response.
- Both uplift models identified differences in discount effects across groups. The S-learner had an RMSE of 0.0507, lower than the baseline of 0.0590 and the T-learner of 0.0700.
- When targeting 50% of customers, the S-learner produced an expected net revenue of 55027.53 in the simulation, compared with 22756.86 for risk targeting.
- I recommended a randomized controlled experiment within each group. The estimated sample size was 14584 customers, with a total discount cost of 145840.

My results show that predicting the risk of losing customers is not the same as estimating their response to a discount. I would use the prediction model to monitor customer risk and test uplift-based discount targeting before applying it to real customers.
