# AI Transcript — ECON 5200 Problem Set 5

**Model and date:** ChatGPT (GPT-6.2), December 8, 2026.

**Transcript scope:** The original P.R.I.M.E. prompt and the final revised implementation prompt are reproduced below. There were intermediate refinement exchanges between these two versions. The assistant's textual replies are reproduced without editing their wording or code; the interactive diagrams and chart in the first reply are not reproduced as interactive objects in Markdown.

## Version 1 prompt

````text
```vbnet
[Prep] Act as a data scientist who has deployed uplift models for
retention targeting and has seen them fail.

[Request] I have a churn model and simulated data where the true
response to a discount is heterogeneous and uncorrelated with churn
risk, and the discount was given at random to half the customers.
Implement a two-model uplift estimator (a T-learner) -- separate
models for treated and control, differenced -- and a single-model
S-learner alternative -- one model with the discount as a feature,
scored with it switched on and off -- then produce a Qini curve
comparing both against targeting by predicted churn risk.

[Iterate] scikit-learn and numpy. Reuse my feature matrix and my
recorded true uplift so I can score the estimators against truth.

[Mechanism Check] Explain what data an uplift model REQUIRES that a
churn model does not, and why fitting one on purely observational
data does not solve the identification problem I described.

[Evaluate] On my data, how much better is uplift targeting than risk
targeting, and do the two estimators recover the true
heterogeneity or just noise?
```
````

## Reply

### 1. The objective of uplift modeling

A churn model predicts **who is likely to leave**, while an uplift model estimates **whose decision to leave can be changed by receiving a discount**.

Assuming `churn = 1` means that a customer leaves, we define uplift as:

\[
\tau(X)=P(Y=1\mid X,T=0)-P(Y=1\mid X,T=1)
\]

Where:

- \(X\): customer features.
- \(T=1\): customer receives a discount.
- \(T=0\): customer does not receive a discount.
- \(Y\): observed churn outcome.
- \(\tau(X)>0\): the discount reduces churn.

The two estimators work differently:

<!-- Original graphical diagram: T-learner and S-learner. Diagram labels transcribed below. -->

**T-learner: two separate models**

Training data

Control model — Predict churn without discount

Treatment model — Predict churn with discount

Uplift = P(control) − P(treated)

**S-learner: one shared model**

Customer features + discount indicator

One shared model

Set discount = 0 — Predict churn

Set discount = 1 — Predict churn

Uplift = P(control) − P(treated)

### 2. Python implementation

I could not locate your original simulation data or notebook. Therefore, the following implementation reuses your existing arrays rather than generating new data. You may need to adjust the variable names to match your notebook.

| Variable | Description |
|---|---|
| `X` | Existing customer feature matrix |
| `y` | Observed churn outcome |
| `treatment` | Discount assignment (0 or 1) |
| `true_uplift` | Recorded true reduction in churn probability |

I use random forest classifiers for both estimators and a 70/30 training and testing split. The recorded true uplift is used only for evaluation, not for model training.

### Step 1: Prepare the existing data

```python
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

X = np.asarray(X)
y = np.asarray(y).ravel()
T = np.asarray(treatment).ravel()
tau = np.asarray(true_uplift).ravel()

# Split the existing data
train_idx, test_idx = train_test_split(
    np.arange(len(y)),
    test_size=0.3,
    random_state=42,
    stratify=T
)

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]
T_train, T_test = T[train_idx], T[test_idx]

tau_test = tau[test_idx]

def make_model():
    return RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=30,
        random_state=42,
        n_jobs=-1
    )
```

### Step 2: Implement the T-learner

Train one model using customers who received the discount and another using customers who did not.

```python
model_control = make_model()
model_treated = make_model()

model_control.fit(
    X_train[T_train == 0],
    y_train[T_train == 0]
)

model_treated.fit(
    X_train[T_train == 1],
    y_train[T_train == 1]
)

p_control = model_control.predict_proba(X_test)[:, 1]
p_treated = model_treated.predict_proba(X_test)[:, 1]

uplift_T = p_control - p_treated
```

The difference between the two predicted probabilities represents the estimated treatment effect for each customer.

### Step 3: Implement the S-learner

Train one model using the treatment indicator as an additional feature.

```python
X_train_S = np.column_stack([X_train, T_train])

model_S = make_model()
model_S.fit(X_train_S, y_train)

# Predict churn without discount
X_test_control = np.column_stack([
    X_test, np.zeros(len(X_test))
])

# Predict churn with discount
X_test_treated = np.column_stack([
    X_test, np.ones(len(X_test))
])

p_control_S = model_S.predict_proba(X_test_control)[:, 1]
p_treated_S = model_S.predict_proba(X_test_treated)[:, 1]

uplift_S = p_control_S - p_treated_S
```

### Step 4: Establish the churn risk baseline

```python
churn_risk = p_control
```

Here, I use the control model to estimate churn risk without a discount. If you already have an independently trained churn model that predicts untreated churn risk, you can replace this variable with its predictions on the same test set.

## 3. Generate the Qini curve

A Qini curve evaluates how effectively a model ranks customers according to their treatment benefits rather than their churn probabilities. The area between the curve and the random targeting line measures the quality of the ranking. <!-- Citation markers appeared in the original chat; their destinations are not available in this transcript. -->

Because your discount was randomly assigned with a probability of 0.5, we can use an inverse-propensity-weighted cumulative gain curve, a variant of the Qini curve.

```python
def qini_curve(scores, y, T):

    order = np.argsort(-scores, kind="stable")

    y_sorted = y[order]
    T_sorted = T[order]

    # Estimated incremental churn prevented
    incremental = (
        (1 - T_sorted) * y_sorted / 0.5
        - T_sorted * y_sorted / 0.5
    )

    gain = np.insert(np.cumsum(incremental), 0, 0)

    fraction = np.linspace(0, 1, len(gain))

    random_gain = fraction * gain[-1]

    excess = gain - random_gain

    qini_score = np.sum(
        (excess[1:] + excess[:-1]) / 2
        * np.diff(fraction)
    )

    return fraction, gain, random_gain, qini_score
```

Generate the curves:

```python
scores = {
    "T-learner": uplift_T,
    "S-learner": uplift_S,
    "Churn risk": churn_risk
}

plt.figure(figsize=(10, 6))

for name, score in scores.items():

    x, gain, random_gain, qini = qini_curve(
        score, y_test, T_test
    )

    plt.plot(x, gain, label=f"{name}: Qini = {qini:.3f}")

plt.plot(
    x, random_gain,
    linestyle="--",
    label="Random targeting"
)

plt.xlabel("Fraction of customers targeted")
plt.ylabel("Estimated incremental churn prevented")
plt.title("Qini Curve: Uplift vs. Churn Risk Targeting")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
```

**Illustrative Qini curve**

Hypothetical results — not calculated from your dataset

<!-- Original illustrative chart is not reproduced as an interactive graphic. -->

A higher curve indicates that the model prevents more churn while targeting the same number of customers. However, the actual ranking of the T-learner and S-learner must be determined from your results.

## 4. Evaluate against the true uplift

Since your data are simulated, you have an advantage that is normally unavailable in real-world applications: you know the true treatment effect.

### Step 5: Measure recovery of true heterogeneity

```python
def evaluate_uplift(name, prediction, truth):

    if np.std(prediction) > 0 and np.std(truth) > 0:
        correlation = np.corrcoef(prediction, truth)[0, 1]
    else:
        correlation = np.nan

    rmse = np.sqrt(np.mean((prediction - truth)**2))

    print(name)
    print("Correlation with truth:", round(correlation, 4))
    print("RMSE:", round(rmse, 4))
    print("Mean predicted uplift:", round(prediction.mean(), 4))
    print("SD of predicted uplift:", round(prediction.std(), 4))
    print()

evaluate_uplift("T-learner", uplift_T, tau_test)
evaluate_uplift("S-learner", uplift_S, tau_test)

# Constant-effect benchmark using training data
ate_train = (
    y_train[T_train == 0].mean()
    - y_train[T_train == 1].mean()
)

constant_uplift = np.full(len(tau_test), ate_train)

evaluate_uplift(
    "Constant treatment effect",
    constant_uplift,
    tau_test
)

print("Mean true uplift:", tau_test.mean())
print("SD of true uplift:", tau_test.std())

print(
    "Correlation between churn risk and true uplift:",
    np.corrcoef(churn_risk, tau_test)[0, 1]
)
```

| Metric | Interpretation |
|---|---|
| Correlation with truth | Higher positive values indicate better recovery of heterogeneity |
| RMSE | Lower values indicate more accurate treatment effect estimates |
| Mean predicted uplift | Checks whether the average effect is estimated correctly |
| Standard deviation | Checks whether the model underestimates or exaggerates heterogeneity |
| Qini coefficient | Higher values indicate better targeting performance |

If a model has a low correlation with true uplift and a higher RMSE than the constant-effect benchmark, its estimated heterogeneity may primarily represent noise.

### Step 6: Compare targeting the top 20% of customers

```python
def targeting_gain(scores, truth, fraction=0.2):

    n = max(1, int(len(scores) * fraction))

    selected = np.argsort(-scores, kind="stable")[:n]

    return np.sum(truth[selected])

gain_T = targeting_gain(uplift_T, tau_test)
gain_S = targeting_gain(uplift_S, tau_test)
gain_risk = targeting_gain(churn_risk, tau_test)
gain_oracle = targeting_gain(tau_test, tau_test)

n_target = max(1, int(len(tau_test) * 0.2))
gain_random = n_target * tau_test.mean()

print("T-learner:", round(gain_T, 4))
print("S-learner:", round(gain_S, 4))
print("Churn risk:", round(gain_risk, 4))
print("Random targeting:", round(gain_random, 4))
print("Oracle targeting:", round(gain_oracle, 4))

print("Extra churn prevented by T-learner:",
      round(gain_T - gain_risk, 4))

print("Extra churn prevented by S-learner:",
      round(gain_S - gain_risk, 4))

if gain_risk > 0:

    print("T-learner improvement (%):",
          round((gain_T / gain_risk - 1) * 100, 2))

    print("S-learner improvement (%):",
          round((gain_S / gain_risk - 1) * 100, 2))
```

Oracle targeting uses the true treatment effect to select customers. It represents the best possible targeting strategy at the specified budget on your simulated dataset.

## 5. Mechanism Check

### What data does an uplift model require that a churn model does not?

| Required data | Churn model | Uplift model |
|---|:---:|:---:|
| Customer characteristics | Yes | Yes |
| Observed churn outcomes | Yes | Yes |
| Treatment assignment | No | Yes |
| Treated and untreated customers | No | Yes |
| Credible causal identification strategy | No | Yes, for causal interpretation |

A churn model only requires customer characteristics and observed churn outcomes. An uplift model also requires information about which customers received the discount and which customers did not.

The fundamental problem is that we cannot observe both potential outcomes for the same customer:

\[
Y_i(0),\quad Y_i(1)
\]

Random assignment makes the treatment and control groups comparable in expectation, allowing us to estimate conditional treatment effects.

### Why does observational data not solve the identification problem?

Suppose a company gives discounts primarily to customers who are already likely to leave. These customers may still have higher churn rates than customers who do not receive discounts, even when the discounts are effective.

An uplift model trained directly on this observational data may confuse pre-existing differences between the groups with the effect of the discount.

Machine learning can improve prediction, but it cannot automatically eliminate confounding or establish causality. Observational uplift modeling requires additional identification assumptions, such as conditional unconfoundedness and overlap.

## 6. Evaluate: Expected findings

Given your simulation design, I would expect the following, subject to empirical verification:

- **Churn risk targeting:** May perform close to random targeting because churn risk is uncorrelated with treatment benefit. However, zero correlation alone does not guarantee that every risk-based ranking is ineffective.
- **T-learner:** May recover heterogeneous treatment effects but can produce noisy estimates because each model is trained on approximately half the data.
- **S-learner:** Uses all training observations but may underestimate heterogeneity if the model pays insufficient attention to the treatment variable or its interactions with customer characteristics.
- **Oracle targeting:** Provides the theoretical upper benchmark for treatment allocation at a fixed budget.

**The key conclusion is that predicting who will churn is not the same as predicting who can be persuaded to stay.** A model with excellent churn prediction accuracy can still be ineffective for discount allocation.

I cannot yet quantify how much better uplift targeting performs on your actual data or determine which learner successfully recovers heterogeneity. The original arrays are unavailable here. Running the above code in your existing notebook will produce the Qini coefficients, correlations with truth, RMSE values, and percentage improvements needed to answer those questions without fabricating results.

---

## Version 2 prompt

```text
The Qini curve method looks good. Please keep it, but revise the code to use my existing training and testing data without splitting again.



Please reuse my preprocessing pipeline, use `customers["discount"]` as the treatment, `customers["effect"]` as the true uplift, and `p_log` as the churn risk baseline.



Please also calculate the following on the test set:

- Mean estimated and true uplift by segment.
- RMSE and correlation between estimated and true uplift.
- True expected net revenue for risk targeting, T-learner, and S-learner at targeting depths of 10%, 20%, 30%, and 50%.

Use a customer value of $600 and a discount cost of $20. Keep the code simple and suitable for a beginner.
```

## Reply

The following code can be added directly to your existing notebook. It preserves your original training and testing split, reuses `prep` and `p_log`, and uses the recorded true uplift only for evaluation.

## 1. Prepare the existing data

```python
import numpy as np
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier

# Get treatment assignment using original indices
T_train = customers.loc[X_train.index, "discount"].to_numpy()
T_test = customers.loc[X_test.index, "discount"].to_numpy()

# Reuse existing preprocessing
uplift_prep = clone(prep)

X_tr = uplift_prep.fit_transform(
    X_train.drop(columns=["discount", "effect"], errors="ignore")
)

X_te = uplift_prep.transform(
    X_test.drop(columns=["discount", "effect"], errors="ignore")
)

# Convert sparse matrices to NumPy arrays if necessary
if hasattr(X_tr, "toarray"):
    X_tr = X_tr.toarray()

if hasattr(X_te, "toarray"):
    X_te = X_te.toarray()

y_tr = np.asarray(y_train).ravel()
y_te = np.asarray(y_test).ravel()
```

## 2. T-learner

Train two separate models for customers with and without discounts.

```python
model_0 = RandomForestClassifier(
    min_samples_leaf=30, random_state=42
)

model_1 = clone(model_0)

model_0.fit(X_tr[T_train == 0], y_tr[T_train == 0])
model_1.fit(X_tr[T_train == 1], y_tr[T_train == 1])

p0 = model_0.predict_proba(X_te)[:, 1]
p1 = model_1.predict_proba(X_te)[:, 1]

uplift_T = p0 - p1
```

## 3. S-learner

Train one model using the discount as an additional feature.

```python
X_train_S = np.column_stack([X_tr, T_train])

model_S = clone(model_0)
model_S.fit(X_train_S, y_tr)

X_test_0 = np.column_stack([X_te, np.zeros(len(X_te))])
X_test_1 = np.column_stack([X_te, np.ones(len(X_te))])

p0_S = model_S.predict_proba(X_test_0)[:, 1]
p1_S = model_S.predict_proba(X_test_1)[:, 1]

uplift_S = p0_S - p1_S
```

For both models, uplift is calculated as the predicted churn probability without a discount minus the predicted churn probability with a discount.

## 4. Qini curves

Keep the previous Qini curve method and use `p_log` as the risk targeting baseline.

```python
models = {
    "Risk targeting": np.asarray(p_log).ravel(),
    "T-learner": uplift_T,
    "S-learner": uplift_S
}

def qini_curve(scores):

    order = np.argsort(-scores)

    y = y_te[order]
    T = T_test[order]

    gain = np.cumsum(2 * y * (1 - T) - 2 * y * T)

    # Group identical prediction scores
    ends = np.r_[
        np.where(np.diff(scores[order]) != 0)[0],
        len(y) - 1
    ]

    x = np.r_[0, (ends + 1) / len(y)]
    gain = np.r_[0, gain[ends]]

    return x, gain
```

```python
plt.figure(figsize=(9, 5))

for name, scores in models.items():

    x, gain = qini_curve(scores)
    plt.plot(x, gain, label=name)

plt.plot([0, 1], [0, gain[-1]], "--", label="Random")

plt.xlabel("Fraction of customers targeted")
plt.ylabel("Estimated incremental customers retained")
plt.title("Qini Curves")
plt.legend()
plt.show()
```

## 5. Mean estimated and true uplift by segment

The recorded true uplift is introduced only at this evaluation stage.

```python
true_effect = customers.loc[X_test.index, "effect"].to_numpy()
segments = customers.loc[X_test.index, "segment"].to_numpy()

print("Segment | True Effect | T-learner | S-learner")

for s in np.unique(segments):

    mask = segments == s

    print(
        s,
        round(true_effect[mask].mean(), 4),
        round(uplift_T[mask].mean(), 4),
        round(uplift_S[mask].mean(), 4)
    )
```

The purpose is to determine whether both learners correctly identify Segment B as unresponsive and Segment C as the most responsive to discounts.

## 6. RMSE and correlation

```python
for name, scores in models.items():

    corr = np.corrcoef(scores, true_effect)[0, 1]

    print(name)
    print("Correlation:", round(corr, 4))

    if name != "Risk targeting":

        rmse = np.sqrt(np.mean((scores - true_effect)**2))

        print("RMSE:", round(rmse, 4))
```

Add a constant-effect benchmark to determine whether the estimated heterogeneity improves upon simply assuming everyone responds equally.

```python
average_effect = (
    y_tr[T_train == 0].mean()
    - y_tr[T_train == 1].mean()
)

baseline_rmse = np.sqrt(
    np.mean((average_effect - true_effect)**2)
)

print("Baseline RMSE:", round(baseline_rmse, 4))
```

RMSE is not calculated for risk targeting because churn probabilities are not treatment effect estimates.

## 7. True expected net revenue

Expected incremental net revenue is calculated using the recorded true effect rather than estimated uplift:

\[
\text{Net Revenue}
=600\sum_{i\in S}\tau_i-20N
\]

Where \(N\) is the number of targeted customers.

```python
depths = [0.1, 0.2, 0.3, 0.5]
revenues = {}

# Randomly break tied scores
tie_break = np.random.default_rng(42).random(len(X_test))

for name, scores in models.items():

    order = np.lexsort((tie_break, -scores))
    revenues[name] = []

    for depth in depths:

        n = int(len(X_test) * depth)
        selected = order[:n]

        revenue = 600 * true_effect[selected].sum() - 20 * n

        revenues[name].append(revenue)

        print(name, f"{depth:.0%}", f"${revenue:,.2f}")
```

## 8. Plot expected net revenue

```python
plt.figure(figsize=(9, 5))

for name, revenue in revenues.items():

    plt.plot(
        np.array(depths) * 100,
        revenue,
        marker="o",
        label=name
    )

plt.axhline(0, linestyle="--")
plt.xlabel("Targeting Depth (%)")
plt.ylabel("Expected Net Revenue ($)")
plt.title("Expected Net Revenue by Targeting Strategy")
plt.xticks([10, 20, 30, 50])
plt.legend()
plt.show()
```

## 9. How to interpret the results

| Metric | Interpretation |
|---|---|
| Qini curve | Higher indicates better targeting |
| Segment B uplift | Should be close to zero |
| Segment C uplift | Should have the highest value |
| Correlation | Higher positive correlation indicates better recovery of true heterogeneity |
| RMSE | Lower indicates more accurate uplift estimates |
| RMSE compared with baseline | Lower indicates improvement over a constant treatment effect |
| Expected net revenue | Higher indicates better economic performance |

The break-even uplift is:

\[
\frac{20}{600}=3.33\%
\]

A customer is profitable to target in expectation if the discount reduces their churn probability by more than **3.33 percentage points**.

**Implementation assumptions:** Your existing `prep` is configured for pretreatment features and does not require the `discount` or `effect` columns. The outcome `1` represents churn, `effect` represents the true reduction in churn probability, and `p_log` follows the original test set order.

No new data or training/testing split is generated. The actual numerical results will be available after running these cells in your notebook.

---

## Changes made from Version 1 to Version 2

- I asked the model to keep my original training and testing split instead of splitting the data again.
- I asked it to reuse my existing preprocessing pipeline to handle missing values and categorical features.
- I specified the exact treatment and true uplift columns in my dataset and kept true uplift separate from model training.
- I replaced the control model risk baseline with the predicted probabilities from my original logistic regression model (`p_log`).
- I requested mean estimated and true uplift for each segment, as well as RMSE and correlation on the held-out data.
- I expanded the evaluation from one targeting depth to four targeting depths and included both customer value and discount cost to calculate expected net revenue.
- I requested simpler code suitable for a beginner and retained the Qini curve approach.


---

## Final numerical results from the notebook

The following numbers are from the saved outputs in the final notebook, not from the original AI replies.

### Task 4.1: Mean discount effects on the test set

| Group | True effect | T-learner | S-learner |
|---|---:|---:|---:|
| A | 0.0787 | 0.0649 | 0.0451 |
| B | 0.0000 | -0.0024 | -0.0007 |
| C | 0.1195 | 0.1273 | 0.0718 |

### Task 4.1: Correlation and RMSE

| Method | Correlation with true effect | RMSE |
|---|---:|---:|
| Risk targeting | -0.1690 | — |
| T-learner | 0.6253 | 0.0700 |
| S-learner | 0.6800 | 0.0507 |
| Constant-effect baseline | — | 0.0590 |

### Task 4.1: True expected net revenue (USD)

| Targeting depth | Risk targeting | T-learner | S-learner |
|---|---:|---:|---:|
| 10% | -1321.64 | 20511.66 | 22217.85 |
| 20% | 1475.42 | 30350.61 | 34093.52 |
| 30% | 6563.18 | 38188.27 | 43442.76 |
| 50% | 22756.86 | 49420.66 | 55027.53 |

Net revenue improvement at 50% targeting (S-learner minus risk targeting): 32270.66, calculated before rounding the individual revenues.

### Task 4.2: Headline numbers

| Number | Value | Source |
|---|---:|---|
| Top targeting depth | 10% | Step 2.1 |
| Top-decile lift | 2.606 | Step 2.1 |
| Customer value (USD) | 600 | Step 2.1 |
| Discount cost per targeted customer (USD) | 20 | Step 2.1 |
| Targeting depth | 50% | Task 4.1 |
| S-learner net revenue (USD) | 55027.53 | Task 4.1 |
| Risk targeting net revenue (USD) | 22756.86 | Task 4.1 |
| Total experimental sample size | 14584 | Step 2.2 |
| Total experimental discount cost (USD) | 145840 | Step 2.2 |
