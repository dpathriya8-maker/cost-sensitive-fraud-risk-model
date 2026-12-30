![Fraud alerts chosen by money lost](docs/cover.png)

# Cost-Sensitive Fraud Risk Model

Decides which card payments to stop, based on how much money each choice would lose.

**Result: the cost of fraud and false alarms fell from $332K to $161K on 88,581 test payments, using the same model with a better decision rule.**

`LightGBM` · `XGBoost` · `CatBoost` · `Optuna` · `SHAP` · `FastAPI`

## The project in 20 seconds

<p>
<img src="docs/demo.gif" width="49%" alt="Animation: a $500 payment with a 22.6% chance of fraud. The usual rule lets it through; the money rule stops it">
<a href="docs/poster.png"><img src="docs/poster.png" width="49%" alt="Poster: the problem, what I built and the result. Cost falls from $332K to $161K"></a>
</p>

## The problem

Only 3.5% of payments are fraud, so a model that always says "fine" is right 96.5% of the time and useless. And mistakes don't cost the same: missing a $500 fraud costs $500, while wrongly stopping a good customer costs far less.

Data: [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) on Kaggle. 590,540 payments and 431 features.

## How it works

```mermaid
flowchart LR
    A[Payments] --> B[Split by time<br/>train on the past]
    B --> C[Compare 3 models]
    C --> D[Tune the best one]
    D --> E[Correct the<br/>probabilities]
    E --> F[Stop the payment if<br/>expected loss is higher]
    F --> G[Give reasons<br/>and watch for drift]
```

The rule: stop a payment when `chance of fraud × amount` is more than `chance it is fine × $10`. So a large payment is stopped at a much lower chance of fraud than a small one. The $10 cost of a false alarm is my assumption.

## Results

**Cost on the test period**

| Rule | Cost | Payments stopped | Frauds caught, of about 3,080 |
|---|---|---|---|
| Stop nothing | $469,608 | 0 | 0 |
| Usual cut-off of 0.5 | $332,344 | 1,758 | 1,301 |
| Best F1 cut-off | $283,650 | 2,699 | 1,589 |
| Cost rule, uncorrected probabilities | $309,568 | 1,684 | 1,251 |
| **Cost rule, corrected probabilities** | **$161,369** | 7,008 | 2,011 |

**Three models compared** on the validation period

| Model | PR-AUC | ROC-AUC | Training time |
|---|---|---|---|
| **LightGBM** | **0.656** | **0.928** | 350 s |
| XGBoost | 0.599 | 0.915 | 954 s |
| CatBoost | 0.595 | 0.909 | 2,346 s |

I tuned LightGBM only, and tuning added very little (0.656 to 0.660).

## What I learned

- **Correcting the probabilities mattered most.** The raw model was too sure that payments were fine. Fixing that took the cost rule from $310K to $161K.
- **A random split would have misled me.** It gave an AUC of 0.953, against 0.920 when testing on later payments.

## Limits

- PR-AUC fell from 0.66 on validation to 0.54 on the later test period after correction (0.56 before it).
- I didn't build features that follow one customer over time, which strong solutions to this problem use.
- The model hasn't been used on live payments.

## Run it

- **Train:** open `notebooks/fraud_pipeline.ipynb` on Kaggle, attach the competition data and choose Run All. This creates the files in `models/`.
- **Serve:** with those files in place, run `pip install -r requirements-serve.txt`, then `uvicorn api.main:app --port 8000`. A `Dockerfile` is included.
- **Try without data:** on a local machine, the notebook makes a small fake table so every cell runs. Those numbers aren't results.

| Path | What it does |
|---|---|
| `notebooks/fraud_pipeline.ipynb` | The full pipeline |
| `notebooks/concepts_playground.ipynb` | Small worked examples of the methods |
| `src/fraud_service.py`, `api/` | Scoring service: risk, decision and top 3 reasons |
| `reports/` | Results and charts, written by the notebook |
