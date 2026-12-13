# MLForge

[![tests](https://github.com/Sanchitrana448/mlforge/actions/workflows/ci.yml/badge.svg)](https://github.com/Sanchitrana448/mlforge/actions/workflows/ci.yml) [![licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)

Live: https://mlforge-o15e.onrender.com  
*(free tier, so it may take ~50s to wake outside weekday daytime)*

**Try it in one click:** open the live demo and press "Simulate 100 predictions", then "Simulate 100 drifted predictions" to watch the drift flag fire. Normal traffic is drawn from the same generator the model was trained on, so it should read as stable.

A customer churn pipeline that includes the steps demos often leave out: data validation, model comparison on a three-way split, a versioned model registry, a served API, and drift monitoring against the training data.

## Screenshots

![MLForge decision-threshold picker with the cost curve and recommended operating point](docs/dashboard.png)
*Model metrics, live prediction counters and the cost table behind the recommended 0.1 threshold.*

![MLForge feature drift bars with the drifted features flagged](docs/drift.png)
*After "Simulate drifted predictions" (screenshot from before PSI was added): `monthly_charge`, `num_support_tickets` and `late_payments_last_year` are flagged as drifted.*

## Results

Latest run, 5,000 rows, seed 42, churn base rate 24.1%:

| | accuracy | precision | recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| validation | 0.799 | 0.653 | 0.354 | 0.459 | 0.806 |
| held-out test | 0.771 | 0.545 | 0.304 | 0.390 | 0.764 |

The ROC-AUC looks fine, but the recall is low, and recall is the number that matters here.

At the default 0.5 threshold the model catches about 30% of the customers who actually churn. For retention that is close to useless, because you would miss two thirds of the people you wanted to keep. The accuracy of 0.771 also says less than it seems to: predicting "nobody churns" scores 0.759 on a 24% base rate.

A better model would not fix this. A better threshold does. A retention offer costs maybe £20, while a lost customer costs the rest of their lifetime value, and that ratio should set the operating point instead of 0.5. Lowering the threshold trades precision for recall, and with a validation AUC of 0.806 there is enough signal to trade on. The served default is still 0.5. I left it that way and wrote the gap down here instead of quietly tuning it.

I then measured the fix. Assuming a £20 offer and a £200 lost customer, a threshold chosen on the validation set (0.1) raises test recall from 0.30 to 0.90 and cuts total cost by about 48%, at the price of flagging 70% of customers. The full table, and why that last number is a warning and not a win, is in [RESULTS.md](RESULTS.md). Pass `?threshold=0.1` to `/predict` to use it. `GET /model` returns the `operating_point` block.

## Structure

```
data generation + validation
  -> stratified train/val/test split (70/15/15)
  -> fit logistic regression, random forest, gradient boosting
  -> pick best by validation ROC-AUC
  -> re-evaluate that one on the test set
  -> save to registry (versioned .joblib + metadata JSON + current pointer)
  -> serve
  -> drift check against training feature stats
```

The model is chosen on the validation set, and the final numbers come from a test set that played no part in the choice. Choosing and reporting on the same data gives an optimistic number.

## Data

The dataset is synthetic, generated in `app/data.py` from a seeded logistic model over tenure, contract type, monthly charge, support tickets, late payments and usage. Real churn data that can be redistributed is hard to find. With a generator, the relationship between features and label is known, so the model's behaviour can be checked against it.

The downside is that synthetic data is cleaner than real data. The pipeline is the point of this project, not the model's absolute score.

## Running it

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

A model trains automatically on first boot if the registry is empty. Dashboard at http://localhost:8000. To train explicitly:

```bash
python -m app.train
```

## API

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/predict` | Single prediction (optional `?threshold=`) |
| `POST` | `/batch-predict` | Batch (up to 100 records) |
| `POST` | `/train?n_rows=5000` | Retrain and hot-swap the serving model (needs `X-Admin-Token`; 1,000-20,000 rows) |
| `GET` | `/model` | Full metadata: candidates, metrics, feature stats |
| `GET` | `/metrics` | Live serving metrics |
| `GET` | `/drift` | Per-feature drift vs training distribution |
| `GET` | `/predictions/recent` | Recent prediction log |
| `GET` | `/health` | Liveness and whether a model is loaded |
| `POST` | `/live/simulate?n=100&drifted=false` | Send 1-200 demo requests, in-distribution or drifted (dashboard demo) |
| `POST` | `/live/reset` | Clear live samples and the prediction log (dashboard demo) |

The live demo is public, so `/train` is switched off unless the server has an `ADMIN_TOKEN` environment variable, and then needs that value in the `X-Admin-Token` header. Without this, any visitor could replace the model everyone sees, or ask for millions of rows and crash a 512 MB instance.

## Drift detection

`/drift` runs two checks per feature, and either one flags it:

- **Mean shift**: how far the live mean has moved, in training standard deviations, flagged past 2.5. It is easy to read, but it only sees the centre.
- **PSI** (population stability index): the training values are binned at training time (quintiles for continuous features, one bin per value for discrete ones) and stored with the model; live traffic is compared bin by bin, flagged above 0.25. It sees changes in shape as well as in the mean.

The mean check alone missed every case where the distribution changed shape but kept its centre. From `eval/run_eval.py`, over 200 seeded batches of 100 requests:

| Change in monthly_charge | Mean check | PSI |
|---|---|---|
| Splits into two groups, same mean | 0% | 100% |
| Spread doubles, same mean | 0% | 81% |
| Mean +1 sd | 0% | 100% |
| Mean +3 sd | 100% | 100% |

PSI is biased upwards on small samples, so it is only computed from 100 live requests, and uses 5 bins rather than 10: in simulation, 10 bins on 100 unchanged requests raised a false alarm about 4% of the time. With these settings, unchanged traffic flagged a feature in 2 of 200 batches.

Live samples are capped at the last 2,000 and predictions at the last 500, so memory stays bounded.

## Tests

```bash
pytest tests/ -v
```

There are 30 tests:

- Data: dataset shape and validity, seed reproducibility, and validation catching missing columns and an out-of-range target.
- Drift: matching distributions not flagged, a large shift flagged, and empty input returning an empty report instead of dividing by zero.
- Operating point: the cost arithmetic, thresholds moving the right way as costs change, and the threshold override on `/predict`.
- End to end: drifted traffic being flagged through the API.
- API limits (10 tests): `/train` refusing a missing or wrong token and an out-of-range `n_rows`, retraining with the token hot-swapping the model, and caps on batch size and the recent-predictions limit.
- PSI (8 tests): bins for discrete and continuous features, in-distribution traffic not flagged, a split around the same mean caught by PSI but not the mean check, PSI waiting for enough samples, unseen discrete values counting, older models without bins still getting the mean check, and the dashboard's simulated normal and drifted traffic reading the right way through the API.

## Evaluation

```
python eval/run_eval.py
```

Retrains with seed 42 and writes [RESULTS.md](RESULTS.md): the three-model comparison, held-out test metrics, the operating-point table and the drift detection table above. CI runs it on every push. The dashboard's "Simulate 100 drifted predictions" button lets you watch the drift check fire.

## Limitations

- No experiment tracking. MLflow or W&B would replace the hand-rolled metadata JSON.
- Retraining is synchronous and blocks the request. That is fine at this scale but wouldn't be at a larger one.
- The registry is the local filesystem, so on an ephemeral host it resets and retrains on boot.
- The served default threshold is still 0.5. The recommended one is computed and exposed, not applied. The cost model assumes every offer works.
- Hyperparameters are fixed. No search.

## Stack

Python, FastAPI, scikit-learn, pandas, numpy, joblib, Docker, pytest.
