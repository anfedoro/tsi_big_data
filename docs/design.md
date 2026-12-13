# Lifecycle and evaluation

The unit of analysis is a pair of adjacent daytime half-hours. A move beyond a price boundary during the second block has no effect on the label if the close returns inside. The data product supports a market researcher checking forecast reliability. It has no order execution or portfolio access.

| Stage | Implementation | Evidence or decision |
| --- | --- | --- |
| Problem definition | Next close relative to an observed range | Compare probabilities and winning classes separately |
| Identification and acquisition | Manifest, Kaggle CSV and separate Yahoo JSON adapter | A changed snapshot stops preparation. The provider symbol and granularity must match. |
| Preparation | New York time, complete grids, same-day pairs | 1,048,575 rows, 292,878 daytime minutes, 9,752 complete blocks, 8,983 pairs |
| Modelling | Gap, body and two wicks in ticks. Continuous and discrete encoders | Training-only scales or cutoffs, a frozen class order and checkpoint hash |
| Evaluation | Day-level development split, confusion matrices and probability loss | Compare to training frequencies and inspect errors outside the range |
| Deployment | FastAPI, Dash and local SQLite, packaged by GitHub Actions | Loading once avoids repeated checkpoint work. Existing benchmarks describe the earlier local service. |
| Monitoring | Actual issue time, frozen inputs and probabilities, target completeness and separate hashes | No historical backfill. Missing outcomes stay pending. |

CRISP-DM supplies the six project phases, including business understanding and evaluation. CRISP-ML(Q) combines problem and data understanding and explicitly adds monitoring and maintenance. Both allow iteration. In this application monitoring matters because the source can change without a change to the model. A separate service check, input check and outcome check help distinguish the cause of an error. The source hash identifies bytes. It cannot establish the correctness of a provider's time convention.

## Interpreting the numbers

On 1,783 development cases, always choosing inside gives 940 correct answers. Continuous v1 gives 941. Of 464 above and 379 below observations, it correctly identifies only one above and no below closes. The token reference identifies 25 above and six below, while missing 29 inside cases. Accuracy alone hides this difference. The frequency baseline has log loss 1.0173, Continuous v1 has 0.9416 and the token reference has 0.9875. Lower is better. These scores use all three probabilities. A lower loss does not establish a profitable strategy or a reliable warning about breakouts.

The historical clock treats Kaggle labels as minute ends. Yahoo epochs are interpreted as minute starts. The adapters keep their records separate. The dashboard never sends future bars to the prediction endpoint. A forecast may be issued after the first target minute due to feed delay. Its issue timestamp remains visible. A rolling provider window cannot recover every minute lost during a long outage.

## Operational boundaries

GitHub stores source and versioned model artifacts. The hosted runner builds a CPU image and checks the transformation and ledger logic with generated examples. The package can be distributed without market snapshots. The workstation stores accepted quotes and prediction history. In a shared deployment the next step would be separate access roles, authenticated requests, retention limits, encrypted managed storage and one designated ingestion worker. The current service assumes a trusted local user. Anyone with local access to the dashboard can inspect the recent ledger.

A production review would compare provider timestamps and contract identifiers, measure missing target coverage and evaluate a frozen model on later dates. If the instrument definition changes, pause comparison across the change. Retraining is an explicit action. Retain the old image digest and data snapshot for rollback.

## Sources

- TSI, Lecture 1, Big Data Lifecycle Models, 2026, slides 15, 36 and 38.
- [Studer et al., Towards CRISP-ML(Q), 2021](https://arxiv.org/abs/2003.05155).
- [TGT Analytics, NQ Futures, one-minute bars](https://www.kaggle.com/datasets/tgtanalytics/nq-futures-1min-bar-2022-2025).
- [Yahoo Finance, NQ=F](https://finance.yahoo.com/quote/NQ%3DF/).
- [FastAPI lifespan events](https://fastapi.tiangolo.com/advanced/events/) and [Dash callbacks](https://dash.plotly.com/basic-callbacks).
