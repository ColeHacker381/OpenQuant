# OpenQuant Research Engine

## Purpose

The research engine evaluates prop firm account lifecycle economics under configurable trading outcomes, firm rules and account management policies.

Synthetic experiments investigate economic feasibility. They do not establish real-world trading profitability.

## Research modules

| Module | Responsibility |
|---|---|
| `monte_carlo.py` | Deterministic account lifecycle experiments |
| `seeds.py` | Reproducible random seed allocation |
| `statistics.py` | Economic, lifecycle and distribution statistics |
| `uncertainty.py` | Confidence intervals, bootstrap and paired comparisons |
| `parameters.py` | Parameter search spaces |
| `optimization.py` | Staged search and independent confirmation |
| `objectives.py` | Rules-driven monetary objective generation |
| `sensitivity.py` | Fixed-policy robustness experiments |
| `parallel.py` | Optional deterministic multiprocessing |
| `persistence.py` | Experiment archival and configuration fingerprints |
| `reporting.py` | Research report formatting |
| `archive_reporting.py` | Archived experiment summaries |

## Standard research workflow

1. Construct or retrieve a firm ruleset revision.
2. Validate the ruleset and simulation capabilities.
3. Configure the outcome source.
4. Select stage-specific risk, session and payout policies.
5. Execute a Monte Carlo experiment using a documented seed plan.
6. Aggregate financial results and evaluate statistical uncertainty.
7. Archive important experiments with configuration and environment metadata.

## Research commands

```bash
python -m scripts.experiment_search --smoke
python -m scripts.experiment_sensitivity --smoke
python -m scripts.experiment_objectives
python -m scripts.experiment_uncertainty
python -m scripts.benchmark_parallel
```

## Experiment database

```bash
python -m scripts.experiment_archive list
python -m scripts.experiment_archive verify
python -m scripts.experiment_archive save all --raw-trials
```

Use summary-only archives for exploratory experiments and raw trial archives for important reference configurations.

## Financial regression references

Both reference configurations use fictional firm rules, a 41% Bernoulli win probability, 1.52 reward/risk, and fixed $5 execution costs.

| Parameter | Original control | Candidate 134 |
|---|---:|---:|
| Evaluation risk | $100 | $300 |
| Funded risk | $150 | $400 |
| Evaluation trade limit | Unlimited | 1/session |
| Trials | 1,000 | 10,000 |
| Base seed | 42 | 1,007,250 |
| Total net cash | -$15,958.40 | $1,037,047.80 |
| Mean cash EV | -$15.9584 | $103.70478 |
| Funded accounts | 224 | 3,610 |
| Accounts receiving payouts | 63 | 815 |
| Trades | 78,445 | 206,261 |
| Sessions | 16,117 | 120,699 |

These results are deterministic software regression targets, not expected real-world investment returns.

## Statistical conventions

- Monetary calculations use integer cents internally.
- Confidence intervals quantify uncertainty under the configured simulation model.
- Parameter selection and independent confirmation use disjoint seed ranges.
- Paired comparisons require compatible underlying market paths.
- Historical strategy validation must preserve chronological market dependence.
- Undefined economic ratios are represented by `None`.

## Execution

Serial execution is the default. Parallel execution is optional and must reproduce identical trial results.

Multiprocessing performance depends on workload, process startup costs and serialization overhead.

## Known limitations

- Synthetic outcomes do not establish actual strategy win rates.
- Transaction costs are currently simplified.
- Historical execution paths and contract sizing are not yet modeled.
- Firm-specific rules require independent verification.
- Portfolio capital constraints and correlated account outcomes are not yet implemented.
- Archived configurations are snapshots, not automatically executable objects.
- Archive integrity checks are not cryptographic authentication.

## Next development phase

Historical futures data ingestion, validation and execution replay will provide empirical trade outcomes to the existing research engine.

The strategy will be validated before optimizing its take-profit and stop-loss management or deploying account allocation policies.