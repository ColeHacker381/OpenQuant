OpenQuant Simulation Engine

Purpose

The OpenQuant simulation engine provides deterministic, event-driven modeling of prop firm account lifecycles. It separates account rules, market outcomes, trading policies, payout decisions, and external cash accounting.

Its primary objective is to support reproducible quantitative research into trading strategies and account management policies.

Architecture

Module	Responsibility
account	Runtime account state and historical records
accounting	Financial transactions and accounting invariants
engine	Financial event processing and rule enforcement
drawdown	Static, EOD and intraday drawdown
daily_loss	Daily loss limits and session locking
trading	Trading authorization
consistency	Exact percentage-based consistency calculations
evaluation	Evaluation success, failure and expiration
payout	Withdrawal eligibility and financial settlement
lifecycle	Stage transitions, resets, fees and lifetime accounting
outcomes	Synthetic and deterministic trade outcome sources
policies	Risk allocation, withdrawals, resets and activation
simulator	Complete account simulation
capabilities	Research capability and approximation diagnostics

Financial conventions

* Monetary quantities are represented using integer cents.
* Configured percentage boundaries use rational arithmetic where applicable.
* External expenses are separate from trading account balances.
* Withdrawals reduce account balances without erasing historical trading profit.
* Gross withdrawals and trader payout revenue are distinct quantities.
* Evaluation profits do not transfer into funded account capital.

Reproducibility

Built-in deterministic and seeded synthetic outcome sources produce repeatable results under identical configurations.

Strict and fast simulation modes enforce the same financial rules. Strict mode performs additional internal invariant checks.

Validation

OpenQuant distinguishes structural configuration validity, documented rule verification, and simulation capabilities.

Synthetic experiments may use explicitly acknowledged approximations. Real prop firm research requires additional verification of rule coverage and execution assumptions.

Current limitations

The reference simulator does not yet model complete historical market execution, overlapping positions, authoritative instrument sizing, exchange-specific calendars, realistic payout processing delays, forced liquidation fills, discretionary live reviews, or shared portfolio budgets.

Synthetic fixed-probability trade distributions are not evidence that a real trading strategy possesses a statistical edge.

Testing and benchmarking

Run the regression suite:

pytest

Run the financial event benchmark:

python -m scripts.benchmark_engine

Run the lifecycle benchmark:

python -m scripts.benchmark_lifecycle

Run CPU profiling:

python -m scripts.profile_lifecycle

Run memory profiling:

python -m scripts.profile_lifecycle --memory

All performance optimizations must preserve deterministic financial results and pass the complete regression suite.

Research interpretation

Expected net cash is calculated from simulated external revenues minus external expenses over a specified research horizon. Remaining unwithdrawn account profit is not automatically treated as trader cash.

Positive simulated expected value does not establish real-world profitability. Strategy validation, model uncertainty, execution costs, portfolio correlations, and capital constraints must be investigated separately.