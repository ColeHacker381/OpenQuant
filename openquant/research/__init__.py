from .seeds import SeedPlan

from .monte_carlo import (
    MonteCarloConfig,
    MonteCarloRunner,
    MonteCarloResult,
    ExperimentMetadata,
    TrialResult,
    ExperimentConfigurationError
)


__all__ = [
    "SeedPlan",
    "MonteCarloConfig",
    "MonteCarloRunner",
    "MonteCarloResult",
    "ExperimentMetadata",
    "TrialResult",
    "ExperimentConfigurationError"
]

from .statistics import (
    ResearchStatistics,
    DistributionStatistics,
    DownsideStatistics,
    summarize_distribution,
    summarize_downside,
    summarize_experiment
)

from .reporting import format_research_report

__all__ += [
    "ResearchStatistics",
    "DistributionStatistics",
    "DownsideStatistics",
    "summarize_distribution",
    "summarize_downside",
    "summarize_experiment",
    "format_research_report"
]

from .uncertainty import (
    ConfidenceInterval,
    BootstrapConfig,
    PairedComparison,
    TailContribution,
    ExperimentUncertainty,
    wilson_interval,
    normal_mean_interval,
    bootstrap_mean_interval,
    compare_paired,
    analyze_upper_tail,
    required_sample_size,
    analyze_uncertainty
)

__all__ += [
    "ConfidenceInterval",
    "BootstrapConfig",
    "PairedComparison",
    "TailContribution",
    "ExperimentUncertainty",
    "wilson_interval",
    "normal_mean_interval",
    "bootstrap_mean_interval",
    "compare_paired",
    "analyze_upper_tail",
    "required_sample_size",
    "analyze_uncertainty"
]

from .parameters import (
    ParameterAxis,
    ParameterCandidate,
    ParameterSpace
)

from .optimization import (
    SearchObjective,
    SearchConstraints,
    SearchStage,
    SearchConfig,
    CandidateEvaluation,
    SearchStageResult,
    SearchResult,
    ConfirmationStatus,
    ParameterSearch
)

__all__ += [
    "ParameterAxis",
    "ParameterCandidate",
    "ParameterSpace",
    "SearchObjective",
    "SearchConstraints",
    "SearchStage",
    "SearchConfig",
    "CandidateEvaluation",
    "SearchStageResult",
    "SearchResult",
    "ConfirmationStatus",
    "ParameterSearch"
]

from .objectives import (
    ProfitObjective,
    FundedObjectiveRequest,
    RiskRewardCandidate,
    generate_evaluation_objectives,
    generate_funded_objectives,
    generate_risk_reward_candidates,
    required_funded_profit,
    build_objective_risk_axis
)

__all__ += [
    "ProfitObjective",
    "FundedObjectiveRequest",
    "RiskRewardCandidate",
    "generate_evaluation_objectives",
    "generate_funded_objectives",
    "generate_risk_reward_candidates",
    "required_funded_profit",
    "build_objective_risk_axis"
]

from .sensitivity import (
    MarketAssumptions,
    SensitivityScenario,
    ScenarioResult,
    SensitivityResult,
    SensitivityRunner,
    gross_expectancy_r,
    net_trade_expectancy_cents,
    break_even_win_probability
)

__all__ += [
    "MarketAssumptions",
    "SensitivityScenario",
    "ScenarioResult",
    "SensitivityResult",
    "SensitivityRunner",
    "gross_expectancy_r",
    "net_trade_expectancy_cents",
    "break_even_win_probability"
]

from .parallel import ParallelConfig

__all__ += [
    "ParallelConfig"
]


from .persistence import (
    ExperimentPersistenceError,
    ExperimentRecord,
    ExperimentDatabase,
    EnvironmentMetadata,
    capture_environment,
    encode_snapshot,
    unpack_snapshot,
    snapshot_fingerprint,
    build_experiment_record,
    archive_monte_carlo
)

__all__ += [
    "ExperimentPersistenceError",
    "ExperimentRecord",
    "ExperimentDatabase",
    "EnvironmentMetadata",
    "capture_environment",
    "encode_snapshot",
    "unpack_snapshot",
    "snapshot_fingerprint",
    "build_experiment_record",
    "archive_monte_carlo"
]

from .persistence import (
    archive_optimization,
    archive_sensitivity
)

from .archive_reporting import (
    ArchiveSummary,
    summarize_archive,
    format_archive_summary
)

__all__ += [
    "archive_optimization",
    "archive_sensitivity",
    "ArchiveSummary",
    "summarize_archive",
    "format_archive_summary"
]