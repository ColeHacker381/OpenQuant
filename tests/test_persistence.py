import json
import pytest

from dataclasses import dataclass, replace
from datetime import datetime, timezone, timedelta
from enum import Enum
from fractions import Fraction

from scripts.experiment_sensitivity import (
    build_reference_simulator
)

from openquant.research import (
    MonteCarloConfig,
    MonteCarloRunner,
    ParallelConfig,
    BootstrapConfig,
    ExperimentDatabase,
    ExperimentPersistenceError,
    encode_snapshot,
    unpack_snapshot,
    snapshot_fingerprint,
    capture_environment,
    build_experiment_record,
    archive_monte_carlo
)

from openquant.research.persistence import (
    fingerprint,
    canonical_json,
    validate_experiment_id,
    read_experiment_file
)


# ==================================================
# Test types
# ==================================================

class ExampleEnum(str, Enum):

    ACTIVE = "active"


@dataclass(frozen=True)
class ExampleConfiguration:

    amount: int

    ratio: Fraction

    enabled: bool = True


# ==================================================
# Fixtures
# ==================================================

@pytest.fixture
def database(tmp_path):

    return ExperimentDatabase(
        tmp_path / "experiments"
    )


@pytest.fixture
def record():

    return build_experiment_record(
        name="Example experiment",

        configuration={
            "risk": 30_000,
            "reward_risk": Fraction(38, 25)
        },

        results={
            "cash_ev_cents": 10_000
        },

        tags=("test", "synthetic")
    )


@pytest.fixture
def runner():

    simulator = build_reference_simulator()

    simulator = replace(
        simulator,

        config=replace(
            simulator.config,
            maximum_sessions=20
        )
    )

    return MonteCarloRunner(
        simulator=simulator,

        config=MonteCarloConfig(
            trials=30,
            base_seed=42,
            allow_approximations=True
        )
    )


@pytest.fixture
def experiment(runner):

    return runner.run()


# ==================================================
# Snapshot encoding
# ==================================================

@pytest.mark.parametrize(
    "value",
    [
        None,
        True,
        False,
        100,
        -100,
        1.52,
        "OpenQuant"
    ]
)
def test_primitive_snapshot(value):

    assert encode_snapshot(value) == value


def test_fraction_snapshot():

    value = Fraction(38, 25)

    snapshot = encode_snapshot(value)

    assert snapshot["__kind__"] == "fraction"

    assert snapshot["numerator"] == 38

    assert snapshot["denominator"] == 25

    assert unpack_snapshot(snapshot) == value


def test_datetime_snapshot():

    value = datetime(
        2026, 1, 5, 14, 30,
        tzinfo=timezone.utc
    )

    snapshot = encode_snapshot(value)

    assert snapshot["__kind__"] == "datetime"

    assert unpack_snapshot(snapshot) == value


def test_datetime_normalized_to_utc():

    value = datetime(
        2026, 1, 5, 9, 30,

        tzinfo=timezone(
            timedelta(hours=-5)
        )
    )

    snapshot = encode_snapshot(value)

    restored = unpack_snapshot(snapshot)

    assert restored.hour == 14

    assert restored.utcoffset() == timedelta(0)


def test_naive_datetime_rejected():

    with pytest.raises(ExperimentPersistenceError):

        encode_snapshot(
            datetime(2026, 1, 5)
        )


def test_enum_snapshot():

    snapshot = encode_snapshot(
        ExampleEnum.ACTIVE
    )

    assert snapshot["__kind__"] == "enum"

    assert snapshot["value"] == "active"

    assert unpack_snapshot(snapshot) == "active"


def test_dataclass_snapshot():

    config = ExampleConfiguration(
        amount=30_000,
        ratio=Fraction(38, 25)
    )

    snapshot = encode_snapshot(config)

    assert snapshot["__kind__"] == "dataclass"

    restored = unpack_snapshot(snapshot)

    assert restored == {
        "amount": 30_000,
        "ratio": Fraction(38, 25),
        "enabled": True
    }


def test_nested_snapshot():

    value = {
        "risk": (100, 200, 300),

        "ratios": [
            Fraction(3, 2),
            Fraction(2)
        ],

        "settings": {
            "enabled": True
        }
    }

    assert unpack_snapshot(
        encode_snapshot(value)
    ) == value


def test_list_tuple_distinction():

    assert encode_snapshot(
        [1, 2]
    ) != encode_snapshot(
        (1, 2)
    )


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf")
    ]
)
def test_nonfinite_snapshot_rejected(value):

    with pytest.raises(ExperimentPersistenceError):

        encode_snapshot(value)


def test_nonstring_mapping_key_rejected():

    with pytest.raises(ExperimentPersistenceError):

        encode_snapshot({1: "invalid"})


def test_unsupported_snapshot_rejected():

    with pytest.raises(ExperimentPersistenceError):

        encode_snapshot(object())


def test_unknown_snapshot_kind_rejected():

    with pytest.raises(ExperimentPersistenceError):

        unpack_snapshot({
            "__kind__": "unsupported"
        })


# ==================================================
# Configuration fingerprints
# ==================================================

def test_canonical_dictionary_order():

    first = {
        "risk": 100,
        "reward": 200
    }

    second = {
        "reward": 200,
        "risk": 100
    }

    assert canonical_json(first) == canonical_json(second)

    assert fingerprint(first) == fingerprint(second)


def test_snapshot_fingerprint_reproducibility():

    configuration = ExampleConfiguration(
        amount=30_000,
        ratio=Fraction(38, 25)
    )

    assert snapshot_fingerprint(
        configuration
    ) == snapshot_fingerprint(
        configuration
    )


def test_changed_configuration_fingerprint():

    first = ExampleConfiguration(
        amount=30_000,
        ratio=Fraction(38, 25)
    )

    second = replace(
        first,
        amount=40_000
    )

    assert snapshot_fingerprint(
        first
    ) != snapshot_fingerprint(
        second
    )


def test_fraction_float_fingerprint_distinction():

    assert snapshot_fingerprint(
        Fraction(3, 2)
    ) != snapshot_fingerprint(
        1.5
    )


def test_boolean_integer_fingerprint_distinction():

    assert snapshot_fingerprint(
        True
    ) != snapshot_fingerprint(
        1
    )


# ==================================================
# Environment metadata
# ==================================================

def test_environment_capture():

    metadata = capture_environment()

    assert metadata.python_version

    assert metadata.python_implementation

    assert metadata.operating_system


def test_environment_without_repository(tmp_path):

    metadata = capture_environment(
        tmp_path / "nonexistent"
    )

    assert metadata.git_commit is None

    assert metadata.git_dirty is None


# ==================================================
# Experiment record
# ==================================================

def test_record_integrity(record):

    record.verify()


def test_record_payload_is_independent(record):

    payload = record.payload

    payload["name"] = "Modified"

    assert record.name == "Example experiment"

    record.verify()


def test_unique_experiment_ids():

    arguments = {
        "name": "Repeated experiment",

        "configuration": {
            "risk": 100
        },

        "results": {
            "ev": 500
        }
    }

    first = build_experiment_record(**arguments)

    second = build_experiment_record(**arguments)

    assert first.experiment_id != second.experiment_id

    assert (
        first.configuration_fingerprint
        == second.configuration_fingerprint
    )


def test_execution_does_not_change_config_fingerprint():

    arguments = {
        "name": "Execution comparison",

        "configuration": {
            "risk": 100
        },

        "results": {
            "ev": 500
        }
    }

    serial = build_experiment_record(
        **arguments,

        execution=ParallelConfig(workers=1)
    )

    parallel = build_experiment_record(
        **arguments,

        execution=ParallelConfig(workers=4)
    )

    assert (
        serial.configuration_fingerprint
        == parallel.configuration_fingerprint
    )


def test_tags_are_normalized():

    record = build_experiment_record(
        name="Tagged experiment",

        configuration={},

        results={},

        tags=("z", "a", "z")
    )

    assert record.payload["tags"] == ["a", "z"]


def test_raw_trials_flag():

    record = build_experiment_record(
        name="Raw example",

        configuration={},

        results={},

        raw_trials=(1, 2, 3)
    )

    assert record.has_raw_trials


def test_summary_only_flag(record):

    assert not record.has_raw_trials


def test_invalid_experiment_name():

    with pytest.raises(ValueError):

        build_experiment_record(
            name="",

            configuration={},

            results={}
        )


def test_invalid_tags():

    with pytest.raises(ValueError):

        build_experiment_record(
            name="Invalid tags",

            configuration={},

            results={},

            tags=("valid", "")
        )


# ==================================================
# Database operations
# ==================================================

def test_empty_database(database):

    assert database.list_ids() == ()

    assert database.load_all() == ()


def test_save_and_load(database, record):

    path = database.save(record)

    assert path.is_file()

    restored = database.get(
        record.experiment_id
    )

    assert restored == record


def test_database_exists(database, record):

    assert not database.exists(
        record.experiment_id
    )

    database.save(record)

    assert database.exists(
        record.experiment_id
    )


def test_database_list_ids(database, record):

    database.save(record)

    assert database.list_ids() == (
        record.experiment_id,
    )


def test_database_load_all(database, record):

    database.save(record)

    assert database.load_all() == (
        record,
    )


def test_missing_experiment(database):

    with pytest.raises(KeyError):

        database.get("a" * 32)


def test_duplicate_save_rejected(database, record):

    database.save(record)

    with pytest.raises(
        ExperimentPersistenceError,
        match="already exists"
    ):

        database.save(record)

    assert database.get(
        record.experiment_id
    ) == record


def test_search_by_name(database, record):

    database.save(record)

    assert database.search(
        name="EXAMPLE"
    ) == (record,)


def test_search_by_tag(database, record):

    database.save(record)

    assert database.search(
        tag="synthetic"
    ) == (record,)

    assert database.search(
        tag="unknown"
    ) == ()


def test_search_by_fingerprint(database, record):

    database.save(record)

    assert database.search(
        configuration_fingerprint=(
            record.configuration_fingerprint
        )
    ) == (record,)


def test_combined_search(database, record):

    database.save(record)

    assert database.search(
        name="Example",
        tag="synthetic"
    ) == (record,)

    assert database.search(
        name="Example",
        tag="unrelated"
    ) == ()


def test_temporary_file_cleanup(database, record):

    database.save(record)

    assert not tuple(
        database.root.glob("*.tmp")
    )


@pytest.mark.parametrize(
    "experiment_id",
    [
        "",
        "../outside",
        "/tmp/file",
        "a" * 31,
        "a" * 33,
        "G" * 32,
        True
    ]
)
def test_invalid_experiment_id(experiment_id):

    with pytest.raises(ExperimentPersistenceError):

        validate_experiment_id(experiment_id)


# ==================================================
# Integrity and corruption
# ==================================================

def test_modified_results_detected(database, record):

    path = database.save(record)

    data = json.loads(
        path.read_text()
    )

    data["payload"]["results"]["items"][
        "cash_ev_cents"
    ] = 999_999

    path.write_text(
        json.dumps(data)
    )

    with pytest.raises(
        ExperimentPersistenceError,
        match="integrity"
    ):

        database.get(record.experiment_id)


def test_modified_configuration_detected(
    database,
    record
):

    path = database.save(record)

    data = json.loads(
        path.read_text()
    )

    data["payload"]["configuration"]["items"][
        "risk"
    ] = 999_999

    # Recompute the outer checksum but not the
    # configuration fingerprint.

    data["integrity_fingerprint"] = fingerprint(
        data["payload"]
    )

    path.write_text(
        json.dumps(data)
    )

    with pytest.raises(
        ExperimentPersistenceError,
        match="Configuration fingerprint"
    ):

        database.get(record.experiment_id)


def test_corrupted_json_detected(database, record):

    path = database.save(record)

    path.write_text('{"payload":')

    with pytest.raises(ExperimentPersistenceError):

        database.get(record.experiment_id)


def test_duplicate_json_keys_rejected(tmp_path):

    path = tmp_path / "duplicate.json"

    path.write_text(
        '{"payload": {}, "payload": {}}'
    )

    with pytest.raises(
        ExperimentPersistenceError,
        match="Duplicate JSON key"
    ):

        read_experiment_file(path)


def test_unsupported_schema_detected(database, record):

    path = database.save(record)

    data = json.loads(
        path.read_text()
    )

    data["payload"]["schema_version"] = 999

    data["integrity_fingerprint"] = fingerprint(
        data["payload"]
    )

    path.write_text(
        json.dumps(data)
    )

    with pytest.raises(
        ExperimentPersistenceError,
        match="Unsupported experiment schema"
    ):

        database.get(record.experiment_id)


def test_filename_mismatch_detected(database, record):

    path = database.save(record)

    new_id = "f" * 32

    new_path = database.path_for(new_id)

    path.rename(new_path)

    with pytest.raises(
        ExperimentPersistenceError,
        match="Filename"
    ):

        database.get(new_id)


# ==================================================
# Monte Carlo integration
# ==================================================

def test_monte_carlo_archive(runner, experiment):

    record = archive_monte_carlo(
        "Monte Carlo test",

        runner,

        experiment,

        include_uncertainty=False
    )

    results = unpack_snapshot(
        record.payload["results"]
    )

    assert results["trial_count"] == 30

    assert results["uncertainty"] is None

    expected = sum(
        trial.net_cash_cents
        for trial in experiment.trials
    )

    assert (
        results["statistics"]["economics"][
            "total_net_cash_cents"
        ] == expected
    )


def test_archive_preserves_market_assumptions(
    runner,
    experiment
):

    record = archive_monte_carlo(
        "Configuration snapshot",

        runner,

        experiment,

        include_uncertainty=False
    )

    configuration = unpack_snapshot(
        record.payload["configuration"]
    )

    source = configuration["simulator"]["source"]

    assert source["win_probability"] == 0.41

    assert source["reward_risk"] == Fraction(38, 25)

    assert source["trades_per_session"] == 5


def test_archive_preserves_firm_revision(
    runner,
    experiment
):

    record = archive_monte_carlo(
        "Firm snapshot",

        runner,

        experiment,

        include_uncertainty=False
    )

    configuration = unpack_snapshot(
        record.payload["configuration"]
    )

    revision = configuration["simulator"]["revision"]

    ruleset = revision["firm"]["ruleset"]

    assert ruleset["account_size"] == 25_000

    assert ruleset["evaluation"]["profit_target"] == 1250


def test_archive_preserves_raw_trials(
    runner,
    experiment
):

    record = archive_monte_carlo(
        "Raw trial archive",

        runner,

        experiment,

        include_raw_trials=True,

        include_uncertainty=False
    )

    trials = unpack_snapshot(
        record.payload["raw_trials"]
    )

    assert len(trials) == experiment.trial_count

    assert [
        trial["seed"]
        for trial in trials
    ] == list(range(42, 72))

    assert sum(
        trial["simulation"]["lifecycle"]["net_cash_cents"]

        for trial in trials
    ) == sum(
        trial.net_cash_cents

        for trial in experiment.trials
    )


def test_archive_uncertainty(runner, experiment):

    record = archive_monte_carlo(
        "Uncertainty archive",

        runner,

        experiment,

        bootstrap=BootstrapConfig(
            resamples=100,
            seed=42
        )
    )

    results = unpack_snapshot(
        record.payload["results"]
    )

    interval = results["uncertainty"][
        "cash_ev_bootstrap"
    ]

    assert interval["sample_size"] == 30

    assert interval["confidence"] == 0.95

    assert interval["method"] == (
        "bootstrap_percentile_mean"
    )


def test_mismatched_trial_count(runner, experiment):

    incorrect = replace(
        runner,

        config=replace(
            runner.config,
            trials=31
        )
    )

    with pytest.raises(
        ExperimentPersistenceError,
        match="trial count"
    ):

        archive_monte_carlo(
            "Incorrect runner",

            incorrect,

            experiment,

            include_uncertainty=False
        )


def test_mismatched_seed_plan(runner, experiment):

    incorrect = replace(
        runner,

        config=replace(
            runner.config,
            base_seed=1000
        )
    )

    with pytest.raises(
        ExperimentPersistenceError,
        match="seeds"
    ):

        archive_monte_carlo(
            "Incorrect seeds",

            incorrect,

            experiment,

            include_uncertainty=False
        )


def test_complete_archive_round_trip(
    database,
    runner,
    experiment
):

    record = archive_monte_carlo(
        "Complete archive",

        runner,

        experiment,

        include_raw_trials=True,

        bootstrap=BootstrapConfig(
            resamples=100
        )
    )

    database.save(record)

    restored = database.get(
        record.experiment_id
    )

    assert restored == record

    assert restored.has_raw_trials

    restored.verify()