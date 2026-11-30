from dataclasses import dataclass, fields, is_dataclass
from datetime import datetime, timezone
from enum import Enum
from fractions import Fraction
from pathlib import Path
from math import isfinite
from collections.abc import Mapping

import hashlib
import json
import os
import platform
import subprocess
import tempfile
import uuid


from .monte_carlo import (
    MonteCarloRunner,
    MonteCarloResult
)

from .statistics import summarize_experiment

from .uncertainty import (
    BootstrapConfig,
    analyze_uncertainty
)

from ..simulation.money import dollars_to_cents




EXPERIMENT_SCHEMA_VERSION = 1


class ExperimentPersistenceError(ValueError):
    pass


def qualified_type(value) -> str:

    cls = type(value)

    return f"{cls.__module__}.{cls.__qualname__}"


def encode_snapshot(value):

    if isinstance(value, Enum):

        return {
            "__kind__": "enum",
            "type": qualified_type(value),
            "value": encode_snapshot(value.value)
        }

    if value is None or type(value) in (
        bool, int, str
    ):
        return value

    if type(value) is float:

        if not isfinite(value):
            raise ExperimentPersistenceError(
                "Cannot encode nonfinite numbers"
            )

        return value

    if isinstance(value, Fraction):

        return {
            "__kind__": "fraction",
            "numerator": value.numerator,
            "denominator": value.denominator
        }

    if isinstance(value, datetime):

        if value.utcoffset() is None:
            raise ExperimentPersistenceError(
                "Datetime must be timezone-aware"
            )

        return {
            "__kind__": "datetime",
            "value": value.astimezone(
                timezone.utc
            ).isoformat()
        }

    if isinstance(value, Path):

        return {
            "__kind__": "path",
            "value": str(value)
        }

    if is_dataclass(value) and not isinstance(value, type):

        return {
            "__kind__": "dataclass",
            "type": qualified_type(value),

            "fields": {
                item.name: encode_snapshot(
                    getattr(value, item.name)
                )
                for item in fields(value)
            }
        }

    if isinstance(value, (tuple, list)):

        return {
            "__kind__": (
                "tuple"
                if isinstance(value, tuple)
                else "list"
            ),

            "items": [
                encode_snapshot(item)
                for item in value
            ]
        }

    if isinstance(value, Mapping):

        if any(type(key) is not str for key in value):

            raise ExperimentPersistenceError(
                "Mapping keys must be strings"
            )

        return {
            "__kind__": "mapping",

            "items": {
                key: encode_snapshot(item)
                for key, item in value.items()
            }
        }

    raise ExperimentPersistenceError(
        f"Unsupported snapshot type: {qualified_type(value)}"
    )

def canonical_json(value) -> str:

    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False
    )


def fingerprint(value) -> str:

    content = canonical_json(value)

    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()


def snapshot_fingerprint(value) -> str:

    return fingerprint(
        encode_snapshot(value)
    )


@dataclass(frozen=True)
class EnvironmentMetadata:

    python_version: str

    python_implementation: str

    operating_system: str

    architecture: str

    logical_cpus: int | None

    git_commit: str | None

    git_dirty: bool | None


def run_git(
    arguments: tuple[str, ...],
    repository: Path | None = None
) -> str | None:

    try:

        result = subprocess.run(
            ["git", *arguments],

            cwd=repository,

            capture_output=True,

            text=True,

            check=True,

            timeout=5
        )

    except (
        OSError,
        subprocess.SubprocessError
    ):

        return None

    return result.stdout.strip()


def capture_environment(
    repository: Path | None = None
) -> EnvironmentMetadata:

    commit = run_git(
        ("rev-parse", "HEAD"),
        repository
    )

    status = run_git(
        ("status", "--porcelain"),
        repository
    )

    return EnvironmentMetadata(
        python_version=platform.python_version(),

        python_implementation=(
            platform.python_implementation()
        ),

        operating_system=platform.platform(),

        architecture=platform.machine(),

        logical_cpus=os.cpu_count(),

        git_commit=commit,

        git_dirty=(
            None if status is None else bool(status)
        )
    )

@dataclass(frozen=True)
class ExperimentRecord:

    experiment_id: str

    payload_json: str

    integrity_fingerprint: str

    @classmethod
    def create(cls, payload: dict):

        content = canonical_json(payload)

        return cls(
            experiment_id=payload["experiment_id"],

            payload_json=content,

            integrity_fingerprint=fingerprint(payload)
        )

    @property
    def payload(self) -> dict:

        return json.loads(
            self.payload_json
        )

    @property
    def name(self) -> str:

        return self.payload["name"]

    @property
    def configuration_fingerprint(self) -> str:

        return self.payload[
            "configuration_fingerprint"
        ]

    @property
    def created_at(self) -> str:

        return self.payload["created_at"]

    @property
    def has_raw_trials(self) -> bool:

        return self.payload["raw_trials"] is not None

    def verify(self) -> None:

        payload = self.payload

        if (
            payload["schema_version"]
            != EXPERIMENT_SCHEMA_VERSION
        ):
            raise ExperimentPersistenceError(
                "Unsupported experiment schema"
            )

        if payload["experiment_id"] != self.experiment_id:

            raise ExperimentPersistenceError(
                "Experiment ID mismatch"
            )

        if fingerprint(payload) != self.integrity_fingerprint:

            raise ExperimentPersistenceError(
                "Experiment integrity check failed"
            )

        if fingerprint(
            payload["configuration"]
        ) != self.configuration_fingerprint:

            raise ExperimentPersistenceError(
                "Configuration fingerprint mismatch"
            )

    def to_dict(self) -> dict:

        self.verify()

        return {
            "payload": self.payload,

            "integrity_fingerprint": (
                self.integrity_fingerprint
            )
        }

    @property
    def experiment_type(self) -> str:

        payload = self.payload

        if "experiment_type" in payload:

            return payload["experiment_type"]

        # Backward compatibility with existing archives.

        results = unpack_snapshot(
            payload["results"]
        )

        if "statistics" in results:
            return "monte_carlo"

        if "sensitivity" in results:
            return "sensitivity"

        if "optimization" in results:
            return "optimization"

        return "generic"


def build_experiment_record(
    *,
    name: str,
    configuration: dict,
    results: dict,
    execution=None,
    raw_trials=None,
    tags: tuple[str, ...] = (),
    notes: str = "",
    repository: Path | None = None,
    experiment_type: str = "generic"
) -> ExperimentRecord:

    if (
        not isinstance(experiment_type, str)
        or not experiment_type.strip()
    ):

        raise ValueError(
            "Experiment type cannot be empty"
        )

    if not isinstance(name, str) or not name.strip():

        raise ValueError(
            "Experiment name cannot be empty"
        )

    if not isinstance(configuration, dict):

        raise TypeError(
            "Configuration must be a dictionary"
        )

    if not isinstance(results, dict):

        raise TypeError(
            "Results must be a dictionary"
        )

    if (
        not isinstance(tags, tuple)
        or any(
            not isinstance(tag, str)
            or not tag.strip()
            for tag in tags
        )
    ):

        raise ValueError("Invalid experiment tags")

    if not isinstance(notes, str):

        raise TypeError("Notes must be a string")

    configuration_snapshot = encode_snapshot(
        configuration
    )

    payload = {
        "schema_version": EXPERIMENT_SCHEMA_VERSION,

        "experiment_id": uuid.uuid4().hex,

        "name": name.strip(),

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "tags": sorted(set(tags)),

        "notes": notes,

        "configuration": configuration_snapshot,

        "configuration_fingerprint": fingerprint(
            configuration_snapshot
        ),

        "execution": encode_snapshot(execution),

        "environment": encode_snapshot(
            capture_environment(repository)
        ),

        "results": encode_snapshot(results),

        "raw_trials": encode_snapshot(raw_trials),

        "experiment_type": experiment_type
    }

    return ExperimentRecord.create(payload)

def archive_monte_carlo(
    name: str,
    runner: MonteCarloRunner,
    experiment: MonteCarloResult,
    *,
    include_raw_trials: bool = False,
    include_uncertainty: bool = True,
    bootstrap: BootstrapConfig = BootstrapConfig(),
    tags: tuple[str, ...] = (),
    notes: str = "",
    repository: Path | None = None,
    experiment_type="monte_carlo"
) -> ExperimentRecord:

    if type(include_raw_trials) is not bool:
        raise TypeError("Invalid raw trial flag")

    if type(include_uncertainty) is not bool:
        raise TypeError("Invalid uncertainty flag")

    if experiment.trial_count != runner.config.trials:

        raise ExperimentPersistenceError(
            "Experiment trial count does not match runner"
        )

    expected_seeds = tuple(
        runner.config.seed_plan.seed_for(index)
        for index in range(runner.config.trials)
    )

    actual_seeds = tuple(
        trial.seed
        for trial in experiment.trials
    )

    if actual_seeds != expected_seeds:

        raise ExperimentPersistenceError(
            "Experiment seeds do not match runner"
        )

    simulator = runner.simulator

    revision = simulator.revision

    funded = revision.firm.ruleset.funded

    drawdown = (
        dollars_to_cents(funded.drawdown.amount)
        if funded is not None
        else None
    )

    statistics = summarize_experiment(
        experiment,

        funded_drawdown_cents=drawdown
    )

    uncertainty = None

    if include_uncertainty:

        uncertainty = analyze_uncertainty(
            experiment,
            bootstrap
        )

    configuration = {
        "simulator": simulator,

        "monte_carlo": runner.config
    }

    expected_fingerprint = snapshot_fingerprint(
        configuration
    )

    if experiment.configuration_fingerprint is None:

        raise ExperimentPersistenceError(
            "Experiment is missing configuration provenance"
        )

    if (
        experiment.configuration_fingerprint
        != expected_fingerprint
    ):

        raise ExperimentPersistenceError(
            "Experiment configuration fingerprint "
            "does not match runner"
        )

    results = {
        "trial_count": experiment.trial_count,

        "statistics": statistics,

        "uncertainty": uncertainty,

        "uncertainty_configuration": (
            bootstrap
            if include_uncertainty
            else None
        ),

        "elapsed_seconds": experiment.elapsed_seconds
    }

    return build_experiment_record(
        name=name,

        configuration=configuration,

        results=results,

        execution=runner.execution,

        raw_trials=(
            experiment.trials
            if include_raw_trials
            else None
        ),

        tags=tags,

        notes=notes,

        repository=repository,

        experiment_type=experiment_type
    )

def validate_experiment_id(experiment_id: str) -> None:

    if (
        not isinstance(experiment_id, str)
        or len(experiment_id) != 32
        or any(
            character not in "0123456789abcdef"
            for character in experiment_id
        )
    ):

        raise ExperimentPersistenceError(
            "Invalid experiment ID"
        )


def reject_duplicate_keys(pairs):

    result = {}

    for key, value in pairs:

        if key in result:

            raise ExperimentPersistenceError(
                f"Duplicate JSON key: {key}"
            )

        result[key] = value

    return result


def reject_nonfinite_constant(value):

    raise ExperimentPersistenceError(
        f"Invalid JSON constant: {value}"
    )


def read_experiment_file(
    path: Path
) -> ExperimentRecord:

    try:

        data = json.loads(
            path.read_text(encoding="utf-8"),

            object_pairs_hook=reject_duplicate_keys,

            parse_constant=reject_nonfinite_constant
        )

        if not isinstance(data, dict):
            raise ValueError("Invalid archive envelope")

        if set(data) != {
            "payload",
            "integrity_fingerprint"
        }:
            raise ValueError("Invalid archive envelope")

        payload = data["payload"]

        experiment_id = payload["experiment_id"]

        validate_experiment_id(experiment_id)

        record = ExperimentRecord(
            experiment_id=experiment_id,

            payload_json=canonical_json(payload),

            integrity_fingerprint=(
                data["integrity_fingerprint"]
            )
        )

        record.verify()

        return record

    except (
        OSError,
        ValueError,
        KeyError,
        TypeError
    ) as error:

        raise ExperimentPersistenceError(
            f"Unable to load experiment {path}: {error}"
        ) from error

@dataclass(frozen=True)
class ExperimentDatabase:

    root: Path = Path("data/experiments")

    def __post_init__(self):

        object.__setattr__(
            self,
            "root",
            Path(self.root)
        )

    def path_for(
        self,
        experiment_id: str
    ) -> Path:

        validate_experiment_id(experiment_id)

        return self.root / f"{experiment_id}.json"

    def exists(
        self,
        experiment_id: str
    ) -> bool:

        return self.path_for(
            experiment_id
        ).is_file()

    def save(
        self,
        record: ExperimentRecord
    ) -> Path:

        record.verify()

        destination = self.path_for(
            record.experiment_id
        )

        self.root.mkdir(
            parents=True,
            exist_ok=True
        )

        temporary_path = None

        try:

            with tempfile.NamedTemporaryFile(
                mode="w",

                encoding="utf-8",

                dir=self.root,

                prefix=".experiment-",

                suffix=".tmp",

                delete=False
            ) as temporary:

                temporary_path = Path(
                    temporary.name
                )

                json.dump(
                    record.to_dict(),

                    temporary,

                    indent=2,

                    sort_keys=True,

                    ensure_ascii=False,

                    allow_nan=False
                )

                temporary.write("\n")

                temporary.flush()

                os.fsync(temporary.fileno())

            # Publish the completed file without
            # replacing an existing experiment.

            os.link(
                temporary_path,
                destination
            )

        except FileExistsError as error:

            raise ExperimentPersistenceError(
                "Experiment already exists"
            ) from error

        except OSError as error:

            raise ExperimentPersistenceError(
                f"Unable to save experiment: {error}"
            ) from error

        finally:

            if temporary_path is not None:

                temporary_path.unlink(
                    missing_ok=True
                )

        return destination

    def get(
        self,
        experiment_id: str
    ) -> ExperimentRecord:

        path = self.path_for(
            experiment_id
        )

        if not path.is_file():

            raise KeyError(
                f"Unknown experiment: {experiment_id}"
            )

        record = read_experiment_file(path)

        if record.experiment_id != experiment_id:

            raise ExperimentPersistenceError(
                "Filename and experiment ID differ"
            )

        return record

    def list_ids(self) -> tuple[str, ...]:

        if not self.root.exists():
            return ()

        identifiers = []

        for path in self.root.glob("*.json"):

            validate_experiment_id(path.stem)

            identifiers.append(path.stem)

        return tuple(sorted(identifiers))

    def load_all(
        self
    ) -> tuple[ExperimentRecord, ...]:

        records = [
            self.get(experiment_id)
            for experiment_id in self.list_ids()
        ]

        return tuple(
            sorted(
                records,

                key=lambda record: (
                    record.created_at,
                    record.experiment_id
                ),

                reverse=True
            )
        )

    def search(
        self,
        *,
        name: str | None = None,
        tag: str | None = None,
        configuration_fingerprint: str | None = None
    ) -> tuple[ExperimentRecord, ...]:

        matches = []

        for record in self.load_all():

            if (
                name is not None
                and name.casefold()
                not in record.name.casefold()
            ):
                continue

            if (
                tag is not None
                and tag not in record.payload["tags"]
            ):
                continue

            if (
                configuration_fingerprint is not None

                and record.configuration_fingerprint
                != configuration_fingerprint
            ):
                continue

            matches.append(record)

        return tuple(matches)

def unpack_snapshot(value):

    if value is None or type(value) in (
        bool, int, float, str
    ):

        return value

    if not isinstance(value, dict):

        raise ExperimentPersistenceError(
            "Invalid snapshot structure"
        )

    kind = value.get("__kind__")

    if kind == "dataclass":

        return {
            key: unpack_snapshot(item)

            for key, item in value["fields"].items()
        }

    if kind == "mapping":

        return {
            key: unpack_snapshot(item)

            for key, item in value["items"].items()
        }

    if kind == "tuple":

        return tuple(
            unpack_snapshot(item)
            for item in value["items"]
        )

    if kind == "list":

        return [
            unpack_snapshot(item)
            for item in value["items"]
        ]

    if kind == "fraction":

        return Fraction(
            value["numerator"],
            value["denominator"]
        )

    if kind == "datetime":

        return datetime.fromisoformat(
            value["value"]
        )

    if kind == "enum":

        return unpack_snapshot(
            value["value"]
        )

    if kind == "path":

        return value["value"]

    raise ExperimentPersistenceError(
        f"Unknown snapshot kind: {kind}"
    )


def archive_optimization(
    name,
    search,
    result,
    *,
    base_simulator,
    factory_description: str,
    tags: tuple[str, ...] = (),
    notes: str = ""
) -> ExperimentRecord:

    return build_experiment_record(
        name=name,

        experiment_type="optimization",

        configuration={
            "base_simulator": base_simulator,
            "parameter_space": search.space,
            "search_config": search.config,
            "funded_drawdown_cents": (
                search.funded_drawdown_cents
            ),
            "factory_description": factory_description
        },

        results={
            "optimization": result
        },

        execution=search.execution,

        tags=tags,

        notes=notes
    )


def archive_sensitivity(
    name,
    runner,
    result,
    *,
    base_simulator,
    factory_description: str,
    tags: tuple[str, ...] = (),
    notes: str = ""
) -> ExperimentRecord:

    return build_experiment_record(
        name=name,

        experiment_type="sensitivity",

        configuration={
            "base_simulator": base_simulator,
            "reference": runner.reference,
            "scenarios": runner.scenarios,
            "monte_carlo": runner.config,
            "confidence": runner.confidence,
            "funded_drawdown_cents": (
                runner.funded_drawdown_cents
            ),
            "factory_description": factory_description
        },

        results={
            "sensitivity": result
        },

        execution=runner.execution,

        tags=tags,

        notes=notes
    )

