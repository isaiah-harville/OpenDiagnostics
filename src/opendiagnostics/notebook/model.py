"""What the lab notebook is built from: model projects, their published runs and baselines.

These are read from ``models/<project>/``. Files read here cross a boundary (they are hand
edited or written by earlier runs), so the YAML ones are parsed with strict schemas.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from opendiagnostics.publish import EXAMPLES, EXAMPLES_MANIFEST, Artifacts, load_artifacts


class Baseline(BaseModel):
    """A published result on the same benchmark, quoted from its source."""

    model_config = ConfigDict(extra="forbid", strict=True)

    method: str
    metrics: dict[str, float]
    source: str
    url: str
    notes: str = ""


class Baselines(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    benchmark: str
    protocol: str
    baselines: list[Baseline] = Field(default_factory=list)


REFERENCES = "references.yaml"
CITABLE_URL = r"^https://(doi\.org/10\.\d{4,9}/\S+|arxiv\.org/abs/\d{4}\.\d{4,5})$"


class Reference(BaseModel):
    """A published work, cited once in ``models/references.yaml``."""

    model_config = ConfigDict(extra="forbid", strict=True)

    authors: list[str] = Field(min_length=1)
    et_al: bool = False
    title: str = Field(min_length=1)
    venue: str = Field(min_length=1)
    year: int
    url: str = Field(pattern=CITABLE_URL)


class Comparison(BaseModel):
    """The result the work reports, as a row of the project's ``baselines.yaml``."""

    model_config = ConfigDict(extra="forbid", strict=True)

    baseline: str
    metric: str
    difference: str = ""


class Followed(BaseModel):
    """One published work a model follows, and what was taken from it."""

    model_config = ConfigDict(extra="forbid", strict=True)

    cite: str
    role: Literal["architecture", "recipe", "protocol", "dataset"]
    took: str = Field(min_length=1)
    result: Comparison | None = None


class Methods(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    follows: list[Followed] = Field(min_length=1)


@dataclass(frozen=True)
class Method:
    followed: Followed
    reference: Reference


@dataclass(frozen=True)
class Run:
    project: str
    run_id: str
    path: Path
    config: dict[str, Any]
    record: dict[str, Any]
    metrics: dict[str, Any]
    history: list[dict[str, Any]]
    splits: dict[str, Any]
    artifacts: Artifacts
    examples: list[dict[str, Any]] = field(default_factory=list)

    @property
    def monitor(self) -> str:
        return self.metrics["selection"]["monitor"].removeprefix("val/")

    def headline(self, split: str = "test") -> dict[str, Any] | None:
        value = self.metrics.get(split, {}).get(self.monitor)
        return value if isinstance(value, dict) else None


@dataclass(frozen=True)
class Project:
    name: str
    path: Path
    card: str
    config: dict[str, Any]
    baselines: Baselines | None
    runs: list[Run] = field(default_factory=list)
    methods: list[Method] = field(default_factory=list)


def _json(path: Path) -> Any:
    return json.loads(path.read_text())


def _examples(path: Path) -> list[dict[str, Any]]:
    manifest = path / EXAMPLES / EXAMPLES_MANIFEST
    return json.loads(manifest.read_text()) if manifest.exists() else []


def read_history(path: Path) -> list[dict[str, Any]]:
    """Lightning's CSVLogger rows, merged into one entry per epoch."""
    epochs: dict[int, dict[str, Any]] = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if not row.get("epoch"):
                continue
            entry = epochs.setdefault(int(row["epoch"]), {"epoch": int(row["epoch"]), "val": {}})
            for key, value in row.items():
                if value in ("", None) or key in ("epoch", "step"):
                    continue
                if key == "train/loss":
                    entry["train_loss"] = float(value)
                elif key.startswith("val/"):
                    entry["val"][key.removeprefix("val/")] = float(value)
    return [epochs[e] for e in sorted(epochs)]


def load_run(project: str, path: Path) -> Run:
    history = read_history(path / "metrics.csv")
    splits = _json(path / "splits.json")
    return Run(
        project=project,
        run_id=path.name,
        path=path,
        config=yaml.safe_load((path / "config.yaml").read_text()),
        record=_json(path / "run.json"),
        metrics=_json(path / "metrics.json"),
        history=history,
        splits={k: v for k, v in splits.items() if k != "ids"},
        artifacts=load_artifacts(path / "artifacts.yaml"),
        examples=_examples(path),
    )


def load_references(models_dir: Path) -> dict[str, Reference]:
    path = models_dir / REFERENCES
    if not path.exists():
        return {}
    return {
        key: Reference.model_validate(value)
        for key, value in yaml.safe_load(path.read_text()).items()
    }


def load_methods(
    path: Path, references: dict[str, Reference], baselines: Baselines | None
) -> list[Method]:
    """The works ``path/method.yaml`` follows, each resolved to its reference. A citation
    missing from the registry, or a result that is not a row of ``baselines.yaml`` with that
    metric, is an error."""
    method_path = path / "method.yaml"
    if not method_path.exists():
        return []
    rows = {b.method: b for b in baselines.baselines} if baselines else {}
    methods = []
    for followed in Methods.model_validate(yaml.safe_load(method_path.read_text())).follows:
        if followed.cite not in references:
            raise ValueError(
                f"{path.name}/method.yaml cites {followed.cite!r}, which is not in "
                f"models/{REFERENCES}. Add the work there with its DOI or arXiv URL."
            )
        result = followed.result
        if result and result.metric not in getattr(rows.get(result.baseline), "metrics", {}):
            raise ValueError(
                f"{path.name}/method.yaml compares with {result.baseline!r} on "
                f"{result.metric!r}, but baselines.yaml has no such row with that metric. "
                "Use a row's method text exactly."
            )
        methods.append(Method(followed, references[followed.cite]))
    return methods


def load_project(path: Path, references: dict[str, Reference]) -> Project:
    card_path = path / "MODEL_CARD.md"
    baselines_path = path / "baselines.yaml"
    runs_dir = path / "runs"
    run_paths = sorted(p for p in runs_dir.iterdir() if p.is_dir()) if runs_dir.exists() else []
    baselines = (
        Baselines.model_validate(yaml.safe_load(baselines_path.read_text()))
        if baselines_path.exists()
        else None
    )
    return Project(
        name=path.name,
        path=path,
        card=card_path.read_text() if card_path.exists() else "",
        config=yaml.safe_load((path / "config.yaml").read_text()),
        baselines=baselines,
        runs=[load_run(path.name, p) for p in reversed(run_paths)],
        methods=load_methods(path, references, baselines),
    )


def load_projects(models_dir: Path) -> list[Project]:
    """Every directory in ``models_dir`` with a config.yaml, except templates (``_name``)."""
    references = load_references(models_dir)
    return [
        load_project(p, references)
        for p in sorted(models_dir.iterdir())
        if p.is_dir() and not p.name.startswith("_") and (p / "config.yaml").exists()
    ]
