import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def root() -> Path:
    return ROOT


@pytest.fixture(autouse=True, scope="session")
def _isolated_matplotlib(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    mp = pytest.MonkeyPatch()
    mp.setenv("MPLCONFIGDIR", str(tmp_path_factory.mktemp("matplotlib")))
    yield
    mp.undo()


TRAINING_FIXTURES = {"finished_run"}


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        if TRAINING_FIXTURES & set(getattr(item, "fixturenames", ())):
            item.add_marker(pytest.mark.training)


@pytest.fixture(autouse=True)
def _training_needs_its_marker(request: pytest.FixtureRequest) -> Iterator[None]:
    if request.node.get_closest_marker("training"):
        yield
        return
    from lightning.pytorch import Trainer

    def refuse(*_: Any, **__: Any) -> None:
        raise RuntimeError(
            f"{request.node.nodeid} trains a model. Mark it @pytest.mark.training; "
            "training tests run only with `pytest -m training`, never in CI."
        )

    mp = pytest.MonkeyPatch()
    mp.setattr(Trainer, "fit", refuse)
    yield
    mp.undo()


def fit_smoke(name: str, out: Path, *overrides: str) -> Path:
    from opendiagnostics.cli import fit

    return fit(["-c", str(ROOT / f"configs/smoke/{name}.yaml"), f"--output_dir={out}", *overrides])


@pytest.fixture(scope="session")
def finished_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A smoke classification run, marked as made on a clean tree."""
    return clean_run(fit_smoke("classification", tmp_path_factory.mktemp("runs")))


def clean_run(run_dir: Path) -> Path:
    """Mark a run as made on a clean tree, so it can be published."""
    record = json.loads((run_dir / "run.json").read_text())
    record["git"] = {"commit": "0" * 40, "branch": "main", "dirty": False}
    (run_dir / "run.json").write_text(json.dumps(record))
    return run_dir


class MemoryBucket:
    """The weights bucket in memory: ``publish_run`` writes it, and ``open_url`` serves it to
    ``weights.sync`` the way the anonymous public route does."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.served: list[str] = []

    def put(self, path: Path, key: str) -> None:
        self.objects[key] = path.read_bytes()

    def get(self, key: str) -> bytes | None:
        return self.objects.get(key)

    def open_url(self, url: str):
        import io
        import urllib.error
        from email.message import Message

        self.served.append(url)
        key = url.split("/opendiagnostics-weights/", 1)[1]
        if key not in self.objects:
            raise urllib.error.HTTPError(url, 403, "Access Denied", Message(), None)
        return io.BytesIO(self.objects[key])


def smoke_project(
    finished_run: Path,
    models: Path,
    config: str = "classification",
    name: str = "smoke-project",
    **publish: Any,
) -> Path:
    from opendiagnostics.publish import publish_run

    project = models / name
    project.mkdir(parents=True)
    shutil.copyfile(ROOT / f"configs/smoke/{config}.yaml", project / "config.yaml")
    publish_run(finished_run, project, **publish)
    return project


@pytest.fixture
def project(tmp_path: Path) -> Path:
    path = tmp_path / "models" / "smoke-project"
    path.mkdir(parents=True)
    (path / "config.yaml").write_text((ROOT / "configs/smoke/classification.yaml").read_text())
    return path
