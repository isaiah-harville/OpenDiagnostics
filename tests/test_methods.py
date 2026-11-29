"""Every model the demo could serve names the published work it follows, with a citation a
reader can check. A new project cannot ship without one."""

import html
import json
import re
import urllib.request
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError
from test_serve_projects import PROJECTS
from xpt import expect

from opendiagnostics.notebook import pages
from opendiagnostics.notebook.model import (
    Baseline,
    Baselines,
    Reference,
    load_methods,
    load_project,
    load_references,
)

ROOT = Path(__file__).resolve().parents[1]
REFERENCES = load_references(ROOT / "models")
BASELINES = Baselines(
    benchmark="Demo",
    protocol="Test AUROC.",
    baselines=[Baseline(method="ResNet-18", metrics={"auroc": 0.9}, source="A", url="https://a")],
)
REFERENCE = {
    "authors": ["Doe J"],
    "title": "A study",
    "venue": "A journal 1, 2",
    "year": 2024,
    "url": "https://doi.org/10.1000/xyz",
}


def _project(tmp_path: Path, follows: list[dict]) -> Path:
    path = tmp_path / "demo"
    path.mkdir()
    (path / "method.yaml").write_text(yaml.safe_dump({"follows": follows}))
    return path


@pytest.mark.parametrize("project", PROJECTS, ids=lambda p: p.name)
def test_every_servable_project_cites_the_work_it_follows(project):
    methods = load_project(project, REFERENCES).methods
    assert methods, f"{project.name} has no method.yaml; add one (see models/README.md)"


def test_every_reference_is_cited_by_a_project():
    cited = {
        followed["cite"]
        for path in ROOT.glob("models/*/method.yaml")
        for followed in yaml.safe_load(path.read_text())["follows"]
    }
    assert set(REFERENCES) - cited == set()


def test_a_result_resolves_to_a_baseline_row_with_that_metric(tmp_path):
    path = _project(
        tmp_path,
        [
            {
                "cite": "paper",
                "role": "protocol",
                "took": "The split.",
                "result": {"baseline": "ResNet-18", "metric": "auroc"},
            }
        ],
    )
    [method] = load_methods(path, {"paper": Reference.model_validate(REFERENCE)}, BASELINES)
    assert method.reference.title == "A study"
    assert method.followed.result is not None
    assert method.followed.result.baseline == "ResNet-18"


@pytest.mark.parametrize(
    ("followed", "message"),
    [
        ({"cite": "missing", "role": "dataset", "took": "Data."}, "not in models/references.yaml"),
        (
            {
                "cite": "paper",
                "role": "protocol",
                "took": "The split.",
                "result": {"baseline": "ResNet-18", "metric": "accuracy"},
            },
            "no such row with that metric",
        ),
    ],
)
def test_a_dangling_citation_or_result_is_an_error(tmp_path, followed, message):
    path = _project(tmp_path, [followed])
    with pytest.raises(ValueError, match=message):
        load_methods(path, {"paper": Reference.model_validate(REFERENCE)}, BASELINES)


@pytest.mark.parametrize(
    "change",
    [
        {"url": "https://example.org/paper"},
        {"authors": []},
        {"year": "2024"},
        {"pages": "1-2"},
    ],
)
def test_a_reference_needs_authors_a_year_and_a_doi_or_arxiv_url(change):
    with pytest.raises(ValidationError):
        Reference.model_validate(REFERENCE | change)


def test_an_unknown_role_is_rejected(tmp_path):
    path = _project(tmp_path, [{"cite": "paper", "role": "inspiration", "took": "Ideas."}])
    with pytest.raises(ValidationError):
        load_methods(path, {"paper": Reference.model_validate(REFERENCE)}, None)


def test_the_notebook_lists_each_work_with_its_citation(tmp_path):
    path = _project(tmp_path, [{"cite": "paper", "role": "architecture", "took": "The network."}])
    (path / "config.yaml").write_text("model: {}\n")
    reference = Reference.model_validate(REFERENCE | {"authors": ["Doe J", "Roe R"], "et_al": True})
    project = load_project(path, {"paper": reference})
    expect(
        pages.methods_section(project),
        """- **Architecture.** Doe J, Roe R, et al. A study. A journal 1, 2 (2024). [doi.org/10.1000/xyz](https://doi.org/10.1000/xyz). We took: The network.
""",
    )


def _words(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", html.unescape(text).lower()).strip()


def _registered(url: str) -> tuple[str, str]:
    """The title and first author's family name that the DOI or arXiv record holds."""
    headers = {"User-Agent": "opendiagnostics"}
    if url.startswith("https://doi.org/"):
        headers["Accept"] = "application/vnd.citationstyles.csl+json"
        with urllib.request.urlopen(
            urllib.request.Request(url, headers=headers), timeout=30
        ) as response:
            record = json.load(response)
        return record["title"], record["author"][0]["family"]
    with urllib.request.urlopen(
        urllib.request.Request(url, headers=headers), timeout=30
    ) as response:
        page = response.read().decode()
    title = re.search(r'<meta name="citation_title" content="([^"]*)"', page)
    author = re.search(r'<meta name="citation_author" content="([^",]*)', page)
    assert title, f"{url} has no citation_title"
    assert author, f"{url} has no citation_author"
    return title.group(1), author.group(1)


@pytest.mark.network
@pytest.mark.parametrize("key", sorted(REFERENCES))
def test_every_reference_matches_the_record_its_url_points_to(key):
    reference = REFERENCES[key]
    title, family = _registered(reference.url)
    assert _words(title) == _words(reference.title)
    assert _words(family).split()[0] == _words(reference.authors[0]).split()[0]
