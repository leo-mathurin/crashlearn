"""scripts/check_deliverables.py: delivered files intact and linked to their provenance."""

import importlib.util
import json
import shutil

import pytest
from conftest import ROOT

spec = importlib.util.spec_from_file_location(
    "check_deliverables", ROOT / "scripts" / "check_deliverables.py"
)
assert spec is not None and spec.loader is not None
check_deliverables = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_deliverables)


@pytest.fixture
def repo(tmp_path):
    """A copy of the deliverables and their results, safe to break."""
    for part in ("submission", "docs/results"):
        shutil.copytree(ROOT / part, tmp_path / part)
    return tmp_path


def source_model(repo, driver="driver1"):
    return json.loads((repo / "submission" / driver / "export.json").read_text())[
        "source_model_sha256"
    ]


def citing_readmes(repo, model):
    """Every docs/results/<campaign>/README.md that cites the model (12-char prefix)."""
    return [
        path
        for path in sorted((repo / "docs/results").glob("*/README.md"))
        if model[:12] in path.read_text()
    ]


def first_trained(manifests, model):
    """Follow derivations from a delivered model back to the manifest of its training run."""
    path = manifests[model]
    while (derivation := json.loads(path.read_text()).get("derivation")) is not None:
        path = manifests[derivation["source_model_sha256"]]
    return path


def test_delivered_models_are_intact_and_linked():
    assert check_deliverables.check(ROOT) == []


def test_changed_model_file_is_reported(repo):
    with (repo / "submission/driver1/model.onnx.data").open("ab") as data:
        data.write(b"\0")
    assert check_deliverables.check(repo) == [
        "submission/driver1/model.onnx.data: SHA-256 differs from export.json"
    ]


def test_lfs_pointer_is_reported(repo):
    (repo / "submission/driver2/model.onnx").write_text(
        "version https://git-lfs.github.com/spec/v1\noid sha256:00\nsize 2918\n"
    )
    assert check_deliverables.check(repo) == [
        "submission/driver2/model.onnx: Git LFS pointer instead of the file"
    ]


def test_missing_manifest_is_reported(repo):
    model = source_model(repo)
    for path in (repo / "docs/results").rglob("manifests/*.json"):
        if json.loads(path.read_text()).get("model_sha256") == model:
            path.unlink()
    assert check_deliverables.check(repo) == [
        f"model {model[:12]} has no manifest under docs/results/*/manifests/"
    ]


def test_missing_ancestor_manifest_is_reported(repo):
    """driver1 starts from the E-18 reactive run: its manifest is part of the lineage."""
    path = repo / "docs/results/e-18/manifests/ppo-h1-seed0.json"
    model = json.loads(path.read_text())["model_sha256"]
    path.unlink()
    assert check_deliverables.check(repo) == [
        f"model {model[:12]} has no manifest under docs/results/*/manifests/"
    ]


def test_manifest_without_seed_is_reported(repo):
    path = repo / "docs/results/e-18/manifests/ppo-h4-seed1.json"
    manifest = json.loads(path.read_text())
    del manifest["train_seed"]
    path.write_text(json.dumps(manifest))
    assert check_deliverables.check(repo) == [
        "docs/results/e-18/manifests/ppo-h4-seed1.json: no train_seed"
    ]


def test_model_without_results_is_reported(repo):
    model = source_model(repo, "driver2")
    for readme in citing_readmes(repo, model):
        readme.write_text(readme.read_text().replace(model[:12], ""))
    assert check_deliverables.check(repo) == [
        f"submission/driver2: no docs/results/*/README.md cites model {model[:12]}"
    ]


@pytest.mark.parametrize(
    "sums", [None, "", "# crashlearn/crashlearn/results-e-18\n", "# x/y/results-e-18:v0\n\n"]
)
def test_results_without_artifact_version_are_reported(repo, sums):
    """The README cites the model, but no SHA256SUMS names the W&B artifact version."""
    (readme,) = citing_readmes(repo, source_model(repo, "driver2"))
    path = readme.parent / "SHA256SUMS"
    if sums is None:
        path.unlink()
    else:
        path.write_text(sums)
    # every delivered model cited by this campaign loses its artifact version
    cited = [
        m for d in ("driver1", "driver2") if (m := source_model(repo, d))[:12] in readme.read_text()
    ]
    assert check_deliverables.check(repo) == [
        f"{path.relative_to(repo)}: names no artifact version for {m[:12]}" for m in cited
    ]


def test_dirty_export_is_reported(repo):
    path = repo / "submission/driver2/export.json"
    record = json.loads(path.read_text())
    record["dirty"] = True
    path.write_text(json.dumps(record))
    assert check_deliverables.check(repo) == [
        "submission/driver2: export.json does not record a clean export (dirty is not false)"
    ]


def test_missing_file_is_reported_with_the_other_drivers_checked(repo):
    (repo / "submission/driver1/model.onnx").unlink()
    (repo / "submission/driver2/model.onnx.data").write_bytes(b"")
    assert check_deliverables.check(repo) == [
        "submission/driver1/model.onnx: missing",
        "submission/driver2/model.onnx.data: SHA-256 differs from export.json",
    ]


@pytest.mark.parametrize("empty", [False, True], ids=["no-hash", "empty-record"])
@pytest.mark.parametrize("field", ["derivation", "initialization"])
def test_parent_without_hash_is_reported(repo, field, empty):
    """driver1's source has both records: the derivation is its parent, then the
    initialization of the training run it derives from."""
    key = {"derivation": "source_model_sha256", "initialization": "checkpoint_sha256"}[field]
    manifests = {
        json.loads(p.read_text()).get("model_sha256"): p
        for p in (repo / "docs/results").rglob("manifests/*.json")
    }
    path = manifests[source_model(repo)]
    if field == "initialization":
        path = first_trained(manifests, source_model(repo))
    manifest = json.loads(path.read_text())
    if empty:
        manifest[field] = {}
    else:
        del manifest[field][key]
    path.write_text(json.dumps(manifest))
    assert check_deliverables.check(repo) == [f"{path.relative_to(repo)}: no {field}.{key}"]


def test_an_initialization_from_a_periodic_checkpoint_is_followed(repo):
    """Turn the parent of an initialization into a periodic checkpoint of its run."""
    manifests = {
        json.loads(p.read_text()).get("model_sha256"): p
        for p in (repo / "docs/results").rglob("manifests/*.json")
    }
    initialized = json.loads(first_trained(manifests, source_model(repo)).read_text())
    parent = initialized["initialization"]["checkpoint_sha256"]
    path = manifests[parent]
    manifest = json.loads(path.read_text())
    manifest["checkpoints"] = {"checkpoints/ppo_attempt001_100000_steps.zip": parent}
    manifest["model_sha256"] = "f" * 64
    path.write_text(json.dumps(manifest))
    assert check_deliverables.check(repo) == []


def test_the_commit_of_a_derivation_must_exist(tmp_path):
    head = check_deliverables.subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    manifests = {
        "model": (tmp_path, {"commit": head, "derivation": {"provenance": {"commit": "0" * 40}}})
    }
    assert check_deliverables.missing_commits(ROOT, manifests, []) == [
        f"commit {'0' * 40} is not in this clone"
    ]
