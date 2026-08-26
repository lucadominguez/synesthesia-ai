"""Workspace scaffold smoke test.

Asserts that the bounded set of workspace manifests created by Task 1 exist.
This test does NOT exercise product behavior -- it only verifies the scaffold.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_MANIFESTS = [
    "apps/web/package.json",
    "services/api/pyproject.toml",
    "services/worker/pyproject.toml",
    "packages/contracts-python/pyproject.toml",
    "research/pyproject.toml",
]


def test_required_manifests_exist():
    missing = []
    for rel in REQUIRED_MANIFESTS:
        path = REPO_ROOT / rel
        if not path.is_file():
            missing.append(rel)
    assert not missing, f"Missing workspace manifests: {missing}"