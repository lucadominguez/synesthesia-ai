"""Workspace scaffold smoke test.

Asserts that the bounded set of workspace manifests created by Task 1 exist,
and that tooling quality gates fail closed. This test does NOT exercise
product behavior -- it only verifies the scaffold.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_MANIFESTS = [
    "apps/web/package.json",
    "packages/schema/package.json",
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


def test_web_typecheck_script_fails_closed():
    """The web typecheck must invoke the real compiler with no error-masking
    fallback (no `|| echo`, `|| true`, etc.)."""
    pkg = (REPO_ROOT / "apps/web/package.json").read_text()
    # Locate the typecheck script and ensure it contains no shell OR-mask.
    assert "||" not in pkg, "web typecheck must not mask failures with `||`"
    assert '"typecheck"' in pkg and "tsc --noEmit" in pkg


def test_workspace_schema_package_exists():
    pkg = REPO_ROOT / "packages/schema/package.json"
    tsconfig = REPO_ROOT / "packages/schema/tsconfig.json"
    assert pkg.is_file(), "packages/schema/package.json missing"
    assert tsconfig.is_file(), "packages/schema/tsconfig.json missing"
    text = pkg.read_text(encoding="utf-8")
    assert text.count("@synesthesia") >= 1


def test_makefile_install_includes_dev_dependencies():
    """Bootstrap must install dev deps explicitly, immune to NODE_ENV=production."""
    makefile = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")
    assert "npm install --include=dev" in makefile, "js-install must include dev deps"
    assert "npm ci --include=dev" in makefile, "CI target must exist and include dev deps"