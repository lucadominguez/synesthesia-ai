import subprocess
import pytest
from synesthesia_api.docker_adapter import DockerTribeAdapter


def test_timeout_removes_only_its_owned_container(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "unit-test-token")
    calls = []
    def runner(command, **kwargs):
        calls.append(command)
        if command[1] == "run":
            raise subprocess.TimeoutExpired(command, 1)
        return subprocess.CompletedProcess(command, 0, "", "")
    adapter = DockerTribeAdapter(cache_root=tmp_path, device="cpu", allow_slow_cpu=True, timeout_seconds=1, runner=runner)
    with pytest.raises(RuntimeError, match="timed out"):
        adapter.predict("Hello")
    name = calls[0][calls[0].index("--name")+1]
    assert calls[1] == ["docker", "rm", "-f", name]
