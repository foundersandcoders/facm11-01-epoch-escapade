import pytest


@pytest.fixture(autouse=True)
def traces_in_tmp(tmp_path, monkeypatch):
    """Audit traces (#19) of CLI runs go to a temporary folder, never into the repo."""
    folder = tmp_path / "traces"
    monkeypatch.setenv("METADATA_ASSISTANT_TRACE_DIR", str(folder))
    return folder
