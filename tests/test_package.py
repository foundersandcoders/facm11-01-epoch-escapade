"""Smoke test: the package installs and imports without an API key."""

import metadata_assistant


def test_package_imports_and_has_version():
    assert metadata_assistant.__version__ == "0.1.0"
