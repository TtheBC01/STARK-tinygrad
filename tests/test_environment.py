"""Checks that the pinned Python dependencies are the ones installed."""

import sys
from importlib import metadata


def test_python_minor_version():
    assert sys.version_info[:2] == (3, 14)


def test_pinned_versions_are_installed():
    assert metadata.version("tinygrad") == "0.14.0"
    assert metadata.version("numpy") == "2.5.5"
    assert metadata.version("pytest") == "9.2.0"


def test_tinygrad_is_installed_from_the_pinned_commit():
    """The version string alone does not identify the commit: master has
    reported 0.14.0 for months. Check the recorded source revision."""
    import json

    dist = metadata.distribution("tinygrad")
    direct_url = json.loads(dist.read_text("direct_url.json"))
    assert direct_url["url"] == "https://github.com/tinygrad/tinygrad"
    assert direct_url["vcs_info"]["commit_id"] == "6f87158d77f66a36d5f8bbe915170b24e2acabe8"


def test_package_imports():
    import tomllib

    import stark_tinygrad
    from conftest import REPO_ROOT

    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"]
    assert stark_tinygrad.__version__ == project["version"]
