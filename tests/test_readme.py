"""The README's examples run as written, and its links lead somewhere."""

import re

from conftest import REPO_ROOT

README = (REPO_ROOT / "README.md").read_text()


def test_the_readmes_example_runs_as_written(prover_binary, tmp_path, monkeypatch):
    """The example ends in two assertions of its own: the proof is accepted,
    and is not accepted for another output."""
    example, _ = re.findall(r"```python\n(.*?)```", README, re.DOTALL)
    assert example.count("assert ") == 2
    monkeypatch.setenv("STARK_TINYGRAD_PROVER", str(prover_binary))
    monkeypatch.chdir(tmp_path)
    exec(compile(example, "README.md", "exec"), {"__name__": "readme"})
    assert (tmp_path / "work" / "run" / "proof.bin").is_file()


def test_the_readmes_quantizing_example_runs_as_written(capsys):
    _, example = re.findall(r"```python\n(.*?)```", README, re.DOTALL)
    names = {"__name__": "readme"}
    exec(compile(example, "README.md", "exec"), names)
    assert "saturated" in capsys.readouterr().out
    y, quantized = names["y"].numpy(), names["quantized"]
    assert y.shape == (10,) and (y == quantized.evaluate(names["x"].numpy()[None])[0]).all()


def test_the_readmes_links_into_the_repository_exist():
    links = [t for t in re.findall(r"\]\(([^)]+)\)", README) if not t.startswith("http")]
    assert len(links) > 8
    missing = [link for link in links if not (REPO_ROOT / link).exists()]
    assert not missing


def test_every_layer_function_the_readme_names_exists():
    import stark_tinygrad as st

    names = set(re.findall(r"\bst\.(\w+)", README))
    assert {"linear", "conv2d", "max_pool2d", "verify", "quantize"} <= names
    assert not [name for name in names if not hasattr(st, name)]
