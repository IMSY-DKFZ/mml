# LICENSE HEADER MANAGED BY add-license-header
#
# SPDX-FileCopyrightText: Copyright 2024, 2026 German Cancer Research Center (DKFZ) and contributors.
# SPDX-License-Identifier: MIT
#

import pytest

import mml
from mml.cli import copy_mml_configs


def test_version_tag(script_runner):
    ret = script_runner.run(["mml", "--version"])
    assert ret.success
    assert f"mml-core {mml.__version__}" in ret.stdout
    assert "Hydra" not in ret.stdout


@pytest.fixture
def copy_conf_setup(tmp_path, monkeypatch):
    """Runs mml-copy-conf in an empty directory, confirming the prompt and using an env file in that directory."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("builtins.input", lambda: "y")
    env_path = tmp_path / "mml.env"
    monkeypatch.setenv("MML_ENV_PATH", str(env_path))
    return tmp_path, env_path


def test_copy_mml_configs_creates_env_from_template(copy_conf_setup):
    tmp_path, env_path = copy_conf_setup
    copy_mml_configs()
    assert (tmp_path / "configs" / "config_mml.yaml").exists()
    lines = env_path.read_text().splitlines()
    configs_lines = [line for line in lines if line.startswith("export MML_CONFIGS_PATH")]
    assert len(configs_lines) == 1
    assert configs_lines[0].startswith(f"export MML_CONFIGS_PATH={tmp_path / 'configs'} ")
    # the rest of the template is kept
    assert any(line.startswith("export MML_DATA_PATH") for line in lines)


def test_copy_mml_configs_appends_missing_line(copy_conf_setup):
    tmp_path, env_path = copy_conf_setup
    env_path.write_text("export MML_DATA_PATH=/some/path")  # no trailing newline
    copy_mml_configs()
    lines = env_path.read_text().splitlines()
    assert lines[0] == "export MML_DATA_PATH=/some/path"
    assert lines[1].startswith(f"export MML_CONFIGS_PATH={tmp_path / 'configs'} ")
    assert len(lines) == 2
