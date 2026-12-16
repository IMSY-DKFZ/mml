# LICENSE HEADER MANAGED BY add-license-header
#
# SPDX-FileCopyrightText: Copyright 2024, 2026 German Cancer Research Center (DKFZ) and contributors.
# SPDX-License-Identifier: MIT
#

import re
from pathlib import Path

import pytest
from hydra.plugins.config_source import ConfigSource

REPO_ROOT = Path(__file__).parents[2]
PACKAGE_DIRECTIVE = re.compile(r"^#\s*@package\b", re.MULTILINE)


def hydra_package(content: str):
    """The package directive as Hydra reads it from the header of a config file (None if Hydra finds none)."""
    return ConfigSource._get_header_dict(content)["package"]


def config_files():
    """All config files of mml-core and of the plugins in this repository."""
    files = list((REPO_ROOT / "src" / "mml" / "configs").rglob("*.yaml"))
    files += list((REPO_ROOT / "plugins").glob("*/src/*/configs/**/*.yaml"))
    return sorted(files)


def test_config_files_are_found():
    files = config_files()
    assert any("plugins" in f.parts for f in files)
    assert len(files) > 100


@pytest.mark.parametrize("path", config_files(), ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_package_directive_is_read_by_hydra(path):
    """
    Hydra only reads the ``# @package`` directive from the header of a config file. Below other comments (e.g. a
    license header added by add-license-header to a new file), the directive is silently ignored and the config
    ends up in the wrong package. Keep the directive in the first line.
    """
    content = path.read_text()
    if PACKAGE_DIRECTIVE.search(content):
        assert hydra_package(content) is not None, (
            f"Hydra ignores the @package directive of {path.relative_to(REPO_ROOT)}, move it to the first line."
        )


def test_guard_detects_directive_below_license_header():
    license_header = "# LICENSE HEADER MANAGED BY add-license-header\n#\n# SPDX-License-Identifier: MIT\n#\n\n"
    directive = "# @package _global_\n\n"
    body = "mode:\n  id: FOO\n"
    assert hydra_package(directive + license_header + body) == "_global_"
    assert hydra_package(license_header + directive + body) is None
    assert PACKAGE_DIRECTIVE.search(license_header + directive + body)
