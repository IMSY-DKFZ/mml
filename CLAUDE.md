# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

`mml` (Medical Meta Learner, PyPI: `mml-core`) is a research package for deep learning across many medical image tasks
(classification, segmentation, ...), built on PyTorch Lightning, Hydra 1.3 and Optuna. Python 3.11 - 3.14.
Packaging is via `setup.cfg` (version comes from `mml.__version__`); `pyproject.toml` only holds tool config.

## Commands

```bash
pip install -e ".[dev,docs]"            # dev install

pytest                                  # full suite (coverage + junit xml added via addopts in pyproject.toml)
pytest -m "not gpu"                     # what CI runs (plus --benchmark-enable)
pytest -m "not slow"                    # fast local loop
pytest -m gpu                           # needs a CUDA device, never runs in CI
pytest tests/unit/core/scripts/test_x.py::test_name   # single test
pytest --check_tasks                    # opt-in check of installed task meta information (tests/conftest.py)
pytest --benchmark-enable --benchmark-only --benchmark-autosave   # performance benchmarks (disabled by default)

ruff check && ruff format && isort .    # lint/format (line length 120)
pylint src/mml --max-line-length 120    # CI computes a score but does not fail on it

# plugins are separate packages, tested individually (CI iterates plugins/index.txt)
cd plugins/<name> && pip install -e . && pytest -m "not gpu"

cd docs && make html SPHINXOPTS="-W --keep-going"   # Sphinx docs, must build without warnings (as in CI)
```

Pytest markers (`--strict-markers` is on): `slow`, `gpu` (needs a CUDA device, skipped automatically without one),
`env` (needs a real `mml.env`), `plugin` (needs plugin loading). `serial` is defined but unused.

CI (`.github/workflows/full-CI.yml`) installs with `uv` and CPU-only torch. Pull requests run lint, core tests on
Python 3.11 and 3.14 and a package build; plugin tests, the docker build and the strict docs build only run if
relevant files changed (path filter in the `changes` job). A manual dispatch runs the full matrix.

## Running mml

The CLI is `mml <mode> key=value ...` (Hydra overrides), e.g. `mml train proj=test tasks=... trainer.max_epochs=40`.
`mml.cli:main` -> `mml.__main__.wrapped_mml`. Runtime needs an `mml.env` file located via `MML_ENV_PATH`
(create with `mml-env-setup`; it sets `MML_DATA_PATH`, `MML_RESULTS_PATH`, `MML_LOCAL_WORKERS`, ...).
`mml-copy-conf` copies the config tree out for user-level overrides.

## Architecture

**Config-driven modes → schedulers.** `src/mml/configs/config_mml.yaml` is the root Hydra config; its `defaults` list
composes groups (`arch`, `optimizer`, `augmentations`, `trainer`, `sys`, ...) with `mode` applied last so modes can
override other defaults. Each `configs/mode/<name>.yaml` sets `mode.scheduler._target_` to a scheduler class in
`src/mml/core/scripts/schedulers/` and a list of `mode.subroutines`. `__main__` instantiates the scheduler via
`hydra.utils.instantiate(cfg.mode.scheduler, cfg)` and calls `.run()`.

All schedulers subclass `AbstractBaseScheduler` (`base_scheduler.py`): `create_routine()` fills parallel
`self.commands` / `self.params` lists based on enabled subroutines; `run()` executes them step by step, with shared
helpers for creating trainers, models, datamodules and task structs. A `lock.tmp` in the run dir prevents concurrent
runs; runs can be continued after abort.

**Config YAMLs are documentation.** The `###`/`# default:` comment blocks in `configs/**/*.yaml` are rendered into the
Sphinx CLI docs via `sphinxcontrib-autoyaml` — keep that comment format when adding/changing config keys.

**File management.** `core/data_loading/file_manager.py` (`MMLFileManager`) owns all paths under data and results
dirs (`DSET_*`/`TASK_*` prefixes, per-project results under `proj`, reuse of earlier results across projects via the
`reuse` config group). Go through it rather than building paths by hand.

**Tasks and datasets.** Datasets/tasks are created by functions registered with `register_dsetcreator` /
`register_taskcreator` (`core/data_preparation/registry.py`), using `DSetCreator`/`TaskCreator`. Tasks are described
by meta JSON files and loaded through `TaskStruct`, `TaskDataset` and the Lightning datamodule in `core/data_loading/`.
Task names can carry modifier "tags" appended with `TAG_SEP = "+"` (`core/scripts/utils.py`), e.g.
`<task>+<tag>+<value>`, resolved at task-loading time; most tags come from the `tags` plugin.

**Plugins.** Each folder in `plugins/` is an independent pip package (`mml_<name>` under `src/`), registered through
the `mml.plugins` entry point. The entry-point module (`activate.py`) typically imports its creators/schedulers and
registers a Hydra `SearchPathPlugin` so its `configs/` (new modes, task lists, ...) join the config search path.
`mml.core.scripts.utils.load_mml_plugins()` loads them at startup. Start new plugins from `plugins/_template`;
`plugins/index.txt` lists the official plugins (used by CI, the release workflows and the docker image). Most bulk
task creators live in the `tasks` plugin, not in core. A plugin's `tests/conftest.py` imports its `activate` module,
because plugins register path assignments once upon import. Plugin READMEs follow `plugins/_template/README.md` and
are included in the docs (`docs/source/api/plugins`), so edit the README, not the docs page.

**Other packages.** `mml.interactive` is the notebook/scripting API (loading results, planning runs). `mml.testing`
ships pytest fixtures registered as the `pytest11` entry point, so they are available in core *and* plugin tests.

## Testing notes

- `mml.testing.fixtures` has autouse fixtures that **disable plugin loading and mock the env file** unless a test is
  marked `@pytest.mark.plugin` / `@pytest.mark.env`. Useful fixtures: `file_manager`, `fake_task`, `mml_config`,
  `test_task_monkeypatch`, `image`, `mask`, dummy meta/model-storage/prediction paths.
- `tests/unit`, `tests/integration` (config composition and full mode runs), `tests/performance` (benchmarks),
  `tests/manual` (not run by default).

## Conventions

- Sphinx (`:param ...:`) docstrings and type hints; new public modules must be listed in `docs/source/api` to be
  autodoc'ed. The docs build is nitpicky: every unresolved reference in docstrings fails it (qualify types, e.g.
  `~pathlib.Path`).
- Every source file starts with the SPDX license header from `license_header.template` (managed by
  `add-license-header`). In Hydra configs `# @package ...` must stay the first line, above the license header,
  otherwise Hydra silently ignores it (`tests/unit/test_config_headers.py` guards this).
- Every PR adds an entry below `Unreleased` in `CHANGELOG.md` (Keep a Changelog format); plugins keep their own
  `CHANGELOG.md`.
- Branch naming: `feature/<issue>` or `fix/<issue>`. PRs target `main`.
- Releases follow the checklist in `CONTRIBUTING.md`: only changed plugins get a version bump, also update
  `CITATION.cff` and the license headers.
