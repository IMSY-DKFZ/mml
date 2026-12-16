# Contributing to MML

First of all: Thank you for your interest in contributing to `MML`! This document provides guidelines and 
instructions for contributing to this project. In case you have any questions, do not hesitate to get in touch with 
the members of the core development team:

[Patrick Godau](mailto:patrick.godau@dkfz-heidelberg.de)


<!-- TOC -->
* [Contributing to MML](#contributing-to-mml)
  * [Getting Started](#getting-started)
  * [Development Process](#development-process)
  * [Code Style](#code-style)
  * [Testing](#testing)
  * [Documentation](#documentation)
  * [Pull Request Process](#pull-request-process)
  * [Continuous Integration](#continuous-integration)
  * [Releases](#releases)
  * [License](#license)
  * [Contribution review and integration](#contribution-review-and-integration)
  * [List of Contributors](#list-of-contributors)
<!-- TOC -->

## Getting Started

1. Fork the repository
2. Clone your fork
3. Create a virtual environment (Python 3.11 - 3.14)
4. Install `mml` in editable mode including the development dependencies:
   ```bash
   pip install -e ".[dev,docs]"
   ```
5. If you work on a plugin, install it in editable mode as well, e.g.:
   ```bash
   pip install -e plugins/tasks
   ```

Most tests and many `mml` commands require an `mml.env` file, see the 
[installation guide](https://mml.readthedocs.io/en/latest/install.html).

## Development Process

1. Open an issue and discuss the strategy on how to tackle it
2. Create a new branch for your feature (`feature/`) or bugfix (`fix/`), add the number of the issue (e.g. `feature/123`)
   ```bash
   git checkout -b feature/123
   ```
3. Make your changes, following our [coding standards](#code-style)
4. Add [tests](#testing) for any new functionality and run the test suite
5. Update the [documentation](#documentation) as needed
6. Add an entry to the [CHANGELOG.md](CHANGELOG.md) (and the plugin's `CHANGELOG.md` if you changed a plugin)
7. Commit your changes and open a [pull request](#pull-request-process)

## Code Style

We follow these coding standards:

 * [PEP 8](https://peps.python.org/pep-0008/) - Python style guide
 * [type hints](https://peps.python.org/pep-0484/) for function arguments and return values
 * document functions and classes using `Sphinx` [docstrings](https://sphinx-rtd-tutorial.readthedocs.io/en/latest/docstrings.html)
 * maximum line length of 120 characters (set in [`pyproject.toml`](pyproject.toml))

We use the following tools for code quality:

 * `ruff` for linting and code formatting (the version is pinned in the `dev` extra)
 * `isort` for import sorting
 * `pylint` for overall quality

Run the full suite of checks with:

```bash
ruff check
ruff format
isort .
pylint src/mml --max-line-length 120
```

CI runs `ruff check` and `pylint` on every pull request.

## Testing

Add positive and negative test cases. Mock dependencies appropriately. The `mml.testing` package provides a set of 
`pytest` fixtures you can leverage even when writing tests for plugins. Tests of `mml-core` live in `tests` (see 
[`tests/README.md`](tests/README.md) for the categories and benchmarks), tests of a plugin in its own `tests` folder.

```bash
pytest                        # mml-core tests
cd plugins/tasks && pytest    # tests of a plugin
```

Tests can be marked with the following markers (defined in [`pyproject.toml`](pyproject.toml)):

 * `slow`: long running tests, deselect them during development with `pytest -m "not slow"`
 * `gpu`: tests that require a CUDA device, they are skipped automatically if none is available
 * `env`: tests that require a correctly configured `mml.env` file
 * `plugin`: tests that require loading plugins

CI runners have no GPU, so the `gpu` tests never run in CI. If your change touches GPU related code (devices, 
precision, distributed training, ...), run `pytest -m gpu` on a machine with a CUDA device and mention the result in 
your pull request.

## Documentation

The documentation is built with Sphinx from [`docs`](docs/README.md), which also describes how to write config 
documentation and how to build the docs locally. In short:

 * update the docs pages and docstrings of added or changed functionality
 * build the docs locally with warnings as errors, from within the `docs` directory:
   ```bash
   make clean
   make html SPHINXOPTS="-W --keep-going"
   ```
   every unresolved reference (also in docstrings) is a warning, CI builds the docs the same way
 * the docs pages of the official plugins include the plugin READMEs, edit the README instead and follow the 
   structure of [`plugins/_template/README.md`](plugins/_template/README.md)

## Pull Request Process

 * update the [CHANGELOG.md](CHANGELOG.md) following [Keep a Changelog](https://keepachangelog.com/en/1.0.0/) format,
   below the `Unreleased` heading
 * make sure all tests pass and code quality checks succeed
 * check documentation, including docstrings of added / changed classes and functions
 * submit a pull request with a clear description of the changes, for this your pull request should:
   * have a clear, descriptive title
   * reference any related issues
   * include a summary of changes
   * note any backward compatibility breaking changes

## Continuous Integration

The workflows live in [`.github/workflows`](.github/workflows):

 * **every push to a branch other than `main`**: minimal tests of `mml-core` on a single Python version 
   (`min-test.yml`)
 * **pull requests** (`full-CI.yml`): lint, `mml-core` tests on the oldest and newest supported Python version and a 
   package build; plugin tests, the docker build and the strict docs build only run if relevant files changed
 * **manual dispatch** of `full-CI.yml`: the full Python matrix, all plugin tests and the docker build, e.g. before a 
   release
 * **weekly** (and on manual dispatch): `weekly-latest-deps.yml` tests against the latest versions of all 
   dependencies

## Releases

Releases are published to PyPI by pushing a version tag. Every release publishes `mml-core` and the plugins listed in 
[`plugins/index.txt`](plugins/index.txt) whose version is not yet on PyPI. Unchanged plugins keep their version and 
are skipped.

1. Bump the version of `mml-core` (`VERSION` in `src/mml/__init__.py`) and of every plugin that changed since its last 
   release (`VERSION` in `plugins/<name>/src/mml_<name>/__init__.py`), adapt the `mml-core` requirement of those 
   plugins if needed. A changed plugin without a version bump is silently skipped.
2. In [CHANGELOG.md](CHANGELOG.md) and the changelogs of the changed plugins, replace `Unreleased` by the version and 
   date (e.g. `## 1.2.0 (24/12/2026):`)
3. Update `version` and `date-released` in [CITATION.cff](CITATION.cff)
4. Update the license headers with [add-license-header](https://pypi.org/project/add-license-header/) 
   (`pip install add-license-header`), from the repository root:
   ```bash
   find . -type f \( -iname \*.py -o -iname \*.ini -o -iname \*.toml -o -iname \*.yaml \) -not -path "./.tox/*" -exec add-license-header --license-file license_header.template --create-year 2024 --single-year-if-same {} \;
   ```
   This adds headers to new files and sets the current year as edit year in all others. **Check new config files 
   afterwards:** the tool puts the header at the very top of a file without one, but Hydra only reads the 
   `# @package ...` directive if it is the first line. Below the license header it is silently ignored and the config 
   ends up in the wrong package, so move the directive back to the top (as in the existing configs). The unit test 
   [`tests/unit/test_config_headers.py`](tests/unit/test_config_headers.py) checks this for all core and plugin 
   configs, so CI fails if a directive is missed.
5. Run `full-CI.yml` manually on the release branch and `pytest -m gpu` on a machine with a CUDA device
6. Merge the release branch into `main`
7. Push a release candidate tag (e.g. `1.2.0rc1`) on `main`: `test-publish.yml` publishes the new versions to 
   [TestPyPI](https://test.pypi.org/project/mml-core/), check that they install and work
8. Push the release tag (e.g. `1.2.0`): `publish.yml` publishes `mml-core` and the new plugin versions to 
   [PyPI](https://pypi.org/project/mml-core/)
9. Create a GitHub release for the tag, with the changelog entries as description

## License

By contributing, you agree that your contributions will be licensed under the project's license (MIT). 
All added or edited code shall be the own original work of the particular contributor. If you use some third-party 
implementation, all such blocks/functions/modules shall be properly referred and if possible also agreed by code’s 
author. For example - "This code is inspired from http://...". In case you are adding new dependencies, make sure that 
they are compatible with the actual license (i.e. dependencies should be at least as permissive as 
the MIT license).

## Contribution review and integration
To ensure correctness and high quality of the submitted code, each contribution will be checked by the CI pipeline 
and reviewed by a member of the core development team regarding among others the following aspects:
- The code is correct and implements the [described feature / fixes the described issue](#development-process)
- The code follows our [coding style](#code-style)
- The code is [documented appropriately](#documentation)
- The code is covered by sensible [unit tests](#testing) that pass upon submission
- The contribution does not lead to side effects in other parts of the toolkit (e.g. failing tests)
Once the reviewer is content with the contribution, the changes will be integrated into the code base.

## List of Contributors

In the following table we list the people that have contributed to the MML toolkit.

Main author (>99%):

- [Patrick Godau](https://www.dkfz.de/en/imsy/team/people/Patrick_Scholz.html)

Other contributors:

- [Akriti Srivastava](https://de.linkedin.com/in/akriti-srivastava-76041a120)
- [Leon Mayer](https://www.dkfz.de/en/imsy/team/people/Leon_Mayer.html)
- [Dominik Michael](https://www.dkfz.de/en/imsy/team/people/Dominik_Michael.html)
- [Piotr Kalinowski](https://www.dkfz.de/en/imsy/team/people/Piotr_Kalinowski.html)
- [Amine Yamlahi](https://www.dkfz.de/en/imsy/team/people/Amine_ElYamlahi.html)
