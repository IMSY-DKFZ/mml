# Changelog

All notable changes to this plugin will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## 0.6.1 (16/12/2026):

### Bug fixes
 - fixed the placeholder package name in `MANIFEST.in`

## 0.6.0 (12/09/2026):
Adds a bunch of new features to the `LSFRunner`

### Features
 - `dump` and `load` runners to be independent of a single execution and increase persistency
 - job management was extended by `kill` and `peek` methods
 - improved verbosity and documentation
 - `LSFRunner` and the requirements are importable from the top level of `mml_lsf`

### Bug fixes
 - fixed incorrect handling of hydra choices in CONTINUE mode

### Dependencies
 - supported Python versions are now 3.11 - 3.14
 - requires `mml-core>=1.1.0`

## 0.5.1 (12/19/2024):
Public release version.

## 0.5.0 (08/29/2024):
This release introduces this changelog. The core dependency has also been bumped.

### Bug fixes
 - fix import in `__init__.py` preventing installation
