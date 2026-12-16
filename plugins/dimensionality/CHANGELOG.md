# Changelog

All notable changes to this plugin will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## 0.4.1 (16/12/2026):

### Bug fixes
 - `allow_gpu=true` (the default) no longer crashes on machines without CUDA, the estimation falls back to CPU

## 0.4.0 (12/09/2026):
Compatibility release for `mml-core` 1.1.0.

### Dependencies
 - supported Python versions are now 3.11 - 3.14
 - requires `mml-core>=1.1.0`

## 0.3.1 (12/19/2024):
Fixes test and scheduler check for correctly set normalization. Public release version.

## 0.3.0 (08/29/2024):
This release introduces this changelog. The core dependency has also been bumped.
