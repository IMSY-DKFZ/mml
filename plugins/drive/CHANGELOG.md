# Changelog

All notable changes to this plugin will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## 0.3.1 (16/12/2026):

### Bug fixes
 - `mml create` no longer fails if `MML_NW_DRIVE` is not set (e.g. on a machine without the network drive), datasets 
   are then downloaded as usual
 - a set but non-existent `MML_NW_DRIVE` now raises a `MMLMisconfigurationException` (instead of `FileNotFoundError`) 
   that suggests mounting the drive or unsetting the variable

## 0.3.0 (12/09/2026):
Compatibility release for `mml-core` 1.1.0.

### Dependencies
 - supported Python versions are now 3.11 - 3.14
 - requires `mml-core>=1.1.0`

## 0.2.2 (05/02/2025):
Fix check for existing downloads.

## 0.2.1 (12/19/2024):
Public release version.

## 0.2.0 (08/29/2024):
This release introduces this changelog. The core dependency has also been bumped.
