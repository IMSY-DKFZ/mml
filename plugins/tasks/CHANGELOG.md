# Changelog

All notable changes to this plugin will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## 0.7.0 (12/09/2026):
Fixes the creation of some tasks and moves to Python 3.11 - 3.14.

### Bug fixes
 - fixes issue #16, an incorrect download url in the idle_action_recognition task
 - fix creation issue with ISIC20 task because of incorrect iterator
 - BibTeX references of `shenzhen_tuberculosis` and `sklin2` are raw strings (accents were partially lost and 
   invalid escape sequences raise `SyntaxWarning` with Python 3.12+)

### Dependencies
 - supported Python versions are now 3.11 - 3.14
 - requires `mml-core>=1.1.0`

## 0.6.0 (12/19/2024):
Public release version after last license compatibility fixes. Includes a renaming from mml-data to mml-tasks!

## 0.5.0 (08/29/2024):
This release introduces this changelog. The core dependency has also been bumped.
