# Changelog

All notable changes to this plugin will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## 0.6.1 (16/12/2026):

### Bug fixes
 - `allow_gpu=true` (the default) no longer crashes on machines without CUDA, feature extraction and the FIM
   computation fall back to CPU
 - feature extraction runs without autograd, reducing memory usage and runtime

## 0.6.0 (12/09/2026):
### Features
 - slightly improve loading logic of tuned model to generalize better

### Dependencies
 - supported Python versions are now 3.11 - 3.14
 - requires `mml-core>=1.1.0`
 - `fid` distance no longer uses the `disp` argument of `scipy.linalg.sqrtm` (removed in scipy 1.18), which also 
   fixes the fallback computation for singular covariance products (previously assigned a tuple)
 - distances are stored via `DataFrame.loc` (setting new entries via `.at` is deprecated in pandas 3)

## 0.5.3 (03/25/2025):
Fix `fed` distance fim loading with new default value for `torch.load` in torch 2.6

## 0.5.2 (12/19/2024):
Public release version.

## 0.5.1 (11/15/2024):
Minor patch to reflect the removal of the `plotting` config group in `mml-core`

## 0.5.0 (08/29/2024):
This release comprises a major refactoring of the similarity plugin to allow more increasing knowledge style, better 
reusability and a focus on the pivot task.

### Features
 - automatic reuse of existing `features` and `fim`
 - non necessarily predict all (n x n) distances but allow (1 x n) calculations by setting a pivot task
 - easier inheriting of abstract task distance scheduler by implementing a default distance routine
