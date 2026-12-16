# mml-dimensionality

This plugin provides the `dim` mode to estimate the intrinsic dimensionality of tasks, i.e. the approximate dimension 
of the manifold their images lie on. This feature is in beta.

## Installation

```bash
pip install mml-dimensionality
```

## Usage

Estimate the dimensionality of each task in the task list (or only of the pivot task, if one is given):

```bash
mml dim task_list=[...]
```

The estimation requires images without normalization, which is the default of the mode (`augmentations=no_norm`). 
Parameters of the estimation, such as the number of nearest neighbours (`mode.k`), can be set from the command line.

## Further information

The method and partially also the code are based on "The Intrinsic Dimensionality of Images and Its Impact On 
Learning" by Phillip Pope, Chen Zhu, Ahmed Abdelkader, Micah Goldblum, Tom Goldstein (ICLR 2021, spotlight), see their 
[code](https://github.com/ppope/dimensions). See also the
[changelog](https://github.com/IMSY-DKFZ/mml/blob/main/plugins/dimensionality/CHANGELOG.md).
