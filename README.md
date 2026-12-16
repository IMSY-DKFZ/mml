<div align="center">

# Medical Meta Learner

![](https://raw.githubusercontent.com/IMSY-DKFZ/mml/main/docs/source/_static/mml_logo.png)

[![docs status](https://readthedocs.org/projects/mml/badge/?version=latest)](https://mml.readthedocs.io/en/latest/)
[![CI status](https://github.com/IMSY-DKFZ/mml/actions/workflows/full-CI.yml/badge.svg)](https://github.com/IMSY-DKFZ/mml/actions/workflows/full-CI.yml)
[![pypi Badge](https://img.shields.io/pypi/v/mml-core)](https://pypi.org/project/mml-core/)
[![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/IMSY-DKFZ/mml/blob/main/LICENSE)
<br>
[![Python](https://img.shields.io/pypi/pyversions/mml-core.svg)](https://pypi.org/project/mml-core)
[![pytorch](https://img.shields.io/badge/PyTorch_2.0+-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![lightning](https://img.shields.io/badge/-Lightning_2.0+-792ee5?logo=pytorchlightning&logoColor=white)](https://lightning.ai/docs/pytorch/stable/)
[![hydra](https://img.shields.io/badge/Config-Hydra_1.3-89b8cd)](https://hydra.cc/) <br>
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![isort](https://img.shields.io/badge/%20imports-isort-%231674b1?style=flat&labelColor=ef8336)](https://pycqa.github.io/isort/)

</div>

<br>

`mml` is a research-oriented Python package for deep learning on many image tasks at once, e.g. for
[meta-learning](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=9428530) across datasets. It provides:

* a common format to store, load and combine RGB image datasets across task types (classification, segmentation, ...)
* a configurable command line interface for the full pipeline, from dataset creation to training, prediction and
  hyperparameter optimization
* experiment management that continues aborted runs, reuses previous results and runs experiments in parallel
* a plugin system and Python API to extend `mml` or use it interactively from scripts and notebooks

It builds on [lightning](https://github.com/Lightning-AI/pytorch-lightning),
[hydra](https://github.com/facebookresearch/hydra) and [optuna](https://github.com/optuna/optuna).

## Installation

`mml` supports Python 3.11 to 3.14. Install the core package and, optionally,
[plugins](https://mml.readthedocs.io/en/latest/api/plugins/overview.html), e.g. `mml-tasks` for ready-to-use
datasets:

```bash
pip install mml-core mml-tasks
```

`mml` reads its paths from an `mml.env` file. Create one, set at least `MML_DATA_PATH`, `MML_RESULTS_PATH` and
`MML_LOCAL_WORKERS` in it, and point `MML_ENV_PATH` to it:

```bash
mml-env-setup                          # creates mml.env in the current directory
export MML_ENV_PATH=$(pwd)/mml.env     # e.g. add this to your shell profile or conda environment
mml                                    # shows the mml logo if everything is set up
```

See the [installation guide](https://mml.readthedocs.io/en/latest/install.html) for details, conda and docker setups
and tab completion.

## Quick start

Download and convert the MNIST dataset (provided by `mml-tasks`), preprocess it once, then train a model and predict
the test split:

```bash
mml create task_list=[mnist_digit_classification]
mml pp task_list=[mnist_digit_classification]
mml train pivot.name=mnist_digit_classification mode.subroutines=[train,predict] mode.cv=false
```

Trained models, predictions and logs are stored in `MML_RESULTS_PATH`. Nearly every aspect can be configured from the
command line, e.g. `trainer.max_epochs=10` or `arch.name=resnet50`.

## Documentation

The [documentation](https://mml.readthedocs.io/en/latest/) covers:

* [getting started](https://mml.readthedocs.io/en/latest/usage.html), the
  [concepts](https://mml.readthedocs.io/en/latest/concepts.html) and the
  [CLI basics](https://mml.readthedocs.io/en/latest/cli_basics.html)
* [integrating your own data](https://mml.readthedocs.io/en/latest/index.html#use-your-own-data)
* [all CLI options](https://mml.readthedocs.io/en/latest/cli/overview.html) and the
  [API reference](https://mml.readthedocs.io/en/latest/api/overview.html)
* [plugins](https://mml.readthedocs.io/en/latest/plugins.html) and how to write your own

Changes are listed in the [changelog](CHANGELOG.md).

## Contributing

Bug reports and feature requests are welcome as [GitHub issues](https://github.com/IMSY-DKFZ/mml/issues). If you want
to contribute code, please read the [contribution guidelines](CONTRIBUTING.md).

Main author: Patrick Godau, [Division of Intelligent Medical Systems](https://www.dkfz.de/en/imsy),
German Cancer Research Center (DKFZ), Heidelberg. Contact: patrick.godau@dkfz-heidelberg.de

## Citation

If you use `mml` in a research paper, **please cite**:

```
@InProceedings{Godau2021TaskF,
    author="Godau, Patrick and Maier-Hein, Lena",
    editor="de Bruijne, Marleen and Cattin, Philippe C. and Cotin, St{\'e}phane and Padoy, Nicolas and Speidel, Stefanie and Zheng, Yefeng and Essert, Caroline",
    title="Task Fingerprinting for Meta Learning inBiomedical Image Analysis",
    booktitle="Medical Image Computing and Computer Assisted Intervention -- MICCAI 2021",
    year="2021",
    publisher="Springer International Publishing",
    pages="436--446"
}
```

## License and funding

`mml` is licensed under the permissive [MIT license](LICENSE), which is compatible with both academic and commercial
use. Copyright German Cancer Research Center (DKFZ) and contributors.

This project is/was supported by the German Federal Ministry of Health under the reference number 2520DAT0P1 as part of
the [pAItient](https://www.bundesgesundheitsministerium.de/ministerium/ressortforschung/handlungsfelder/forschungsschwerpunkte/digitale-innovation/modul-3-smarte-algorithmen-und-expertensysteme/paitient)
project, by [HELMHOLTZ IMAGING](https://helmholtz-imaging.de/), a platform of the Helmholtz Information & Data Science
Incubator, and by the Helmholtz Association under the joint research school
[HIDSS4Health – Helmholtz Information and Data Science School for Health](https://www.hidss4health.de/).
