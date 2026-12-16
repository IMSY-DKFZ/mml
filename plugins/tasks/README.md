# mml-tasks

This plugin provides a wide range of ready-to-use datasets and tasks (classification, segmentation, ...) for `mml`.

> In order to create tasks `mml` might automatically download data. It is your responsibility to take care of the 
> individual licensing regulations of such data and comply with them. See the respective task creators for more details.

## Installation

```bash
pip install mml-tasks
```

Some of the tasks require the [kaggle API](https://github.com/Kaggle/kaggle-api), which requires some authentication 
to be set up. Based on the documentation this can be done via a `kaggle.json` file at a location depending on your OS, 
or as the MML internal solution add your [credentials](https://github.com/Kaggle/kaggle-api#api-credentials) to the 
`mml.env` file.

```bash
export KAGGLE_USERNAME=your_kaggle_username
export KAGGLE_KEY=your_kaggle_api_key
```

## Usage

Call `mml-tasks` from the terminal to receive a report of available tasks and datasets, and to filter them. Run 
`mml-tasks --help` for more details.

Tasks can then be created with the `create` mode as usual, e.g.

```bash
mml create task_list=[mnist_digit_classification]
```

## Further information

Dataset download links might become deprecated over time. Please report any outdated urls via the
[issue tracker](https://github.com/IMSY-DKFZ/mml/issues) and we will try to fix those. See also the
[changelog](https://github.com/IMSY-DKFZ/mml/blob/main/plugins/tasks/CHANGELOG.md).
