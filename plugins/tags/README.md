# mml-tags

This plugin provides additional task tags, which increase the possibilities to modify base tasks: e.g. shrinking or 
subsetting the training data, redistributing splits, restricting to classes or confusing labels.

## Installation

```bash
pip install mml-tags
```

## Usage

Type `mml-tags` for an overview on all available tags and their parameters. Tags are appended to a task name, using a 
tag is demonstrated here:

```bash
mml train task_list=[example_task+tag_one?parameter_one?parameter_two+tag_two+tag_three]
```

## Further information

See the [changelog](https://github.com/IMSY-DKFZ/mml/blob/main/plugins/tags/CHANGELOG.md).
