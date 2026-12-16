# mml-suggest

This plugin provides the `suggest` mode, which compiles a pipeline blueprint for a new target task by transferring 
knowledge from other tasks: previously trained models and task similarities.

## Installation

```bash
pip install mml-suggest
```

This plugin depends on another plugin (`mml-similarity`), which is installed automatically.

## Usage

The target task is set via `pivot.name`. It is recommended to include a variety of closely related tasks in the task 
list, or leave it empty to let the scheduler determine related tasks. Task similarities must have been computed 
before, and models must have been trained on the related tasks. The pipeline can be orchestrated as follows:

 1. **compute** task similarities: `mml similarity distance=fed proj=my_distances`
 2. **crawl** information: `mml train proj=my_crawling` (it is recommended to run this often with a variety of 
    settings, e.g. learning rate, model, ..., you may also consider hyperparameter optimization on each of the tasks 
    or a gridsearch of multiple setups on all tasks)
 3. **suggest** a blueprint pipeline for the target task:

    ```bash
    mml suggest pivot.name=my_target_task proj=my_suggestion reuse.models=my_crawling +reuse.fed=my_distances
    ```

 4. **use** the blueprint on the target task:

    ```bash
    mml train pivot.name=my_target_task proj=my_optimization mode.use_blueprint=true reuse.blueprint=my_suggestion
    ```

Each step uses its own project in this example, which is up to you. Alternatively all commands may run in the same 
project. `reuse.models` also accepts a list of projects and `reuse.blueprint` a specific file number (e.g. 
`my_suggestion#3`).

## Further information

See the [changelog](https://github.com/IMSY-DKFZ/mml/blob/main/plugins/suggest/CHANGELOG.md).
