CLI basics
==========

This page introduces the most important command line options piece by piece. For full descriptions of all options see
:doc:`cli/overview`, for the ideas behind them see :doc:`concepts`.

``mml`` has a very flexible configuration mechanism from the command line using the `hydra <https://github.com/facebookresearch/hydra>`_ framework.
To understand the usage better we tackle piece by piece of the configuration.

.. _cli-mode:

mode
~~~~

``mml`` has a bunch of **modes** to choose from, which determine its behaviour. The results of these modes may interact with
each other, e.g. first training a model on one task with ``train`` and afterwards reusing this model on a different
task with transfer learning via ``tl`` (the details on the ``reuse`` functionality are explained below).
Each time you call ``mml`` you should therefore specify this mode. If no mode is given ``mml`` only shows basic information.
An overview of modes can be found at :doc:`modes`. Each mode usually has further configuration options, for example
a mode may split into several **subroutines** that can be composed individually. A typical call may be
``train mode.subroutines=[train,predict] mode.cv=false mode.nested=false`` that trains a model on fold 0 (no cross
validation) of the training data and uses the same model to predict the test samples of a task.


.. _cli-proj:

proj
~~~~

Each ``mml`` run is assigned to a **project**, which is represented by a top level directory at the ``MML_RESULTS_PATH``.
You can use any string to define such a project (``proj=fancy_new_feature``) and also reuse existing projects. By default
the ``proj=default`` project is used, any new project name will automatically create the folder.
Multiple runs can be assigned to the same project sequentially or even in parallel. Inside the project folder (precisely
inside its ``runs`` subdir) each run will individually create a run folder that contains e.g. the ``exp.log`` file as well as
other information. Note that the results of a run are not stored at experiment level, but at project level to enable
shared usage across runs (and even across projects).

.. _continue-option:

continue
~~~~~~~~

In case a run failed (e.g. CUDA OOM) or you had for some reason to
stop the run, you may **continue** this run later on via specifying the continue flag. This is advantageous in case you are
developing a new feature or have a long series of computations already done within the run you do not want to repeat.
You can either specify the exact ``runs``
subdir (``continue=2023-03-23/11-51-42``) to continue or as a shortcut start from the latest run (``continue=latest``).
If you use ``continue`` any other argument besides ``proj`` is ignored.


tasks/task_list/pivot
~~~~~~~~~~~~~~~~~~~~~

To determine which task is used within a mode to be processed use either ``task_list=[task_a,task_b,task_c]`` or define
a `my_tasks.yaml`` config file in ``configs/tasks`` and simplify to ``tasks=my_tasks``. Many modes behave differently if
a designated **pivot task** is given via ``pivot.name=task_a``, note that providing ``pivot.name`` automatically adds
the task in the ``task_list`` (or ``tasks`` config file) if not already present.

hydra.verbose
~~~~~~~~~~~~~

For debugging purposes you may activate verbose logging (note that ``mml`` logs both to the ``stdout`` as well as to
the ``exp.log`` file of the run) by setting general ``hydra.verbose=true`` or specifying the loggers/modules you want
to debug by e.g. ``hydra.verbose=[mml.core,hydra]`` (see `hydra docs <https://hydra.cc/docs/tutorials/basic/running_your_app/logging/>`_).

.. _cli-reuse:

reuse
~~~~~

If you have produced some result and want to reuse them in another experiment (e.g. extracted
features for a task in another task similarity experiment) you can use the ``reuse`` config option
as shown in the examples below:

.. code-block:: bash

    mml XXX proj=test reuse=none  # won't load any reusables (default)
    mml XXX proj=test reuse.models=other_proj  # loads models from project 'other_proj'
    mml XXX proj=test reuse.predictions=[other_proj,foo_proj, baz_proj]  # loads predictions from multiple projects
    mml XXX proj=test reuse.parameters=other_proj#3  # loads parameters with number 3 from project 'other_proj'

By default the most recent results within any project are reused! Appending ``#`` and some integer refers to a specific
file number (e.g. the parameter file ``model_0003.pth`` in the example above). If multiple projects are specified the
last found entry is kept (e.g. if in the example above ``other_proj`` and `foo_proj`` hold predictions for a task, but not
``baz_proj``, then the last predictions from ``foo_proj`` are reused. A fundamental exception to this mechanism are models since here
ALL models are loaded - within a project and across a given list of projects (specifying ``#`` is not allowed).

.. _cli-trainer:

trainer
~~~~~~~

Under the hood ``mml`` uses `lightning <https://github.com/Lightning-AI/lightning>`_ to run deep learning routines. This
allows a very flexible parametrization of training behaviour through the interface of the
`lightning trainer class <https://lightning.ai/docs/pytorch/stable/common/trainer.html>`_. You can pass through any
arguments to the trainer via ``trainer.kwarg=value`` from the CLI. (Some values are set by default from ``mml`` others
are not, so you may sometimes need to add a ``+`` in front for those not used previously.)

.. code-block:: bash

    mml train proj=test trainer.accelerator=tpu  # use given TPU's for computations (default=auto)
    mml train proj=test trainer.max_epochs=40  # will stop training after 40 epochs
    mml train proj=test +trainer.profiler=advanced  # use lightning advanced profiler during training

others
~~~~~~

`Lightning <https://github.com/Lightning-AI/lightning>`_ offers more features like callbacks and model tuning
which are mapped to ``callbacks`` and ``tune`` CLI within ``mml``. Furthermore there are plenty of other
possibilities to set behaviour from CLI. To give you examples:

sampling, seed, gpus, arch, ....

.. code-block:: bash

    mml train proj=test callbacks=[mixup,swa] cbs.swa.swa_lrs=0.005  # use MixUp and SWA callbacks, set swa lr
    mml train proj=test augmentations=randaugment tune.lr=true  # use RandAugment and auto LR finder
    mml train proj=test sampling.sample_num=1000 sampling.batch_size=100  # set batch size and number of samples per epoch
    mml train proj=test seed=42 arch.name=resnet50  # use random seed 42 and a resnet50 model

Type ``mml --help`` to see all available provided config files (or look into the ``mml/configs`` folder
for more details). At all times you may add ``--cfg=job`` to your command to give you the fully compiled
config file (may interesting to detect new options and become aware of defaults).

--multirun
~~~~~~~~~~

Attaching ``--multirun`` to your command will start the job in hpo mode. Note that multirun does not offer
the ``continue`` functionality! Read more about this in :doc:`hpo`.
