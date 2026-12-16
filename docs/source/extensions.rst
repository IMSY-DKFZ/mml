Extending mml
=============

``mml`` supports a lot of possible extensions. You can find some examples in the :doc:`plugins`. This page lists and
explains the possible entry points.

Hook into mml
-------------

Depending on your use case there might be necessity to hook into the ``mml`` runtime to provide your own
scheduler, datasets, path assignments and more. To make ``mml`` use a local config folder within your project
read the corresponding section in :doc:`install`. There you can already create newly available config
files or modify default configurations. But to define e.g. a new mode with a new scheduler you have to make this
scheduler available inside ``mml``. Here are multiple options:

  * call the ``mml`` CLI from inside your code
  * make your package importable and use ``hydra.instantiate`` to refer to your class/function through the configs
  * provide the ``mml`` entry point from inside your package, to load it as plugin during ``mml`` initialization
  * clone the ``mml`` source code and make your adaptions directly within ``mml``

The options are ordered by increasing complexity which means more possibilities on the one hand but also requiring
deeper understanding of ``mml``.

call mml CLI
~~~~~~~~~~~~

An example for the first option is given in the "Use your own data" section of :doc:`index`. It involves importing
the objects of ``mml`` you want to modify, e.g. register a data creator and finally call the ``mml.cli.main``
function to pass any CLI parameters forward. Note that as a downside ``hydra`` cannot instantiate your defined objects
unless your package is installable and you also have no runtime access to e.g. the path assignments of the file manager.

.. _hook-hydra-instantiate:

hydra.instantiate
~~~~~~~~~~~~~~~~~

The next option is to package your code. This basically requires a ``setup.cfg`` and/or ``pyproject.toml`` file in
your project. Please refer to the `packaging documentation <https://packaging.python.org/en/latest/tutorials/packaging-projects/>`_
for the details of this process. Assume your package is named ``foo`` and you have a module ``foo.bar`` defining a
class ``BuzzScheduler`` (inherited from :class:`~mml.core.scripts.schedulers.base_scheduler.AbstractBaseScheduler`). Then you could
create a new config file ``buzz.yaml`` inside ``configs/mode`` as follows:

.. code-block:: yaml

    # @package _global_

    defaults:
      - override /augmentations: no_norm
      - override /sampling: extraction_default

    mode:
      id: BUZZ
      scheduler:
        _target_: foo.bar.BuzzScheduler
      subroutines:
        - a
        - b
      var_one: 1337
      var_two: 42

    sampling:
      sample_num: 1000

This will behave as follows: after hydra compiles the config with a CLI command starting like ``mml buzz`` the ``buzz.yaml``
file is included and overrides the default ``augmentation`` and ``sampling`` configs. Further it even more overwrites
``sampling.sample_num`` value and when ``MML`` starts it will use ``hydra.instantiate`` to load the ``foo.bar.BuzzScheduler``
scheduler. It may implement one or multiple subroutines determining its behaviour and also take ``cfg.mode.var_one`` and
``cfg.mode.var_two`` values into consideration. See `Scheduler`_ below for more details on writing your own
scheduler.

entry point
~~~~~~~~~~~

If you want to modify or extend ``MML``'s behaviour outside the scope of a a single class (like the scheduler above)
and provide e.g. additional options to some of the core functions, like a new method of
:class:`~mml.core.scripts.schedulers.base_scheduler.AbstractBaseScheduler` or automatically register a
:class:`~mml.core.data_preparation.task_creator.TaskCreator` to be available in mode ``create``, you can make your
package a plugin of ``MML`` by adding the following section to your ``setup.cfg``:

.. code-block:: none

    [options.entry_points]
    mml.plugins =
        your_plugin_name = foo.bar

Each time ``MML`` starts all available plugins are loaded automatically, which means importing of ``foo.bar`` in the above case.
The ``__init__.py`` file of this module may then modify ``MML`` internals. You can find examples for this at :doc:`plugins`.

edit source
~~~~~~~~~~~

Finally consider cloning the ``MML`` repository and modify it's behaviour directly at the source. Have a look at
:doc:`api/overview` as good starting point to navigate through the internals of ``MML``.

Scheduler
---------

Writing a new scheduler allows you to completely design new processes inside ``mml`` while leveraging all of its
infrastructure and seamlessly integrate with existing procedures. New schedules are implemented by inheriting from the
:class:`~mml.core.scripts.schedulers.base_scheduler.AbstractBaseScheduler`. Several examples are provided in the
:doc:`api/core/scripts/overview` module, as well as scattered through some :doc:`plugins`. The first step would be to
consider the atomic steps of the scheduler. Usually they incorporate the interaction with a single or few tasks and
produce some sort of artifact as result of calculations (e.g. a trained model, extracted features, visualizations, ...).
Let's assume there are two atomic steps: ``step_a`` and ``step_b``, where the first one runs on every task of the task
list producing some artifact and the second runs a single time to aggregate all artifacts. Their methods might look like

.. code-block:: python

    class BuzzScheduler(AbstractBaseScheduler):
        def step_a(self, task_name):
            struct = self.get_struct(task_name)
            # do calculations
            datamodule = self.create_datamodule(struct)
            artifact = heavy_work(datamodule)
            # store
            path = self.fm.construct_saving_path(obj=artifact, key='foo', task_name=task_name)
            artifact.store(path)
            # attach path to struct (this will make it persistent across atomic steps)
            struct.paths['foo'] = path

        def step_b(self):
            # load artifacts
            artifacts = {}
            for task_name in self.cfg.task_list:
                struct = self.get_struct(task_name)
                artifacts[task_name] = load_my_artifact(path=struct.paths['foo'])
            # do some work
            end_result = heavy_work(artifacts)
            # store
            path = self.fm.construct_saving_path(obj=end_result, key='baz')
            end_result.store(path)

Now the only thing remaining is to tell the scheduler what subroutines are available and how they shall compose.

.. code-block:: python

    class BuzzScheduler(AbstractBaseScheduler):
        def __init__(self, cfg: DictConfig):
            # initialize
            super(BuzzScheduler, self).__init__(cfg=cfg, available_subroutines=["a", "b"])

        def create_routine(self):
            # -- add step_a commands
            if "a" in self.subroutines:  # subroutines may be called independently
                for task in self.cfg.task_list:
                    self.commands.append(self.step_a)
                    self.params.append([task])
            # -- add step_b command
            if "b" in self.subroutines:
                # run only once, no args
                self.commands.append(self.step_b)
                self.params.append([])

To make your scheduler accessible you need to provide a ``mode`` config. You may either place this config inside the
original ``mml`` config folder (e.g. if you cloned the repo), create a dedicated config folder where you like (using
``mml-copy-conf`` (see :doc:`install`) or provide them through a plugin (see :doc:`plugins`). An example ``mode``
config and how it interacts with the other configs is shown in :ref:`hook-hydra-instantiate` above.

Modalities and TaskTypes
------------------------

Adding a new :class:`~mml.core.data_loading.task_attributes.Modality` and/or a new
:class:`~mml.core.data_loading.task_attributes.TaskType` requires the following steps

  * add your modality and task type to the respective ``Enum`` classes at :mod:`~mml.core.data_loading.task_attributes`
  * make sure to provide the correct entry in :meth:`~mml.core.data_loading.task_attributes.TaskType.requires`
  * if a new modality is used:
    * provide a :class:`~mml.core.data_loading.modality_loaders.ModalityLoader` class and link it correctly in the configs (`config/loaders`)
    * write a verifier (see :mod:`~mml.core.data_preparation.task_creator`) and add it to the :attr:`~mml.core.data_preparation.task_creator.MODALITY_VERIFIER_MAP`
    * check compatibility with `kornia <https://github.com/kornia/kornia/blob/33cffcd33ee73e4a3006469d24518ca0c75c3a02/kornia/constants.py#L56>`_ and`albumentations <https://github.com/albumentations-team/albumentations/blob/main/albumentations/core/transforms_interface.py#L162>`_, specifically ensure compatibility with :attr:`~mml.core.data_loading.augmentations.kornia.KORNIA_VALID_MODALITIES`
  * if a new task type is used:
    * add the target modality to the :class:`~mml.core.data_loading.task_struct.TaskStruct` target property
    * add heads that handle that task type to the model you intend to use
    * add a config route entry to :attr:`~mml.core.models.lightning_single_frame.CONFIGS_ROUTES`
    * create configs in `configs/metrics` as well as `configs/loss` representing suitable metrics and loss options
    * link created configs in the respective `defaults.yaml` config file of those two folders

Pre- and Post-processing
------------------------

experiment preparation
~~~~~~~~~~~~~~~~~~~~~~

Especially to planning ``MML`` experiments there is the :mod:`mml.interactive` module, offering the
:class:`~mml.interactive.planning.MMLJobDescription` class. The following snippet shows an example usage:

.. code-block:: python

    from mml.interactive import DefaultRequirements, EmbeddedJobRunner, MMLJobDescription, write_out_commands

    reqs = DefaultRequirements()
    project = 'my_project'
    all_tasks = ['task_a', 'task_b', 'task_c']
    cmds = list()
    # step one: task creation
    cmds.append(MMLJobDescription(prefix_req=reqs, mode='create', config_options={'task_list': all_tasks, 'proj': project}))
    # step two: make sure all tasks are preprocessed
    cmds.append(MMLJobDescription(prefix_req=reqs, mode='pp', config_options={'task_list': all_tasks, 'proj': project}))
    # (optional) step three: modify tasks (in this case create subsets)
    cmds.append(MMLJobDescription(prefix_req=reqs, mode='info', config_options={'task_list': all_tasks, 'tagging.all': '+subset?0_1', 'proj': project}))
    # now either put all commands into a bash file
    write_out_commands(cmd_list=cmds, name='my_commands_file.txt')
    # or run them directly
    runner = EmbeddedJobRunner()
    for job in cmds:
        runner.run(job=job)

experiment evaluation
~~~~~~~~~~~~~~~~~~~~~

The MML framework offers extensive log information, both to the console and to the ``exp.log`` file of
each run. In addition any NN training can be monitored by some experiment logger. By default
``logging.exp_logger=tensorboard`` is active. To show these information you need to install
`tensorboard <https://www.tensorflow.org/tensorboard>`_. This can for example be done via

.. code-block:: bash

    pip install tensorboard

To start tensorboard call

.. code-block:: bash

    tensorboard --logdir path/to/results

and navigate to `localhost:6006` within your preferred browser. Loss curves and metrics are shown in the ``SCALARS`` tab.
Multirun experiments may be best inspected via the ``HPARAMS`` tab, comparing specific combinations of hyperparameters
with different views. Setting ``logging.samples=n`` also logs n sample images with model predictions per epoch in the
``IMAGES`` tab. There you can also find a confusion matrix for each epoch if ``logging.cm`` is set to ``true``.

For large scale evaluation loading model storages and the corresponding pipelines works as easy as follows with the
``mml.interactive`` module:

.. code-block:: python

    import mml.interactive
    # some interactive sessions do not inherit MML_ENV_PATH env variable, you may provide this directly
    mml.interactive.init(env_path=...)
    all_models = mml.interactive.load_project_models(project='my_project')
    # this will return a dictionary with all instantiated models storages in a list assigned as value to each task as key
    model_storage = all_models['my_sample_task'][0]
    model_storage.metrics  # holds all train/val metrics across the training
    model_storage.pipeline  # holds the path to the yaml file specifying all relevant training configurations
    model_storage.parameters  # holds path to model weights after training
    model_storage.predictions  # holds paths to all predictions made with this model
    ...
