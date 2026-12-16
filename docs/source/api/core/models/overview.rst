mml.core.models
===============

``MML`` abstracts it's models into underlying :mod:`torch` models and overlaying `lightning <https://lightning.ai/docs/pytorch/stable/>`_ models. The ``torch``
model encapsulates the network description while the ``lightning`` wrapper controls loss computation,
optimizer, metrics and logging.

This allows very simple extensions via adding new ``torch`` models and wrapping those with the same ``lightning``
module. Two examples for very flexible ``torch`` models are the :mod:`~mml.core.models.timm` and
:mod:`~mml.core.models.smp` models that build upon the `timm <https://github.com/huggingface/pytorch-image-models>`_ library and the
`segmentation_models_pytorch <https://github.com/qubvel-org/segmentation_models.pytorch>`_ library respectively. So far only ``single frame`` tasks are supported by the
:mod:`~mml.core.models.lightning_single_frame` ``lightning wrapper`` but video clip support is planned.


.. toctree::
    :hidden:
    :maxdepth: 1

    torch_base
    timm
    smp
    lightning_single_frame
    merger
