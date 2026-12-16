# LICENSE HEADER MANAGED BY add-license-header
#
# SPDX-FileCopyrightText: Copyright 2024, 2026 German Cancer Research Center (DKFZ) and contributors.
# SPDX-License-Identifier: MIT
#

import omegaconf
import pytest

from mml.core.data_loading.augmentations.albumentations import AlbumentationsAugmentationModule
from mml.core.data_loading.task_attributes import Modality


def test_valid_transform_from_config(image):
    conf_str = """
    pipeline:
     - name: ShiftScaleRotate
       shift_limit: 0.2
       scale_limit: 0.2
       rotate_limit: 30
       p: 0.5
     - name: RGBShift
       r_shift_limit: 15
       g_shift_limit: 15
       b_shift_limit: 15
       p: 0.5
     - name: RandomBrightnessContrast
       p: 0.5
    """
    conf = omegaconf.OmegaConf.create(conf_str)
    transforms = AlbumentationsAugmentationModule(
        cfg=conf["pipeline"],
        device="cpu",
        is_last=False,
        is_first=False,
        means=None,
        stds=None,
        floatify=False,
        tensorize=False,
    )
    assert len(transforms) == 3
    # apply transform
    transforms(**{Modality.IMAGE.value: image})


def test_transform_default_probabilities(image, mask):
    # transforms without explicit `p` must use their own default (e.g. 1.0 for resizing), not a serialization default
    conf = omegaconf.OmegaConf.create(
        [
            {"name": "SmallestMaxSize", "max_size": 256},
            {"name": "PadIfNeeded", "min_height": 288, "min_width": 288},
            {"name": "Resize", "height": 256, "width": 256},
            {"name": "RandomCrop", "height": 10, "width": 10},
            {"name": "Affine", "rotate": 15, "p": 0.5},
        ]
    )
    transforms = AlbumentationsAugmentationModule(
        cfg=conf, device="cpu", is_last=True, is_first=True, means=None, stds=None, floatify=True, tensorize=True
    )
    probabilities = [t.p for t in transforms.pipeline.transforms]
    assert probabilities[:5] == [1.0, 1.0, 1.0, 1.0, 0.5]
    for _ in range(20):
        out = transforms(**{Modality.IMAGE.value: image, Modality.MASK.value: mask})
        assert tuple(out[Modality.MASK.value].shape) == (10, 10)


def test_invalid_transform_from_config():
    conf_str = """
        pipeline:
          - name: MyImaginedTransform
            p: 1.5
          - name: RandomBrightnessContrast
            p: 0.5
        """
    conf = omegaconf.OmegaConf.create(conf_str)
    with pytest.raises(KeyError, match="MyImaginedTransform"):
        AlbumentationsAugmentationModule(
            cfg=conf["pipeline"], device="cpu", is_last=False, is_first=False, means=None, stds=None
        )
