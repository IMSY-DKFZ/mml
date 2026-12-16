# LICENSE HEADER MANAGED BY add-license-header
#
# SPDX-FileCopyrightText: Copyright 2024, 2026 German Cancer Research Center (DKFZ) and contributors.
# SPDX-License-Identifier: MIT
#

import pytest
import torch
from peft import LoraConfig

from mml.core.data_loading.task_attributes import Modality, RGBInfo, Sizes, TaskType
from mml.core.data_loading.task_struct import TaskStruct
from mml.core.models.timm import TimmGenericModel
from mml.core.models.torch_base import BaseModel


@pytest.mark.parametrize("model_name", ["resnet18", "vit_tiny_r_s16_p8_224"])
def test_timm_freeze_unfreeze(model_name, dummy_task_struct):
    model = TimmGenericModel(name=model_name, pretrained=True, drop_rate=0.5)
    model.add_head(task_struct=dummy_task_struct)
    model.freeze_backbone()
    assert not next(model.backbone.parameters()).requires_grad
    assert next(model.heads[dummy_task_struct.name].parameters()).requires_grad
    model.unfreeze_backbone()
    assert next(model.backbone.parameters()).requires_grad


def test_timm_multi_heads():
    model = TimmGenericModel(name="resnet18", pretrained=True, drop_rate=0.5)
    struct_one = TaskStruct(
        name="dummy",
        task_type=TaskType.CLASSIFICATION,
        means=RGBInfo(*[0.1, 0.2, 0.3]),
        stds=RGBInfo(*[0.4, 0.5, 0.6]),
        sizes=Sizes(*[1, 2, 3, 4]),
        relative_root="dummy_root",
        class_occ={"one": 1, "two": 2},
        preprocessed="none",
        keywords=[],
        idx_to_class={0: "one", 1: "two"},
        modalities={Modality.CLASS: "stuff"},
    )
    struct_two = TaskStruct(
        name="dummy_two",
        task_type=TaskType.MULTILABEL_CLASSIFICATION,
        means=RGBInfo(*[0.1, 0.2, 0.3]),
        stds=RGBInfo(*[0.4, 0.5, 0.6]),
        sizes=Sizes(*[1, 2, 3, 4]),
        relative_root="dummy_root",
        class_occ={"one": 1, "two": 2, "three": 3},
        preprocessed="none",
        keywords=[],
        idx_to_class={0: "one", 1: "two", 3: "three"},
        modalities={Modality.SOFT_CLASSES: "stuff"},
    )
    struct_three = TaskStruct(
        name="dummy_three",
        task_type=TaskType.REGRESSION,
        means=RGBInfo(*[0.1, 0.2, 0.3]),
        stds=RGBInfo(*[0.4, 0.5, 0.6]),
        sizes=Sizes(*[1, 2, 3, 4]),
        relative_root="dummy_root",
        class_occ={"one": 1, "two": 2},
        preprocessed="none",
        keywords=[],
        idx_to_class={0: "one", 1: "two"},
        modalities={Modality.VALUE: "stuff"},
    )
    model.add_head(struct_one)
    model.add_head(struct_two)
    model.add_head(struct_three)
    result = model(torch.rand((7, 3, 224, 224)))
    assert all(struct.name in result for struct in [struct_one, struct_two, struct_three])
    assert all(isinstance(result[struct.name], torch.Tensor) for struct in [struct_one, struct_two, struct_three])


@pytest.mark.parametrize("model_name", ["resnet18", "vit_tiny_r_s16_p8_224"])
def test_timm_count_parameters(model_name, dummy_task_struct):
    model = TimmGenericModel(name=model_name, pretrained=True, drop_rate=0.5)
    bb_pars = model.count_parameters()["backbone"]
    model.add_head(task_struct=dummy_task_struct)
    _ = model.count_parameters()[dummy_task_struct.name]
    assert bb_pars == model.count_parameters()["backbone"]  # backbone pars do not change with another head
    model.freeze_backbone()
    assert model.count_parameters()["backbone"] == 0
    assert model.count_parameters(only_trainable=False)["backbone"] > 0


@pytest.mark.parametrize("model_name", ["resnet18", "vit_tiny_patch16_224.augreg_in21k"])
def test_timm_peft(model_name):
    lora_cfg = LoraConfig(r=8, target_modules="auto")
    model = TimmGenericModel(name=model_name, pretrained=True, drop_rate=0.5)
    model.set_peft(peft_cfg=lora_cfg)
    c, h, w = model.input_size
    t = torch.rand(1, c, h, w)
    _ = model(t)


def test_timm_peft_save_load(tmp_path, dummy_task_struct):
    path = tmp_path / "model.mml"
    model = TimmGenericModel(name="resnet18", pretrained=False, drop_rate=0.5)
    model.add_head(task_struct=dummy_task_struct)
    model.set_peft(peft_cfg=LoraConfig(r=8, target_modules="auto"))
    with torch.no_grad():
        # make the adapters non-trivial, LoRA initialises B with zeros so the adapter output would vanish
        for name, param in model.backbone.named_parameters():
            if "lora_B" in name:
                param.fill_(0.1)
    model.eval()
    t = torch.rand(2, *model.input_size)
    expected = model(t)[dummy_task_struct.name]
    model.save_checkpoint(path)
    loaded_model = BaseModel.load_checkpoint(path)
    loaded_model.eval()
    assert isinstance(loaded_model, TimmGenericModel)
    assert loaded_model._peft_kwargs == model._peft_kwargs
    assert loaded_model.count_parameters() == model.count_parameters()
    assert torch.allclose(loaded_model(t)[dummy_task_struct.name], expected)
