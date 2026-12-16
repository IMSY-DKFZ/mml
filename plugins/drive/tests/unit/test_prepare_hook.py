# LICENSE HEADER MANAGED BY add-license-header
#
# SPDX-FileCopyrightText: Copyright 2024, 2026 German Cancer Research Center (DKFZ) and contributors.
# SPDX-License-Identifier: MIT
#

from types import SimpleNamespace

import pytest
from mml_drive.prepare_hook import prepare_exp

from mml.core.scripts.exceptions import MMLMisconfigurationException


def prepare_dataset(dset_name):
    """Stand-in for the create scheduler's dataset preparation command, only its name is relevant."""


@pytest.fixture
def scheduler(tmp_path):
    """Minimal stand-in for a create scheduler that plans to prepare the dataset ``some_dset``."""
    download_path = tmp_path / "local" / "DOWNLOADS" / "some_dset"
    download_path.mkdir(parents=True)
    return SimpleNamespace(
        commands=[prepare_dataset],
        params=[["some_dset"]],
        fm=SimpleNamespace(get_download_path=lambda dset_name: download_path),
    )


def test_unset_drive_is_skipped(scheduler, monkeypatch):
    monkeypatch.delenv("MML_NW_DRIVE", raising=False)
    prepare_exp(scheduler)
    assert list(scheduler.fm.get_download_path("some_dset").iterdir()) == []


def test_missing_drive_raises(scheduler, monkeypatch, tmp_path):
    monkeypatch.setenv("MML_NW_DRIVE", str(tmp_path / "not_mounted"))
    with pytest.raises(MMLMisconfigurationException, match="not_mounted"):
        prepare_exp(scheduler)


def test_dataset_is_copied_from_drive(scheduler, monkeypatch, tmp_path):
    downloads = tmp_path / "drive" / "MedicalMetaLearner" / "DOWNLOADS"
    (downloads / "some_dset").mkdir(parents=True)
    (downloads / "some_dset" / "data.zip").write_text("content")
    monkeypatch.setenv("MML_NW_DRIVE", str(tmp_path / "drive"))
    prepare_exp(scheduler)
    assert (scheduler.fm.get_download_path("some_dset") / "data.zip").read_text() == "content"
