# LICENSE HEADER MANAGED BY add-license-header
#
# SPDX-FileCopyrightText: Copyright 2024, 2026 German Cancer Research Center (DKFZ) and contributors.
# SPDX-License-Identifier: MIT
#

import pytest

import mml.core.data_preparation.dset_creator as dset_creator_module
from mml.core.data_preparation.dset_creator import DSetCreator
from mml.core.scripts.exceptions import MMLMisconfigurationException


@pytest.mark.parametrize("exception", [SystemExit(1), OSError("no credentials")])
def test_kaggle_download_without_credentials(file_manager, monkeypatch, exception):
    # recent kaggle versions exit the interpreter on missing credentials, this must not kill mml
    class FailingKaggleApi:
        def authenticate(self):
            raise exception

        def competition_download_files(self, *args, **kwargs):
            raise AssertionError("download must not be attempted without authentication")

    monkeypatch.setattr(dset_creator_module, "kaggle_api", FailingKaggleApi())
    creator = DSetCreator("DSET001_name")
    with pytest.raises(MMLMisconfigurationException, match="Kaggle authentication failed"):
        creator.kaggle_download(competition="some-competition")


def test_data_type(file_manager):
    # dset creator uses file manager instance
    url = "http://test/images.tar"
    file_name = "images.tar"
    data_kind = "invalid"
    dset_name = "DSET001_name"
    creator = DSetCreator(dset_name)
    with pytest.raises(ValueError, match=r"data_kind invalid invalid"):
        creator.download(url, file_name, data_kind)
