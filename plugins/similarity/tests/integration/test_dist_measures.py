# LICENSE HEADER MANAGED BY add-license-header
#
# SPDX-FileCopyrightText: Copyright 2024, 2026 German Cancer Research Center (DKFZ) and contributors.
# SPDX-License-Identifier: MIT
#
import pytest


@pytest.mark.parametrize(
    "dist_measure",
    [
        "kld",
        "emd",
        # computing the fisher information matrix takes several minutes on CPU
        pytest.param("fed", marks=pytest.mark.gpu),
        "fid",
        "mmd",
        "semantic",
    ],
)
def test_dist_measures_console(script_runner, fake_task, no_plugins, dist_measure):
    ret = script_runner.run(
        [
            "mml",
            "similarity",
            "tasks=fake",
            f"distance={dist_measure}",
            # few samples keep feature extraction fast on CPU (default is 10000)
            "sampling=extraction_minimal",
        ],
        print_result=True,
    )
    assert ret.success
