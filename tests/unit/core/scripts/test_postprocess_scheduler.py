# LICENSE HEADER MANAGED BY add-license-header
#
# SPDX-FileCopyrightText: Copyright 2024, 2026 German Cancer Research Center (DKFZ) and contributors.
# SPDX-License-Identifier: MIT
#

import numpy as np
import pytest
import torch

from mml.core.scripts.schedulers.postprocess_scheduler import quantify_prior


def _simulate(prevalence, n, n_classes, generator):
    """Draws labels with given prevalence and noisy but informative class probabilities for them."""
    labels = torch.multinomial(torch.tensor(prevalence), n, replacement=True, generator=generator)
    logits = 2.0 * torch.nn.functional.one_hot(labels, n_classes).float()
    logits += torch.randn(n, n_classes, generator=generator)
    return torch.softmax(logits, dim=1), labels


@pytest.mark.parametrize("true_prior", [[0.6, 0.3, 0.1], [1 / 3, 1 / 3, 1 / 3], [0.1, 0.2, 0.7]])
def test_quantify_prior_recovers_shifted_prevalence(true_prior):
    gen = torch.Generator().manual_seed(42)
    train_probs, train_labels = _simulate([1 / 3, 1 / 3, 1 / 3], 3000, 3, gen)
    unlabelled_probs, _ = _simulate(true_prior, 3000, 3, gen)
    prior = quantify_prior(
        train_probs=train_probs, train_labels=train_labels, unlabelled_probs=unlabelled_probs, num_classes=3
    )
    assert isinstance(prior, np.ndarray)
    assert prior.shape == (3,)
    assert np.isclose(prior.sum(), 1.0)
    assert (prior > 0).all()
    np.testing.assert_allclose(prior, true_prior, atol=0.06)


def test_quantify_prior_clips_zero_prevalence():
    gen = torch.Generator().manual_seed(0)
    train_probs, train_labels = _simulate([0.5, 0.5], 1000, 2, gen)
    # unlabelled data consists of class 0 only, estimate for class 1 may hit zero and must be clipped
    unlabelled_probs, _ = _simulate([1.0, 0.0], 1000, 2, gen)
    prior = quantify_prior(
        train_probs=train_probs, train_labels=train_labels, unlabelled_probs=unlabelled_probs, num_classes=2
    )
    assert (prior > 0).all()
    assert np.isclose(prior.sum(), 1.0)
    assert prior[0] > 0.9
