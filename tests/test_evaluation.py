import anndata
import numpy as np
import pandas as pd
import pytest
import torch

from eval import get_ate_metrics
from sams_vae.analysis.average_treatment_effects import (
    estimate_data_average_treatment_effects,
    estimate_model_average_treatment_effect,
)


def test_observed_ate_excludes_zero_count_rows():
    counts = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32)
    obs = pd.DataFrame({"label": ["control", "control", "target"]}, index=["1", "2", "3"])
    data = anndata.AnnData(counts, obs=obs)
    result = estimate_data_average_treatment_effects(data, "label", "control", "perturbseq")
    log_count = np.log2(10001)
    np.testing.assert_allclose(result.X, [[-log_count, log_count]])


class FixedCountModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.device_anchor = torch.nn.Parameter(torch.zeros(()))

    def forward(self, D, condition_values, n_particles):
        counts = condition_values["counts"]
        if D.item() == 1:
            counts = counts.flip(-1)
        return {}, {"x": counts}


def test_generated_ate_counts_nonzero_draws_across_batches():
    counts = torch.tensor([[[1., 0.]], [[0., 0.]], [[2., 0.]]])
    kwargs = dict(
        model=FixedCountModel(),
        guide=lambda **kwargs: ({}, {}),
        dosages_alt=torch.ones(1, 1),
        dosages_control=torch.zeros(1, 1),
        n_particles=3,
        method="perturbseq",
        batch_size=2,
    )
    result = estimate_model_average_treatment_effect(
        **kwargs, condition_values={"counts": counts}
    )
    log_count = np.log2(10001)
    np.testing.assert_allclose(result, [[-log_count, log_count]])

    with pytest.raises(ValueError, match="No nonzero libraries generated for the control"):
        estimate_model_average_treatment_effect(
            **kwargs, condition_values={"counts": torch.zeros_like(counts)}
        )


def test_ate_metrics_support_small_panels_and_empty_splits():
    effects = anndata.AnnData(np.arange(16, dtype=np.float32).reshape(2, 8))
    metrics = get_ate_metrics(effects, effects)
    assert list(metrics.values()) == pytest.approx([1.] * 4)
    empty = effects[:0]
    empty_metrics = get_ate_metrics(empty, empty)
    assert empty_metrics.keys() == metrics.keys()
    assert all(np.isnan(value) for value in empty_metrics.values())
