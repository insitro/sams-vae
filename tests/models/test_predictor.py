import numpy as np
import pytest
import torch

from sams_vae import models


@pytest.fixture
def conditional_predictor():
    dims = dict(n_latent=2, n_treatments=3, n_phenos=1)
    model = models.ConditionalVAEModel(
        **dims, likelihood_key="normal", decoder_n_layers=1, decoder_n_hidden=4
    )
    guide = models.ConditionalVAEGuide(
        **dims,
        encoder_n_layers=1,
        encoder_n_hidden=4,
        encoder_input_normalization=None,
        x_normalization_stats=None,
    )
    return models.ConditionalVAEPredictor(model, guide)


@pytest.mark.parametrize("n_particles", [1, 2])
def test_sample_observations_preserves_particle_and_feature_axes(
    conditional_predictor, n_particles
):
    result = conditional_predictor.sample_observations(
        torch.eye(3), ["a", "b", "c"], n_particles=n_particles
    )
    assert result.shape == (3 * n_particles, 1)
    assert result.obs["perturbation_idx"].tolist() == np.repeat(
        np.arange(3), n_particles
    ).tolist()
    assert result.obs["particle_idx"].tolist() == list(range(n_particles)) * 3


def test_ate_expands_fixed_latent_for_the_final_particle_batch(conditional_predictor):
    kwargs = dict(
        dosages_alt=torch.eye(3),
        dosages_control=torch.zeros(1, 3),
        method="mean",
        n_particles=5,
        batch_size=2,
    )
    shared_z = torch.ones(1, 2)
    broadcast = conditional_predictor.estimate_average_treatment_effects(
        **kwargs, condition_values={"z": shared_z}
    )
    explicit = conditional_predictor.estimate_average_treatment_effects(
        **kwargs, condition_values={"z": shared_z.expand(5, 1, 2)}
    )
    np.testing.assert_array_equal(broadcast.X, explicit.X)


@pytest.mark.parametrize(
    ("guide_class", "extra_kwargs"),
    [
        (models.SAMSVAEBetaBernoulliMeanFieldBernoulliNormalGuide, {}),
        (models.SAMSVAEBetaBernoulliMeanFieldBetaBernoulliNormalGuide, {}),
        (
            models.SAMSVAEBetaBernoulliCorrelatedBernoulliNormalGuide,
            dict(embedding_encoder_n_layers=1, embedding_encoder_n_hidden=4),
        ),
    ],
)
def test_beta_bernoulli_guide_keeps_conditioned_perturbation_draws(
    guide_class, extra_kwargs
):
    guide = guide_class(
        n_latent=2,
        n_treatments=3,
        n_phenos=1,
        basal_encoder_n_layers=1,
        basal_encoder_n_hidden=4,
        basal_encoder_input_normalization=None,
        x_normalization_stats=None,
        **extra_kwargs,
    )
    fixed = dict(
        mask=torch.zeros(5, 3, 2),
        mask_probs=torch.full((5, 3, 2), 0.3),
        E=torch.full((5, 3, 2), 10.0),
    )
    dists, samples = guide(
        X=torch.ones(3, 1), D=torch.eye(3), condition_values=fixed, n_particles=5
    )
    for key, value in fixed.items():
        torch.testing.assert_close(samples[key], value)
    torch.testing.assert_close(dists["q_mask"].probs, fixed["mask_probs"])
