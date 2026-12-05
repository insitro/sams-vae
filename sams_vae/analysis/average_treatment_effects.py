from typing import Any, Dict, List, Literal, Optional

import anndata
import numpy as np
import pandas as pd
import scipy as sp
import torch
from tqdm.auto import tqdm


def _mean_expression(adata: anndata.AnnData, label_col: str, label: Any, method: str):
    X = adata[adata.obs[label_col] == label].X
    if sp.sparse.issparse(X):
        X = X.toarray()
    if method == "perturbseq":
        library_sizes = X.sum(axis=1, keepdims=True)
        nonzero = library_sizes[:, 0] > 0
        if not nonzero.any():
            raise ValueError(f"No nonzero libraries for intervention {label!r}")
        X = np.log2(1e4 * X[nonzero] / library_sizes[nonzero] + 1)
    return X.mean(axis=0)


def estimate_data_average_treatment_effects(
    adata: anndata.AnnData,
    label_col: str,
    control_label: Any,
    method: Literal["mean", "perturbseq"],
    compute_fdr: bool = False,
) -> anndata.AnnData:
    """

    Parameters
    ----------
    adata: AnnData containing observations and annotated perturbations. Observations
            should be in X
    label_col: column in adata obs dataframe with labels of unique perturbations to
            compute average treatment effects
    control_label: value in label_col to compute effects relative to
    method: "mean" is standard average effect, "perturbseq" is effect after
            normalizing positive-size libraries and applying log
    compute_fdr: whether to compute false discovery rate


    Returns
    -------
    AnnData with average treatment effects in X, obs index with perturbation annotations,
    and control perturbation in uns
    """
    if compute_fdr:
        raise NotImplementedError

    valid_methods = ["mean", "perturbseq"]
    assert method in valid_methods, f"Method must be one of {valid_methods}"

    perturbations = adata.obs[label_col].unique()
    assert control_label in perturbations
    alt_labels = [x for x in perturbations if x != control_label]

    X_control_mean = _mean_expression(adata, label_col, control_label, method)
    average_effects = np.empty(
        (len(alt_labels), adata.n_vars), dtype=X_control_mean.dtype
    )
    for i, alt_label in enumerate(tqdm(alt_labels)):
        average_effects[i] = (
            _mean_expression(adata, label_col, alt_label, method) - X_control_mean
        )
    results = anndata.AnnData(
        obs=pd.DataFrame(index=alt_labels),
        X=average_effects,
        var=adata.var.copy(),
        uns=dict(control=control_label),
    )
    return results


def _condition_values_for_batch(condition_values, n_particles, start, count):
    batch_values = {}
    for key, value in condition_values.items():
        if key == "library_size":
            if value.ndim == 1 and value.shape[0] == n_particles and n_particles > 1:
                value = value.unsqueeze(-1)
        elif value.ndim == 2:
            # Shared latent values have no particle dimension.
            value = value.unsqueeze(0)

        if value.ndim > 0 and value.shape[0] == n_particles:
            value = value[start : start + count]
        elif value.ndim == 3 and value.shape[0] == 1:
            value = value.expand(count, -1, -1)
        batch_values[key] = value
    return batch_values


def _sum_and_count_samples(samples: torch.Tensor, method: str):
    X = samples.squeeze(1)
    if method == "perturbseq":
        library_sizes = X.sum(dim=1, keepdim=True)
        nonzero = library_sizes > 0
        safe_sizes = torch.where(nonzero, library_sizes, 1)
        normalized = torch.log2(1e4 * torch.where(nonzero, X, 0) / safe_sizes + 1)
        return normalized.sum(dim=0), nonzero.sum()
    return X.sum(dim=0), len(X)


@torch.no_grad()
def estimate_model_average_treatment_effect(
    model: torch.nn.Module,
    guide: torch.nn.Module,
    dosages_alt: torch.Tensor,
    dosages_control: torch.Tensor,
    n_particles: int,
    method: Literal["mean", "perturbseq"],
    condition_values: Optional[Dict[str, torch.Tensor]] = None,
    batch_size: int = 500,
    dosage_independent_variables: Optional[List[str]] = None,
    seed: int = 0,
):
    torch.manual_seed(seed)

    valid_methods = ["mean", "perturbseq"]
    assert method in valid_methods, f"Method must be one of {valid_methods}"

    if n_particles <= 0 or batch_size <= 0:
        raise ValueError("n_particles and batch_size must be positive")

    # get device with model parameters (assumes model on a single device)
    device = next(model.parameters()).device
    condition_values = {
        key: value.to(device) for key, value in (condition_values or {}).items()
    }

    # Get the phenotype dimension from a single particle.
    curr_condition_values = _condition_values_for_batch(
        condition_values, n_particles, start=0, count=1
    )
    _, model_samples = model(
        D=dosages_control, condition_values=curr_condition_values, n_particles=1
    )
    n_phenos = model_samples["x"].shape[-1]

    # compute estimated average value of features under control and alternate
    # conditions
    # performs scaling and log transform if method == "perturbseq"

    X_control_sum = torch.zeros((1, n_phenos), device=device)
    X_alt_sums = torch.zeros((dosages_alt.shape[0], n_phenos), device=device)
    control_count = torch.zeros((), dtype=torch.long, device=device)
    alt_counts = torch.zeros(dosages_alt.shape[0], dtype=torch.long, device=device)

    for i in range(0, n_particles, batch_size):
        # compute with up to batch_size particles at once
        curr_num_particles = min(batch_size, n_particles - i)

        curr_condition_values = _condition_values_for_batch(
            condition_values, n_particles, start=i, count=curr_num_particles
        )

        # sample parameters from guide
        guide_dists, guide_samples = guide(
            n_particles=curr_num_particles, condition_values=curr_condition_values
        )

        for k, v in guide_samples.items():
            curr_condition_values[k] = v

        # sample under control perturbation using model
        _, model_samples = model(
            D=dosages_control,
            condition_values=curr_condition_values,
            n_particles=curr_num_particles,
        )

        # hold latent variables that do not depend on treatment constant
        if dosage_independent_variables is not None:
            for k in dosage_independent_variables:
                curr_condition_values[k] = model_samples[k]

        sample_sum, sample_count = _sum_and_count_samples(model_samples["x"], method)
        X_control_sum[0] += sample_sum
        control_count += sample_count

        for t_idx in tqdm(range(dosages_alt.shape[0])):
            D_curr = dosages_alt[t_idx : t_idx + 1]

            # sample under alternate perturbation using model
            _, model_samples = model(
                D=D_curr,
                condition_values=curr_condition_values,
                n_particles=curr_num_particles,
            )

            sample_sum, sample_count = _sum_and_count_samples(model_samples["x"], method)
            X_alt_sums[t_idx] += sample_sum
            alt_counts[t_idx] += sample_count

    # compute estimated average treatment effect from
    # estimated average means under each condition
    if control_count == 0:
        raise ValueError("No nonzero libraries generated for the control intervention")
    empty_alt = torch.nonzero(alt_counts == 0).flatten().tolist()
    if empty_alt:
        raise ValueError(
            f"No nonzero libraries generated for alternate dosage rows {empty_alt}"
        )
    X_control_mean = X_control_sum / control_count
    X_alt_means = X_alt_sums / alt_counts[:, None]
    average_effects = (X_alt_means - X_control_mean).detach().cpu().numpy()

    return average_effects
