"""SmallRegNet: prior-guided GRN adaptation for small transcriptomic cohorts."""

from .adaptation import anchored_l2, select_genes, solve_anchored_weights
from .metrics import delta_correlation, edge_ranking_summary, normalized_ap, prediction_nmse
from .model import DEFAULT_STRENGTH_GRID, SmallRegNet, adapt_network
from .network_inputs import load_pyhlicorn_prior
from .node_universe import project_nodes, reference_nodes
from .reference_models import (
    DEFAULT_ENCODER_MODE,
    DEFAULT_LEARNING_RATE,
    DEFAULT_OBSERVATION_STD,
    DEFAULT_PRIOR_STD,
    DEFAULT_SEED,
    DEFAULT_TRAINING_STEPS,
    DEFAULT_WARMUP_STEPS,
    ReferenceAE,
    ReferenceVAE,
    adapt_with_reference_scores,
    fit_reference,
    full_predictive_gene_scores,
    gene_residual_scores,
    linear_warmup_beta_schedule,
    raw_residual_scores,
)
from .validation import hidden_gene_indices, patient_folds

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DEFAULT_ENCODER_MODE",
    "DEFAULT_LEARNING_RATE",
    "DEFAULT_OBSERVATION_STD",
    "DEFAULT_PRIOR_STD",
    "DEFAULT_SEED",
    "DEFAULT_STRENGTH_GRID",
    "DEFAULT_TRAINING_STEPS",
    "DEFAULT_WARMUP_STEPS",
    "ReferenceAE",
    "ReferenceVAE",
    "SmallRegNet",
    "adapt_network",
    "adapt_with_reference_scores",
    "anchored_l2",
    "delta_correlation",
    "edge_ranking_summary",
    "fit_reference",
    "full_predictive_gene_scores",
    "gene_residual_scores",
    "hidden_gene_indices",
    "linear_warmup_beta_schedule",
    "load_pyhlicorn_prior",
    "normalized_ap",
    "patient_folds",
    "prediction_nmse",
    "project_nodes",
    "raw_residual_scores",
    "reference_nodes",
    "select_genes",
    "solve_anchored_weights",
]
