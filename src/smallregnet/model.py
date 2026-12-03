"""High-level estimator API matching the SmallRegNet manuscript."""
import gzip
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from .adaptation import select_genes, solve_anchored_weights
from .metrics import edge_ranking_summary, normalized_ap
from .network_inputs import load_pyhlicorn_prior
from .reference_models import (
    DEFAULT_ENCODER_MODE,
    DEFAULT_LEARNING_RATE,
    DEFAULT_OBSERVATION_STD,
    DEFAULT_PRIOR_STD,
    DEFAULT_SEED,
    DEFAULT_TRAINING_STEPS,
    DEFAULT_WARMUP_STEPS,
    ReferenceVAE,
    fit_reference as _fit_reference_model,
    full_predictive_gene_scores,
    linear_warmup_beta_schedule,
    raw_residual_scores,
)
from .validation import hidden_gene_indices, patient_folds

DEFAULT_STRENGTH_GRID = (1e-4, 1e-3, 1e-2, 0.03, 0.1, 0.3, 1.0, 10.0, 100.0)
VALID_SCORING = ('vae', 'raw', 'reference_residual', 'uniform')


def _is_pyhlicorn_source(obj):
    return isinstance(obj, (str, Path, dict)) or hasattr(obj, 'asdict')


def _coerce_prior(prior_weights, *, targets=None, regulators=None):
    if _is_pyhlicorn_source(prior_weights):
        df = load_pyhlicorn_prior(prior_weights, targets=targets, regulators=regulators)
        return (
            df.to_numpy(dtype=float),
            df.index.tolist(),
            df.columns.tolist(),
        )
    if isinstance(prior_weights, pd.DataFrame):
        return (
            prior_weights.to_numpy(dtype=float),
            prior_weights.index.tolist(),
            prior_weights.columns.tolist(),
        )
    arr = np.asarray(prior_weights, dtype=float)
    return arr, None, None


def _coerce_matrix(data, expected_columns=None, name='matrix'):
    if isinstance(data, pd.DataFrame):
        if expected_columns is not None and list(data.columns) != list(expected_columns):
            if (
                not data.columns.duplicated().any()
                and len(data.columns) == len(expected_columns)
                and set(expected_columns) == set(data.columns)
            ):
                data = data.loc[:, expected_columns]
            else:
                raise ValueError(f'{name} columns do not match expected IDs')
        return data.to_numpy(dtype=float), data.index.tolist(), data.columns.tolist()
    arr = np.asarray(data, dtype=float)
    return arr, None, None


class SmallRegNet:
    """Prior-guided GRN adaptation estimator matching the manuscript formulation.

    Combines a reference-trained conditional VAE (providing variance-scaled
    gene-level discrepancy scores) with a prior-anchored, intercept-equipped
    patient-space quadratic solver, as well as the manuscript ablations
    including the VAE-free uniform-anchor variant, raw-residual scoring,
    gated-residual control, and no-intercept formulation.
    """

    def __init__(
        self,
        *,
        scoring='vae',
        intercept=True,
        gated=False,
        prior_std=DEFAULT_PRIOR_STD,
        initial_observation_std=DEFAULT_OBSERVATION_STD,
        encoder_mode=DEFAULT_ENCODER_MODE,
        reference_steps=DEFAULT_TRAINING_STEPS,
        reference_lr=DEFAULT_LEARNING_RATE,
        warmup_steps=DEFAULT_WARMUP_STEPS,
        vae_estimator='analytic',
        noise_optimizer='profiled_mle',
        reference_seed=DEFAULT_SEED,
        reference_dtype=torch.float32,
        strength_grid=DEFAULT_STRENGTH_GRID,
        adaptive_gamma=0.5,
        epsilon=1e-8,
        support_tolerance=1e-6,
        allow_new_edges=True,
        z_threshold=0.5,
        cv_folds=3,
        hidden_fraction=0.2,
        cv_seed=DEFAULT_SEED,
    ):
        if scoring not in VALID_SCORING:
            raise ValueError(f'scoring must be one of {VALID_SCORING}')
        if not isinstance(intercept, (bool, np.bool_)):
            raise ValueError('intercept must be a boolean')
        if not isinstance(gated, (bool, np.bool_)):
            raise ValueError('gated must be a boolean')
        if gated and scoring == 'uniform':
            raise ValueError('gated=True cannot be combined with uniform scoring')
        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError('epsilon must be finite and positive')
        if not math.isfinite(adaptive_gamma) or adaptive_gamma < 0:
            raise ValueError('adaptive_gamma must be finite and nonnegative')
        if not math.isfinite(support_tolerance) or support_tolerance < 0:
            raise ValueError('support_tolerance must be finite and nonnegative')
        if not math.isfinite(z_threshold):
            raise ValueError('z_threshold must be finite')
        grid = tuple(float(v) for v in strength_grid)
        if not grid or any((not math.isfinite(v) or v <= 0) for v in grid):
            raise ValueError('strength_grid must contain positive finite values')

        self.scoring = scoring
        self.intercept = bool(intercept)
        self.gated = bool(gated)
        self.prior_std = float(prior_std)
        self.initial_observation_std = float(initial_observation_std)
        self.encoder_mode = encoder_mode
        self.reference_steps = int(reference_steps)
        self.reference_lr = float(reference_lr)
        self.warmup_steps = int(warmup_steps)
        self.vae_estimator = vae_estimator
        self.noise_optimizer = noise_optimizer
        self.reference_seed = int(reference_seed)
        self.reference_dtype = reference_dtype
        self.strength_grid = grid
        self.adaptive_gamma = float(adaptive_gamma)
        self.epsilon = float(epsilon)
        self.support_tolerance = float(support_tolerance)
        self.allow_new_edges = bool(allow_new_edges)
        self.z_threshold = float(z_threshold)
        self.cv_folds = int(cv_folds)
        self.hidden_fraction = float(hidden_fraction)
        self.cv_seed = int(cv_seed)

        self.reference_model_ = None
        self.reference_history_ = None
        self.prior_weights_ = None
        self.target_ids_ = None
        self.regulator_ids_ = None
        self.weights_ = None
        self.delta_ = None
        self.intercept_ = None
        self.discrepancy_scores_ = None
        self.regularization_strengths_ = None
        self.selected_targets_ = None
        self.selected_strength_ = None
        self.cv_validation_mse_ = None
        self.adaptation_r2_ = None
        self.adaptation_rmse_ = None

    @classmethod
    def from_reference_model(
        cls,
        reference_model,
        *,
        prior_weights=None,
        target_ids=None,
        regulator_ids=None,
        **kwargs,
    ):
        """Wrap an already-trained, frozen ReferenceVAE checkpoint."""
        if not isinstance(reference_model, ReferenceVAE):
            raise TypeError('reference_model must be a ReferenceVAE instance')
        instance = cls(**kwargs)
        reference_model.eval()
        instance.reference_model_ = reference_model
        if prior_weights is None:
            instance.prior_weights_ = reference_model.reference_prior.detach().cpu().numpy().astype(float)
            instance.target_ids_ = list(target_ids) if target_ids is not None else None
            instance.regulator_ids_ = list(regulator_ids) if regulator_ids is not None else None
        else:
            w0, t_ids, r_ids = _coerce_prior(prior_weights)
            if w0.shape != tuple(reference_model.reference_prior.shape):
                raise ValueError('prior_weights shape does not match reference_model')
            instance.prior_weights_ = w0
            instance.target_ids_ = t_ids if t_ids is not None else (list(target_ids) if target_ids is not None else None)
            instance.regulator_ids_ = r_ids if r_ids is not None else (list(regulator_ids) if regulator_ids is not None else None)
        return instance

    def fit_reference(
        self,
        prior_weights,
        regulators=None,
        targets=None,
        *,
        beta_schedule=None,
        progress=None,
    ):
        """Train the reference-population conditional VAE on reference cohort data."""
        inferred_t = list(targets.columns) if isinstance(targets, pd.DataFrame) else None
        inferred_r = list(regulators.columns) if isinstance(regulators, pd.DataFrame) else None
        w0, t_ids, r_ids = _coerce_prior(prior_weights, targets=inferred_t, regulators=inferred_r)
        if w0.ndim != 2 or not w0.size or not np.isfinite(w0).all():
            raise ValueError('Finite nonempty target x TF prior_weights matrix required')
        self.prior_weights_ = w0.copy()
        self.target_ids_ = t_ids
        self.regulator_ids_ = r_ids

        if self.scoring in ('uniform', 'reference_residual'):
            self.reference_model_ = None
            self.reference_history_ = None
            return self

        if regulators is None or targets is None:
            raise ValueError('regulators and targets from the reference cohort are required to train the CVAE')

        r_arr, _, r_cols = _coerce_matrix(regulators, self.regulator_ids_, name='regulators')
        x_arr, _, t_cols = _coerce_matrix(targets, self.target_ids_, name='targets')
        if self.regulator_ids_ is None and r_cols is not None:
            self.regulator_ids_ = r_cols
        if self.target_ids_ is None and t_cols is not None:
            self.target_ids_ = t_cols

        if w0.shape != (x_arr.shape[1], r_arr.shape[1]):
            raise ValueError('prior_weights must have shape (n_targets, n_regulators)')

        dtype = self.reference_dtype
        model = ReferenceVAE(
            torch.tensor(w0, dtype=dtype),
            prior_std=self.prior_std,
            observation_std=self.initial_observation_std,
            encoder_mode=self.encoder_mode,
            support_tolerance=self.support_tolerance,
        )
        r_tensor = torch.tensor(r_arr, dtype=dtype)
        x_tensor = torch.tensor(x_arr, dtype=dtype)
        schedule = (
            linear_warmup_beta_schedule(self.reference_steps, self.warmup_steps)
            if beta_schedule is None
            else beta_schedule
        )
        self.reference_history_ = _fit_reference_model(
            model,
            x_tensor,
            r_tensor,
            steps=self.reference_steps,
            learning_rate=self.reference_lr,
            seed=self.reference_seed,
            beta_schedule=schedule,
            progress=progress,
            vae_estimator=self.vae_estimator,
            noise_optimizer=self.noise_optimizer,
        )
        model.eval()
        self.reference_model_ = model
        return self

    def _compute_scores_and_denominator(self, r_arr, x_arr, prior):
        if self.scoring == 'uniform':
            return None, np.ones(x_arr.shape[1], dtype=float)
        if self.scoring == 'reference_residual':
            scores = np.square(x_arr - r_arr @ prior.T).mean(axis=0)
            return scores, np.log1p(scores) + self.epsilon
        if self.reference_model_ is None:
            raise RuntimeError(
                "ReferenceVAE model is not fitted. Call fit_reference(...) or from_reference_model(...) first, "
                "or select scoring='uniform' / scoring='reference_residual'."
            )
        ref_prior = self.reference_model_.reference_prior
        rt = torch.as_tensor(r_arr, dtype=ref_prior.dtype, device=ref_prior.device)
        xt = torch.as_tensor(x_arr, dtype=ref_prior.dtype, device=ref_prior.device)
        if self.scoring == 'vae':
            scores = full_predictive_gene_scores(self.reference_model_, rt, xt).cpu().numpy()
        else:
            scores = raw_residual_scores(self.reference_model_, rt, xt).cpu().numpy()
        return scores, np.log1p(scores) + self.epsilon

    def _selection_mask(self, scores, n_targets):
        if not self.gated:
            return np.ones(n_targets, dtype=bool)
        return select_genes(scores, z_threshold=self.z_threshold)

    def discrepancy_scores(self, regulators, targets, *, prior_weights=None):
        """Compute gene-level discrepancy scores S_i for an adaptation cohort."""
        prior = self.prior_weights_ if prior_weights is None else _coerce_prior(prior_weights)[0]
        if prior is None and self.reference_model_ is not None:
            prior = self.reference_model_.reference_prior.detach().cpu().numpy().astype(float)
        if prior is None and self.scoring == 'reference_residual':
            raise ValueError('prior_weights required for reference_residual scoring')
        r_arr, _, _ = _coerce_matrix(regulators, self.regulator_ids_, name='regulators')
        x_arr, _, _ = _coerce_matrix(targets, self.target_ids_, name='targets')
        scores, _ = self._compute_scores_and_denominator(r_arr, x_arr, prior)
        return scores

    def fit_adaptation(
        self,
        regulators,
        targets,
        *,
        prior_weights=None,
        strength=None,
        sample_ids=None,
        sex=None,
        folds=None,
        hidden_indices=None,
    ):
        """Adapt regulatory weights (and intercepts) to a small target cohort."""
        if prior_weights is not None:
            inferred_t = self.target_ids_ or (list(targets.columns) if isinstance(targets, pd.DataFrame) else None)
            inferred_r = self.regulator_ids_ or (list(regulators.columns) if isinstance(regulators, pd.DataFrame) else None)
            w0, t_ids, r_ids = _coerce_prior(prior_weights, targets=inferred_t, regulators=inferred_r)
            if self.reference_model_ is not None and w0.shape != tuple(self.reference_model_.reference_prior.shape):
                raise ValueError('prior_weights shape does not match fitted reference_model')
            self.prior_weights_ = w0.copy()
            if t_ids is not None:
                self.target_ids_ = t_ids
            if r_ids is not None:
                self.regulator_ids_ = r_ids
        elif self.prior_weights_ is None:
            raise ValueError('prior_weights must be supplied here or via fit_reference/from_reference_model')

        prior = self.prior_weights_
        r_arr, r_rows, r_cols = _coerce_matrix(regulators, self.regulator_ids_, name='regulators')
        x_arr, x_rows, t_cols = _coerce_matrix(targets, self.target_ids_, name='targets')
        if self.regulator_ids_ is None and r_cols is not None:
            self.regulator_ids_ = r_cols
        if self.target_ids_ is None and t_cols is not None:
            self.target_ids_ = t_cols
        if r_arr.shape[0] != x_arr.shape[0]:
            raise ValueError('regulators and targets must contain the same number of samples')
        if prior.shape != (x_arr.shape[1], r_arr.shape[1]):
            raise ValueError('prior_weights must have shape (n_targets, n_regulators)')

        n_samples, n_targets = x_arr.shape
        if strength is not None:
            if not math.isfinite(strength) or strength <= 0:
                raise ValueError('Explicit strength must be positive and finite')
            selected_strength = float(strength)
            cv_mse = None
        elif len(self.strength_grid) == 1:
            selected_strength = self.strength_grid[0]
            cv_mse = None
        else:
            if folds is None:
                if sample_ids is not None:
                    ids = np.asarray(sample_ids)
                elif r_rows is not None:
                    ids = np.asarray(r_rows)
                elif x_rows is not None:
                    ids = np.asarray(x_rows)
                else:
                    ids = np.array([f'sample_{i:06d}' for i in range(n_samples)])
                sex_labels = np.zeros(n_samples, dtype=int) if sex is None else np.asarray(sex)
                folds_used = patient_folds(ids, sex_labels, folds=self.cv_folds, seed=self.cv_seed)
            else:
                folds_used = list(folds)

            if hidden_indices is None:
                t_labels = (
                    np.asarray(self.target_ids_)
                    if self.target_ids_ is not None
                    else np.array([f'target_{i:06d}' for i in range(n_targets)])
                )
                hidden = hidden_gene_indices(t_labels, fraction=self.hidden_fraction, seed=self.cv_seed)
            else:
                hidden = np.asarray(hidden_indices, dtype=int)

            losses = np.zeros(len(self.strength_grid), dtype=float)
            total_val_samples = 0
            for tr, va in folds_used:
                tr_arr, va_arr = np.asarray(tr, dtype=int), np.asarray(va, dtype=int)
                total_val_samples += len(va_arr)
                scores_tr, denom_tr = self._compute_scores_and_denominator(r_arr[tr_arr], x_arr[tr_arr], prior)
                selected_tr = self._selection_mask(scores_tr, n_targets)
                mu_base_tr = 1.0 / denom_tr[hidden]
                for i, scale in enumerate(self.strength_grid):
                    w_tr, b_tr = solve_anchored_weights(
                        r_arr[tr_arr],
                        x_arr[tr_arr][:, hidden],
                        prior[hidden],
                        scale * mu_base_tr,
                        selected=selected_tr[hidden],
                        intercept=self.intercept,
                        adaptive_gamma=self.adaptive_gamma,
                        epsilon=self.epsilon,
                        support_tolerance=self.support_tolerance,
                        allow_new_edges=self.allow_new_edges,
                        target_count=n_targets,
                    )
                    pred = r_arr[va_arr] @ w_tr.T + b_tr
                    losses[i] += np.square(pred - x_arr[va_arr][:, hidden]).sum()

            cv_mse = (losses / (total_val_samples * len(hidden))).tolist()
            selected_strength = self.strength_grid[int(np.argmin(losses))]

        scores, denom = self._compute_scores_and_denominator(r_arr, x_arr, prior)
        selected = self._selection_mask(scores, n_targets)
        mu = selected_strength / denom
        weights, bias = solve_anchored_weights(
            r_arr,
            x_arr,
            prior,
            mu,
            selected=selected,
            intercept=self.intercept,
            adaptive_gamma=self.adaptive_gamma,
            epsilon=self.epsilon,
            support_tolerance=self.support_tolerance,
            allow_new_edges=self.allow_new_edges,
            target_count=n_targets,
        )
        pred_adapt = r_arr @ weights.T + bias
        mse_gene = np.mean(np.square(x_arr - pred_adapt), axis=0)
        rmse_gene = np.sqrt(mse_gene)
        tss_gene = np.mean(np.square(x_arr - x_arr.mean(axis=0)), axis=0)
        ratio = np.divide(mse_gene, tss_gene, out=np.ones_like(mse_gene), where=tss_gene > 0.0)
        r2_gene = 1.0 - ratio

        self.weights_ = weights
        self.delta_ = weights - prior
        self.intercept_ = bias
        self.discrepancy_scores_ = scores
        self.regularization_strengths_ = mu
        self.selected_targets_ = selected
        self.selected_strength_ = selected_strength
        self.cv_validation_mse_ = cv_mse
        self.adaptation_r2_ = r2_gene
        self.adaptation_rmse_ = rmse_gene
        return self

    def fit(
        self,
        prior_weights,
        regulators_ref,
        targets_ref,
        regulators_adapt,
        targets_adapt,
        *,
        strength=None,
        sample_ids=None,
        sex=None,
        beta_schedule=None,
        progress=None,
    ):
        """End-to-end fit: train reference CVAE (if applicable) and adapt to target cohort."""
        if _is_pyhlicorn_source(prior_weights) and regulators_ref is None and targets_ref is None:
            t_hint = list(targets_adapt.columns) if isinstance(targets_adapt, pd.DataFrame) else None
            r_hint = list(regulators_adapt.columns) if isinstance(regulators_adapt, pd.DataFrame) else None
            prior_weights = load_pyhlicorn_prior(prior_weights, targets=t_hint, regulators=r_hint)
        self.fit_reference(
            prior_weights,
            regulators_ref,
            targets_ref,
            beta_schedule=beta_schedule,
            progress=progress,
        )
        return self.fit_adaptation(
            regulators_adapt,
            targets_adapt,
            prior_weights=None,
            strength=strength,
            sample_ids=sample_ids,
            sex=sex,
        )

    def predict(self, regulators):
        """Predict target expression from TF expression: alpha + R @ W_hat^T."""
        if self.weights_ is None or self.intercept_ is None:
            raise RuntimeError('SmallRegNet must be fitted before calling predict')
        r_arr, row_ids, _ = _coerce_matrix(regulators, self.regulator_ids_, name='regulators')
        pred = r_arr @ self.weights_.T + self.intercept_
        if isinstance(regulators, pd.DataFrame) and self.target_ids_ is not None:
            return pd.DataFrame(pred, index=row_ids, columns=self.target_ids_)
        return pred

    def thresholded_weights(self, cutoff=1e-4):
        """Return adapted weights with entries of |W_hat_ij| <= cutoff set to zero."""
        if self.weights_ is None:
            raise RuntimeError('SmallRegNet must be fitted first')
        if not math.isfinite(cutoff) or cutoff < 0:
            raise ValueError('Nonnegative finite cutoff required')
        thresholded = np.where(np.abs(self.weights_) > cutoff, self.weights_, 0.0)
        if self.target_ids_ is not None and self.regulator_ids_ is not None:
            return pd.DataFrame(thresholded, index=self.target_ids_, columns=self.regulator_ids_)
        return thresholded

    def evaluate_ranking(self, silver_weights, *, cutoff=None):
        """Evaluate adapted network ranking against a silver-standard GRN."""
        if self.weights_ is None or self.prior_weights_ is None:
            raise RuntimeError('SmallRegNet must be fitted before evaluation')
        if isinstance(silver_weights, pd.DataFrame):
            if self.target_ids_ is not None and self.regulator_ids_ is not None:
                silver_arr = silver_weights.loc[self.target_ids_, self.regulator_ids_].to_numpy(dtype=float)
            else:
                silver_arr = silver_weights.to_numpy(dtype=float)
        else:
            silver_arr = np.asarray(silver_weights, dtype=float)
        labels = (np.abs(silver_arr) > self.support_tolerance).ravel()
        k = int((np.abs(self.prior_weights_) > self.support_tolerance).sum())
        scores = self.weights_ if cutoff is None else np.where(np.abs(self.weights_) > cutoff, self.weights_, 0.0)
        summary = edge_ranking_summary(scores, labels, k)
        norm = normalized_ap(scores, silver_arr, support_tolerance=self.support_tolerance)
        summary['nAP'] = norm['ap_norm']
        return summary

    def weights_df(self):
        """Return adapted network weights as a DataFrame when gene/TF IDs are available."""
        if self.weights_ is None:
            raise RuntimeError('SmallRegNet must be fitted first')
        return pd.DataFrame(self.weights_, index=self.target_ids_, columns=self.regulator_ids_)

    def delta_df(self):
        """Return weight changes (W_hat - W0) as a DataFrame."""
        if self.delta_ is None:
            raise RuntimeError('SmallRegNet must be fitted first')
        return pd.DataFrame(self.delta_, index=self.target_ids_, columns=self.regulator_ids_)

    def intercept_series(self):
        """Return fitted per-gene expression offsets as a Series."""
        if self.intercept_ is None:
            raise RuntimeError('SmallRegNet must be fitted first')
        return pd.Series(self.intercept_, index=self.target_ids_, name='intercept')

    def discrepancy_series(self):
        """Return gene-level discrepancy scores as a Series (None for uniform scoring)."""
        if self.discrepancy_scores_ is None:
            return None
        return pd.Series(self.discrepancy_scores_, index=self.target_ids_, name='discrepancy_score')

    def _resolved_ids(self):
        if self.weights_ is None:
            raise RuntimeError('SmallRegNet must be fitted first')
        t_ids = (
            list(self.target_ids_)
            if self.target_ids_ is not None
            else [f'target_{i}' for i in range(self.weights_.shape[0])]
        )
        r_ids = (
            list(self.regulator_ids_)
            if self.regulator_ids_ is not None
            else [f'tf_{j}' for j in range(self.weights_.shape[1])]
        )
        return t_ids, r_ids

    def top_edge_changes(self, n=20):
        """Return a tidy table of the n largest regulatory weight changes |delta_ij|."""
        if self.delta_ is None:
            raise RuntimeError('SmallRegNet must be fitted first')
        if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
            raise ValueError('Positive integer n required')
        t_ids, r_ids = self._resolved_ids()
        flat_abs = np.abs(self.delta_).ravel()
        count = min(n, flat_abs.size)
        order = np.argpartition(flat_abs, flat_abs.size - count)[-count:]
        order = order[np.argsort(flat_abs[order])[::-1]]
        rows = []
        n_tf = self.delta_.shape[1]
        for flat_idx in order:
            ti, rj = divmod(int(flat_idx), n_tf)
            rows.append({
                'target': t_ids[ti],
                'regulator': r_ids[rj],
                'prior_weight': float(self.prior_weights_[ti, rj]),
                'adapted_weight': float(self.weights_[ti, rj]),
                'delta': float(self.delta_[ti, rj]),
                'abs_delta': float(abs(self.delta_[ti, rj])),
            })
        return pd.DataFrame(rows)

    def gene_summary(self, *, cutoff=None):
        """Return per-target adaptation diagnostics (intercepts, discrepancies, strengths, R2/RMSE)."""
        t_ids, _ = self._resolved_ids()
        eff_cutoff = self.support_tolerance if cutoff is None else float(cutoff)
        if not math.isfinite(eff_cutoff) or eff_cutoff < 0:
            raise ValueError('Nonnegative finite cutoff required')
        n_regs = (np.abs(self.weights_) > eff_cutoff).sum(axis=1)
        data = {
            'gene_id': t_ids,
            'intercept': self.intercept_.astype(float),
            'discrepancy_score': (
                self.discrepancy_scores_.astype(float)
                if self.discrepancy_scores_ is not None
                else np.full(len(t_ids), np.nan)
            ),
            'selected': self.selected_targets_.astype(bool),
            'regularization_strength': self.regularization_strengths_.astype(float),
            'n_regulators': n_regs.astype(int),
            'r2': self.adaptation_r2_.astype(float),
            'rmse': self.adaptation_rmse_.astype(float),
        }
        return pd.DataFrame(data)

    def to_edge_list(self, cutoff=None, *, include_zeros=False):
        """Export adapted TF->target edges as a tidy DataFrame.

        By default retains edges with ``|weight| > support_tolerance`` (``1e-6``).
        Pass ``cutoff=0.0`` or ``include_zeros=True`` to alter filtering.
        """
        t_ids, r_ids = self._resolved_ids()
        if include_zeros:
            eff_cutoff = -1.0 if cutoff is None else float(cutoff)
        else:
            eff_cutoff = self.support_tolerance if cutoff is None else float(cutoff)
            if not math.isfinite(eff_cutoff) or eff_cutoff < 0:
                raise ValueError('Nonnegative finite cutoff required')

        if eff_cutoff < 0:
            ti_idx, rj_idx = np.indices(self.weights_.shape)
            ti_idx = ti_idx.ravel()
            rj_idx = rj_idx.ravel()
        else:
            ti_idx, rj_idx = np.nonzero(np.abs(self.weights_) > eff_cutoff)

        weights_flat = self.weights_[ti_idx, rj_idx].astype(float)
        prior_flat = self.prior_weights_[ti_idx, rj_idx].astype(float)
        delta_flat = self.delta_[ti_idx, rj_idx].astype(float)
        order = np.argsort(np.abs(weights_flat))[::-1]
        ti_idx = ti_idx[order]
        rj_idx = rj_idx[order]
        weights_flat = weights_flat[order]
        prior_flat = prior_flat[order]
        delta_flat = delta_flat[order]

        directions = np.where(
            weights_flat > 0.0,
            'activator',
            np.where(weights_flat < 0.0, 'repressor', 'zero'),
        )
        return pd.DataFrame({
            'regulator': [r_ids[j] for j in rj_idx],
            'target': [t_ids[i] for i in ti_idx],
            'weight': weights_flat,
            'prior_weight': prior_flat,
            'delta': delta_flat,
            'direction': directions,
        })

    def to_pyhlicorn_dict(self, *, cutoff=None):
        """Serialize the adapted GRN into PyHLicorn's native network JSON schema.

        Positive adapted weights populate ``coact`` / ``Coef_Acts`` and negative adapted
        weights populate ``corep`` / ``Coef_Reps`` alongside per-target ``R2``, ``RMSE``,
        ``adjlist`` (``bygene`` and ``bytf``), ``metadata``, and ``inferenceParameters``.
        """
        t_ids, r_ids = self._resolved_ids()
        eff_cutoff = self.support_tolerance if cutoff is None else float(cutoff)
        if not math.isfinite(eff_cutoff) or eff_cutoff < 0:
            raise ValueError('Nonnegative finite cutoff required')

        grn_rows = []
        bygene = {}
        bytf = {}
        total_interactions = 0

        for ti, target in enumerate(t_ids):
            row_w = self.weights_[ti]
            active_cols = np.flatnonzero(np.abs(row_w) > eff_cutoff)
            if not active_cols.size:
                continue
            coact, corep, coef_acts, coef_reps = [], [], [], []
            for rj in active_cols:
                val = float(row_w[rj])
                tf = r_ids[rj]
                if val > 0.0:
                    coact.append(tf)
                    coef_acts.append(val)
                elif val < 0.0:
                    corep.append(tf)
                    coef_reps.append(val)
                entry = bytf.setdefault(tf, {'act': [], 'rep': []})
                entry['act' if val > 0.0 else 'rep'].append(target)
            bygene[target] = {'act': list(coact), 'rep': list(corep)}
            total_interactions += len(coact) + len(corep)
            grn_rows.append({
                'Target': target,
                'coact': coact,
                'corep': corep,
                'Coef_Acts': coef_acts,
                'Coef_Reps': coef_reps,
                'Coef_coActs': None,
                'Coef_coReps': None,
                'R2': float(self.adaptation_r2_[ti]),
                'RMSE': float(self.adaptation_rmse_[ti]),
            })

        return {
            'metadata': {
                'gene_list': len(t_ids),
                'tf_list': len(r_ids),
                'transcription_factors': len(bytf),
                'target_genes': len(bygene),
                'interactions': int(total_interactions),
                'source_framework': 'SmallRegNet',
                'cutoff': eff_cutoff,
            },
            'GRN': grn_rows,
            'GRN_columns': [
                'Target',
                'coact',
                'corep',
                'Coef_Acts',
                'Coef_Reps',
                'Coef_coActs',
                'Coef_coReps',
                'R2',
                'RMSE',
            ],
            'inferenceParameters': {
                'method': 'SmallRegNet',
                'scoring': self.scoring,
                'intercept': self.intercept,
                'gated': self.gated,
                'selected_strength': float(self.selected_strength_),
                'adaptive_gamma': self.adaptive_gamma,
                'epsilon': self.epsilon,
                'support_tolerance': self.support_tolerance,
                'cutoff': eff_cutoff,
            },
            'adjlist': {'bygene': bygene, 'bytf': bytf},
            'coregs': None,
            'coregsinfo': None,
        }

    def to_pyhlicorn_network(self, *, cutoff=None):
        """Convert the adapted GRN into a ``pyhlicorn.Network`` object."""
        try:
            from pyhlicorn.core.network import Network
        except ImportError as exc:
            raise ImportError(
                'pyhlicorn is required for to_pyhlicorn_network(); '
                'install it with `pip install "smallregnet[inference]"` or use export_pyhlicorn_json().'
            ) from exc
        return Network.fromdict(self.to_pyhlicorn_dict(cutoff=cutoff))

    def export_pyhlicorn_json(self, path, *, cutoff=None, indent=4):
        """Write the adapted GRN in PyHLicorn JSON format (``.json`` or ``.json.gz``)."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_pyhlicorn_dict(cutoff=cutoff)
        if dest.suffix == '.gz' or str(dest).endswith('.json.gz'):
            with gzip.open(dest, 'wt', encoding='utf-8') as handle:
                json.dump(payload, handle, indent=indent, allow_nan=False)
        else:
            with dest.open('w', encoding='utf-8') as handle:
                json.dump(payload, handle, indent=indent, allow_nan=False)
        return dest

    def export_network(self, output_dir, *, cutoff=None, prefix='adapted', include_pyhlicorn_json=True):
        """Export adapted weights matrix, edge list, gene summary, and PyHLicorn JSON."""
        t_ids, r_ids = self._resolved_ids()
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        weights_path = out / f'{prefix}_weights.csv'
        edgelist_path = out / f'{prefix}_edgelist.csv'
        summary_path = out / f'{prefix}_gene_summary.csv'

        pd.DataFrame(self.weights_, index=t_ids, columns=r_ids).to_csv(weights_path, lineterminator='\n')
        self.to_edge_list(cutoff=cutoff).to_csv(edgelist_path, index=False, lineterminator='\n')
        self.gene_summary(cutoff=cutoff).to_csv(summary_path, index=False, lineterminator='\n')

        exported = {
            'weights': weights_path,
            'edgelist': edgelist_path,
            'gene_summary': summary_path,
        }
        if include_pyhlicorn_json:
            exported['pyhlicorn_json'] = self.export_pyhlicorn_json(
                out / f'{prefix}_network.json.gz', cutoff=cutoff, indent=None,
            )
        return exported


def adapt_network(
    prior_weights,
    regulators_adapt,
    targets_adapt,
    *,
    regulators_ref=None,
    targets_ref=None,
    reference_model=None,
    scoring='vae',
    intercept=True,
    gated=False,
    strength=None,
    sample_ids=None,
    sex=None,
    **kwargs,
):
    """Functional wrapper for SmallRegNet GRN adaptation."""
    if reference_model is not None:
        estimator = SmallRegNet.from_reference_model(
            reference_model,
            prior_weights=prior_weights,
            scoring=scoring,
            intercept=intercept,
            gated=gated,
            **kwargs,
        )
        return estimator.fit_adaptation(
            regulators_adapt,
            targets_adapt,
            prior_weights=prior_weights,
            strength=strength,
            sample_ids=sample_ids,
            sex=sex,
        )
    estimator = SmallRegNet(scoring=scoring, intercept=intercept, gated=gated, **kwargs)
    return estimator.fit(
        prior_weights,
        regulators_ref,
        targets_ref,
        regulators_adapt,
        targets_adapt,
        strength=strength,
        sample_ids=sample_ids,
        sex=sex,
    )
