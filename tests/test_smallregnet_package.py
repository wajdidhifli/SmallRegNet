"""Unit and manuscript-reproduction tests for the finalized SmallRegNet package."""
import json
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd
import pytest
import torch

import smallregnet
from smallregnet import (
    ReferenceVAE,
    SmallRegNet,
    adapt_network,
    load_pyhlicorn_prior,
    solve_anchored_weights,
)
from smallregnet.network_inputs import source_standardized_input
from smallregnet.node_universe import project_nodes
from smallregnet.validation import hidden_gene_indices, patient_folds

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_CHECK = ROOT / 'outputs/n35_intercept_discrepancy_ablation_v1/per_draw.json'
EXPRESSION_CACHE = ROOT / 'data/processed/BRCA_expression.npz'


def _full_space_exact(r, x, prior, mu, *, gamma=0.5, epsilon=1e-8, intercept=True, target_count=None):
    """Direct p-dimensional closed-form reference matching manuscript Eq. (10)-(13)."""
    denom = np.abs(prior) ** gamma + epsilon if gamma > 0 else np.ones_like(prior)
    scale = 2.0 / (len(x) * (x.shape[1] if target_count is None else target_count))
    rr = r - r.mean(0) if intercept else r
    yy = x - x.mean(0) if intercept else x
    weights = []
    for p_row, d_row, mu_i, y_col in zip(prior, denom, mu, yy.T, strict=True):
        lhs = scale * (rr.T @ rr) + np.diag(mu_i / d_row)
        rhs = scale * (rr.T @ (y_col - rr @ p_row))
        weights.append(p_row + np.linalg.solve(lhs, rhs))
    weights = np.asarray(weights)
    bias = x.mean(0) - r.mean(0) @ weights.T if intercept else np.zeros(len(prior))
    return weights, bias


@pytest.mark.parametrize('intercept', [True, False])
def test_solve_anchored_weights_matches_direct_p_space_and_target_count_scaling(intercept):
    rng = np.random.default_rng(771)
    r = rng.normal(size=(8, 19))
    x = rng.normal(size=(8, 5))
    prior = rng.normal(scale=0.4, size=(5, 19))
    prior[:, ::3] = 0.0
    prior[:, 1] = 5e-7
    mu = np.array([0.05, 0.12, 0.30, 0.08, 0.21])

    w, b = solve_anchored_weights(
        r, x, prior, mu, intercept=intercept, adaptive_gamma=0.5, epsilon=1e-8,
    )
    exact_w, exact_b = _full_space_exact(r, x, prior, mu, intercept=intercept)
    np.testing.assert_allclose(w, exact_w, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(b, exact_b, rtol=1e-11, atol=1e-12)

    # Hidden-gene CV subsets must preserve full-target denominator scaling.
    hidden = [0, 3, 4]
    w_sub, b_sub = solve_anchored_weights(
        r, x[:, hidden], prior[hidden], mu[hidden], intercept=intercept,
        adaptive_gamma=0.5, epsilon=1e-8, target_count=x.shape[1],
    )
    np.testing.assert_allclose(w_sub, w[hidden], rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(b_sub, b[hidden], rtol=1e-12, atol=1e-13)


def test_gated_intercept_estimates_offsets_independently_of_gate():
    rng = np.random.default_rng(772)
    r = rng.normal(size=(7, 15))
    x = rng.normal(size=(7, 6)) + 2.5
    prior = rng.normal(scale=0.3, size=(6, 15))
    selected = np.array([True, False, True, False, False, True])
    mu = np.full(6, 0.1)

    w, b = solve_anchored_weights(r, x, prior, mu, selected=selected, intercept=True)
    np.testing.assert_array_equal(w[~selected], prior[~selected])
    np.testing.assert_allclose(b, x.mean(0) - r.mean(0) @ w.T, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize('scoring', ['vae', 'raw', 'reference_residual', 'uniform'])
@pytest.mark.parametrize('intercept', [True, False])
def test_smallregnet_estimator_end_to_end_dataframe_and_variants(scoring, intercept):
    rng = np.random.default_rng(773)
    tfs = [f'TF_{j}' for j in range(12)]
    targets = [f'GENE_{i}' for i in range(10)]
    prior_arr = rng.normal(scale=0.5, size=(10, 12)) * (rng.uniform(size=(10, 12)) > 0.5)
    prior_df = pd.DataFrame(prior_arr, index=targets, columns=tfs)

    r_ref = pd.DataFrame(rng.normal(size=(25, 12)), columns=tfs)
    x_ref = pd.DataFrame(r_ref.to_numpy() @ prior_arr.T + rng.normal(scale=0.1, size=(25, 10)), columns=targets)
    r_adp = pd.DataFrame(rng.normal(size=(9, 12)), index=[f'P{i}' for i in range(9)], columns=tfs[::-1])
    x_adp = pd.DataFrame(
        r_adp.loc[:, tfs].to_numpy() @ prior_arr.T + 1.5 + rng.normal(scale=0.1, size=(9, 10)),
        index=[f'P{i}' for i in range(9)],
        columns=targets[::-1],
    )

    est = SmallRegNet(
        scoring=scoring,
        intercept=intercept,
        reference_steps=15,
        warmup_steps=5,
        strength_grid=(0.01, 0.1, 1.0),
    )
    est.fit(prior_df, r_ref, x_ref, r_adp, x_adp)

    assert est.weights_.shape == (10, 12)
    assert est.intercept_.shape == (10,)
    assert est.selected_strength_ in (0.01, 0.1, 1.0)
    if scoring == 'uniform':
        assert est.discrepancy_scores_ is None
        assert np.allclose(est.regularization_strengths_, est.selected_strength_)
    else:
        assert est.discrepancy_scores_.shape == (10,)
        assert np.all(est.discrepancy_scores_ >= 0)

    pred = est.predict(r_adp)
    assert isinstance(pred, pd.DataFrame)
    assert list(pred.columns) == targets
    np.testing.assert_allclose(pred.to_numpy(), r_adp.loc[:, tfs].to_numpy() @ est.weights_.T + est.intercept_)

    silver_df = pd.DataFrame((rng.uniform(size=(10, 12)) > 0.7).astype(float), index=targets, columns=tfs)
    metrics = est.evaluate_ranking(silver_df)
    assert {'ap', 'nAP', 'auroc', 'precision_k', 'prevalence', 'k'} <= set(metrics)
    assert isinstance(est.thresholded_weights(1e-4), pd.DataFrame)
    assert len(est.top_edge_changes(5)) == 5


def test_smallregnet_rejects_invalid_configurations():
    with pytest.raises(ValueError, match='gated=True cannot be combined'):
        SmallRegNet(scoring='uniform', gated=True)
    with pytest.raises(ValueError, match='scoring must be one of'):
        SmallRegNet(scoring='invalid')
    est = SmallRegNet(scoring='vae')
    with pytest.raises(RuntimeError, match='ReferenceVAE model is not fitted'):
        est.fit_adaptation(np.ones((6, 2)), np.ones((6, 3)), prior_weights=np.ones((3, 2)))


def test_adapt_network_functional_wrapper():
    rng = np.random.default_rng(774)
    w0 = rng.normal(scale=0.3, size=(6, 10))
    r_adp = rng.normal(size=(6, 10))
    x_adp = rng.normal(size=(6, 6))
    fitted = adapt_network(
        w0, r_adp, x_adp, scoring='uniform', intercept=True, strength=0.1,
    )
    assert isinstance(fitted, SmallRegNet)
    assert fitted.selected_strength_ == 0.1
    assert smallregnet.__version__ == '0.1.1'


@pytest.mark.skipif(
    not (ARCHIVE_CHECK.exists() and EXPRESSION_CACHE.exists()),
    reason='Requires local frozen transcriptomic caches and archived N=35 reference checkpoints',
)
def test_package_reproduces_manuscript_n35_table2_and_archived_weights():
    """Verify exact numerical reproduction of manuscript Table 2 (N=35) and Table 7."""
    cfg = json.loads((ROOT / 'configs/n35_intercept_discrepancy_ablation_v1.json').read_text())
    protocol = json.loads((ROOT / cfg['frozen_protocol']).read_text())
    adapt = protocol['adaptation']
    settings = protocol['reference_training']
    torch.set_num_threads(settings['torch_threads'])

    nodes_index = json.loads((ROOT / protocol['node_index']).read_text())['records']
    ref_index = json.loads((ROOT / protocol['reference_checkpoint_index']).read_text())['records']
    panel_reports = json.loads((ROOT / 'outputs/pairs_cap_panel_v1/evaluation/results.json').read_text())['results']
    archived = json.loads(ARCHIVE_CHECK.read_text())['results']
    archived_by_key = {(r['tissue'], r['seed'], r['method']): r for r in archived}

    variants = (
        ('variance_intercept', {'scoring': 'vae', 'intercept': True, 'gated': False}),
        ('raw_intercept', {'scoring': 'raw', 'intercept': True, 'gated': False}),
        ('uniform_intercept', {'scoring': 'uniform', 'intercept': True, 'gated': False}),
        ('gated_vae_intercept', {'scoring': 'vae', 'intercept': True, 'gated': True}),
        ('gated_ref_intercept', {'scoring': 'reference_residual', 'intercept': True, 'gated': True}),
    )
    reproduced_means = {tissue: {} for tissue in ('BRCA', 'LUAD')}

    for tissue in ('BRCA', 'LUAD'):
        prefix = f'{tissue}/main'
        base = ROOT / 'manifests/wp1_v2' / tissue
        nodes = json.loads((ROOT / nodes_index[f'{prefix}/prior']['manifest']).read_text())
        prior = project_nodes(pd.read_csv(ROOT / nodes['source_prior'], index_col=0), nodes).to_numpy()
        silver_path = ROOT / panel_reports[f'{prefix}/N35/seed1001']['silver']['path']
        silver = project_nodes(pd.read_csv(silver_path, index_col=0), nodes).to_numpy()

        ref_dir = ROOT / ref_index[prefix]['directory']
        model = ReferenceVAE(
            torch.tensor(prior, dtype=torch.float32),
            prior_std=settings['prior_std'],
            observation_std=settings['initial_observation_std'],
            encoder_mode=settings['encoder_mode'],
        )
        model.load_state_dict(torch.load(ref_dir / 'model.pt', map_location='cpu', weights_only=True))
        model.eval()

        features = pd.read_csv(base / 'features_main.csv')
        eval_df = pd.read_csv(base / 'E.csv')
        with np.load(ROOT / f'data/processed/{tissue}_expression.npz') as cache:
            expr_eval = source_standardized_input(cache['log2_tpm1'], cache['genes'], cache['samples'], features, eval_df)
            er, ex = (expr_eval.loc[nodes[k]].T.to_numpy() for k in ('regulators', 'targets'))

            for method_name, kwargs in variants:
                naps = []
                for seed in cfg['seeds']:
                    draw = pd.read_csv(base / 'draws' / f'N35_seed{seed}.csv')
                    fit_dir = ROOT / 'outputs/n35_pairs_cap_refits_v1' / prefix / f'seed{seed}' / 'attempt_01'
                    meta = json.loads((fit_dir / 'started.json').read_text())
                    expr_draw = pd.read_csv(ROOT / meta['target_job']['inputs'] / 'expression.csv', index_col=0)
                    r, x = (expr_draw.loc[nodes[k]].T.to_numpy() for k in ('regulators', 'targets'))
                    folds = patient_folds(draw.patient_id, draw.sex, folds=3, seed=cfg['validation_seed'])
                    hidden = hidden_gene_indices(nodes['targets'], fraction=0.2, seed=cfg['validation_seed'])

                    est = SmallRegNet.from_reference_model(
                        model,
                        prior_weights=prior,
                        target_ids=nodes['targets'],
                        regulator_ids=nodes['regulators'],
                        adaptive_gamma=adapt['adaptive_gamma'],
                        epsilon=adapt['epsilon'],
                        strength_grid=adapt['frozen_future_strength_grid'],
                        z_threshold=adapt['z_threshold'],
                        **kwargs,
                    )
                    est.fit_adaptation(r, x, folds=folds, hidden_indices=hidden)

                    ranking = est.evaluate_ranking(silver)
                    if (tissue, seed, method_name) in archived_by_key:
                        expected = archived_by_key[tissue, seed, method_name]
                        assert est.selected_strength_ == expected['strength']
                        np.testing.assert_allclose(est.cv_validation_mse_, expected['validation_mse'], rtol=1e-8, atol=1e-10)
                        mse = float(np.square(ex - est.predict(er)).mean())
                        np.testing.assert_allclose(mse, expected['mse'], rtol=1e-8, atol=1e-10)
                        np.testing.assert_allclose(ranking['nAP'], expected['structural']['full']['nAP'], rtol=1e-8, atol=1e-10)
                        if method_name == 'variance_intercept':
                            archived_weights = np.load(ROOT / cfg['archive'] / tissue / f'N35_seed{seed}.npy')
                            np.testing.assert_allclose(est.weights_, archived_weights, rtol=1e-12, atol=1e-14)
                    naps.append(ranking['nAP'])
                reproduced_means[tissue][method_name] = mean(naps)

    assert f"{reproduced_means['BRCA']['variance_intercept']:.5f}" == '0.03040'
    assert f"{reproduced_means['LUAD']['variance_intercept']:.5f}" == '0.04434'
    assert f"{reproduced_means['BRCA']['raw_intercept']:.5f}" == '0.02742'
    assert f"{reproduced_means['LUAD']['raw_intercept']:.5f}" == '0.04532'
    assert f"{reproduced_means['BRCA']['uniform_intercept']:.5f}" == '0.03119'
    assert f"{reproduced_means['LUAD']['uniform_intercept']:.5f}" == '0.05005'
    assert f"{reproduced_means['BRCA']['gated_vae_intercept']:.5f}" == '0.01617'
    assert f"{reproduced_means['LUAD']['gated_vae_intercept']:.5f}" == '0.01972'
    assert f"{reproduced_means['BRCA']['gated_ref_intercept']:.5f}" == '0.01631'
    assert f"{reproduced_means['LUAD']['gated_ref_intercept']:.5f}" == '0.02002'


def test_export_network_and_pyhlicorn_json_roundtrip(tmp_path):
    rng = np.random.default_rng(775)
    tfs = [f'TF_{j}' for j in range(10)]
    targets = [f'GENE_{i}' for i in range(8)]
    w0 = np.zeros((8, 10), dtype=float)
    w0[0, 0], w0[0, 1] = 0.65, -0.45
    w0[1, 2], w0[2, 3] = 0.50, -0.35
    w0[3, 4], w0[4, 5] = 0.40, -0.55
    prior_df = pd.DataFrame(w0, index=targets, columns=tfs)

    r_ref = pd.DataFrame(rng.normal(size=(30, 10)), columns=tfs)
    x_ref = pd.DataFrame(r_ref.to_numpy() @ w0.T + rng.normal(scale=0.1, size=(30, 8)), columns=targets)
    r_adp = pd.DataFrame(rng.normal(size=(9, 10)), index=[f'P{i}' for i in range(9)], columns=tfs)
    x_adp = pd.DataFrame(
        r_adp.to_numpy() @ (w0 * 1.15).T + 0.75 + rng.normal(scale=0.1, size=(9, 8)),
        index=r_adp.index,
        columns=targets,
    )

    est = SmallRegNet(scoring='vae', intercept=True, reference_steps=20, warmup_steps=5, strength_grid=(0.01, 0.1))
    est.fit(prior_df, r_ref, x_ref, r_adp, x_adp)

    exported = est.export_network(tmp_path / 'out', cutoff=1e-6, prefix='tumor')
    assert set(exported) == {'weights', 'edgelist', 'gene_summary', 'pyhlicorn_json'}
    assert all(p.is_file() for p in exported.values())

    weights_csv = pd.read_csv(exported['weights'], index_col=0)
    np.testing.assert_allclose(weights_csv.loc[targets, tfs].to_numpy(), est.weights_, rtol=1e-12, atol=1e-13)

    edges = pd.read_csv(exported['edgelist'])
    assert list(edges.columns) == ['regulator', 'target', 'weight', 'prior_weight', 'delta', 'direction']
    assert (edges['weight'].abs() > 1e-6).all()
    assert np.all(np.diff(edges['weight'].abs()) <= 1e-12)
    assert set(edges['direction']) <= {'activator', 'repressor'}

    summary = pd.read_csv(exported['gene_summary'])
    assert list(summary.columns) == [
        'gene_id', 'intercept', 'discrepancy_score', 'selected',
        'regularization_strength', 'n_regulators', 'r2', 'rmse',
    ]
    assert np.isfinite(summary[['intercept', 'discrepancy_score', 'regularization_strength', 'r2', 'rmse']]).all().all()

    reloaded = load_pyhlicorn_prior(exported['pyhlicorn_json'], targets=targets, regulators=tfs)
    expected_thr = est.thresholded_weights(1e-6)
    np.testing.assert_allclose(reloaded.to_numpy(), expected_thr.to_numpy(), rtol=1e-12, atol=1e-13)

    # Also verify SmallRegNet can start directly from an exported PyHLicorn JSON file.
    est2 = SmallRegNet(scoring='uniform', intercept=True, strength_grid=(0.1,))
    est2.fit(exported['pyhlicorn_json'], None, None, r_adp, x_adp)
    assert est2.weights_.shape == (8, 10)


def test_to_pyhlicorn_network_compatibility(tmp_path):
    pyhlicorn_net_mod = pytest.importorskip('pyhlicorn.core.network')
    Network = pyhlicorn_net_mod.Network

    rng = np.random.default_rng(776)
    tfs = ['TF_A', 'TF_B', 'TF_C', 'TF_D']
    targets = ['G_1', 'G_2', 'G_3', 'G_4']
    w0 = np.array([
        [0.5, -0.3, 0.0, 0.0],
        [0.0, 0.4, -0.2, 0.0],
        [0.3, 0.0, 0.0, -0.6],
        [0.0, 0.0, 0.0, 0.0],
    ])
    prior_df = pd.DataFrame(w0, index=targets, columns=tfs)
    r_adp = pd.DataFrame(rng.normal(size=(8, 4)), columns=tfs)
    x_adp = pd.DataFrame(r_adp.to_numpy() @ w0.T + 0.5, columns=targets)

    est = SmallRegNet(scoring='uniform', intercept=True, strength_grid=(0.1,))
    est.fit_adaptation(r_adp, x_adp, prior_weights=prior_df)

    json_path = est.export_pyhlicorn_json(tmp_path / 'adapted.json.gz', cutoff=1e-6)
    net_from_obj = est.to_pyhlicorn_network(cutoff=1e-6)
    net_from_file = Network.load_from_json(str(json_path))
    assert net_from_file.metadata['target_genes'] == net_from_obj.metadata['target_genes']
    assert net_from_file.get_regulators('G_1') == {'act': ['TF_A'], 'rep': ['TF_B']}
    assert set(net_from_file.get_targets('TF_A')['act']) == {'G_1', 'G_3'}
    filtered = net_from_file.filter_models(best_r2=True)
    assert len(filtered.GRN) == net_from_file.metadata['target_genes']

    # Can also feed the live PyHLicorn Network instance directly back into SmallRegNet.
    est_roundtrip = SmallRegNet(scoring='uniform', intercept=True, strength_grid=(0.1,))
    est_roundtrip.fit_adaptation(r_adp, x_adp, prior_weights=net_from_obj)
    assert est_roundtrip.weights_.shape == (4, 4)


@pytest.mark.skipif(
    not (ROOT / 'outputs/pyhlicorn_013_cutoff_cap_v1_pairs_full/BRCA/main/prior/attempt_01/network.json.gz').is_file(),
    reason='Requires local frozen pyHLicorn 0.1.3 network output archive',
)
def test_load_pyhlicorn_prior_matches_registered_brca_weights():
    raw_json = ROOT / 'outputs/pyhlicorn_013_cutoff_cap_v1_pairs_full/BRCA/main/prior/attempt_01/network.json.gz'
    registered = pd.read_csv(
        ROOT / 'outputs/pyhlicorn_pairs_cap_networks_v1/BRCA/main/prior/attempt_01/weights.csv',
        index_col=0,
    )
    loaded = load_pyhlicorn_prior(
        raw_json,
        targets=registered.index.tolist(),
        regulators=registered.columns.tolist(),
    )
    np.testing.assert_allclose(loaded.to_numpy(), registered.to_numpy(), rtol=1e-12, atol=1e-14)

