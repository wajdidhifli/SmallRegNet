"""Compare masked and free reference encoders with the decoder mask held fixed."""
import argparse
from pathlib import Path
from time import monotonic

from run_n35_intercept_discrepancy_ablation import (
    BASELINE, CONFIG, ROOT, ReferenceVAE, comparisons, csv_once, edge_changes,
    flatten, frozen_draws, json_once, np, pd, read_json, registered_reference,
    score, sha256, torch, tune_adapter,
)

MASKED = 'masked_encoder_intercept'
REFERENCE_SERIES = ROOT / 'outputs/reference_pairs_cap_masked_encoder_v1'
OUT = ROOT / 'outputs/n35_encoder_mask_ablation_v1'


@torch.no_grad()
def load_matched_reference(tissue, free, protocol, config_hash):
    key = f'{tissue}/main'
    free_dir = registered_reference(ROOT, protocol, key)
    masked_dir = REFERENCE_SERIES / key / 'attempt_01'
    free_meta = read_json(free_dir / 'started.json')
    masked_meta = read_json(masked_dir / 'started.json')
    for field in ('config_sha256', 'node_manifest_sha256', 'prior_sha256',
                  'source_manifest_sha256', 'source_expression_sha256',
                  'patients', 'target_order', 'TF_order', 'torch', 'numpy', 'platform'):
        assert masked_meta[field] == free_meta[field], field
    model_code = 'src/smallregnet/reference_models.py'
    assert masked_meta['code_sha256'][model_code] == free_meta['code_sha256'][model_code] == sha256(ROOT / model_code)
    assert masked_meta['config_sha256'] == config_hash
    assert free_meta['settings'] == protocol['reference_training']
    settings = masked_meta['settings']
    assert settings == {**free_meta['settings'], 'encoder_mode': 'masked'}
    receipts = {mode: read_json(folder / 'success.json')
                for mode, folder in [('free', free_dir), ('masked', masked_dir)]}
    for mode, folder in [('free', free_dir), ('masked', masked_dir)]:
        for name in ('started.json', 'model.pt'):
            assert sha256(folder / name) == receipts[mode]['output_hashes'][name]
    masked = ReferenceVAE(free.reference_prior, prior_std=settings['prior_std'],
                          observation_std=settings['initial_observation_std'], encoder_mode='masked')
    masked.load_state_dict(torch.load(masked_dir / 'model.pt', map_location='cpu', weights_only=True))
    masked.eval()
    torch.testing.assert_close(masked.reference_prior, free.reference_prior, atol=0, rtol=0)
    torch.testing.assert_close(masked.support, free.support, atol=0, rtol=0)

    expression_path = ROOT / f'data/processed/wp1_v2/{key}/prior/expression.csv'
    assert sha256(expression_path) == masked_meta['source_expression_sha256']
    frame = pd.read_csv(expression_path, index_col=0)
    r, x = (torch.tensor(frame.loc[masked_meta[field]].T.to_numpy(), dtype=torch.float32)
            for field in ('TF_order', 'target_order'))
    diagnostics = []
    for mode, model in [('free', free), ('masked', masked)]:
        predicted, _ = model.conditional_predictive_moments(r)
        encoded, _ = model.encode(x)
        diagnostics.append(dict(tissue=tissue, encoder=mode, normal_donors=len(r),
                                measured_tf_mse=(x-predicted).square().mean().item(),
                                tf_alignment_mse=(r-encoded).square().mean().item(),
                                fit_seconds=receipts[mode]['seconds']))
    return masked, receipts['masked']['output_hashes']['model.pt'], diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT, help='Use a fresh directory for a replay')
    out = parser.parse_args().out
    if (out / 'per_draw.json').exists():
        parser.error('Results already exist. Use --out to keep the replay separate.')
    cfg = read_json(CONFIG)
    protocol_path = ROOT / cfg['frozen_protocol']
    protocol = read_json(protocol_path)
    reference_config_hash = sha256(protocol_path)
    baseline_path = ROOT / cfg['output'] / 'baseline_verification.json'
    baseline = read_json(baseline_path)
    assert baseline['config_sha256'] == sha256(CONFIG) and baseline['archived_weights_exact']
    archived = {(row['tissue'], row['seed']): row for row in baseline['results']}
    masked_models, source_diagnostics, results = {}, [], []
    for tissue, seed, provenance, training, (er, ex, labels, k), _ in frozen_draws(cfg):
        assert archived[tissue, seed]['provenance'] == provenance
        free, *fit_inputs = training
        if tissue not in masked_models:
            model, checkpoint_hash, diagnostics = load_matched_reference(
                tissue, free, protocol, reference_config_hash,
            )
            masked_models[tissue] = (model, checkpoint_hash)
            source_diagnostics.extend(diagnostics)
        model, checkpoint_hash = masked_models[tissue]
        start = monotonic()
        weights, bias, strength, losses = tune_adapter('intercept', model, *fit_inputs)
        seconds = monotonic() - start
        prior = training[3]
        ranking = {'full': score(weights, labels, k)}
        for cutoff in cfg['thresholds']:
            ranking[f'{cutoff:.0e}'] = score(np.where(abs(weights) > cutoff, weights, 0.), labels, k)
        result = dict(tissue=tissue, seed=seed, n=cfg['n'], method=MASKED, strength=strength,
                      validation_mse=losses, mse=float(np.square(ex - er @ weights.T - bias).mean()),
                      structural=ranking, edge_changes=edge_changes(prior, weights),
                      adaptation_seconds=seconds,
                      provenance={**provenance, 'masked_encoder_checkpoint_sha256': checkpoint_hash})
        results.append(result)
        print(f"{tissue} {seed}: masked encoder, nAP={ranking['full']['nAP']:.8f}, "
              f"mu={strength:g}, fitting={seconds:.1f}s", flush=True)
    assert {(row['tissue'],row['seed']) for row in results} == set(archived) and len(results) == 8
    json_once(out / 'per_draw.json', dict(baseline_verification_sha256=sha256(baseline_path),
                                         results=results))
    csv_once(out / 'reference_diagnostics.csv', source_diagnostics)
    rows = [flatten(result, cfg['thresholds']) for result in results]
    fields = list(rows[0])
    old = [flatten(row, cfg['thresholds']) for row in baseline['results']]
    old = [{key: row[key] for key in fields} for row in old]
    assert all(row['method'] == BASELINE for row in old)
    csv_once(out / 'per_draw.csv', old + rows)
    for filename, data in zip(('aggregate', 'paired_per_draw', 'paired_summary'), comparisons(old + rows), strict=True):
        csv_once(out / f'{filename}.csv', data)


if __name__ == '__main__':
    main()
