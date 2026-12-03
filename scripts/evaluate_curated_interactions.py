"""Bounded CollecTRI support comparison on the eight frozen N=35 draws."""
import argparse
import hashlib
from pathlib import Path
from statistics import median

import numpy as np
import pandas as pd
from numba import njit

from run_intercept_validation import (
    OUT as INTERCEPT, ROOT, checked_weights, csv_once, read_json, sha256, successful_attempt,
)
from smallregnet.netrex import rank_scores
from smallregnet.provenance import json_once

OUT = ROOT / 'outputs/final_curated_support_v1'
ANNOTATION = ROOT / 'data/raw/gencode.v23.annotation.gene.probemap'
COLLECTRI_MD5 = 'cee4a3943c059e6dd8796ced6dec44f6'
SEEDS = np.arange(5101, 5301)
TIE_SEED = 5099


@njit
def double_edge_swaps(shortlist, width, height, curated, seeds):
    """Independent seeded chains of accepted simple bipartite edge swaps."""
    k = len(shortlist)
    null_hits = np.empty(len(seeds), dtype=np.int64)
    completed = np.zeros(len(seeds), dtype=np.int64)
    for run in range(len(seeds)):
        np.random.seed(seeds[run])
        edges = shortlist.copy()
        support = np.zeros(width*height, dtype=np.bool_)
        support[edges] = True
        for _ in range(20*k):
            i = np.random.randint(k)
            j = np.random.randint(k)
            one, two = edges[i], edges[j]
            a, b = one//width, one%width
            c, d = two//width, two%width
            first, second = a*width+d, c*width+b
            if support[first] or support[second]:
                continue
            edges[i], edges[j] = first, second
            support[one], support[two] = False, False
            support[first], support[second] = True, True
            completed[run] += 1
        assert completed[run] >= k
        # Check both complete degree sequences, including zero-degree nodes.
        assert np.array_equal(np.bincount(edges//width), np.bincount(shortlist//width))
        assert np.array_equal(np.bincount(edges%width), np.bincount(shortlist%width))
        assert np.sum(support) == k
        null_hits[run] = np.sum(curated[edges])
    return null_hits, completed


def shortlist(scores, annotated, k):
    flat = scores.ravel()
    cutoff = np.partition(flat, len(flat)-k)[len(flat)-k]
    strict = np.flatnonzero(flat > cutoff)
    equal = np.flatnonzero(flat == cutoff)
    remaining = k-len(strict)
    assert 0 < remaining <= len(equal)
    fraction = remaining / len(equal)
    hits = int(annotated[strict].sum()) + fraction*int(annotated[equal].sum())
    chosen = np.random.default_rng(TIE_SEED).choice(equal, size=remaining, replace=False)
    return hits, np.sort(np.concatenate((strict,chosen))), len(equal), remaining


def resource(path):
    data = path.read_bytes()
    assert hashlib.md5(data).hexdigest() == COLLECTRI_MD5
    public_copy = OUT / 'CollecTRI_regulons_v2.csv'
    OUT.mkdir(parents=True, exist_ok=True)
    if not public_copy.exists():
        with public_copy.open('xb') as handle:
            handle.write(data)
    source_hash = sha256(path)
    assert source_hash == sha256(public_copy)
    annotation_hash = sha256(ANNOTATION)
    assert annotation_hash == read_json(ROOT/'docs/wp1/data_provenance.json')['raw_files'][ANNOTATION.name]
    receipt = {
        'release':'Zenodo record 8192729, version 2.0',
        'record_url':'https://zenodo.org/records/8192729',
        'paper_url':'https://doi.org/10.1093/nar/gkad841',
        'resource_file':public_copy.name,
        'file_sha256':source_hash, 'published_md5':COLLECTRI_MD5,
        'annotation':str(ANNOTATION.relative_to(ROOT)), 'annotation_sha256':annotation_hash,
        'mapping':'Case-sensitive exact human gene symbols in frozen GENCODE v23. Strip Ensembl versions. Require one-to-one symbols and Ensembl IDs over the full annotation. Exclude ambiguous identifiers and unmapped complexes. Deduplicate directed pairs and ignore signs.',
        'universe':'Cartesian product of all uniquely mapped study TF and target nodes; unannotated pairs remain unlabeled.',
        'methods':['prior','netrex_4','ungated','intercept'],
        'shortlist':'K is the mapped prior support count at 1e-6. Full absolute signed-model coefficients or reciprocal positive native NetREX ranks. Fractional cutoff ties for support; concrete independent fixed-seed draw for each shortlist.',
        'concrete_tie_seed':TIE_SEED, 'netrex_budget':4,
        'null':'200 separate simple bipartite swap chains initialized at the observed concrete shortlist, preserving both exact degree sequences. Each chain makes 20*K proposals with rejected proposals leaving the network in place. Abort if fewer than K swaps are accepted or if any invariants fail.',
        'null_seeds':SEEDS.tolist(),
        'decision_rules_sha256':sha256(ROOT/'docs/final_decision_rules.md'),
    }
    json_once(OUT/'resource_protocol.json',receipt)
    reference = pd.read_csv(public_copy,usecols=['source','target']).dropna().drop_duplicates()
    mapping = pd.read_csv(ANNOTATION,sep='\t',usecols=['id','gene']).dropna()
    mapping['id'] = mapping['id'].str.split('.').str[0]
    mapping = mapping.drop_duplicates()
    mapping = mapping.loc[~mapping.id.duplicated(keep=False) & ~mapping.gene.duplicated(keep=False)]
    return reference, mapping.set_index('id')['gene'].to_dict()


def main(path):
    reference, mapping = resource(path)
    cfg = read_json(ROOT/'configs/n35_pairs_cap_followup_v1.json')
    node_records = read_json(ROOT/cfg['node_index'])['records']
    rows, null_rows, universe, comparisons = [], [], [], []
    for tissue in ('BRCA','LUAD'):
        entry = node_records[f'{tissue}/main/prior']
        nodes_path = ROOT/entry['manifest']
        assert sha256(nodes_path) == entry['sha256']
        nodes = read_json(nodes_path)
        selections = {
            key: [(i,mapping[identifier]) for i,identifier in enumerate(nodes[key]) if identifier in mapping]
            for key in ('targets','regulators')
        }
        indexed = {key: {symbol:i for i,(_,symbol) in enumerate(items)} for key,items in selections.items()}
        targets, tfs = indexed['targets'], indexed['regulators']
        shape = (len(targets),len(tfs))
        coordinates = np.ix_(*([i for i,_ in selections[key]] for key in ('targets','regulators')))
        annotated = np.zeros(shape,dtype=np.bool_)
        for source, target in reference.itertuples(index=False,name=None):
            if source in tfs and target in targets:
                annotated[targets[target],tfs[source]] = True
        gold = annotated.ravel()
        prior_path = ROOT/nodes['source_prior']
        assert sha256(prior_path) == nodes['source_sha256']
        prior = pd.read_csv(prior_path,index_col=0).loc[nodes['targets'],nodes['regulators']].to_numpy()
        prior_support = abs(prior[coordinates]) > 1e-6
        k = int(prior_support.sum())
        universe.append(dict(tissue=tissue,unique_mapped_tfs=shape[1],total_tfs=len(nodes['regulators']),
                             unique_mapped_targets=shape[0],total_targets=len(nodes['targets']),
                             candidate_pairs=gold.size,curated_pairs=int(gold.sum()),matched_k=k))
        null_cache = {}
        for seed in range(1001,1005):
            fit = ROOT/f'outputs/n35_pairs_cap_refits_v1/{tissue}/main/seed{seed}'
            fit = successful_attempt(fit)
            budget = ROOT/f'outputs/netrex_budget_sensitivity_v1/{tissue}_N35_seed{seed}'
            candidate = INTERCEPT/tissue/f'N35_seed{seed}.json'
            record = read_json(candidate)
            receipt = fit/'success.json'
            assert sha256(receipt) == record['provenance']['saved_refit_sha256']
            hashes = read_json(receipt)['output_hashes']
            assert sha256(fit/'UNGATED_ADAPTER.csv') == hashes['UNGATED_ADAPTER.csv']
            assert sha256(fit/'netrex_native/success.json') == read_json(budget/'started.json')['baseline_success_sha256']
            assert sha256(candidate.with_suffix('.npy')) == record['intercept_weights_sha256']
            original = checked_weights(fit/'UNGATED_ADAPTER.csv',nodes)[coordinates]
            intercept = np.load(candidate.with_suffix('.npy'))[coordinates]
            netrex = checked_weights(budget/'native_ranks.csv',nodes)[coordinates]
            methods = {'prior':abs(prior[coordinates]), 'netrex_4':rank_scores(netrex),
                       'ungated':abs(original), 'intercept':abs(intercept)}
            per_draw, edge_sets = {}, {}
            for method, scores in methods.items():
                hits, edges, tied, from_tie = shortlist(scores,gold,k)
                signature = hashlib.sha256(edges.astype('<i8').tobytes()).hexdigest()
                if signature not in null_cache:
                    null_cache[signature] = double_edge_swaps(edges,shape[1],shape[0],gold,SEEDS)
                nulls, accepted = null_cache[signature]
                concrete_hits = int(gold[edges].sum())
                average = float(nulls.mean())
                percentile = int(np.quantile(nulls,.95,method='higher'))
                canonical = np.zeros(gold.size,dtype=bool)
                canonical[edges] = True
                row = dict(tissue=tissue,seed=seed,method=method,k=k,curated_hits=hits,support_fraction=hits/k,
                           concrete_hits=concrete_hits,tied_at_cutoff=tied,slots_from_tie=from_tie,
                           shortlist_sha256=signature,shortlist_overlap_with_prior_support=int(prior_support.ravel()[edges].sum()),
                           null_mean=average,null_q95=percentile,
                           concrete_enrichment=None if average==0 else concrete_hits/average,
                           exceeds_null_q95=concrete_hits>percentile)
                rows.append(row)
                per_draw[method] = row
                edge_sets[method] = canonical
                for i, null_seed in enumerate(SEEDS):
                    null_rows.append(dict(tissue=tissue,seed=seed,method=method,null_seed=int(null_seed),
                                          hits=int(nulls[i]),proposals=20*k,accepted_swaps=int(accepted[i])))
            for method in ('ungated','intercept'):
                for comparator in ('prior','netrex_4') if method=='ungated' else ('prior','netrex_4','ungated'):
                    a,b = edge_sets[method],edge_sets[comparator]
                    comparisons.append(dict(tissue=tissue,seed=seed,method=method,comparator=comparator,
                                            delta_support_fraction=per_draw[method]['support_fraction']-per_draw[comparator]['support_fraction'],
                                            shared_shortlist_edges=int((a&b).sum()),shortlist_jaccard=float((a&b).sum()/(a|b).sum())))
            print(f'{tissue} seed {seed}: curated support complete',flush=True)
    summaries, paired = [], []
    for tissue in ('BRCA','LUAD'):
        for method in ('prior','netrex_4','ungated','intercept'):
            selected = [r for r in rows if r['tissue']==tissue and r['method']==method]
            assert len(selected)==4
            enrichments = [r['concrete_enrichment'] for r in selected]
            finite = all(value is not None for value in enrichments)
            ratio = median(enrichments) if finite else None
            wins = sum(r['exceeds_null_q95'] for r in selected)
            summaries.append(dict(tissue=tissue,method=method,k=selected[0]['k'],
                                  median_curated_hits=median(r['curated_hits'] for r in selected),
                                  median_support_fraction=median(r['support_fraction'] for r in selected),
                                  median_enrichment=ratio,draws_above_q95=wins,
                                  meets_plausibility_rule=finite and ratio>=1.25 and wins>=3))
        for method, comparator in sorted({(r['method'],r['comparator']) for r in comparisons}):
            selected = [r for r in comparisons if (r['tissue'],r['method'],r['comparator'])==(tissue,method,comparator)]
            assert len(selected)==4
            delta = [r['delta_support_fraction'] for r in selected]
            middle = median(delta)
            wins = sum(d>0 for d in delta)
            paired.append(dict(tissue=tissue,method=method,comparator=comparator,median_delta=middle,
                               min_delta=min(delta),max_delta=max(delta),wins=wins,ties=sum(d==0 for d in delta),
                               losses=sum(d<0 for d in delta),practical_advantage=middle>=.005 and wins>=3,
                               median_jaccard=median(r['shortlist_jaccard'] for r in selected)))
    csv_once(OUT/'universe.csv',universe)
    csv_once(OUT/'per_draw_support.csv',rows)
    csv_once(OUT/'null_draws.csv',null_rows)
    csv_once(OUT/'paired_differences.csv',comparisons)
    csv_once(OUT/'method_summary.csv',summaries)
    csv_once(OUT/'paired_summary.csv',paired)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('collectri_csv',type=Path)
    main(parser.parse_args().collectri_csv)
