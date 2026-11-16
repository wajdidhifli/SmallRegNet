"""Patient/donor-level cohort selection and deterministic, sex-stratified pools."""
import re
import numpy as np
import pandas as pd

TISSUES = {
    'BRCA': ('breast', 'Breast - Mammary Tissue', 'Breast Invasive Carcinoma'),
    'LUAD': ('lung', 'Lung', 'Lung Adenocarcinoma'),
}


def assert_same_tissue(frame, cancer, normal=None):
    """Validate every biological label; a filename or tissue column is insufficient."""
    if cancer not in TISSUES or frame.empty:
        raise ValueError('Supported, nonempty same-tissue cohort required')
    tissue, normal_label, cancer_label = TISSUES[cancer]
    expected = {normal_label} if normal is True else {cancer_label} if normal is False else {normal_label,cancer_label}
    if not set(frame['primary disease or tissue']).issubset(expected):
        raise ValueError(f'Cross-tissue or wrong disease input rejected for {cancer}')
    if 'tissue' in frame and not frame.tissue.eq(tissue).all():
        raise ValueError('Tissue annotation disagrees with cohort disease')
    if normal is True and (not frame['_study'].eq('GTEX').all() or not frame['_sample_type'].eq('Normal Tissue').all()):
        raise ValueError('Normal-reference pool contains an ineligible sample')
    if normal is False and (not frame['_study'].eq('TCGA').all() or not frame['_sample_type'].eq('Primary Tumor').all()):
        raise ValueError('Tumor pool contains an ineligible sample')


def patient_id(sample):
    if re.fullmatch(r'TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}-\d{2}', sample):
        return sample[:12]
    if re.fullmatch(r'GTEX-[A-Z0-9]+-.+', sample):
        return '-'.join(sample.split('-')[:2])
    raise ValueError(f'Unsupported sample identifier: {sample}')


def eligible_cohort(phenotype, available, study, disease, sample_type):
    q = phenotype.loc[(phenotype['_study'] == study) &
        (phenotype['primary disease or tissue'] == disease) &
        (phenotype['_sample_type'] == sample_type) & phenotype['sample'].isin(available)].copy()
    if q['sample'].duplicated().any():
        raise ValueError('Duplicate phenotype sample IDs')
    q['patient_id'] = q['sample'].map(patient_id)
    # A priori deterministic representative; never choose a sample by expression/outcome.
    q = q.sort_values('sample').drop_duplicates('patient_id', keep='first')
    q['_gender'] = q['_gender'].fillna('Unknown')
    if not q['_gender'].isin(['Female', 'Male', 'Unknown']).all():
        raise ValueError('Missing/unrecognized sex annotation; explicit handling required')
    return q.rename(columns={'sample':'sample_id', '_gender':'sex'})[
        ['sample_id','patient_id','sex','_study','_sample_type','primary disease or tissue']].reset_index(drop=True)


def stratified_take(frame, n, seed):
    if not 0 <= n <= len(frame):
        raise ValueError(f'Requested {n} patients from {len(frame)}')
    frame = frame.sort_values('patient_id').reset_index(drop=True)
    rng = np.random.default_rng(seed)
    groups = [(str(k), g) for k,g in frame.groupby('sex', sort=True)]
    expected = np.array([len(g) * n / len(frame) for _,g in groups]) if len(frame) else np.array([])
    counts = np.floor(expected).astype(int)
    order = np.argsort(-(expected - counts), kind='stable')
    for i in order[:n-int(counts.sum())]: counts[i] += 1
    picked = []
    for (_, group), count in zip(groups, counts):
        picked.extend(rng.choice(group.index.to_numpy(), size=count, replace=False).tolist())
    selected = frame.loc[sorted(picked)].copy()
    rest = frame.drop(index=picked).copy()
    return selected.reset_index(drop=True), rest.reset_index(drop=True)


def tumor_pools(frame, adaptation_n=150, evaluation_n=100, seed=20261116):
    a, remaining = stratified_take(frame, adaptation_n, seed)
    e, s = stratified_take(remaining, evaluation_n, seed+1)
    pools = {'A':a, 'S':s, 'E':e}
    assert_disjoint(pools)
    return pools


def assert_disjoint(pools):
    seen = set()
    for name, frame in pools.items():
        ids = set(frame.patient_id)
        if len(ids) != len(frame) or seen.intersection(ids):
            raise ValueError(f'Patient overlap or duplicate in {name}')
        seen.update(ids)


def draw_overlap(draws):
    ids = {name:set(frame.patient_id) for name,frame in draws.items()}
    return pd.DataFrame([{'draw_1':a, 'draw_2':b, 'shared_patients':len(ids[a]&ids[b]),
        'jaccard':len(ids[a]&ids[b])/len(ids[a]|ids[b])} for a in ids for b in ids if a < b])
