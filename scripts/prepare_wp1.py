"""Prepare new-study candidate manifests and expression; never infer a network.

Run with --metadata-only while the full archive downloads. Full execution then
extracts only the two study tissues, with IDs and data-source hashes recorded.
All scientific artifacts are fail-closed: changed choices require a new version.
"""
import argparse
import gzip
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from smallregnet.cohorts import eligible_cohort, tumor_pools, stratified_take, assert_disjoint, draw_overlap
from smallregnet.provenance import sha256, write_once, json_once


def save_frame(path, frame):
    write_once(path,frame.to_csv(index=False,lineterminator='\n'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--metadata-only',action='store_true')
    p.add_argument('--header-archive',type=Path)
    args = p.parse_args()
    cfg = json.loads((ROOT/'configs/wp1_candidate.json').read_text())
    manifest_dir = ROOT/'manifests/candidate_v1'
    summary_dir = ROOT/'docs/wp1'
    archive = ROOT/'data/raw/TcgaTargetGtex_rsem_gene_tpm.gz'
    header_archive = args.header_archive or archive
    with gzip.open(header_archive,'rt') as f:
        header = f.readline().rstrip('\n').split('\t')
    available = set(header[1:])
    if len(available) != len(header)-1:
        raise ValueError('Duplicate expression sample IDs')
    phenotype = pd.read_csv(ROOT/'data/raw/TcgaTargetGTEX_phenotype.txt.gz',sep='\t',encoding='latin1')
    cohorts, report = {}, {}
    for tissue, normal, cancer in [('BRCA','Breast - Mammary Tissue','Breast Invasive Carcinoma'),
                                  ('LUAD','Lung','Lung Adenocarcinoma')]:
        ref = eligible_cohort(phenotype,available,'GTEX',normal,'Normal Tissue')
        tumor = eligible_cohort(phenotype,available,'TCGA',cancer,'Primary Tumor')
        pools = tumor_pools(tumor,cfg['adaptation_patients'],cfg['evaluation_patients'],cfg['partition_seed'])
        pools['normal_reference'] = ref
        assert_disjoint(pools)
        control_target,control_ref = stratified_take(ref,cfg['normal_control_target_patients'],cfg['partition_seed']+2)
        control_a,control_e = stratified_take(control_target,cfg['normal_control_adaptation_patients'],cfg['partition_seed']+3)
        controls = {'normal_control_reference':control_ref,'normal_control_A':control_a,'normal_control_E':control_e}
        assert_disjoint(controls)
        pools.update(controls)
        cohorts[tissue] = pools
        for name,frame in pools.items(): save_frame(manifest_dir/tissue/(name+'.csv'),frame)
        save_frame(manifest_dir/tissue/'normal_female_sensitivity.csv',ref[ref.sex=='Female'])
        save_frame(manifest_dir/tissue/'tumor_female_sensitivity.csv',tumor[tumor.sex=='Female'])
        all_draws = {}
        for n in cfg['tumor_sizes']:
            draws = {}
            for seed in cfg['draw_seeds']:
                draw,_ = stratified_take(pools['A'],n,seed)
                key=f'N{n}_seed{seed}'
                save_frame(manifest_dir/tissue/'draws'/(key+'.csv'),draw)
                draws[key] = draw
                all_draws[key] = draw
            save_frame(manifest_dir/tissue/f'overlap_N{n}.csv',draw_overlap(draws))
        save_frame(manifest_dir/tissue/'overlap_all_draws.csv',draw_overlap(all_draws))
        for n in cfg['normal_control_sizes']:
            for seed in cfg['draw_seeds']:
                draw,_ = stratified_take(control_a,n,seed)
                save_frame(manifest_dir/tissue/'normal_draws'/f'N{n}_seed{seed}.csv',draw)
        for seed in cfg['silver_half_seeds']:
            one,two = stratified_take(pools['S'],len(pools['S'])//2,seed)
            assert_disjoint({'half1':one,'half2':two})
            save_frame(manifest_dir/tissue/'silver_halves'/f'seed{seed}_half1.csv',one)
            save_frame(manifest_dir/tissue/'silver_halves'/f'seed{seed}_half2.csv',two)
        report[tissue] = {name:{'patients':len(f),'sex':f.sex.value_counts().to_dict()} for name,f in pools.items()}
        report[tissue]['primary_N35_feasible'] = len(pools['A']) >= 35
    hashes={str(f.relative_to(ROOT)):sha256(f) for f in sorted(manifest_dir.rglob('*.csv'))}
    json_once(manifest_dir/'manifest_index.json',{'status':'candidate_not_approved_for_inference',
        'config_sha256':sha256(ROOT/'configs/wp1_candidate.json'),
        'phenotype_sha256':sha256(ROOT/'data/raw/TcgaTargetGTEX_phenotype.txt.gz'),
        'expression_sample_count':len(available),'files':hashes})
    json_once(summary_dir/'cohort_feasibility.json',report)
    print(json.dumps(report,indent=2),flush=True)
    if args.metadata_only: return
    # Parse only study columns in bounded gene chunks; no S/E-derived selection.
    all_samples = sorted(set(s for pools in cohorts.values() for f in pools.values() for s in f.sample_id))
    sample_order = {s:i for i,s in enumerate(all_samples)}
    raw_gene_ids,blocks = [],[]
    for chunk in pd.read_csv(archive,sep='\t',usecols=[header[0],*all_samples],index_col=0,chunksize=256,dtype={s:'float32' for s in all_samples}):
        if not np.isfinite(chunk.to_numpy()).all(): raise ValueError('Nonfinite study expression')
        raw_gene_ids.extend(chunk.index.astype(str))
        blocks.append(chunk.loc[:,all_samples].to_numpy(dtype=np.float32))
    log_tpm = np.concatenate(blocks,axis=0)
    del blocks
    genes = np.array([g.split('.')[0] for g in raw_gene_ids])
    if len(set(genes)) != len(genes): raise ValueError('Ambiguous version-stripped Ensembl IDs')
    # Original archive is log2(TPM+.001); do not apply a second logarithm.
    tpm = np.maximum(np.exp2(log_tpm)-np.float32(.001),0)
    expression = np.log2(tpm+1)
    tf_table = pd.read_csv(ROOT/'data/raw/humantfs_v1.01.csv')
    tf_ids = set(tf_table.loc[tf_table['Is TF?']=='Yes','Ensembl ID'].dropna().astype(str))
    tf_mask = np.isin(genes,list(tf_ids))
    summaries = {}
    for tissue,pools in cohorts.items():
        tissue_samples = sorted(set(s for f in pools.values() for s in f.sample_id))
        indices = [sample_order[s] for s in tissue_samples]
        path = ROOT/'data/processed'/f'{tissue}_expression.npz'
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists(): raise FileExistsError(f'Refusing replacement: {path}')
        np.savez_compressed(path,genes=genes,raw_gene_ids=np.asarray(raw_gene_ids),samples=np.asarray(tissue_samples),log2_tpm1=expression[:,indices])
        summaries[tissue] = {'genes':len(genes),'samples':len(indices),'expression_sha256':sha256(path),'feature_sets':{}}
        for label,reference in [('main',pools['normal_reference']),('normal_control',pools['normal_control_reference'])]:
            ref_idx = [sample_order[s] for s in reference.sample_id]
            source = expression[:,ref_idx]
            mean,sd = source.mean(axis=1),source.std(axis=1)
            expressed = ((tpm[:,ref_idx]>=cfg['feature_selection']['min_tpm']).mean(axis=1)>=cfg['feature_selection']['min_fraction']) & (sd>1e-6)
            targets = np.flatnonzero(expressed & ~tf_mask)
            targets = sorted(targets,key=lambda i:(-float(sd[i]),genes[i]))[:cfg['feature_selection']['max_targets']]
            regs = sorted(np.flatnonzero(expressed & tf_mask),key=lambda i:genes[i])
            chosen = sorted(targets+regs,key=lambda i:genes[i])
            feature = pd.DataFrame({'gene_id':genes[chosen],'role':['TF' if tf_mask[i] else 'target' for i in chosen],
                                    'source_mean':mean[chosen],'source_sd':sd[chosen]})
            save_frame(manifest_dir/tissue/f'features_{label}.csv',feature)
            summaries[tissue]['feature_sets'][label]={'TFs':len(regs),'targets':len(targets),'reference_patients':len(reference)}
    json_once(summary_dir/'expression_feasibility.json',summaries)
    json_once(summary_dir/'data_provenance.json',{'source_url':'https://toil-xena-hub.s3.us-east-1.amazonaws.com/download/TcgaTargetGtex_rsem_gene_tpm.gz',
        'dataset_version':'2016-09-03','archive_sha256':sha256(archive),'source_unit':'log2(TPM+0.001)',
        'analysis_unit':'log2(TPM+1); normal-reference-only standardization',
        'raw_files':{p.name:sha256(p) for p in sorted((ROOT/'data/raw').iterdir()) if p.is_file()},
        'no_study_networks_generated':True})
    print(json.dumps(summaries,indent=2),flush=True)


if __name__ == '__main__': main()
