"""Prepare v2 same-tissue, sex-matched manifests without altering v1 artifacts."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from smallregnet.cohorts import TISSUES,eligible_cohort,tumor_pools,stratified_take,assert_disjoint,assert_same_tissue,draw_overlap
from smallregnet.provenance import write_once,json_once,sha256
from smallregnet.network_inputs import source_standardized_input,centered_discretization


def save(path, frame): write_once(path,frame.to_csv(index=False,lineterminator='\n'))


def main():
    cfgpath=ROOT/'configs/wp1_v2.json'
    cfg=json.loads(cfgpath.read_text())
    base=ROOT/'manifests/wp1_v2'
    destination=ROOT/'docs/wp1_v2'
    phenotype=pd.read_csv(ROOT/'data/raw/TcgaTargetGTEX_phenotype.txt.gz',sep='\t',encoding='latin1')
    catalog=pd.read_csv(ROOT/'data/raw/humantfs_v1.01.csv')
    tf_ids=set(catalog.loc[catalog['Is TF?']=='Yes','Ensembl ID'].dropna().astype(str))
    reports={}; plans=[]
    for cancer,(tissue,normal,disease) in TISSUES.items():
        data=np.load(ROOT/'data/processed'/f'{cancer}_expression.npz')
        available=set(data['samples'])
        ref=eligible_cohort(phenotype,available,'GTEX',normal,'Normal Tissue')
        tumor=eligible_cohort(phenotype,available,'TCGA',disease,'Primary Tumor')
        excluded=[]
        if cancer=='BRCA':
            excluded=[ref[ref.sex!='Female'].assign(exclusion='sex_mismatch_to_female_primary_study'),
                      tumor[tumor.sex!='Female'].assign(exclusion='sex_mismatch_to_female_primary_study')]
            ref=ref[ref.sex=='Female'].reset_index(drop=True)
            tumor=tumor[tumor.sex=='Female'].reset_index(drop=True)
        assert_same_tissue(ref,cancer,normal=True)
        assert_same_tissue(tumor,cancer,normal=False)
        pools=tumor_pools(tumor,cfg['adaptation_patients'],cfg['evaluation_patients'],cfg['partition_seed'])
        pools['normal_reference']=ref
        assert_disjoint(pools)
        holdout,control_ref=stratified_take(ref,cfg['normal_control_target_patients'],cfg['partition_seed']+2)
        control_a,control_e=stratified_take(holdout,cfg['normal_control_adaptation_patients'],cfg['partition_seed']+3)
        controls={'normal_control_reference':control_ref,'normal_control_A':control_a,'normal_control_E':control_e}
        assert_disjoint(controls)
        pools.update(controls)
        for name,frame in pools.items():
            frame=frame.copy();frame['tissue']=tissue;frame['cohort']=cancer;frame['pool']=name
            pools[name]=frame
            assert_same_tissue(frame,cancer,normal=name.startswith('normal'))
            save(base/cancer/(name+'.csv'),frame)
        if excluded: save(base/cancer/'excluded_sex.csv',pd.concat(excluded,ignore_index=True))
        for study,pool_name,sizes,subdir in [('main','A',cfg['tumor_sizes'],'draws'),
                                            ('normal_control','normal_control_A',cfg['normal_control_sizes'],'normal_draws')]:
            all_draws={}
            for n in sizes:
                for seed in cfg['draw_seeds']:
                    frame,_=stratified_take(pools[pool_name],n,seed)
                    key=f'N{n}_seed{seed}'
                    save(base/cancer/subdir/(key+'.csv'),frame)
                    all_draws[key]=frame
            save(base/cancer/(subdir+'_overlap.csv'),draw_overlap(all_draws))
        for seed in cfg['silver_half_seeds']:
            one,two=stratified_take(pools['S'],len(pools['S'])//2,seed)
            assert_disjoint({'one':one,'two':two})
            for half,frame in [(1,one),(2,two)]:save(base/cancer/'silver_halves'/f'seed{seed}_half{half}.csv',frame)
        genes=data['genes']; expression=data['log2_tpm1'];samples=data['samples']
        reports[cancer]={'tissue':tissue,'pools':{name:{'patients':len(f),'sex':f.sex.value_counts().to_dict()} for name,f in pools.items()},'feature_sets':{}}
        for study,reference in [('main',pools['normal_reference']),('normal_control',pools['normal_control_reference'])]:
            si=pd.Index(samples).get_indexer(reference.sample_id)
            source=expression[:,si]
            mean,sd=source.mean(axis=1),source.std(axis=1)
            tpm=np.maximum(np.exp2(source)-1,0)
            eligible=((tpm>=cfg['feature_selection']['min_tpm']).mean(axis=1)>=cfg['feature_selection']['min_fraction'])&(sd>1e-6)
            is_tf=np.isin(genes,list(tf_ids))
            targets=sorted(np.flatnonzero(eligible&~is_tf),key=lambda i:(-float(sd[i]),genes[i]))[:cfg['feature_selection']['max_targets']]
            regulators=sorted(np.flatnonzero(eligible&is_tf),key=lambda i:genes[i])
            chosen=sorted(targets+regulators,key=lambda i:genes[i])
            features=pd.DataFrame({'gene_id':genes[chosen],'role':['TF' if is_tf[i] else 'target' for i in chosen],
                                   'source_mean':mean[chosen],'source_sd':sd[chosen]})
            feature_path=base/cancer/f'features_{study}.csv'
            save(feature_path,features)
            reports[cancer]['feature_sets'][study]={'TFs':len(regulators),'targets':len(targets)}
            jobs=([('prior',base/cancer/'normal_reference.csv'),('silver',base/cancer/'S.csv')]+
                  [(f'silver_{p.stem}',p) for p in sorted((base/cancer/'silver_halves').glob('*.csv'))]) if study=='main' else [('prior',base/cancer/'normal_control_reference.csv')]
            for job,manifest_path in jobs:
                manifest=pd.read_csv(manifest_path)
                assert_same_tissue(manifest,cancer,normal=job=='prior')
                x=source_standardized_input(expression,genes,samples,features,manifest)
                discrete=centered_discretization(x,cfg['pyhlicorn']['sigma'])
                inputs=ROOT/'data/processed/wp1_v2'/cancer/study/job
                write_once(inputs/'expression.csv',x.to_csv(lineterminator='\n'))
                write_once(inputs/'discrete.csv',discrete.to_csv(lineterminator='\n'))
                for role,file in [('TF','tfs.txt'),('target','targets.txt')]:
                    write_once(inputs/file,'\n'.join(features.loc[features.role==role,'gene_id'])+'\n')
                plans.append({'cancer':cancer,'tissue':tissue,'study':study,'job':job,
                    'manifest':str(manifest_path.relative_to(ROOT)),'manifest_sha256':sha256(manifest_path),
                    'features':str(feature_path.relative_to(ROOT)),'features_sha256':sha256(feature_path),
                    'inputs':str(inputs.relative_to(ROOT)),'input_hashes':{p.name:sha256(p) for p in sorted(inputs.iterdir())},
                    'patients':len(manifest),'TFs':len(regulators),'targets':len(targets)})
        print(cancer,json.dumps(reports[cancer]),flush=True)
    json_once(base/'freeze_index.json',{'protocol_version':cfg['protocol_version'],
        'scope':'WP1 diagnostic inference only; comparative adaptation not approved',
        'config':'configs/wp1_v2.json','config_sha256':sha256(cfgpath),
        'files':{str(p.relative_to(ROOT)):sha256(p) for p in sorted(base.rglob('*.csv'))}})
    json_once(destination/'cohort_summary.json',reports)
    json_once(destination/'diagnostic_plan.json',plans)


if __name__=='__main__':main()
