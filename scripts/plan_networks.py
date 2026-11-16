"""Materialize source-only preflight inputs; plan all WP1 inference without running it."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from smallregnet.network_inputs import source_standardized_input,centered_discretization
from smallregnet.provenance import write_once,json_once,sha256


def main():
    cfg=json.loads((ROOT/'configs/wp1_candidate.json').read_text())
    base=ROOT/'manifests/candidate_v1'
    plans=[]
    for tissue in ['BRCA','LUAD']:
        data=np.load(ROOT/'data/processed'/f'{tissue}_expression.npz')
        for study,ref in [('main','normal_reference'),('normal_control','normal_control_reference')]:
            feature_path=base/tissue/f'features_{study}.csv'
            features=pd.read_csv(feature_path)
            manifest_path=base/tissue/(ref+'.csv')
            manifest=pd.read_csv(manifest_path)
            x=source_standardized_input(data['log2_tpm1'],data['genes'],data['samples'],features,manifest)
            disc=centered_discretization(x,cfg['pyhlicorn']['sigma'])
            dest=ROOT/'data/processed/inference_inputs'/tissue/study
            write_once(dest/'reference_expression.csv',x.to_csv(lineterminator='\n'))
            write_once(dest/'reference_discrete.csv',disc.to_csv(lineterminator='\n'))
            for role,file in [('TF','tfs.txt'),('target','targets.txt')]:
                write_once(dest/file,'\n'.join(features.loc[features.role==role,'gene_id'])+'\n')
            params=cfg['pyhlicorn']
            cmd=['pyhlicorn','--expr',str((dest/'reference_expression.csv').relative_to(ROOT)),
                '--disc',str((dest/'reference_discrete.csv').relative_to(ROOT)),
                '--tf',str((dest/'tfs.txt').relative_to(ROOT)), '--targets',str((dest/'targets.txt').relative_to(ROOT)),
                '--min-gene-support',str(params['min_gene_support']),'--min-coreg-support',str(params['min_coreg_support']),
                '--max-coreg',str(params['max_coreg']),'--search-thresh',str(params['search_thresh']),
                '--n-grn',str(params['n_grn']),'--n-jobs',str(params['n_jobs']),'--memory-budget',params['memory_budget']]
            json_once(dest/'provenance.json',{'status':'preflight_only_no_inference_approval',
                'manifest_sha256':sha256(manifest_path),'features_sha256':sha256(feature_path),
                'input_sha256':sha256(dest/'reference_expression.csv'),
                'discrete_sha256':sha256(dest/'reference_discrete.csv'),
                'reference_patients':len(manifest),'TFs':int((features.role=='TF').sum()),
                'targets':int((features.role=='target').sum()),'preflight_command':cmd+['--profile']})
            jobs=([('prior',manifest_path),('silver',base/tissue/'S.csv')]+
                  [(f'silver_{p.stem}',p) for p in sorted((base/tissue/'silver_halves').glob('*.csv'))]+
                  [(f'target_only_{p.stem}',p) for p in sorted((base/tissue/'draws').glob('*.csv'))]) if study=='main' else (
                  [('prior',manifest_path)]+[(f'target_only_{p.stem}',p) for p in sorted((base/tissue/'normal_draws').glob('*.csv'))])
            for name,path in jobs:
                plans.append({'tissue':tissue,'study':study,'job':name,'manifest':str(path.relative_to(ROOT)),
                    'manifest_sha256':sha256(path),'features':str(feature_path.relative_to(ROOT)),
                    'features_sha256':sha256(feature_path),'samples':len(pd.read_csv(path)),
                    'pyhlicorn_commit':params['commit'],'config_sha256':sha256(ROOT/'configs/wp1_candidate.json'),
                    'status':'requires_manifest_and_inference_config_approval'})
    json_once(ROOT/'docs/wp1/network_plan.json',plans)
    json_once(base/'feature_index.json',{'status':'candidate_not_approved',
        'files':{str(p.relative_to(ROOT)):sha256(p) for p in sorted(base.rglob('features_*.csv'))}})
    print(f'Prepared four source preflight inputs; planned {len(plans)} inference jobs; no GRNs generated.')


if __name__=='__main__': main()
