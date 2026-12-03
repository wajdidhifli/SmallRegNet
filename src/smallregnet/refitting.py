"""Bind final A-only refits to verified tuning selections, not fixed presets."""
import json
from pathlib import Path
from .provenance import sha256
from .pilot import internal_controls


def verified_selection(directory,config_file,tissue,study,seed=1001,*,n=35):
    directory=Path(directory)
    started=json.loads((directory/'started.json').read_text())
    success=json.loads((directory/'success.json').read_text())
    if sha256(directory/'selection.json')!=success['selection_sha256']:
        raise ValueError('Changed tuning selection')
    job=started['job']
    if (started['config_sha256']!=sha256(config_file) or job['tissue']!=tissue
            or job['study']!=study or job['seed']!=seed or job['N']!=n):
        raise ValueError('Tuning selection belongs to another config/cohort/draw')
    return json.loads((directory/'selection.json').read_text())


def selected_controls(model,r,x,prior,config,selection):
    settings=config['adaptation'];cache={};results={'PRIOR':{'weights':prior.copy()}}
    for method in ['SMALLREGNET','SIMPLE_RESIDUAL_SELECT','UNGATED_ADAPTER']:
        strength=selection['adapter_strengths'][method]
        if strength not in settings['frozen_future_strength_grid']:
            raise ValueError('Selected strength outside frozen grid')
        if strength not in cache:
            cache[strength]=internal_controls(model,r,x,prior,z_threshold=settings['z_threshold'],
                strength_scale=strength,adaptive_gamma=settings['adaptive_gamma'],
                allow_new_edges=settings['allow_new_edges'],epsilon=settings['epsilon'])
        results[method]=cache[strength][method]
    grid={(a,b) for a in config['netrex']['future_retention_grid'] for b in config['netrex']['future_total_edge_grid']}
    if tuple(selection['netrex_setting']) not in grid:
        raise ValueError('Selected NetREX setting outside frozen grid')
    return results
