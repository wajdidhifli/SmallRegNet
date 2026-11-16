"""Small, prespecified first-pass diagnostic workload."""


def diagnostic_jobs(plan, phase='core'):
    if phase=='full':return list(plan)
    if phase!='core':raise ValueError('Phase must be core or full')
    return [j for j in plan if (j['study']=='main' and j['job'] in
        {'prior','silver','silver_seed2001_half1','silver_seed2001_half2'}) or
        (j['study']=='normal_control' and j['job']=='prior')]
