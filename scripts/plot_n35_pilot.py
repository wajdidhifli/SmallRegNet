"""Standalone descriptive scientific plot; no fitting or inferential intervals."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
r=json.loads((ROOT/'outputs/n35_pilot_evaluation_v1/results.json').read_text())['tissues']
methods=['PRIOR','HLICORN_TARGET_ONLY','NETREX2018','SIMPLE_RESIDUAL_SELECT','UNGATED_ADAPTER','SMALLREGNET']
labels=['Prior','Target-only','NetREX','Simple residual','Ungated','SmallRegNet']
colors=['#0072B2','#D55E00','#009E73','#CC79A7']
fig,axes=plt.subplots(2,2,figsize=(12,7),constrained_layout=True)
for col,tissue in enumerate(['BRCA','LUAD']):
 for row,metric in enumerate(['ap_norm','E_mse']):
  ax=axes[row,col]
  for i,method in enumerate(methods):
   values=[v for v in r[tissue]['rows'] if v['method']==method]
   valid=[v for v in values if v[metric] is not None]
   if not valid:
    ax.text(i,.03,'N/A',ha='center',color='gray',transform=ax.get_xaxis_transform());continue
   ys=[v[metric] for v in valid]
   for k,v in enumerate(valid):ax.scatter(i+(k-1.5)*.045,v[metric],s=23,color=colors[k],alpha=.85,zorder=3)
   ax.plot([i-.19,i+.19],[np.mean(ys)]*2,color='black',lw=2,zorder=4)
  ax.set_xticks(range(len(methods)),labels,rotation=25,ha='right')
  ax.set_ylabel('Normalized average precision' if row==0 else 'Held-out MSE (source-standardized units)')
  ax.set_title(f'{tissue} — '+('silver-network agreement (higher better)' if row==0 else 'held-out prediction (lower better)'))
  ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
fig.suptitle('N=35 descriptive pilot: four overlapping paired draws; black marks are means',fontsize=13)
fig.savefig(ROOT/'outputs/n35_pilot_evaluation_v1/figure.png',dpi=180)
