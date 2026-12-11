"""Publication figure: exactly 12.4 cm x 5.0 cm; all text >=6.5 pt."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator,FixedFormatter,NullLocator

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'figures';OUT.mkdir(exist_ok=True)
summary=json.loads((ROOT/'results'/'expansion_summary.json').read_text())
styles={
    'partial':dict(label='Partial',color='#7C828A',linestyle='--',marker='s',linewidth=1.05,markersize=2.0),
    'fwpd':dict(label='FWPD',color='#294F73',linestyle='--',marker='^',linewidth=1.05,markersize=2.5),
    'linear':dict(label='Linear',color='#BB842A',linestyle=':',marker='D',linewidth=1.2,markersize=2.2),
    'crest':dict(label='CREST',color='#108268',linestyle='-',marker='o',linewidth=1.35,markersize=2.6),
}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':6.5,
                     'axes.titlesize':7.4,'axes.labelsize':6.8,
                     'xtick.labelsize':6.5,'ytick.labelsize':6.5,
                     'legend.fontsize':6.7,'axes.linewidth':.55,
                     'xtick.major.width':.5,'ytick.major.width':.5,
                     'xtick.major.size':2.4,'ytick.major.size':2.4,
                     'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
fig,axes=plt.subplots(1,3,figsize=(12.4/2.54,5.0/2.54),sharey=True)
fig.subplots_adjust(left=.103,right=.985,top=.85,bottom=.305,wspace=.17)
legend_handles=[]
for ax,name,title in zip(axes,['letter','pendigits','sensorless'],['Letter','Pendigits','Sensorless']):
    rows=summary['datasets'][name]['sweep_summary']
    for method,style in styles.items():
        values=sorted((r for r in rows if r['method']==method),key=lambda r:r['memory_n'])
        x=np.array([v['memory_n'] for v in values]);mean=np.array([v['test_accuracy_mean'] for v in values])*100
        sd=np.array([v['test_accuracy_sd'] for v in values])*100
        ax.fill_between(x,mean-sd,mean+sd,color=style['color'],alpha=.10,linewidth=0,zorder=1)
        line,=ax.plot(x,mean,**style,markeredgewidth=.3,zorder=3 if method=='crest' else 2)
        if name=='letter':legend_handles.append(line)
    ax.set_xscale('log',base=2)
    ax.set_xlim(455,10000)
    ax.xaxis.set_major_locator(FixedLocator([500,2000,8000]))
    ax.xaxis.set_major_formatter(FixedFormatter(['0.5','2','8']))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylim(10,95)
    ax.set_yticks([20,40,60,80])
    ax.set_title(title,pad=5,fontweight='semibold')
    ax.grid(axis='y',color='#D9DEE2',linewidth=.45,alpha=.8,zorder=0)
    ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#667078');ax.spines['bottom'].set_color('#667078')
    ax.tick_params(colors='#303A43',pad=2)
axes[0].set_ylabel('Test accuracy (%)',labelpad=4)
fig.supxlabel('Memory rows (thousands, log scale)',x=.55,y=.155,fontsize=6.9)
fig.legend(handles=legend_handles,loc='lower center',bbox_to_anchor=(.55,.012),
           ncol=4,frameon=False,columnspacing=1.2,handlelength=2.0,
           handletextpad=.5,borderpad=0,labelspacing=.5)
for extension in ['svg','pdf','png']:
    kwargs={'dpi':400} if extension=='png' else {}
    fig.savefig(OUT/f'expansion.{extension}',facecolor='white',**kwargs)
plt.close(fig)
(OUT/'expansion_caption.txt').write_text(
    'Test accuracy as a fixed 512-row core is expanded with records having 80% missing cells. '
    'Hyperparameters are chosen once at 1,024 total memory rows and remain frozen across the sweep. '
    'The independent scaler, query masks, and nested memory order remain fixed within each run. '
    'Lines show means and shaded bands show one sample standard deviation over three masking seeds '
    'on the same fixed split. Pendigits is capped at its available 6,638 memory rows. '
    'All four methods use inverse-distance voting; no curve or seed is excluded.\n')
print(OUT/'expansion.pdf')
