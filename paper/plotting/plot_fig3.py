"""Figure 3: model and regulatory-feature ablation studies."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import BLUE, PURPLE, GREEN, GRAY, ORANGE, GOLD, initialize, read, dump, save, panel_letter

def horizontal(ax,labels,values,colors,title,letter):
    yy=np.arange(len(values));bars=ax.barh(yy,values,height=.59,color=colors,edgecolor='none')
    ax.set_yticks(yy,labels);ax.invert_yaxis();ax.set_xlim(0,.15)
    ax.set_xticks([0,.04,.08,.12],['0.00','0.04','0.08','0.12'])
    ax.set_xlabel('Median gene-wise Pearson $r$',fontsize=14)
    ax.set_title(title,fontsize=15,pad=12)
    ax.tick_params(axis='y',length=0,pad=7,labelsize=13.5);ax.tick_params(axis='x',labelsize=12.5)
    ax.spines['left'].set_visible(False);ax.grid(axis='x',color='#ededed',linewidth=.6);ax.set_axisbelow(True)
    for y,v in zip(yy,values):ax.text(v+.002,y,f'{v:.4f}',va='center',fontsize=13.5)
    panel_letter(ax,letter,17)
    actual=np.array([p.get_width() for p in bars]);np.testing.assert_array_equal(actual,np.asarray(values))
    return actual.tolist()



def main():
    D,out=initialize("fig3",13)
    plt.rcParams.update({'xtick.labelsize':11.5,'ytick.labelsize':11.5,'axes.labelsize':12,'axes.titlesize':13})
    src=read(D/'panels.json')
    panels={letter:[{'label':lab,'median_gene_Pearson':v} for lab,v in zip(src[letter]['labels'],src[letter]['values'])] for letter in 'ABC'}
    reg={'panel_A':src['D'],'panel_B':src['E'],'panel_C':src['F'],'full_reference':src['F']['full_reference']}
    allrows=[];artists={}
    fig,axs=plt.subplots(3,2,figsize=(12.0,9.0),layout='constrained',gridspec_kw={'height_ratios':[1.05,1.13,1.38]})
    fig.set_constrained_layout_pads(w_pad=.08,h_pad=.09,wspace=.08,hspace=.14)
    specs=[
      ('A','Input ablations',[r['label'] for r in panels['A']],[r['median_gene_Pearson'] for r in panels['A']],[BLUE,'#8faab9','#8faab9','#8faab9']),
      ('B','Node and Edge prediction',[r['label'] for r in panels['B']],[r['median_gene_Pearson'] for r in panels['B']],[GRAY,BLUE]),
      ('C','Functional complementarity',[r['label'] for r in panels['C']],[r['median_gene_Pearson'] for r in panels['C']],[GREEN,BLUE,PURPLE]),
      ('D','Regulatory feature ablations',['GenePERC','w/o Chrom','w/o EAGLE × Chrom','w/o links','GenePERC-base'],reg['panel_A']['values'],[PURPLE,GREEN,ORANGE,GOLD,BLUE]),
      ('E','Additive and interaction controls',['Chrom','EAGLE','Chrom + EAGLE','Chrom + EAGLE + links','EAGLE × Chrom','GenePERC'],reg['panel_B']['values'],[GREEN,GOLD,'#8fbc8f','#b8a36d',ORANGE,PURPLE]),
    ]
    for ax,(letter,title,labels,values,colors) in zip(axs.flat,specs):
        artists[letter]={'labels':labels,'values':horizontal(ax,labels,values,colors,title,letter)}
        allrows.extend({'panel':letter,'label':lab,'median_gene_Pearson':v,'genes':118,'test_individuals':47} for lab,v in zip(labels,values))
    ax=axs[2,1];groups=reg['panel_C']['groups'];full=reg['full_reference'];artists['F']={'groups':[],'full_reference':full}
    for i,(g,color) in enumerate(zip(groups,[GREEN,ORANGE,BLUE])):
        values=np.asarray(g['values']);assert len(values)==20
        jitter=np.random.default_rng(20261120+i).uniform(-.16,.16,20)
        scatter=ax.scatter(i+jitter,values,s=25,color=color,alpha=.68,edgecolor='white',linewidth=.25,zorder=3)
        ax.errorbar(i,g['mean'],yerr=g['sample_SD'],fmt='o',color='#111111',capsize=5,markersize=5.5,lw=1.35,zorder=5)
        np.testing.assert_array_equal(np.asarray(scatter.get_offsets()),np.c_[i+jitter,values])
        assert float(values.mean())==g['mean'] and float(values.std(ddof=1))==g['sample_SD']
        artists['F']['groups'].append({'id':g['id'],'values':values.tolist(),'x':(i+jitter).tolist(),'mean':g['mean'],'sample_SD':g['sample_SD'],'permutation_seeds':g['permutation_seeds']})
    ax.axhline(full,color=PURPLE,ls='--',lw=1.2)
    ax.text(2.40,full+.0011,f'GenePERC {full:.4f}',ha='right',va='bottom',color=PURPLE,fontsize=13)
    ax.set_xlim(-.45,2.45);ax.set_ylim(.068,.130)
    ax.set_xticks(range(3),[g['label'] for g in groups],fontsize=13)
    ax.set_yticks([.07,.09,.11,.13],['0.07','0.09','0.11','0.13'])
    ax.tick_params(axis='y',labelsize=12.5);ax.tick_params(axis='x',length=0,pad=8)
    ax.set_ylabel('Median gene-wise Pearson $r$',fontsize=14)
    ax.set_title('Matched permutations',fontsize=15,pad=12);panel_letter(ax,'F',17)
    ax.spines['bottom'].set_visible(False);ax.grid(axis='y',color='#ededed',lw=.6);ax.set_axisbelow(True)

    save(fig,out,'fig3_model_and_regulatory_ablations')
    dump(out/'fig3_values.json',artists)


if __name__ == "__main__":
    main()
