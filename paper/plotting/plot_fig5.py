"""Figure 5: ZNF266 prediction and diploid in silico variant responses."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import BLUE, PURPLE, GREEN, GRAY, ORANGE, GOLD, initialize, read, dump, save, panel_letter

GRAY='#999999'
def display_name(name):
    return name

def panel(ax,letter,title,letter_x=-.14):
    ax.text(letter_x,1.11,letter,transform=ax.transAxes,fontsize=14,fontweight='bold',va='bottom')
    ax.set_title(title,fontsize=12,pad=12)
    ax.tick_params(labelsize=10)
    ax.spines[['top','right']].set_visible(False)




def main():
    D,out=initialize("fig5",11)
    model_table=pd.read_csv(D/'expression_correlations.csv',float_precision='round_trip')
    means=pd.read_csv(D/'mean_responses.csv',float_precision='round_trip')
    variant=read(D/'variant.json')
    response_sets=[{'label':label,'n':int(data.individuals.iloc[0]),'data':data.set_index('model')}
                   for label,data in means.groupby('cohort',sort=False)]
    assert [item['n'] for item in response_sets]==[47,638]
    MODELS=[('Enformer-FT','Enformer_FT_effect',GRAY),('GenePERC-base','GenePERC_base_effect',BLUE),('GenePERC','GenePERC_effect',PURPLE)]
    fig=plt.figure(figsize=(8.6,5.75),layout='constrained')
    grid=fig.add_gridspec(2,2,height_ratios=[1.15,.85])
    axes=[fig.add_subplot(grid[0,0]),fig.add_subplot(grid[0,1]),fig.add_subplot(grid[1,:])]
    fig.set_constrained_layout_pads(w_pad=.08,h_pad=.08,wspace=.08,hspace=.15)
    ax=axes[0]
    positions=np.array([0,1])
    pairs=[('ZNF266','GEUVADIS_test'),('ZNF266','MAGE_independent')]
    plotted=model_table.set_index(['gene_name','cohort','method']).Pearson
    for shift,method,color in [(-.25,'Enformer-FT',GRAY),(0,'GenePERC-base',BLUE),(.25,'GenePERC',PURPLE)]:
        values=[plotted.loc[(gene,cohort,method)] for gene,cohort in pairs]
        ax.bar(positions+shift,values,width=.22,color=color,label=display_name(method),zorder=3)
        for x,v in zip(positions+shift,values):
            offset=.012 if v>=0 else -.012
            ax.text(x,v+offset,f'{v:.4f}',ha='center',va='bottom' if v>=0 else 'top',fontsize=9)
    ax.axhline(0,color='#888888',lw=.7,zorder=1)
    ax.set_xticks(positions,['GEUVADIS','MAGE'],fontsize=10)
    ax.set_ylim(-.32,.46);ax.set_xlim(-.65,1.65);ax.set_ylabel('Pearson $r$')
    ax.set_yticks([-.3,-.2,-.1,0,.1,.2,.3,.4])
    ax.legend(loc='upper center',frameon=False,ncol=3,fontsize=8.6,
              bbox_to_anchor=(.50,1.01),handlelength=1.2,columnspacing=.8)
    panel(ax,'A','ZNF266 expression prediction')
    ax=axes[1]
    response_means=[]
    for cohort_index,item in enumerate(response_sets):
        center=1.45*cohort_index
        cohort_means=[]
        for j,(name,column,color) in enumerate(MODELS):
            x=center+(j-1)*.28
            value=float(item['data'].loc[name,'mean'])
            ax.bar(x,value,width=.24,color=color,label=display_name(name) if cohort_index==0 else None,zorder=3)
            offset=.003 if value>=0 else -.003
            ax.text(x,value+offset,f'{value:.4f}',ha='center',va='bottom' if value>=0 else 'top',fontsize=8.8)
            cohort_means.append(value)
            response_means.append(dict(cohort=item['label'],model=name,individuals=item['n'],mean=value))
        gap=cohort_means[2]-cohort_means[1]
        np.testing.assert_allclose(gap,variant['diploid_total'],rtol=0,atol=1e-14)
        x_apc,x_gp=center,center+.28
        y_bracket=.131
        ax.plot([x_apc,x_apc,x_gp,x_gp],[y_bracket-.005,y_bracket,y_bracket,y_bracket-.005],color=PURPLE,lw=1.05)
        ax.text((x_apc+x_gp)/2,y_bracket+.002,f'+{gap:.5f}',ha='center',va='bottom',color=PURPLE,fontsize=9.2)
    ax.axhline(0,color='#888888',lw=.7,zorder=1)
    ax.set_xticks([0,1.45],['GEUVADIS\ntest individuals','Independent MAGE\ndonors'],fontsize=9.5)
    ax.set_ylim(-.018,.163);ax.set_xlim(-.6,2.05)
    ax.set_yticks([0,.04,.08,.12]);ax.set_ylabel('Mean predicted change',fontsize=10.5)
    ax.legend(loc='upper center',frameon=False,ncol=3,fontsize=8.6,bbox_to_anchor=(.50,1.01),handlelength=1.2,columnspacing=.8)
    panel(ax,'B','Mean REF/REF to ALT/ALT response')
    ax=axes[2]
    diploid_contributions = np.array(list(variant['diploid_contributions'].values()))
    ax.barh(np.arange(3),diploid_contributions,color=[GREEN,'#e07a5f',GRAY],height=.55)
    ax.set_yticks(range(3),['Chrom6','EAGLE × Chrom30','linked8'])
    ax.invert_yaxis();ax.set_xlim(0,.106)
    for y,v in enumerate(diploid_contributions):
        ax.text(v-.002 if v>.04 else v+.002,y,f'{v:.5f}',
                ha='right' if v>.04 else 'left',va='center',fontsize=10)
    ax.axvline(diploid_contributions.sum(),color=PURPLE,lw=1,linestyle='--')
    ax.text(diploid_contributions.sum()+.0016,.97,f'Total\n{diploid_contributions.sum():.5f}',transform=ax.get_xaxis_transform(),va='top',fontsize=10,color=PURPLE)
    ax.set_xlabel('Regulatory correction (ALT/ALT − REF/REF)',fontsize=10.5)
    panel(ax,'C','ZNF266 diploid correction',letter_x=-.06)
    for ax in axes[:2]:
        ax.grid(axis='y',color='#eeeeee',lw=.6);ax.set_axisbelow(True)
    assert len(fig.axes)==3
    save(fig,out,'fig5_representative_gene_correction',tight=False)

    dump(out/'fig5_values.json',{'displayed_panels':['A','B','C'],'case_Pearson':model_table.to_dict('records'),'mean_responses':response_means,'individual_counts':[item['n'] for item in response_sets],'diploid_contributions':diploid_contributions.tolist(),'diploid_total':float(diploid_contributions.sum())})


if __name__ == "__main__":
    main()
