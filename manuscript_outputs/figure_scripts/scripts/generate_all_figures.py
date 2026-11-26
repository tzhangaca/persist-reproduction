#!/usr/bin/env python3
"""New figure-level reimplementation for Persistence manuscript Figures A–E.

Sources are retained scientific aggregate tables and original LaTeX text;
no transaction rows, model refits or invented simulation histories are used.
This is NOT a recovery of the original A/B/C/D-compact/E plotting scripts.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'source_data'
OUT = ROOT/'generated_figures'
COL = {'LR':'#008f70','RF':'#117aa8','LGBM-Base':'#ea6700'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,
                     'svg.fonttype':'none','axes.spines.top':False,
                     'axes.spines.right':False,'savefig.facecolor':'white'})

def pretty_family(x):
    return {'LogisticRegression':'LR','RandomForest':'RF', 'LGBM-Base':'LGBM-Base'}[str(x)]

def _save(fig,name,formats=('pdf','png','svg')):
    OUT.mkdir(parents=True,exist_ok=True)
    for ext in formats:
        kw={'bbox_inches':'tight','pad_inches':0.13}
        if ext=='png':kw['dpi']=200
        fig.savefig(OUT/(name+'.'+ext),**kw)
    plt.close(fig)

def _rq1():
    df=pd.read_csv(DATA/'MODEL_COMPARISON_RESULTS.csv',dtype={'seed':'str'})
    assert len(df)==12 and df['eligible_entity_count'].eq(627).all()
    assert df['exact_legitimate_fp_budget_k'].eq(5895).all()
    assert set(df['family'])=={'LogisticRegression','RandomForest','LGBM-Base'}
    for family in df['family'].unique():assert len(df[df.family==family])==4
    return df

def figure_A():
    """A: use archived 12 original aggregate results, do not infer from PDF."""
    df=_rq1()
    wanted=[('LogisticRegression','101'),('RandomForest','20260916'),
            ('RandomForest','101'),('RandomForest','202'),('RandomForest','303'),
            ('LGBM-Base','20260916'),('LGBM-Base','101'),('LGBM-Base','202'),('LGBM-Base','303')]
    fig,ax=plt.subplots(figsize=(9.1,3.65))
    labels=[]
    for i,(family,seed) in enumerate(wanted):
        row=df[(df.family==family)&(df.seed==seed)].iloc[0]
        y=i; label=('LR · all four seeds' if family=='LogisticRegression'
                    else f'{pretty_family(family)} · {seed}')
        labels.append(label)
        lo=100*row.reference_interval_95_lower
        hi=100*row.reference_interval_95_upper
        ref=100*row.reference_expected_repeat_fp_proportion
        obs=100*row.observed_repeat_fp_proportion
        ax.plot([lo,hi],[y,y],color='#8f9498',lw=1.15,zorder=1)
        ax.scatter([ref],[y],marker='D',s=18,color='#55595e',zorder=3)
        ax.scatter([obs],[y],s=28,color=COL[pretty_family(family)],edgecolor='white',lw=.3,zorder=4)
        trans=blended_transform_factory(ax.transAxes,ax.transData)
        ax.text(1.013,y,f'{row.excess_repeat_fp_percentage_points:+.3f}',
                transform=trans,fontsize=7.5,va='center')
    ax.set_yticks(range(len(labels)),labels)
    ax.invert_yaxis();ax.set_xlim(0,8.15)
    ax.set_xlabel('Eligible entities flagged at least twice (%)')
    ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
    ax.set_title('FDH primary population | Observed vs. context-conditioned reference',fontsize=9,pad=12)
    ax.text(1.013,-.95,'Excess (pp)',transform=blended_transform_factory(ax.transAxes,ax.transData),fontsize=7.5,weight='bold')
    handles=[Line2D([0],[0],marker='o',color='none',markerfacecolor=COL[n],markeredgecolor='white',label=n,markersize=5)
             for n in ('LR','RF','LGBM-Base')]
    handles.append(Line2D([0],[0],marker='D',color='#8f9498',markerfacecolor='#55595e',label='Reference mean / 95% range',markersize=5))
    fig.legend(handles=handles,ncol=4,loc='upper center',bbox_to_anchor=(.51,.99),frameon=False,fontsize=7,handlelength=1.2)
    fig.subplots_adjust(left=.19,right=.89,top=.79,bottom=.16)
    _save(fig,'Figure_A_FDH_Observed_Reference')

def _read_B():
    from extract_table_B import extract,SRC
    extracted=extract(SRC.read_text(encoding='utf8'))
    csv_path=DATA/'Figure_B_means_extracted_from_validation_table.csv'
    df=pd.read_csv(csv_path)
    assert len(df)==20 and len(extracted)==20
    chk={(x['mechanism'],int(x['context_bins'])):float(x['mean_excess_proportion']) for x in extracted}
    for x in df.itertuples(index=False):
        assert abs(x.mean_excess_proportion-chk[(x.mechanism,int(x.context_bins))])<1e-12
    return df

def figure_B():
    """B: reconstruct the *published mean curves*, not 200 independent histories."""
    df=_read_B()
    groups=[('H1 omitted context','#0078b8','o'),
            ('C entity propensity (sigma 1.0)','#ed6600','s'),
            ('C entity propensity (sigma 0.5)','#258b48','^'),
            ('H0 score-based control','#d23441','D'),
            ('C equal weight (sigma 0)','#9a4cad','v')]
    fig,ax=plt.subplots(figsize=(3.55,2.95))
    for label,color,marker in groups:
        sub=df[df.mechanism==label].sort_values('context_bins')
        assert len(sub)==4
        ax.plot(sub.context_bins,100*sub.mean_excess_proportion,color=color,marker=marker,
                lw=1.6,markersize=3.7,label=label.replace('(sigma 1.0)','1.0').replace('(sigma 0.5)','0.5').replace('(sigma 0)',''))
    ax.set_xticks([5,10,20,50])
    ax.set_ylim(-.035,1.22)
    ax.grid(alpha=.2);ax.set_axisbelow(True)
    ax.set_ylabel('Excess persistence (pp)',fontsize=7.5)
    ax.set_xlabel('Context bins',fontsize=7.5)
    ax.tick_params(labelsize=7)
    ax.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.30),
              frameon=False,fontsize=6.1,handlelength=1.6,columnspacing=.3)
    fig.subplots_adjust(left=.22,right=.98,top=.95,bottom=.37)
    _save(fig,'Figure_B_Context_Granularity_Compact')

def box(ax,x,y,w,h,lines,fontsize=10):
    rect=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.14,rounding_size=0.16',
                        facecolor='white',edgecolor='#4a4a4a',linewidth=1.3)
    ax.add_patch(rect)
    ax.text(x+w/2,y+h/2,lines,ha='center',va='center',fontsize=fontsize,linespacing=1.18)

def arrow(ax,x1,y1,x2,y2):
    a=FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=13,
                      lw=1.35,color='#484848',connectionstyle='arc3,rad=0')
    ax.add_patch(a)

def figure_C():
    """C: editable method diagram; source is this new vector drawing code."""
    fig,ax=plt.subplots(figsize=(14.3,3.2))
    ax.set_xlim(0,15.2);ax.set_ylim(0,3.3);ax.axis('off')
    box(ax,.2,1.03,3.12,1.25,'Labeled transaction histories\n+ model flags or scores',9.8)
    box(ax,3.83,1.03,3.32,1.25,'Prespecified audit window\n+ eligible entity exposure\n+ fixed FP flags',9.6)
    box(ax,7.92,2.0,3.0,1.0,'Observed recurrence\nP(obs)',9.7)
    box(ax,7.92,.16,3.0,1.15,'Conditional reference\nFixed FP count per stratum\n2,000 reallocations',9.3)
    box(ax,11.72,1.03,3.2,1.25,'Excess persistence\nΔ = P(obs) − P(ref)',10.0)
    arrow(ax,3.32,1.65,3.83,1.65)
    arrow(ax,7.15,1.65,7.52,1.65)
    arrow(ax,7.52,1.65,7.52,2.5)
    arrow(ax,7.52,2.5,7.92,2.5)
    arrow(ax,7.52,1.65,7.52,.73)
    arrow(ax,7.52,.73,7.92,.73)
    arrow(ax,10.92,2.5,11.36,2.5)
    arrow(ax,11.36,2.5,11.36,1.65)
    arrow(ax,10.92,.73,11.36,.73)
    arrow(ax,11.36,.73,11.36,1.65)
    arrow(ax,11.36,1.65,11.72,1.65)
    fig.subplots_adjust(left=.01,right=.99,bottom=.05,top=.96)
    _save(fig,'Figure_C_Minimal_Audit_Workflow')

def figure_D():
    """D: reimplementation of final compact, based on original comparison CSV."""
    d=_rq1(); d=d[(d.family=='RandomForest') & (d.seed.isin(['101','202']))].copy()
    d=d.set_index('seed').loc[['101','202']].reset_index()
    assert d['repeated_fp_entity_count'].tolist()==[23,28]
    assert np.allclose(d['excess_repeat_fp_percentage_points'].to_numpy(),
                       (d['observed_repeat_fp_proportion']-d['reference_expected_repeat_fp_proportion']).to_numpy()*100,atol=1e-10)
    fig=plt.figure(figsize=(9.32,2.43))
    gs=fig.add_gridspec(1,3,width_ratios=[1.28,1.27,1.06],wspace=.35)
    a,b,c=[fig.add_subplot(gs[0,i]) for i in range(3)]
    # panel a: compact numerical comparison, not a statistical test
    a.set_xlim(0,1);a.set_ylim(0,1);a.axis('off')
    a.set_title('(a) Conventional performance',weight='bold',loc='left',fontsize=8.4,pad=8)
    a.text(.02,.79,'Metric',weight='bold',fontsize=7.8)
    a.text(.55,.79,'RF 101',weight='bold',fontsize=7.8)
    a.text(.81,.79,'RF 202',weight='bold',fontsize=7.8)
    for y,name,col,fmt in [(0.58,'PR-AUC','pr_auc','{:.4f}'),
                           (0.40,'ROC-AUC','roc_auc','{:.4f}')]:
        a.text(.02,y,name,fontsize=7.6)
        for xpos,r in zip([.55,.81],d.itertuples(index=False)):
            a.text(xpos,y,fmt.format(getattr(r,col)),fontsize=7.5)
    a.text(.02,.19,'Matched legitimate-FP budget',weight='bold',fontsize=7.35)
    a.text(.02,.06,'5,895 flagged events each',fontsize=7.7)
    # panel b: diamond reference with horizontal interval, circle observation
    b.set_title('(b) Repeated flags',weight='bold',loc='left',fontsize=8.4,pad=8)
    ycoords=[1,0]; b.set_yticks(ycoords,['RF 101','RF 202'])
    for yy,r in zip(ycoords,d.itertuples(index=False)):
        lo=100*r.reference_interval_95_lower;hi=100*r.reference_interval_95_upper
        ref=100*r.reference_expected_repeat_fp_proportion; obs=100*r.observed_repeat_fp_proportion
        b.hlines(yy,lo,hi,color='#929292',lw=1.5,zorder=1)
        b.scatter([ref],[yy],marker='D',color='#6a6a6a',s=24,zorder=3)
        b.scatter([obs],[yy],color=COL['RF'],s=33,zorder=4)
        b.text(obs+.15,yy+.12,f'{int(r.repeated_fp_entity_count)}/627',fontsize=7.2)
    b.set_xlim(1.7,5.45);b.set_ylim(-.6,1.55)
    b.set_xlabel('Eligible entities (%)',fontsize=7.7)
    b.tick_params(labelsize=7)
    c.set_title('(c) Excess persistence',weight='bold',loc='left',fontsize=8.4,pad=8)
    c.barh(ycoords,d.excess_repeat_fp_percentage_points,color=COL['RF'],height=.52)
    c.set_yticks(ycoords,['RF 101','RF 202'])
    c.set_xlim(0,1.91);c.set_ylim(-.6,1.55)
    c.tick_params(labelsize=7)
    c.set_xlabel('Observed − reference (pp)',fontsize=7.4)
    for y,val in zip(ycoords,d.excess_repeat_fp_percentage_points):
        c.text(val+.05,y,f'+{val:.3f}',va='center',fontsize=7.3)
    fig.subplots_adjust(left=.035,right=.985,top=.78,bottom=.25)
    _save(fig,'Figure_D_FDH_RF_Model_Comparison')

def figure_E():
    """E: all 60 archived trained-model aggregate results, 20 per family."""
    d=pd.read_csv(DATA/'FDH_20_Seed_Postconfirmatory_Results.csv',dtype={'seed':'str'})
    assert len(d)==60 and d.groupby('family').size().to_dict()=={'LogisticRegression':20,'RandomForest':20,'LGBM-Base':20}
    assert d['eligible_entities'].eq(627).all() and d['k'].eq(5895).all()
    fig,(a,b)=plt.subplots(1,2,figsize=(9.1,3.45),gridspec_kw={'width_ratios':[1,1.05]})
    fam=[('LogisticRegression','LR'),('RandomForest','RF'),('LGBM-Base','LGBM-Base')]
    for raw,name in fam:
        ss=d[d.family==raw]
        a.scatter(ss.pr_auc,ss.excess_pp,s=23,color=COL[name],alpha=.90,edgecolor='white',linewidth=.25,label=name)
    a.set_title('(a) Similar PR-AUC can accompany varying recurrence',fontsize=8.4)
    a.set_xlabel('Transaction-level PR-AUC');a.set_ylabel('Excess persistence (pp)')
    a.grid(alpha=.17);a.set_axisbelow(True)
    a.legend(frameon=False,ncol=3,fontsize=7,loc='upper center')
    for x,(raw,name) in enumerate(fam):
        ss=d[d.family==raw].sort_values('seed')
        # fixed jitter based on ordered index to avoid implying any extra model variation
        jitter=np.linspace(-.13,.13,len(ss))
        b.scatter(x+jitter,ss.excess_pp,s=23,color=COL[name],alpha=.91,edgecolor='white',linewidth=.25)
        b.hlines(float(ss.excess_pp.median()),x-.28,x+.28,colors='#424242',lw=2)
    b.set_title('(b) Twenty predetermined seeds per procedure',fontsize=8.4)
    b.set_xticks([0,1,2],['LR','RF','LGBM-Base'])
    b.set_xlim(-.5,2.5)
    b.set_ylabel('Excess persistence (pp)')
    b.grid(axis='y',alpha=.17);b.set_axisbelow(True)
    lo=max(0,float(d.excess_pp.min())-.13);hi=float(d.excess_pp.max())+.25
    a.set_ylim(lo,hi);b.set_ylim(lo,hi)
    fig.subplots_adjust(left=.09,right=.99,top=.86,bottom=.20,wspace=.30)
    _save(fig,'Figure_E_FDH_20_Seed_Variability')

FIGS={'A':figure_A,'B':figure_B,'C':figure_C,'D':figure_D,'E':figure_E}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--figure',choices=['all',*FIGS],default='all')
    args=p.parse_args()
    for name,fun in FIGS.items():
        if args.figure=='all' or args.figure==name:
            fun();print('GENERATED',name)
    print('Output:',OUT)

if __name__=='__main__':main()
