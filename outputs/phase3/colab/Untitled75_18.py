
# ================================================================
# NATURE COMPUTATIONAL SCIENCE — SUPPLEMENTARY FIGURES S1–S12
# Revised computational-chemistry visual system | one Colab cell
#
# Vertical bars only. No rotated labels. No panel/overall titles.
# All text BLACK, normal weight. Muted grey/plum data palette.
# Only archived results; no training or new molecular generation.
# Outputs PDF, SVG, PNG, TIFF, and plotted-data CSVs.
# Set STAGES to any subset, e.g. [1,2,3] or [4,5,6].
# ================================================================
from pathlib import Path
import os, sys, json, re
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

if 'google.colab' in sys.modules:
    from google.colab import drive
    drive.mount('/content/drive', force_remount=False)

ROOT = Path(os.getenv('NCS_PROJECT_ROOT',
    '/content/drive/MyDrive/gen_CADD_data/druglike_CVAE_WGAN_motifseeded_MANUSCRIPT_FINAL'))
if not ROOT.exists():
    raise FileNotFoundError(f'Mount the correct Google Drive root: {ROOT}')
OUT = ROOT / 'NCS_SUPPLEMENTARY_CHEMISTRY_REVISED'
OUT.mkdir(parents=True, exist_ok=True)
STAGES = list(range(1,13))
QA = bool(int(os.getenv('NCS_FAST_QA','0')))

# Four cohesive data colors matching the muted main-manuscript family.
BLACK = '#000000'
PLUM = '#57485D'          # amortized MLP
MAUVE = '#85768A'         # optimized teacher
LILAC = '#AC9EAD'         # flow matching / control
GREY = '#A8A7AD'          # baseline
SILVER = '#D2CDD2'        # controls
INKLINE = '#BDB9C0'      # connecting lines
BRONZE = '#9C785D'        # exceptional contrast only
PALE = '#E9E6E9'
SEQUENTIAL = LinearSegmentedColormap.from_list('fig_seq', ['#FAF9FA','#D6CDD8','#88788F','#51425B'])
DIVERGING = LinearSegmentedColormap.from_list('fig_diff', ['#A98676','#EFEDEF','#57485D'])

mpl.rcParams.update({
    'font.family':'DejaVu Sans','font.size':9.5,'font.weight':'normal',
    'text.color':BLACK,'axes.labelcolor':BLACK,'axes.edgecolor':BLACK,
    'xtick.color':BLACK,'ytick.color':BLACK,'axes.labelweight':'normal',
    'axes.titleweight':'normal','axes.linewidth':0.8,
    'xtick.labelsize':8.4,'ytick.labelsize':8.6,'legend.fontsize':8.8,
    'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
    'figure.facecolor':'white','savefig.facecolor':'white',
    'axes.grid':False,'savefig.transparent':False,
})

AZA = ['aromatic_n','pyridine','pyrimidine','diazine','triazine','azole',
       'n_rich','strict_n_rich','n_rich_diazine','fused_aza']
AZASHORT = ['Arom.\nN','Pyridine','Pyrimidine','Diazine','Triazine','Azole',
            'N-rich','Strict\nN-rich','N-rich\ndiazine','Fused\naza']
OS = ['oxo_any_ring','oxo_aromatic_five','oxo_fused_aromatic','oxo_saturated_five',
      'oxo_saturated_six','oxo_dioxa_five','thio_any_ring','thio_aromatic_five',
      'thio_saturated_five','thio_saturated_six']
OSSHORT = ['O ring','O arom.\n5','O fused','O sat.\n5','O sat.\n6',
           'O dioxa\n5','S ring','S arom.\n5','S sat.\n5','S sat.\n6']
BASE='baseline_bank_std_jitter'; MLP='direct_residual_mlp'
CFM='residual_cfm_student'; TEACH='optimized_bank_jitter_teacher'
MEAN='target_mean_residual_control'; SHUF='within_target_shuffled_mlp'
OSTEACH='surrogate_optimized_teacher'
RANDOM=['random_norm_matched_7101','random_norm_matched_7102','random_norm_matched_7103']

DIR={
 'cond':'MULTIMOTIF_CONDITION_EXPANSION_V1_VALIDATION',
 'm21':'MULTIMOTIF_MODULE21_DIRECT_RESIDUAL_MLP_BASELINE_V1/seed_42',
 'step3':'MULTIMOTIF_STEP3_SHUFFLED_DECODER_CHEMICAL_ABLATION_V1',
 'latent':'NMI_FIGURE1_LATENT_AMORTIZATION_FINAL_MLP_V1/seed_42/TABLES',
 'fidelity':'NMI_FIGURE2_CHEMICAL_FIDELITY_FINAL_MLP_V1/seed_42/TABLES',
 'm25':'MULTIMOTIF_REINVENT4_RESIDUAL_MLP_SCALING_V2/SCALING_ANALYSIS_FINAL/TABLES',
 'osa':'MULTIMOTIF_STEP4A_OXO_THIO_DATASET_GATE_V1',
 'osb':'MULTIMOTIF_STEP4B_OXO_THIO_CONDITION_ADAPTATION_V1',
 'osd':'MULTIMOTIF_STEP4D_OXO_THIO_MODULE21_ALIGNED_V2',
 'ose':'MULTIMOTIF_STEP4E_CHEMBL37_FROZEN_EXTERNAL_EVALUATION_V1',
 'cvae':'MULTIMOTIF_CVAE_ONLY_PRODUCTION_V1/seed_42',
}
PROVENANCE={}
def source(group, name):
    path=ROOT / DIR[group] / name
    if not path.is_file():
        # The flat-folder fallback is useful when testing a copied data package.
        flat=ROOT/name
        if flat.is_file(): path=flat
        else:
            candidates=list((ROOT/DIR[group].split('/')[0]).rglob(name))
            if len(candidates)!=1:
                raise FileNotFoundError(f'Expected one locked {name} beneath {DIR[group]}; found {len(candidates)}')
            path=candidates[0]
    PROVENANCE[str(path.relative_to(ROOT))]=path.stat().st_size
    return path

def csv(group,name,cols=None):
    data=pd.read_csv(source(group,name))
    if cols:
        missing=set(cols)-set(data.columns)
        if missing: raise ValueError(f'{name}: missing {sorted(missing)}')
    return data

def axis(ax, grid=False):
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(direction='out',length=3.5,width=.65,colors=BLACK)
    if grid:
        ax.grid(axis='y',color=PALE,linewidth=.7,zorder=0)
        ax.set_axisbelow(True)

def panel(ax,letter):
    ax.text(-.045,1.018,letter,transform=ax.transAxes,ha='right',va='bottom',
            fontsize=11,fontweight='normal',color=BLACK)

def xlabel(ax,labels):
    ax.set_xticks(np.arange(len(labels)),labels,rotation=0,ha='center')
    ax.tick_params(axis='x',labelsize=8.1)

def colors_from(values):
    return [PLUM if v>=0 else GREY for v in values]

def matrix(ax,values,xlabels,ylabels,signed=False,fmt='.1f',annotations=True):
    v=np.asarray(values,float)
    if not np.isfinite(v).all():raise ValueError('Nonfinite values in heatmap')
    limit=max(float(np.max(abs(v))),.01)
    kwargs=dict(cmap=DIVERGING,norm=TwoSlopeNorm(vcenter=0,vmin=-limit,vmax=limit)) if signed else dict(cmap=SEQUENTIAL,vmin=0,vmax=max(float(np.max(v)),.01))
    im=ax.imshow(v,interpolation='none',aspect='auto',**kwargs)
    xlabel(ax,xlabels)
    ax.set_yticks(np.arange(len(ylabels)),ylabels,rotation=0)
    ax.tick_params(length=0)
    for spine in ax.spines.values():spine.set_visible(False)
    if annotations and v.size<=110:
        for i in range(v.shape[0]):
            for j in range(v.shape[1]):
                val=v[i,j]
                txt=f'{val:{fmt}}'
                rgb=np.array(im.cmap(im.norm(val))[:3]);lum=rgb @ np.array([.2126,.7152,.0722])
                ax.text(j,i,txt,ha='center',va='center',fontsize=7,color=BLACK,
                    bbox=({'facecolor':'white','edgecolor':'none','alpha':.82,'pad':.16} if lum<.44 else None))
    return im

def export(fig,num,caption,records=None):
    stem=OUT/f'FigS{num:02d}'
    fig.savefig(str(stem)+'.pdf',bbox_inches='tight',pad_inches=.12)
    fig.savefig(str(stem)+'.svg',bbox_inches='tight',pad_inches=.12)
    fig.savefig(str(stem)+'.png',dpi=130 if QA else 360,bbox_inches='tight',pad_inches=.12)
    if not QA:
        fig.savefig(str(stem)+'.tiff',dpi=600,bbox_inches='tight',pad_inches=.12,
                    pil_kwargs={'compression':'tiff_lzw'})
    (OUT/f'FigS{num:02d}_caption.txt').write_text(caption.strip()+'\n',encoding='utf-8')
    for k,d in (records or {}).items():d.to_csv(OUT/f'FigS{num:02d}_{k}.csv',index=False)
    if 'google.colab' in sys.modules:plt.show()
    plt.close(fig)
    print('Completed Figure S%02d'%num)

# ---- S1: Condition prevalence, directional overlap, source cardinality ----
if 1 in STAGES:
    counts=csv('cond','CONDITION_profile_motif_counts.csv', ['profile','split','motif','condition_rows_containing_motif'])
    overlaps=csv('cond','CONDITION_motif_hierarchy_audit.csv',['child_motif','parent_motif','implication_percent'])
    cards=csv('cond','CONDITION_cardinality_distribution.csv',['profile','split','condition_cardinality','rows'])
    train=counts.query('profile=="all10_singleton_v1" and split=="train"').set_index('motif').reindex(AZA)
    assert train.condition_rows_containing_motif.notna().all()
    M=np.eye(10)*100
    for i,a in enumerate(AZA):
        for j,b in enumerate(AZA):
            if i!=j:
                q=overlaps.query('child_motif==@a and parent_motif==@b')
                assert len(q)==1
                M[i,j]=q.implication_percent.iloc[0]
    card=cards.query('profile=="all10_multihot_v1"').groupby('condition_cardinality').rows.sum()
    fig=plt.figure(figsize=(16,11))
    gs=fig.add_gridspec(2,3,height_ratios=[.56,1],width_ratios=[1.2,1.2,.8],hspace=.48,wspace=.45,left=.09,right=.97,top=.94,bottom=.10)
    a=fig.add_subplot(gs[0,:]);b=fig.add_subplot(gs[1,:2]);c=fig.add_subplot(gs[1,2])
    x=np.arange(10)
    a.bar(x,train.condition_rows_containing_motif.to_numpy(float),width=.61,color=PLUM,zorder=2)
    xlabel(a,AZASHORT);a.set_ylabel('Conditioned training rows');axis(a,True);panel(a,'a')
    img=matrix(b,M,AZASHORT,AZASHORT,fmt='.0f',annotations=True)
    b.set_xlabel('Parent motif class');b.set_ylabel('Child motif class');panel(b,'b')
    fig.colorbar(img,ax=b,fraction=.025,pad=.02,label='P(parent | child) (%)')
    c.bar(card.index.to_numpy(),card.to_numpy(),width=.70,color=MAUVE)
    c.set_xticks(card.index.to_numpy());c.set_xlabel('Motif labels per source molecule');c.set_ylabel('Source molecules')
    c.ticklabel_format(axis='y',style='sci',scilimits=(3,3));axis(c,True);panel(c,'c')
    export(fig,1,'The original source has overlapping motif definitions. The selected production CVAE was trained with one-hot target conditions; source-label cardinality does not imply training on mixed multi-hot requests.',{'motif_training':train.reset_index(),'directional_overlap':overlaps,'cardinality':card.reset_index()})

# ---- S2: representative actual qualified structures, two per class ----
if 2 in STAGES:
    try:
        from rdkit import Chem, DataStructs
        from rdkit.Chem import Draw,rdFingerprintGenerator,rdMolDescriptors
    except ImportError as exc:
        raise ImportError('Colab: run !pip -q install rdkit, then rerun.') from exc
    d=csv('m21','MODULE21_TEST_ALL_METHODS_MATCHED_ATTEMPTS.csv.gz', ['method','target','smiles','unique_tier3','tier1','qed'])
    q=d.loc[(d.method==MLP)&(d.unique_tier3==1)&(d.tier1==1)].dropna(subset=['smiles','qed'])
    assert len(q)>=9000
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    selected=[];used=set();structures=[]
    for target in AZA:
        cand=[]
        sub=q[q.target==target].copy()
        sub['sortkey']=(pd.to_numeric(sub.qed)-.68).abs()
        for row in sub.sort_values(['sortkey','smiles']).head(700).itertuples():
            if row.smiles in used:continue
            mol=Chem.MolFromSmiles(str(row.smiles))
            if (mol and 10<=mol.GetNumHeavyAtoms()<=34
                and rdMolDescriptors.CalcNumBridgeheadAtoms(mol)==0
                and rdMolDescriptors.CalcNumSpiroAtoms(mol)==0
                and max((len(r) for r in mol.GetRingInfo().AtomRings()),default=0)<=8):
                cand.append((str(row.smiles),mol,float(row.qed),gen.GetFingerprint(mol)))
        if len(cand)<2:raise ValueError('Insufficient qualified molecules for '+target)
        first=cand[0];second=max(cand[1:],key=lambda x:(1-DataStructs.TanimotoSimilarity(x[3],first[3]),-abs(x[2]-.68)))
        for slot,item in enumerate([first,second],1):
            used.add(item[0]);structures.append(item[1]);selected.append({'target':target,'example':slot,'smiles':item[0],'qed':item[2]})
    fig,ax=plt.subplots(10,2,figsize=(11,18.5))
    for i,mol in enumerate(structures):
        target=AZA[i//2]
        image=Draw.MolToImage(mol,size=(820,415),kekulize=True)
        axi=ax[i//2,i%2];axi.imshow(image,interpolation='lanczos');axi.axis('off')
        if i%2==0:axi.text(-.035,.52,AZASHORT[i//2].replace('\n',' '),transform=axi.transAxes,ha='right',va='center',fontsize=10,color=BLACK)
    fig.subplots_adjust(left=.16,right=.99,top=.99,bottom=.01,hspace=.02,wspace=.04)
    export(fig,2,'Two actual unique strict Tier-3 molecules per requested motif, selected from the locked MLP attempt record using a fixed QED-centered, fingerprint-diversity display rule. Examples are illustrative, not randomly sampled. The supplied condition is one-hot per generated molecule.',{'selected_molecules':pd.DataFrame(selected)})

# ---- S3: motif quality, product yield, and QED ----
if 3 in STAGES:
    d=csv('step3','SIX_METHODS_PER_TARGET.csv',['method','target','attempts','valid_pct','requested_hit_pct','unique_tier3_pct','mean_qed_valid'])
    p=d[d.method.isin([BASE,MLP])].set_index(['method','target'])
    base=p.loc[BASE].reindex(AZA);mlp=p.loc[MLP].reindex(AZA)
    assert base.attempts.eq(5000).all() and mlp.attempts.eq(5000).all()
    fig=plt.figure(figsize=(16,10));gs=fig.add_gridspec(2,2,height_ratios=[1,.9],hspace=.38,wspace=.27,left=.085,right=.96,top=.95,bottom=.09)
    a=fig.add_subplot(gs[0,:]);b=fig.add_subplot(gs[1,0]);c=fig.add_subplot(gs[1,1]);x=np.arange(10)
    a.bar(x-.20,base.unique_tier3_pct,width=.37,color=GREY,label='Unoptimized',zorder=2)
    a.bar(x+.20,mlp.unique_tier3_pct,width=.37,color=PLUM,label='Direct MLP',zorder=2)
    xlabel(a,AZASHORT);a.set_ylabel('Unique strict Tier-3 yield (%)');a.legend(frameon=False,ncol=2);axis(a,True);panel(a,'a')
    b.scatter(base.requested_hit_pct,base.unique_tier3_pct,s=40,color=GREY,label='Unoptimized',zorder=3)
    b.scatter(mlp.requested_hit_pct,mlp.unique_tier3_pct,s=40,color=PLUM,label='Direct MLP',zorder=3)
    for target in AZA:
        b.plot([base.loc[target,'requested_hit_pct'],mlp.loc[target,'requested_hit_pct']],
               [base.loc[target,'unique_tier3_pct'],mlp.loc[target,'unique_tier3_pct']],color=INKLINE,lw=.9,zorder=1)
    b.set_xlabel('Requested-motif success (%)');b.set_ylabel('Unique strict Tier-3 yield (%)')
    b.legend(frameon=False);axis(b,True);panel(b,'b')
    c.plot(x,base.mean_qed_valid,'o-',color=GREY,lw=1.2,markersize=4.5,label='Unoptimized')
    c.plot(x,mlp.mean_qed_valid,'o-',color=PLUM,lw=1.2,markersize=4.5,label='Direct MLP')
    xlabel(c,AZASHORT);c.set_ylabel('Mean QED among valid molecules');c.legend(frameon=False);axis(c,True);panel(c,'c')
    export(fig,3,'Matched 5,000 attempts per requested target. Tier-3 yield is within-target unique qualified products per attempt; classes overlap and QED is a computed drug-likeness descriptor.',{'source':d})

# ---- S4: native 128D latent-point recovery ----
if 4 in STAGES:
    d=csv('latent','FIG1_LATENT_AMORTIZATION_PER_ATTEMPT.csv.gz', ['target','mlp_vs_teacher_endpoint_rmse','teacher_correction_rms','teacher_mlp_correction_cosine','teacher_direction_projection_recovery'])
    assert len(d)==50000 and set(d.target)==set(AZA)
    assert np.isclose(d.mlp_vs_teacher_endpoint_rmse.mean(),.03090093,atol=3e-6)
    fig=plt.figure(figsize=(16,9.5));gs=fig.add_gridspec(2,2,height_ratios=[1,.8],left=.10,right=.94,top=.95,bottom=.105,wspace=.33,hspace=.44)
    a=fig.add_subplot(gs[0,:]);b=fig.add_subplot(gs[1,0]);c=fig.add_subplot(gs[1,1])
    arrays=[d.loc[d.target==x,'mlp_vs_teacher_endpoint_rmse'].to_numpy(float) for x in AZA]
    bp=a.boxplot(arrays,patch_artist=True,showfliers=False,widths=.56,medianprops={'color':BLACK,'linewidth':1.2},positions=np.arange(10))
    for patch in bp['boxes']:patch.set(facecolor=MAUVE,edgecolor=PLUM,alpha=.75)
    for item in bp['whiskers']+bp['caps']:item.set(color=GREY)
    xlabel(a,AZASHORT);a.set_ylabel('Teacher–MLP endpoint RMSE (128D)');axis(a,True);panel(a,'a')
    inds=np.random.default_rng(42).choice(len(d),9000,replace=False)
    hb=b.hexbin(d.teacher_correction_rms.to_numpy()[inds],d.mlp_vs_teacher_endpoint_rmse.to_numpy()[inds],gridsize=42,mincnt=2,bins='log',cmap=SEQUENTIAL,linewidths=0)
    b.set_xlabel('Teacher correction RMS');b.set_ylabel('Teacher–MLP endpoint RMSE');axis(b);panel(b,'b')
    fig.colorbar(hb,ax=b,fraction=.045,pad=.02,label='Pair density (log count)')
    s=d.groupby('target').teacher_mlp_correction_cosine.quantile([.25,.5,.75]).unstack().reindex(AZA)
    x=np.arange(10);v=s[.5].values
    c.errorbar(x,v,yerr=[v-s[.25].values,s[.75].values-v],fmt='o-',markersize=4.5,lw=1.0,capsize=3,color=PLUM,ecolor=MAUVE)
    xlabel(c,AZASHORT);c.set_ylabel('Teacher–MLP correction cosine');axis(c,True);panel(c,'c')
    export(fig,4,'Held-out native-latent evaluation of 50,000 teacher–MLP pairs. The archived endpoint-RMSE contract yields a 0.03090 mean. Boxplots omit visual fliers; the density panel uses a fixed 9,000-pair display sample. This is not dimensionality-reduced projection.',{'latent_per_attempt':d,'cosine_by_target':s.reset_index()})

# ---- S5: chemical fidelity of amortized endpoints ----
if 5 in STAGES:
    d=csv('fidelity','FIG2_TARGET_FIDELITY_MATRIX.csv',['target','exact_molecule_identity','same_murcko_scaffold','same_generic_scaffold','morgan_tanimoto','requested_success_agreement'])
    conf=csv('fidelity','FIG2_OVERALL_FIDELITY_BOOTSTRAP_CI.csv',['metric','macro_mean_percent','ci95_low_percent','ci95_high_percent'])
    metrics=['exact_molecule_identity','same_murcko_scaffold','same_generic_scaffold','morgan_tanimoto','requested_success_agreement']
    labels=['Exact\nmolecule','Murcko\nscaffold','Generic\nscaffold','Morgan\nsimilarity','Motif-hit\nagreement']
    v=(d.set_index('target').reindex(AZA)[metrics]*100)
    ci=conf.set_index('metric').reindex(metrics)
    fig=plt.figure(figsize=(14,10));gs=fig.add_gridspec(2,1,height_ratios=[1.5,.72],hspace=.48,left=.18,right=.91,top=.94,bottom=.09)
    a=fig.add_subplot(gs[0]);b=fig.add_subplot(gs[1]);img=matrix(a,v.values,labels,AZASHORT,fmt='.1f')
    a.set_ylabel('Requested motif class');fig.colorbar(img,ax=a,fraction=.023,pad=.02,label='Teacher–student agreement (%)');panel(a,'a')
    x=np.arange(5);means=ci.macro_mean_percent.to_numpy(float)
    b.errorbar(x,means,yerr=[means-ci.ci95_low_percent.to_numpy(float),ci.ci95_high_percent.to_numpy(float)-means],fmt='o',markersize=6,color=PLUM,ecolor=BLACK,capsize=3)
    xlabel(b,labels);b.set_ylim(70,100.8);b.set_ylabel('Macro agreement (%)');axis(b,True);panel(b,'b')
    export(fig,5,'Decoded fidelity on 49,997 matched teacher–MLP pairs. Morgan similarity is mean Tanimoto × 100, not an identity rate. Intervals are archived pair-bootstrap 95% confidence intervals.',{'target_fidelity':d,'bootstrap':conf})

# ---- S6: paired negative controls, 10 motifs ----
if 6 in STAGES:
    d=csv('step3','SIX_METHODS_PER_TARGET.csv',['method','target','attempts','unique_tier3_n'])
    assert d.attempts.eq(5000).all()
    piv=d.pivot(index='target',columns='method',values='unique_tier3_n').reindex(AZA)/50
    comps=[MEAN,SHUF,CFM,TEACH,MLP]
    delta=piv[comps].sub(piv[BASE],axis=0)
    fig=plt.figure(figsize=(15,10));gs=fig.add_gridspec(2,1,height_ratios=[1.45,.8],hspace=.43,left=.155,right=.94,top=.94,bottom=.10)
    a=fig.add_subplot(gs[0]);b=fig.add_subplot(gs[1])
    lab=['Target\nmean','Shuffled\nMLP','Residual\nCFM','Teacher','Direct\nMLP']
    img=matrix(a,delta.values,lab,AZASHORT,signed=True,fmt='+.2f');fig.colorbar(img,ax=a,fraction=.023,pad=.02,label='Change vs baseline (percentage points)');panel(a,'a')
    refs=[BASE,MEAN,SHUF,CFM,TEACH];rng=np.random.default_rng(2026)
    rows=[]
    for i,ref in enumerate(refs):
        diff=(piv[MLP]-piv[ref]).to_numpy(float)
        boots=diff[rng.integers(0,10,size=(10000,10))].mean(axis=1)
        lo,hi=np.quantile(boots,[.025,.975]);mu=diff.mean()
        b.plot([i,i],[lo,hi],color=MAUVE,lw=2.4);b.scatter(i,mu,color=PLUM,s=56,zorder=3)
        rows.append({'reference':ref,'mean_gain_pp':mu,'bootstrap_ci_low':lo,'bootstrap_ci_high':hi})
    b.axhline(0,color=BLACK,lw=.8,ls=':');xlabel(b,['Baseline','Target\nmean','Shuffled\nMLP','Residual\nCFM','Teacher'])
    b.set_ylabel('Direct MLP advantage (pp; 95% CI)');axis(b,True);panel(b,'b')
    assert np.isclose(rows[0]['mean_gain_pp'],1.224)
    export(fig,6,'Paired ten-target contrasts under identical 5,000-attempt budgets. Intervals bootstrap related target conditions, which overlap chemically; they are not variation across independently retrained models.',{'per_target':d,'comparisons':pd.DataFrame(rows)})

# ---- S7: latent and generation cost measured separately ----
if 7 in STAGES:
    p=csv('m21','MODULE21_LATENT_INFERENCE_PROFILING_SUMMARY.csv',['method','n_molecules','median_molecules_per_second'])
    s=csv('m25','MODULE25_FINAL_METHOD_BUDGET_SUMMARY.csv',['method_label','total_budget','wall_seconds_mean','attempts_per_second_mean'])
    fits=csv('m25','MODULE25_FINAL_SCALING_FITS.csv',['method_label','linear_intercept_seconds','linear_seconds_per_attempt'])
    fig,ax=plt.subplots(1,3,figsize=(16,5.2))
    for method,color,label in [(MLP,PLUM,'Direct MLP'),(CFM,MAUVE,'Residual CFM')]:
        q=p[p.method==method].sort_values('n_molecules')
        ax[0].plot(q.n_molecules,q.median_molecules_per_second/1e6,'o-',color=color,lw=1.5,markersize=5,label=label)
    ax[0].set_xscale('log');ax[0].set_xticks([100,1000,10000,50000],['100','1k','10k','50k']);ax[0].set_xlabel('Latent batch size');ax[0].set_ylabel('Million latent vectors s⁻¹');ax[0].legend(frameon=False);axis(ax[0],True);panel(ax[0],'a')
    for method,color in [('Residual MLP',PLUM),('REINVENT4',GREY)]:
        q=s[s.method_label==method].sort_values('total_budget');fit=fits[fits.method_label==method].iloc[0]
        resid=q.wall_seconds_mean-(fit.linear_intercept_seconds+fit.linear_seconds_per_attempt*q.total_budget)
        ax[1].plot(q.total_budget/1000,resid,'o-',color=color,label=method,lw=1.4,markersize=5)
        ax[2].plot(q.total_budget/1000,q.attempts_per_second_mean,'o-',color=color,label=method,lw=1.4,markersize=5)
    ax[1].axhline(0,color=BLACK,lw=.8);ax[1].set_xlabel('Attempts per motif (thousands)');ax[1].set_ylabel('Wall-time fit residual (s)');ax[1].legend(frameon=False);axis(ax[1],True);panel(ax[1],'b')
    ax[2].set_xlabel('Attempts per motif (thousands)');ax[2].set_ylabel('Online attempts s⁻¹');ax[2].legend(frameon=False);axis(ax[2],True);panel(ax[2],'c')
    fig.tight_layout(w_pad=2.4)
    export(fig,7,'Panel a is network-only latent inference, panels b–c are online generation. Linear residuals refer only to four measured budgets; preprocessing, offline training and subsequent chemistry scoring are not included in the same timers.',{'latent':p,'generation':s,'fits':fits})

# ---- S8: matched per-target generation against REINVENT4 ----
if 8 in STAGES:
    d=csv('m25','MODULE25_FINAL_PER_TARGET_SCALING.csv',['method_label','target','total_budget','unique_tier3_per_1000_attempts','wall_seconds','unique_tier3_per_hour'])
    q=d[d.total_budget==5000];m=q[q.method_label=='Residual MLP'].set_index('target').reindex(AZA)
    r=q[q.method_label=='REINVENT4'].set_index('target').reindex(AZA)
    assert m.wall_seconds.notna().all() and r.wall_seconds.notna().all()
    fig=plt.figure(figsize=(16,10));gs=fig.add_gridspec(2,2,height_ratios=[1.12,.92],left=.08,right=.965,top=.94,bottom=.095,hspace=.44,wspace=.35)
    a=fig.add_subplot(gs[0,:]);b=fig.add_subplot(gs[1,0]);c=fig.add_subplot(gs[1,1]);x=np.arange(10)
    a.bar(x-.19,m.unique_tier3_per_1000_attempts,width=.36,color=PLUM,label='Direct MLP')
    a.bar(x+.19,r.unique_tier3_per_1000_attempts,width=.36,color=GREY,label='REINVENT4')
    xlabel(a,AZASHORT);a.set_ylabel('Unique Tier-3 per 1,000 nominal calls');a.legend(frameon=False,ncol=2);axis(a,True);panel(a,'a')
    b.scatter(m.unique_tier3_per_1000_attempts,m.unique_tier3_per_hour/60,s=60,color=PLUM,label='Direct MLP')
    b.scatter(r.unique_tier3_per_1000_attempts,r.unique_tier3_per_hour/60,s=60,color=GREY,label='REINVENT4')
    b.set_xlabel('Unique Tier-3 per 1,000 calls');b.set_ylabel('Unique Tier-3 per online min');b.legend(frameon=False);axis(b,True);panel(b,'b')
    c.plot(x,r.wall_seconds.to_numpy()/m.wall_seconds.to_numpy(),'o-',color=PLUM,lw=1.4,markersize=5)
    c.axhline(1,color=BLACK,lw=.75,ls=':');xlabel(c,AZASHORT)
    c.set_ylabel('REINVENT4 / MLP online wall time');axis(c,True);panel(c,'c')
    export(fig,8,'Module 25 matched online budget (5,000 nominal calls per target; seed 42). REINVENT4 allocates online calls to adaptation and final sampling whereas CVAE–MLP directly samples. The separate three-seed comparison is not combined into this dataset.',{'per_target_5000':q})

# ---- S9: O/S class support and external scaffold availability ----
if 9 in STAGES:
    a0=csv('osa','STEP4A_TARGET_SUPPORT.csv',['target','train','validation','test','train_test_scaffold_overlap'])
    b0=csv('osb','STEP4B_GENERIC_SCAFFOLD_COVERAGE.csv',['target','generic_scaffold_disjoint','selected_generic_anchors'])
    a0=a0.set_index('target').reindex(OS);b0=b0.set_index('target').reindex(OS)
    assert (a0.train_test_scaffold_overlap==0).all()
    fig,ax=plt.subplots(1,2,figsize=(16,6.5));x=np.arange(10)
    for col,color,shift in [('train',PLUM,-.24),('validation',MAUVE,0),('test',GREY,.24)]:
        ax[0].bar(x+shift,a0[col],width=.23,color=color,label=col.capitalize())
    xlabel(ax[0],OSSHORT);ax[0].set_yscale('log');ax[0].set_ylabel('Labeled molecules (log scale)');ax[0].legend(frameon=False,ncol=3);axis(ax[0]);panel(ax[0],'a')
    ax[1].scatter(b0.generic_scaffold_disjoint,b0.selected_generic_anchors,color=PLUM,s=58)
    ax[1].plot([100,100000],[100,100000],ls=':',color=GREY,lw=1)
    for t in ['thio_saturated_five','thio_saturated_six']:
        ax[1].annotate('S sat. '+('5' if t.endswith('five') else '6'),
            (b0.loc[t,'generic_scaffold_disjoint'],b0.loc[t,'selected_generic_anchors']),
            xytext=(7,5),textcoords='offset points',fontsize=8,color=BLACK)
    ax[1].set_xscale('log');ax[1].set_yscale('log');ax[1].set_xlabel('Available disjoint generic scaffolds');ax[1].set_ylabel('Selected distinct external anchors');axis(ax[1]);panel(ax[1],'b')
    fig.tight_layout(w_pad=2.8)
    export(fig,9,'The O/S source cohort was partitioned without generic scaffold overlap; all ten target classes passed the source-support gate. Sulfur saturated ring conditions have smaller independent external scaffold reservoirs.',{'os_support':a0.reset_index(),'external_coverage':b0.reset_index()})

# ---- S10: O/S ZINC within-domain controls ----
if 10 in STAGES:
    d=csv('osd','STEP4D_ZINC_HELDOUT_METHOD_TARGET.csv',['method','target','attempts','unique_tier3_pct'])
    p=d.pivot(index='target',columns='method',values='unique_tier3_pct').reindex(OS)
    names=[MEAN,SHUF,OSTEACH,MLP]+RANDOM
    for col in names+[BASE]:assert col in p.columns,col
    effects=p[names].sub(p[BASE],axis=0)
    fig=plt.figure(figsize=(16,9.5));gs=fig.add_gridspec(2,1,height_ratios=[1.3,.75],left=.16,right=.94,top=.95,bottom=.1,hspace=.43)
    a=fig.add_subplot(gs[0]);b=fig.add_subplot(gs[1]);lab=['Mean','Shuffled','Teacher','Direct\nMLP','Random\n7101','Random\n7102','Random\n7103']
    img=matrix(a,effects.values,lab,OSSHORT,signed=True,fmt='+.1f');fig.colorbar(img,ax=a,fraction=.025,pad=.018,label='Change vs baseline (pp)');panel(a,'a')
    z=(p[MLP]-p[RANDOM].mean(axis=1)).to_numpy(float);x=np.arange(10)
    b.bar(x,z,color=colors_from(z),width=.64);b.axhline(0,color=BLACK,lw=.75)
    xlabel(b,OSSHORT);b.set_ylabel('Direct MLP − random mean (pp)');axis(b,True);panel(b,'b')
    export(fig,10,'Held-out adapted-domain O/S evaluation on ZINC. Norm-matched random perturbations and chemically distinct categories are retained; the model was adapted, not transferred zero-shot.',{'source':d,'baseline_effects':effects.reset_index()})

# ---- S11: ChEMBL37 O/S independent scaffold cohort ----
if 11 in STAGES:
    d=csv('ose','STEP4E_CHEMBL37_STRICT_EXTERNAL_PER_TARGET.csv',['method','target','attempts','unique_tier3_pct'])
    cov=csv('osb','STEP4B_GENERIC_SCAFFOLD_COVERAGE.csv',['target','selected_generic_anchors'])
    p=d.pivot(index='target',columns='method',values='unique_tier3_pct').reindex(OS)
    c=cov.set_index('target').reindex(OS)
    diff=(p[MLP]-p[RANDOM].mean(axis=1));assert np.isclose(diff.mean(),.0693333333333,atol=1e-5)
    assert np.isclose((p[MLP]-p[BASE]).mean(),.210)
    fig=plt.figure(figsize=(16,10));gs=fig.add_gridspec(2,2,height_ratios=[1.05,.95],left=.09,right=.96,top=.94,bottom=.105,hspace=.46,wspace=.34)
    a=fig.add_subplot(gs[0,:]);b=fig.add_subplot(gs[1,0]);cc=fig.add_subplot(gs[1,1]);x=np.arange(10)
    for method,color,shift,label in [(BASE,GREY,-.25,'Unoptimized'),(MLP,PLUM,0,'Direct MLP'),(OSTEACH,MAUVE,.25,'Teacher')]:
        a.bar(x+shift,p[method].to_numpy(float),width=.24,color=color,label=label)
    xlabel(a,OSSHORT);a.set_yscale('log');a.set_ylim(.1,100);a.set_ylabel('External unique strict Tier-3 yield (%; log)');a.legend(frameon=False,ncol=3);axis(a,True);panel(a,'a')
    b.scatter(c.selected_generic_anchors,diff,color=PLUM,s=57)
    b.axhline(0,color=BLACK,lw=.75)
    for t in ['thio_saturated_five','thio_saturated_six']:
        b.annotate('S sat. '+('5' if t.endswith('five') else '6'),(c.loc[t,'selected_generic_anchors'],diff.loc[t]),
                   xytext=(7,3),textcoords='offset points',fontsize=8,color=BLACK)
    b.set_xlabel('Unique source-disjoint external anchors');b.set_ylabel('MLP − random mean (pp)');axis(b,True);panel(b,'b')
    cc.plot(x,(p[MLP]-p[BASE]).to_numpy(float),'o-',color=PLUM,label='Against baseline',lw=1.25)
    cc.plot(x,diff.to_numpy(float),'s-',color=MAUVE,label='Against random mean',lw=1.25)
    cc.axhline(0,color=BLACK,lw=.75);xlabel(cc,OSSHORT);cc.set_ylabel('External yield difference (pp)');cc.legend(frameon=False);axis(cc,True);panel(cc,'c')
    export(fig,11,'ChEMBL37 generic-scaffold-disjoint test. MLP improvements over baseline (+0.210 pp, p=0.127) and norm-matched random (+0.069 pp, p=0.584) are exploratory and statistically inconclusive. Rare sulfur categories reuse a limited anchor reservoir. Panel a uses a logarithmic ordinate to display all ten class yields.',{'external':d,'anchor_reservoir':cov})

# ---- S12: training/validation diagnostics (audit belongs in a table) ----
if 12 in STAGES:
    c=csv('cvae','CVAE_ONLY_training_history.csv',['epoch','train_total_loss','validation_total_loss','train_motif_loss','validation_motif_loss'])
    o=csv('osb','STEP4B_TRAINING_HISTORY.csv',['epoch','train_objective','val_macro_objective','val_macro_reconstruction','val_macro_motif_bce'])
    fig,ax=plt.subplots(1,3,figsize=(16,5.5))
    ax[0].plot(c.epoch,c.train_total_loss,color=GREY,lw=1.1,label='Train')
    ax[0].plot(c.epoch,c.validation_total_loss,color=PLUM,lw=1.4,label='Validation')
    ax[0].set_xlabel('CVAE training epoch');ax[0].set_ylabel('Composite training objective');ax[0].legend(frameon=False);axis(ax[0]);panel(ax[0],'a')
    ax[1].plot(c.epoch,c.train_motif_loss,color=GREY,lw=1.1,label='Train')
    ax[1].plot(c.epoch,c.validation_motif_loss,color=PLUM,lw=1.4,label='Validation')
    ax[1].set_xlabel('CVAE training epoch');ax[1].set_ylabel('Auxiliary motif loss');ax[1].legend(frameon=False);axis(ax[1]);panel(ax[1],'b')
    ax[2].plot(o.epoch,o.train_objective,color=GREY,lw=1.1,label='Train')
    ax[2].plot(o.epoch,o.val_macro_objective,color=PLUM,lw=1.4,label='Validation')
    ax[2].set_xlabel('O/S adaptation epoch');ax[2].set_ylabel('Adaptation objective');ax[2].legend(frameon=False);axis(ax[2]);panel(ax[2],'c')
    fig.tight_layout(w_pad=2.5)
    export(fig,12,'Original ten-condition CVAE and later oxygen/sulfur model adaptation. Each panel plots the objective saved in the executed training history; the loss weights and validation definitions differ between models. The 192/200 decoder audit should appear in a supplementary reproducibility table rather than as an uninformative bar plot.',{'aza_training':c,'os_adaptation':o})

(OUT/'DATA_PROVENANCE.txt').write_text('\n'.join(f'{k} | {v} bytes' for k,v in sorted(PROVENANCE.items()))+'\n',encoding='utf-8')
print('Finished stages:',STAGES,'\nOutput:',OUT)
