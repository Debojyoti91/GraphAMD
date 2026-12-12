# =============================================================================
# STEP 4E — FINAL CHemBL37 O/S EXTERNAL EVALUATION (ONE COLAB CELL)
# FINAL FROZEN GENERATOR + STUDENT, NO TRAINING/TUNING
# 5,000 MATCHED ATTEMPTS × 10 MOTIFS × 8 METHODS
# Strict original-ZINC GENERIC-SCAFFOLD-DISJOINT ChEMBL37 input anchors.
# Decoder, novelty reference, chemical conditions, and corrections are frozen.
# Resumable per-target optimized latents and per-method/target decodes.
# =============================================================================
from __future__ import annotations
import os, sys, json, hashlib, itertools, gzip, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem.Scaffolds import MurckoScaffold
from google.colab import drive
from IPython.display import display
RDLogger.DisableLog('rdApp.*')

ROOT=Path('/content/drive/MyDrive/gen_CADD_data/druglike_CVAE_WGAN_motifseeded_MANUSCRIPT_FINAL')
if not ROOT.is_dir():drive.mount('/content/drive')
assert ROOT.is_dir(), f'Missing project: {ROOT}'
LIB=ROOT/'MULTIMOTIF_GENERATOR_PACKAGE/src'
sys.path.insert(0,str(LIB))
from multimotif_generator import preprocessing,patched_decoder,decoder_calibration
C=ROOT/'MULTIMOTIF_STEP4C_OXO_THIO_MODULE14_ALIGNED_V2'
D=ROOT/'MULTIMOTIF_STEP4D_OXO_THIO_MODULE21_ALIGNED_V2'
B=ROOT/'MULTIMOTIF_STEP4B_OXO_THIO_CONDITION_ADAPTATION_V1'
assert (C/'STEP4_V2_COMMON.py').is_file()
sys.path.insert(0,str(C))
import STEP4_V2_COMMON as H
OUT=ROOT/'MULTIMOTIF_STEP4E_CHEMBL37_FROZEN_EXTERNAL_EVALUATION_V1'
OUT.mkdir(parents=True,exist_ok=True)
CACHE=OUT/'FROZEN_LATENT_CACHES';CACHE.mkdir(exist_ok=True)
DECODE=OUT/'DECODED_TARGET_CHUNKS';DECODE.mkdir(exist_ok=True)

SEED=42; LATENT=128; N=5000; CAP=.10; JITTER=.15
METHODS=('baseline_bank_std_jitter','surrogate_optimized_teacher','direct_residual_mlp',
         'within_target_shuffled_mlp','target_mean_residual_control',
         'random_norm_matched_7101','random_norm_matched_7102','random_norm_matched_7103')
RANDOM_SEEDS=(7101,7102,7103)
assert torch.cuda.is_available(), 'Enable GPU runtime.'
DEV=torch.device('cuda')
random.seed(SEED); np.random.seed(SEED)
torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)

# --- Hashes and atomic writes -----------------------------------------------
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for block in iter(lambda:f.read(2**22),b''):h.update(block)
 return h.hexdigest()
def atomic_json(obj,path):
 tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n');os.replace(tmp,path)
def atomic_csv(df,path):
 tmp=path.with_name(path.name+'.tmp');df.to_csv(tmp,index=False,compression='gzip' if path.suffix=='.gz' else None);os.replace(tmp,path)
def atomic_npz(path,**kw):
 tmp=path.with_name(path.name+'.tmp')
 with open(tmp,'wb') as f:np.savez_compressed(f,**kw)
 os.replace(tmp,path)
def load_npz(path):
 with np.load(path,allow_pickle=False) as obj:return {k:obj[k].copy() for k in obj.files}
def lock_file(path,obj):
 if path.exists():assert json.loads(path.read_text())==obj, 'Inputs/protocol changed; do not reuse output directory.'
 else:atomic_json(obj,path)

# --- Require existing frozen selections -------------------------------------
paths={
 'external_registry':B/'STEP4B_SEALED_EXTERNAL_ANCHORS.csv.gz',
 'adapted_cvae':H.B_CKPT,
 'source':H.SRC,
 'teacher_pretest':C/'STEP4C_TEACHER_PRETEST_LOCK.json',
 'teacher_protocol':C/'STEP4C_PROTOCOL_LOCK.json',
 'teacher_norm':C/'STEP4C_RANKER_BANK_NORMALIZATION.npz',
 'student_pretest':D/'STEP4D_STUDENT_PRETEST_LOCK.json',
 'student_protocol':D/'STEP4D_PROTOCOL_LOCK.json',
 'student_norm':D/'STEP4D_TRAIN_BASE_NORMALIZATION.npz',
 'student_alphas':D/'STEP4D_VALIDATION_ALPHA_LOCK.json',
 'student_train_pairs':C/'STEP4C_TRAIN_TEACHER_PAIRS.npz',
 'student':D/'MODELS/direct_residual_mlp_BEST.pt',
 'shuffled':D/'MODELS/within_target_shuffled_mlp_BEST.pt',
 'scaffold_reference':C/'SOURCE_TYPED_SCAFFOLDS.txt.gz',
 'common_helper':C/'STEP4_V2_COMMON.py',
 'teacher_ranker_0':C/'RANKERS/RANKER_00.pt',
 'teacher_ranker_1':C/'RANKERS/RANKER_01.pt',
 'teacher_ranker_2':C/'RANKERS/RANKER_02.pt',
}
for key,p in paths.items():assert p.is_file(),f'Missing {key}: {p}'
assert sha(paths['source'])==H.SOURCE_SHA
assert sha(paths['adapted_cvae'])==json.loads(H.B_SUM.read_text())['adapted_cvae_sha256']
cl=json.loads(paths['teacher_pretest'].read_text())
dl=json.loads(paths['student_pretest'].read_text())
assert cl['test_not_used_for_any_choice'] and cl['chembl_not_used']
assert dl['test_used_for_selection'] is False and dl['chembl_accessed'] is False
assert dl['4C_teacher_lock_sha256']==sha(paths['teacher_pretest'])
assert cl['protocol_sha256']==sha(paths['teacher_protocol'])
assert dl['4D_protocol_sha256']==sha(paths['student_protocol'])
assert cl['normalization_sha256']==sha(paths['teacher_norm'])
assert dl['base_normalization_sha256']==sha(paths['student_norm'])
assert dl['teacher_bank_normalization_sha256']==sha(paths['teacher_norm'])
assert dl['alpha_selection_sha256']==sha(paths['student_alphas'])
for k in ['direct_residual_mlp','within_target_shuffled_mlp']:
 ckpath=paths['student' if k=='direct_residual_mlp' else 'shuffled']
 assert dl['student_checkpoints'][k]==sha(ckpath)
for i in range(3):assert cl['ranker_sha256'][i]==sha(paths[f'teacher_ranker_{i}'])

means_bank=load_npz(paths['teacher_norm'])['means'].astype(np.float32)
std_bank=load_npz(paths['teacher_norm'])['stds'].astype(np.float32)
std_student_data=load_npz(paths['student_norm'])
means_student=std_student_data['means'].astype(np.float32)
std_student=std_student_data['stds'].astype(np.float32)
assert means_bank.shape==std_bank.shape==means_student.shape==std_student.shape==(10,LATENT)
assert (std_bank>0).all() and (std_student>0).all()
alphas=json.loads(paths['student_alphas'].read_text())
assert set(alphas)=={'direct_residual_mlp','within_target_shuffled_mlp','target_mean_residual_control'}
for name in alphas:assert float(alphas[name]['alpha']) in (.5,.75,1.)
# Training-only target-mean correction, never computed from ChEMBL structures.
train_pairs=load_npz(paths['student_train_pairs'])
t_idx=train_pairs['target_idx'].astype(np.int64)
assert len(t_idx)==50000
train_r=((train_pairs['z_teacher']-train_pairs['z_base'])/std_student[t_idx]).astype(np.float32)
mean_residual=np.stack([train_r[t_idx==i].mean(0) for i in range(10)]).astype(np.float32)
del train_pairs,train_r

# --- Original 2,243,200-parameter student model -------------------------------
class MLPBlock(nn.Module):
 def __init__(self):
  super().__init__();self.norm=nn.LayerNorm(512);self.fc1=nn.Linear(512,512)
  self.fc2=nn.Linear(512,512);self.drop=nn.Dropout(.05)
 def forward(self,x):return x+self.fc2(self.drop(F.silu(self.fc1(self.norm(x)))))
class Student(nn.Module):
 def __init__(self):
  super().__init__();self.input=nn.Sequential(nn.Linear(138,512),nn.SiLU(),nn.LayerNorm(512))
  self.blocks=nn.ModuleList(MLPBlock() for _ in range(4));self.output=nn.Linear(512,128)
 def forward(self,z,t):
  x=self.input(torch.cat([z,F.one_hot(t.long(),num_classes=10).to(z.dtype)],1))
  for block in self.blocks:x=block(x)
  return self.output(x)
assert sum(p.numel() for p in Student().parameters())==2243200
students={}
for name,key in [('direct_residual_mlp','student'),('within_target_shuffled_mlp','shuffled')]:
 cp=torch.load(paths[key],map_location='cpu',weights_only=False)
 assert cp['protocol_sha']==sha(paths['student_protocol']) and cp['control']==name
 net=Student().to(DEV);net.load_state_dict(cp['model'],strict=True)
 net.eval();net.requires_grad_(False);students[name]=net

# --- Original Module14 3-ranker ensemble -------------------------------------
class RankBlock(nn.Module):
 def __init__(self):
  super().__init__();self.layers=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,384),nn.SiLU(),nn.Dropout(.1),nn.Linear(384,384))
 def forward(self,x):return x+self.layers(x)
class Ranker(nn.Module):
 def __init__(self):
  super().__init__();self.embedding=nn.Embedding(10,48)
  self.body=nn.Sequential(nn.Linear(176,384),nn.SiLU(),*(RankBlock() for _ in range(4)),nn.LayerNorm(384))
  self.cls=nn.Linear(384,6);self.qed=nn.Linear(384,1)
 def forward(self,z,t):
  h=self.body(torch.cat([z,self.embedding(t.long())],1))
  return self.cls(h),torch.sigmoid(self.qed(h).squeeze(-1))
rankers=[]
for i in range(3):
 cp=torch.load(paths[f'teacher_ranker_{i}'],map_location='cpu',weights_only=False)
 assert cp['protocol_sha']==sha(paths['teacher_protocol'])
 net=Ranker().to(DEV);net.load_state_dict(cp['state_dict'],strict=True)
 net.eval();net.requires_grad_(False);rankers.append(net)
W=torch.tensor((.35,.75,.5,.75,.4,4.),device=DEV)

def utility(normal,t,rms):
 probs=[];qeds=[]
 for net in rankers:
  x,q=net(normal,t);probs.append(torch.sigmoid(x));qeds.append(q)
 p=torch.stack(probs);q=torch.stack(qeds)
 unc=p.std(0,unbiased=False).mean(-1)+q.std(0,unbiased=False)
 return (p.mean(0)*W).sum(-1)+.75*q.mean(0)-.15*unc-.25*rms

@torch.inference_mode()
def score_util(z,base,t):
 mu=torch.as_tensor(means_bank[t],device=DEV);sd=torch.as_tensor(std_bank[t],device=DEV)
 result=[]
 for s in range(0,len(z),2048):
  v=torch.as_tensor(z[s:s+2048],device=DEV,dtype=torch.float32)
  b=torch.as_tensor(base[s:s+2048],device=DEV,dtype=torch.float32)
  cond=torch.full((len(v),),t,device=DEV,dtype=torch.long)
  rms=((v-b)/sd).square().mean(1).add(1e-12).sqrt()
  result.append(utility((v-mu)/sd,cond,rms).detach().cpu().numpy().astype(np.float32))
 return np.concatenate(result)

def optimize_external(base,t,seed):
 # Same original candidate count, local scales, utility and eight gradient steps.
 # Use chunks ONLY for memory: rankers use LayerNorm, so each case is independent.
 n=len(base);rng=np.random.default_rng(seed)
 eps=rng.standard_normal((n,16,LATENT)).astype(np.float32)
 stepsc=np.asarray([0.]+[( .025,.05,.075,.1)[(i-1)%4] for i in range(1,16)],dtype=np.float32)
 delta=eps*stepsc[None,:,None]
 rr=np.sqrt(np.mean(delta**2,axis=2,keepdims=True)+1e-12)
 delta*=np.minimum(1.,CAP/np.maximum(rr,1e-12))
 proposals=base[:,None,:]+delta*std_bank[t][None,None,:]
 scores=score_util(proposals.reshape(-1,LATENT),np.repeat(base,16,axis=0),t).reshape(n,16)
 chosen=np.argmax(scores,axis=1)
 initial=proposals[np.arange(n),chosen].copy()
 del proposals,eps,delta,scores
 sd=torch.as_tensor(std_bank[t],device=DEV)
 mu=torch.as_tensor(means_bank[t],device=DEV)
 final=np.empty_like(base);refined=np.empty_like(base)
 for k in range(0,n,256):
  b=torch.as_tensor(base[k:k+256],device=DEV)
  start=torch.as_tensor(initial[k:k+256],device=DEV)
  cond=torch.full((len(b),),t,device=DEV,dtype=torch.long)
  correction=((start-b)/sd).detach().requires_grad_(True)
  for _ in range(8):
   z=b+correction*sd
   rms=correction.square().mean(1).add(1e-12).sqrt()
   obj=utility((z-mu)/sd,cond,rms)
   grad=torch.autograd.grad(obj.sum(),correction)[0]
   with torch.no_grad():
    direction=grad/grad.square().mean(1,keepdim=True).add(1e-12).sqrt()
    correction.add_(.025*direction)
    correction.mul_(torch.clamp(CAP/correction.square().mean(1,keepdim=True).add(1e-12).sqrt(),max=1.))
   correction.requires_grad_(True)
  refined[k:k+len(b)]=(b+correction.detach()*sd).cpu().numpy().astype(np.float32)
 a=score_util(initial,base,t);b=score_util(refined,base,t)
 final=np.where((b>a)[:,None],refined,initial).astype(np.float32)
 norms=np.sqrt(np.mean(((final-base)/std_bank[t])**2,axis=1)).astype(np.float32)
 assert np.max(norms)<=CAP+2e-5
 return final,norms

@torch.inference_mode()
def student_latents(base,t,name):
 net=students[name];alpha=float(alphas[name]['alpha']);parts=[]
 for k in range(0,len(base),4096):
  z=base[k:k+4096]
  x=torch.as_tensor((z-means_student[t])/std_student[t],device=DEV,dtype=torch.float32)
  cond=torch.full((len(z),),t,device=DEV,dtype=torch.long)
  pred=(alpha*net(x,cond)).cpu().numpy().astype(np.float32)
  delta=pred*std_student[t]
  r=np.sqrt(np.mean((delta/std_bank[t])**2,axis=1,keepdims=True)+1e-12)
  delta*=np.minimum(1.,CAP/np.maximum(r,1e-12))
  parts.append((z+delta).astype(np.float32))
 return np.concatenate(parts)

# --- Prespecified strict external cohort, graph eligibility and hashing ------
registry=pd.read_csv(paths['external_registry'],compression='gzip',keep_default_na=False)
assert {'cohort','requested_target','target_idx','canonical_smiles','chembl_id','generic_scaffold_disjoint','source_exact_overlap','generic_murcko'}.issubset(registry.columns)
strict=registry.loc[registry.cohort.eq('source_generic_scaffold_disjoint')].copy()
assert strict.generic_scaffold_disjoint.astype(int).eq(1).all()
assert strict.source_exact_overlap.astype(int).eq(0).all()
assert len(strict)==8348, f'Strict external cohort changed: {len(strict)}'
assert set(strict.requested_target)==set(H.TARGETS)
strict=strict.sort_values(['target_idx','selection_key']).reset_index(drop=True)
expected=[1000,1000,1000,1000,1000,1000,1000,1000,183,165]
assert [int((strict.target_idx==i).sum()) for i in range(10)]==expected
for i,name in enumerate(H.TARGETS):
 assert strict.loc[strict.target_idx==i,'requested_target'].eq(name).all()
 assert not strict.loc[strict.target_idx==i,'canonical_smiles'].duplicated().any()
with gzip.open(B/'SOURCE_GENERIC_SCAFFOLDS.txt.gz','rt') as f:source_generic_scaffolds={line.strip() for line in f if line.strip()}
assert len(source_generic_scaffolds)>1000
assert not any(x in source_generic_scaffolds for x in strict.generic_murcko if x)

# Prespecified external protocol, frozen BEFORE any external molecular results.
protocol={
 'stage':'external_ChEMBL37_O_S_frozen_4E_v1',
 'source_release':'ChEMBL37',
 'external_cohort':'source_generic_scaffold_disjoint',
 'external_registry_sha256':sha(paths['external_registry']),
 'source_ZINC_sha256':sha(paths['source']),
 'adapted_CVAE_sha256':sha(paths['adapted_cvae']),
 'ranker_pretest_lock_sha256':sha(paths['teacher_pretest']),
 'student_pretest_lock_sha256':sha(paths['student_pretest']),
 'student_checkpoint_hashes':[sha(paths['student']),sha(paths['shuffled'])],
 'three_frozen_ranker_sha256':[sha(paths[f'teacher_ranker_{i}']) for i in range(3)],
 'student_normalization_sha256':sha(paths['student_norm']),
 'teacher_bank_normalization_sha256':sha(paths['teacher_norm']),
 'student_alphas_sha256':sha(paths['student_alphas']),
 'train_teacher_pairs_sha256':sha(paths['student_train_pairs']),
 'common_helper_sha256':sha(paths['common_helper']),
 'preprocessing_module_version':'original_multimotif_generator.preprocessing',
 'original_ZINC_generic_scaffold_disjoint':True,
 'n_unique_external_target_anchor_rows':8348,
 'strict_target_pool_sizes':expected,
 'attempts_per_target_method':N,
 'sample_with_replacement':True,
 'baseline_anchor_jitter_standardized':JITTER,
 'teacher_candidate_count':16,'teacher_candidates':[.025,.05,.075,.1],
 'teacher_grad_steps':8,'teacher_grad_step_size':.025,
 'max_correction_rms':CAP,'matched_random_seeds':list(RANDOM_SEEDS),
 'scoring':'Step4C_V2_helper_exact_ZINC_source_novelty_and_QED>=0.25_RO5',
 'primary':'unique_strict_Tier3_per_method_x_target_and_5000_attempts',
 'methods':list(METHODS),'targets':list(H.TARGETS),
 'decoder_mode':'patched_arom1_ringfirst','threshold':.5,'budget':'atom_count',
 'no_training':True,'no_model_selection':True,'no_optimization_retuning':True,
}
PLOCK=OUT/'STEP4E_EXTERNAL_PROTOCOL_PREDECODE_LOCK.json'
lock_file(PLOCK,protocol)
print('EXTERNAL PROTOCOL FROZEN: ',PLOCK)
print('Strict cohort target pools:',dict(zip(H.TARGETS,expected)))

# --- Frozen CVAE encoder; encode each ChEMBL anchor from its actual graph ----
model=H.load_model(DEV)
cfg=preprocessing.PreprocessingConfig()
with np.load(paths['source'],allow_pickle=False) as src:source_smiles=src['graph_key_smiles'].astype(str)
source_set=set(source_smiles.tolist())
source_scafs=H.source_scaffolds(source_smiles,paths['scaffold_reference'])
with gzip.open(B/'SOURCE_GENERIC_SCAFFOLDS.txt.gz','rt') as f:pass
anchor_data={}
for t,name in enumerate(H.TARGETS):
 pool=strict.loc[strict.target_idx==t].copy().reset_index(drop=True)
 cached=CACHE/f'ENCODED_EXTERNAL_ANCHORS_{t:02d}.npz'
 if cached.exists():
  a=load_npz(cached)
  assert str(a['protocol_sha256'])==sha(PLOCK)
  assert len(a['z'])==len(pool)
  assert np.array_equal(a['canonical_smiles'].astype(str),pool.canonical_smiles.to_numpy(dtype=str))
  assert np.array_equal(a['chembl_id'].astype(str),pool.chembl_id.to_numpy(dtype=str))
  anchors=a['z'].astype(np.float32)
 else:
  adjs=[]; feats=[]
  for _,r in pool.iterrows():
   original=Chem.MolFromSmiles(str(r.canonical_smiles))
   assert original is not None, f'Unparseable sealed anchor {r.chembl_id}'
   mol,status,_=preprocessing.standardize_mol(original,'cleanup_parent_uncharge')
   assert status=='ok' and mol is not None, f'Sealed anchor standardization failed: {r.chembl_id}'
   ident=preprocessing.canonical_smiles(mol,isomeric=False)
   assert ident==str(r.canonical_smiles), f'External anchor identity changed: {r.chembl_id}'
   good,reason,_,_=preprocessing.graph_eligibility(mol,cfg)
   assert good, f'Not graph-eligible: {r.chembl_id}, {reason}'
   bits=H.motif_bits(mol)
   assert bits is not None and bool(bits[t]), f'Sealed anchor target changed: {r.chembl_id}'
   aa,ff=preprocessing.mol_to_graph(mol,cfg)
   adjs.append(aa);feats.append(ff)
  aa=np.asarray(adjs,dtype=np.uint8);ff=np.asarray(feats,dtype=np.uint8)
  latents=[]
  with torch.inference_mode():
   for k in range(0,len(pool),128):
    cond=F.one_hot(torch.full((len(aa[k:k+128]),),t,dtype=torch.long,device=DEV),num_classes=10).float()
    zmean,_,_=model.encoder(torch.as_tensor(aa[k:k+128].copy(),dtype=torch.float32,device=DEV),
                            torch.as_tensor(ff[k:k+128].copy(),dtype=torch.float32,device=DEV),cond,sample=False)
    latents.append(zmean.cpu().numpy().astype(np.float32))
  anchors=np.concatenate(latents)
  atomic_npz(cached,z=anchors,canonical_smiles=pool.canonical_smiles.to_numpy(dtype=str),
             chembl_id=pool.chembl_id.to_numpy(dtype=str),protocol_sha256=np.asarray(sha(PLOCK)))
 assert anchors.shape==(len(pool),128) and np.isfinite(anchors).all()
 anchor_data[t]={'pool':pool,'z':anchors}
 print('ENCODED',name,len(pool),'unique external ChEMBL anchors',flush=True)

# --- A fixed 5,000 external attempts per target, with identical anchor draws --
def endpoint_pack(t):
 name=H.TARGETS[t];cpath=CACHE/f'EXTERNAL_FROZEN_ENDPOINTS_{t:02d}.npz'
 pool=anchor_data[t]['pool'];latentbank=anchor_data[t]['z']
 if cpath.exists():
  c=load_npz(cpath)
  assert str(c['protocol_sha256'])==sha(PLOCK)
  assert len(c['z_base'])==N
  assert len(c['anchor_ord'])==N and np.max(c['anchor_ord'])<len(pool)
  for m in METHODS:assert c['z_'+m].shape==(N,LATENT)
  return c
 rng=np.random.default_rng(SEED+400000+1009*t+59)
 ords=rng.choice(len(pool),size=N,replace=len(pool)<N).astype(np.int64)
 base=(latentbank[ords]+JITTER*rng.standard_normal((N,LATENT)).astype(np.float32)*std_bank[t][None,:]).astype(np.float32)
 teacher,teacher_rms=optimize_external(base,t,SEED+12000000+1009*t)
 endpoints={'baseline_bank_std_jitter':base,'surrogate_optimized_teacher':teacher}
 for m in ['direct_residual_mlp','within_target_shuffled_mlp']:endpoints[m]=student_latents(base,t,m)
 mean_delta=mean_residual[t][None,:]*float(alphas['target_mean_residual_control']['alpha'])*std_student[t][None,:]
 r=np.sqrt(np.mean((mean_delta/std_bank[t][None,:])**2,axis=1,keepdims=True)+1e-12)
 mean_delta*=np.minimum(1.,CAP/np.maximum(r,1e-12))
 endpoints['target_mean_residual_control']=(base+mean_delta).astype(np.float32)
 for seed in RANDOM_SEEDS:
  eps=np.random.default_rng(seed+101*t).standard_normal((N,LATENT)).astype(np.float32)
  eps/=np.maximum(np.sqrt(np.mean(eps**2,axis=1,keepdims=True)),1e-12)
  endpoints[f'random_norm_matched_{seed}']=(base+eps*teacher_rms[:,None]*std_bank[t][None,:]).astype(np.float32)
 for method,z in endpoints.items():
  assert z.shape==(N,LATENT) and np.isfinite(z).all(),method
  if method!='baseline_bank_std_jitter':
   rms=np.sqrt(np.mean(((z-base)/std_bank[t])**2,axis=1))
   assert np.max(rms)<=CAP+2e-5,method
 c={'z_base':base,'anchor_ord':ords,'teacher_correction_rms':teacher_rms,
    'anchor_chembl_id':pool.chembl_id.to_numpy(dtype=str)[ords],
    'anchor_smiles':pool.canonical_smiles.to_numpy(dtype=str)[ords],
    'protocol_sha256':np.asarray(sha(PLOCK)),
    **{'z_'+method:z for method,z in endpoints.items()}}
 atomic_npz(cpath,**c)
 print('FROZEN LATENT ENDPOINTS',name,'pool',len(pool),'sampled 5000',flush=True)
 return c

# --- Reuse EXACT original decoder and chemical scoring, no new filters -------
@torch.inference_mode()
def decode_external(z,t,method,pack,protocol_sha):
 results=[];conf=patched_decoder.PatchedDecoderConfig(threshold=.5)
 for k in range(0,len(z),256):
  sl=slice(k,min(k+256,len(z)))
  cond=F.one_hot(torch.full((len(z[sl]),),t,device=DEV,dtype=torch.long),num_classes=10).float()
  al,fl=model.decoder(torch.as_tensor(z[sl],device=DEV,dtype=torch.float32),cond)
  ap=al.softmax(-1).cpu().numpy();fp=fl.softmax(-1).cpu().numpy()
  for j in range(len(ap)):
   budget=decoder_calibration.estimate_bond_budget(mode='atom_count',multiplier=1.,adjacency_probability=ap[j],
              feature_probability=fp[j],threshold=.5,pad_index=0,unknown_index=12)
   mol,reason,_,_=decoder_calibration.decode_graph_probabilities_with_budget(ap[j],fp[j],
              mode='patched_arom1_ringfirst',atom_types=H.ATOM_TYPES,bond_budget_k=budget,
              pad_index=0,unknown_index=12,true_edges=None,config=conf)
   a=k+j
   chemistry=H.score(mol,reason,t,source_set,source_scafs,patched_decoder.canonical_decoded_smiles)
   results.append({'attempt_idx':t*N+a,'external_attempt_within_target':a,
       'split':'external_ChEMBL37_strict_generic_scaffold_disjoint',
       'method':method,'target_idx':t,'target':H.TARGETS[t],
       'external_anchor_ordinal':int(pack['anchor_ord'][a]),
       'anchor_chembl_id':str(pack['anchor_chembl_id'][a]),
       'anchor_smiles':str(pack['anchor_smiles'][a]),
       **chemistry})
 return pd.DataFrame(results)

# Important: Score all methods using identical anchored requests and decoder.
# Each saved per-method × target chunk allows safe resume after Colab disconnect.
tables=[]
for t,name in enumerate(H.TARGETS):
 pack=endpoint_pack(t)
 for method in METHODS:
  path=DECODE/f'EXTERNAL_{method}_{t:02d}.csv.gz'
  if path.exists():
   tab=pd.read_csv(path,compression='gzip',keep_default_na=False)
   assert len(tab)==N and tab['method'].eq(method).all()
   assert tab['target_idx'].astype(int).eq(t).all()
   assert np.array_equal(tab['attempt_idx'].to_numpy(dtype=np.int64),np.arange(t*N,(t+1)*N))
   assert np.array_equal(tab['anchor_chembl_id'].astype(str).to_numpy(),pack['anchor_chembl_id'].astype(str))
  else:
   tab=decode_external(pack['z_'+method],t,method,pack,sha(PLOCK))
   atomic_csv(tab,path)
  tables.append(tab)
  print('EXTERNAL',name,method,'valid',int(tab.valid.sum()),'Tier3',int(tab.tier3.sum()),flush=True)

# --- Primary endpoint: original method×target Tier3 uniqueness definition ----
allrows=pd.concat(tables,ignore_index=True)
assert len(allrows)==N*len(METHODS)*10
allrows,per=H.summarize(allrows)
assert per.groupby('method').attempts.sum().eq(50000).all()
assert per.groupby('method').size().eq(10).all()
atomic_csv(allrows,OUT/'STEP4E_CHEMBL37_STRICT_EXTERNAL_MATCHED_ATTEMPTS.csv.gz')
atomic_csv(per,OUT/'STEP4E_CHEMBL37_STRICT_EXTERNAL_PER_TARGET.csv')
over=per.groupby('method',as_index=False).agg(attempts=('attempts','sum'),
          unique_tier3=('unique_tier3','sum'),raw_tier3=('raw_tier3','sum'),
          motif_hits=('target_hits','sum'),valid=('valid','sum'),
          macro_unique_tier3_pct=('unique_tier3_pct','mean'))
over['raw_tier3_pct']=100*over.raw_tier3/over.attempts
over['motif_hit_pct']=100*over.motif_hits/over.attempts
over['valid_pct']=100*over.valid/over.attempts
atomic_csv(over,OUT/'STEP4E_CHEMBL37_STRICT_EXTERNAL_OVERALL.csv')

# Compact final paired comparisons (descriptive; overlapping target objectives).
piv=per.pivot(index='target',columns='method',values='unique_tier3_pct').reindex(H.TARGETS)
rand=piv[[f'random_norm_matched_{s}' for s in RANDOM_SEEDS]].mean(axis=1)
comparisons=[('direct_residual_mlp','baseline_bank_std_jitter'),
  ('direct_residual_mlp','within_target_shuffled_mlp'),
  ('direct_residual_mlp','target_mean_residual_control'),
  ('direct_residual_mlp','surrogate_optimized_teacher'),
  ('surrogate_optimized_teacher','baseline_bank_std_jitter'),
  ('direct_residual_mlp','mean_3_random'),
  ('surrogate_optimized_teacher','mean_3_random')]
comp=[]
for method,ref in comparisons:
 delta=(piv[method]-(rand if ref=='mean_3_random' else piv[ref])).to_numpy(float)
 comp.append({'method':method,'reference':ref,'delta_unique_tier3_pp':float(delta.mean()),
  'positive_targets':int((delta>0).sum()),'negative_targets':int((delta<0).sum()),
  'targets_tied':int((delta==0).sum()),
  'exploratory_target_signflip_p':sum(abs(float(np.mean(delta*np.asarray(signs))))>=abs(float(delta.mean()))-1e-12
   for signs in itertools.product((-1.,1.),repeat=10))/1024})
comp=pd.DataFrame(comp)
atomic_csv(comp,OUT/'STEP4E_CHEMBL37_STRICT_EXTERNAL_COMPARISONS.csv')

# Secondary provenance: repeated-anchor counts and global molecular diversity.
anchor_counts={H.TARGETS[t]:int(len(anchor_data[t]['pool'])) for t in range(10)}
anchor_sampled_unique={H.TARGETS[t]:int(len(np.unique(endpoint_pack(t)['anchor_ord']))) for t in range(10)}
global_unique={m:int(allrows.loc[(allrows.method==m)&(allrows.tier3.astype(int)==1),'smiles'].astype(str).nunique()) for m in METHODS}
report={'status':'COMPLETE_FROZEN_CHEMBL37_EXTERNAL_EVALUATION',
 'protocol_lock_sha256':sha(PLOCK),'student_pretest_lock_sha256':sha(paths['student_pretest']),
 'teacher_pretest_lock_sha256':sha(paths['teacher_pretest']),
 'external_registry_sha256':sha(paths['external_registry']),
 'source_ZINC_sha256':sha(paths['source']),
 'cohort':'source_generic_scaffold_disjoint','source': 'ChEMBL37',
 'training_or_checkpoint_selection_performed':False,
 'student_or_teacher_retrained':False,'hyperparameters_changed':False,
 'attempts_per_method':50000,'attempts_per_target_per_method':N,
 'strict_external_anchor_pool_sizes':anchor_counts,
 'independent_anchors_used_per_target':anchor_sampled_unique,
 'scaffold_disjoint_anchors_total':8348,
 'novelty_reference':'ALL original ZINC graph-eligible molecules (93,814), NOT ChEMBL',
 'primary_metric':'unique strict Tier3 within method × target / 5000 attempts',
 'macro_unique_tier3':over[['method','macro_unique_tier3_pct']].to_dict('records'),
 'method_global_unique_tier3_molecules_secondary':global_unique,
 'comparisons':comp.to_dict('records'),
 'cautions':[
  'Anchors are generic Murcko-scaffold disjoint from the complete original ZINC source set.',
  'The CVAE was adapted to O/S targets on the original ZINC training/validation; this is domain-adapted, not zero-shot.',
  'The 50,000 attempts use repeated anchor draws, especially for rare thio motifs; they are not 50,000 independent ChEMBL molecules.',
  'The teacher is applied online using frozen rankers, while the student is a single amortized forward pass.',
  'The ten target conditions overlap; exact target-level sign-flip p-values are exploratory.',
  'Source-ZINC novelty is not the same as novelty relative to the ChEMBL anchor registry.',
  'No model changes or alternative protocols may be chosen using these external results.',
 ]}
atomic_json(report,OUT/'STEP4E_FINAL_EXTERNAL_SUMMARY.json')
print('\n'+'='*85)
print('STEP 4E COMPLETE — FROZEN ChEMBL37 STRICT SCAFFOLD-DISJOINT EXTERNAL TEST')
print('='*85)
print('\nFINAL EXTERNAL PRODUCTIVITY, 50,000 MATCHED ATTEMPTS PER METHOD:')
display(over.sort_values('macro_unique_tier3_pct',ascending=False))
print('\nPRIMARY ENDPOINT (%) BY MOTIF:')
display(piv.round(3))
print('\nFROZEN CONTROL COMPARISONS:')
display(comp)
print('\nUNIQUE INPUT ANCHORS PER MOTIF:')
display(pd.DataFrame({'target':list(anchor_counts),'available_strict_ChEMBL_anchors':list(anchor_counts.values()),'distinct_anchors_in_5000_attempts':[anchor_sampled_unique[x] for x in anchor_counts]}))
print('\nALL RESULTS SAVED:',OUT)
print('NO retraining, NO ChEMBL-dependent model tuning, NO new post-hoc experiment required.')
