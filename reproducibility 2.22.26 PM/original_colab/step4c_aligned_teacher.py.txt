# ==========================================================================
# CORRECTED STEP 4C — MODULE14-ALIGNED OXO/THIO TEACHER, SINGLE COLAB CELL
# Run in GPU Colab. This cell includes and installs its common implementation.
# ==========================================================================
from __future__ import annotations
import os, sys, json, random, time, itertools, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from google.colab import drive
from IPython.display import display

ROOT=Path('/content/drive/MyDrive/gen_CADD_data/druglike_CVAE_WGAN_motifseeded_MANUSCRIPT_FINAL')
if not ROOT.is_dir():drive.mount('/content/drive')
assert ROOT.is_dir()
LIB=ROOT/'MULTIMOTIF_GENERATOR_PACKAGE/src';sys.path.insert(0,str(LIB))
OUT=ROOT/'MULTIMOTIF_STEP4C_OXO_THIO_MODULE14_ALIGNED_V2';OUT.mkdir(parents=True,exist_ok=True)
CACHE=OUT/'CACHE';CACHE.mkdir(exist_ok=True)
RANK=OUT/'RANKERS';RANK.mkdir(exist_ok=True)
# COMMON_CODE is embedded here and written verbatim; Step 4D reuses this audited
# chemical definition/decoder implementation, avoiding protocol drift.
COMMON_CODE = r'''
from __future__ import annotations
import os, json, hashlib, gzip
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors,QED,rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
RDLogger.DisableLog('rdApp.*')
TARGETS=('oxo_any_ring','oxo_aromatic_five','oxo_fused_aromatic','oxo_saturated_five','oxo_saturated_six','oxo_dioxa_five','thio_any_ring','thio_aromatic_five','thio_saturated_five','thio_saturated_six')
ATOM_TYPES=('PAD','C','N','O','S','F','Cl','Br','I','P','B','Si','UNK')
ALLOWED={'C','O','S','F','Cl','Br','I'}
ROOT=Path('/content/drive/MyDrive/gen_CADD_data/druglike_CVAE_WGAN_motifseeded_MANUSCRIPT_FINAL')
SRC=ROOT/'MULTIMOTIF_PACKAGE_PREPROCESSING_V1/PREPROCESSING_graph_arrays.npz'
SPLIT=ROOT/'MULTIMOTIF_DATASET_SPLIT_V1_PACKAGE_REPRODUCTION/SPLIT_graph_indices.npz'
B=ROOT/'MULTIMOTIF_STEP4B_OXO_THIO_CONDITION_ADAPTATION_V1'
B_CKPT=B/'STEP4B_BEST_VALIDATION.pt'
B_SUM=B/'STEP4B_FINAL_SUMMARY.json'
C=ROOT/'MULTIMOTIF_STEP4C_OXO_THIO_MODULE14_ALIGNED_V2'
D=ROOT/'MULTIMOTIF_STEP4D_OXO_THIO_MODULE21_ALIGNED_V2'
SOURCE_SHA='59a0be670e2d3aafc70e430cacc2fba2364600db17db75c574e130d73d1848bd'
SPLIT_SHA='0f841ade04033b1c66cd2281029673c6667ac49c5447b1cd42870811c652b464'
MIN_QED=.25

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for block in iter(lambda:f.read(2**22),b''): h.update(block)
 return h.hexdigest()
def atomic_json(x,p):
 p=Path(p);t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n');os.replace(t,p)
def atomic_csv(df,p):
 p=Path(p);t=p.with_name(p.name+'.tmp');df.to_csv(t,index=False,compression='gzip' if p.suffix=='.gz' else None);os.replace(t,p)
def atomic_npz(p,**arr):
 p=Path(p);t=p.with_name(p.name+'.tmp')
 with open(t,'wb') as f:np.savez_compressed(f,**arr)
 os.replace(t,p)
def atomic_pt(obj,p):
 p=Path(p);t=p.with_name(p.name+'.tmp');torch.save(obj,t);os.replace(t,p)
def load_npz(p):
 with np.load(p,allow_pickle=False) as d:return {k:d[k].copy() for k in d.files}
def lock(p,config):
 if p.exists():assert json.loads(p.read_text())==config, 'Protocol changed: use another V-number.'
 else:atomic_json(config,p)

def motif_bits(mol):
 if mol is None:return None
 a=list(mol.GetAtoms())
 if {v.GetSymbol() for v in a}-ALLOWED or not 3<=mol.GetNumHeavyAtoms()<=37:return None
 rr=[frozenset(r) for r in mol.GetRingInfo().AtomRings()]
 if not rr:return None
 sym={a[i].GetSymbol() for r in rr for i in r}
 has_o='O' in sym;has_s='S' in sym
 if has_o==has_s:return None
 def has(r,s):return any(a[i].GetSymbol()==s for i in r)
 def sat(r):return all(mol.GetBondBetweenAtoms(i,j).GetBondType()==Chem.BondType.SINGLE for i in r for j in r if i<j and mol.GetBondBetweenAtoms(i,j) is not None)
 def arom5(r,s):return len(r)==5 and has(r,s) and all(a[i].GetIsAromatic() for i in r)
 def fused(r):return any(len(x)==6 and len(x&r)>=2 and all(a[i].GetSymbol()=='C' and a[i].GetIsAromatic() for i in x) for x in rr if x!=r)
 if has_o:
  oo=[r for r in rr if has(r,'O')];ar=[r for r in oo if arom5(r,'O')]
  return np.asarray((1,bool(ar),any(fused(r) for r in ar),any(len(r)==5 and sat(r) for r in oo),any(len(r)==6 and sat(r) for r in oo),any(len(r)==5 and sum(a[i].GetSymbol()=='O' for i in r)>=2 for r in oo),0,0,0,0),dtype=np.uint8)
 ss=[r for r in rr if has(r,'S')];ar=[r for r in ss if arom5(r,'S')]
 return np.asarray((0,0,0,0,0,0,1,bool(ar),any(len(r)==5 and sat(r) for r in ss),any(len(r)==6 and sat(r) for r in ss)),dtype=np.uint8)

def score(mol,reason,target,source_set,source_scafs,canonical_fn):
 blank={'smiles':'','scaffold':'','valid':0,'tier1':0,'novel':0,'quality':0,'scaffold_novel':0,'tier3':0,'qed':0.,'decode_reason':str(reason)}
 if mol is None:return blank
 sm=canonical_fn(mol)
 if not sm:return blank
 mol=Chem.MolFromSmiles(sm)
 if mol is None:return blank
 try:
  mw=Descriptors.MolWt(mol);lp=Descriptors.MolLogP(mol);hbd=rdMolDescriptors.CalcNumHBD(mol);hba=rdMolDescriptors.CalcNumHBA(mol);q=float(QED.qed(mol))
  scaffold=MurckoScaffold.MurckoScaffoldSmiles(mol=mol);bit=motif_bits(mol)
  t=int(bit is not None and bool(bit[target]));nov=int(sm not in source_set);qual=int(mw<=500 and lp<=5 and hbd<=5 and hba<=10 and q>=MIN_QED)
  return {'smiles':sm,'scaffold':scaffold or '', 'valid':1,'tier1':t,'novel':nov,'quality':qual,'scaffold_novel':int(bool(scaffold) and scaffold not in source_scafs),'tier3':int(t and nov and qual),'qed':q,'decode_reason':str(reason)}
 except Exception:return blank

def source_scaffolds(smiles,p):
 if p.exists():
  with gzip.open(p,'rt') as f:return {s.strip() for s in f if s.strip()}
 ref=set()
 for sm in smiles:
  mol=Chem.MolFromSmiles(str(sm))
  if mol is not None:
   s=MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
   if s:ref.add(s)
 tmp=p.with_name(p.name+'.tmp')
 with gzip.open(tmp,'wt') as f:
  for s in sorted(ref):f.write(s+'\n')
 os.replace(tmp,p)
 return ref

def load_model(device):
 from multimotif_generator import cvae_model
 assert sha(SRC)==SOURCE_SHA and sha(SPLIT)==SPLIT_SHA
 cp=torch.load(B_CKPT,map_location='cpu',weights_only=False)
 assert tuple(cp['target_names'])==TARGETS and cp['model_config']['condition_dim']==10
 model=cvae_model.OriginalCVAEOnlyBundle(cvae_model.CVAEConfig(**cp['model_config'])).to(device)
 model.load_state_dict(cp['model_state_dict'],strict=True);model.eval()
 for p in model.parameters():p.requires_grad_(False)
 return model

@torch.no_grad()
def encode_indices(model,indices,target,adj,features,device,batch=256):
 out=[]
 for i in range(0,len(indices),batch):
  ids=indices[i:i+batch]
  a=torch.as_tensor(np.ascontiguousarray(adj[ids]),dtype=torch.float32,device=device)
  x=torch.as_tensor(np.ascontiguousarray(features[ids]),dtype=torch.float32,device=device)
  c=F.one_hot(torch.full((len(ids),),target,dtype=torch.long,device=device),num_classes=10).float()
  z,_,_=model.encoder(a,x,c,sample=False)
  out.append(z.detach().cpu().numpy().astype(np.float32))
 return np.concatenate(out)

@torch.no_grad()
def decode_latents(model,z,targets,graph_indices,method,split,source_smiles,source_set,source_scafs,device):
 from multimotif_generator import patched_decoder,decoder_calibration
 result=[];z=np.asarray(z,np.float32);targets=np.asarray(targets,np.int64);graph_indices=np.asarray(graph_indices,np.int64)
 conf=patched_decoder.PatchedDecoderConfig(threshold=.5)
 for i in range(0,len(z),256):
  sl=slice(i,min(i+256,len(z)))
  tz=torch.as_tensor(targets[sl],dtype=torch.long,device=device)
  cc=F.one_hot(tz,10).float();al,fl=model.decoder(torch.as_tensor(z[sl],device=device),cc)
  ap=al.softmax(-1).cpu().numpy();fp=fl.softmax(-1).cpu().numpy()
  for k in range(len(ap)):
   budget=decoder_calibration.estimate_bond_budget(mode='atom_count',multiplier=1.,adjacency_probability=ap[k],feature_probability=fp[k],threshold=.5,pad_index=0,unknown_index=12)
   mol,reason,_,_=decoder_calibration.decode_graph_probabilities_with_budget(ap[k],fp[k],mode='patched_arom1_ringfirst',atom_types=ATOM_TYPES,bond_budget_k=budget,pad_index=0,unknown_index=12,true_edges=None,config=conf)
   r=i+k;g=int(graph_indices[r]);t=int(targets[r]);result.append({'attempt_idx':r,'split':split,'method':method,'target_idx':t,'target':TARGETS[t],'anchor_graph_index':g,'anchor_smiles':str(source_smiles[g]),**score(mol,reason,t,source_set,source_scafs,patched_decoder.canonical_decoded_smiles)})
 return pd.DataFrame(result)

def summarize(df):
 df=df.copy().sort_values(['method','target_idx','attempt_idx']).reset_index(drop=True)
 df['unique_tier3']=((df.tier3.astype(int)==1)&(~df.duplicated(['method','target','smiles']))).astype(int)
 return df,df.groupby(['method','target_idx','target'],as_index=False).agg(attempts=('tier3','size'),unique_tier3=('unique_tier3','sum'),raw_tier3=('tier3','sum'),target_hits=('tier1','sum'),valid=('valid','sum')).assign(unique_tier3_pct=lambda x:100*x.unique_tier3/x.attempts,raw_tier3_pct=lambda x:100*x.raw_tier3/x.attempts)

'''
COMMON_FILE=OUT/'STEP4_V2_COMMON.py'
if COMMON_FILE.exists():assert COMMON_FILE.read_text()==COMMON_CODE,'Helper changed: use new version.'
else:COMMON_FILE.write_text(COMMON_CODE)
sys.path.insert(0,str(OUT))
import STEP4_V2_COMMON as H

TARGETS=H.TARGETS;SEED=42;LATENT=128
# Exactly the original Module14 fixed numerical protocol. Model/data domain differ.
OUTCOME_TRAIN=5000;OUTCOME_VAL=1000;PAIR_TRAIN=5000;PAIR_VAL=2000;PAIR_TEST=5000
MAX_BANK_ROWS=12000
CANDIDATES=16;SCALES=(.025,.05,.075,.1);OUTCOME_SCALES=(0.,.025,.05,.075,.1)
ANCHOR_JITTER=.15;CAP=.1;REFINE_STEPS=8;REFINE_LR=.025
ENSEMBLE=3;HIDDEN=384;BLOCKS=4;DROPOUT=.1;RANKER_EPOCHS=60;PATIENCE=10;RANKER_BATCH=512;RANKER_LR=.0002
WEIGHTS=(.35,.75,.5,.75,.4,4.);QED_WEIGHT=.75;UNCERT_PENALTY=.15;CORRECTION_PENALTY=.25
RANDOM_CONTROL_SEEDS=(7101,7102,7103) # predeclared; no tuning from outcomes
assert torch.cuda.is_available(),'GPU required; choose A100 runtime.'
DEVICE=torch.device('cuda')
torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED);np.random.seed(SEED);random.seed(SEED)
assert H.sha(H.SRC)==H.SOURCE_SHA and H.sha(H.SPLIT)==H.SPLIT_SHA
assert json.loads(H.B_SUM.read_text())['adapted_cvae_sha256']==H.sha(H.B_CKPT)
config={'stage':'4C_v2_module14_aligned','seed':SEED,'frozen_cvae_sha256':H.sha(H.B_CKPT),
        'original_zinc_sha256':H.SOURCE_SHA,'original_split_sha256':H.SPLIT_SHA,
        'helper_sha256':H.sha(COMMON_FILE),'outcomes_train':OUTCOME_TRAIN,'outcomes_validation':OUTCOME_VAL,
        'teacher_pairs_train':PAIR_TRAIN,'teacher_pairs_validation':PAIR_VAL,'teacher_pairs_test':PAIR_TEST,
        'max_bank_rows_per_target':MAX_BANK_ROWS,'anchor_jitter':ANCHOR_JITTER,'outcome_scales':list(OUTCOME_SCALES),'candidate_count':CANDIDATES,
        'candidate_scales':list(SCALES),'correction_rms_cap':CAP,'gradient_refinement_steps':REFINE_STEPS,
        'gradient_step_size':REFINE_LR,'ensemble_size':ENSEMBLE,'ranker_epochs':RANKER_EPOCHS,
        'ranker_patience':PATIENCE,'ranker_batch':RANKER_BATCH,'ranker_lr':RANKER_LR,
        'weights':list(WEIGHTS),'qed_weight':QED_WEIGHT,'uncertainty_penalty':UNCERT_PENALTY,
        'correction_penalty':CORRECTION_PENALTY,'random_direction_seeds':list(RANDOM_CONTROL_SEEDS),
        'testing':'original ZINC held-out test; test banks loaded ONLY after ranker/teacher validation lock',
        'external_chembl_accessed':False,'novelty_reference':'all_original_ZINC_93814',
        'teacher_is_chemical_oracle':False,'target_names':list(TARGETS)}
LOCK=OUT/'STEP4C_PROTOCOL_LOCK.json';H.lock(LOCK,config)
model=H.load_model(DEVICE)
with np.load(H.SRC,allow_pickle=False) as d:
 source_smiles=d['graph_key_smiles'].astype(str).copy()
 adj=d['adjacency'].copy();features=d['features'].copy()
assert len(source_smiles)==93814
source_set=set(source_smiles.tolist())
source_scafs=H.source_scaffolds(source_smiles,OUT/'SOURCE_TYPED_SCAFFOLDS.txt.gz')
with np.load(H.SPLIT,allow_pickle=False) as d:
 train_ids=d['train_indices_all'].copy();val_ids=d['validation_indices_all'].copy()
# Note: DO NOT LOAD test_indices_all in this section.
assert len(train_ids)==70364 and len(val_ids)==11724
banks={};labels={}
for split,indices in [('train',train_ids),('validation',val_ids)]:
 motif=np.zeros((len(indices),10),np.uint8)
 for i,g in enumerate(indices):
  from rdkit import Chem
  b=H.motif_bits(Chem.MolFromSmiles(str(source_smiles[g])))
  if b is not None:motif[i]=b
 labels[split]=motif
 banks[split]=[]
 for t,name in enumerate(TARGETS):
  idx=indices[motif[:,t]==1]
  if len(idx)>MAX_BANK_ROWS:
   chosen=np.random.default_rng(SEED+1009*t+(0 if split=='train' else 100000)).choice(len(idx),MAX_BANK_ROWS,replace=False)
   idx=np.sort(idx[chosen])
  path=CACHE/f'BANK_{split}_{t:02d}.npz'
  if path.exists():
   x=H.load_npz(path);assert np.array_equal(x['indices'],idx);z=x['z']
  else:
   z=H.encode_indices(model,idx,t,adj,features,DEVICE);H.atomic_npz(path,indices=idx,z=z)
  assert z.shape==(len(idx),LATENT)
  banks[split].append({'indices':idx,'z':z})
  print('BANK',split,name,len(idx),flush=True)
means=np.stack([b['z'].mean(0) for b in banks['train']]).astype(np.float32)
stds=np.stack([np.maximum(b['z'].std(0),.0001) for b in banks['train']]).astype(np.float32)
H.atomic_npz(OUT/'STEP4C_RANKER_BANK_NORMALIZATION.npz',means=means,stds=stds)

# Original Module14 ranker: target-conditional four residual blocks, three seeds.
class ResBlock(nn.Module):
 def __init__(self):
  super().__init__();self.layers=nn.Sequential(nn.LayerNorm(HIDDEN),nn.Linear(HIDDEN,HIDDEN),nn.SiLU(),nn.Dropout(DROPOUT),nn.Linear(HIDDEN,HIDDEN))
 def forward(self,x):return x+self.layers(x)
class Ranker(nn.Module):
 def __init__(self):
  super().__init__();self.embedding=nn.Embedding(10,48)
  self.body=nn.Sequential(nn.Linear(LATENT+48,HIDDEN),nn.SiLU(),*[ResBlock() for _ in range(BLOCKS)],nn.LayerNorm(HIDDEN))
  self.cls=nn.Linear(HIDDEN,6);self.qed=nn.Linear(HIDDEN,1)
 def forward(self,x,t):
  h=self.body(torch.cat([x,self.embedding(t.long())],1))
  return self.cls(h),torch.sigmoid(self.qed(h).squeeze(-1))

def make_requests(split,target,n,purpose):
 b=banks[split][target]
 prefix=100000 if split=='train' else 200000
 rng=np.random.default_rng(SEED+prefix+1009*target+purpose)
 take=rng.choice(len(b['indices']),size=n,replace=len(b['indices'])<n)
 indices=b['indices'][take].astype(np.int64)
 base=b['z'][take]+ANCHOR_JITTER*rng.standard_normal((n,LATENT)).astype(np.float32)*stds[target][None,:]
 return base,indices,rng

def get_outcome(split,target,n):
 fn=CACHE/f'OUTCOME_{split}_{target:02d}';npz=fn.with_suffix('.npz');csv=Path(str(fn)+'.csv.gz')
 if npz.exists() and csv.exists():
  d=H.load_npz(npz);tab=pd.read_csv(csv,compression='gzip',keep_default_na=False)
  assert len(d['z'])==len(tab)==n
  return d,tab
 base,idx,rng=make_requests(split,target,n,31)
 scale=rng.choice(OUTCOME_SCALES,size=n).astype(np.float32)
 offset=rng.standard_normal((n,LATENT)).astype(np.float32)
 z=base+scale[:,None]*offset*stds[target][None,:]
 tab=H.decode_latents(model,z,np.full(n,target),idx,'ranker_outcome',split,source_smiles,source_set,source_scafs,DEVICE)
 d={'z':z,'target_idx':np.full(n,target,np.int64),'anchor_graph_index':idx}
 H.atomic_npz(npz,**d);H.atomic_csv(tab,csv)
 print('OUTCOME',split,TARGETS[target],len(tab),'tier3',float(tab.tier3.mean()),flush=True)
 return d,tab

sets={}
for split,n in (('train',OUTCOME_TRAIN),('validation',OUTCOME_VAL)):
 parts=[];tables=[]
 for target in range(10):
  d,tab=get_outcome(split,target,n);parts.append(d);tables.append(tab)
 d={key:np.concatenate([piece[key] for piece in parts]) for key in parts[0]}
 tab=pd.concat(tables,ignore_index=True)
 t=d['target_idx'];x=((d['z']-means[t])/stds[t]).astype(np.float32)
 y=tab[['valid','tier1','novel','quality','scaffold_novel','tier3']].to_numpy(np.float32)
 q=tab.qed.to_numpy(np.float32)
 sets[split]=(torch.from_numpy(x),torch.from_numpy(t),torch.from_numpy(y),torch.from_numpy(q))

Y=sets['train'][2].numpy();pos=Y.sum(0);neg=len(Y)-pos
posw=torch.as_tensor(np.clip(neg/np.maximum(pos,1),1,30),device=DEVICE,dtype=torch.float32)
def loss_fn(net,batch):
 x,t,y,q=[v.to(DEVICE) for v in batch];logits,qp=net(x,t)
 bce=F.binary_cross_entropy_with_logits(logits,y,pos_weight=posw)
 valid=y[:,0]>.5
 return bce+.5*(F.smooth_l1_loss(qp[valid],q[valid]) if valid.any() else qp.sum()*0)
@torch.no_grad()
def rank_val(net):
 net.eval();X,T,Y,Q=sets['validation'];ss=0.;n=0
 for s in range(0,len(X),RANKER_BATCH):
  batch=[v[s:s+RANKER_BATCH] for v in (X,T,Y,Q)]
  l=loss_fn(net,batch);ss+=l.item()*len(batch[0]);n+=len(batch[0])
 return ss/n
rankers=[]
from torch.utils.data import DataLoader,TensorDataset
for member in range(ENSEMBLE):
 p=RANK/f'RANKER_{member:02d}.pt';torch.manual_seed(SEED+10000+member)
 net=Ranker().to(DEVICE)
 if p.exists():
  cp=torch.load(p,map_location='cpu',weights_only=False);assert cp['protocol_sha']==H.sha(LOCK)
  net.load_state_dict(cp['state_dict']);print('REUSED ranker',member)
 else:
  opt=torch.optim.AdamW(net.parameters(),lr=RANKER_LR,weight_decay=1e-5)
  gen=torch.Generator().manual_seed(SEED+20000+member)
  loader=DataLoader(TensorDataset(*sets['train']),batch_size=RANKER_BATCH,shuffle=True,generator=gen,num_workers=0)
  best=float('inf');beststate=None;stale=0;bestepoch=0
  for epoch in range(1,RANKER_EPOCHS+1):
   net.train()
   for batch in loader:
    opt.zero_grad(set_to_none=True);l=loss_fn(net,batch)
    assert torch.isfinite(l);l.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step()
   v=rank_val(net)
   if v<best-1e-6:
    best=v;beststate={k:x.detach().cpu().clone() for k,x in net.state_dict().items()};bestepoch=epoch;stale=0
   else:stale+=1
   if epoch%5==0 or epoch==1:print('RANKER',member,epoch,'val',round(v,6),flush=True)
   if stale>=PATIENCE:break
  net.load_state_dict(beststate)
  H.atomic_pt({'state_dict':beststate,'selected_epoch':bestepoch,'validation_loss':best,'protocol_sha':H.sha(LOCK)},p)
 net.eval()
 for parameter in net.parameters():parameter.requires_grad_(False)
 rankers.append(net)

utility_weights=torch.as_tensor(WEIGHTS,device=DEVICE)
def utility(norm,t,rms):
 probs=[];qeds=[]
 for net in rankers:
  a,q=net(norm,t);probs.append(torch.sigmoid(a));qeds.append(q)
 p=torch.stack(probs);q=torch.stack(qeds)
 unc=p.std(0,unbiased=False).mean(-1)+q.std(0,unbiased=False)
 return (p.mean(0)*utility_weights).sum(-1)+QED_WEIGHT*q.mean(0)-UNCERT_PENALTY*unc-CORRECTION_PENALTY*rms

def score_util(z,base,target):
 outputs=[];mean=torch.as_tensor(means[target],device=DEVICE);std=torch.as_tensor(stds[target],device=DEVICE)
 for s in range(0,len(z),2048):
  v=torch.as_tensor(z[s:s+2048],device=DEVICE);b=torch.as_tensor(base[s:s+2048],device=DEVICE)
  t=torch.full((len(v),),target,device=DEVICE,dtype=torch.long)
  rms=((v-b)/std).square().mean(1).add(1e-12).sqrt()
  with torch.inference_mode():sc=utility((v-mean)/std,t,rms)
  outputs.append(sc.cpu().numpy().astype(np.float32))
 return np.concatenate(outputs)

def optimize(base,target,seed):
 n=len(base);rng=np.random.default_rng(seed);eps=rng.standard_normal((n,CANDIDATES,LATENT)).astype(np.float32)
 scales=np.asarray([0.]+[SCALES[(i-1)%len(SCALES)] for i in range(1,CANDIDATES)],dtype=np.float32)
 delta=eps*scales[None,:,None];rms=np.sqrt(np.mean(delta**2,axis=2,keepdims=True)+1e-12);delta*=np.minimum(1,CAP/np.maximum(rms,1e-12))
 candidates=base[:,None,:]+delta*stds[target][None,None,:]
 scores=score_util(candidates.reshape(-1,LATENT),np.repeat(base,CANDIDATES,axis=0),target).reshape(n,CANDIDATES)
 chosen=np.argmax(scores,axis=1)
 initial=candidates[np.arange(n),chosen].copy()
 st=torch.as_tensor(stds[target],device=DEVICE);mn=torch.as_tensor(means[target],device=DEVICE);bs=torch.as_tensor(base,device=DEVICE)
 t=torch.full((n,),target,device=DEVICE,dtype=torch.long)
 correction=torch.as_tensor((initial-base)/stds[target],device=DEVICE).detach().requires_grad_(True)
 for _ in range(REFINE_STEPS):
  z=bs+correction*st;rms=correction.square().mean(1).add(1e-12).sqrt()
  y=utility((z-mn)/st,t,rms)
  grad=torch.autograd.grad(y.sum(),correction)[0]
  with torch.no_grad():
   step=grad/grad.square().mean(1,keepdim=True).add(1e-12).sqrt()
   correction.add_(REFINE_LR*step)
   correction.mul_(torch.clamp(CAP/correction.square().mean(1,keepdim=True).add(1e-12).sqrt(),max=1))
  correction.requires_grad_(True)
 refined=(bs+correction.detach()*st).cpu().numpy().astype(np.float32)
 s0=score_util(initial,base,target);s1=score_util(refined,base,target)
 final=np.where((s1>s0)[:,None],refined,initial).astype(np.float32)
 crms=np.sqrt(np.mean(((final-base)/stds[target])**2,axis=1)).astype(np.float32)
 assert np.max(crms)<=CAP+1e-4
 return final,{'selected_candidate':chosen,'correction_rms':crms}

def teacher_pairs(split,target,n):
 p=CACHE/f'TEACHER_{split}_{target:02d}.npz'
 if p.exists():
  d=H.load_npz(p);assert len(d['z_base'])==n and np.all(d['target_idx']==target)
  return d
 b=banks[split][target]
 base,idx,_=make_requests(split,target,n,59)
 teacher,info=optimize(base,target,seed=SEED+7000000+(0 if split=='train' else 1000000)*1+1009*target)
 d={'z_base':base,'z_teacher':teacher,'target_idx':np.full(n,target,np.int64),
    'anchor_graph_index':idx,**info}
 H.atomic_npz(p,**d)
 print('TEACHER',split,TARGETS[target],n,'mean correction RMS',float(info['correction_rms'].mean()),flush=True)
 return d

def make_pairs(split,n):
 p=OUT/f'STEP4C_{split.upper()}_TEACHER_PAIRS.npz'
 if p.exists():
  d=H.load_npz(p);assert len(d['z_base'])==n*10
  return d
 pieces=[teacher_pairs(split,t,n) for t in range(10)]
 d={key:np.concatenate([a[key] for a in pieces]) for key in pieces[0]}
 H.atomic_npz(p,**d,target_names=np.asarray(TARGETS),split=np.asarray(split))
 return d
train_pairs=make_pairs('train',PAIR_TRAIN)
val_pairs=make_pairs('validation',PAIR_VAL)

# The validation chemical comparison is determined by the original teacher rule,
# NOT used to retune optimizer scales, weight penalties, network, or decoder.
valid_tables=[]
for target in range(10):
 ids=np.flatnonzero(val_pairs['target_idx']==target)
 for method,key in [('baseline_bank_std_jitter','z_base'),('surrogate_optimized_teacher','z_teacher')]:
  path=CACHE/f'VAL_{method}_{target:02d}.csv.gz'
  if path.exists():tab=pd.read_csv(path,compression='gzip',keep_default_na=False)
  else:
   tab=H.decode_latents(model,val_pairs[key][ids],val_pairs['target_idx'][ids],val_pairs['anchor_graph_index'][ids],method,'validation',source_smiles,source_set,source_scafs,DEVICE)
   H.atomic_csv(tab,path)
  assert len(tab)==PAIR_VAL;tab['attempt_idx']=ids;valid_tables.append(tab)
 # Three independent, per-attempt correction-norm-matched random direction arms.
 for seed in RANDOM_CONTROL_SEEDS:
  method=f'random_norm_matched_{seed}'
  path=CACHE/f'VAL_{method}_{target:02d}.csv.gz'
  if path.exists():tab=pd.read_csv(path,compression='gzip',keep_default_na=False)
  else:
   rng=np.random.default_rng(seed+target*101)
   eps=rng.standard_normal((len(ids),LATENT)).astype(np.float32)
   eps/=np.maximum(np.sqrt(np.mean(eps**2,axis=1,keepdims=True)),1e-12)
   candidate=val_pairs['z_base'][ids]+eps*val_pairs['correction_rms'][ids,None]*stds[target][None,:]
   tab=H.decode_latents(model,candidate,val_pairs['target_idx'][ids],val_pairs['anchor_graph_index'][ids],method,'validation',source_smiles,source_set,source_scafs,DEVICE)
   H.atomic_csv(tab,path)
  tab['attempt_idx']=ids;valid_tables.append(tab)
 print('VALIDATION complete',TARGETS[target],flush=True)
chem=pd.concat(valid_tables,ignore_index=True)
chem,summ=H.summarize(chem)
H.atomic_csv(chem,OUT/'STEP4C_VALIDATION_MATCHED_ATTEMPTS.csv.gz')
H.atomic_csv(summ,OUT/'STEP4C_VALIDATION_METHOD_TARGET.csv')
print('\nSTEP4C DEVELOPMENT comparison (not external and not held-out):')
display(summ.pivot(index='target',columns='method',values='unique_tier3_pct').reindex(TARGETS).round(3))
# Preserve the direction diagnostic whether positive, null, or negative.
piv=summ.pivot(index='target',columns='method',values='unique_tier3_pct').reindex(TARGETS)
rand=np.stack([piv[f'random_norm_matched_{seed}'].to_numpy() for seed in RANDOM_CONTROL_SEEDS]).mean(axis=0)
teacher_minus_random=piv['surrogate_optimized_teacher'].to_numpy()-rand
validation_diag={'teacher_minus_random_mean_unique_tier3_pp':float(teacher_minus_random.mean()),
 'teacher_minus_random_by_target_pp':dict(zip(TARGETS,teacher_minus_random.tolist())),
 'teacher_minus_baseline_mean_unique_tier3_pp':float((piv['surrogate_optimized_teacher']-piv['baseline_bank_std_jitter']).mean()),
 'ranker_validation_only':True,'predeclared_random_seeds':list(RANDOM_CONTROL_SEEDS),
 'conclusion_policy':'Never discard/reconfigure selected optimizer based on this diagnostic.'}
H.atomic_json(validation_diag,OUT/'STEP4C_VALIDATION_DIRECTION_DIAGNOSTICS.json')

# Immutable teacher lock BEFORE accessing original ZINC TEST split/latent banks.
pretest={'stage':'4C_teacher_frozen_before_ZINC_test','protocol_sha256':H.sha(LOCK),
 'ranker_sha256':[H.sha(RANK/f'RANKER_{i:02d}.pt') for i in range(ENSEMBLE)],
 'normalization_sha256':H.sha(OUT/'STEP4C_RANKER_BANK_NORMALIZATION.npz'),
 'train_pairs_sha256':H.sha(OUT/'STEP4C_TRAIN_TEACHER_PAIRS.npz'),
 'validation_pairs_sha256':H.sha(OUT/'STEP4C_VALIDATION_TEACHER_PAIRS.npz'),
 'validation_direction_diagnostics_sha256':H.sha(OUT/'STEP4C_VALIDATION_DIRECTION_DIAGNOSTICS.json'),
 'test_not_used_for_any_choice':True,'chembl_not_used':True}
PRETEST=OUT/'STEP4C_TEACHER_PRETEST_LOCK.json';H.lock(PRETEST,pretest)
print('TEACHER FROZEN:',PRETEST,'\nUnsealing original ZINC TEST indices for Module14-aligned teacher pairs.')
with np.load(H.SPLIT,allow_pickle=False) as d:test_ids=d['test_indices_all'].copy()
assert len(test_ids)==11726
motif=np.zeros((len(test_ids),10),np.uint8)
from rdkit import Chem
for i,g in enumerate(test_ids):
 b=H.motif_bits(Chem.MolFromSmiles(str(source_smiles[g])))
 if b is not None:motif[i]=b
banks['test']=[]
for t,name in enumerate(TARGETS):
 idx=test_ids[motif[:,t]==1]
 assert len(idx)>0
 p=CACHE/f'BANK_test_{t:02d}.npz'
 if p.exists():
  x=H.load_npz(p);assert np.array_equal(x['indices'],idx);z=x['z']
 else:
  z=H.encode_indices(model,idx,t,adj,features,DEVICE);H.atomic_npz(p,indices=idx,z=z)
 banks['test'].append({'indices':idx,'z':z})
 print('TEST BANK',name,len(idx))
# make_requests handles test seeds independently of train/validation; split label
# is intentionally TEST. This data is saved without chemical decoding.
# WARNING: test is only used to create a fixed baseline/teacher pair file; no test
# endpoint metrics are computed in Step4C and Step4D cannot read it until locked.
def make_test_pairs(target,n):
 p=CACHE/f'TEACHER_test_{target:02d}.npz'
 if p.exists():
  d=H.load_npz(p);assert len(d['z_base'])==n
  return d
 b=banks['test'][target];rng=np.random.default_rng(SEED+300000+1009*target+59)
 chosen=rng.choice(len(b['indices']),size=n,replace=len(b['indices'])<n)
 idx=b['indices'][chosen].astype(np.int64)
 base=b['z'][chosen]+ANCHOR_JITTER*rng.standard_normal((n,LATENT)).astype(np.float32)*stds[target]
 teacher,info=optimize(base,target,SEED+9000000+1009*target)
 d={'z_base':base,'z_teacher':teacher,'target_idx':np.full(n,target,np.int64),'anchor_graph_index':idx,**info}
 H.atomic_npz(p,**d)
 print('TEST TEACHER PAIRS saved (not decoded):',TARGETS[target],n,flush=True)
 return d
p=OUT/'STEP4C_TEST_TEACHER_PAIRS_SEALED.npz'
if not p.exists():
 pieces=[make_test_pairs(t,PAIR_TEST) for t in range(10)]
 d={key:np.concatenate([a[key] for a in pieces]) for key in pieces[0]}
 H.atomic_npz(p,**d,target_names=np.asarray(TARGETS),split=np.asarray('test'))
else:
 with np.load(p,allow_pickle=False) as d:assert d['z_base'].shape==(50000,LATENT)
summary={'status':'PASS_TEACHER_FROZEN_ZINC_TEST_PAIRS_SEALED','module14_protocol_aligned':True,
 'zinc_train_outcomes':OUTCOME_TRAIN*10,'zinc_validation_outcomes':OUTCOME_VAL*10,
 'train_teacher_pairs':PAIR_TRAIN*10,'validation_teacher_pairs':PAIR_VAL*10,'zinc_test_teacher_pairs':PAIR_TEST*10,
 'adapted_cvae_sha256':H.sha(H.B_CKPT),'pretest_teacher_lock_sha256':H.sha(PRETEST),
 'sealed_test_pairs_sha256':H.sha(p),'zinc_validation_diagnostics':validation_diag,
 'cautions':['ranker class and fixed hyperparameters recreated from available Module14 run config; original optimization source not verified byte-for-byte',
 'ZINC validation used to select the ranker, so its chemical yield is development-only',
 'test pair file remains unread by student until Step4D MLP and alpha selection are locked',
 'ChEMBL external test remains unopened']}
H.atomic_json(summary,OUT/'STEP4C_FINAL_SUMMARY.json')
print('\nSTEP4C V2 COMPLETE | 50k TRAIN pairs, 20k VALIDATION pairs, 50k SEALED ZINC TEST pairs')
print('Teacher minus mean norm-matched RANDOM (development):',validation_diag['teacher_minus_random_mean_unique_tier3_pp'],'pp')
print('Output:',OUT)
