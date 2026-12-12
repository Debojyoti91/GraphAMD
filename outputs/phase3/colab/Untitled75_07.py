
# ============================================================================
# STEP 4B — OXO / THIO CONDITIONING ADAPTATION + GENERIC SCAFFOLD SEAL
# One complete Google Colab cell. Run after the completed ChEMBL Step 4A.
# No external-test outcomes, teacher fitting, or student fitting in this stage.
# ============================================================================
from __future__ import annotations
import os, sys, json, hashlib, random, time
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem, rdBase, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from IPython.display import display
from google.colab import drive
RDLogger.DisableLog('rdApp.*')

ROOT=Path('/content/drive/MyDrive/gen_CADD_data/druglike_CVAE_WGAN_motifseeded_MANUSCRIPT_FINAL')
if not ROOT.exists(): drive.mount('/content/drive')
assert ROOT.exists(), f'Project missing: {ROOT}'
SRC=ROOT/'MULTIMOTIF_PACKAGE_PREPROCESSING_V1/PREPROCESSING_graph_arrays.npz'
SPLIT=ROOT/'MULTIMOTIF_DATASET_SPLIT_V1_PACKAGE_REPRODUCTION/SPLIT_graph_indices.npz'
CKPT=ROOT/'MULTIMOTIF_CVAE_ONLY_PRODUCTION_V1/seed_42/model_checkpoints/cvae_only_best_validation_checkpoint.pt'
PACKAGE=ROOT/'MULTIMOTIF_GENERATOR_PACKAGE/src'
EXT=ROOT/'MULTIMOTIF_STEP4A_CHEMBL37_OXO_THIO_EXTERNAL_AUDIT_V1'
EXT_FILE=EXT/'STEP4A_SOURCE_EXACT_DISJOINT_CHEMBL37.csv.gz'
EXT_LOCK=EXT/'STEP4A_SOURCE_LOCK.json'
OUT=ROOT/'MULTIMOTIF_STEP4B_OXO_THIO_CONDITION_ADAPTATION_V1'; OUT.mkdir(parents=True,exist_ok=True)
EXPECTED={str(SRC):'59a0be670e2d3aafc70e430cacc2fba2364600db17db75c574e130d73d1848bd',
          str(SPLIT):'0f841ade04033b1c66cd2281029673c6667ac49c5447b1cd42870811c652b464',
          str(CKPT):'9964de394e84b996718c18e7c1105c4c8c0a64de59d8d381715278559075202c'}
TARGETS=('oxo_any_ring','oxo_aromatic_five','oxo_fused_aromatic','oxo_saturated_five',
         'oxo_saturated_six','oxo_dioxa_five','thio_any_ring','thio_aromatic_five',
         'thio_saturated_five','thio_saturated_six')
ALLOWED={'C','O','S','F','Cl','Br','I'}
SEED=42037; EXT_ANCHORS=1000
# Balanced training by CONDITION, not by molecular identity. Rare targets repeat.
TRAIN_ROWS_PER_TARGET_PER_EPOCH=2500
EPOCHS=35; PATIENCE=7; BATCH_SIZE=128; VAL_BATCH=128
LR_CONDITION_AND_PROBE=5e-4; LR_ADAPTED_BACKBONE=2e-5
KL_WEIGHT=5e-4; MOTIF_WEIGHT=0.15
VALIDATION_DECODE_PER_TARGET=100

sys.path.insert(0,str(PACKAGE))
from multimotif_generator import cvae_model, decoder_calibration, patched_decoder

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for block in iter(lambda:f.read(2**22),b''):h.update(block)
 return h.hexdigest()
def write_json(obj,p):
 t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n');os.replace(t,p)
def write_csv(frame,p):
 t=p.with_name(p.name+'.tmp');frame.to_csv(t,index=False,compression='gzip' if p.suffix=='.gz' else None);os.replace(t,p)
def save_pt(obj,p):
 t=p.with_name(p.name+'.tmp');torch.save(obj,t);os.replace(t,p)
def sha_obj(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()

for p,expected in EXPECTED.items():
 assert Path(p).exists(),f'Missing frozen file: {p}'
 assert sha(p)==expected,f'Frozen file identity mismatch: {p}'
assert EXT_FILE.exists() and EXT_LOCK.exists(),'Complete ChEMBL Step 4A first.'
external_lock=json.loads(EXT_LOCK.read_text())
assert external_lock['source_graph_sha256']==EXPECTED[str(SRC)]
assert external_lock['compressed_sha256']=='ea6181ce8dc7af41974e35b92e1febb0c9dcbe2c62f7ccc4a5d983ac19f696e7'
assert tuple(external_lock['ten_target_names'])==TARGETS
assert torch.cuda.is_available(),'GPU required for the CVAE adaptation. Enable Colab GPU.'
DEVICE=torch.device('cuda')
torch.manual_seed(SEED);random.seed(SEED);np.random.seed(SEED)
if torch.cuda.is_available():torch.cuda.manual_seed_all(SEED)
print('STEP 4B | GPU:',torch.cuda.get_device_name(0),'| RDKit:',rdBase.rdkitVersion)

# --------- A. Strict generic-scaffold screening (NOT performance analysis) ---------
def generic_scaffold(m):
 try:
  s=MurckoScaffold.GetScaffoldForMol(m)
  if s.GetNumAtoms()==0:return ''
  g=MurckoScaffold.MakeScaffoldGeneric(s)
  return Chem.MolToSmiles(g,canonical=True,isomericSmiles=False)
 except Exception:
  try:
   return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m),canonical=True,isomericSmiles=False)
  except Exception:return None

CACHE=OUT/'SOURCE_GENERIC_SCAFFOLDS.txt.gz'
CACHE_META=OUT/'SOURCE_GENERIC_SCAFFOLDS.lock.json'
with np.load(SRC,allow_pickle=False) as d:
 source_smiles=d['graph_key_smiles'].astype(str).copy()
 source_motifs=tuple(d['motif_names'].astype(str))
 # Loading once is deliberate; all original graph arrays remain read-only.
 adjacency=d['adjacency'].copy(); features=d['features'].copy()
assert len(source_smiles)==93814

if CACHE.exists() and CACHE_META.exists() and json.loads(CACHE_META.read_text()).get('source_sha256')==EXPECTED[str(SRC)] and json.loads(CACHE_META.read_text()).get('rdkit_version')==rdBase.rdkitVersion:
 import gzip
 with gzip.open(CACHE,'rt') as f: source_gens=set(line.strip() for line in f if line.strip())
else:
 source_gens=set(); failures=0
 for i,s in enumerate(source_smiles):
  mol=Chem.MolFromSmiles(s)
  key=generic_scaffold(mol) if mol is not None else None
  if key is None:failures+=1
  elif key:source_gens.add(key)
  if (i+1)%30000==0:print('Generic source scaffolds',i+1,'/',len(source_smiles),flush=True)
 assert failures==0,f'Unresolved generic-scaffold conversions in source: {failures}'
 import gzip
 tmp=CACHE.with_name(CACHE.name+'.tmp')
 with gzip.open(tmp,'wt') as f:
  for key in sorted(source_gens):f.write(key+'\n')
 os.replace(tmp,CACHE)
 write_json({'source_sha256':EXPECTED[str(SRC)],'n_generic_scaffolds':len(source_gens),
             'rdkit_version':rdBase.rdkitVersion},CACHE_META)
assert len(source_gens)>1000
print('Unique original SOURCE generic Murcko scaffolds:',len(source_gens))

# This file already excludes exact overlap with ALL original ZINC molecules.
external=pd.read_csv(EXT_FILE,compression='gzip',dtype={'chembl_id':str},keep_default_na=False)
assert len(external)==59763,f'Unexpected ChEMBL exact-disjoint count {len(external)}'
assert not external.canonical_smiles.duplicated().any()
assert set(TARGETS).issubset(external.columns)
external['generic_murcko']=''
external['generic_scaffold_disjoint']=0
failure=0
for i,s in enumerate(external.canonical_smiles.astype(str)):
 mol=Chem.MolFromSmiles(s)
 key=generic_scaffold(mol) if mol is not None else None
 if key is None:
  failure+=1;continue
 external.iat[i,external.columns.get_loc('generic_murcko')]=key
 external.iat[i,external.columns.get_loc('generic_scaffold_disjoint')]=int(bool(key) and key not in source_gens)
assert failure==0,f'Generic-scaffold conversion failed for {failure} external structures.'
scaf_only=external.loc[external.generic_scaffold_disjoint.eq(1)].copy()
print('ChEMBL exact-disjoint:',len(external),'| strict generic-scaffold-disjoint:',len(scaf_only))

def deterministic_rank(cid,sm):return hashlib.blake2b(f'{SEED}|{cid}|{sm}'.encode(),digest_size=12).hexdigest()
selected=[]; coverage=[]
for k,name in enumerate(TARGETS):
 whole=external.loc[external[name].astype(int).eq(1)]
 available=scaf_only.loc[scaf_only[name].astype(int).eq(1)]
 coverage.append({'target':name,'source_exact_disjoint':len(whole),
                  'generic_scaffold_disjoint':len(available),
                  'selected_exact_anchors':min(len(whole),EXT_ANCHORS),
                  'selected_generic_anchors':min(len(available),EXT_ANCHORS)})
 for cohort,pool in [('source_exact_disjoint',whole),('source_generic_scaffold_disjoint',available)]:
  x=pool.copy()
  x['selection_key']=[deterministic_rank(str(a),str(b)) for a,b in x[['chembl_id','canonical_smiles']].itertuples(index=False,name=None)]
  x=x.sort_values(['selection_key','chembl_id']).head(EXT_ANCHORS)
  x['requested_target']=name;x['target_idx']=k;x['cohort']=cohort
  selected.append(x)
coverage=pd.DataFrame(coverage)
assert coverage.selected_exact_anchors.min()>0,'A target is empty under exact molecular disjointness.'
write_csv(coverage,OUT/'STEP4B_GENERIC_SCAFFOLD_COVERAGE.csv')
write_csv(pd.concat(selected,ignore_index=True),OUT/'STEP4B_SEALED_EXTERNAL_ANCHORS.csv.gz')
print('\nExternal STRUCTURE-ONLY generic-scaffold gate:')
display(coverage)
# These data are SEALED: do not inspect downstream model performance on them during selection.

# --------- B. Original ZINC source / original split: new O/S labels ---------
def motif_bits(mol):
 atoms=list(mol.GetAtoms())
 if {a.GetSymbol() for a in atoms}-ALLOWED:return None
 if not (3<=mol.GetNumHeavyAtoms()<=37):return None
 rings=[frozenset(r) for r in mol.GetRingInfo().AtomRings()]
 if not rings:return None
 ring_atoms=frozenset().union(*rings)
 symbols={atoms[i].GetSymbol() for i in ring_atoms}
 has_o,has_s=('O' in symbols),('S' in symbols)
 if has_o==has_s:return None
 def contains(r,sym):return any(atoms[j].GetSymbol()==sym for j in r)
 def all_single(r):
  return all(mol.GetBondBetweenAtoms(i,j).GetBondType()==Chem.BondType.SINGLE
             for i in r for j in r if i<j and mol.GetBondBetweenAtoms(i,j) is not None)
 def aromatic_five(r,sym):
  return len(r)==5 and contains(r,sym) and all(atoms[j].GetIsAromatic() for j in r)
 def fused_carbon_six(r):
  return any(len(t)==6 and len(r&t)>=2 and
             all(atoms[j].GetSymbol()=='C' and atoms[j].GetIsAromatic() for j in t)
             for t in rings if t!=r)
 if has_o:
  rr=[r for r in rings if contains(r,'O')]; arom=[r for r in rr if aromatic_five(r,'O')]
  return (1,bool(arom),any(fused_carbon_six(r) for r in arom),
          any(len(r)==5 and all_single(r) for r in rr),
          any(len(r)==6 and all_single(r) for r in rr),
          any(len(r)==5 and sum(atoms[j].GetSymbol()=='O' for j in r)>=2 for r in rr),
          0,0,0,0)
 rr=[r for r in rings if contains(r,'S')]; arom=[r for r in rr if aromatic_five(r,'S')]
 return (0,0,0,0,0,0,1,bool(arom),any(len(r)==5 and all_single(r) for r in rr),
         any(len(r)==6 and all_single(r) for r in rr))

labels=np.zeros((len(source_smiles),10),dtype=np.uint8)
for i,s in enumerate(source_smiles):
 m=Chem.MolFromSmiles(s)
 if m is not None:
  b=motif_bits(m)
  if b is not None:labels[i]=b
with np.load(SPLIT,allow_pickle=False) as d:
 train_idx=d['train_indices_all'].copy(); val_idx=d['validation_indices_all'].copy(); test_idx=d['test_indices_all'].copy()
assert len(train_idx)==70364 and len(val_idx)==11724 and len(test_idx)==11726
assert len(set(train_idx.tolist())&set(test_idx.tolist()))==0
assert len(set(val_idx.tolist())&set(test_idx.tolist()))==0
tr_groups=[train_idx[labels[train_idx,k]==1] for k in range(10)]
va_groups=[val_idx[labels[val_idx,k]==1] for k in range(10)]
assert min(map(len,tr_groups))>=150 and min(map(len,va_groups))>=25, 'Insufficient ZINC train/val data.'
train_val_support=pd.DataFrame({'target':TARGETS,'zinc_train':[len(x) for x in tr_groups],
                                'zinc_validation':[len(x) for x in va_groups]})
write_csv(train_val_support,OUT/'STEP4B_ZINC_TRAIN_VALIDATION_TARGETS.csv')
print('\nTraining data (ORIGINAL ZINC train/validation ONLY):')
display(train_val_support)
write_json({'target_names':TARGETS,'n_zinc_source':len(source_smiles),
            'original_training_split_hash':EXPECTED[str(SPLIT)],
            'all_ten_present_in_original_training':True},OUT/'STEP4B_LABEL_PROTOCOL.json')

# --------- C. Lock experimental protocol BEFORE training ---------
config={'stage':'4B-v1.0-conditioned-frozen-backbone-partial-finetune',
        'zinc_graph_sha':EXPECTED[str(SRC)],'zinc_split_sha':EXPECTED[str(SPLIT)],
        'original_cvae_sha':EXPECTED[str(CKPT)],'external_registry_sha':sha(EXT_FILE),
        'external_chembl_sha':external_lock['compressed_sha256'],
        'motifs':TARGETS,'external_anchor_cap':EXT_ANCHORS,'sealed_cohorts':['source_exact_disjoint','source_generic_scaffold_disjoint'],'seed':SEED,
        'train_rows_per_target_per_epoch':TRAIN_ROWS_PER_TARGET_PER_EPOCH,
        'epochs':EPOCHS,'patience':PATIENCE,'batch_size':BATCH_SIZE,
        'lr_condition_and_probe':LR_CONDITION_AND_PROBE,
        'lr_adapted_backbone':LR_ADAPTED_BACKBONE,
        'kl_weight':KL_WEIGHT,'motif_weight':MOTIF_WEIGHT,
        'selection':'minimum macro mean ZINC validation objective across 10 targets',
        'external_test_used_for_training':False,'external_test_used_for_checkpoint_selection':False,
        'rdkit_version':rdBase.rdkitVersion,'torch_version':torch.__version__,
        'adaptation_trainable_modules':['encoder.condition_embedding','decoder.condition_embedding',
         'encoder.z_mean','encoder.z_logvar','decoder.dense3','decoder.feature_output','motif_probe'],
        'batchnorm_policy':'eval: original running statistics preserved',
        'condition_init':'each column receives pretrained average old condition column',
        'source_label_policy':'exact Step 4A chemistry rules, N-free, no mixed O/S ring families'}
lock_file=OUT/'STEP4B_TRAINING_LOCK.json'
if lock_file.exists():assert json.loads(lock_file.read_text())==config, 'Changed protocol: use new output version.'
else:write_json(config,lock_file)

# --------- D. Instantiate original model + new condition semantics ---------
checkpoint=torch.load(CKPT,map_location='cpu',weights_only=False)
assert checkpoint['architecture_sha256']=='8931d4cf7bd4fb8ed2727e22e9760e52c5353056caa179f9004f3a8c89bffd2d'
assert checkpoint['model_family']=='CVAE_ONLY'
cfg=cvae_model.CVAEConfig(**checkpoint['model_config'])
assert cfg.condition_dim==10 and cfg.latent_dim==128
model=cvae_model.OriginalCVAEOnlyBundle(cfg)
model.load_state_dict(checkpoint['model_state_dict'],strict=True)
assert cvae_model.architecture_sha256(model,cfg)==checkpoint['architecture_sha256']
# The original nitrogen-trained one-hot channel identities MUST NOT be relabeled silently.
with torch.no_grad():
 for layer in (model.encoder.condition_embedding,model.decoder.condition_embedding):
  layer.weight.copy_(layer.weight.mean(dim=1,keepdim=True).expand_as(layer.weight).clone())
model.to(DEVICE)
for param in model.parameters():param.requires_grad_(False)
trainable_names=tuple(config['adaptation_trainable_modules'])
fast_params=[];slow_params=[]
for name,param in model.named_parameters():
 if any(name==prefix or name.startswith(prefix+'.') for prefix in trainable_names):
  param.requires_grad_(True)
  if name.startswith(('encoder.condition_embedding.','decoder.condition_embedding.','motif_probe.')):
   fast_params.append(param)
  else:slow_params.append(param)
assert fast_params and slow_params
n_train=sum(p.numel() for p in model.parameters() if p.requires_grad)
n_all=sum(p.numel() for p in model.parameters())
print('CVAE parameters:',n_all,'| adapted:',n_train,'| percentage:',round(n_train/n_all*100,2))
optimizer=torch.optim.AdamW([{'params':fast_params,'lr':LR_CONDITION_AND_PROBE},
                              {'params':slow_params,'lr':LR_ADAPTED_BACKBONE}],weight_decay=1e-5)
model.eval() # critical: preserve original BatchNorm running statistics

# --------- E. Matched per-target ZINC train/validation objectives ---------
def batch_tensors(indices,targets):
 # Note: 37x37x5 original adjacency, 37x13 feature vocabulary (unchanged).
 a=torch.from_numpy(np.ascontiguousarray(adjacency[indices])).to(DEVICE,dtype=torch.float32)
 x=torch.from_numpy(np.ascontiguousarray(features[indices])).to(DEVICE,dtype=torch.float32)
 c=F.one_hot(torch.as_tensor(targets,device=DEVICE,dtype=torch.long),num_classes=10).float()
 truth=torch.from_numpy(np.ascontiguousarray(labels[indices])).to(DEVICE,dtype=torch.float32)
 return a,x,c,truth

def loss_parts(a,x,c,truth):
 out=model(a,x,c,sample=False)
 adj=cvae_model.weighted_categorical_per_sample(out['adjacency_logits'],a,cfg.no_bond_weight,cfg.real_bond_weight)
 feat=cvae_model.weighted_categorical_per_sample(out['feature_logits'],x,cfg.pad_atom_weight,cfg.real_atom_weight)
 mu=out['mean'];lv=out['logvar']
 kl=-0.5*(1.0+lv-mu.square()-lv.exp()).sum(dim=1)
 motif=F.binary_cross_entropy_with_logits(out['motif_logits'],truth,reduction='none').mean(dim=1)
 loss=adj+feat+KL_WEIGHT*kl+MOTIF_WEIGHT*motif
 return loss,adj+feat,motif

val_rows=np.concatenate(va_groups)
val_targets=np.concatenate([np.full(len(group),j,dtype=np.int64) for j,group in enumerate(va_groups)])
@torch.no_grad()
def validate():
 model.eval()
 v_sum=np.zeros(10,dtype=np.float64);r_sum=np.zeros(10,dtype=np.float64);m_sum=np.zeros(10,dtype=np.float64)
 v_n=np.zeros(10,dtype=np.int64)
 for s in range(0,len(val_rows),VAL_BATCH):
  ids=val_rows[s:s+VAL_BATCH];ts=val_targets[s:s+VAL_BATCH]
  loss,recon,motif=loss_parts(*batch_tensors(ids,ts))
  for j in np.unique(ts):
   mask=ts==j
   v_sum[j]+=float(loss[mask].sum().item());r_sum[j]+=float(recon[mask].sum().item())
   m_sum[j]+=float(motif[mask].sum().item());v_n[j]+=int(mask.sum())
 assert (v_n>0).all()
 return {'macro_objective':float(np.mean(v_sum/v_n)),
         'macro_reconstruction':float(np.mean(r_sum/v_n)),
         'macro_motif_bce':float(np.mean(m_sum/v_n)),
         'per_target_objective':(v_sum/v_n).tolist(),'per_target_reconstruction':(r_sum/v_n).tolist()}

rng=np.random.default_rng(SEED)
LAST=OUT/'STEP4B_LAST_RESUME.pt';BEST=OUT/'STEP4B_BEST_VALIDATION.pt'
HISTORY=OUT/'STEP4B_TRAINING_HISTORY.csv'
start_epoch=0;best_val=float('inf');best_epoch=-1;bad=0;history=[]
if LAST.exists():
 d=torch.load(LAST,map_location='cpu',weights_only=False)
 assert d['protocol_hash']==sha_obj(config),'Resumption lock mismatch.'
 model.load_state_dict(d['model_state_dict'],strict=True)
 optimizer.load_state_dict(d['optimizer_state_dict'])
 # PyTorch optimizer state must reside on GPU before the next step.
 for state in optimizer.state.values():
  for key,value in state.items():
   if isinstance(value,torch.Tensor):state[key]=value.to(DEVICE)
 rng.bit_generator.state=d['numpy_rng_state']
 torch.set_rng_state(d['torch_rng_state'])
 if 'cuda_rng_state' in d:torch.cuda.set_rng_state_all(d['cuda_rng_state'])
 start_epoch=int(d['completed_epoch']);best_val=float(d['best_val']);best_epoch=int(d['best_epoch'])
 bad=int(d['bad_epochs']);history=list(d['history'])
 print('RESUMED completed epoch',start_epoch,'best validation epoch',best_epoch)

if not BEST.exists() and start_epoch:
 raise RuntimeError('Resume checkpoint exists without best checkpoint. Do not silently continue.')

for epoch in range(start_epoch,EPOCHS):
 if bad>=PATIENCE:break
 epoch_ids=np.concatenate([rng.choice(group,size=TRAIN_ROWS_PER_TARGET_PER_EPOCH,
                                      replace=(len(group)<TRAIN_ROWS_PER_TARGET_PER_EPOCH))
                           for group in tr_groups]).astype(np.int64)
 epoch_target=np.repeat(np.arange(10),TRAIN_ROWS_PER_TARGET_PER_EPOCH)
 perm=rng.permutation(len(epoch_ids));epoch_ids=epoch_ids[perm];epoch_target=epoch_target[perm]
 run_sum=0.0;run_n=0;model.eval()
 for s in range(0,len(epoch_ids),BATCH_SIZE):
  ids=epoch_ids[s:s+BATCH_SIZE];ts=epoch_target[s:s+BATCH_SIZE]
  optimizer.zero_grad(set_to_none=True)
  loss,_,_=loss_parts(*batch_tensors(ids,ts))
  step=loss.mean()
  assert torch.isfinite(step),'Non-finite loss.'
  step.backward()
  torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],5.0)
  optimizer.step()
  run_sum+=float(step.item())*len(ids);run_n+=len(ids)
 val=validate()
 result={'epoch':epoch+1,'train_objective':run_sum/run_n,'val_macro_objective':val['macro_objective'],
         'val_macro_reconstruction':val['macro_reconstruction'],'val_macro_motif_bce':val['macro_motif_bce']}
 history.append(result)
 improved=(val['macro_objective']<best_val-1e-5)
 if improved:
  best_val=float(val['macro_objective']);best_epoch=epoch+1;bad=0
  save_pt({'model_state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},
           'model_config':checkpoint['model_config'],'target_names':TARGETS,'epoch':best_epoch,
           'val_macro_objective':best_val,'original_cvae_checkpoint_sha256':EXPECTED[str(CKPT)],
           'protocol_hash':sha_obj(config),'trainable_parameter_count':n_train},BEST)
 else:bad+=1
 write_csv(pd.DataFrame(history),HISTORY)
 save_pt({'model_state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},
          'optimizer_state_dict':optimizer.state_dict(),'completed_epoch':epoch+1,
          'best_val':best_val,'best_epoch':best_epoch,'bad_epochs':bad,
          'history':history,'protocol_hash':sha_obj(config),
          'numpy_rng_state':rng.bit_generator.state,'torch_rng_state':torch.get_rng_state(),
          'cuda_rng_state':torch.cuda.get_rng_state_all()},LAST)
 print(f'EPOCH {epoch+1:02d} | training {run_sum/run_n:.5f} | ZINC val macro '
       f'{val["macro_objective"]:.5f} | recon {val["macro_reconstruction"]:.5f} | '
       f'{"NEW BEST" if improved else f"patience {bad}/{PATIENCE}"}',flush=True)

assert BEST.exists(), 'No best validation model.'
best=torch.load(BEST,map_location='cpu',weights_only=False)
model.load_state_dict(best['model_state_dict'],strict=True)
model.to(DEVICE).eval()
selected_validation=validate()

# --------- F. Chemical decoding AUDIT on ZINC VALIDATION ONLY ---------
# These are *reconstructions of held-out ZINC validation anchors*, NOT external
# ChEMBL generation performance; no checkpoint selection is done using them.
selected_decode=[]
atom_types=('PAD','C','N','O','S','F','Cl','Br','I','P','B','Si','UNK')
from multimotif_generator import preprocessing
@torch.no_grad()
def decode_one(idx,target_idx):
 a,x,c,_=batch_tensors(np.asarray([idx],dtype=np.int64),np.asarray([target_idx],dtype=np.int64))
 z,_,_=model.encoder(a,x,c,sample=False)
 al,fl=model.decoder(z,c)
 aprobs=al.softmax(-1).detach().cpu().numpy()[0]
 fprobs=fl.softmax(-1).detach().cpu().numpy()[0]
 bond_budget=decoder_calibration.estimate_bond_budget(
  mode='atom_count',multiplier=1.0,adjacency_probability=aprobs,feature_probability=fprobs,
  threshold=0.5,unknown_index=12)
 decoded,reason,edges,stats=decoder_calibration.decode_graph_probabilities_with_budget(
  aprobs,fprobs,mode='patched_arom1_ringfirst',atom_types=atom_types,
  bond_budget_k=bond_budget,unknown_index=12,
  config=patched_decoder.PatchedDecoderConfig(threshold=0.5))
 if decoded is None:return 0,0,reason
 sm=patched_decoder.canonical_decoded_smiles(decoded)
 if sm is None:return 0,0,reason
 mol=Chem.MolFromSmiles(sm)
 bits=motif_bits(mol) if mol is not None else None
 return 1,int(bits is not None and bits[target_idx]),reason

# Reconstruct fixed, evenly spaced validation indices, avoiding random selection.
for j,name in enumerate(TARGETS):
 grp=va_groups[j]
 positions=np.linspace(0,len(grp)-1,min(VALIDATION_DECODE_PER_TARGET,len(grp)),dtype=np.int64)
 n_valid=0;n_hit=0
 for i in grp[positions]:
  v,h,_=decode_one(int(i),j);n_valid+=v;n_hit+=h
 selected_decode.append({'target':name,'n_zinc_validation_decoded':len(positions),
                         'valid_n':n_valid,'target_hit_n':n_hit,
                         'valid_pct':100*n_valid/len(positions),
                         'target_hit_pct':100*n_hit/len(positions)})
 write_csv(pd.DataFrame(selected_decode),OUT/'STEP4B_ZINC_VALIDATION_DECODE_AUDIT.csv')
decode_df=pd.DataFrame(selected_decode)
print('\nZINC VALIDATION reconstruction diagnostic (NOT ChEMBL test):')
display(decode_df)

report={'status':'COMPLETE_ZINC_VALIDATION_ONLY','selected_epoch':best_epoch,
        'selected_val_macro_objective':best_val,'selected_val_details':selected_validation,
        'source_zinc_graph_sha256':EXPECTED[str(SRC)],'original_cvae_sha256':EXPECTED[str(CKPT)],
        'adapted_cvae_sha256':sha(BEST),'adapted_trainable_parameters':n_train,
        'total_parameters':n_all,'trainable_pct':100*n_train/n_all,
        'zinc_training_support':train_val_support.to_dict('records'),
        'external_generic_coverage':coverage.to_dict('records'),
        'zinc_validation_decode_diagnostic':selected_decode,
        'scientific_scope':'Only ZINC train and validation used for model adaptation, checkpoint selection and decode audit. ChEMBL chemical structures used only to seal predefined external generic-scaffold-disjoint anchors. Original pretrained weights are reused but a subset is fine-tuned, so NOT zero-shot. Teacher, residual MLP and external chemical performance NOT evaluated yet.',
        'outputs':{'best_checkpoint':str(BEST),'external_anchor_manifest':str(OUT/'STEP4B_SEALED_EXTERNAL_ANCHORS.csv.gz')}}
write_json(report,OUT/'STEP4B_FINAL_SUMMARY.json')
(OUT/'STEP4B_RESULTS.md').write_text('# Step 4B — O/S conditioning adaptation\n\n'+
 'Checkpoint selected on ZINC validation only.\n\n'+
 '## External source scaffold-disjoint coverage\n\n'+coverage.to_markdown(index=False)+
 '\n\n## ZINC validation-only decoding\n\n'+decode_df.to_markdown(index=False)+
 '\n\n'+report['scientific_scope']+'\n')
print('\n'+'='*78+'\nSTEP 4B COMPLETE — CONDITIONING ADAPTED, ChEMBL TEST SEALED\n'+'='*78)
print('Best ZINC-validation epoch:',best_epoch,'| objective:',best_val)
print('BEST CHECKPOINT:',BEST)
print('GENERIC SCAFFOLD-DISJOINT EXTERNAL ANCHORS:',OUT/'STEP4B_SEALED_EXTERNAL_ANCHORS.csv.gz')
print('SUMMARY:',OUT/'STEP4B_FINAL_SUMMARY.json')
print('Next: new O/S optimizer teacher + direct residual MLP, trained on ZINC train only.')
