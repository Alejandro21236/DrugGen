#!/usr/bin/env python3
from __future__ import annotations

import argparse, json, math, random, re
from pathlib import Path
import argparse, json, math, random, re, os
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix
)

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, QED, Descriptors, Lipinski
    from rdkit.DataStructs import ConvertToNumpyArray
except Exception as e:
    raise ImportError('RDKit is required.') from e

PAD, BOS, EOS, UNK = '<PAD>', '<BOS>', '<EOS>', '<UNK>'


def seed_all(seed:int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def ensure(p:Path)->Path:
    p.mkdir(parents=True, exist_ok=True); return p


def jload(p:Path|str):
    with open(p) as f: return json.load(f)


def jsave(p:Path|str, o:Any):
    with open(p, 'w') as f: json.dump(o, f, indent=2, sort_keys=True)


def load_case_table(path:Path)->pd.DataFrame:
    df = pd.read_csv(path, sep='\t', low_memory=False)
    if 'case_id' not in df.columns:
        raise ValueError(f'{path} missing case_id')
    df['case_id'] = df['case_id'].astype(str).str.upper()
    return df.set_index('case_id')


def normalize_drug_name(x)->str:
    s = str(x).strip().replace('-', '_').replace(' ', '_')
    return re.sub(r'[^A-Za-z0-9_]+', '', s)


def fit_transform_rna(train_ids, val_ids, rna_raw, n_pca, var_quantile, seed):
    Xtr = rna_raw.loc[train_ids].apply(pd.to_numeric, errors='coerce')
    Xva = rna_raw.loc[val_ids].apply(pd.to_numeric, errors='coerce')
    med = Xtr.median(axis=0)
    Xtr = Xtr.fillna(med).fillna(0.0); Xva = Xva.fillna(med).fillna(0.0)
    var = Xtr.var(axis=0); thr = float(var.quantile(var_quantile))
    keep = var[var >= thr].index.tolist()
    if len(keep) < 2:
        keep = var.sort_values(ascending=False).head(min(512, len(var))).index.tolist()
    sc = StandardScaler(); A = sc.fit_transform(Xtr[keep].values); B = sc.transform(Xva[keep].values)
    k = min(n_pca, A.shape[0]-1, A.shape[1])
    if k < 2:
        cols = [f'RNA{i+1}' for i in range(A.shape[1])]
        return pd.DataFrame(A,index=train_ids,columns=cols), pd.DataFrame(B,index=val_ids,columns=cols), {'n_kept_genes':len(keep),'pca_dim':A.shape[1],'kept_genes':keep}
    pca = PCA(n_components=k, random_state=seed)
    Ztr = pca.fit_transform(A); Zva = pca.transform(B); cols=[f'RNA_PC{i+1}' for i in range(k)]
    return pd.DataFrame(Ztr,index=train_ids,columns=cols), pd.DataFrame(Zva,index=val_ids,columns=cols), {'n_kept_genes':len(keep),'pca_dim':k,'explained_variance_sum':float(pca.explained_variance_ratio_.sum()),'kept_genes':keep}


def fit_transform_simple(train_ids, val_ids, df):
    Xtr = df.loc[train_ids].apply(pd.to_numeric, errors='coerce')
    Xva = df.loc[val_ids].apply(pd.to_numeric, errors='coerce')
    med = Xtr.median(axis=0)
    Xtr = Xtr.fillna(med).fillna(0.0); Xva = Xva.fillna(med).fillna(0.0)
    sc = StandardScaler()
    return pd.DataFrame(sc.fit_transform(Xtr),index=train_ids,columns=df.columns), pd.DataFrame(sc.transform(Xva),index=val_ids,columns=df.columns), {'columns':df.columns.tolist()}


def parse_coord(x):
    if isinstance(x,(tuple,list)) and len(x)>=2: return float(x[0]), float(x[1])
    vals = re.findall(r'-?\d+\.?\d*', str(x))
    return (float(vals[0]), float(vals[1])) if len(vals)>=2 else (0.0, 0.0)


def mol_from_smiles(s):
    try:
        m = Chem.MolFromSmiles(str(s))
        if m is None: return None
        Chem.SanitizeMol(m); return m
    except Exception:
        return None


def canonical_smiles(s):
    m = mol_from_smiles(s)
    return Chem.MolToSmiles(m, canonical=True) if m is not None else ''


def fp_from_smiles(s, bits=512):
    m = mol_from_smiles(s)
    if m is None: return None
    fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=bits)
    arr = np.zeros((bits,), dtype=np.float32); ConvertToNumpyArray(fp, arr)
    return arr


def tanimoto(a,b):
    if a is None or b is None: return np.nan
    aa = np.asarray(a) > 0.5; bb = np.asarray(b) > 0.5
    return float(np.logical_and(aa,bb).sum() / (np.logical_or(aa,bb).sum() + 1e-12))


def sa_heuristic(m):
    if m is None: return np.nan
    mw = Descriptors.MolWt(m); rings = Lipinski.RingCount(m); rot = Lipinski.NumRotatableBonds(m)
    chiral = len(Chem.FindMolChiralCenters(m, includeUnassigned=True))
    hetero = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() not in (1,6))
    return float(min(max(1.0 + 0.002*max(mw-300,0) + 0.15*rings + 0.05*rot + 0.1*chiral + 0.01*hetero, 1.0), 10.0))


def mol_props(smiles):
    m = mol_from_smiles(smiles)
    if m is None:
        return {'rdkit_valid':0,'qed':np.nan,'sa_score':np.nan,'mol_wt':np.nan,'logp':np.nan,'hbd':np.nan,'hba':np.nan,'rot_bonds':np.nan,'ring_count':np.nan}
    return {
        'rdkit_valid':1,
        'qed':float(QED.qed(m)),
        'sa_score':sa_heuristic(m),
        'mol_wt':float(Descriptors.MolWt(m)),
        'logp':float(Descriptors.MolLogP(m)),
        'hbd':float(Descriptors.NumHDonors(m)),
        'hba':float(Descriptors.NumHAcceptors(m)),
        'rot_bonds':float(Descriptors.NumRotatableBonds(m)),
        'ring_count':float(Descriptors.RingCount(m)),
    }


def ids_to_smiles(ids, inv_vocab):
    toks=[]
    for i in ids:
        tok = inv_vocab.get(str(int(i)), inv_vocab.get(int(i), UNK))
        if tok in (PAD, BOS, UNK): continue
        if tok == EOS: break
        toks.append(tok)
    if not toks: return ''
    try:
        import selfies as sf
        return sf.decoder(''.join(toks))
    except Exception:
        return ''


def load_target_map(path:Path):
    df = pd.read_csv(path, sep='\t' if path.suffix.lower() in ['.tsv','.txt'] else ',')
    if not {'normalized_name','target_gene'}.issubset(df.columns):
        raise ValueError('target map must contain exactly at least normalized_name and target_gene')
    df = df[['normalized_name','target_gene']].dropna().copy()
    df['normalized_name'] = df['normalized_name'].map(normalize_drug_name)
    df['target_gene'] = df['target_gene'].astype(str).str.upper().str.strip()
    return dict(zip(df['normalized_name'], df['target_gene'])), sorted(df['target_gene'].unique().tolist())


def attach_event_targets(events:pd.DataFrame, target_map:Dict[str,str]):
    events = events.copy()
    mapped_name=[]
    target=[]

    has_existing_target = 'target_gene' in events.columns

    for _,r in events.iterrows():
        existing_tg = None
        if has_existing_target and not pd.isna(r.get('target_gene', np.nan)):
            existing_tg = str(r.get('target_gene')).upper().strip()
            if existing_tg in ('', 'NA', 'NAN', 'NONE'):
                existing_tg = None

        vals=[]
        for c in ['normalized_name','raw_agent','agent','drug_name','therapy_name','mapped_drug_name']:
            if c in events.columns and not pd.isna(r.get(c, np.nan)):
                vals.append(normalize_drug_name(r[c]))

        hit_name=''
        hit_target=None

        for v in vals:
            if v in target_map:
                hit_name=v
                hit_target=target_map[v]
                break

        if not hit_name and vals:
            hit_name=vals[0]

        # Preserve explicit target_gene if present.
        if existing_tg is not None:
            hit_target = existing_tg

        mapped_name.append(hit_name)
        target.append(hit_target)

    events['mapped_drug_name'] = mapped_name
    events['target_gene'] = target
    return events


def map_categories(vals):
    cats = sorted([str(v) for v in pd.Series(vals).dropna().astype(str).unique().tolist()])
    return {c:i for i,c in enumerate(cats)}


def onehot(idx,n):
    x=np.zeros(n,dtype=np.float32)
    if idx is not None and 0 <= idx < n: x[idx]=1.0
    return x


class MolLibrary(Dataset):
    def __init__(self, smiles_index_path:Path, vocab_path:Path, inv_vocab_path:Path):
        self.df = pd.read_csv(smiles_index_path, sep='\t')
        need=['raw_name','normalized_name','smiles','selfies_ids_file','morgan_file','descriptor_file']
        miss=[c for c in need if c not in self.df.columns]
        if miss: raise ValueError(f'smiles_selfies_index.tsv missing {miss}')
        self.df = self.df.dropna(subset=['smiles','selfies_ids_file','morgan_file']).copy().reset_index(drop=True)
        self.vocab = jload(vocab_path); self.inv_vocab = jload(inv_vocab_path)
        self.pad_id=int(self.vocab[PAD]); self.bos_id=int(self.vocab[BOS]); self.eos_id=int(self.vocab[EOS])
        self.max_len=int(np.load(self.df.iloc[0]['selfies_ids_file'],allow_pickle=False).reshape(-1).shape[0])
        self.morgan_dim=int(np.load(self.df.iloc[0]['morgan_file'],allow_pickle=False).reshape(-1).shape[0])
        self.desc_dim=int(np.load(self.df.iloc[0]['descriptor_file'],allow_pickle=False).reshape(-1).shape[0]) if Path(str(self.df.iloc[0]['descriptor_file'])).exists() else 0


class DrugStore:
    def __init__(self, events:pd.DataFrame, type_map:Dict[str,int]):
        self.cache={}; self.type_map=type_map; self.type_dim=max(len(type_map),1)
        files=events['morgan_file'].dropna().astype(str).unique().tolist()
        d=None
        for f in files:
            if Path(f).exists(): d=int(np.load(f,allow_pickle=False).reshape(-1).shape[0]); break
        if d is None: raise ValueError('Could not infer Morgan dim from therapy_events.tsv')
        self.morgan_dim=d
        desc_files=events['descriptor_file'].dropna().astype(str).unique().tolist() if 'descriptor_file' in events.columns else []
        dd=0
        for f in desc_files:
            if Path(f).exists(): dd=int(np.load(f,allow_pickle=False).reshape(-1).shape[0]); break
        self.desc_dim=dd
    @property
    def event_dim(self): return int(self.morgan_dim + self.desc_dim + self.type_dim)
    def load_vec(self,path):
        if path not in self.cache: self.cache[path]=np.load(path,allow_pickle=False).reshape(-1).astype(np.float32)
        return self.cache[path]
    def event_vec(self,row):
        m=self.load_vec(str(row['morgan_file']))
        d=self.load_vec(str(row['descriptor_file'])) if self.desc_dim>0 and Path(str(row['descriptor_file'])).exists() else np.zeros((self.desc_dim,),dtype=np.float32)
        typ=str(row['treatment_type']) if 'treatment_type' in row and not pd.isna(row['treatment_type']) else ''
        return np.concatenate([m,d,onehot(self.type_map.get(typ,None),self.type_dim)],0).astype(np.float32)
    def seq_ids(self,row): return np.load(str(row['selfies_ids_file']),allow_pickle=False).reshape(-1).astype(np.int64)


def build_patch_meta(coord, centroids, cell_types, n, cell_type_dim):
    x,y=parse_coord(coord); m=np.zeros(6+cell_type_dim,dtype=np.float32)
    m[0]=x/10000.0; m[1]=y/10000.0; m[2]=float(n); m[3]=math.log1p(float(n))
    if isinstance(centroids,list) and len(centroids):
        try:
            a=np.asarray(centroids,dtype=np.float32).reshape(-1,2); m[4]=float(a[:,0].mean())/10000.0; m[5]=float(a[:,1].mean())/10000.0
        except Exception: pass
    if isinstance(cell_types,list) and len(cell_types):
        h=np.zeros(cell_type_dim,dtype=np.float32)
        for t in cell_types:
            try:
                ti=int(t)
                if 0 <= ti < cell_type_dim: h[ti]+=1
            except Exception: pass
        if h.sum()>0: h/=h.sum()
        m[6:]=h
    return m


def load_hist(paths, patch_dim, cell_dim, cell_type_dim, max_patches, max_cells, train):
    patch=[]; meta=[]; cells=[]; sid=[]; s=0
    for p in paths:
        try: x=np.load(p,allow_pickle=True)
        except Exception: continue
        if isinstance(x,np.ndarray) and x.dtype != object:
            a=np.asarray(x,dtype=np.float32); a=a.reshape(-1,a.shape[-1]) if a.ndim>1 else a.reshape(1,-1)
            for r in a:
                if r.size == patch_dim:
                    patch.append(r); meta.append(np.zeros(6+cell_type_dim,dtype=np.float32)); cells.append(np.zeros((1,cell_dim),dtype=np.float32)); sid.append(s)
            s+=1; continue
        obj=x.item() if isinstance(x,np.ndarray) and x.dtype==object and x.shape==() else None
        if not isinstance(obj,dict): continue
        for coord,d in obj.items():
            if not isinstance(d,dict): continue
            pe=d.get('patch_embeddings',None)
            if not isinstance(pe,np.ndarray): continue
            pe=np.asarray(pe,dtype=np.float32).reshape(-1)
            if pe.size != patch_dim: continue
            cl=[]
            ce=d.get('cell_embeddings',[])
            if isinstance(ce,list):
                for c in ce[:max_cells]:
                    if isinstance(c,np.ndarray):
                        cc=np.asarray(c,dtype=np.float32).reshape(-1)
                        if cc.size == cell_dim: cl.append(cc)
            ca=np.vstack(cl).astype(np.float32) if cl else np.zeros((1,cell_dim),dtype=np.float32)
            patch.append(pe); cells.append(ca); meta.append(build_patch_meta(coord,d.get('cell_centroids',[]),d.get('cell_types',[]),len(cl),cell_type_dim)); sid.append(s)
        s+=1
    if not patch: raise ValueError('No usable histology tokens')
    if len(patch)>max_patches:
        idx=np.random.choice(len(patch),max_patches,replace=False) if train else np.arange(max_patches)
        patch=[patch[i] for i in idx]; meta=[meta[i] for i in idx]; cells=[cells[i] for i in idx]; sid=[sid[i] for i in idx]
    return {'patch':torch.tensor(np.vstack(patch),dtype=torch.float32),'meta':torch.tensor(np.vstack(meta),dtype=torch.float32),'slide_id':torch.tensor(np.asarray(sid,dtype=np.int64),dtype=torch.long),'cells':[torch.tensor(c,dtype=torch.float32) for c in cells]}


class CaseDataset(Dataset):
    def __init__(self, case_ids, rna, hall, clin, hist_paths, events, drug_store, target_to_idx, dims, args, train:bool):
        self.case_ids=list(case_ids); self.rna=rna; self.hall=hall; self.clin=clin; self.hist_paths=hist_paths
        self.events=events; self.ds=drug_store; self.target_to_idx=target_to_idx; self.dims=dims; self.args=args; self.train=train
        self.by_case={c:g.copy() for c,g in events.groupby('case_id')} if len(events) else {}
    def __len__(self): return len(self.case_ids)
    def __getitem__(self,i):
        cid=self.case_ids[i]
        h=load_hist(self.hist_paths[cid], self.dims['patch_dim'], self.dims['cell_dim'], self.dims['cell_type_dim'], self.args.max_patches, self.args.max_cells, self.train)
        ev=self.by_case.get(cid,pd.DataFrame())
        therapy=[]; seq=[]; target_idx=[]; pos_targets=[]; neg_targets=[]; drug_names=[]
        if len(ev):
            for _,r in ev.iterrows():
                if 'morgan_file' in r and not pd.isna(r['morgan_file']) and Path(str(r['morgan_file'])).exists():
                    therapy.append(self.ds.event_vec(r))
                tg=r.get('target_gene',None)
                if isinstance(tg,str) and tg in self.target_to_idx:
                    ti=int(self.target_to_idx[tg])
                    # Molecule reconstruction examples use mapped drugs, regardless of response prediction. There is no response head.
                    if 'selfies_ids_file' in r and not pd.isna(r['selfies_ids_file']) and Path(str(r['selfies_ids_file'])).exists():
                        seq.append(self.ds.seq_ids(r)); target_idx.append(ti); drug_names.append(str(r.get('mapped_drug_name','')))
                    # Response labels are only target/anchor priors, not response prediction.
                    if int(r.get('response_observed',0)) == 1 and not pd.isna(r.get('response_bin',np.nan)):
                        if float(r['response_bin']) >= 0.5: pos_targets.append(ti)
                        else: neg_targets.append(ti)
        th=torch.tensor(np.vstack(therapy),dtype=torch.float32) if therapy else torch.zeros((0,self.ds.event_dim),dtype=torch.float32)
        sq=torch.tensor(np.vstack(seq),dtype=torch.long) if seq else torch.zeros((0,self.args.max_selfies_len),dtype=torch.long)
        ti=torch.tensor(target_idx,dtype=torch.long) if target_idx else torch.zeros((0,),dtype=torch.long)
        return {'case_id':cid,'rna':torch.tensor(self.rna.loc[cid].values.astype(np.float32)),'hallmark':torch.tensor(self.hall.loc[cid].values.astype(np.float32)),'clinical':torch.tensor(self.clin.loc[cid].values.astype(np.float32)),'histology':h,'therapy_hist':th,'mol_seq':sq,'mol_target_idx':ti,'pos_targets':torch.tensor(pos_targets,dtype=torch.long),'neg_targets':torch.tensor(neg_targets,dtype=torch.long),'drug_names':drug_names}


def case_collate(b):
    return {'case_id':[x['case_id'] for x in b],'rna':torch.stack([x['rna'] for x in b]),'hallmark':torch.stack([x['hallmark'] for x in b]),'clinical':torch.stack([x['clinical'] for x in b]),'histology':[x['histology'] for x in b],'therapy_hist':[x['therapy_hist'] for x in b],'mol_seq':[x['mol_seq'] for x in b],'mol_target_idx':[x['mol_target_idx'] for x in b],'pos_targets':[x['pos_targets'] for x in b],'neg_targets':[x['neg_targets'] for x in b],'drug_names':[x['drug_names'] for x in b]}


class GatedAttention(nn.Module):
    def __init__(self,d,a): super().__init__(); self.v=nn.Linear(d,a); self.u=nn.Linear(d,a); self.w=nn.Linear(a,1)
    def forward(self,x,dim=0,mask=None):
        s=self.w(torch.tanh(self.v(x))*torch.sigmoid(self.u(x))).squeeze(-1)
        if mask is not None: s=s.masked_fill(~mask,-1e9)
        w=torch.softmax(s,dim=dim)
        return (w.unsqueeze(-1)*x).sum(dim=dim), w


class MLPBranch(nn.Module):
    def __init__(self,inp,hid,out,drop):
        super().__init__(); self.net=nn.Sequential(nn.Linear(inp,hid),nn.LayerNorm(hid),nn.GELU(),nn.Dropout(drop),nn.Linear(hid,out),nn.LayerNorm(out),nn.GELU())
    def forward(self,x): return self.net(x)


class HistologyEncoder(nn.Module):
    def __init__(self,patch_dim,cell_dim,meta_dim,hidden):
        super().__init__(); self.pp=nn.Sequential(nn.Linear(patch_dim,hidden),nn.LayerNorm(hidden),nn.GELU()); self.cp=nn.Sequential(nn.Linear(cell_dim,hidden),nn.LayerNorm(hidden),nn.GELU()); self.mp=nn.Sequential(nn.Linear(meta_dim,64),nn.LayerNorm(64),nn.GELU()); self.ca=GatedAttention(hidden,64); self.pa=GatedAttention(hidden,128); self.fuse=nn.Sequential(nn.Linear(hidden+hidden+64,hidden),nn.LayerNorm(hidden),nn.GELU())
    def one(self,item,dev):
        p=item['patch'].to(dev); m=item['meta'].to(dev); ph=self.pp(p); mh=self.mp(m); toks=[]
        for i in range(p.shape[0]):
            ch=self.cp(item['cells'][i].to(dev)); cp,_=self.ca(ch,0); toks.append(self.fuse(torch.cat([ph[i],cp,mh[i]],-1)))
        T=torch.stack(toks,0); pool,w=self.pa(T,0); return pool
    def forward(self,items,dev): return torch.stack([self.one(x,dev) for x in items])


class TherapyEncoder(nn.Module):
    def __init__(self,event_dim,hidden,out):
        super().__init__(); self.empty=nn.Parameter(torch.zeros(out)); self.proj=nn.Sequential(nn.Linear(event_dim,hidden),nn.LayerNorm(hidden),nn.GELU(),nn.Linear(hidden,out),nn.LayerNorm(out),nn.GELU()); self.att=GatedAttention(out,64)
    def forward(self,sets,dev):
        pools=[]
        for x in sets:
            x=x.to(dev)
            pools.append(self.empty if x.shape[0]==0 else self.att(self.proj(x),0)[0])
        return torch.stack(pools,0)


class ConditionalMoleculeVAE(nn.Module):
    def __init__(self,vocab_size,emb_dim,hidden_dim,latent_dim,cond_dim,max_len,pad_id,bos_id,eos_id):
        super().__init__(); self.latent_dim=latent_dim; self.max_len=max_len; self.pad_id=pad_id; self.bos_id=bos_id; self.eos_id=eos_id
        self.emb=nn.Embedding(vocab_size,emb_dim,padding_idx=pad_id); self.enc=nn.GRU(emb_dim,hidden_dim,batch_first=True,bidirectional=True)
        self.mu=nn.Linear(hidden_dim*2,latent_dim); self.lv=nn.Linear(hidden_dim*2,latent_dim)
        self.z2h=nn.Linear(latent_dim+cond_dim,hidden_dim); self.dec=nn.GRU(emb_dim+latent_dim+cond_dim,hidden_dim,batch_first=True); self.out=nn.Linear(hidden_dim,vocab_size)
    def reparam(self,mu,lv): return mu + torch.randn_like(mu)*torch.exp(0.5*torch.clamp(lv,-8,8)) if self.training else mu
    def encode(self,seq):
        e=self.emb(seq); _,h=self.enc(e); h=torch.cat([h[-2],h[-1]],1); mu=self.mu(h); lv=self.lv(h); return self.reparam(mu,lv),mu,lv
    def decode_train(self,z,cond,seq):
        inp=seq[:,:-1]; e=self.emb(inp); zz=z.unsqueeze(1).expand(-1,inp.shape[1],-1); cc=cond.unsqueeze(1).expand(-1,inp.shape[1],-1); h0=torch.tanh(self.z2h(torch.cat([z,cond],1))).unsqueeze(0); o,_=self.dec(torch.cat([e,zz,cc],-1),h0); return self.out(o)
    def loss(self,seq,cond,beta=0.001):
        z,mu,lv=self.encode(seq); logits=self.decode_train(z,cond,seq); target=seq[:,1:]
        ce=F.cross_entropy(logits.reshape(-1,logits.shape[-1]),target.reshape(-1),ignore_index=self.pad_id)
        kl=-0.5*torch.mean(1+lv-mu.pow(2)-lv.exp())
        return ce+beta*kl, ce, kl, z
    @torch.no_grad()
    def decode_greedy(self,z,cond,inv_vocab):
        B=z.shape[0]; dev=z.device; prev=torch.full((B,1),self.bos_id,dtype=torch.long,device=dev); h=torch.tanh(self.z2h(torch.cat([z,cond],1))).unsqueeze(0); seq=[]
        for _ in range(self.max_len-1):
            e=self.emb(prev[:,-1:]); zz=z.unsqueeze(1); cc=cond.unsqueeze(1); o,h=self.dec(torch.cat([e,zz,cc],-1),h); nxt=torch.argmax(self.out(o[:,-1]),1); seq.append(nxt.cpu().numpy()); prev=torch.cat([prev,nxt.view(B,1)],1)
        arr=np.stack(seq,1); return [ids_to_smiles(arr[i],inv_vocab) for i in range(B)]


class TargetAnchorVAE(nn.Module):
    def __init__(self,dims,n_targets,vocab_size,args,pad_id,bos_id,eos_id):
        super().__init__(); fs=args.fusion_dim

        self.hist=HistologyEncoder(
            dims['patch_dim'],
            dims['cell_dim'],
            dims['hist_meta_dim'],
            args.hist_hidden
        )

        self.rna=MLPBranch(
            dims['rna_dim'],
            args.rna_hidden,
            args.branch_dim,
            args.dropout
        )

        self.hall=MLPBranch(
            dims['hallmark_dim'],
            128,
            64,
            args.dropout
        )

        self.clin=MLPBranch(
            dims['clinical_dim'],
            64,
            32,
            args.dropout
        )

        self.ther=TherapyEncoder(
            dims['therapy_event_dim'],
            256,
            128
        )

        self.proj=nn.ModuleList([
            nn.Linear(x,fs) for x in [
                args.hist_hidden,
                args.branch_dim,
                64,
                32,
                128
            ]
        ])

        self.mod_gate=GatedAttention(fs,64)

        self.patient=nn.Sequential(
            nn.Linear(fs,args.patient_dim),
            nn.LayerNorm(args.patient_dim),
            nn.GELU(),
            nn.Dropout(args.dropout),
            nn.Linear(args.patient_dim,args.patient_dim),
            nn.LayerNorm(args.patient_dim),
            nn.GELU()
        )

        # Always-on auxiliary reconstruction heads.
        # These keep the loss graph-connected even when target/molecule supervision is absent.
        self.dec_rna=nn.Sequential(
            nn.Linear(args.patient_dim,args.patient_dim),
            nn.LayerNorm(args.patient_dim),
            nn.GELU(),
            nn.Linear(args.patient_dim,dims['rna_dim'])
        )

        self.dec_hall=nn.Sequential(
            nn.Linear(args.patient_dim,128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128,dims['hallmark_dim'])
        )

        self.dec_clin=nn.Sequential(
            nn.Linear(args.patient_dim,64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64,dims['clinical_dim'])
        )

        self.dec_ther=nn.Sequential(
            nn.Linear(args.patient_dim,128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128,128)
        )

        self.target_logits=nn.Linear(args.patient_dim,n_targets)
        self.target_emb=nn.Embedding(n_targets,args.target_dim)

        self.anchor_proj=nn.Sequential(
            nn.Linear(dims['therapy_event_dim'],args.anchor_dim),
            nn.LayerNorm(args.anchor_dim),
            nn.GELU()
        )

        self.anchor_score=nn.Sequential(
            nn.Linear(args.patient_dim+args.target_dim+args.anchor_dim,args.anchor_dim),
            nn.GELU(),
            nn.Linear(args.anchor_dim,1)
        )

        self.cond_dim=args.patient_dim+args.target_dim+args.anchor_dim
        
        self.patient_noanchor = nn.Sequential(nn.Linear(args.patient_dim + args.target_dim, args.patient_dim), nn.GELU(), nn.Linear(args.patient_dim, 1))
        self.anchor_nopatient = nn.Sequential(nn.Linear(args.target_dim + args.anchor_dim, args.anchor_dim), nn.GELU(), nn.Linear(args.anchor_dim, 1))
        self.cond_Npatient = args.target_dim+args.anchor_dim
        
        self.cond_Nanchor = args.patient_dim+args.target_dim
        self.mol = ConditionalMoleculeVAE(
            vocab_size,
            args.selfies_emb,
            args.selfies_hidden,
            args.mol_latent_dim,
            self.cond_dim,          # patient + target + anchor
            args.max_selfies_len,
            pad_id,
            bos_id,
            eos_id,
        )

        self.molnopatient = ConditionalMoleculeVAE(
            vocab_size,
            args.selfies_emb,
            args.selfies_hidden,
            args.mol_latent_dim,
            self.cond_Npatient,     # target + anchor
            args.max_selfies_len,
            pad_id,
            bos_id,
            eos_id,
        )

        self.molnoanchor = ConditionalMoleculeVAE(
            vocab_size,
            args.selfies_emb,
            args.selfies_hidden,
            args.mol_latent_dim,
            self.cond_Nanchor,      # patient + target
            args.max_selfies_len,
            pad_id,
            bos_id,
            eos_id,
        )
    def patient_forward(self,b,dev):
        hs=self.hist(b['histology'],dev)
        rs=self.rna(b['rna'].to(dev))
        ps=self.hall(b['hallmark'].to(dev))
        cs=self.clin(b['clinical'].to(dev))
        ts=self.ther(b['therapy_hist'],dev)

        mods=torch.stack([
            self.proj[0](hs),
            self.proj[1](rs),
            self.proj[2](ps),
            self.proj[3](cs),
            self.proj[4](ts)
        ],1)

        fused,mw=self.mod_gate(mods,1)
        z=self.patient(fused)

        scores=self.target_logits(z)

        return {
            'z':z,
            'target_scores':scores,
            'target_weights':torch.softmax(scores,1),
            'mod_w':mw,

            # Auxiliary outputs.
            'rna_recon':self.dec_rna(z),
            'hall_recon':self.dec_hall(z),
            'clin_recon':self.dec_clin(z),
            'ther_recon':self.dec_ther(z),
            'ther_summary':ts
        }

    def anchor_context_one(self,z_i,target_i,anchor_bank,dev, args):
        anchors=anchor_bank.get(int(target_i),None)

        if anchors is None or anchors['event_vec'].numel()==0:
            return (
                torch.zeros((self.anchor_proj[-2].normalized_shape[0],),device=dev),
                torch.zeros((0,),device=dev)
            )

        ev=anchors['event_vec'].to(dev)
        ah=self.anchor_proj(ev)

        te=self.target_emb(
            torch.tensor([int(target_i)],device=dev)
        ).repeat(ah.shape[0],1)

        zz=z_i.view(1,-1).repeat(ah.shape[0],1)
        if args.vectorablate == "anchor":
            sc = self.patient_noanchor(torch.cat([zz, te], 1)).squeeze(1)
        elif args.vectorablate == "patient":
            sc = self.anchor_nopatient(torch.cat([te, ah], 1)).squeeze(1)
        else:
            sc = self.anchor_score(torch.cat([zz, te, ah], 1)).squeeze(1)

        w=torch.softmax(sc,0)

        return (w.view(-1,1)*ah).sum(0), w

    def conditions_for_events(self,z,nested_target_idx,anchor_bank,dev,args):
        cond=[]

        for i,tidx in enumerate(nested_target_idx):
            for ti in tidx.tolist():
                ac,_=self.anchor_context_one(z[i],ti,anchor_bank,dev, args)

                te=self.target_emb(
                    torch.tensor([ti],device=dev)
                ).squeeze(0)

                cond.append(torch.cat([z[i],te,ac],0))

        return torch.stack(cond,0) if cond else torch.zeros((0,self.cond_dim),device=dev)

def build_anchor_bank(mollib, drug_store, target_map, target_to_idx):
    target_to_items={}
    rows=[]
    for _,r in mollib.df.iterrows():
        nm=normalize_drug_name(r['normalized_name']); tg=target_map.get(nm,None)
        if tg is None or tg not in target_to_idx: continue
        ti=target_to_idx[tg]
        seq=np.load(r['selfies_ids_file'],allow_pickle=False).reshape(-1).astype(np.int64)
        m=np.load(r['morgan_file'],allow_pickle=False).reshape(-1).astype(np.float32)
        d=np.load(r['descriptor_file'],allow_pickle=False).reshape(-1).astype(np.float32) if Path(str(r['descriptor_file'])).exists() and drug_store.desc_dim>0 else np.zeros((drug_store.desc_dim,),dtype=np.float32)
        ev=np.concatenate([m,d,np.zeros((drug_store.type_dim,),dtype=np.float32)],0).astype(np.float32)
        item={'name':nm,'target_gene':tg,'smiles':str(r['smiles']),'seq':seq,'event_vec':ev}
        target_to_items.setdefault(ti,[]).append(item)
        rows.append({k:v for k,v in item.items() if k not in ['seq','event_vec']})
    bank={}
    for ti,items in target_to_items.items():
        bank[ti]={'name':[x['name'] for x in items], 'target_gene':items[0]['target_gene'], 'smiles':[x['smiles'] for x in items], 'seq':torch.tensor(np.vstack([x['seq'] for x in items]),dtype=torch.long), 'event_vec':torch.tensor(np.vstack([x['event_vec'] for x in items]),dtype=torch.float32)}
    return bank, pd.DataFrame(rows)


def target_prior_loss(scores,pos_targets,neg_targets,w_pos=1.0,w_neg=0.35):
    losses=[]; dev=scores.device

    for i,pos in enumerate(pos_targets):
        pos=pos.to(dev); neg=neg_targets[i].to(dev)
        if pos.numel():
            # positive response only says this target was useful as an anchor, not that the model predicts response.
            for ti in pos: losses.append(F.cross_entropy(scores[i].view(1,-1),ti.view(1))*w_pos)
        if neg.numel():
            for ti in neg: losses.append(F.binary_cross_entropy_with_logits(scores[i,ti].view(1),torch.zeros(1,device=dev))*w_neg)
    return torch.stack(losses).mean() if losses else torch.tensor(0.0,device=dev)

def _safe_auc(y,p,average):
    try:
        return float(roc_auc_score(y,p,average=average))
    except ValueError:
        return float("nan")

def save_target_metrics(logits,pos_targets,fold,out_dir,class_names=None,topk=(1,3,5),threshold=0.5,case_ids=None):
    os.makedirs(out_dir,exist_ok=True)
    logits=torch.as_tensor(logits).float().cpu()
    probs=torch.softmax(logits,dim=1).numpy()
    n,c=probs.shape
    y=np.zeros((n,c),dtype=np.int32)
    for i,t in enumerate(pos_targets):
        idx=torch.as_tensor(t,dtype=torch.long).cpu().numpy()
        idx=idx[(idx>=0)&(idx<c)]
        y[i,idx]=1
    names=class_names or [f"class_{i}" for i in range(c)]
    if len(names)!=c: raise ValueError(f"class_names has {len(names)} entries but model has {c} classes")
    if case_ids is None: case_ids=list(range(n))
    if len(case_ids)!=n: raise ValueError(f"case_ids has {len(case_ids)} entries but predictions have {n}")

    order=np.argsort(-probs,axis=1)
    pred=np.zeros_like(y)
    pred[np.arange(n),order[:,0]]=1

    per_class=[]; sens=[]; spec=[]; baccs=[]
    for j,name in enumerate(names):
        yt,yp,ys=y[:,j],pred[:,j],probs[:,j]
        tn,fp,fn,tp=confusion_matrix(yt,yp,labels=[0,1]).ravel()
        se=tp/(tp+fn) if tp+fn else np.nan
        sp=tn/(tn+fp) if tn+fp else np.nan
        f1=f1_score(yt,yp,zero_division=0)
        ba=(se+sp)/2 if np.isfinite(se) and np.isfinite(sp) else np.nan
        auc=_safe_auc(yt,ys,None)
        sens.append(se); spec.append(sp); baccs.append(ba)
        per_class.append({"fold":int(fold),"class_index":j,"class_name":name,"support":int(yt.sum()),"AUROC":auc,"sensitivity":se,"specificity":sp,"F1":f1,"balanced_accuracy":ba,"TP":int(tp),"FP":int(fp),"TN":int(tn),"FN":int(fn)})

    valid_positive=np.array([bool(y[i].any()) for i in range(n)])
    ranks=[]; reciprocal_ranks=[]; top1_hits=[]; topk_metrics={}
    for i in range(n):
        positive=np.flatnonzero(y[i])
        rank=min((int(np.where(order[i]==j)[0][0])+1 for j in positive),default=np.nan)
        ranks.append(rank)
        reciprocal_ranks.append(1.0/rank if np.isfinite(rank) else np.nan)
        top1_hits.append(bool(len(positive) and order[i,0] in positive))

    for k in topk:
        kk=min(int(k),c)
        hits=[bool(y[i,order[i,:kk]].any()) for i in range(n) if valid_positive[i]]
        topk_metrics[f"top_{kk}_accuracy"]=float(np.mean(hits)) if hits else np.nan

    subset_hits=np.logical_and(y==1,pred==1).sum()
    predicted_total=pred.sum()
    positive_total=y.sum()

    summary={
        "fold":int(fold),
        "n_patients":int(n),
        "n_evaluable_patients":int(valid_positive.sum()),
        "n_classes":int(c),
        "AUROC_macro":_safe_auc(y,probs,"macro"),
        "AUROC_micro":_safe_auc(y,probs,"micro"),
        "AUROC_weighted":_safe_auc(y,probs,"weighted"),
        "sensitivity_macro":float(np.nanmean(sens)),
        "specificity_macro":float(np.nanmean(spec)),
        "F1_macro":float(f1_score(y,pred,average="macro",zero_division=0)),
        "F1_micro":float(f1_score(y,pred,average="micro",zero_division=0)),
        "F1_weighted":float(f1_score(y,pred,average="weighted",zero_division=0)),
        "balanced_accuracy_macro":float(np.nanmean(baccs)),
        "top1_accuracy":float(np.mean(np.asarray(top1_hits)[valid_positive])) if valid_positive.any() else np.nan,
        "mean_positive_rank":float(np.nanmean(ranks)) if valid_positive.any() else np.nan,
        "median_positive_rank":float(np.nanmedian(ranks)) if valid_positive.any() else np.nan,
        "mean_reciprocal_rank":float(np.nanmean(reciprocal_ranks)) if valid_positive.any() else np.nan,
        "micro_precision":float(subset_hits/predicted_total) if predicted_total else 0.0,
        "micro_recall":float(subset_hits/positive_total) if positive_total else 0.0,
        **topk_metrics
    }

    wide_rows=[]; paired_rows=[]
    for i,cid in enumerate(case_ids):
        positive=np.flatnonzero(y[i])
        wide={"fold":int(fold),"case_id":str(cid),"positive_targets":";".join(names[j] for j in positive),"top1_target":names[order[i,0]],"top1_probability":float(probs[i,order[i,0]]),"top1_correct":int(top1_hits[i]),"positive_target_rank":ranks[i],"reciprocal_rank":reciprocal_ranks[i]}
        for j,name in enumerate(names):
            class_rank=int(np.where(order[i]==j)[0][0])+1
            wide[f"true_{name}"]=int(y[i,j])
            wide[f"prob_{name}"]=float(probs[i,j])
            wide[f"rank_{name}"]=class_rank
            paired_rows.append({"fold":int(fold),"case_id":str(cid),"class_index":j,"class_name":name,"true_label":int(y[i,j]),"probability":float(probs[i,j]),"predicted_label":int(order[i,0]==j),"correct":int((order[i,0]==j)==bool(y[i,j])),"rank":class_rank})
        wide_rows.append(wide)

    pd.DataFrame([summary]).to_csv(f"{out_dir}/fold_{fold}_target_summary.csv",index=False)
    pd.DataFrame(per_class).to_csv(f"{out_dir}/fold_{fold}_target_per_class.csv",index=False)
    pd.DataFrame(wide_rows).to_csv(f"{out_dir}/fold_{fold}_target_predictions.csv",index=False)
    pd.DataFrame(paired_rows).to_csv(f"{out_dir}/fold_{fold}_paired_predictions.csv",index=False)
    with open(f"{out_dir}/fold_{fold}_target_metrics.json","w") as f: json.dump(summary,f,indent=2,allow_nan=True)

    print(f"Fold {fold}: macro AUC={summary['AUROC_macro']:.4f}, top-1={summary['top1_accuracy']:.4f}, top-3={summary.get('top_3_accuracy',float('nan')):.4f}, MRR={summary['mean_reciprocal_rank']:.4f}, mean rank={summary['mean_positive_rank']:.4f}")
    return summary

@torch.no_grad()
def collect_target_metric_inputs(model,loader,dev):
    model.eval()
    logits=[]; targets=[]; case_ids=[]
    for b in loader:
        out=model.patient_forward(b,dev)
        logits.append(out['target_scores'].detach().cpu())
        targets.extend([x.detach().cpu() for x in b['pos_targets']])
        case_ids.extend(b['case_id'])
    if not logits:
        raise RuntimeError('Validation loader produced no target predictions')
    return torch.cat(logits,dim=0),targets,case_ids


def collect_mol_examples(b,dev):
    seqs=[]
    target_idx=[]
    case_idx=[]

    for i,sq in enumerate(b['mol_seq']):
        if sq.numel()==0:
            continue

        sq = sq.to(dev)
        ti = b['mol_target_idx'][i].to(dev)

        if sq.shape[0] != ti.shape[0]:
            raise ValueError(
                f"mol_seq and mol_target_idx mismatch for case {b['case_id'][i]}: "
                f"{sq.shape[0]} vs {ti.shape[0]}"
            )

        seqs.append(sq)
        target_idx.append(ti)
        case_idx.extend([i] * sq.shape[0])

    if not seqs:
        return (
            torch.zeros((0,1),dtype=torch.long,device=dev),
            torch.zeros((0,),dtype=torch.long,device=dev),
            torch.zeros((0,),dtype=torch.long,device=dev)
        )

    return (
        torch.cat(seqs,0),
        torch.cat(target_idx,0),
        torch.tensor(case_idx,dtype=torch.long,device=dev)
    )


def build_conditions_for_mol_examples(model,z,case_idx,target_idx,anchor_bank,dev,args):
    cond=[]

    for ci,ti in zip(case_idx.tolist(), target_idx.tolist()):
        ac,_ = model.anchor_context_one(z[int(ci)], int(ti), anchor_bank, dev,args)
        te = model.target_emb(torch.tensor([int(ti)],device=dev)).squeeze(0)
        if args.vectorablate == 'patient':
            cond.append(torch.cat([te,ac],0))
        elif args.vectorablate == 'anchor':
            cond.append(torch.cat([z[int(ci)],te],0))
        else:
            cond.append(torch.cat([z[int(ci)], te, ac], 0))

    return torch.stack(cond,0) if cond else torch.zeros((0,model.cond_dim),device=dev)

def auxiliary_patient_loss(out,b,dev,args):
    lr = F.mse_loss(out['rna_recon'], b['rna'].to(dev))
    lh = F.mse_loss(out['hall_recon'], b['hallmark'].to(dev))
    lc = F.mse_loss(out['clin_recon'], b['clinical'].to(dev))
    lt = F.mse_loss(out['ther_recon'], out['ther_summary'].detach())

    loss = (
        args.w_rna_recon*lr
        + args.w_hall_recon*lh
        + args.w_clin_recon*lc
        + args.w_ther_recon*lt
    )

    return loss, lr, lh, lc, lt


def run_epoch(model,loader,opt,dev,args,anchor_bank):
    train = opt is not None
    model.train(train)

    sums = {k:0.0 for k in ['loss','target','mol','ce','kl','aux','rna_aux','hall_aux','clin_aux','ther_aux']}
    n = 0
    graphless = 0

    for b in loader:
        out = model.patient_forward(b,dev)

        lt = target_prior_loss(
            out['target_scores'],
            b['pos_targets'],
            b['neg_targets'],
            args.w_target_pos,
            args.w_target_neg
        )

        seq,target_idx,case_idx = collect_mol_examples(b,dev)

        if seq.numel() and target_idx.numel():
            cond = build_conditions_for_mol_examples(
                model,
                out['z'],
                case_idx,
                target_idx,
                anchor_bank,
                dev,
                args
            )
            if args.vectorablate == 'patient':
                lm,ce,kl,_ = model.molnopatient.loss(seq,cond,args.w_molkl)
            elif args.vectorablate == 'anchor':
                lm,ce,kl,_ = model.molnoanchor.loss(seq,cond,args.w_molkl)
            else:
                lm,ce,kl,_ = model.mol.loss(seq,cond,args.w_molkl)
        else:
            lm = torch.tensor(0.0,device=dev)
            ce = torch.tensor(0.0,device=dev)
            kl = torch.tensor(0.0,device=dev)

        laux,lr,lh,lc,lther = auxiliary_patient_loss(out,b,dev,args)

        loss = args.w_target*lt + args.w_mol*lm + args.w_aux*laux

        if not loss.requires_grad:
            graphless += 1
            if train:
                raise RuntimeError(
                    'Graphless loss encountered even after auxiliary losses. '
                    'This means patient_forward outputs are detached or all aux weights are zero.'
                )

        if train:
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),args.grad_clip)
            opt.step()

        vals = {
            'loss':loss,
            'target':lt,
            'mol':lm,
            'ce':ce,
            'kl':kl,
            'aux':laux,
            'rna_aux':lr,
            'hall_aux':lh,
            'clin_aux':lc,
            'ther_aux':lther
        }

        for k,v in vals.items():
            sums[k] += float(v.detach().cpu())

        n += 1

    out = {k:v/max(1,n) for k,v in sums.items()}
    out['graphless_batches'] = float(graphless)
    return out


@torch.no_grad()
def collect_targets(model,loader,dev,target_names):
    model.eval(); rows=[]; mw=[]
    for b in loader:
        out=model.patient_forward(b,dev); prob=out['target_weights'].cpu().numpy(); scores=out['target_scores'].cpu().numpy(); mod=out['mod_w'].cpu().numpy()
        for i,cid in enumerate(b['case_id']):
            r={'case_id':cid}
            for j,t in enumerate(target_names): r[f'{t}_score']=float(scores[i,j]); r[f'{t}_prob']=float(prob[i,j])
            rows.append(r); mw.append({'case_id':cid,'w_histology':float(mod[i,0]),'w_rna':float(mod[i,1]),'w_hallmark':float(mod[i,2]),'w_clinical':float(mod[i,3]),'w_therapy':float(mod[i,4])})
    return pd.DataFrame(rows), pd.DataFrame(mw)


@torch.no_grad()
def generate(
    model,
    loader,
    dev,
    target_names,
    anchor_bank,
    mollib,
    args,
):
    model.eval()
    rows = []

    if args.vectorablate == "patient":
        molecule_model = model.molnopatient
        condition_name = "target_anchor"

    elif args.vectorablate == "anchor":
        molecule_model = model.molnoanchor
        condition_name = "patient_target"

    else:
        molecule_model = model.mol
        condition_name = "patient_target_anchor"

    for batch in loader:
        patient_output = model.patient_forward(
            batch,
            dev,
        )

        top_targets = torch.topk(
            patient_output["target_weights"],
            k=min(
                args.topk_targets,
                len(target_names),
            ),
            dim=1,
        )

        for patient_index, case_id in enumerate(
            batch["case_id"]
        ):
            patient_vector = patient_output["z"][
                patient_index
            ]

            for target_rank in range(
                top_targets.indices.shape[1]
            ):
                target_index = int(
                    top_targets.indices[
                        patient_index,
                        target_rank,
                    ].item()
                )

                target_gene = target_names[
                    target_index
                ]

                target_probability = float(
                    top_targets.values[
                        patient_index,
                        target_rank,
                    ].item()
                )

                anchors = anchor_bank.get(
                    target_index,
                    None,
                )

                if anchors is None:
                    continue

                anchor_context, anchor_weights = (
                    model.anchor_context_one(
                        patient_vector,
                        target_index,
                        anchor_bank,
                        dev,
                        args,
                    )
                )

                target_embedding = model.target_emb(
                    torch.tensor(
                        [target_index],
                        device=dev,
                    )
                ).squeeze(0)

                if args.vectorablate == "patient":
                    # No patient vector:
                    # condition = target + anchor
                    condition = torch.cat(
                        [
                            target_embedding,
                            anchor_context,
                        ],
                        dim=0,
                    ).unsqueeze(0)

                elif args.vectorablate == "anchor":
                    # No anchor vector:
                    # condition = patient + target
                    condition = torch.cat(
                        [
                            patient_vector,
                            target_embedding,
                        ],
                        dim=0,
                    ).unsqueeze(0)

                else:
                    # Full condition:
                    # patient + target + anchor
                    condition = torch.cat(
                        [
                            patient_vector,
                            target_embedding,
                            anchor_context,
                        ],
                        dim=0,
                    ).unsqueeze(0)

                anchor_sequences = anchors[
                    "seq"
                ].to(dev)

                anchor_latents, _, _ = (
                    molecule_model.encode(
                        anchor_sequences
                    )
                )

                if (
                    anchor_weights.numel()
                    == anchor_latents.shape[0]
                ):
                    latent_weights = (
                        anchor_weights.view(-1, 1)
                    )
                else:
                    latent_weights = torch.full(
                        (
                            anchor_latents.shape[0],
                            1,
                        ),
                        1.0
                        / anchor_latents.shape[0],
                        device=dev,
                    )

                base_latent = (
                    latent_weights
                    * anchor_latents
                ).sum(
                    dim=0,
                    keepdim=True,
                )

                sampled_latents = (
                    base_latent.repeat(
                        args.gen_per_target,
                        1,
                    )
                    + args.sample_noise
                    * torch.randn(
                        (
                            args.gen_per_target,
                            molecule_model.latent_dim,
                        ),
                        device=dev,
                    )
                )

                repeated_condition = condition.repeat(
                    args.gen_per_target,
                    1,
                )

                generated_smiles = (
                    molecule_model.decode_greedy(
                        sampled_latents,
                        repeated_condition,
                        mollib.inv_vocab,
                    )
                )

                anchor_names = anchors["name"]
                anchor_smiles = anchors["smiles"]

                anchor_fingerprints = [
                    fp_from_smiles(
                        smiles,
                        args.morgan_bits,
                    )
                    for smiles in anchor_smiles
                ]

                weights_list = (
                    anchor_weights
                    .detach()
                    .cpu()
                    .numpy()
                    .tolist()
                    if anchor_weights.numel()
                    else []
                )

                for sample_index, smiles in enumerate(
                    generated_smiles
                ):
                    properties = mol_props(
                        smiles
                    )

                    generated_fingerprint = (
                        fp_from_smiles(
                            smiles,
                            args.morgan_bits,
                        )
                        if properties["rdkit_valid"]
                        else None
                    )

                    similarities = (
                        [
                            tanimoto(
                                generated_fingerprint,
                                anchor_fingerprint,
                            )
                            for anchor_fingerprint
                            in anchor_fingerprints
                        ]
                        if generated_fingerprint
                        is not None
                        else []
                    )

                    valid_similarities = (
                        len(similarities) > 0
                        and not np.all(
                            np.isnan(similarities)
                        )
                    )

                    best_anchor_index = (
                        int(
                            np.nanargmax(
                                similarities
                            )
                        )
                        if valid_similarities
                        else -1
                    )

                    rows.append({
                        "case_id": case_id,
                        "vector_ablation": (
                            args.vectorablate
                            if args.vectorablate
                            else "none"
                        ),
                        "condition_used": condition_name,
                        "target_gene": target_gene,
                        "target_probability": (
                            target_probability
                        ),
                        "sample_id": sample_index,
                        "generated_smiles": smiles,
                        "canonical_smiles": (
                            canonical_smiles(smiles)
                        ),
                        "anchor_drugs_used": ";".join(
                            anchor_names
                        ),
                        "anchor_weights": ";".join(
                            f"{weight:.6f}"
                            for weight in weights_list
                        ),
                        "best_anchor_drug": (
                            anchor_names[
                                best_anchor_index
                            ]
                            if best_anchor_index >= 0
                            else ""
                        ),
                        "best_anchor_smiles": (
                            anchor_smiles[
                                best_anchor_index
                            ]
                            if best_anchor_index >= 0
                            else ""
                        ),
                        "tanimoto_to_best_anchor": (
                            float(
                                np.nanmax(
                                    similarities
                                )
                            )
                            if valid_similarities
                            else np.nan
                        ),
                        "mean_tanimoto_to_target_anchors": (
                            float(
                                np.nanmean(
                                    similarities
                                )
                            )
                            if valid_similarities
                            else np.nan
                        ),
                        "glide_gscore": np.nan,
                        "glide_status": "not_run",
                        **properties,
                    })

    return pd.DataFrame(rows)


def generation_metrics(df):
    if df is None or len(df)==0: return {'n_generated':0}
    v=df[df['rdkit_valid'].eq(1)].copy()
    out={'n_generated':int(len(df)),'valid_fraction':float(df['rdkit_valid'].mean()),'unique_valid_smiles':int(v['canonical_smiles'].nunique()) if len(v) else 0,'unique_valid_fraction':float(v['canonical_smiles'].nunique()/max(len(v),1)) if len(v) else 0.0,'mean_qed_valid':float(v['qed'].mean()) if len(v) else np.nan,'mean_sa_valid':float(v['sa_score'].mean()) if len(v) else np.nan,'mean_tanimoto_to_best_anchor_valid':float(v['tanimoto_to_best_anchor'].mean()) if len(v) else np.nan,'mean_tanimoto_to_target_anchors_valid':float(v['mean_tanimoto_to_target_anchors'].mean()) if len(v) else np.nan,'fraction_qed_ge_0_4':float((v['qed']>=0.4).mean()) if len(v) else 0.0,'fraction_sa_le_6':float((v['sa_score']<=6).mean()) if len(v) else 0.0,'fraction_tanimoto_0_3_to_0_85':float(((v['tanimoto_to_best_anchor']>=0.3)&(v['tanimoto_to_best_anchor']<=0.85)).mean()) if len(v) else 0.0}
    if 'prepass_pass' in df.columns:
        out['prepass_pass_fraction']=float(df['prepass_pass'].mean()) if len(df) else 0.0
        out['n_prepass_pass']=int(df['prepass_pass'].sum())
        out['n_prepass_reject']=int((~df['prepass_pass'].astype(bool)).sum())
    return out


def _bad(x):
    try:
        return bool(pd.isna(x))
    except Exception:
        return True


def prepass_one(row,args):
    reasons=[]
    if int(row.get('rdkit_valid',0)) != 1:
        reasons.append('invalid_rdkit')
    if not str(row.get('canonical_smiles','')).strip():
        reasons.append('empty_canonical_smiles')

    qed=row.get('qed',np.nan)
    sa=row.get('sa_score',np.nan)
    mw=row.get('mol_wt',np.nan)
    logp=row.get('logp',np.nan)
    hbd=row.get('hbd',np.nan)
    hba=row.get('hba',np.nan)
    rot=row.get('rot_bonds',np.nan)
    sim=row.get('tanimoto_to_best_anchor',np.nan)

    if _bad(qed) or float(qed) < args.prepass_min_qed: reasons.append('qed_below_min')
    if _bad(sa) or float(sa) > args.prepass_max_sa: reasons.append('sa_above_max')
    if _bad(mw) or float(mw) < args.prepass_min_mw: reasons.append('mw_below_min')
    if _bad(mw) or float(mw) > args.prepass_max_mw: reasons.append('mw_above_max')
    if _bad(logp) or float(logp) < args.prepass_min_logp: reasons.append('logp_below_min')
    if _bad(logp) or float(logp) > args.prepass_max_logp: reasons.append('logp_above_max')
    if _bad(hbd) or float(hbd) > args.prepass_max_hbd: reasons.append('hbd_above_max')
    if _bad(hba) or float(hba) > args.prepass_max_hba: reasons.append('hba_above_max')
    if _bad(rot) or float(rot) > args.prepass_max_rot_bonds: reasons.append('rot_bonds_above_max')
    if _bad(sim) or float(sim) < args.prepass_min_tanimoto: reasons.append('tanimoto_below_min')
    if _bad(sim) or float(sim) > args.prepass_max_tanimoto: reasons.append('tanimoto_above_max')

    return (len(reasons)==0), ';'.join(reasons) if reasons else 'pass'


def apply_prepass(df,args):
    if df is None or len(df)==0:
        out=pd.DataFrame() if df is None else df.copy()
        out['prepass_pass']=False
        out['prepass_reason']='empty_generation'
        return out, out.copy(), out.copy()
    out=df.copy()
    vals=out.apply(lambda r: prepass_one(r,args),axis=1)
    out['prepass_pass']=[v[0] for v in vals]
    out['prepass_reason']=[v[1] for v in vals]

    # Optional duplicate collapse happens only after hard chemical filters.
    passed=out[out['prepass_pass'].astype(bool)].copy()
    if args.prepass_drop_duplicate_smiles and len(passed):
        passed=passed.sort_values(['target_probability','qed','sa_score'],ascending=[False,False,True])
        passed=passed.drop_duplicates(['target_gene','canonical_smiles'],keep='first').copy()

    rejected=out[~out.index.isin(passed.index)].copy()
    rejected.loc[rejected['prepass_pass'].astype(bool), 'prepass_reason']='duplicate_after_prepass'
    rejected['prepass_pass']=False
    return out, passed, rejected


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--manifest-dir',default='/fs/scratch/PAS2942/Alejandro/druggen/BRCA_manifest_folds')
    ap.add_argument('--smiles-dir',default='/fs/scratch/PAS2942/Alejandro/RNA/drugs/SMILES')
    ap.add_argument('--target-map',default='')
    ap.add_argument('--outdir',default='/fs/scratch/PAS2942/Alejandro/druggen/BRCA_target_anchor_vae')
    ap.add_argument('--fold',type=int,required=True); ap.add_argument('--seed',type=int,default=1337)
    ap.add_argument('--epochs',type=int,default=80); ap.add_argument('--batch-size',type=int,default=1); ap.add_argument('--num-workers',type=int,default=0)
    ap.add_argument('--lr',type=float,default=1e-4); ap.add_argument('--weight-decay',type=float,default=1e-4); ap.add_argument('--grad-clip',type=float,default=5.0)
    ap.add_argument('--rna-pca',type=int,default=256); ap.add_argument('--var-quantile',type=float,default=0.25); ap.add_argument('--max-patches',type=int,default=512); ap.add_argument('--max-cells',type=int,default=16)
    ap.add_argument('--hist-hidden',type=int,default=256); ap.add_argument('--rna-hidden',type=int,default=512); ap.add_argument('--branch-dim',type=int,default=256); ap.add_argument('--fusion-dim',type=int,default=128); ap.add_argument('--patient-dim',type=int,default=192); ap.add_argument('--target-dim',type=int,default=48); ap.add_argument('--anchor-dim',type=int,default=128); ap.add_argument('--dropout',type=float,default=0.15)
    ap.add_argument('--selfies-emb',type=int,default=96); ap.add_argument('--selfies-hidden',type=int,default=192); ap.add_argument('--mol-latent-dim',type=int,default=64); ap.add_argument('--max-selfies-len',type=int,default=160); ap.add_argument('--morgan_bits',type=int,default=512)
    ap.add_argument('--w-target',type=float,default=1.0); ap.add_argument('--w-mol',type=float,default=1.0); ap.add_argument('--w-molkl',type=float,default=0.001); ap.add_argument('--w-target-pos',type=float,default=1.0); ap.add_argument('--w-target-neg',type=float,default=0.35)
    ap.add_argument('--topk-targets',type=int,default=3); ap.add_argument('--gen-per-target',type=int,default=24); ap.add_argument('--sample-noise',type=float,default=0.35)
    ap.add_argument('--w-aux',type=float,default=0.25)
    ap.add_argument('--w-rna-recon',type=float,default=1.0)
    ap.add_argument('--w-hall-recon',type=float,default=1.0)
    ap.add_argument('--w-clin-recon',type=float,default=1.0)
    ap.add_argument('--w-ther-recon',type=float,default=0.2)   
    ap.add_argument('--prepass-min-qed',type=float,default=0.35)
    ap.add_argument('--prepass-max-sa',type=float,default=6.0)
    ap.add_argument('--prepass-min-mw',type=float,default=120.0)
    ap.add_argument('--prepass-max-mw',type=float,default=750.0)
    ap.add_argument('--prepass-min-logp',type=float,default=-2.0)
    ap.add_argument('--prepass-max-logp',type=float,default=6.0)
    ap.add_argument('--prepass-max-hbd',type=float,default=6.0)
    ap.add_argument('--prepass-max-hba',type=float,default=14.0)
    ap.add_argument('--prepass-max-rot-bonds',type=float,default=14.0)
    ap.add_argument('--prepass-min-tanimoto',type=float,default=0.25)
    ap.add_argument('--prepass-max-tanimoto',type=float,default=0.90)
    ap.add_argument('--prepass-drop-duplicate-smiles',action='store_true')
    ap.add_argument('--vectorablate', type = str, default = None, help = 'patient, anchor')
    args=ap.parse_args(); seed_all(args.seed); dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    md=Path(args.manifest_dir); sd=Path(args.smiles_dir); outdir=ensure(Path(args.outdir)/f'fold{int(args.fold)}'); target_path=Path(args.target_map) if args.target_map else sd/'drug_target_map.tsv'
    print(f'[INFO] target-anchor VAE fold={args.fold} outdir={outdir}',flush=True)
    target_map,target_names=load_target_map(target_path); target_to_idx={t:i for i,t in enumerate(target_names)}
    manifest=pd.read_csv(md/'case_manifest.tsv',sep='\t'); folds=pd.read_csv(md/'case_folds.tsv',sep='\t')
    rna_raw=load_case_table(md/'rna_aligned_raw.tsv'); hall_raw=load_case_table(md/'hallmark_aligned_raw.tsv'); clin=load_case_table(md/'clinical_features.tsv')
    leak=[c for c in ['any_response','any_nonresponse','n_observed_response_events'] if c in clin.columns]; clin=clin.drop(columns=leak)
    events=pd.read_csv(md/'therapy_events.tsv',sep='\t'); events['case_id']=events['case_id'].astype(str).str.upper(); events['response_observed']=events['response_observed'].fillna(0).astype(int); events['response_bin']=pd.to_numeric(events['response_bin'],errors='coerce')
    events=attach_event_targets(events,target_map); events.to_csv(outdir/'therapy_events_with_targets.tsv',sep='\t',index=False)
    hpaths=jload(md/'histology_case_paths.json'); dim=jload(md/'dimension_report.json')
    mollib=MolLibrary(sd/'smiles_selfies_index.tsv',sd/'selfies_vocab.json',sd/'selfies_inv_vocab.json')
    type_map=map_categories(events['treatment_type'] if 'treatment_type' in events.columns else [])
    ds=DrugStore(events,type_map)
    anchor_bank,anchor_df=build_anchor_bank(mollib,ds,target_map,target_to_idx); anchor_df.to_csv(outdir/'target_anchor_library.tsv',sep='\t',index=False)
    case_ids=manifest['case_id'].astype(str).str.upper().tolist(); val_ids=folds.loc[folds['fold'].eq(args.fold),'case_id'].astype(str).str.upper().tolist(); train_ids=folds.loc[~folds['fold'].eq(args.fold),'case_id'].astype(str).str.upper().tolist()
    rtr,rva,rinfo=fit_transform_rna(train_ids,val_ids,rna_raw,args.rna_pca,args.var_quantile,args.seed+args.fold); htr,hva,hinfo=fit_transform_simple(train_ids,val_ids,hall_raw); ctr,cva,cinfo=fit_transform_simple(train_ids,val_ids,clin)
    tr_events=events[events['case_id'].isin(train_ids)].copy(); va_events=events[events['case_id'].isin(val_ids)].copy()
    dims={'rna_dim':rtr.shape[1],'hallmark_dim':htr.shape[1],'clinical_dim':ctr.shape[1],'therapy_event_dim':ds.event_dim,'patch_dim':int(dim['histology_patch_dim']),'cell_dim':int(dim['histology_cell_dim']),'cell_type_dim':int(dim['histology_cell_type_dim']),'hist_meta_dim':int(dim['histology_meta_dim'])}
    model=TargetAnchorVAE(dims,len(target_names),len(mollib.vocab),args,mollib.pad_id,mollib.bos_id,mollib.eos_id).to(dev)
    trset=CaseDataset(train_ids,rtr,htr,ctr,hpaths,tr_events,ds,target_to_idx,dims,args,True); vaset=CaseDataset(val_ids,rva,hva,cva,hpaths,va_events,ds,target_to_idx,dims,args,False)
    trload=DataLoader(trset,batch_size=args.batch_size,shuffle=True,collate_fn=case_collate,num_workers=args.num_workers,pin_memory=torch.cuda.is_available())
    vaload=DataLoader(vaset,batch_size=args.batch_size,shuffle=False,collate_fn=case_collate,num_workers=args.num_workers,pin_memory=torch.cuda.is_available())
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay); hist=[]; best=None; best_loss=float('inf')
    for ep in range(1,args.epochs+1):
        tm=run_epoch(model,trload,opt,dev,args,anchor_bank); vm=run_epoch(model,vaload,None,dev,args,anchor_bank)
        row={'fold':args.fold,'epoch':ep}; row.update({f'train_{k}':v for k,v in tm.items()}); row.update({f'val_{k}':v for k,v in vm.items()}); hist.append(row)
        if vm['loss'] < best_loss: best_loss=vm['loss']; best={k:v.detach().cpu() for k,v in model.state_dict().items()}
        print(f"[fold {args.fold} ep {ep:03d}] train={tm['loss']:.4f} val={vm['loss']:.4f} target={vm['target']:.4f} mol={vm['mol']:.4f}",flush=True)
    if best is not None: model.load_state_dict(best)
    pd.DataFrame(hist).to_csv(outdir/'training_history.tsv',sep='\t',index=False)
    metric_logits,metric_targets,metric_case_ids=collect_target_metric_inputs(model,vaload,dev)
    save_target_metrics(metric_logits,metric_targets,args.fold,str(outdir/'target_metrics'),target_names,(1,3,5),0.5,metric_case_ids)
    ts,mw=collect_targets(model,vaload,dev,target_names)
    ts.to_csv(outdir/'target_scores.tsv',sep='\t',index=False); mw.to_csv(outdir/'modality_attention_weights.tsv',sep='\t',index=False)
    gen=generate(model,vaload,dev,target_names,anchor_bank,mollib,args)
    gen_all, gen_pass, gen_reject = apply_prepass(gen,args)
    gen_all.to_csv(outdir/'generated_molecules.tsv',sep='\t',index=False)
    gen_pass.to_csv(outdir/'prepass_passed_molecules.tsv',sep='\t',index=False)
    gen_reject.to_csv(outdir/'prepass_rejected_molecules.tsv',sep='\t',index=False)
    jsave(outdir/'generation_metrics.json',generation_metrics(gen_all))
    jsave(outdir/'prepass_metrics.json',{'n_total':int(len(gen_all)),'n_pass':int(len(gen_pass)),'n_reject':int(len(gen_reject)),'pass_fraction':float(len(gen_pass)/max(len(gen_all),1))})
    glide_cols=['case_id','target_gene','target_probability','generated_smiles','canonical_smiles','anchor_drugs_used','anchor_weights','best_anchor_drug','best_anchor_smiles','tanimoto_to_best_anchor','mean_tanimoto_to_target_anchors','qed','sa_score','mol_wt','logp','hbd','hba','rot_bonds','ring_count','prepass_pass','prepass_reason']
    if len(gen_pass): gen_pass[glide_cols].to_csv(outdir/'glide_batch_input.tsv',sep='\t',index=False)
    else: pd.DataFrame(columns=glide_cols).to_csv(outdir/'glide_batch_input.tsv',sep='\t',index=False)
    torch.save({'model':model.state_dict(),'dims':dims,'args':vars(args),'target_names':target_names,'target_map':target_map,'type_map':type_map,'vocab':mollib.vocab,'inv_vocab':mollib.inv_vocab,'rna_info':rinfo,'hallmark_info':hinfo,'clinical_info':cinfo},outdir/'model.pt')
    jsave(outdir/'run_config.json',vars(args)); jsave(outdir/'preprocess_info.json',{'rna':rinfo,'hallmark':hinfo,'clinical':cinfo,'dropped_clinical_columns':leak})
    print('[OK] target-anchor VAE complete',flush=True); print(f'[OK] outdir={outdir}',flush=True); print(json.dumps(generation_metrics(gen_all),indent=2),flush=True)


if __name__ == '__main__':
    main()
