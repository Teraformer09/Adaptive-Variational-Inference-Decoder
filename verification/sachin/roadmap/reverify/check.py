import numpy as np, subprocess, sys
# Usage: python check.py ANALYSIS_SCRIPTS_DIR HARNESS_BINARY
sys.path.insert(0,sys.argv[1])
from avid_model import *; from avid_decoders import *; from avid_stim import *
H=sys.argv[2]; PRIOR=theta_prior(); rng=np.random.default_rng(12345)
TH=np.concatenate([rng.uniform(0.002,0.12,(3000,9)),rng.uniform(0.001,0.12,(3000,12))],1)
out=subprocess.run([H],input="".join("V "+" ".join("%.17g"%x for x in t)+"\n" for t in TH),capture_output=True,text=True).stdout.strip().split("\n")
dm=dp=changed=0; maxd=0
for t,l in zip(TH,out):
    a,b=l[2:].split("|"); a=np.array(a.split(),int); b=np.array(b.split(),int)
    pa=marginal_llr_q78(t).astype(int); pb=projected_llr_q78(t,PRIOR).astype(int)
    dm+=int((a!=pa).any()); dp+=int((b!=pb).any()); changed+=int((b!=a).any()); maxd=max(maxd,np.abs(a-pa).max(),np.abs(b-pb).max())
print(f"3000 vectors: marginal differ {dm}, projected differ {dp}, max diff {maxd} Q7.8; projection changes LLR in {changed}")
SC={"baseline":PRIOR.copy()}
def mk(d):
    t=PRIOR.copy()
    for k,v in d.items(): t[k]=v
    return t
SC["repo burst (pair)"]=mk({idx_single(4):.055,idx_edge(4,5):.075}); SC["single-qubit swap"]=mk({idx_single(4):.055,idx_single(3):.075}); SC["strong pair burst"]=mk({idx_single(4):.09,idx_edge(4,5):.12})
for name,th in SC.items():
    smp=build_one_round(th).compile_detector_sampler(seed=99); Pt=dp_joint(th); hs=[]
    for s in range(40):
        det,_=smp.sample(4096,separate_observables=True); hs.append(np.bincount((det.astype(np.uint8)<<np.arange(4)).sum(1).astype(int),minlength=16))
    o=subprocess.run([H],input="".join("H "+" ".join(map(str,h))+"\n" for h in hs),capture_output=True,text=True).stdout.strip().split("\n")
    lp=[];lc=[[],[],[]];same=0
    for h,l in zip(hs,o):
        tp=minweight_table(projected_llr_q78(fit_map(h.astype(float)),PRIOR)); lp.append(ler_of(Pt,tp))
        for j,p in enumerate(l[2:].split("|")[1:]):
            v=p.split(); tc=minweight_table(np.array(list(map(int,v[21:30])))); lc[j].append(ler_of(Pt,tc))
            if j==2: same+=int((tc==tp).all())
    print(f"{name:20s} py {100*np.mean(lp):.2f}  C++20 {100*np.mean(lc[0]):.2f}  C++22 {100*np.mean(lc[1]):.2f}  C++300 {100*np.mean(lc[2]):.2f}  same table {same}/40")
