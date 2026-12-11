import os,sys,json,subprocess,time,random,shutil
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0,'/w/frozen/verification/sachin/roadmap/pipeline_tests'); import exact_model as em
os.chdir('/w/frozen'); random.seed(1)
SEEDS=range(124815,124845); MODES=('static','joint_dp_proj','avid_r2d2'); ST='/tmp/stim'; os.makedirs(ST,exist_ok=True)
def stim(sc,seed,pct):
    """sidecar stream with pct% of rounds marked invalid"""
    meta=em.write_stimulus(sc,4096,seed,ST,kinds=('sidecar',)); f=meta['files']['sidecar']
    path=f"{ST}/{f['path']}"; truth=f"{ST}/{f['truth']['path']}"
    w=np.fromfile(path,'<u8'); drop=np.random.default_rng([seed,pct]).random(len(w))<pct/100
    err=np.fromfile(truth,'<u2')
    for i in np.nonzero(drop)[0]:
        w[i]=em.pack_packet(em.syndrome_of(int(err[i])),0,int(i),int(i)//256,0)
    out=f"{ST}/{sc}_{seed}_{pct}.bin"; w.tofile(out); return out,truth,int(drop.sum())
def run(job):
    i,j=job; sock=f'/tmp/g{i}.sock'; m=f'/tmp/gm{i}.json'
    br=subprocess.Popen(['emulator/bridge/build/avid_cosim_bridge','--socket',sock],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    while not os.path.exists(sock): time.sleep(0.05)
    r=subprocess.run(['software/build_native/avid_daemon','--backend','sim','--socket',sock,'--scenario',j['sc'],'--controller-mode',j['mode'],'--rounds',str(j['rounds']),'--window','256','--seed',str(j['seed']),'--metrics-out',m]+j['extra'],capture_output=True,text=True,timeout=1200)
    br.kill();br.wait()
    if r.returncode: return dict(j,error=r.stderr[-300:])
    d=json.load(open(m)); return dict(j,fail=d['raw_avid_z_failures'],static_fail=d['raw_static_b0_failures'],n=d['decoded_rtl_transactions'],commits=d.get('weight_bank_commits'),metrics_keys=sorted(d) if i==0 else None)
jobs=[]
for mode in MODES:
    for s in SEEDS:
        for sc in ('heldout_phenomenological_readout','heldout_spatial_3qubit_streak','stationary_noise'):
            jobs.append(dict(exp='readout_streak_stationary',sc=sc,key=sc,mode=mode,seed=s,rounds=4096,extra=[]))
        for D in (0,1500,5000):
            jobs.append(dict(exp='burst',sc='burst_len',key=D,mode=mode,seed=s,rounds=12288,extra=['--burst-start','2048','--burst-rounds','5000','--commit-delay',str(D)]))
for sc in ('correlated_noise','alias_single_hot_matched'):
    for pct in (0,1,5,10):
        for s in SEEDS:
            path,truth,nd=stim(sc,s,pct)
            for mode in MODES:
                jobs.append(dict(exp='dropout',sc=sc,key=pct,mode=mode,seed=s,rounds=4096,dropped=nd,extra=['--stim-bin',path,'--truth-bin',truth]))
with ThreadPoolExecutor(10) as ex: res=list(ex.map(run,enumerate(jobs)))
with open('/w/out/gaps/results.jsonl','w') as f: f.writelines(json.dumps(r)+'\n' for r in res)
bad=[r for r in res if 'error' in r]; print('runs',len(res),'failed',len(bad)); 
if bad: print(bad[0])
G={}
for r in res:
    if 'error' not in r: G.setdefault((r['exp'],r['sc'],r['key'],r['mode']),[]).append(r)
summ=[]
for (e,sc,k,mode),v in G.items():
    a=sum(x['fail'] for x in v);st=sum(x['static_fail'] for x in v);n=sum(x['n'] for x in v)
    boot=sorted((lambda p:100*(sum(x['fail'] for x in p)/sum(x['static_fail'] for x in p)-1))([random.choice(v) for _ in v]) for _ in range(4000))
    row=dict(exp=e,sc=sc,key=k,mode=mode,ler=100*a/n,static=100*st/n,change=100*(a/st-1),lo=boot[100],hi=boot[3899],decoded=n/len(v),dropped=np.mean([x.get('dropped',0) for x in v]),commits=np.mean([x['commits'] for x in v]))
    summ.append(row)
    if mode!='static': print(f"{e[:8]:8s} {sc:34s} {str(k):34s} {mode:14s} {row['change']:+7.1f}% [{row['lo']:+7.1f},{row['hi']:+7.1f}] LER {row['ler']:.3f} static {row['static']:.3f} decoded {row['decoded']:.0f} dropped {row['dropped']:.0f} commits {row['commits']:.0f}")
json.dump(summ,open('/w/out/gaps/summary.json','w'),indent=1)
