import os,json,subprocess,time,random
from concurrent.futures import ThreadPoolExecutor
os.chdir('/w/frozen'); random.seed(1)
SEEDS=range(124815,124845)
def run(job):
    i,(sc,mode,rule,seed)=job; sock=f'/tmp/s{i}.sock'; m=f'/tmp/m{i}.json'
    br=subprocess.Popen(['emulator/bridge/build/avid_cosim_bridge','--socket',sock],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    while not os.path.exists(sock): time.sleep(0.05)
    r=subprocess.run(['software/build_native/avid_daemon','--backend','sim','--socket',sock,'--scenario',sc,'--controller-mode',mode,'--rounds','4096','--window','256','--seed',str(seed),'--calibration-mode','off','--calibration-labels','256','--calibration-seed',str(seed+7000000),'--calibration-rule',rule,'--metrics-out',m],capture_output=True,text=True,timeout=900)
    br.kill();br.wait();assert r.returncode==0,r.stderr[-400:]
    d=json.load(open(m));return (sc,mode,rule,seed,d['raw_avid_z_failures'],d['raw_static_b0_failures'],d['decoded_rtl_transactions'])
jobs=[(sc,mode,rule,s) for sc in ('alias_single_hot_matched','heldout_alias_single_08','heldout_multi_pair_12_67','correlated_noise') for mode in ('joint_dp_proj','avid_r2d2') for rule in ('veto','hybrid_a','hybrid_ab') for s in SEEDS]
with ThreadPoolExecutor(10) as ex: res=list(ex.map(run,enumerate(jobs)))
json.dump(res,open('/w/logs/rules_raw.json','w'))
G={}
for sc,mode,rule,s,a,st,n in res: G.setdefault((sc,mode,rule),[]).append((a,st,n))
for k,v in G.items():
    d=[a-s for a,s,n in v]; boot=sorted(sum(random.choice(d) for _ in d)/sum(x[2] for x in v) for _ in range(4000))
    n=sum(x[2] for x in v)
    print(f"{k[0]:26s} {k[1]:14s} {k[2]:10s} LER {100*sum(x[0] for x in v)/n:6.3f}%  static {100*sum(x[1] for x in v)/n:6.3f}%  diff [{100*boot[100]:+.3f},{100*boot[3899]:+.3f}] pts")
