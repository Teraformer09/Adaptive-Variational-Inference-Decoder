import sys,os,json,subprocess,time,hashlib,numpy as np
sys.path.insert(0,'/w/frozen/verification/sachin/roadmap/pipeline_tests'); import exact_model as em
os.chdir('/w/frozen')
D='/w/frozen/build_scramble'  # temporary, inside the checkout
def run(sock,stim,truth,mode,seed,extra,tag):
    br=subprocess.Popen(['emulator/bridge/build/avid_cosim_bridge','--socket',sock],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    while not os.path.exists(sock): time.sleep(0.05)
    m,t=f'/tmp/{tag}.json',f'/tmp/{tag}.trace'
    r=subprocess.run(['software/build_native/avid_daemon','--backend','sim','--socket',sock,'--scenario',SC,'--controller-mode',mode,'--rounds','4096','--window','256','--seed',str(seed),'--stim-bin',stim,'--truth-bin',truth,'--metrics-out',m,'--trace-out',t]+extra,capture_output=True,text=True,timeout=900)
    br.kill();br.wait();os.path.exists(sock) and os.remove(sock)
    assert r.returncode==0,r.stderr[-500:]
    d=json.load(open(m))
    keep=('epoch','commit_requested','commit_acked','hw_epoch','checksum_before','checksum_after')
    tr=[{k:e.get(k) for k in keep} for e in map(json.loads,open(t))]
    return d,tr
for SC in ('correlated_noise','alias_single_hot_matched'):
    meta=em.write_stimulus(SC,4096,90001,D,kinds=('sidecar',))
    stim=f"{D}/{meta['files']['sidecar']['path']}"; real=f"{D}/{meta['files']['sidecar']['truth']['path']}"
    fake=D+'/fake.u16'; np.random.default_rng(7).permutation(np.fromfile(real,'<u2')).tofile(fake)
    for mode in ('static','joint_dp_proj','avid_r2d2'):
        for label,extra in (('no-cal',[]),('cal256',['--calibration-mode','off','--calibration-labels','256','--calibration-seed','5'])):
            a,ta=run('/tmp/a.sock',stim,real,mode,90001,extra,'a'); b,tb=run('/tmp/b.sock',stim,fake,mode,90001,extra,'b')
            f=lambda d:(d.get('raw_avid_z_failures'),d.get('raw_static_b0_failures'))
            print(SC,mode,label,'weights_identical=',ta==tb,'epochs=',len(ta),'weight_updates=',len({e['checksum_after'] for e in ta}),'failures real',f(a),'scrambled',f(b),a.get('scoring_source'))
import shutil;shutil.rmtree(D)
