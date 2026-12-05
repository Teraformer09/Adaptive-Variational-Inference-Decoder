import subprocess, json, os, sys, time, itertools
# Usage: python v1run.py SCENARIOS CONTROLLERS SEEDS ROUNDS WINDOWS OUT.json
# env: V1_BRIDGE, V1_DAEMON, V1_CHECKPOINT (paths in a 54da68d build with daemon_scenario_patch.diff applied)
S=os.getcwd(); BR=os.environ["V1_BRIDGE"]; DM=os.environ["V1_DAEMON"]; CK=os.environ["V1_CHECKPOINT"]
SCEN=sys.argv[1].split(","); CTRL=sys.argv[2].split(","); SEEDS=[int(x) for x in sys.argv[3].split(",")]
ROUNDS=int(sys.argv[4]); WINS=[int(x) for x in sys.argv[5].split(",")]; OUT=sys.argv[6]
os.makedirs("/tmp/v1s",exist_ok=True); rows=[]
for sc,ct,sd,W in itertools.product(SCEN,CTRL,SEEDS,WINS):
    sock=f"/tmp/v1s/{os.getpid()}.s"; mfile=f"{S}/dm_{os.getpid()}.json"
    if os.path.exists(sock): os.remove(sock)
    b=subprocess.Popen([BR,"--socket",sock],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL); time.sleep(0.3)
    cmd=[DM,"--backend","sim","--socket",sock,"--scenario",sc,"--controller-mode",ct,"--rounds",str(ROUNDS),"--window",str(W),"--seed",str(sd),"--metrics-out",mfile]
    if ct=="avid_r2d2": cmd+=["--checkpoint",CK]
    r=subprocess.run(cmd,capture_output=True,text=True,timeout=600); b.kill(); b.wait()
    if r.returncode!=0 or not os.path.exists(mfile): print("FAIL",sc,ct,sd,W,r.returncode,r.stderr[-300:]); continue
    d=json.load(open(mfile)); os.remove(mfile); d.update(_scenario=sc,_controller=ct,_seed=sd,_window=W); rows.append(d)
json.dump(rows,open(OUT,"w")); print("done",len(rows))
