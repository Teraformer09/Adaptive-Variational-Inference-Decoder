"""Run avid_daemon (3e75ef7) with calibration off/on. Usage: run_cal_batch.py SCEN,.. SEEDS(a-b) ROUNDS WINDOW OUT.json
Run with cwd = the 3e75ef7 worktree. Bridge is the repo's C++ cycle-exact fallback (no Verilator installed)."""
import subprocess, json, os, sys, time, itertools
scen=sys.argv[1].split(","); a,b=map(int,sys.argv[2].split("-")); seeds=range(a,b+1)
rounds=int(sys.argv[3]); win=int(sys.argv[4]); out=sys.argv[5]
BR="emulator/bridge/build/avid_cosim_bridge"; DM="software/build_native/avid_daemon"
CONFIGS=[("static","off",0),("joint_dp_proj","off",0),("joint_dp_proj","on",256),("avid_r2d2","off",0),("avid_r2d2","on",256)]
rows=[]; os.makedirs("run",exist_ok=True)
for sc,sd in itertools.product(scen,seeds):
    for ct,cm,cs in CONFIGS:
        sock=f"run/s{os.getpid()}.sock"; mf=f"run/m{os.getpid()}.json"
        for f in (sock,mf):
            if os.path.exists(f): os.remove(f)
        p=subprocess.Popen([BR,"--socket",sock],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL); time.sleep(0.25)
        cmd=[DM,"--backend","sim","--socket",sock,"--scenario",sc,"--controller-mode",ct,"--calibration-mode",cm,"--calibration-shots",str(cs),
             "--rounds",str(rounds),"--window",str(win),"--seed",str(sd),"--metrics-out",mf]
        r=subprocess.run(cmd,capture_output=True,text=True,timeout=600); p.kill(); p.wait()
        if r.returncode!=0 or not os.path.exists(mf): print("FAIL",sc,ct,cm,sd,r.returncode,r.stderr[-150:],flush=True); continue
        d=json.load(open(mf)); os.remove(mf); c=d.get("calibration",{})
        rows.append(dict(scenario=sc,controller=ct,cal_mode=cm,cal_shots=cs,seed=sd,rounds=rounds,static_fail=d["raw_static_b0_failures"],
            fail=d["raw_avid_z_failures"],ler=d["logical_error_rate"],ler_static=d["static_b0_logical_error_rate"],cal=c))
    json.dump(rows,open(out,"w")); print("done",sc,sd,flush=True)
print("ALL DONE",len(rows))
