import json, sys, numpy as np, collections
rng=np.random.default_rng(0)
def load(f): return json.load(open(f))
def table(rows, label):
    by=collections.defaultdict(dict)
    for r in rows: by[(r["scenario"],r["seed"])][(r["controller"],r["cal_mode"])]=r
    scs=sorted({k[0] for k in by})
    print(f"\n=== {label} ===")
    print(f"{'scenario':32s}{'n':>4s}{'static':>9s}{'jdp off':>9s}{'jdp on':>9s}{'r2d2 off':>9s}{'r2d2 on':>9s}  on-vs-off (jdp)  on-vs-off (r2d2)  [95% paired bootstrap CI]")
    for sc in scs:
        ks=[k for k in by if k[0]==sc and len(by[k])==5]
        g=lambda c,m: np.array([by[k][(c,m)]["ler"] for k in ks])
        st,jo,jn,ro,rn=g("static","off"),g("joint_dp_proj","off"),g("joint_dp_proj","on"),g("avid_r2d2","off"),g("avid_r2d2","on")
        def ci(a,b):
            n=len(a); idx=rng.integers(0,n,(5000,n))
            v=100*(b[idx].mean(1)/a[idx].mean(1)-1); return 100*(b.mean()/a.mean()-1), np.percentile(v,[2.5,97.5])
        cj=ci(jo,jn); cr=ci(ro,rn)
        print(f"{sc:32s}{len(ks):4d}{100*st.mean():9.2f}{100*jo.mean():9.2f}{100*jn.mean():9.2f}{100*ro.mean():9.2f}{100*rn.mean():9.2f}  {cj[0]:+6.1f}% [{cj[1][0]:+.1f},{cj[1][1]:+.1f}]  {cr[0]:+6.1f}% [{cr[1][0]:+.1f},{cr[1][1]:+.1f}]")
        # vs static
        for nm,a in (("jdp off",jo),("jdp on",jn),("r2d2 off",ro),("r2d2 on",rn)):
            c=ci(st,a); print(f"   {nm:9s} vs static: {c[0]:+7.1f}% [{c[1][0]:+.1f},{c[1][1]:+.1f}]   seeds better than static: {int((a<st).sum())}/{len(st)}")
    cal=[r["cal"] for r in rows if r["cal_mode"]=="on"]
    print("calibration records: status", collections.Counter(c["status"] for c in cal), "shots", {c["shot_count"] for c in cal}, "mean elapsed_us %.0f"%np.mean([c["elapsed_us"] for c in cal]))
for f,l in zip(sys.argv[1::2],sys.argv[2::2]): table(load(f),l)
