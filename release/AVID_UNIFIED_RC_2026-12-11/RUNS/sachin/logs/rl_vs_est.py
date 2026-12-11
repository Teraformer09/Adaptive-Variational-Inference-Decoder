import json,sys,random,collections
d=collections.defaultdict(dict)
for run in ('g5_frozen','g5_fresh'):
    for t in ('t1','t3'):
        for l in open(f'out/{run}/matrix/{t}/results.jsonl'):
            r=json.loads(l)
            d[(run,t,r['scenario'],r['labels'])].setdefault(r['mode'],{})[r['seed']]=(r['avid_failures'],r['static_failures'],r['decoded_rounds'])
random.seed(1)
for k,m in sorted(d.items()):
    print(*k)
    for mode,v in sorted(m.items()):
        a=sum(x[0] for x in v.values());s=sum(x[1] for x in v.values());n=sum(x[2] for x in v.values())
        print(f'   {mode:16s} n={len(v)} LER {100*a/n:.3f}%  static {100*s/n:.3f}%')
    if 'avid_r2d2' in m and 'joint_dp_proj' in m:
        a,b=m['avid_r2d2'],m['joint_dp_proj'];S=sorted(set(a)&set(b))
        boot=sorted(100*(sum(a[i][0] for i in p)/sum(b[i][0] for i in p)-1) for p in ([random.choice(S) for _ in S] for _ in range(5000)))
        print(f'   r2d2 vs estimator-only: {100*(sum(a[i][0] for i in S)/sum(b[i][0] for i in S)-1):+.2f}% [{boot[125]:+.2f},{boot[4874]:+.2f}]')
