import json,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, numpy as np
S=json.load(open('/w/out/gaps/summary.json'))
R=json.load(open('/w/logs/rules_raw.json'))
N={'joint_dp_proj':'Estimator only','avid_r2d2':'Trained policy'}; C={'joint_dp_proj':'#1F5F99','avid_r2d2':'#C2571A'}; M={'joint_dp_proj':'o','avid_r2d2':'s'}
def lines(exp,sc,keys,xl,title,name):
    fig,ax=plt.subplots(figsize=(7,4.2),dpi=200)
    for m in N:
        r=[next(x for x in S if x['exp']==exp and x['sc']==sc and x['key']==k and x['mode']==m) for k in keys]
        y=[x['change'] for x in r]
        ax.errorbar(range(len(keys)),y,yerr=[[x['change']-x['lo'] for x in r],[x['hi']-x['change'] for x in r]],color=C[m],marker=M[m],capsize=3,label=N[m])
    ax.axhline(0,color='#333',lw=1,ls='--'); ax.set_xticks(range(len(keys)),[str(k) for k in keys]); ax.set_xlabel(xl); ax.set_ylabel('Logical errors vs static (%)'); ax.set_title(title); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(f'/w/out/figures/{name}.png'); plt.close(fig)
lines('burst','burst_len',[0,1500,5000],'Commit delay (rounds)','5,000-round burst: delay removes the gain','fig_burst_delay')
lines('dropout','correlated_noise',[0,1,5,10],'Rounds dropped (%)','Dropout, hot pair','fig_dropout_pair')
lines('dropout','alias_single_hot_matched',[0,1,5,10],'Rounds dropped (%)','Dropout, hot single qubit','fig_dropout_single')
sc=[('alias_single_hot_matched','Single,\nmatched'),('heldout_alias_single_08','Single,\nheld-out'),('heldout_multi_pair_12_67','Pairs,\nheld-out'),('correlated_noise','Correlated\npair')]
fig,ax=plt.subplots(figsize=(8,4.5),dpi=200); x=np.arange(4)
def ler(s,r): v=[z for z in R if z[0]==s and z[1]=='avid_r2d2' and z[2]==r]; return 100*sum(z[4] for z in v)/sum(z[6] for z in v)
def stat(s): v=[z for z in R if z[0]==s and z[1]=='avid_r2d2' and z[2]=='veto']; return 100*sum(z[5] for z in v)/sum(z[6] for z in v)
for i,(lab,col,h) in enumerate([('veto (default)','#C2571A','//'),('hybrid_a','#B9A77C','..'),('hybrid_ab','#1F5F99',''),('static','#555555','xx')]):
    ax.bar(x+(i-1.5)*0.2,[stat(s) if lab=='static' else ler(s,lab.split()[0]) for s,_ in sc],0.2,color=col,hatch=h,edgecolor='white',label=lab)
ax.set_xticks(x,[l for _,l in sc]); ax.set_ylabel('Logical error rate (%)'); ax.set_title('Trained policy, 256 labels'); ax.legend(frameon=False); fig.tight_layout(); fig.savefig('/w/out/figures/fig_calibration_rules.png')
