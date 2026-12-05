"""Write numbers.tex (LaTeX macros) and tables/*.tex for the IEEE report from the result files.
Usage: python3 gen_numbers.py ROADMAP_DIR   (writes into ROADMAP_DIR/ieee)"""
import csv, json, os, sys
R = sys.argv[1]; OUT = os.path.join(R, "ieee"); os.makedirs(os.path.join(OUT, "tables"), exist_ok=True)
S = json.load(open(os.path.join(R, "results", "summary.json")))
NC = json.load(open(os.path.join(R, "results", "native_compare.json")))
C = {r["claim_id"]: r for r in csv.DictReader(open(os.path.join(R, "results", "earlier", "claims_S1_S24.csv")))}
F1 = json.load(open(os.path.join(R, "results", "earlier", "f10_base2030_n24.json")))
F2 = json.load(open(os.path.join(R, "results", "earlier", "f10_base2060_n24.json")))
r1, r2, r3f, orc, g3 = S["R1"], S["R2"], S["R3F"], S["R4_oracle_ler_pct"], S["G3"]

def esc(s): return s.replace("--", "-{}-").replace("%", r"\%").replace("_", r"\_").replace("&", r"\&").replace("#", r"\#").replace("->", r"$\rightarrow$").replace("~", r"$\sim$").replace(">=", r"$\geq$").replace("+-", r"$\pm$")
def sg(x, d=1): return ("+" if x >= 0 else "$-$") + f"{abs(x):.{d}f}"
def p(x, d=1): return sg(x, d) + "\\%"
def ci(e): return f"{sg(e['rel'])}\\% [{sg(e['lo'])}, {sg(e['hi'])}]"
def f10(F, k="ci_avid_vs_static"):
    c = F[k]; return f"$-${c['relative_reduction_pct']:.2f}\\% [$-${c['relative_reduction_ci95_high_pct']:.2f}, $-${c['relative_reduction_ci95_low_pct']:.2f}]"

M = {
 "RunsRone": S["R1_runs"], "RunsRtwo": S["R2_runs"], "RunsRthree": S["R3_runs"], "RunsRthreeF": S["R3F_runs"], "RunsNative": NC["compared"],
 "NativeSame": NC["identical"], "RunsFailed": S["R1_failed"] + S["R2_failed"] + S["R3_failed"] + S["R3F_failed"],
 "PairJdp": ci(r1["correlated_noise|joint_dp_proj"]), "PairRtwo": ci(r1["correlated_noise|avid_r2d2"]),
 "HoPairJdp": ci(r1["heldout_multi_pair_12_67|joint_dp_proj"]),
 "SingJdp": ci(r1["alias_single_hot_matched|joint_dp_proj"]), "SingRtwo": ci(r1["alias_single_hot_matched|avid_r2d2"]),
 "HoSingJdp": ci(r1["heldout_alias_single_08|joint_dp_proj"]), "HoSingRtwo": ci(r1["heldout_alias_single_08|avid_r2d2"]),
 "PairJdpRel": p(r1["correlated_noise|joint_dp_proj"]["rel"]), "PairRtwoRel": p(r1["correlated_noise|avid_r2d2"]["rel"]),
 "ReadJdp": p(r1["heldout_phenomenological_readout|joint_dp_proj"]["rel"]), "StreakJdp": p(r1["heldout_spatial_3qubit_streak|joint_dp_proj"]["rel"]),
 "GthreeSingJdp": ci(g3["heldout_alias_single_08|joint_dp_proj"]), "GthreeSingRtwo": ci(g3["heldout_alias_single_08|avid_r2d2"]),
 "GthreePairJdp": ci(g3["heldout_multi_pair_12_67|joint_dp_proj"]), "GthreePairRtwo": ci(g3["heldout_multi_pair_12_67|avid_r2d2"]),
 "GthreeSingJdpAbs": f"{-g3['heldout_alias_single_08|joint_dp_proj']['rel']:.1f}\\%", "GthreeSingRtwoAbs": f"{-g3['heldout_alias_single_08|avid_r2d2']['rel']:.1f}\\%",
 "LabJdpVsStatic": p(r2["heldout_alias_single_08|joint_dp_proj|R2_L256"]["rel_static"]),
 "LabJdpVsStaticK": p(r2["heldout_alias_single_08|joint_dp_proj|R2_L1024"]["rel_static"]),
 "LabRtwoVsStatic": p(r2["heldout_alias_single_08|avid_r2d2|R2_L256"]["rel_static"]),
 "UnlabPair": p(r2["correlated_noise|joint_dp_proj|R2_unlab256"]["rel"]), "UnlabSing": p(r2["heldout_alias_single_08|joint_dp_proj|R2_unlab256"]["rel"]),
 "FtenOff": f10(F1), "FtenFresh": f10(F2), "FtenMem": f10(F1, "ci_avid_vs_mem"),
 "FtenStatic": f"{100*F1['mean_ler']['static']:.2f}\\%", "FtenAvid": f"{100*F1['mean_ler']['avid_v2']:.2f}\\%",
 "FtenOracle": f"{100*F1['mean_ler']['oracle']:.2f}\\%",
 "DelayFiveMs": ci(r3f["W256|N5000|d1500|joint_dp_proj"]), "DelayTwentyMs": ci(r3f["W256|N20000|d1500|joint_dp_proj"]),
 "OrcPair": f"{orc['correlated_noise']:.2f}\\%", "OrcSing": f"{orc['alias_single_hot_matched']:.2f}\\%",
}
with open(os.path.join(OUT, "numbers.tex"), "w") as f:
    for k, v in M.items(): f.write(f"\\newcommand{{\\n{k}}}{{{v}}}\n")

def write(name, s):
    open(os.path.join(OUT, "tables", name + ".tex"), "w").write(s)
    with open(os.path.join(OUT, "numbers.tex"), "a") as f:
        f.write("\\newcommand{\\tab" + name.capitalize() + "}{%\n" + s + "}\n")

# Table: R1 all modes
rows = []
for sc, lab in [("correlated_noise", "Hot pair (4,5)"), ("heldout_multi_pair_12_67", "Held-out pairs"), ("alias_single_hot_matched", "Hot single Z3$^\\dagger$"),
                ("heldout_alias_single_08", "Held-out singles Z0,Z8$^\\dagger$"), ("heldout_phenomenological_readout", "Readout flips"), ("heldout_spatial_3qubit_streak", "3-qubit streak")]:
    rows.append(f"{lab} & {r1[sc+'|static']['ler']:.2f} & {orc[sc]:.2f} & " if sc in orc else f"{lab} & {r1[sc+'|static']['ler']:.2f} & -- & ")
    rows[-1] += " & ".join(ci(r1[f"{sc}|{m}"]) for m in ("joint_dp_proj", "avid_r2d2", "b4_oracle", "marginal_lbfgs")) + r" \\"
write("rone", "\n".join(rows))

# Table: label budget (held-out singles + held-out pairs)
rows = []
for a, lab in [("R2_L64", "64"), ("R2_L128", "128"), ("R2_L256", "256"), ("R2_L512", "512"), ("R2_L1024", "1024"), ("R2_unlab256", "256 unl.")]:
    e = lambda sc, m: r2[f"{sc}|{m}|{a}"]
    v = e("heldout_alias_single_08", "joint_dp_proj")["veto_share"]
    rows.append(f"{lab} & {e('heldout_alias_single_08','joint_dp_proj')['ler']:.2f} & {e('heldout_alias_single_08','avid_r2d2')['ler']:.2f} & "
                f"{e('heldout_multi_pair_12_67','joint_dp_proj')['ler']:.2f} & {e('heldout_multi_pair_12_67','avid_r2d2')['ler']:.2f} & "
                f"{'--' if v is None else f'{100*v:.0f}'} \\\\")
off = lambda sc, m: r1[f"{sc}|{m}"]["ler"]
rows.insert(0, f"0 (off) & {off('heldout_alias_single_08','joint_dp_proj'):.2f} & {off('heldout_alias_single_08','avid_r2d2'):.2f} & "
               f"{off('heldout_multi_pair_12_67','joint_dp_proj'):.2f} & {off('heldout_multi_pair_12_67','avid_r2d2'):.2f} & 0 \\\\")
write("budget", "\n".join(rows))

# Table: G3
rows = []
for k, rule in [("heldout_alias_single_08|joint_dp_proj", "adj.\\ CI $<0$"), ("heldout_alias_single_08|avid_r2d2", "adj.\\ CI $<0$"),
                ("heldout_multi_pair_12_67|joint_dp_proj", "CI $<+2\\%$"), ("heldout_multi_pair_12_67|avid_r2d2", "CI $<+2\\%$")]:
    sc, m = k.split("|"); lab = ("Singles Z0,Z8" if "single" in sc else "Pairs (1,2),(6,7)") + ", " + m.replace("_", r"\_")
    hp = g3[k]['holm_p']; hps = "$<$0.001" if hp < 0.001 + 1e-12 else f"{hp:.3f}"
    rows.append(f"{lab} & {ci(g3[k])} & {hps} & {rule} & {'yes' if g3[k]['met'] else 'no'} \\\\")
write("gthree", "\n".join(rows))

# Table: FIFO delay
rows = []
for n, lab in zip([60, 600, 5000, 20000, 50000], ["0.06", "0.6", "5", "20", "50"]):
    rows.append(f"{lab} & " + " & ".join(ci(r3f[f"W256|N{n}|d{d}|joint_dp_proj"]) for d in (256, 1500, 5000)) + r" \\")
write("delay", "\n".join(rows))

# Table: F10
rows = []
for F, lab in [(F1, "Official"), (F2, "Fresh")]:
    m = F["mean_ler"]
    rows.append(f"{lab} & {100*m['static']:.2f} & {100*m['memoryless']:.2f} & {100*m['avid_v2']:.2f} & {100*m['oracle']:.2f} & {f10(F)} \\\\")
write("ften", "\n".join(rows))

# Table: claims (compact)
rows = []
for cid in sorted(C, key=lambda x: int(x[1:])):
    r = C[cid]; claim = r["claim"].replace("Sachin's rule", "my rule")
    rows.append(f"{cid} & {esc(claim)} & {esc(r['key_number'])} & {esc(r['status'])} \\\\")
write("claims", "\n".join(rows))
print("wrote numbers.tex and", len(os.listdir(os.path.join(OUT, "tables"))), "tables")

# Table: label noise (R5, post-hoc), from data/r5_summary.json
P5 = os.path.join(R, "data", "r5_summary.json")
if os.path.exists(P5):
    R5 = json.load(open(P5)); c5 = R5["cells"]
    g = lambda sc, mo, lab, fl: c5[f"{sc}|{mo}|{lab}|{fl}"]
    rows = []
    for fl in (0.0, 0.01, 0.02, 0.05, 0.1, 0.2):
        S, P = "heldout_alias_single_08", "heldout_multi_pair_12_67"
        rows.append(f"{100*fl:g}\\% & {sg(g(S,'joint_dp_proj',256,fl)['rel'])}\\% & {sg(g(S,'joint_dp_proj',1024,fl)['rel'])}\\% & "
                    f"{sg(g(S,'avid_r2d2',256,fl)['rel'])}\\% & {sg(g(P,'joint_dp_proj',256,fl)['rel'])}\\% & "
                    f"{g(S,'joint_dp_proj',256,fl)['veto_hot']:.0f}/{g(S,'joint_dp_proj',1024,fl)['veto_hot']:.0f} & {g(P,'joint_dp_proj',256,fl)['veto_hot']:.0f} \\\\")
    write("rfive", "\n".join(rows))
    with open(os.path.join(OUT, "numbers.tex"), "a") as f:
        S, P = "heldout_alias_single_08", "heldout_multi_pair_12_67"
        for k, v in {"RunsRfive": R5["runs"], "RfiveNoop": f"{R5['noop_identical'][0]}/{R5['noop_identical'][1]}",
                     "RfiveSingTen": ci(g(S, "joint_dp_proj", 256, 0.1)), "RfiveSingTwenty": ci(g(S, "joint_dp_proj", 256, 0.2)),
                     "RfiveSingKTwenty": ci(g(S, "joint_dp_proj", 1024, 0.2)), "RfivePairTwenty": ci(g(P, "joint_dp_proj", 256, 0.2))}.items():
            f.write(f"\\newcommand{{\\n{k}}}{{{v}}}\n")

# R6: held-out singles on seeds 3050-3099 (static-vs-Bayes check), from data/r6_summary.json
P6 = os.path.join(R, "data", "r6_summary.json")
if os.path.exists(P6):
    R6 = json.load(open(P6)); hb = orc["heldout_alias_single_08"]
    c6 = lambda t: f"{sg(t[0])}\\% [{sg(t[1])}, {sg(t[2])}]"
    with open(os.path.join(OUT, "numbers.tex"), "a") as f:
        for k, v in {"SixStatic": f"{R6['static_mean']:.2f}\\%", "SixJdp": c6(R6["joint_dp_proj_vs_static"]), "SixRtwo": c6(R6["avid_r2d2_vs_static"]),
                     "SixLabJdp": c6(R6["joint_dp_proj_R6_R2_L256_vs_off"]), "SixLabRtwo": c6(R6["avid_r2d2_R6_R2_L256_vs_off"]),
                     "SixLabJdpStatic": f"{sg(R6['joint_dp_proj_R6_R2_L256_vs_static'])}\\%",
                     "SixLabJdpKStatic": f"{sg(R6['joint_dp_proj_R6_R2_L1024_vs_static'])}\\%",
                     "SixLabRtwoStatic": f"{sg(R6['avid_r2d2_R6_R2_L256_vs_static'])}\\%",
                     "SixLabRtwoKStatic": f"{sg(R6['avid_r2d2_R6_R2_L1024_vs_static'])}\\%",
                     "HoSingJdpBayes": f"{sg(100*(r1['heldout_alias_single_08|joint_dp_proj']['ler']/hb-1))}\\%",
                     "HoSingStatic": f"{r1['heldout_alias_single_08|static']['ler']:.2f}\\%", "HoSingBayes": f"{hb:.2f}\\%",
                     "FifoTwentyExact": f"{sg(r3f['W256|N20000|d1500|joint_dp_proj']['rel'],2)}\\% [{sg(r3f['W256|N20000|d1500|joint_dp_proj']['lo'],2)}, {sg(r3f['W256|N20000|d1500|joint_dp_proj']['hi'],2)}]",
                     "FifoTwentyStatic": f"{r3f['W256|N20000|d1500|joint_dp_proj']['static']:.2f}\\%", "FifoTwentyMode": f"{r3f['W256|N20000|d1500|joint_dp_proj']['mode']:.2f}\\%"}.items():
            f.write(f"\\newcommand{{\\n{k}}}{{{v}}}\n")
