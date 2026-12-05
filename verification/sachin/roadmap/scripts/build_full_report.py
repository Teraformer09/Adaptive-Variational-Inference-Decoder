"""Full AVID independent-validation report (all roadmap work). Numbers are read from results/summary.json,
results/native_compare.json, results/earlier/claims_S1_S24.csv and results/earlier/f10_*.json.
Usage: python build_full_report.py ROADMAP_DIR OUT.pdf   (needs reportlab; figures from build_report.py must exist)"""
import csv, json, os, sys
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak

R = sys.argv[1]; OUT = sys.argv[2]
S = json.load(open(os.path.join(R, "results", "summary.json")))
NC = json.load(open(os.path.join(R, "results", "native_compare.json")))
C = {r["claim_id"]: r for r in csv.DictReader(open(os.path.join(R, "results", "earlier", "claims_S1_S24.csv")))}
F1 = json.load(open(os.path.join(R, "results", "earlier", "f10_base2030_n24.json")))
F2 = json.load(open(os.path.join(R, "results", "earlier", "f10_base2060_n24.json")))
FIG = os.path.join(R, "results", "figures"); EAR = os.path.join(R, "results", "earlier")
r1, r2, r3f, orc, g3 = S["R1"], S["R2"], S["R3F"], S["R4_oracle_ler_pct"], S["G3"]
INK, MUTED = "#191919", "#666666"

def ci(e): return f"{e['rel']:+.1f}% [{e['lo']:+.1f}, {e['hi']:+.1f}]"
def pct(x): return f"{x:+.1f}%"
def K(cid): return C[cid]["key_number"]
def f10(F, k="ci_avid_vs_static"):
    c = F[k]; return f"-{c['relative_reduction_pct']:.2f}% [-{c['relative_reduction_ci95_high_pct']:.2f}, -{c['relative_reduction_ci95_low_pct']:.2f}]"

ss = getSampleStyleSheet()
TITLE = ParagraphStyle("T", parent=ss["Title"], fontSize=17, leading=21, spaceAfter=10, textColor=colors.HexColor(INK))
H1 = ParagraphStyle("H1", parent=ss["Heading1"], keepWithNext=1, fontSize=13.5, spaceBefore=10, spaceAfter=5, textColor=colors.HexColor(INK))
H2 = ParagraphStyle("H2", parent=ss["Heading2"], keepWithNext=1, fontSize=11, spaceBefore=7, spaceAfter=3, textColor=colors.HexColor(INK))
B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=9, leading=12.3, spaceAfter=4)
AB = ParagraphStyle("AB", parent=B, leftIndent=12, rightIndent=12, fontSize=9, leading=12.5)
SM = ParagraphStyle("SM", parent=B, fontSize=7.6, leading=9.6, textColor=colors.HexColor(MUTED))
BL = ParagraphStyle("BL", parent=B, leftIndent=11, bulletIndent=2, spaceAfter=2)
TC = ParagraphStyle("TC", parent=B, fontSize=7.4, leading=9.2, spaceAfter=0)
P = lambda t: Paragraph(t, B)
def bullets(items): return [Paragraph(t, BL, bulletText="•") for t in items]
def table(rows, widths):
    t = Table([[Paragraph(str(c), TC) for c in r] for r in rows], colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cccccc")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f2f2f2")),
                           ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    return t
def img(path, w=170):
    iw, ih = ImageReader(path).getSize(); return Image(path, width=w * mm, height=w * mm * ih / iw)
def cap(t): return Paragraph(t, SM)

st = [Paragraph("AVID Independent Validation: Methods, Results and Contributions", TITLE)]

# ---------------- Abstract ----------------
st += [Paragraph("Abstract", H1), Paragraph(
    "The Adaptive Variational Inference Decoder (AVID) re-estimates surface-code noise from a window of syndrome rounds and adapts the weights of a fixed-point "
    "belief-propagation decoder. As the independent challenger in the AVID integrated plan, I tested whether that adaptation still helps once syndrome aliases, "
    "calibration cost and slow-loop delay are included. I built an independent Stim/PyMatching model with an exact logical-error reference, then ran matched "
    "experiments through the team's own executables: the V1 and V2 daemons, the Layer 5 F10 closed-loop harness, and the latest AVID_EPJ_Patches build with "
    f"native Verilator RTL. On correlated-pair hotspots adaptation roughly halves the logical error rate ({ci(r1['correlated_noise|joint_dp_proj'])} in the daemon), and the F10 "
    f"result reproduces ({f10(F1)}). On single-qubit hotspots that produce exactly the same syndrome histogram, every adaptive controller is about three times worse "
    f"than static decoding ({ci(r1['alias_single_hot_matched|joint_dp_proj'])}), because the 16-bin histogram has rank 9 and the pair rule decides the alias. "
    f"A pre-registered labeled-calibration test on held-out alias models passes ({pct(g3['heldout_alias_single_08|joint_dp_proj']['rel'])} with 256 labels), but does not "
    "bring the trained policy back to static. I also found that the stock causal scheduler never commits when the commit delay exceeds the window, so realistic "
    "millisecond delays silently reduce AVID to static, and that replay mode cannot score against truth. All results are simulation-derived at distance 3 unless stated.", AB)]

# ---------------- 1 Introduction ----------------
st += [Paragraph("1. Introduction and role", H1), P(
    "The AVID integrated plan (20-30 November 2026) combines three pieces of work: Tirtha's five-layer AVID V2 implementation, Dhaya's exact logical-coset analysis "
    "and calibration module, and my independent challenge. My assignment was to supply adversarial fixtures, run them through the actual decoder, test the "
    "calibration hypothesis on held-out data, run delay and burst sweeps, extend to readout noise and d=5 where possible, and audit statistics, leakage and replay. "
    "The scientific question set by the plan is: when does uncertainty-aware adaptation improve decoding, and what extra information is needed when the syndrome "
    "alone cannot identify the cause of an error?"),
    P("The plan's experiment matrix (C0-C7) and gates (G1-G6) define what had to be shown. Appendix A maps each item to the work below.")]

# ---------------- 2 Contributions ----------------
st += [Paragraph("2. Contributions", H1)] + bullets([
    "<b>Independent reference model.</b> A Stim/PyMatching d=3 model with 21 fault mechanisms, an exact dynamic-programming joint distribution checked against "
    "2<super>21</super> enumeration, and a Python port of the AVID projection that matches the repository C++ on 3,000 of 3,000 vectors (S1-S3, S14).",
    "<b>The alias trap, shown and quantified.</b> A one-parameter family of noise models with identical syndrome histograms, and matched daemon scenarios, showing "
    "that the gain on correlated pairs turns into a roughly threefold loss on single-qubit hotspots (S2, S18).",
    "<b>Reproduction through every AVID build.</b> The same gain and loss in the V1 daemon, the V2 daemon with a Verilator bridge, and the latest build (S4, S5, S18); "
    "an independent rerun of Tirtha's F10 headline result on official and fresh seeds.",
    "<b>Policy ablation.</b> Nine controller modes on matched trajectories: the trained R2D2 policy is not distinguishable from the estimator-only modes (S6, S19).",
    "<b>Labeled calibration.</b> A proposed budget (256 labels in 4,096 rounds), first tested on my own data (S10, S11) and then as a pre-registered held-out test "
    "inside the daemon, which passes gate G3 with stated limits (S20).",
    "<b>Delay and burst limits.</b> A timeline model (S7, S8), daemon burst-length sweeps, and the discovery that the stock scheduler drops every commit when delay "
    "exceeds the window (S21, S22).",
    "<b>Extensions.</b> Four-round circuit-level noise, measurement-unaware baselines, basis coupling and d=5 code capacity (S9, S12, S13).",
    "<b>Native RTL equivalence.</b> A native Verilator build of the repository RTL that gives identical daemon results to the C++ fallback in "
    f"{NC['identical']}/{NC['compared']} runs (S23).",
    "<b>Audits.</b> One fixture traced end to end, the replay ground-truth defect, a repository test and claim audit, and a code-level leakage audit (S15-S17, S24).",
    "<b>Reproducibility.</b> Verification package (PR #1, merged), review fixes, analysis-only daemon options, a pre-registration committed before the closure runs, "
    "raw data and scripts that regenerate every table (PR #15)."])

# ---------------- 3 Methodology ----------------
st += [Paragraph("3. Methodology", H1)] + bullets([
    "<b>Independence first.</b> Effects were first established with code I wrote (Stim sampler, exact distributions), then confirmed through the team's executables, "
    "never the other way round.",
    "<b>Same executable, matched trajectories.</b> Every controller is compared on the same seeds and syndrome stream. I checked this directly: static failure counts "
    "are identical across all nine modes for every scenario and seed.",
    "<b>Exact references.</b> Wherever the model allows it, results are compared with the exact Bayes-optimal logical error rate rather than with another estimate.",
    "<b>Adversarial but fair fixtures.</b> Single-qubit scenarios are constructed to give exactly the same 16-bin syndrome distribution as the team's pair scenarios "
    "(maximum difference 2.2e-16), so the only difference is the cause, not the data.",
    "<b>Held-out discipline.</b> Calibration rules were fixed before testing; held-out alias models (Z0 and Z8 replacing pairs (1,2) and (6,7)) were never used while "
    "designing them; calibration shots use their own seed range (4000+), disjoint from all evaluation seeds.",
    "<b>Pre-registration.</b> For the closure runs, endpoints, seeds, tests and pass rules were committed (447e298) before any run. Post-hoc additions are labelled.",
    "<b>Evidence labels.</b> Each claim is marked as run by me, read from code, or a model result, and states what it does not establish (Appendix B).",
    "<b>Statistics.</b> Relative change in mean LER, paired by seed, with 95% percentile bootstrap CIs (5000 resamples); Holm correction for the G3 primary "
    "comparisons. Time is expressed with 1 round = 1 us, an assumption the team has not yet agreed."])

# ---------------- 4 Methods ----------------
st += [Paragraph("4. Methods", H1), Paragraph("4.1 Independent model", H2), P(
    "Rotated d=3 surface code, Z errors, code capacity: 9 single-qubit and 12 nearest-neighbour pair mechanisms using the repository check layout (asserted against "
    "the C++ event signatures). The exact joint distribution P(syndrome, logical) is computed by sequential XOR convolution over the 21 mechanisms and checked against "
    "brute force over all 2<super>21</super> fault subsets; a Stim circuit provides an independent sampler (chi-square check). Decoders compared: static minimum-weight "
    "prior, MAP estimate with the AVID pair projection, MAP with an exact pair-aware decision, PyMatching with true marginals, and the exact Bayes-optimal decision."),
    Paragraph("4.2 AVID executables used", H2)]
st += [table([
    ["build", "what was run", "bridge / RTL", "used for"],
    ["V1, Teraformer09 AVID_EPJ_Patches 54da68d", "avid_daemon, pytest suite, Python BP reference", "C++ mirror of the RTL", "S4, S6, S8, S14-S17"],
    ["V2, chasinrukup layer3 b49d0ea + layer4 190b206", "avid_daemon with alias scenario patch", "native Verilator 5.020 bridge", "S5, Task 25 scorecard"],
    ["V2, chasinrukup layer5", "F10 closed loop: L1 -> L3 -> C++ L2 (82-D policy) -> RTL", "Verilator 5.020", "F10 reproduction"],
    ["latest, AVID_EPJ_Patches 3e75ef7", "avid_daemon + analysis-only options (all off by default)", "C++ fallback; native Verilator 5.054 check", "S18-S24"],
], [52*mm, 55*mm, 38*mm, 30*mm])]
st += [Paragraph("4.3 Scenarios", H2), table([
    ["scenario", "hot mechanisms", "role"],
    ["correlated_noise", "Z4 0.055, pair (4,5) 0.075", "team's hot-pair case (development)"],
    ["alias_single_hot_matched", "Z4 0.055, Z3 0.0819 (pair at background)", "same histogram, single cause (development)"],
    ["heldout_multi_pair_12_67", "pairs (1,2) 0.078, (6,7) 0.082 + singles", "team's held-out pair case"],
    ["heldout_alias_single_08", "Z0 0.0848, Z8 0.0887 (pairs at background)", "same histogram, single cause, held-out"],
    ["heldout_phenomenological_readout / _3qubit_streak", "readout flips / 3-qubit streak", "out-of-model noise"],
    ["burst_len", "correlated_noise rates inside a burst", "burst length vs commit delay"],
], [55*mm, 62*mm, 58*mm])]
st += [Paragraph("4.4 Labeled calibration rule", H2), P(
    "Before evaluation, N labeled shots are drawn on a separate random stream. For each shot, the label records whether the static single-qubit correction leaves a "
    "logical error. For every syndrome where the pair rule can act, the pair rule is vetoed if the Wilson 95% upper bound of that failure rate is below 0.5, meaning "
    "the labels say the single fault is the cause. Nothing else is tuned. Budgets 0, 64, 128, 256, 512 and 1024 were tested; the earlier own-data test used the first "
    "n rounds of each window as labeled."),
    Paragraph("4.5 Delay, circuit-level and d=5 studies", H2), P(
    "Delay: a timeline model of windowed estimation with commit delay D (500 trials per cell), compared with the daemon at zero delay, and daemon burst sweeps "
    "(burst 60 to 50,000 rounds, delay 0 to 5,000 rounds, window 256 and 1024). Circuit level: four noisy measurement rounds in Stim with 100,000 shared shots and "
    "20 estimator seeds. d=5: exact code-capacity distributions with multinomial fits and estimator variants. The daemon itself is fixed at d=3."),
    Paragraph("4.6 Statistics and reproducibility", H2), P(
    f"Closure runs: R1 {S['R1_runs']} (nine modes), R2 {S['R2_runs']} (calibration budgets), R3 {S['R3_runs']} and R3F {S['R3F_runs']} (bursts), native {NC['compared']}; "
    f"{S['R1_failed'] + S['R2_failed'] + S['R3_failed'] + S['R3F_failed']} failures. With all new options off, the patched daemon reproduces 950 earlier runs exactly. "
    "Every table regenerates from the raw data with one script.")]

# ---------------- 5 Results ----------------
st += [Paragraph("5. Results", H1), Paragraph("5.1 Independent cross-check and the alias trap", H2), P(
    "In my independent model the AVID projection halves the logical error rate on a hot correlated pair: -53.6% at a window of 4096 rounds and -49.4% "
    "(95% CI -53.4 to -44.2) at 256 rounds. The 16-bin syndrome histogram has Jacobian rank 9 of 21, so the estimator splits the excess at syndrome 0x4 "
    "according to its prior, not the data. When the same excess is moved from the pair to qubit 3 with the histogram held exactly fixed, the gain becomes a "
    "loss: +216% at the end of the alias family, 3.2 times the optimum (Figure 1). The earlier scenario R3, which is close to but not exactly histogram-matched, "
    "gives +202%."), img(os.path.join(EAR, "fig_trap_curve.png"), 140),
    cap("Figure 1. Alias family with an identical 16-bin histogram at every x (independent model, W = 4096). The projection is near-optimal while the pair is the "
        "cause and up to 3.2x the optimum when the single fault is.")]
st += [Paragraph("5.2 The same effect through the AVID executables", H2), P(
    "The effect carries over to the team's executables. V1 daemon (10 seeds): hot pair 8.88% to 4.43% (joint_dp_proj) and 4.38% (trained RL); hot single "
    "3.28% to 9.38% and 9.60%. V2 daemon with a Verilator bridge: hot pair 8.87% to 4.58%, hot single 3.28% to 9.27%. On the latest build all nine controller "
    "modes were run on matched trajectories with exactly matched single-hot scenarios (Figure 2, Table 1)."),
    img(os.path.join(FIG, "fig1_r1.png"), 165), cap("Figure 2. LER change vs static, latest build, 50 seeds per scenario, paired 95% CIs in Table 1.")]
rows = [["scenario", "static %", "Bayes-opt. %", "joint_dp_proj", "avid_r2d2", "b4_oracle"]]
for sc, lab in [("correlated_noise", "hot pair (4,5)"), ("heldout_multi_pair_12_67", "held-out pairs"), ("alias_single_hot_matched", "hot single Z3, matched"),
                ("heldout_alias_single_08", "held-out singles, matched"), ("heldout_phenomenological_readout", "readout flips"), ("heldout_spatial_3qubit_streak", "3-qubit streak")]:
    rows.append([lab, f"{r1[sc+'|static']['ler']:.2f}", f"{orc[sc]:.2f}" if sc in orc else "n/a", ci(r1[sc+"|joint_dp_proj"]), ci(r1[sc+"|avid_r2d2"]), ci(r1[sc+"|b4_oracle"])])
st += [table(rows, [38*mm, 15*mm, 17*mm, 36*mm, 36*mm, 33*mm]), cap(
    "Table 1. Latest build (3e75ef7). Every adaptive mode is worse than static on all 50 seeds in both matched single-hot scenarios. b4_oracle is a parameter oracle "
    "that still applies the pair rule; it is not the Bayes-optimal decision.")]
st += [Paragraph("5.3 Policy ablation (C7)", H2), P(
    "The trained policy does not separate from the estimator-only modes. In V1 the RL controller gave 4.38% vs 4.43% on the hot pair and 9.60% vs 9.38% on "
    f"the hot single, and in 346 decisions it never chose an action that switches the pair rule off. Latest build: avid_r2d2 {pct(r1['correlated_noise|avid_r2d2']['rel'])} vs "
    f"joint_dp_proj {pct(r1['correlated_noise|joint_dp_proj']['rel'])} on the hot pair, and within about one point in every scenario; b2_pid and b3_covariance behave the same.")]
st += [Paragraph("5.4 Reproduction of the F10 headline result", H2), P(
    f"Running Tirtha's F10 closed loop (full L1 to RTL path, V2 82-D policy) independently on the official seeds 2030-2053 reproduces the reported result: "
    f"AVID {f10(F1)} vs static, mean LER {F1['mean_ler']['static']:.4f} to {F1['mean_ler']['avid_v2']:.4f}. On fresh seeds 2060-2083 the gain is smaller: {f10(F2)}. "
    f"Against the memoryless baseline the gain is {f10(F1, 'ci_avid_vs_mem')} on the official seeds. This is a favourable-regime reproduction, not a held-out replay.")]
st += [Paragraph("5.5 Labeled calibration (C4, gate G3)", H2), P(
    "On my own data, labeling the first 256 of 4096 rounds cut the worst-case excess over the optimum from 7.09 to 0.79 points (0.22 with 1024 labels); at "
    "circuit level, 1024 labeled experiments brought the single case from 29.1% to 12.8-13.4%. The held-out test inside the daemon (Figure 3, Table 2) passes "
    "the pre-registered rule."),
    img(os.path.join(FIG, "fig2_r2.png"), 160), cap("Figure 3. LER against labeled calibration shots on the development and held-out single-hot scenarios.")]
rows = [["G3 primary comparison (256 labels vs off)", "change [95% CI]", "Holm p", "met"]]
for k in ["heldout_alias_single_08|joint_dp_proj", "heldout_alias_single_08|avid_r2d2", "heldout_multi_pair_12_67|joint_dp_proj", "heldout_multi_pair_12_67|avid_r2d2"]:
    rows.append([k.replace("|", ", "), ci(g3[k]), f"{g3[k]['holm_p']:.4f}", "yes" if g3[k]["met"] else "no"])
st += [table(rows, [72*mm, 52*mm, 22*mm, 15*mm]), cap(
    f"Table 2. Rule: held-out singles must improve (Holm-adjusted CI below 0); held-out pairs must not worsen by more than 2%. Even with labels, held-out singles stay "
    f"above static: joint_dp_proj {pct(r2['heldout_alias_single_08|joint_dp_proj|R2_L256']['rel_static'])} (1024 labels: "
    f"{pct(r2['heldout_alias_single_08|joint_dp_proj|R2_L1024']['rel_static'])}), avid_r2d2 {pct(r2['heldout_alias_single_08|avid_r2d2|R2_L256']['rel_static'])}. "
    f"Unlabeled calibration (3e75ef7 mode) helps pairs ({pct(r2['correlated_noise|joint_dp_proj|R2_unlab256']['rel'])}) and slightly worsens singles "
    f"({pct(r2['heldout_alias_single_08|joint_dp_proj|R2_unlab256']['rel'])}). Cost: 256 labeled rounds, 0.256 ms at the assumed timebase.")]
st += [Paragraph("5.6 Commit delay and burst duration (C3)", H2), P(
    "In my timeline model (Figure 4), with a 1.5 ms commit delay and window 256 a burst must last about 5,000 rounds to recover half of the static-to-optimal "
    "gap, and nothing helps a 60 us burst. At zero delay the daemon agrees with the model within 0.2 points in three of four cells (one gap: 5.01% vs 5.72% "
    "for a short burst at window 256)."), img(os.path.join(EAR, "fig_tracking.png"), 170),
    cap("Figure 4. Timeline model: share of the static-to-optimal gap recovered against burst duration, for commit delays of 0, 1.5 and 6 ms."),
    P("In the daemon, the stock causal scheduler keeps one pending commit and each new schedule moves its due round forward. With a commit delay longer than the window, "
      "no adaptive commit ever lands: in all 400 runs with delays of 1500 or 5000 rounds the weight bank was committed once (at boot) and AVID equalled static exactly. "
      "With a FIFO scheduler option added for testing (post-hoc), each update lands at its own window end plus the delay (Figure 5)."),
    img(os.path.join(FIG, "fig3_r3f.png"), 160)]
rows = [["burst", "delay 256 rounds", "delay 1.5 ms", "delay 5 ms"]]
for n, lab in zip([60, 600, 5000, 20000, 50000], ["0.06 ms", "0.6 ms", "5 ms", "20 ms", "50 ms"]):
    rows.append([lab] + [ci(r3f[f"W256|N{n}|d{d}|joint_dp_proj"]) for d in (256, 1500, 5000)])
st += [table(rows, [22*mm, 48*mm, 48*mm, 48*mm]), cap("Figure 5 and Table 3. Burst-window LER change vs static, joint_dp_proj, window 256, FIFO scheduler, 10 seeds. "
                                                      "A 60 us burst is never tracked; with a 1.5 ms delay a burst must last several milliseconds.")]
st += [Paragraph("5.7 Circuit-level noise, readout and d=5 (C5)", H2)] + bullets([
    "Four-round circuit noise (Stim, 100,000 shots): the trap survives, with the single case rising from 11.75% to 28.9-29.1%, and a measurement-unaware "
    "estimator does worse than static (15.28% vs 10.18%).",
    f"Readout flips and a 3-qubit streak in the daemon: joint_dp_proj {pct(r1['heldout_phenomenological_readout|joint_dp_proj']['rel'])} and "
    f"{pct(r1['heldout_spatial_3qubit_streak|joint_dp_proj']['rel'])} vs static; the pair-hot structure still dominates.",
    "Z-check syndromes add no rank under independent X/Z noise (rank 9 either way); they would help only if hotspots couple the two bases (a hypothesis).",
    "d=5 code capacity: the exact alias disappears, but the pair assumption still costs 1.0-9.6% LER for a hot single (median 6.3%), and the estimator needs about "
    "four times more data than at d=3."])
st += [Paragraph("5.8 RTL equivalence (C6)", H2), P(
    f"Verilator 5.054 built the seven repository RTL files natively; the testbench gives K=1..5 core cycles 7/12/17/22/27 (K=3: 17 core, 22 AXI) with 0 reference "
    f"mismatches, and the bridge transaction test passes. {NC['identical']} of {NC['compared']} daemon runs on the native bridge give identical failure counts to the C++ "
    "fallback. Cycle counts are simulation, not silicon timing.")]
st += [Paragraph("5.9 Audits (G1 and evidence quality)", H2)] + bullets([
    "Fixture trace (21 Nov task): trajectory test_traj_00_s30000, round 208, syndrome 0x4 from a Z3 error, corrected on qubit 3 in 17 cycles by the bit-exact "
    "reference, with no truth visible to the decoder.",
    "Replay ground truth: in V1, replay reads truth from packet bits that hold the sequence number (3,968 vs 371 failures on identical syndromes); in V2 and the "
    "latest build, replay truth is the static decoder's own output.",
    "Repository audit: 204 pytest tests pass; the reported -31.2% to -45.9% gains reproduce from the summary JSON; one count claim could not be mapped to data.",
    "Leakage (latest build, code reading): physical errors and true parameters are used only to generate syndromes, to score, for metrics, in the named oracle mode "
    "and in the two calibration simulations; the R2D2 policy receives only syndrome-derived inputs.",
    "Verification package and review: PR #1 merged after fixing all five review comments, including a histogram-matching claim that was corrected in the package, "
    "the paper text and the claim record."])

# ---------------- 6 Discussion ----------------
st += [Paragraph("6. Discussion", H1), P(
    "The positive result is real and reproducible: on correlated-pair hotspots adaptation halves the logical error rate in my own model and in every AVID build, and "
    "the F10 gain reproduces. The negative result is equally robust: the gain comes from a modelling assumption, that excess mass at an aliased syndrome belongs to a "
    "pair. The syndrome histogram cannot test that assumption, so when a single-qubit fault is the cause, every adaptive mode, including the trained policy, is about "
    "three times worse than static. Labeled calibration supplies the missing information and passes the held-out test, but it removes only the pair rule; the trained "
    "policy's other actions still leave it about twice as bad as static. Finally, adaptation needs time: with millisecond commit delays only bursts lasting several "
    "milliseconds benefit, and the stock scheduler does not adapt at all once the delay exceeds the window."),
    P("What this supports for the manuscript: a conditional claim. Adaptation helps under sustained correlated-pair noise with bursts long compared with the commit "
      "delay; it harms under single-qubit hotspots unless labeled calibration is used; and the trained policy has not been shown to add value over the estimator.")]

# ---------------- 7 Threats ----------------
st += [Paragraph("7. Threats to validity", H1)] + bullets([
    "Simulation only; no hardware timing. Time figures assume 1 round = 1 us.",
    "The daemon is d=3 code capacity; d=5 and circuit-level results come from my own model only.",
    "The labeled-calibration rule is mine, not Dhaya's estimator, and the labels are simulated.",
    "The FIFO scheduler and its burst results (R3F) are post-hoc.",
    "For the held-out singles on seeds 3000-3049, static LER is 4.1 standard errors below its exact value; other seed ranges and a 400,000-round run agree with the exact "
    "value. Paired comparisons are unaffected because all modes share the same trajectory per seed.",
    "Real-device prevalence of single-qubit hotspots is unknown; the trap shows a failure mode, not its frequency."])

st += [Paragraph("8. Conclusion", H1), P(
    "Every item assigned to the independent challenge in the plan now has evidence: positive and negative controls through the actual decoder, a held-out calibration "
    "test, delay and burst limits, native RTL equivalence and a leakage audit. The evidence supports a conditional, falsifiable claim rather than a general improvement, "
    "and identifies two implementation defects (scheduler commits and replay scoring) that affect what the current executable can demonstrate.")]

# ---------------- Appendix A ----------------
st += [PageBreak(), Paragraph("Appendix A. Roadmap coverage", H1), table([
    ["plan item", "what was done", "status", "claims"],
    ["C0 static baseline", "matched static in every comparison; exact Bayes-optimal reference", "done", "S1, S18"],
    ["C1 hot correlated pair", "Stim, V1, V2, latest daemon, F10 rerun", "done", "S1, S4, S5, S18"],
    ["C2 indistinguishable hot single", "exact-histogram family and matched daemon scenarios, incl. held-out", "done", "S2, S18"],
    ["C3 drift and duration", "timeline model, daemon burst x delay sweeps, scheduler defect", "done", "S7, S8, S21, S22"],
    ["C4 label-budget sweep", "0/64/128/256/512/1024 labels, held-out aliases, cost", "done", "S10, S11, S20"],
    ["C5 readout and d=5", "4-round circuit noise, daemon readout/streak, d=5 code capacity", "partly (no d=5 circuit level)", "S9, S12, S13"],
    ["C6 RTL safety", "native Verilator build, RTL tests, fallback equivalence", "partly (commit invariants not traced)", "S23"],
    ["C7 policy ablation", "nine modes on matched trajectories (V1 and latest)", "done", "S6, S19"],
    ["G1 no leakage", "code-level audit of daemon and Python campaign", "done (static reading)", "S24"],
    ["G2 data vs prior", "Jacobian rank 9, prior decides the alias", "done", "S3"],
    ["G3 calibration on held-out aliases", "pre-registered test", "pass, with limits", "S20"],
    ["G4 causal timing", "delay results; timebase not agreed", "partly", "S21, S22"],
    ["21 Nov fixture trace", "round 208 traced end to end", "done", "S17"],
    ["27 Nov replay bit layout audit", "V1 and V2 replay truth defects", "done", "S15"],
    ["29 Nov independent rerun", "R1-R3 reruns, F10 rerun, pre-registered statistics", "done", "S18-S22"],
], [42*mm, 72*mm, 38*mm, 24*mm])]

# ---------------- Appendix B ----------------
st += [Paragraph("Appendix B. Claim-to-evidence record", H1)]
rows = [["id", "claim", "key number", "evidence", "does not establish"]]
for cid in sorted(C, key=lambda x: int(x[1:])):
    r = C[cid]
    claim = r["claim"].replace("Sachin's rule", "my rule")
    dne = r["does_not_establish"].replace(" (C7 ablation belongs to Tirtha)", "; answered for the latest build by S19")
    rows.append([cid, claim, r["key_number"], r["evidence_level"], dne])
st += [table(rows, [9*mm, 42*mm, 50*mm, 36*mm, 38*mm])]

# ---------------- Appendix C ----------------
st += [Paragraph("Appendix C. Reproduction", H1), P(
    "Branch sachin-roadmap-closure (PR #15) holds the analysis-only daemon options, the pre-registration, raw data (data/*.jsonl.gz), job lists and scripts. Build the "
    "daemon and bridge with cmake (native RTL bridge via emulator/verilator/build.sh with AVID_REQUIRE_NATIVE_VERILATOR=1), run scripts/run_matrix.py on each job list, "
    "then scripts/analyze_roadmap.py, scripts/build_report.py (figures) and scripts/build_full_report.py (this report). Earlier work: verification package from PR #1 "
    "and the handoff archive (analysis scripts, daemon runs, F10 run, Task 25 scorecard).")]

def footer(c, d):
    c.saveState(); c.setFont("Helvetica", 7); c.setFillColor(colors.HexColor(MUTED))
    c.drawString(15*mm, 10*mm, "AVID independent validation, simulation only"); c.drawRightString(195*mm, 10*mm, f"page {d.page}"); c.restoreState()
SimpleDocTemplate(OUT, pagesize=A4, leftMargin=15*mm, rightMargin=15*mm, topMargin=14*mm, bottomMargin=16*mm,
                  title="AVID independent validation: methods, results and contributions", author="Sachin Kurup").build(st, onFirstPage=footer, onLaterPages=footer)
print("wrote", OUT)
