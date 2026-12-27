"""Every number quoted in the paper text, as LaTeX macros (paper_overleaf/numbers.tex), read from the result files.
Rule 1 of CLAUDE.md: no number is typed by hand. Re-run after any re-analysis; the text only uses these macros.
Sources: results/testbed/summary.json (Study B) and results/studyC/summary.json (Study C).
Also writes paper_overleaf/tab_datasets.tex (camera-ready: with sizes from the run metadata and the missing-value
counts of scripts/31_dataset_missing.py, which must be run first) and copies the figures the paper uses from figs/ to paper_overleaf/figs/.
paper_overleaf/ is the paper folder the user uploads to Overleaf.
usage: python scripts/21_paper_numbers.py"""
import json, os, shutil
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
PAPER = "paper_overleaf"
PAPER_FIGS = ("pipeline", "tb_primary", "sc_contrast", "sc_line", "tb_aug")  # pipeline: scripts/23_pipeline_figure.py   # signals and regret are tables (tab_signals, tab_practice)
B = json.load(open("results/testbed/summary.json"))
C = json.load(open("results/studyC/summary.json"))
M = {}


def r(v, d=2):
    return f"{v:+.{d}f}"


def ci(p, d=2):
    """estimate [lo, hi] in math mode; one more decimal when a value would round to zero (sign matters for verdicts)"""
    if any(round(p[k], d) == 0 for k in ("est", "lo", "hi")):
        d += 1
    return rf"\ensuremath{{{r(p['est'], d)}\ [{r(p['lo'], d)},\,{r(p['hi'], d)}]}}"


def pct(v):
    return f"{100 * np.expm1(v):.0f}\\,\\%"


def pc(v):
    """log ratio -> signed percent, at least one significant digit"""
    x = 100 * np.expm1(v)
    return f"{x:+.0f}" if round(x) != 0 else f"{x:+.1f}"


def pci(p):
    """log-ratio estimate -> percent change [lo, hi]"""
    return rf"\ensuremath{{{pc(p['est'])}\,\%\ [{pc(p['lo'])},\,{pc(p['hi'])}]\,\%}}"


def plain(p, d=2):
    return rf"\ensuremath{{{r(p, d)}}}"


# ---------------- Study B ----------------
M["Rope"] = f"{B['rope']:.2f}"
sen = B["strata"]["sensor"]
M["BnShifts"], M["BnDomains"] = sen["n_shifts"], sen["n_domains"]
M["BnShiftsAll"], M["BnDomainsAll"] = B["strata"]["all"]["n_shifts"], B["strata"]["all"]["n_domains"]
M["BnShiftsTab"], M["BnDomainsTab"] = B["strata"]["tabular"]["n_shifts"], B["strata"]["tabular"]["n_domains"]
n_main = sum(s["n_models"] * s["reps"] for s in B["shifts"])
n_seed = sum(run["n"] for run in B["seed_stability"]["runs"])
M["BnModels"] = f"{n_main + n_seed:,}".replace(",", "{,}")
M["BnSeedRuns"] = len(B["seed_stability"]["runs"])
for key, name in (("P1_all_models", "BPone"), ("P2_within_family", "BPtwo"), ("P2b_near_optimal", "BPtwob")):
    e = B[key]
    M[name] = ci(e["pool"]); M[name + "Verdict"] = e["verdict"]
    m = e["meta"]
    M[name + "RE"] = ci(m); M[name + "PI"] = rf"\ensuremath{{[{r(m['pi_lo'])},\,{r(m['pi_hi'])}]}}"
    M[name + "Tau"] = f"{m['tau']:.2f}"
    M[name + "Adds"] = m["verdict_counts"].get("adds information (positive)", 0)
    M[name + "Opp"] = m["verdict_counts"].get("opposite sign", 0)
M["BTabPone"] = ci(B["strata"]["tabular"]["P1_all_models"]["pool"])
M["BExclPilotPone"] = ci(B["strata"]["sensor_excl_pilot"]["P1_all_models"]["pool"])
M["BLinePearson"] = ci(B["line"]["pearson_log"])
M["BLineFracHigh"] = f"{100 * B['line']['frac_shifts_r_gt_0_8']:.0f}\\,\\%"
M["BLineFracLow"] = f"{100 * B['line']['frac_shifts_spearman_lt_0_5']:.0f}\\,\\%"
for k, name in (("disagree_ratio", "BDisagree"), ("disagree_ood", "BDisagreeOOD"), ("all9", "BAllNine"),
                ("spike", "BSpike"), ("hardover", "BHardover"), ("saturation", "BSaturation"), ("gaussian", "BGaussian"),
                ("bias", "BBias")):
    M[name] = ci(B["signals"][k]["pool"])
M["BDisagreeDRtwo"] = ci(B["signals"]["disagree_ratio"]["dr2"])
M["BVtwoDRtwo"] = ci(B["signals"]["v2_axis"]["dr2"])
M["BDisagreeWithin"] = ci(B["within"]["disagree_ratio"])
M["BTreesOnly"] = ci(B["sensitivity"]["trees_only"]["v2_axis"])
M["BBoostersOnly"] = ci(B["sensitivity"]["boosters_only"]["v2_axis"])
for t, name in (("recorded_faults", "BTypeRec"), ("temporal_drift", "BTypeTemp"), ("operating_condition", "BTypeOp"),
                ("site_population", "BTypeSite")):
    M[name] = ci(B["by_type"][t]["v2_axis"]); M[name + "N"] = B["by_type"][t]["v2_axis"]["n_shifts"]
rv = B["recorded_faults_vs_clean"]
M["BIntelDiff"] = plain(rv["rho:v2_axis"]["mean_diff"]); M["BIntelN"] = rv["rho:v2_axis"]["n_motes"]
M["BIntelDiffWithin"] = plain(rv["within:v2_axis"]["mean_diff"])
for v in ("gaussian", "mixed"):
    a = B["augmentation"][v]; V = v.capitalize()
    M[f"BAug{V}Synth"], M[f"BAug{V}Eff"], M[f"BAug{V}OOD"], M[f"BAug{V}ID"] = (pci(a["d_synthetic"]), pci(a["d_effective"]),
                                                                              pci(a["d_ood"]), pci(a["d_id"]))
g = B["regret"]
M["BRegretID"] = pct(g["id_only"]["mean"]["est"]); M["BRegretRandom"] = pct(g["random"]["mean"]["est"])
M["BRegretFault"] = pci(g["fault_q0.5"]["vs_id_only"])
M["BRegretEpsVtwo"] = pci(g["eps0.05_v2"]["vs_id_only"]); M["BRegretEpsDis"] = pci(g["eps0.05_disagree"]["vs_id_only"])
cf = B["conformal"]
M["BConfID"], M["BConfFault"], M["BConfOOD"] = (f"{cf[k]['est']:.2f}" for k in ("id", "fault", "ood"))
M["BConfRho"] = ci(cf["rho_fault_ood"])
M["BSeedVtwo"] = f"{B['seed_stability']['median']['v2_axis']:.2f}"
M["BSeedOOD"] = f"{B['seed_stability']['median']['ood_loss']:.2f}"

# ---------------- Study C ----------------
M["CnModels"] = f"{sum(p['n_models'] * p['reps'] for p in C['per_shift']):,}".replace(",", "{,}")
M["CnUnits"] = len(C["units"])
M["CHone"] = ci(C["H1"]); M["CHoneTau"] = f"{C['H1']['tau']:.2f}"; M["CHoneVerdict"] = C["H1"]["verdict"]
M["CHtwo"] = ci(C["H2"]); M["CHtwoPos"] = C["H2"]["n_positive"]
M["CHtwoVerdict"] = "supported" if C["H2"]["supported"] else "not supported"
SHORT = {"purpleair_ca_north": "CAN", "purpleair_ca_south": "CAS", "purpleair_west_other": "West",
         "purpleair_central_east": "East"}
for ds, v in C["H2"]["per_group"].items():
    M["CDelta" + SHORT[ds]] = plain(v)
for p in C["per_shift"]:
    sh = {"real_faults": "Real", "temporal_clean": "Clean", "real_faults_dry": "Dry"}[p["shift"]]
    M[f"CRho{SHORT[p['dataset']]}{sh}"] = plain(p["rho"]["v2_axis"])
    M[f"CLine{SHORT[p['dataset']]}{sh}"] = plain(p["line_r"])
s = C["secondary"]
M["CWithin"] = ci(s["P2_within"]["real"]); M["CWithinContrast"] = ci(s["P2_within"]["contrast"])
M["CWithinContrastPos"] = s["P2_within"]["contrast"]["n_positive"]
M["CBand"] = ci(s["P2b_band"]["real"]); M["CBandContrast"] = ci(s["P2b_band"]["contrast"])
for k, name in (("spike", "CSpike"), ("hardover", "CHardover"), ("stuck", "CStuck"), ("dropout", "CDropout"),
                ("bias", "CBias"), ("gaussian", "CGaussian"), ("all9", "CAllNine"), ("disagree_ratio", "CDisagree"),
                ("disagree_ood", "CDisagreeOOD")):
    M[name] = ci(s["signals_real"][k])
M["CDisagreeTau"] = f"{s['signals_real']['disagree_ratio']['tau']:.2f}"
M["CSpikeTau"] = f"{s['signals_real']['spike']['tau']:.2f}"
M["CDisagreeAllPos"] = sum(1 for p in C["per_shift"] if p["shift"] == "real_faults" and p["rho"]["disagree_ratio"] > 0)
M["CHthree"] = ci(s["H3_disagree_minus_v2_real"]); M["CHthreePos"] = s["H3_disagree_minus_v2_real"]["n_positive"]
M["CDryHone"] = ci(s["dry"]["H1"]); M["CDryHtwo"] = ci(s["dry"]["H2"])
M["CNonCAHone"] = ci(s["non_california"]["H1"])

# exploratory (Results, accuracy-on-the-line paragraph): which families fail under recorded faults, replicate 0
from collections import Counter
sys_path = os.path.join(ROOT); import sys; sys.path.insert(0, sys_path)
from trust import testbed as TB
SMOOTH = ("Linear", "Spline", "MLP")
for ds, sh in SHORT.items():
    R = [x for x in TB.load_records(f"results/studyC/{ds}__real_faults__r0")[0] if x.get("ok")]
    idl = np.array([x["id_loss"] for x in R]); ood = np.array([x["ood_loss"] for x in R]); fam = np.array([x["family"] for x in R])
    worst = np.argsort(-ood)[: len(R) // 10]; top = np.argsort(idl)[:30]
    M[f"CWorstSmooth{sh}"] = int(np.isin(fam[worst], SMOOTH).sum()); M["CWorstN"] = len(worst)
    M[f"CTopInWorst{sh}"] = len(set(top) & set(worst))

# Study C data description (frozen sensor list; row counts from the stored run metadata, replicate 0)
import csv, glob
L = list(csv.DictReader(open("data/raw/studyC/fault_sensors_grouped.csv")))
M["CnSensorsListed"], M["CnSites"], M["CnStates"] = len(L), len({r["site"] for r in L}), len({r["state"] for r in L})
src = tgt = 0; tg = {}
for mp in glob.glob("results/studyC/*__r0.meta.json"):
    mt = json.load(open(mp)); sh = mt["cfg"]["shift"]
    if sh == "real_faults":
        src += mt["source"]["n"]
    tg[sh] = tg.get(sh, 0) + mt["target"]["n"]
fmt = lambda n: f"{n:,}".replace(",", "{,}")
M["CnSourceRows"], M["CnRealRows"], M["CnCleanRows"] = fmt(src), fmt(tg["real_faults"]), fmt(tg["temporal_clean"])
M["CnRows"] = fmt(src + tg["real_faults"] + tg["temporal_clean"])

# exploratory Study C analyses (scripts/22_studyC_explore.py)
X = json.load(open("results/studyC_explore/explore.json"))
KNAME = {"hardover": "hard-over", "spike": "spikes"}
M["XChosen"] = " and ".join(KNAME.get(k, k) for k in X["chosen_kinds"])
e2 = X["E2_transfer"]
M["XTransferRho"] = plain(e2["spearman_over_kinds"]); M["XTransferP"] = f"{e2['p_value']:.2f}"
M["XIntelTwoRho"] = ci(e2["intel2_rho_real"])
M["XSameTopTwo"] = "yes" if set(e2["intel_top2"]) == set(e2["purpleair_top2"]) else "no"
sel = X["E1_selection"]
for sh, tag in (("real_faults", "Real"), ("temporal_clean", "Clean")):
    s = sel[sh]
    M[f"XRegretID{tag}"] = pct(s["id_only"]["mean"]["est"])
    for rule, rn in (("eps0.1_all9", "EpsAll"), ("eps0.05_v2", "EpsVtwo"), ("eps0.05_disagree", "EpsDis"),
                     ("eps0.05_intel2", "EpsIntel"), ("fault_q0.5", "FaultQ")):
        v = s[rule]["vs_id_only"]
        M[f"X{rn}{tag}"] = pci(v); M[f"X{rn}{tag}Better"] = v["n_negative"]
for rule, rn in (("id_only", "ID"), ("eps0.1_all9", "EpsAll")):
    v = np.exp(list(sel["real_faults"][rule]["per_group"].values()))       # OOD loss of the pick / best, per group
    M[f"XRatio{rn}Min"], M[f"XRatio{rn}Max"] = f"{v.min():.0f}", f"{v.max():.0f}"
rr = [r for r in sel["real_faults"] if r not in ("random", "id_only")]
M["XRulesN"] = len(rr)
M["XRulesBetterMost"] = sum(sel["real_faults"][r]["vs_id_only"]["n_negative"] >= 3 for r in rr)
M["XRulesCIExcl"] = sum(sel["real_faults"][r]["vs_id_only"]["hi"] < 0 for r in rr)
cv = X["E3_conformal"]
M["XCovRealID"], M["XCovRealFault"] = f"{cv['real_faults']['id']['est']:.2f}", f"{cv['real_faults']['fault']['est']:.2f}"
M["XCovReal"] = rf"\ensuremath{{{cv['real_faults']['ood']['est']:.2f}\ [{cv['real_faults']['ood']['lo']:.2f},\,{cv['real_faults']['ood']['hi']:.2f}]}}"
M["XCovClean"] = f"{cv['temporal_clean']['ood']['est']:.2f}"

M["BnDatasets"] = len({s["dataset"] for s in B["shifts"]})
M["BnModelsMain"] = f"{n_main:,}".replace(",", "{,}"); M["BnModelsSeed"] = f"{n_seed:,}".replace(",", "{,}")
M["CnShiftsPerGroup"] = len({p["shift"] for p in C["per_shift"]})

# unregistered sensitivity analyses after an internal review (scripts/25_sensitivity_review.py)
SV = json.load(open("results/sensitivity_review/sens.json"))
for key, name in (("S1_P1_random_effects", "SOneRE"), ("S1_P1_none_bootstrap", "SOneNone"),
                  ("S1_P1_none_random_effects", "SOneNoneRE"), ("S2_H1_none", "STwoNone"),
                  ("S2_H1_none_within", "STwoNoneWithin")):
    M[name] = ci(SV[key]); M[name + "Verdict"] = SV[key].get("verdict", "").replace(" (positive)", "")
# unregistered sensitivity to the control of ID loss and the form of the signal (scripts/26_review_sensitivity.py)
RV = json.load(open("results/sensitivity_review2/sens2.json"))
alt = lambda est, var: [k for k in RV["study1"] if k.startswith(est + "|") and k.endswith("|" + var) and k != f"{est}|linear|d|{var}"]
adds = lambda p: p["lo"] > B["rope"]
s1p1 = [RV["study1"][k]["bootstrap"] for k in alt("P1", "all")]
s2p1 = [RV["study2"][k] for k in alt("P1", "all")]
s2p2 = [RV["study2"][k] for k in RV["study2"] if k.startswith("P2|")]
M["RvN"] = len(s1p1)
M["RvOneMin"], M["RvOneMax"] = r(min(p["est"] for p in s1p1)), r(max(p["est"] for p in s1p1))
M["RvOneAdds"] = sum(adds(p) for p in s1p1)
M["RvTwoMin"], M["RvTwoMax"] = r(min(p["est"] for p in s2p1)), r(max(p["est"] for p in s2p1))
M["RvTwoAdds"] = sum(adds(p) for p in s2p1)
M["RvTwoWN"] = len(s2p2); M["RvTwoWAdds"] = sum(adds(p) for p in s2p2)
M["RvTwoWMin"], M["RvTwoWMax"] = r(min(p["est"] for p in s2p2)), r(max(p["est"] for p in s2p2))
M["RvHK"] = ci(RV["study2_H1_hartung_knapp"])
M["SOneRETau"] = f"{SV['S1_P1_random_effects']['tau']:.2f}"
M["STwoNoneWithinTau"] = f"{SV['S2_H1_none_within']['tau']:.2f}"
M["STwoNoneHtwo"] = ci(SV["S2_H2_none"])
M["SOneDisDiff"] = ci(SV["S1_disagree_minus_axis_z"])
rep = [v for vs in SV["S2_rho_per_replicate"].values() for v in vs]
M["STwoRepMin"], M["STwoRepMax"] = plain(min(rep)), plain(max(rep))
M["STwoNoneNeg"] = sum(v < 0 for v in SV["S2_H1_none_per_group"].values())
M["STwoAugLowerD"] = sum(a["median_d"] < 0 for a in SV["S2_aug_paired"].values())
M["STwoAugLowerOOD"] = sum(a["median_log_ood"] < 0 for a in SV["S2_aug_paired"].values())

# camera-ready analyses requested by the TAIMMA 2027 reviewers (scripts/30_camera_ready_checks.py), unregistered
CR = json.load(open("results/camera_ready/checks.json"))
for key, name in (("P1|unseen5|all", "CrUnseenOne"), ("P2|unseen5|all", "CrUnseenOneWithin"),
                  ("P1|unseen5|none", "CrUnseenOneNone")):
    M[name] = ci(CR["study1"][key]["bootstrap"])
for key, name in (("P1|unseen5|all", "CrUnseenTwo"), ("P2|unseen5|all", "CrUnseenTwoWithin"),
                  ("P1|unseen5|none", "CrUnseenTwoNone"), ("P2|unseen5|none", "CrUnseenTwoNoneWithin")):
    M[name] = ci(CR["study2"][key])
M["CrUnseenTwoNoneNeg"] = sum(v < 0 for v in CR["study2"]["P1|unseen5|none"]["per_group"].values())
pfmt = lambda p: r"\ensuremath{<}0.001" if p < 0.001 else f"{p:.3f}"
m4 = CR["multiplicity_table4"]
M["CrHolmM"], M["CrBootReps"] = m4["m"], f"{CR['n_boot_p']:,}".replace(",", "{,}")
M["CrHolmSpikeTwo"], M["CrHolmHardTwo"] = pfmt(m4["study2"]["spike"]["p_holm"]), pfmt(m4["study2"]["hardover"]["p_holm"])
M["CrHolmSurvOne"] = sum(a["survives"] for a in m4["study1"].values())
M["CrHolmSurvTwo"] = sum(a["survives"] for a in m4["study2"].values())
assert {k for k, a in m4["study1"].items() if a["survives"]} == {k for k, a in m4["study2"].items() if a["survives"]} \
    == {"disagree_ratio", "disagree_ood"}, "text says: only the two disagreement signals survive Holm"
mty = CR["multiplicity_types"]["rows"]
M["CrHolmTypeN"], M["CrHolmTypeRec"] = CR["multiplicity_types"]["m"], pfmt(mty["recorded_faults"]["p_holm"])
assert [t for t, a in mty.items() if a["survives"]] == ["recorded_faults"]
m3 = CR["multiplicity_table3"]["rows"]
M["CrHolmTabThreeN"] = CR["multiplicity_table3"]["m"]
M["CrHolmWithinNone"] = pfmt(m3["S2_H1_none_within"]["p_holm"])
assert sorted(k for k, a in m3.items() if a["survives"]) == ["S2_H1_none_within"]
ind = CR["independence"]
M["CrNaiveOne"], M["CrNaiveTwo"] = ci(ind["study1"]["naive"]), ci(ind["study2"]["naive"])
M["CrNaiveNOne"] = f"{ind['study1']['naive']['n_models']:,}".replace(",", "{,}")
M["CrNaiveNTwo"] = f"{ind['study2']['naive']['n_models']:,}".replace(",", "{,}")
wid = lambda p: p["hi"] - p["lo"]
M["CrWidthOne"] = f"{wid(ind['study1']['registered']) / wid(ind['study1']['naive']):.0f}"
M["CrWidthTwo"] = f"{wid(ind['study2']['registered']) / wid(ind['study2']['naive']):.0f}"
M["CrSeZ"] = f"{ind['model_level_se_z_one_replicate']:.3f}"
M["CrRepSdOne"], M["CrRepSdTwo"] = f"{ind['replicate_sd_z']['study1_median']:.3f}", f"{ind['replicate_sd_z']['study2_median']:.3f}"
M["CrDomPos"], M["CrDomTotal"] = ind["domains_positive_P1"], ind["domains_total"]

# Table: Study 1 datasets (from the shifts in the summary; citation keys in paper_overleaf/refs.bib)
CITE = {"airquality": "devito2008airquality", "beijing_pm25": "zhang2017beijing", "appliances_energy": "candanedo2017appliances",
        "cmapss": "saxena2008cmapss", "gas_drift": "vergara2012gasdrift", "gas_turbine_nox": "kaya2019gasturbine",
        "household_power": "hebrail2012household", "hydraulic_valve": "helwig2015hydraulic", "intel_lab": "bodik2004intel",
        "steel_energy": "sathishkumar2021steel", "tetouan_power": "salam2018tetouan", "uav_power_v1": "rodrigues2021uav",
        "uci_har_stairs": "anguita2013har", "acs_income": "ding2021folktables", "bike_sharing": "fanaee2014bike",
        "credit_fraud": "dalpozzolo2015fraud", "diabetes_readmission": "strack2014diabetes", "elec2": "harries1999elec2",
        "telco_churn": "ibm_telco"}
TYPE = {"temporal_drift": "time", "site_population": "site / population", "operating_condition": "operating condition",
        "recorded_faults": "recorded faults"}
rows = {}
for sh_ in B["shifts"]:
    ds = "cmapss" if sh_["dataset"].startswith("cmapss") else ("intel_lab" if sh_["dataset"].startswith("intel_lab") else sh_["dataset"])
    row_ = rows.setdefault(ds, dict(stratum=sh_["stratum"], domain=sh_["domain"], types=Counter()))
    row_["types"][TYPE[sh_["type"]]] += 1
n_cmapss = len({x["dataset"] for x in B["shifts"] if x["dataset"].startswith("cmapss")})
n_intel = len({x["dataset"] for x in B["shifts"] if x["dataset"].startswith("intel_lab")})


def table(label, title, spec, head, body, note, wide=False):
    """house style: short title above the table, a note in small type below it; wide = spans both IEEE columns"""
    env = "table*" if wide else "table"
    return "\n".join(["% generated by scripts/21_paper_numbers.py -- do not edit", rf"\begin{{{env}}}[t]", r"\centering\footnotesize",
                      rf"\caption{{{title}}}", rf"\label{{{label}}}", r"\setlength{\tabcolsep}{4pt}",
                      rf"\begin{{tabular}}{{{spec}}}", r"\toprule",
                      head + r" \\", r"\midrule"] + body + [r"\bottomrule", r"\end{tabular}", r"\tablenote{" + note + "}",
                                                             rf"\end{{{env}}}"]) + "\n"


SHORT_TYPE = {"time": "T", "site / population": "S", "operating condition": "O", "recorded faults": "F"}
# Camera-ready (reviewer 4): dataset characteristics. Sizes come from the stored run metadata (*.meta.json, first
# replicate); missing values were counted after loading by scripts/31_dataset_missing.py (all zero). The target
# variable and the loader's rule for missing values are design facts of trust/datasets.py, typed here.
TARGET = {"airquality": "CO (mg\\,m$^{-3}$)", "appliances_energy": "log energy use (Wh)",
          "beijing_pm25": "PM$_{2.5}$ ($\\mu$g\\,m$^{-3}$)", "cmapss": "useful life left (cycles)",
          "gas_drift": "acetone or other gas", "gas_turbine_nox": "NO$_x$ (mg\\,m$^{-3}$)",
          "household_power": "active power (kW)", "hydraulic_valve": "valve condition (\\%)",
          "intel_lab": "temperature ($^\\circ$C)", "steel_energy": "energy use (kWh)",
          "tetouan_power": "zone power (kW)", "uav_power_v1": "electric power (W)",
          "uci_har_stairs": "stair walking", "acs_income": "income $>$ 50k USD",
          "bike_sharing": "rentals per hour", "credit_fraud": "fraud",
          "diabetes_readmission": "30-day readmission", "elec2": "price increase",
          "telco_churn": "churn", "purpleair": "PM$_{2.5}$ ($\\mu$g\\,m$^{-3}$)"}
MISSING = {"airquality": "drop", "beijing_pm25": "drop", "household_power": "drop", "intel_lab": "drop",
           "telco_churn": "drop", "purpleair": "drop", "diabetes_readmission": "cat."}
MISS_JSON = json.load(open("results/camera_ready/datasets_missing.json"))
assert all(v["missing_X"] == 0 and v["missing_y"] == 0 for v in MISS_JSON.values()), "a dataset has missing values"
CITE["purpleair"] = "barkjohn2021purpleair"


def display_key(name):
    for pre in ("cmapss", "intel_lab", "purpleair"):
        if name.startswith(pre):
            return pre
    return name


sizes = {}
for study in ("testbed", "studyC"):
    for mp_ in sorted(__import__("glob").glob(f"results/{study}/*__r0.meta.json")):
        m_ = json.load(open(mp_)); key_ = display_key(m_["cfg"]["dataset"])
        sizes.setdefault(key_, []).append(m_)


def span(vals, k=True):
    """range over the shifts; rows in thousands"""
    lo, hi = min(vals), max(vals)
    f = (lambda v: f"{v / 1000:.1f}") if k else str
    return f(lo) if f(lo) == f(hi) else f"{f(lo)}--{f(hi)}"


rows["purpleair"] = dict(stratum="studyC", domain="purpleair", types=Counter({"time": 1, "recorded faults": 2}))
body = []
for ds in sorted(rows, key=lambda k: ({"sensor": 0, "tabular": 1, "studyC": 2}[rows[k]["stratum"]], k)):
    row_ = rows[ds]; ty = ", ".join(f"{n} {SHORT_TYPE[t]}" for t, n in sorted(row_["types"].items()))
    if ds == "purpleair":
        ty = r"4$\times$(" + ty + ")"
    shown = {"uav_power_v1": "uav_power"}.get(ds, ds).replace("_", " ")    # names as in Fig. 2
    mark = {"sensor": "", "tabular": r"$^\ast$", "studyC": r"$^\dagger$"}[row_["stratum"]]
    ms = sizes[ds]
    task = ms[0]["task"]; assert all(m_["task"] == task for m_ in ms)
    src, tgt = span([m_["source"]["n"] for m_ in ms]), span([m_["target"]["n"] for m_ in ms])
    d_, c_ = [m_["sizes"]["d"] for m_ in ms], [m_["sizes"]["n_cont"] for m_ in ms]
    inp = f"{span(d_, False)} ({'all' if d_ == c_ else span(c_, False)})"
    body.append(rf"{shown}{mark}~\cite{{{CITE[ds]}}} & {task} & {src} & {tgt} & "
                rf"{inp} & {TARGET[ds]} & {MISSING.get(ds, '--')} & {ty} \\")
os.makedirs(f"{PAPER}/figs", exist_ok=True)
open(f"{PAPER}/tab_datasets.tex", "w", encoding="utf-8").write(table(
    "tab:datasets", r"Characteristics of the datasets and their shifts", "llllllll",
    r"dataset & task & source & target & inputs & predicted variable & missing & shifts", body,
    r"Source, target: thousands of rows per shift, range over shifts. The source is split 60:20:20 into training, "
    r"calibration and ID test sets; at most 20{,}000 rows are used for training, 5{,}000 each for calibration and ID testing, and 20{,}000 of the target. "
    r"Inputs: number of inputs, in brackets those that receive synthetic faults. "
    r"Missing: drop, incomplete rows are removed; cat., a missing answer is its own category; --, none. "
    r"Shifts: number by type, T time, S site or population, O operating condition, F recorded faults. "
    r"$^\ast$Tabular stratum and $^\dagger$\StudyTwo{}; all others form the confirmatory sensor stratum of \StudyOne{}. "
    r"The C-MAPSS subsets, the Intel-lab motes and the two air-quality datasets each form one pooling domain; "
    rf"counting the {n_cmapss} C-MAPSS subsets and {n_intel} motes separately gives the {M['BnDatasets']} datasets of \StudyOne{{}}. "
    r"Useful life is capped at 125 cycles."))

# ---------------- result tables (same sources as the macros) ----------------
# Tables use one fixed format: correlations, intervals and coverage with two decimals, percentages as whole numbers.
S2 = C["secondary"]


def tci(p):
    return rf"\ensuremath{{{r(p['est'])}\ [{r(p['lo'])},\,{r(p['hi'])}]}}"


def tpc(v):
    return f"{100 * np.expm1(v):+.0f}"


def tpci(p):
    return rf"\ensuremath{{{tpc(p['est'])}\ [{tpc(p['lo'])},\,{tpc(p['hi'])}]}}"
def verdict(p, rope=B["rope"]):
    """the registered decision rule (PREREG_TESTBED section 6), for rows that have no stored verdict"""
    if p["lo"] > rope:
        return "adds information"
    if p["hi"] < -rope:
        return "opposite sign"
    return "practically none" if p["lo"] >= -rope and p["hi"] <= rope else "inconclusive"


def pi(m):
    return rf"\ensuremath{{[{r(m['pi_lo'])},\,{r(m['pi_hi'])}]}}"


def bold_if(p, cell):
    return rf"\textbf{{\boldmath {cell}}}" if p["lo"] > B["rope"] else cell      # \boldmath: the cell is math


def group(title, ncol):
    return rf"\multicolumn{{{ncol}}}{{l}}{{\emph{{{title}}}}} \\"


short_v = lambda v: v.replace(" (positive)", "")
rows3 = [group(rf"\StudyOne{{}}, {M['BnShifts']} sensor shifts, cluster bootstrap over {M['BnDomains']} domains", 4)]
for name, key in (("P1, all models (primary)", "P1_all_models"), ("P2, within families (primary)", "P2_within_family"),
                  ("P2b, near-optimal band (companion)", "P2b_near_optimal")):
    e = B[key]
    rows3.append(rf"\quad {name} & {tci(e['pool'])} & {pi(e['meta'])} & {e['verdict']} \\")
rows3.append(rf"\quad P1, random-effects interval & {tci(SV['S1_P1_random_effects'])} & {pi(SV['S1_P1_random_effects'])} & "
             rf"{verdict(SV['S1_P1_random_effects'])} \\")                       # registered: amendment A, item 3
for name, p in (("P1 without the pilot datasets", B["strata"]["sensor_excl_pilot"]["P1_all_models"]["pool"]),
                ("P1, models without augmentation", SV["S1_P1_none_bootstrap"]),      # registered as S8
                ("P1 among tree ensembles only", B["sensitivity"]["trees_only"]["v2_axis"]),
                (rf"P1 on the {M['BnShiftsTab']} tabular shifts", B["strata"]["tabular"]["P1_all_models"]["pool"])):
    rows3.append(rf"\quad {name} & {tci(p)} & -- & {verdict(p)} \\")
rows3 += [r"\addlinespace", group(rf"\StudyTwo{{}}, recorded faults, random effects over {M['CnUnits']} groups", 4)]
rows3.append(rf"\quad H1, all models (primary) & {tci(C['H1'])} & {pi(C['H1'])} & {short_v(C['H1']['verdict'])} \\")
rows3.append(r"\quad H2, recorded minus clean shift (primary) & " + tci(C["H2"]) + " & -- & " + M["CHtwoVerdict"] + r" \\")
for name, p in (("H1 within families", S2["P2_within"]["real"]), ("H1 on days below 80\\,\\% humidity", S2["dry"]["H1"])):
    rows3.append(rf"\quad {name} & {tci(p)} & {pi(p)} & {verdict(p)} \\")
rows3 += [r"\addlinespace", group(r"exploratory, not registered: added after the registered analyses", 4)]
for name, p, has_pi in ((r"\StudyTwo{} H1, models without augmentation", SV["S2_H1_none"], True),
                        (r"\quad the same within families", SV["S2_H1_none_within"], True)):
    rows3.append(rf"\quad {name} & {tci(p)} & {pi(p) if has_pi else '--'} & {verdict(p)} \\")
rows3.append(r"\quad \StudyTwo{} H2, models without augmentation & " + tci(SV["S2_H2_none"]) + " & -- & "
             + ("supported" if SV["S2_H2_none"]["supported"] else "not supported") + r" \\")
T3 = table("tab:confirm", "Confirmatory estimands and robustness checks", "llll",
           r"estimand & estimate [95\,\% interval] & prediction interval & verdict", rows3,
           r"Signal: the registered axis. H2 is a difference in Fisher-$z$ units, supported when its lower bound exceeds zero. "
           r"Prediction intervals refer to a new domain or group. Verdicts use unrounded bounds. "
           rf"\StudyOne{{}} uses the registered "
           r"cluster bootstrap and \StudyTwo{} the registered random-effects $t$ interval, since four groups are too few "
           r"to bootstrap. Rows of the first two blocks that are not marked as primary or companion are secondary analyses.", wide=True)

SIGNALS = [("v2_axis", "registered robustness axis"), ("all9", "mean of all nine kinds"), ("gaussian", "jitter"),
           ("bias", "calibration bias"), ("dropout", "dropout"), ("spike", "spikes"), ("stuck", "stuck reading"),
           ("saturation", "saturation"), ("quantize", "quantisation"), ("gain", "gain error"), ("hardover", "hard-over"),
           ("disagree_ratio", "disagreement ratio, label-free"), ("disagree_ood", "disagreement on target, label-free")]
intel = [x for x in B["shifts"] if x["dataset"].startswith("intel_lab") and x["shift"] == "real_faults"]
pa_point = X["E2_transfer"]["purpleair_rho_real"]
# camera-ready: held-out kinds row, Study 2 intervals for every kind, Holm marks (scripts/30_camera_ready_checks.py)
SIGNALS.insert(2, ("unseen5", "mean of the five unseen kinds"))
HELDOUT = set(CR["unseen_kinds"])
rows4 = []
for k, name in SIGNALS:
    if k == "unseen5":
        b = CR["study1"]["P1|unseen5|all"]["bootstrap"]
        i = plain(CR["study1_intel_real_faults_mean"]["P1|unseen5|all"])
    else:
        b = B["signals"][k]["pool"]
        i = plain(float(np.tanh(np.mean([np.arctanh(x["rho"][k]) for x in intel]))))
    s2 = S2["signals_real"][k] if k in S2["signals_real"] else CR["study2"][f"P1|{k}|all"]
    if k in pa_point:                                 # the earlier point estimate is the same number
        assert abs(pa_point[k] - s2["est"]) < 1e-9, (k, pa_point[k], s2["est"])
    hm = lambda col: (r"$^\ddagger$" if k in CR["multiplicity_table4"][col] and CR["multiplicity_table4"][col][k]["survives"] else "")
    c = bold_if(s2, tci(s2)) + hm("study2")
    if k == "disagree_ratio":
        rows4.append(r"\addlinespace")
    label = name + (r"$^\circ$" if k in HELDOUT else "")
    rows4.append(rf"{label} & {bold_if(b, tci(b))}{hm('study1')} & {i} & {c} \\")
T4 = table("tab:signals", "Information carried by each audit signal", "lccc",
           r"signal & \StudyOne{}, all shifts & \StudyOne{}, Intel faults & \StudyTwo{}, recorded faults", rows4,
           rf"\StudyOne{{}}: {M['BnShifts']} sensor shifts, cluster bootstrap. Intel faults: mean over the "
           rf"{M['BIntelN']} recorded-fault shifts of \StudyOne{{}}, exploratory. \StudyTwo{{}}: random effects over "
           r"four groups with a $t$ interval; only its first row is confirmatory. Bold: lower bound above the region of "
           r"practical equivalence, judged on unrounded bounds. All rows except the registered axis are exploratory. "
           rf"$^\ddagger$Still above the region after Holm correction over the {CR['multiplicity_table4']['m']} "
           r"exploratory rows of the column. $^\circ$Fault kinds that no model was trained with.", wide=True)


def cov(p):
    return rf"\ensuremath{{{p['est']:.2f}\ [{p['lo']:.2f},\,{p['hi']:.2f}]}}"


SR, SC_ = sel["real_faults"], sel["temporal_clean"]
tp = lambda v: f"{100 * np.expm1(v):.0f}"
rows5 = [group(r"excess OOD loss of the model with the lowest ID loss over the best model, \%", 4),
         rf"\quad geometric mean & {tp(g['id_only']['mean']['est'])} & {tp(SR['id_only']['mean']['est'])} & "
         rf"{tp(SC_['id_only']['mean']['est'])} \\", r"\addlinespace",
         group(r"change in that excess when selecting by an audit signal, \%", 4)]
for rule, name in (("eps0.05_v2", r"registered axis, $\varepsilon = 5\,\%$"),
                   ("eps0.1_all9", r"all nine kinds, $\varepsilon = 10\,\%$"),
                   ("eps0.05_disagree", r"disagreement, $\varepsilon = 5\,\%$"),
                   ("fault_q0.5", "mean of ID and fault loss")):
    rows5.append(rf"\quad {name} & {tpci(g[rule]['vs_id_only'])} & {tpci(SR[rule]['vs_id_only'])} & "
                 rf"{tpci(SC_[rule]['vs_id_only'])} \\")
rows5 += [r"\addlinespace", group(r"coverage of split-conformal intervals with 90\,\% nominal coverage", 4)]
for k, name in (("id", "in distribution"), ("fault", "under synthetic faults"), ("ood", "on the target")):
    rows5.append(rf"\quad {name} & {cov(cf[k])} & {cov(cv['real_faults'][k])} & {cov(cv['temporal_clean'][k])} \\")
T5 = table("tab:practice", "Model selection and conformal coverage", "lccc",
           r" & \StudyOne{}, natural shifts & \StudyTwo{}, recorded faults & \StudyTwo{}, clean shift", rows5,
           r"\StudyOne{}: all sensor shifts, cluster bootstrap. \StudyTwo{}: mean over four groups with a $t$ interval, "
           r"exploratory. An $\varepsilon$-rule picks the best signal among models whose ID loss is within $\varepsilon$ "
           r"of the lowest; the last rule picks the lowest mean of ID loss and loss under synthetic faults. Negative "
           r"changes favour the audit-based choice over the choice by ID loss alone.", wide=True)
for fn, t in (("tab_confirm", T3), ("tab_signals", T4), ("tab_practice", T5)):
    open(f"{PAPER}/{fn}.tex", "w", encoding="utf-8").write(t)

with open(f"{PAPER}/numbers.tex", "w", encoding="utf-8") as f:
    f.write("% generated by scripts/21_paper_numbers.py from results/testbed/summary.json and results/studyC/summary.json\n"
            "% do not edit by hand\n")
    for k, v in M.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
for name in PAPER_FIGS:                       # figures are drawn into figs/ by 17_ / 20_; the paper folder gets copies
    shutil.copy2(f"figs/{name}.pdf", f"{PAPER}/figs/{name}.pdf")
print(f"{PAPER}/numbers.tex: {len(M)} macros; {len(PAPER_FIGS)} figures copied")
