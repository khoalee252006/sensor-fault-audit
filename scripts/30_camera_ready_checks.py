"""Unregistered analyses requested by the TAIMMA 2027 reviewers for the camera-ready version (2026-12-27).
Reported in the paper as added after review; nothing registered is changed.

R4.6       Held-out fault kinds. A third of the testbed is trained with 'mixed' augmentation (jitter, bias, dropout
           and spikes at mid severity) and a third with 'gaussian' augmentation (jitter, sigma 0.10 = jitter at mid
           severity). Gain, stuck, saturation, quantisation and hard-over are used by no training variant. Signal
           u = mean log degradation under these five kinds at mid severity; P1 (all models) and P2 (within
           families) for all variants and for the models without augmentation, in both studies. Study 2 also gets
           intervals for the three kinds that Table 4 showed only as point estimates.
R2.2/R4.8  Multiplicity. One-sided p-values for H0: rho <= ROPE (the registered decision threshold) for every
           exploratory signal of Table 4, Holm-adjusted within each column (Study 1: two-level cluster bootstrap
           with the resampling of the frozen cluster_pool, 20,000 draws; Study 2: DerSimonian-Laird random effects
           with the registered t(k-1) reference). The same for the unregistered block of Table 3.
R1.2/R4.5  Computational scale versus statistical independence: the interval a naive analysis would report if
           every model were an independent observation, against the registered intervals over domains / groups;
           spread of the per-shift estimate over the three replicate splits against its model-level standard error.

Uses only stored model records and summaries and the frozen functions of scripts/16_testbed_analyze.py.
Writes results/camera_ready/checks.json and checks.txt (new path).
usage: python scripts/30_camera_ready_checks.py [--from-json]   (--from-json: reprint the stored result)"""
import glob, importlib.util, json, os, sys
import numpy as np
from scipy import stats as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
spec = importlib.util.spec_from_file_location("tb_analyze", "scripts/16_testbed_analyze.py")
A = importlib.util.module_from_spec(spec); spec.loader.exec_module(A)      # frozen Study 1 statistics
from trust.corruptions import KINDS, KINDS_TESTBED

OUT = "results/camera_ready"
UNSEEN = tuple(k for k in KINDS_TESTBED if k not in KINDS)
assert set(UNSEEN) == {"gain", "stuck", "saturation", "quantize", "hardover"}, UNSEEN
SIGS = KINDS_TESTBED + ("v2_axis", "all9", "unseen5")
N_BOOT_P = 20000
EXPLORATORY = ("all9", "unseen5") + KINDS_TESTBED + ("disagree_ratio", "disagree_ood")   # rows of Table 4 except the axis


# ------------------------------------------------------------------ per-shift estimates from the stored records
def rep_estimates(base):
    meta = json.load(open(base + ".meta.json"))
    recs = [json.loads(l) for l in open(base + ".jsonl")]
    x, y, d, mm, _ = A.shift_tables(recs, None, meta["task"])
    d["unseen5"] = np.mean([d[k] for k in UNSEEN], axis=0)
    none = mm["variant"] == "none"
    out = {}
    for k in SIGS:
        out[f"P1|{k}|all"] = A.partial_spearman(d[k], y, x)
        out[f"P1|{k}|none"] = A.partial_spearman(d[k][none], y[none], x[none])
        out[f"P2|{k}|all"] = A.within_family(d[k], y, x, mm["family"])
        out[f"P2|{k}|none"] = A.within_family(d[k][none], y[none], x[none], mm["family"][none])
    return out, int(len(x)), int(none.sum())


def zmean(v):
    v = np.asarray(v, float)
    return float(np.tanh(np.nanmean(A.fz(v)))) if np.isfinite(v).any() else np.nan


def collect(study, keep):
    """{(dataset, shift): dict(est=<merged over replicates>, reps=[per-replicate dicts], n=..., n_none=...)}"""
    rows = {}
    for mp in sorted(glob.glob(f"results/{study}/*.meta.json")):
        base = mp[:-len(".meta.json")]
        ds, sh, rep = os.path.basename(base).split("__")
        if "_s" in rep or not keep(ds, sh):
            continue
        est, n, n_none = rep_estimates(base)
        r = rows.setdefault((ds, sh), dict(reps=[], n=[], n_none=[]))
        r["reps"].append(est); r["n"].append(n); r["n_none"].append(n_none)
        print("  ", os.path.basename(base), flush=True)
    for r in rows.values():
        r["est"] = {k: zmean([e[k] for e in r["reps"]]) for k in r["reps"][0]}
    return rows


# ------------------------------------------------------------------ inference
def boot_draws(values, clusters, n_boot, seed=0):
    """Same resampling as the frozen cluster_pool (domains, then shifts within a domain), Fisher z, all draws."""
    v = np.asarray(values, float); c = np.asarray(clusters); ok = np.isfinite(v); v, c = v[ok], c[ok]
    t = A.fz(v)
    groups = [t[c == g] for g in np.unique(c)]
    r = np.random.RandomState(seed); bs = []
    for _ in range(n_boot):
        pick = [groups[i] for i in r.randint(0, len(groups), len(groups))]
        bs.append(np.mean([g[r.randint(0, len(g), len(g))].mean() for g in pick]))
    return np.array(bs)


def boot_p(values, clusters, null=A.ROPE):
    """one-sided bootstrap p-value for H0: rho <= null (percentile duality: lower 2.5 % bound > null <=> p < 0.025)"""
    bs = boot_draws(values, clusters, N_BOOT_P)
    return float((1 + np.sum(bs <= A.fz(null))) / (len(bs) + 1))


def t_p(ci, k, null_z):
    """one-sided p-value for H0: mu <= null from a symmetric t(k-1) interval in Fisher z (random effects / t mean)"""
    q = st.t.ppf(0.975, k - 1)
    lo, hi = ci["lo"], ci["hi"]
    if ci.get("fisher", True):
        lo, hi = A.fz(lo), A.fz(hi)
    mu, se = (lo + hi) / 2, (hi - lo) / (2 * q)
    return float(1 - st.t.cdf((mu - null_z) / se, k - 1))


def holm(pvals):
    """Holm step-down adjusted p-values, same order as the input"""
    keys = list(pvals); p = np.array([pvals[k] for k in keys]); m = len(p)
    order = np.argsort(p); adj = np.empty(m); run = 0.0
    for i, j in enumerate(order):
        run = max(run, (m - i) * p[j]); adj[j] = min(1.0, run)
    return {k: float(a) for k, a in zip(keys, adj)}


def re_pool(vals, n, units):
    re = {a: b for a, b in A.random_effects(vals, [n] * len(vals), units).items() if a != "per_domain"}
    re["verdict"] = A.verdict(re)
    return re


# ------------------------------------------------------------------ main computation
def compute():
    B = json.load(open("results/testbed/summary.json"))
    C = json.load(open("results/studyC/summary.json"))
    SV = json.load(open("results/sensitivity_review/sens.json"))
    out = dict(note="UNREGISTERED analyses requested by the TAIMMA 2027 reviewers; see the script docstring",
               unseen_kinds=list(UNSEEN), rope=A.ROPE, n_boot_p=N_BOOT_P)

    # ---------- Study 1: 60 sensor shifts ----------
    S1 = collect("testbed", lambda ds, sh: A.stratum_of(ds) == "sensor")
    keys1 = sorted(S1)
    dom = [A.domain_of(ds) for ds, _ in keys1]
    sens = {(s["dataset"], s["shift"]): s for s in B["shifts"] if s["stratum"] == "sensor"}
    assert set(sens) == set(S1), "stored summary and records disagree on the sensor shifts"
    # sanity: recomputed per-shift estimates equal the stored ones (registered axis and every kind, all models)
    dev = max(abs(S1[k]["est"][f"P1|{s}|all"] - sens[k]["rho"][s]) for k in keys1 for s in KINDS_TESTBED + ("v2_axis", "all9"))
    out["study1_check_max_abs_dev"] = float(dev)
    assert dev < 1e-9, dev
    s1 = {}
    for key in S1[keys1[0]]["est"]:
        vals = [S1[k]["est"][key] for k in keys1]
        n = 600 if key.endswith("all") else 200
        boot = A.cluster_pool(vals, dom, transform=A.fz, back=np.tanh)
        s1[key] = dict(bootstrap=dict(**boot, verdict=A.verdict(boot)), random_effects=re_pool(vals, n, dom))
    out["study1"] = s1
    intel = [k for k in keys1 if k[0].startswith("intel_lab") and k[1] == "real_faults"]
    out["study1_intel_real_faults_mean"] = {key: zmean([S1[k]["est"][key] for k in intel]) for key in S1[intel[0]]["est"]}
    out["study1_intel_n"] = len(intel)
    # sanity: the resampling of boot_draws reproduces the frozen cluster_pool interval exactly
    v = [sens[k]["rho"]["v2_axis"] for k in keys1]
    bs = np.tanh(np.percentile(boot_draws(v, dom, 2000), [2.5, 97.5]))
    p1 = B["P1_all_models"]["pool"]
    out["study1_boot_reproduces_P1"] = bool(abs(bs[0] - p1["lo"]) < 1e-12 and abs(bs[1] - p1["hi"]) < 1e-12)
    assert out["study1_boot_reproduces_P1"], (bs, p1)

    # ---------- Study 2: recorded-fault shift, 4 groups ----------
    S2 = collect("studyC", lambda ds, sh: sh == "real_faults")
    groups = sorted(g for g, _ in S2)
    cps = {p["dataset"]: p for p in C["per_shift"] if p["shift"] == "real_faults"}
    dev2 = max(abs(S2[(g, "real_faults")]["est"][f"P1|{s}|all"] - cps[g]["rho"][s])
               for g in groups for s in ("v2_axis", "all9", "hardover", "stuck", "spike", "dropout", "bias", "gaussian"))
    out["study2_check_max_abs_dev"] = float(dev2)
    assert dev2 < 1e-9, dev2
    s2 = {}
    for key in S2[(groups[0], "real_faults")]["est"]:
        vals = [S2[(g, "real_faults")]["est"][key] for g in groups]
        n = 600 if key.endswith("all") else 200
        s2[key] = dict(**re_pool(vals, n, groups), per_group=dict(zip(groups, vals)))
    out["study2"] = s2

    # ---------- multiplicity: Table 4 (exploratory signals), Holm within each column ----------
    pv1, pv2, pz1, pz2 = {}, {}, {}, {}          # p against the ROPE (decision threshold) and against zero
    for k in EXPLORATORY:
        if k == "unseen5":
            vals = [S1[s]["est"]["P1|unseen5|all"] for s in keys1]
        else:
            vals = [sens[s]["rho"][k] for s in keys1]
        pv1[k], pz1[k] = boot_p(vals, dom), boot_p(vals, dom, null=0.0)
        if k in ("disagree_ratio", "disagree_ood"):
            re = C["secondary"]["signals_real"][k]
        else:
            re = s2[f"P1|{k}|all"]
        pv2[k], pz2[k] = t_p(re, len(groups), A.fz(A.ROPE)), t_p(re, len(groups), 0.0)
    h1, h2, hz1, hz2 = holm(pv1), holm(pv2), holm(pz1), holm(pz2)
    row = lambda p, h, pz, hz: dict(p=p, p_holm=h, survives=h < 0.025, p_zero=pz, p_holm_zero=hz, survives_zero=hz < 0.025)
    out["multiplicity_table4"] = dict(
        family="exploratory rows of Table 4 (all except the registered axis), one family per column; "
               "H0: rho <= ROPE (decision threshold), and H0: rho <= 0 as a secondary view",
        m=len(EXPLORATORY),
        study1={k: row(pv1[k], h1[k], pz1[k], hz1[k]) for k in EXPLORATORY},
        study2={k: row(pv2[k], h2[k], pz2[k], hz2[k]) for k in EXPLORATORY})
    # shift-type breakdown of Section 4.2 (registered axis, Study 1), one family
    TYPES = ("temporal_drift", "site_population", "operating_condition", "recorded_faults")
    pty, chk_ty = {}, {}
    for t in TYPES:
        sub = [s for s in keys1 if sens[s]["type"] == t]
        vals, cl = [sens[s]["rho"]["v2_axis"] for s in sub], [A.domain_of(s[0]) for s in sub]
        stored = B["by_type"][t]["v2_axis"]
        lo, hi = np.tanh(np.percentile(boot_draws(vals, cl, 2000), [2.5, 97.5]))
        chk_ty[t] = bool(abs(lo - stored["lo"]) < 1e-12 and abs(hi - stored["hi"]) < 1e-12)
        pty[t] = boot_p(vals, cl)
    hty = holm(pty)
    out["multiplicity_types"] = dict(family="registered axis by shift type, Study 1; H0: rho <= ROPE", m=len(TYPES),
                                     reproduces_stored_intervals=chk_ty,
                                     rows={t: dict(est=B["by_type"][t]["v2_axis"]["est"], p=pty[t], p_holm=hty[t],
                                                   survives=hty[t] < 0.025) for t in TYPES})
    # unregistered block of Table 3 (one family). Two Study 1 rows are not in it because they were
    # registered (docs/PREREG_TESTBED.md): the estimate without augmentation (section 6, S8) and the random-effects
    # interval of P1 (section 10, amendment A, item 3). The p-value of the former is kept for information.
    none_vals = [sens[s]["sensitivity"]["none_only"]["v2_axis"] for s in keys1]
    chk = A.cluster_pool(none_vals, dom, transform=A.fz, back=np.tanh)
    assert abs(chk["est"] - SV["S1_P1_none_bootstrap"]["est"]) < 1e-12, (chk, SV["S1_P1_none_bootstrap"])
    pt3 = {"S2_H1_none": t_p(SV["S2_H1_none"], SV["S2_H1_none"]["k"], A.fz(A.ROPE)),
           "S2_H1_none_within": t_p(SV["S2_H1_none_within"], SV["S2_H1_none_within"]["k"], A.fz(A.ROPE)),
           "S2_H2_none": t_p(dict(lo=SV["S2_H2_none"]["lo"], hi=SV["S2_H2_none"]["hi"], fisher=False),
                             SV["S2_H2_none"]["k"], 0.0)}
    h3 = holm(pt3)
    out["multiplicity_table3"] = dict(family="unregistered block of Table 3; H0: rho <= ROPE (H2: Delta <= 0)", m=len(pt3),
                                      p_S8_study1_none=boot_p(none_vals, dom),
                                      rows={k: dict(p=pt3[k], p_holm=h3[k], survives=h3[k] < 0.025) for k in pt3})

    # ---------- computational scale versus statistical independence ----------
    def naive(rows_est, ns):
        """fixed-effect pooled correlation if every model of every shift and replicate were independent"""
        z = A.fz(np.asarray(rows_est, float)); w = np.asarray(ns, float) - 3
        mu = float(np.sum(w * z) / w.sum()); se = float(1 / np.sqrt(w.sum()))
        return dict(est=float(np.tanh(mu)), lo=float(np.tanh(mu - 1.96 * se)), hi=float(np.tanh(mu + 1.96 * se)),
                    n_models=int(np.sum(ns)))
    n1 = [sum(S1[k]["n"]) for k in keys1]
    n2 = [sum(S2[(g, "real_faults")]["n"]) for g in groups]
    rep_sd1 = [float(np.std(A.fz(np.array([e["P1|v2_axis|all"] for e in S1[k]["reps"]])), ddof=1)) for k in keys1]
    rep_sd2 = [float(np.std(A.fz(np.array([e["P1|v2_axis|all"] for e in S2[(g, "real_faults")]["reps"]])), ddof=1)) for g in groups]
    out["independence"] = dict(
        study1=dict(naive=naive([S1[k]["est"]["P1|v2_axis|all"] for k in keys1], n1), registered=B["P1_all_models"]["pool"],
                    n_units=len(set(dom)), n_shifts=len(keys1)),
        study2=dict(naive=naive([S2[(g, "real_faults")]["est"]["P1|v2_axis|all"] for g in groups], n2),
                    registered={a: C["H1"][a] for a in ("est", "lo", "hi")}, n_units=len(groups)),
        model_level_se_z_one_replicate=float(1 / np.sqrt(600 - 3)),
        replicate_sd_z=dict(study1_median=float(np.median(rep_sd1)), study1_iqr=[float(np.percentile(rep_sd1, 25)), float(np.percentile(rep_sd1, 75))],
                            study2_median=float(np.median(rep_sd2)), study2_values=dict(zip(groups, rep_sd2))),
        domains_positive_P1=int(sum(p["est"] > 0 for p in B["P1_all_models"]["meta"]["per_domain"].values())),
        domains_adds_P1=int(B["P1_all_models"]["meta"]["verdict_counts"].get("adds information (positive)", 0)),
        domains_total=len(B["P1_all_models"]["meta"]["per_domain"]))
    return out


# ------------------------------------------------------------------ report
def report(o):
    f = lambda p: f"{p['est']:+.2f} [{p['lo']:+.2f}, {p['hi']:+.2f}]"
    L = [o["note"], f"unseen kinds: {', '.join(o['unseen_kinds'])}",
         f"checks: recomputed per-shift estimates deviate from the stored ones by at most {o['study1_check_max_abs_dev']:.1e} (S1) "
         f"and {o['study2_check_max_abs_dev']:.1e} (S2); bootstrap resampling reproduces the registered P1 interval: "
         f"{o['study1_boot_reproduces_P1']}", "", "HELD-OUT (UNSEEN) FAULT KINDS AND THE REGISTERED AXIS"]
    for est in ("P1", "P2"):
        for var in ("all", "none"):
            for s in ("v2_axis", "unseen5", "hardover"):
                k = f"{est}|{s}|{var}"
                b, r = o["study1"][k]["bootstrap"], o["study2"][k]
                L.append(f"  {k:22s} S1 {f(b)} {b['verdict'][:13]:13s} | S2 {f(r)} {r['verdict'][:13]:13s} "
                         f"tau {r['tau']:.2f} groups {' '.join(f'{v:+.2f}' for v in r['per_group'].values())}")
    L += ["", "STUDY 2, EVERY KIND (P1, all models, random effects)"]
    for k in KINDS_TESTBED:
        L.append(f"  {k:11s} {f(o['study2'][f'P1|{k}|all'])} {o['study2'][f'P1|{k}|all']['verdict']}")
    m4 = o["multiplicity_table4"]
    L += ["", f"MULTIPLICITY, TABLE 4 ({m4['family']}; m = {m4['m']})",
          f"  {'signal':15s} {'S1 p':>8s} {'S1 Holm':>8s}   {'S2 p':>8s} {'S2 Holm':>8s}"]
    for k in m4["study1"]:
        a, b = m4["study1"][k], m4["study2"][k]
        L.append(f"  {k:15s} {a['p']:8.4f} {a['p_holm']:8.4f}{'*' if a['survives'] else ' '}  {b['p']:8.4f} {b['p_holm']:8.4f}{'*' if b['survives'] else ' '}")
    L.append("  * Holm-adjusted p < 0.025 (one-sided), i.e. the lower bound stays above the ROPE after correction")
    L.append("  against zero instead of the ROPE, surviving Holm: S1 " +
             ", ".join(k for k, a in m4["study1"].items() if a["survives_zero"]) + " | S2 " +
             ", ".join(k for k, a in m4["study2"].items() if a["survives_zero"]))
    mt = o["multiplicity_types"]
    L += ["", f"MULTIPLICITY, SHIFT TYPES, registered axis (m = {mt['m']}); stored intervals reproduced: {mt['reproduces_stored_intervals']}"]
    for t, a in mt["rows"].items():
        L.append(f"  {t:20s} rho {a['est']:+.2f} p {a['p']:.4f} Holm {a['p_holm']:.4f} {'survives' if a['survives'] else ''}")
    m3 = o["multiplicity_table3"]
    L += ["", f"MULTIPLICITY, TABLE 3 unregistered block (m = {m3['m']})"]
    for k, a in m3["rows"].items():
        L.append(f"  {k:24s} p {a['p']:.4f} Holm {a['p_holm']:.4f} {'survives' if a['survives'] else ''}")
    ind = o["independence"]
    L += ["", "COMPUTATIONAL SCALE VS INDEPENDENCE (registered axis, P1, all models)",
          f"  S1 naive (all {ind['study1']['naive']['n_models']:,} models independent) {f(ind['study1']['naive'])}"
          f"  vs registered over {ind['study1']['n_units']} domains {f(ind['study1']['registered'])}",
          f"  S2 naive (all {ind['study2']['naive']['n_models']:,} models independent) {f(ind['study2']['naive'])}"
          f"  vs registered over {ind['study2']['n_units']} groups {f(ind['study2']['registered'])}",
          f"  model-level SE of one replicate (z): {ind['model_level_se_z_one_replicate']:.3f}; SD over the 3 replicate splits (z): "
          f"S1 median {ind['replicate_sd_z']['study1_median']:.3f} IQR {ind['replicate_sd_z']['study1_iqr'][0]:.3f}-"
          f"{ind['replicate_sd_z']['study1_iqr'][1]:.3f}, S2 median {ind['replicate_sd_z']['study2_median']:.3f}",
          f"  S1 domains with positive P1: {ind['domains_positive_P1']} of {ind['domains_total']}; adding information: {ind['domains_adds_P1']}"]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if "--from-json" in sys.argv:
        res = json.load(open(f"{OUT}/checks.json"))
    else:
        res = compute()
        json.dump(res, open(f"{OUT}/checks.json", "w"), indent=1, default=float)
    txt = report(res)
    open(f"{OUT}/checks.txt", "w", encoding="utf-8").write(txt)
    print(txt)
