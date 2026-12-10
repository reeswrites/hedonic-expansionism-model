"""Equanimity as a costly skill: when does paying to build calm pay back, and do the findings that
compared levels of e as if free survive?

Gap closed (docs/assumptions.md, section 5): "Equanimity is exogenous and free". Findings 2, 6 and 9
compare levels of equanimity e as if they could be picked at no cost. Here e is a skill: it grows
only through practice slots, which are taken out of the period's pleasure-producing uses, it follows
a learning curve, and it fades when practice stops. hx_assumption_checks.py (check 3) already made
e and concept release costly in a short run with one decay rate; this script calibrates the time
course to the meditation-training literature, adds distress starting states, longer horizons,
payback times and threshold policies, retests findings 2, 6, 9 and 23 as policies, and compares
aiming the same practice at calm, at expansion and at needing less.

Model. hx_combined.py's opt-in `esk` hook (off by default; hx_combined's own results are unchanged):
  policy(t, st) -> practice this period?  A practice period has SLOTS-1 uses; the practice slot is
                worth `value` (default 0: no enjoyment in the practice itself; see finding 24).
  learning      X += GAIN * g(S) * c * (CAP - X) per practice slot (distress blocks learning, as
                everywhere in hx_combined; block=False removes that).
  decay         X -= DECAY * X per period without practice.
  aim calm      e = X: softens felt distress (1 - e) and releases attention capture (hx_combined).
  aim expand    the acquired taste's initial dislike x (1 - 0.5X); learning on skill, sensitizing
                and acquired sources x (1 + 0.5X) (hx_combined has no forgetting, so faster learning
                stands in for finding 23's cheaper upkeep).
  aim less      reference points x (1 - 0.5X) where shortfalls are scored: needing less.

Calibration of the time course (one period = one day: INVENTED, the repo fixes no clock; see
docs/assumptions.md section 8). The literature constrains the shape and speed, weakly, not the size:
  GAIN 0.02     half of the reachable gain after ~35 daily practice slots (5 weeks) at low distress.
                Baer, Carmody and Hunsinger 2012 (MBSR, weekly measures; verified, abstract): self-
                reported mindfulness rose significantly by week 2, perceived stress only by week 4.
                Basso et al. 2018 (13 min/day; verified, abstract): effects at 8 weeks, not at 4.
                So the bulk of early gains lands in weeks 2-8; 0.01 (10 weeks) and 0.04 (2.5 weeks)
                are swept. It equals hx_combined's existing practice rate.
  DECAY 0.005   per unpracticed day, half-life ~140 days. Goyal et al. 2014 (JAMA Intern Med meta-
                analysis; verified, abstract): anxiety effect 0.38 at 8 weeks, 0.22 at 3-6 months;
                depression 0.30 and 0.23. If practice mostly stops after a course, that is 58-77%
                retained over roughly 1-4 months: 0.002-0.009 per day. Zanesco et al. 2018 (7-year
                follow-up of intensive retreat training; verified, abstract): attention gains only
                partly maintained, and in older participants more continued practice went with
                less decline (correlational, small sample). 0.002, 0.01 and 0.02 are swept.
  CAP 0.9       hx_combined's existing ceiling (invented).
How weak this is: follow-up effects are between-group averages, not individual skill curves;
practice after a course was not controlled; dose-response for psychological outcomes is weak or
absent (Strohmaier 2020 meta-regression: dose related to self-reported mindfulness, mostly not to
depression or other psychological outcomes; Parsons et al. 2017: home practice correlated r = 0.26
with outcomes, and participants did about 64% of what was assigned; both verified, abstracts).
That e maps onto these outcomes at all is an argument, not a measurement.

Starting states (distress): ordinary (hx_combined defaults: S0 1, inflow 0.02), elevated (inflow
0.1), chronic (inflow 0.3), acute but fading (S0 6). Policies: see POLICIES. Pleasure = hx_combined's
V per period; paired contrasts over SEEDS seeds against no practice in the same state. Payback = the
first period after which the cumulative mean gain over no practice stays positive to the horizon
(">T" if it never does).

Also retests finding 23 in its own forager (hx_search_inner.py, imported; one opt-in argument, qfn,
was added there for practice schedules): the same total practice share spread evenly or front-loaded,
at the repo's capacity decay and at the calibrated one.
Runs in parallel (HX_PROCS, default 2); about 15 minutes on 2 idle cores.
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hx_combined as H  # noqa: E402
import hx_search_inner as SI  # noqa: E402

P = H.P
SEEDS = int(os.environ.get("HX_SEEDS", 8))
PROCS = int(os.environ.get("HX_PROCS", 2))
ESK = dict(gain=0.02, decay=0.005, cap=0.9, value=0.0, block=True)   # calibrated time course (docstring)
F6S = 3 * SEEDS                                                       # more seeds for the binary 'liked'
COURSE = 56                                                           # an 8-week course, daily
BASE = dict(pi=0.0, acq=True, sched={"acquired": 3})                  # liking-driven, one acquired taste
STATES = {"ordinary": {}, "elevated": dict(inflow=0.1), "chronic": dict(inflow=0.3), "acute, fading": dict(S0=6.0)}
POLICIES = {
    "none": lambda t, st: False,
    "daily": lambda t, st: True,
    "every 3rd day": lambda t, st: t % 3 == 0,
    "every 6th day": lambda t, st: t % 6 == 0,
    "8-week course, then stop": lambda t, st: t < COURSE,
    "8-week course, then every 6th": lambda t, st: t < COURSE or t % 6 == 0,
    "until X>=0.5, then every 6th": lambda t, st: st["XE"] < 0.5 or t % 6 == 0,
    "only when distressed (S>1.5)": lambda t, st: st["S"] > 1.5,
}
ORIG_PLAN = H.plan


def plan(t, W, st, cfg):
    """hx_combined.plan, with the acquired taste's exposures held back until cfg['acq_start']."""
    out = ORIG_PLAN(t, W, st, cfg)
    return [s for s in out if s["kind"] != "acquired"] if t < cfg.get("acq_start", 0) else out


H.plan = plan                                                         # no effect unless acq_start is set


def sim(job):
    """job = (world cfg items, policy, esk overrides items, T, seeds). Per-seed arrays and end-state stats."""
    cfg_items, pol, over, T, nseeds = job
    cfg, esk = unkey(dict(cfg_items)), dict(ESK, **dict(over))
    esk["policy"] = POLICIES[pol]
    oldT = P["T"]
    P["T"] = T
    try:
        outs = [H.run(dict(cfg, esk=esk), s) for s in range(nseeds)]
    finally:
        P["T"] = oldT
    acq = [next((x for x in o[1]["W"] if x["kind"] == "acquired"), None) for o in outs]
    liked = [a is not None and not a["quit"] and a["l"] + P["ACQ_A"] * (1 - np.exp(-a["F"] / P["ACQ_SIG"])) * a["ma"] > 0
             for a in acq]
    rested = [np.nan if a is None else a["l"] * (1 - 0.5 * o[1]["st"].get("xp", 0) * (a["l"] < 0))
              + P["ACQ_A"] * (1 - np.exp(-a["F"] / P["ACQ_SIG"])) * a["ma"] for a, o in zip(acq, outs)]
    return dict(V=np.array([o[0] for o in outs]), X=np.array([o[1]["X"] for o in outs]).mean(0),
                share=np.mean([o[1]["prac"].mean() for o in outs]) / P["SLOTS"],
                liked=np.mean(liked), rested=np.nanmean(rested))


def key(cfg, pol, T, seeds=None, **over):
    return (tuple(sorted((k, v if not isinstance(v, dict) else tuple(sorted(v.items())))
                         for k, v in cfg.items())), pol, tuple(sorted(over.items())), T, seeds or SEEDS)


def unkey(cfg):
    return {k: dict(v) if isinstance(v, tuple) else v for k, v in cfg.items()}


R = {}


def need(cfg, pol, T, seeds=None, **over):
    k = key(cfg, pol, T, seeds, **over)
    R.setdefault(k, None)
    return k


def get(cfg, pol, T, seeds=None, **over):
    return R[key(cfg, pol, T, seeds, **over)]


def payback(d):
    c = np.cumsum(d)
    neg = np.where(c <= 0)[0]
    if len(neg) == 0:
        return "0"
    return f">{len(c)}" if neg[-1] == len(c) - 1 else str(neg[-1] + 1)


def gain(a, b, lo=0, hi=None):
    """Paired mean gain of b over a in periods lo..hi, with its standard error."""
    d = b["V"][:, lo:hi].mean(1) - a["V"][:, lo:hi].mean(1)
    return d.mean(), d.std(ddof=1) / np.sqrt(len(d))


def g_txt(a, b, lo=0, hi=None):
    m, se = gain(a, b, lo, hi)
    return f"{m:+.3f}±{se:.3f}"


def dips(r):
    return np.mean(r["V"] < 0)


# ------------------------------------------------------------------ job lists (planned up front)
TL = 720                                                              # long horizon for payback


def plan_jobs():
    for sname, s in STATES.items():
        cfg = dict(BASE, **s)
        for pol in POLICIES:
            need(cfg, pol, TL)
            need(cfg, pol, TL, aim="none")
        for pol in ["none", "every 3rd day", "8-week course, then every 6th"]:
            for dec in [0.002, 0.005, 0.01, 0.02]:
                for gn in [0.01, 0.02, 0.04]:
                    if pol != "none" or (dec == 0.005 and gn == 0.02):
                        need(cfg, pol, TL, decay=dec, gain=gn)
        for pol in ["every 3rd day", "8-week course, then every 6th", "only when distressed (S>1.5)"]:
            need(cfg, pol, TL, block=False)
        for aim in ["expand", "less", "none"]:
            for pol in ["every 3rd day", "8-week course, then every 6th", "daily"]:
                need(cfg, pol, TL, aim=aim)
        need(cfg, "daily", TL)
    for sname in ["ordinary", "chronic"]:                             # F2: noticing more at full expertise
        for cr in [0.0, 1.0]:
            for pol in ["none", "every 3rd day", "8-week course, then every 6th", "daily"]:
                need(dict(BASE, x=1.0, cr=cr, **STATES[sname]), pol, TL)
    for sname in ["ordinary", "chronic", "acute, fading"]:            # F6: a new taste under distress
        for start in [0, COURSE]:
            for pol in ["none", "daily", "8-week course, then every 6th"]:
                need(dict(BASE, acq_start=start, **STATES[sname]), pol, 300, F6S)
                need(dict(BASE, acq_start=start, **STATES[sname]), pol, 300, F6S, aim="expand")
    for a in [0.2, 0.5, 0.8]:                                         # F9: arousal
        for sname in ["ordinary", "chronic"]:
            for pol in ["none", "every 3rd day", "8-week course, then every 6th"]:
                need(dict(BASE, a=a, **STATES[sname]), pol, TL)


# ------------------------------------------------------------------ report
def section_payback():
    print("\nA. PAYBACK BY POLICY AND STARTING DISTRESS (aim calm; calibrated GAIN 0.02, DECAY 0.005; "
          f"{SEEDS} seeds, {TL} periods)")
    print("   gain = paired mean V gain over no practice in the window; payback = first period after which the "
          "cumulative gain stays positive")
    for sname, s in STATES.items():
        cfg = dict(BASE, **s)
        n = get(cfg, "none", TL)
        print(f"  [{sname}] no practice: V {n['V'].mean():.3f}, periods below 0 {dips(n):.0%}")
        print(f"   {'policy':32s} share   X@100 X@300 X@end   gain t<100      t<300        t<end     last 240   "
              "payback  dips | time cost alone t<end")
        for pol in list(POLICIES)[1:]:
            r = get(cfg, pol, TL)
            d = r["V"].mean(0) - n["V"].mean(0)
            print(f"   {pol:32s} {r['share']:4.0%}  {r['X'][99]:5.2f} {r['X'][299]:5.2f} {r['X'][-1]:5.2f}  "
                  f"{g_txt(n, r, 0, 100):>12s} {g_txt(n, r, 0, 300):>12s} {g_txt(n, r):>12s} {g_txt(n, r, TL - 240):>12s}"
                  f"  {payback(d):>6s}  {dips(r):4.0%} | {g_txt(n, get(cfg, pol, TL, aim='none'))}")


def section_sens():
    print(f"\nB. SENSITIVITY TO THE CALIBRATION (aim calm): payback period / gain over {TL} periods")
    pols = ["every 3rd day", "8-week course, then every 6th"]
    for sname, s in STATES.items():
        cfg = dict(BASE, **s)
        n = get(cfg, "none", TL, decay=0.005, gain=0.02)
        print(f"  [{sname}]  rows: DECAY; columns: GAIN 0.01 / 0.02 / 0.04")
        for pol in pols:
            print(f"   {pol}")
            for dec in [0.002, 0.005, 0.01, 0.02]:
                cells = []
                for gn in [0.01, 0.02, 0.04]:
                    r = get(cfg, pol, TL, decay=dec, gain=gn)
                    cells.append(f"{payback(r['V'].mean(0) - n['V'].mean(0)):>5s} {gain(n, r)[0]:+.3f}")
                print(f"     decay {dec:<6g} " + "   ".join(cells))
        print("   distress does not block learning (block=False), calibrated rates: " + "  ".join(
            f"{p}: {payback(get(cfg, p, TL, block=False)['V'].mean(0) - n['V'].mean(0))} "
            f"{gain(n, get(cfg, p, TL, block=False))[0]:+.3f}" for p in pols + ["only when distressed (S>1.5)"]))


def section_f2():
    print("\nC. FINDING 2 AS A POLICY: noticing more (concept release cr 0 -> 1, given free) at full expertise x=1,"
          f" with calm bought by practice ({TL} periods)")
    for sname in ["ordinary", "chronic"]:
        c0, c1 = (dict(BASE, x=1.0, cr=cr, **STATES[sname]) for cr in (0.0, 1.0))
        n0, n1 = get(c0, "none", TL), get(c1, "none", TL)
        print(f"  [{sname}] noticing more with no calm practice: {g_txt(n0, n1)}")
        for pol in ["every 3rd day", "8-week course, then every 6th", "daily"]:
            p0, p1 = get(c0, pol, TL), get(c1, pol, TL)
            inter = (p1["V"].mean(1) - p0["V"].mean(1)) - (n1["V"].mean(1) - n0["V"].mean(1))
            print(f"   {pol:30s} noticing more with practice {g_txt(p0, p1)};  practice pays, noticing more: "
                  f"{g_txt(n1, p1)} (payback {payback(p1['V'].mean(0) - n1['V'].mean(0))}); noticing less: "
                  f"{g_txt(n0, p0)} (payback {payback(p0['V'].mean(0) - n0['V'].mean(0))}); interaction "
                  f"{inter.mean():+.3f}±{inter.std(ddof=1) / np.sqrt(len(inter)):.3f}")


def section_f6():
    print("\nD. FINDING 6 AS A POLICY: one acquired taste (spaced, every 3rd day) under distress; 300 periods.")
    print("   'now' = exposures start at once; 'after 8 wk' = exposures held back 56 days. liked = still trying "
          "and rested liking > 0 at the end; V = mean over 300 periods")
    for sname in ["ordinary", "chronic", "acute, fading"]:
        print(f"  [{sname}]")
        for start, lab in [(0, "now"), (COURSE, "after 8 wk")]:
            cfg = dict(BASE, acq_start=start, **STATES[sname])
            cells = []
            for pol in ["none", "daily", "8-week course, then every 6th"]:
                for aim in ["calm", "expand"]:
                    if pol == "none" and aim == "expand":
                        continue
                    r = get(cfg, pol, 300, F6S) if aim == "calm" else get(cfg, pol, 300, F6S, aim="expand")
                    cells.append(f"{pol if pol == 'none' else pol + '/' + aim}: liked {r['liked']:4.0%} "
                                 f"rested {r['rested']:+.2f} V {r['V'].mean():.3f}")
            print(f"   {lab:10s} " + " | ".join(cells))


def section_f9():
    print(f"\nE. FINDING 9 AS A POLICY: arousal a with calm bought by practice ({TL} periods)")
    for sname in ["ordinary", "chronic"]:
        print(f"  [{sname}]")
        n = {a: get(dict(BASE, a=a, **STATES[sname]), "none", TL) for a in [0.2, 0.5, 0.8]}
        for a in [0.2, 0.5, 0.8]:
            cells = []
            for pol in ["every 3rd day", "8-week course, then every 6th"]:
                r = get(dict(BASE, a=a, **STATES[sname]), pol, TL)
                cells.append(f"{pol}: gain {g_txt(n[a], r)} payback {payback(r['V'].mean(0) - n[a]['V'].mean(0))}"
                             f" (V {r['V'].mean():.3f})")
            print(f"   a={a}: no practice V {n[a]['V'].mean():.3f} | " + " | ".join(cells))
        best_hi = max((get(dict(BASE, a=0.8, **STATES[sname]), p, TL) for p in
                       ["every 3rd day", "8-week course, then every 6th"]), key=lambda r: r["V"].mean())
        print(f"   calm without practice (a=0.5) vs keyed-up with the better practice (a=0.8): "
              f"{g_txt(best_hi, n[0.5])}")


def section_aim():
    print(f"\nF. FINDING 23'S AIM IN THE COMBINED MODEL: the same practice aimed at calm, expansion or needing less "
          f"({TL} periods)")
    print("   gain and payback vs no practice; dips = share of periods below 0; liked = acquired taste liked at the "
          "end (rested = its rested liking); 'over time cost' = gain over the same practice doing nothing (aim none)")
    for sname, s in STATES.items():
        cfg = dict(BASE, **s)
        n = get(cfg, "none", TL)
        print(f"  [{sname}] none: V {n['V'].mean():.3f} dips {dips(n):.0%} liked {n['liked']:.0%} rested {n['rested']:+.2f}")
        for pol in ["every 3rd day", "8-week course, then every 6th", "daily"]:
            z = get(cfg, pol, TL, aim="none")
            for aim in ["none", "calm", "expand", "less"]:
                r = get(cfg, pol, TL) if aim == "calm" else get(cfg, pol, TL, aim=aim)
                print(f"   {pol:30s} {aim:7s} gain {g_txt(n, r)} payback {payback(r['V'].mean(0) - n['V'].mean(0)):>5s} "
                      f"| over time cost {g_txt(z, r) if aim != 'none' else '':>12s} | dips {dips(r):4.0%} "
                      f"liked {r['liked']:4.0%} rested {r['rested']:+.2f}")


# ------------------------------------------------------------------ finding 23 in its own forager
FSEEDS = int(os.environ.get("HX_FSEEDS", 6))
FPOL = {"none": None, "even 10%": "even", "front-loaded (30% for the first third)": "front",
        "front 25% for a fifth, then 6.25%": "frontmaint"}


def qshape(name):
    return {"even": lambda t, Hh: 0.1, "front": lambda t, Hh: 0.3 if t < Hh / 3 else 0.0,
            "frontmaint": lambda t, Hh: 0.25 if t < Hh / 5 else 0.0625}[name]


def fsim(job):
    kind, shape, dec, seed = job
    old = SI.P["PR_DECAY"]
    SI.P["PR_DECAY"] = dec
    try:
        if shape is None:
            r = SI.run(inner="general", q=0.0, seed=seed, full=True)
        else:
            r = SI.run(inner=kind, q=0.0, seed=seed, full=True, qfn=qshape(shape))
    finally:
        SI.P["PR_DECAY"] = old
    return job, dict(liked=r["liked"], pl=r["pl"], dips=r["dips"], X=r["X"], vals=r["vals"], practice=r["practice"])


DECAYS_F = [0.0005, 0.0017]     # repo default per slot; calibrated 0.005/day at hx_combined's 3 slots a day


def forager_jobs():
    J = []
    for dec in DECAYS_F:
        for sd in range(FSEEDS):
            J.append(("general", None, dec, sd))
            for kind in ["general", "aim"]:
                for shape in ["even", "front", "frontmaint"]:
                    J.append((kind, shape, dec, sd))
    return J


def section_forager(FR):
    print(f"\nG. FINDING 23 IN ITS OWN FORAGER (hx_search_inner.py, default durability, {FSEEDS} seeds, "
          f"H={int(SI.P['H'])} slots): same total practice (10% of slots), spread differently")
    print("   capacity decay per slot: 0.0005 (the repo's) and 0.0017 (the calibrated 0.005 per day at 3 slots a day)."
          " Forager capacity decays every slot, practised or not (its own form).")
    for dec in DECAYS_F:
        base = [FR[("general", None, dec, s)] for s in range(FSEEDS)]
        b = {k: np.mean([x[k] for x in base]) for k in ("liked", "pl", "dips")}
        print(f"  [decay {dec}] none: LIKED {b['liked']:.2f} pleasure {b['pl']:+.3f} dips {b['dips']:.1%}")
        for kind in ["general", "aim"]:
            for lab, shape in list(FPOL.items())[1:]:
                rs = [FR[(kind, shape, dec, s)] for s in range(FSEEDS)]
                dl = np.array([r["liked"] - x["liked"] for r, x in zip(rs, base)])
                dp = np.array([r["pl"] - x["pl"] for r, x in zip(rs, base)])
                dv = np.mean([r["vals"] - x["vals"] for r, x in zip(rs, base)], 0)
                print(f"   {kind:8s} {lab:40s} share {np.mean([r['practice'] for r in rs]):4.1%} X end "
                      f"{np.mean([r['X'] for r in rs]):.2f} | LIKED {dl.mean():+.2f}±{dl.std(ddof=1) / np.sqrt(len(dl)):.2f}"
                      f" | pleasure {dp.mean():+.3f}±{dp.std(ddof=1) / np.sqrt(len(dp)):.3f} | payback "
                      f"{payback(dv):>6s} | dips {np.mean([r['dips'] for r in rs]):.1%}")


def main():
    t0 = time.time()
    plan_jobs()
    keys = list(R)
    with Pool(PROCS) as pool:
        for k, v in zip(keys, pool.map(sim, keys, chunksize=4)):
            R[k] = v
        FR = dict(pool.map(fsim, forager_jobs(), chunksize=2))
    print(__doc__.split("\n\n")[0])
    print(f"Calibrated time course: GAIN {ESK['gain']}, DECAY {ESK['decay']}, CAP {ESK['cap']}; practice slot worth "
          f"{ESK['value']}; one period = one day (invented); base world: liking-driven, one acquired taste every 3rd day.")
    section_payback()
    section_sens()
    section_f2()
    section_f6()
    section_f9()
    section_aim()
    section_forager(FR)
    print(f"\n(runtime {time.time() - t0:.0f}s on {PROCS} processes)")


if __name__ == "__main__":
    main()
