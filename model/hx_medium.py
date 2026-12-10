"""Medium: do screens (or any shared feature of how an activity is done) wear each other out?

The question (reeswrites, Dec 2026): working on a screen, watching on a screen and reading on a
screen might exhaust each other, and so might too much intellectual pleasure with too little
embodied. "Screen" bundles several things (near focus and screen light, sitting still, directed
attention, words and ideas), so the medium is unbundled into seven features and two rival
mechanisms are tested, each on its own switch. Runs in the combined model (hx_combined.py) through
its opt-in medium hooks; everything else in that model is unchanged.

Medium profile (from Claude; every value is a guess on an invented 0..1 scale):
  eyes       near focus / screen light (1 = screen)      body       1 = sedentary, 0 = moving
  attention  1 = directed, 0 = soft                      arousal    0 = calm, 1 = keyed up
  symbolic   1 = words and ideas, 0 = sensation          direction  1 = consuming, 0 = making
  company    1 = alone, 0 = with others
Work is a non-optional load on 5 of every 7 periods: LOAD slot-equivalents (default 3, against 3
leisure slots) of screen, sedentary, directed, symbolic work. Its own pleasure is not counted.

  (A) shared-feature satiation (medA). Each use wears not only its own source but every other one,
      by SPILL * K * drop, K = exp(-d^2 / 2 WM^2), d^2 the weighted mean squared feature distance.
      This is the repo's existing similarity kernel for sensory-specific satiety (hx_variation.py;
      Rolls et al. 1981, 1982; Maier, Vickers and Inman 2007), stretched from flavours and shapes
      to how an activity is done. That stretch is invented. Each work slot wears the same way.
  (B) shared resource (medB). One directed-attention battery da in [0, 1]. A use drains it by
      DRAIN * attention and restores it by DETACH * (1 - attention) (detachment); half the deficit
      refills overnight. Making (low "direction") adds vigor, which decays by half each period.
      Felt yield of a use is multiplied by 1 - CAP * attention * (1 - da) * (1 - vigor), whatever
      its other features. Recovery channels follow Sonnentag and Fritz (2007) and Bennett, Bakker
      and Field (2018): detachment goes with lower fatigue, mastery and control with more vigor.
      The battery itself is the attention-restoration idea, whose evidence is mixed (Ohly et al.
      2016: support on 3 of 13 attention measures). All forms and numbers are invented.

All activities are "sensory" sources of equal base liking 0.9, so they differ only in profile.
Choice is by liking (pi = 0), which sees felt yield, so the chooser routes around whatever wears.

  M1  Signatures. (a) Felt yield of each activity after one workday, relative to the same day
      without work. (b) Restoration: after a workday, a whole day of one rest activity (climbing:
      off-screen but demanding; TV: on-screen but soft; a walk: both), then felt yields next day.
  M2  Breadth. Three screen favourites (TV, reading on a screen, a video game), plus three more:
      screen variety (video essays, chatting online, a puzzle game), embodied breadth (a walk,
      cooking, climbing), or "embodied twins" (the screen additions with only eyes, body and
      symbolic changed: same demand, arousal, direction and company). Mean value per period, 300
      periods, 8 seeds, for neither / A / B / both mechanisms, with and without work.
  M3  Which feature carries A. (a) Drop one feature from the kernel and see how much of the
      embodied edge goes. (b) Add the screen-variety set with only one feature flipped.
  M4  Is "screen" a proxy? Under A, add one activity to the screen favourites: a paper book
      (reading on a screen with only eyes changed), a dance-along video (on a screen but moving and
      soft), or the screen additions with eyes only / body + attention only flipped.
  M5  Robustness: 30 worlds; PM's numbers and the seven kernel weights redrawn within 3x, every
      profile jittered (sd 0.1), work load uniform 1.5-4.5. Run with HX_WORLDS / HX_PROCS / HX_SEEDS
      to shrink it.

Not modelled: the within-medium content-switching penalty in prior-art/stimulation_challenge.md
(Tam and Inzlicht 2024), performance (only pleasure is counted), screens' physical effects beyond
a feature value, and any growth or skill in these activities.
"""
import contextlib
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hx_combined as H  # noqa: E402

SEEDS = int(os.environ.get("HX_SEEDS", 8))
L0 = 0.9
#            eyes body att  arou sym  dir  comp      (from Claude; invented)
PROF = dict(
    work=(1.0, 1.0, 1.0, 0.5, 1.0, 0.3, 0.6),
    tv=(0.9, 1.0, 0.4, 0.5, 0.6, 1.0, 0.7),
    screen_read=(1.0, 1.0, 0.8, 0.3, 1.0, 1.0, 1.0),
    video_game=(1.0, 0.9, 0.9, 0.7, 0.4, 0.6, 0.8),
    video_essays=(1.0, 1.0, 0.6, 0.4, 0.9, 1.0, 1.0),
    online_chat=(1.0, 1.0, 0.6, 0.5, 0.9, 0.6, 0.3),
    puzzle_game=(1.0, 1.0, 1.0, 0.5, 0.6, 0.5, 1.0),
    walk=(0.0, 0.2, 0.1, 0.3, 0.1, 0.8, 0.8),
    cooking=(0.2, 0.3, 0.6, 0.4, 0.1, 0.0, 0.6),
    climbing=(0.0, 0.0, 0.8, 0.8, 0.0, 0.2, 0.3),
    paper_book=(0.5, 1.0, 0.8, 0.3, 1.0, 1.0, 1.0),
    dance_along=(1.0, 0.1, 0.3, 0.7, 0.1, 0.5, 0.8),
)
EYES, BODY, ATT, SYM = 0, 1, 2, 4
BASE = ["tv", "screen_read", "video_game"]
SCREEN3 = ["video_essays", "online_chat", "puzzle_game"]
EMBOD3 = ["walk", "cooking", "climbing"]
TWIN = dict(eyes=0.0, body=0.2, symbolic=0.1)    # embodied twins: only these three move


def twin(p, dims=(EYES, BODY, SYM), vals=None):
    """Copy of profile p with the given features set to the embodied values (or vals)."""
    q = list(p)
    for i, d in enumerate(dims):
        q[d] = vals[i] if vals is not None else {EYES: 0.0, BODY: 0.2, SYM: 0.1, ATT: 0.1}[d]
    return tuple(q)


def flip(p, d):
    q = list(p)
    q[d] = 0.0 if q[d] >= 0.5 else 1.0
    return tuple(q)


def acts(names, prof=None, extra=()):
    prof = prof or PROF
    out = [dict(kind="sensory", l=L0, med=prof[n], name=n) for n in names]
    return out + [dict(kind="sensory", l=L0, med=tuple(m), name=n) for n, m in extra]


MECH = {"neither": dict(), "A": dict(medA=True), "B": dict(medB=True), "A+B": dict(medA=True, medB=True)}


def cfg(names, mech, work=True, prof=None, load=3.0, extra=(), **kw):
    prof = prof or PROF
    c = dict(pi=0.0, people=0, acts=acts(names, prof, extra), **MECH[mech], **kw)
    if work and load > 0:
        c["work"] = dict(med=prof["work"], load=load, days=5)
    return c


@contextlib.contextmanager
def horizon(T):
    old = H.P["T"]; H.P["T"] = T
    try:
        yield
    finally:
        H.P["T"] = old


def value(c, seeds=None):
    return float(np.mean([H.run(c, s)[0].mean() for s in range(seeds or SEEDS)]))


# ------------------------------------------------------------------ M1 signatures
PROBES = BASE + ["walk", "cooking", "climbing", "paper_book", "dance_along"]
CALM = dict(S0=0.0, inflow=0.0, shocks=False)


def probe_workday(mech, prof=None, load=3.0):
    """Felt yield of each probe after one workday, divided by the same without work."""
    with horizon(1):
        w = H.run(cfg(PROBES, mech, True, prof, load, probe_at=0, ban=("sensory",), **CALM), 0)[1]["probe"]
        n = H.run(cfg(PROBES, mech, False, prof, probe_at=0, ban=("sensory",), **CALM), 0)[1]["probe"]
    return {k: w[k] / n[k] for k in PROBES}


def probe_rest(mech, rest, prof=None, load=3.0):
    """Workday (day 0, no leisure), then a whole day of `rest` (day 1), probe on day 2."""
    force = (lambda t: [rest] * 3 if t == 1 else []) if rest else (lambda t: [])
    c = cfg(PROBES, mech, True, prof, load, probe_at=2, ban=("sensory",), force=force, **CALM)
    c["work"]["days"] = 1
    with horizon(3):
        w = H.run(c, 0)[1]["probe"]
        n = H.run(cfg(PROBES, mech, False, prof, probe_at=0, ban=("sensory",), **CALM), 0)[1]["probe"]
    return {k: w[k] / n[k] for k in PROBES}


def m1():
    print("M1. Signatures: felt yield relative to a fresh day without work (1.00 = undimmed)")
    print("   (a) after one workday (load 3 slot-equivalents of screen, sedentary, directed, symbolic work)")
    print("   %-8s " % "mech" + " ".join("%11s" % p for p in PROBES))
    for mech in ["A", "B"]:
        r = probe_workday(mech)
        print("   %-8s " % mech + " ".join("%11.2f" % r[p] for p in PROBES))
    print("   (b) next day, after a workday then a whole day of one rest activity (3 slots)")
    for mech in ["A", "B"]:
        print("   [%s]" % mech)
        for rest in [None, "climbing", "tv", "walk"]:
            r = probe_rest(mech, rest)
            print("   %-22s " % ("nothing (idle)" if rest is None else rest + " all day")
                  + " ".join("%11.2f" % r[p] for p in PROBES))


# ------------------------------------------------------------------ M2 breadth
def worlds(prof=None):
    prof = prof or PROF
    tw = [(n + "_twin", twin(prof[n])) for n in SCREEN3]
    return {"screen favourites only": (BASE, ()), "+ screen variety": (BASE + SCREEN3, ()),
            "+ embodied breadth": (BASE + EMBOD3, ()), "+ embodied twins": (BASE, tw)}


def breadth(mech, work=True, prof=None, load=3.0, seeds=None, wdim=None, wnorm=None):
    kw = {} if wdim is None else dict(wdim=wdim, wnorm=wnorm)
    return {k: value(cfg(n, mech, work, prof, load, ex, **kw), seeds) for k, (n, ex) in worlds(prof).items()}


def m2():
    print("\nM2. Breadth: mean value per period (300 periods, %d seeds), and edges over screen variety" % SEEDS)
    for work in [True, False]:
        print("   [%s]" % ("with work (load 3, 5 of 7 periods)" if work else "no work"))
        print("   %-8s %10s %10s %10s %10s   %12s %12s" % ("mech", "base", "+screen", "+embodied", "+twins",
                                                           "emb-screen", "twin-screen"))
        for mech in MECH:
            r = breadth(mech, work)
            v = list(r.values())
            print("   %-8s %10.3f %10.3f %10.3f %10.3f   %+12.3f %+12.3f" % (
                mech, *v, v[2] - v[1], v[3] - v[1]))
    print("   Work load sweep (edge embodied - screen variety, with work):")
    for load in [0.0, 1.5, 3.0, 4.5]:
        row = []
        for mech in ["A", "B"]:
            r = breadth(mech, load > 0, load=load)
            row.append("%s %+.3f" % (mech, r["+ embodied breadth"] - r["+ screen variety"]))
        print("     load %.1f: " % load + "  ".join(row))


# ------------------------------------------------------------------ M3, M4 features
def dim_drop(prof=None, load=3.0, seeds=None, wdim=None):
    """Under A: embodied edge with every feature, then with each one dropped from the kernel."""
    w0 = np.array(wdim if wdim is not None else H.PMED["WDIM"], float)
    full = breadth("A", True, prof, load, seeds, w0)
    out = {"all": full["+ embodied breadth"] - full["+ screen variety"]}
    for d, nm in enumerate(H.DIMS):
        w = w0.copy(); w[d] = 0.0
        r = breadth("A", True, prof, load, seeds, w, w0.sum())
        out[nm] = r["+ embodied breadth"] - r["+ screen variety"]
    return out


def dim_flip(prof=None, load=3.0, seeds=None, wdim=None, mech="A"):
    """Gain over screen variety of adding the screen-variety set with one feature flipped."""
    prof = prof or PROF
    kw = {} if wdim is None else dict(wdim=wdim)
    ref = value(cfg(BASE + SCREEN3, mech, True, prof, load, **kw), seeds)
    out = {}
    for d, nm in enumerate(H.DIMS):
        ex = [(n + "_f", flip(prof[n], d)) for n in SCREEN3]
        out[nm] = value(cfg(BASE, mech, True, prof, load, ex, **kw), seeds) - ref
    return out


def proxy(prof=None, load=3.0, seeds=None, wdim=None, mech="A"):
    """Add one activity, or the screen set with only some features moved; gain over base."""
    prof = prof or PROF
    kw = {} if wdim is None else dict(wdim=wdim)
    base = value(cfg(BASE, mech, True, prof, load, **kw), seeds)
    ref = value(cfg(BASE + SCREEN3, mech, True, prof, load, **kw), seeds)
    out = {}
    for n in ["screen_read_copy", "paper_book", "dance_along"]:
        ex = [(n, prof["screen_read"])] if n == "screen_read_copy" else [(n, prof[n])]
        out["+1 " + n] = value(cfg(BASE, mech, True, prof, load, ex, **kw), seeds) - base
    for lab, dims in [("eyes only", (EYES,)), ("body + attention", (BODY, ATT)),
                      ("eyes + body + attention", (EYES, BODY, ATT)), ("eyes + body + symbolic", (EYES, BODY, SYM))]:
        ex = [(n + "_p", twin(prof[n], dims)) for n in SCREEN3]
        out["+3 moved: " + lab] = value(cfg(BASE, mech, True, prof, load, ex, **kw), seeds) - ref
    return out


def m3_m4():
    print("\nM3. Which feature carries A (with work; edge = + embodied breadth minus + screen variety)")
    r = dim_drop()
    print("   (a) edge with all features %+.3f; with one feature dropped from the kernel:" % r["all"])
    print("       " + "  ".join("%s %+.3f" % (k, v) for k, v in r.items() if k != "all"))
    for mech in ["A", "B"]:
        r = dim_flip(mech=mech)
        print("   (b) [%s] gain over screen variety when the 3 screen additions have one feature flipped:" % mech)
        print("       " + "  ".join("%s %+.3f" % (k, v) for k, v in r.items()))
    print("\nM4. Is 'screen' a proxy for sedentary + focused? (with work)")
    for mech in ["A", "B"]:
        r = proxy(mech=mech)
        print("   [%s] +1: gain over the screen favourites alone; +3 moved: gain over + screen variety" % mech)
        for k, v in r.items():
            print("       %-36s %+.3f" % (k, v))


# ------------------------------------------------------------------ M5 robustness
PM_KEYS = ["WM", "SPILL", "WORK_ALPHA", "DRAIN", "DETACH", "NIGHT", "CAP", "MASTERY", "VDECAY"]


def one_world(i):
    rng = np.random.default_rng(1000 + i)
    with contextlib.ExitStack() as es:
        old = dict(H.PMED)
        es.callback(H.PMED.update, old)
        for k in PM_KEYS:
            v = old[k] * np.exp(rng.uniform(-np.log(3), np.log(3)))
            H.PMED[k] = min(v, 0.95) if old[k] < 1 else v
        wdim = tuple(np.exp(rng.uniform(-np.log(3), np.log(3), 7)))
        H.PMED["WDIM"] = wdim
        prof = {k: tuple(np.clip(np.array(v) + rng.normal(0, 0.1, 7), 0, 1)) for k, v in PROF.items()}
        load = rng.uniform(1.5, 4.5)
        s = max(2, SEEDS // 2)
        pa, pb = probe_workday("A", prof, load), probe_workday("B", prof, load)
        ra = {(m, r): probe_rest(m, r, prof, load) for m in ["A", "B"] for r in ["climbing", "tv"]}
        br = {m: breadth(m, True, prof, load, s) for m in ["A", "B", "A+B", "neither"]}
        dd = dim_drop(prof, load, s, wdim)
        df = dim_flip(prof, load, s, wdim)
        px = proxy(prof, load, s, wdim)
        kw_ = [H.kern(prof["work"], prof[p], wdim) for p in PROBES]
        corr = {key: {"attention": np.corrcoef([1 - r_[p] for p in PROBES], [prof[p][ATT] for p in PROBES])[0, 1],
                      "work overlap": np.corrcoef([1 - r_[p] for p in PROBES], kw_)[0, 1]}
                for key, r_ in [("pa", pa), ("pb", pb)]}
    return dict(pa=pa, pb=pb, ra=ra, corr=corr, br=br, dd=dd, df=df, px=px, wdim=wdim, load=load)


def share(xs):
    return "%3.0f%%" % (100 * np.mean(xs))


def med(xs):
    return "median %+.3f (middle half %+.3f to %+.3f)" % (np.median(xs), *np.percentile(xs, [25, 75]))


def m5():
    NW = int(os.environ.get("HX_WORLDS", 30)); procs = int(os.environ.get("HX_PROCS", 2))
    print("\nM5. Robustness: %d worlds (PM numbers and kernel weights within 3x, profiles jittered sd 0.1, "
          "work load 1.5-4.5), %d seeds each" % (NW, max(2, SEEDS // 2)))
    with mp.Pool(procs) as pool:
        R = pool.map(one_world, range(NW))
    scr, emb = ["screen_read", "video_game"], ["walk", "climbing"]
    print("   Signatures after one workday:")
    print("     A: screen activities dulled more than embodied ones (mean of %s vs %s)     %s" % (
        "+".join(scr), "+".join(emb), share([np.mean([r["pa"][p] for p in scr]) < np.mean([r["pa"][p] for p in emb]) for r in R])))
    print("     A: climbing (demanding, off-screen) dulled less than TV (soft, on-screen)        %s" % share(
        [r["pa"]["climbing"] > r["pa"]["tv"] for r in R]))
    print("     B: climbing dulled more than TV                                                %s" % share(
        [r["pb"]["climbing"] < r["pb"]["tv"] for r in R]))
    for m, key in [("A", "pa"), ("B", "pb")]:
        ca = [r["corr"][key]["attention"] for r in R]; ck = [r["corr"][key]["work overlap"] for r in R]
        print("     %s: dimming across the 8 probes correlates with attention demand %s, with overlap with work "
              "(kernel) %s; overlap tracks it better in %s" % (m, med(ca), med(ck), share([k > a for a, k in zip(ca, ck)])))
    print("   Restoration (next day, demanding screen = mean of screen_read and video_game):")
    for m in ["A", "B"]:
        c = [np.mean([r["ra"][(m, "climbing")][p] for p in scr]) > np.mean([r["ra"][(m, "tv")][p] for p in scr]) for r in R]
        k = [r["ra"][(m, "climbing")]["climbing"] < r["ra"][(m, "tv")]["climbing"] for r in R]
        print("     %s: a climbing day restores screen pleasures more than a TV day %s; "
              "climbing is duller after a climbing day than after a TV day %s" % (m, share(c), share(k)))
    print("   Breadth edges (with work; mean value per period):")
    for m in ["neither", "A", "B", "A+B"]:
        e = [r["br"][m]["+ embodied breadth"] - r["br"][m]["+ screen variety"] for r in R]
        t = [r["br"][m]["+ embodied twins"] - r["br"][m]["+ screen variety"] for r in R]
        print("     %-8s embodied - screen: %s, positive %s" % (m, med(e), share([x > 0 for x in e])))
        print("     %-8s twins - screen:    %s, positive %s" % ("", med(t), share([x > 0 for x in t])))
    print("   M3 under A: feature whose removal from the kernel costs most of the embodied edge (count of worlds):")
    lost = [max(H.DIMS, key=lambda d: r["dd"]["all"] - r["dd"][d]) for r in R]
    print("     " + "  ".join("%s %d" % (d, lost.count(d)) for d in H.DIMS))
    for d in H.DIMS:
        f = [(r["dd"]["all"] - r["dd"][d]) / max(abs(r["dd"]["all"]), 1e-9) for r in R]
        print("     %-9s share of edge lost when dropped: %s" % (d, med(f)))
    top = [max(H.DIMS, key=lambda d: r["df"][d]) for r in R]
    print("   M3 under A: single feature whose flip gains most (count): " + "  ".join("%s %d" % (d, top.count(d)) for d in H.DIMS))
    rk = [sorted(H.DIMS, key=lambda d: -r["wdim"][H.DIMS.index(d)]).index(t) for r, t in zip(R, top)]
    print("     rank of that feature's kernel weight in its world (0 = heaviest): mean %.1f" % np.mean(rk))
    print("   M4 under A:")
    print("     dance-along video (screen, moving, soft) beats a paper book (no screen, still, focused) %s" % share(
        [r["px"]["+1 dance_along"] > r["px"]["+1 paper_book"] for r in R]))
    print("     moving body + attention beats moving eyes only (3 screen additions)                  %s" % share(
        [r["px"]["+3 moved: body + attention"] > r["px"]["+3 moved: eyes only"] for r in R]))
    print("     paper book gain over a second copy of screen reading: %s" % med(
        [r["px"]["+1 paper_book"] - r["px"]["+1 screen_read_copy"] for r in R]))


if __name__ == "__main__":
    t0 = time.time()
    print(__doc__.split("\n")[0])
    print("PM:", {k: v for k, v in H.PMED.items()}, " base liking", L0, " seeds", SEEDS)
    print("Profiles (eyes, body, attention, arousal, symbolic, direction, company):")
    for k, v in PROF.items():
        print("   %-13s %s" % (k, " ".join("%.1f" % x for x in v)))
    m1(); m2(); m3_m4(); m5()
    print("\n(%.0f s)" % (time.time() - t0))
