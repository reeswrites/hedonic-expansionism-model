"""Do the models agree? Isolated results versus the combined model, finding by finding.

Each headline finding in the README comes from a small isolated model. hx_combined.py puts most of
the mechanisms into one model with one shared parameter set. This script asks, for eight findings,
whether the combined model reproduces the isolated result's DIRECTION (its sign, never its size):

  isolated      the finding's own script, imported and rerun here (nothing is copied or edited)
  off           hx_combined with every mechanism the isolated model lacks switched off or neutral
                (OFF_P / OFF_CFG below), and the finding's own mechanism kept on
  on            hx_combined with its default parameters, in the world its own claim test uses
                (c1..c10 in hx_combined.py) - "everything else on, at ordinary settings"
  life          hx_combined's DEFAULT life as backdrop (urge steers half the time, background
                attention, high arousal, a feed and a numbing source in the world) - a harder test.
                That life is locked in a numbing loop (numbing and relief take ~2 of 3 slots every
                period), so a "tie" there usually means the mechanism has nothing left to act on.

Directions in the combined model are paired contrasts over SEEDS seeds (common random numbers).
"holds" = contrast in the isolated direction by more than 2 standard errors; "tie" = within 2 SE;
"fails" = the opposite direction by more than 2 SE. Seed noise only: the invented parameters are
not redrawn here (hx_effects.py and the scripts' own sweeps do that).

Where hx_combined lacks the mechanism, the check says so and either tests the nearest analogue
(labelled as such) or reports n/a. Nothing is added to hx_combined: the only runtime patch is
F14's, which places several copies of hx_combined's own skill source in the world (H.world is
wrapped for that check and restored after), because hx_combined.world() allows only one.

Run with --ant to switch on hx_combined's anticipated-growth hook (cfg["ant"] = 1, from
hx_choice_mix.py) in every combined run. "Off" then keeps the horizon LP, because anticipating
growth is part of the liking signal being tested, not another mechanism; output in
results/hx_consistency_ant.txt.

The arousal carryover and fit terms and the anticipation of planned pleasures cannot be removed
from hx_combined without editing it; "off" holds arousal at 0.5 and sets ANT=0.
"""
import contextlib
import io
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hx_combined as H  # noqa: E402
import hx_stats as ST  # noqa: E402
import hx_acquired_taste as AT  # noqa: E402
import hx_adaptation_ladder as LAD  # noqa: E402
import hx_arousal as AR  # noqa: E402
import hx_digestion_budget as DB  # noqa: E402
import hx_foraging as FO  # noqa: E402
import hx_p7 as P7  # noqa: E402
with contextlib.redirect_stdout(io.StringIO()):   # these two print their results at import
    import hx_model as M0  # noqa: E402
    import hx_relief_types2 as RT2  # noqa: E402

SEEDS = 20
ANT = 1.0 if "--ant" in sys.argv else None   # hx_combined's opt-in anticipation hook (weight)

# ------------------------------------------------------------------ neutral settings ("off")
OFF_P = dict(GS=0.0,                       # distress does not numb liking or block learning
             CAPT=0.0,                     # no attention capture by distress
             K0=0.0,                       # no categorizing dulling from expertise
             COMP=0.0, ANT=0.0, LP=0.0,    # no competence bonus, anticipation, curiosity bonus
             REB=0.0, BUILD=0.0, MU=0.0,   # numbing has no rebound or capacity cost
             GRIEF=0.0, Q=0.0,             # no relationship loss
             CONFLICT=0.0, IMPORT=0.0,     # company adds no stress
             PHI={k: 0.0 for k in H.P["PHI"]}, LOSS=1.0,   # no reference points, no loss aversion
             SENS={k: 0.0 for k in H.P["SENS"]}, SENS0=0.0,  # no incentive sensitization
             RHO_P=0.0, RHO_AL=0.0,        # savoring and time alone do not relieve distress
             SPILL=0.0)                    # no satiety spillover within a sensory profile
OFF_CFG = dict(pi=0.0, sal="flat", shocks=False, inflow=0.0, S0=0.0, a=0.5, e=0.0, bg=0.0,
               feed=False, numb=False, people=0, skill=False, acq=False, sens_on=0)
DEFAULT_P = {k: (dict(v) if isinstance(v, dict) else v) for k, v in H.P.items()}


@contextlib.contextmanager
def params(over):
    old = {k: H.P[k] for k in over}
    H.P.update(over)
    try:
        yield
    finally:
        H.P.update(old)


def off(keep=(), **cfg):
    """(P overrides, cfg) for 'others off', keeping the named P keys at their defaults."""
    p = {k: v for k, v in OFF_P.items() if k not in keep and not (ANT is not None and k == "LP")}
    return p, dict(OFF_CFG, **cfg)


def on(**cfg):
    return {}, dict(cfg)


def life(**cfg):
    return {}, dict(H.DEFAULT, **cfg)


def run(pc, seed, extra_p=None, **cfg):
    p, c = pc
    with params(dict(p, **(extra_p or {}))):
        c = dict(c, ant=ANT) if ANT is not None else c
        return H.run(dict(c, **cfg), seed)


def Vwin(lo=0, hi=None):
    return lambda out: out[0][lo:hi].mean()


def contrast(f, seeds=SEEDS):
    """f(seed) -> scalar contrast; positive = the isolated direction."""
    d = np.array([f(s) for s in range(seeds)])
    return d.mean(), d.std(ddof=1) / np.sqrt(len(d))


def verdict(m, se):
    if abs(m) <= 2 * se:
        return "tie"
    return "holds" if m > 0 else "FAILS"


def cell(m, se, fmt="%+.3f"):
    return (fmt % m) + (" ±%.3f" % se), verdict(m, se)


ROWS = []   # (finding, check, iso, off, on, life, note); each of iso/off/on/life = (text, verdict)


def report(finding, check, iso, offc, onc, lifec, note=""):
    ROWS.append((finding, check, iso, offc, onc, lifec, note))
    print(f"  {check}")
    for lab, (txt, v) in [("isolated", iso), ("combined, others off", offc),
                          ("combined, others on", onc), ("combined, default life", lifec)]:
        print(f"    {lab:24s} {v:6s} {txt}")
    if note:
        print(f"    note: {note}")


def iso_sign(x, text):
    return (text, "holds" if x > 0 else ("tie" if x == 0 else "FAILS"))


# ======================================================================= F1 breadth
def f1():
    print("\nF1. Breadth is a safety net, not an endless boost (isolated: hx_model.py P2, P5)")
    g24 = M0.P_star(4) - M0.P_star(2)
    g816 = M0.P_star(16) - M0.P_star(8)
    iso_a = iso_sign(g24 - g816, f"P* gain 2->4 {g24:+.3f} vs 8->16 {g816:+.3f}")

    def dimin(pc, **kw):
        def f(s):
            v = {n: run(pc, s, profs=list(range(n)), **kw)[0].mean() for n in (2, 4, 8, 16)}
            return (v[4] - v[2]) - (v[16] - v[8])
        return f
    cells = [cell(*contrast(dimin(off(), skill=False))),
             cell(*contrast(dimin(on(pi=0.0, skill=False)))),
             cell(*contrast(dimin(life(skill=False))))]
    report("1 breadth", "1a returns to more favourites diminish: (V4-V2) - (V16-V8) > 0", iso_a, *cells,
           note="combined: n sensory sources with distinct profiles, liking-driven (as in hx_combined c1)")

    # 1b: losing one favourite hurts less with more favourites
    g1 = M0.expected_grief(1, lambda s: s ** 2)
    g10 = M0.expected_grief(10, lambda s: s ** 2)
    iso_b = iso_sign(g1 - g10, f"expected convex grief n=1 {g1:.4f} vs n=10 {g10:.4f}")

    def drop(pc, **kw):
        def f(s):
            out = {}
            for n in (2, 16):
                V = run(pc, s, profs=list(range(n)), **kw)[0]
                Vr = run(pc, s, profs=list(range(n)), remove_at=150, **kw)[0]
                out[n] = V[150:170].mean() - Vr[150:170].mean()
            return out[2] - out[16]
        return f
    cells = [cell(*contrast(drop(off(), skill=False))),
             cell(*contrast(drop(on(pi=0.0, skill=False)))),
             cell(*contrast(drop(life(skill=False))))]
    report("1 breadth", "1b losing the favourite costs less with 16 favourites than 2 (pleasure lost t150-170)",
           iso_b, *cells,
           note="combined removes a sensory source (lost pleasure only; grief exists only for people)")

    # 1c: convex grief over people
    def grief_cost(pc, seeds=60, **kw):
        def f(s):
            c = {}
            for n in (1, 4):
                kw2 = dict(kw, people=n, soc_slots=1, ban=tuple(set(kw.get("ban", ())) | {"social"}))
                c[n] = (run(pc, s, extra_p=dict(GRIEF=0.0), **kw2)[0].mean()
                        - run(pc, s, extra_p=dict(GRIEF=10.0), **kw2)[0].mean())
            return c[1] - c[4]
        return contrast(f, seeds)
    po, co = off(keep=("Q",))
    cells = [cell(*grief_cost((po, co))), cell(*grief_cost(on(pi=0.0))), cell(*grief_cost(life()))]
    report("1 breadth", "1c grief cost of losses is smaller spread over 4 close people than 1 (convex grief)",
           iso_b, *cells,
           note="cost = V(GRIEF=0) - V(GRIEF=10), Q=0.004, 60 seeds. hx_combined hard-codes grief as share^2, "
                "so the README's exception (linear grief: breadth no help) cannot be tested there")


# ======================================================================= F4 numbing
def f4():
    print("\nF4. Numbing: a bridge can help, a habit is worse than nothing when distress fades "
          "(isolated: hx_relief_types2.py, P4b)")
    mu, reb = 0.15, 0.3
    iso = {d: (RT2.sim(8, 99, 99, mu, reb, d, clean_ok=False)[0], RT2.sim(8, 0.5, 99, mu, reb, d, clean_ok=False)[0],
               RT2.sim(8, 6, 99, mu, reb, d, clean_ok=False)[0]) for d in (0.03, 0.05)}
    v0, vh, vb = iso[0.05]            # fade 0.05 = hx_combined's FADE; the script's own default is 0.03
    keep = ("REB", "BUILD", "MU", "GS")
    base = dict(S0=6.0, numb=True, shocks=False, skill=False, ban=("relief", "numb"))

    def pair(pc, kw_a, kw_b):
        def f(s):
            return run(pc, s, **kw_b)[0][:150].mean() - run(pc, s, **kw_a)[0][:150].mean()
        return contrast(f)
    nothing, habit, bridge = {}, dict(numb_habit=0.5), dict(numb_habit=99, numb_first=2)
    lb = dict(S0=6.0, ban=("numb",))
    report("4 numbing", "4a habit (numb whenever S>0.5) is worse than nothing: V(nothing) - V(habit) > 0",
           iso_sign(v0 - vh, f"fade 0.05: nothing {v0:.1f} vs habit {vh:.1f}; at the script's fade 0.03: "
                                f"{iso[0.03][0]:.1f} vs {iso[0.03][1]:.1f} (habit better)"),
           cell(*pair(off(keep=keep, **base), habit, nothing)),
           cell(*pair(on(pi=0.0, **base), habit, nothing)),
           cell(*pair(life(**lb), habit, nothing)),
           note="isolated: mu 0.15, rebound 0.3, no clean relief, T=100 discounted; habit < nothing needs fast "
                "enough natural fading (P4b Prop. 2 is the asymptotic version). Combined: mean V t0-150 from S0=6; 'off' keeps numbing's rebound, capacity cost and distress-numbing "
                "(all in the isolated model); 'life' has clean relief and shocks")
    report("4 numbing", "4b bridge (numb only at the start) beats nothing: V(bridge) - V(nothing) > 0",
           iso_sign(vb - v0, f"fade 0.05: bridge (numb while S>6) {vb:.1f} vs nothing {v0:.1f}; fade 0.03: "
                                f"{iso[0.03][2]:.1f} vs {iso[0.03][0]:.1f}"),
           cell(*pair(off(keep=keep, **base), nothing, bridge)),
           cell(*pair(on(pi=0.0, **base), nothing, bridge)),
           cell(*pair(life(**lb), nothing, bridge)),
           note="isolated bridge = one dose; combined bridge = first 2 periods")


# ======================================================================= F5 urges
def f5():
    print("\nF5. Urges are a lagging guess: letting liking steer beats letting the urge steer "
          "(isolated: hx_p7.py)")
    l0 = np.array([1.0, 0.9, 0.8, 0.7, 0.6])
    it = {}
    for sens in (0.0, 0.3):
        it[sens] = (np.mean([P7.run(l0, 0.0, sens, 0.1, seed=s)[0] for s in range(50)]),
                    np.mean([P7.run(l0, 1.0, sens, 0.1, seed=s)[0] for s in range(50)]))
    iso = iso_sign(it[0.0][0] - it[0.0][1],
                   f"V liking {it[0.0][0]:.1f} vs urge {it[0.0][1]:.1f} (no sensitization); "
                   f"{it[0.3][0]:.1f} vs {it[0.3][1]:.1f} (sens 0.3)")

    def pair(pc, **kw):
        return contrast(lambda s: run(pc, s, pi=0.0, **kw)[0].mean() - run(pc, s, pi=1.0, **kw)[0].mean())
    report("5 urges", "5a renewing sources only: V(liking steers) - V(urge steers) > 0", iso,
           cell(*pair(off(), profs=[0, 1, 2, 3, 4])),
           cell(*pair(on(), profs=[0, 1, 2, 3, 4], skill=False)),
           cell(*pair(life(), profs=[0, 1, 2, 3, 4], skill=False)),
           note="P7 analogue: 5 renewing sources. 'off' = flat salience, no sensitization, no feed; the urge's "
                "own lag (cached value, fast-habituating motivation) stays")
    report("5 urges", "5b with skill and sensitizing sources (the README's 'things that keep giving')", iso,
           cell(*pair(off(), skill=True)),
           cell(*pair(on(feed=True))),
           cell(*pair(life())),
           note="'on' = hx_combined c5 world (feed present, biased salience). 'off' also removes the curiosity "
                "bonus LP, so liking is purely myopic and never invests in skill or sensitizing sources")
    po, co = off(keep=("LP",), skill=True)
    report("5 urges", "5c as 5b, others off but liking keeps its curiosity bonus (expected growth, LP)", iso,
           cell(*pair((po, co))), ("as 5b", ROWS[-1][4][1]), ("as 5b", ROWS[-1][5][1]))


# ======================================================================= F6 acquired taste
def f6():
    print("\nF6. New tastes need spacing and a calm mind (isolated: hx_acquired_taste.py, calibrated)")
    pm, ps = AT.p_acquire(2, -0.5, 0, 0)[0], AT.p_acquire(2, -0.5, 3, 0)[0]
    pd = AT.p_acquire(2, -0.5, 3, 0.5)[0]

    def kept(pc, s, **kw):
        o = run(pc, s, acq=True, skill=False, **kw)
        return float(not next(x for x in o[1]["W"] if x["kind"] == "acquired")["quit"])
    massed, spaced = dict(sched={"acquired": 1}, burst=3), dict(sched={"acquired": 3}, burst=1)

    def pair(pc, kwa, kwb, seeds=30):
        return contrast(lambda s: kept(pc, s, **kwb) - kept(pc, s, **kwa), seeds)
    report("6 acquired taste", "6a spaced exposure keeps the taste alive more than massed: P(spaced) - P(massed) > 0",
           iso_sign(ps - pm, f"P(acquire) K=2 l0=-0.5: gap 3 {ps:.2f} vs massed {pm:.2f}"),
           cell(*pair(off(), massed, spaced)),
           cell(*pair(on(pi=0.0), massed, spaced)),
           cell(*pair(life(), massed, spaced)),
           note="combined metric: share of 30 seeds not filed as 'bad' during 60 planned exposures (c6)")
    report("6 acquired taste", "6b distress lowers it: P(calm) - P(distressed, S0=5) > 0 (spaced)",
           iso_sign(ps - pd, f"P(acquire) gap 3: calm {ps:.2f} vs s=0.5 {pd:.2f}"),
           cell(*pair(off(), dict(spaced, S0=5.0), dict(spaced, S0=0.0))),
           cell(*pair(on(pi=0.0), dict(spaced, S0=5.0), spaced)),
           cell(*pair(life(), dict(spaced, S0=5.0), spaced)),
           note="in both models distress acts here through the chance of giving up after an unpleasant try. In the "
                "combined model massed and distressed both give up at once (0%), so 6a and 6b show the same numbers")


# ======================================================================= F7 activities vs purchases
def f7():
    print("\nF7. Activities and skills outlast purchases (isolated: hx_adaptation_ladder.py E1)")
    g = LAD.e1_gains()
    kept = {k: b / a for k, (a, b) in g.items()}
    iso = iso_sign(min(kept["skill"], kept["sensitizing"]) - kept["material"],
                   "kept late/early: material %.0f%%, skill %.0f%%, sensitizing %.0f%%"
                   % (100 * kept["material"], 100 * kept["skill"], 100 * kept["sensitizing"]))
    keep = ("PHI", "LOSS", "SPILL")

    def gains(pc, s, k, **kw):
        b = run(pc, s, skill=False, **kw)[0]
        a = run(pc, s, skill=False, add=k, **kw)[0]
        return (a - b)[100:200].mean(), (a - b)[200:300].mean()

    def pair(pc, other, **kw):
        def f(s):
            em, lm = gains(pc, s, "material", **kw)
            eo, lo = gains(pc, s, other, **kw)
            return (lo - eo) - (lm - em)      # retention of `other` minus retention of material
        return contrast(f)

    def kept_txt(pc, **kw):
        r = {k: np.mean([gains(pc, s, k, **kw) for s in range(SEEDS)], axis=0) for k in ("material", "skill", "sensitizing")}
        return " [gain early/late: " + ", ".join(f"{k[:4]} {a:+.2f}/{b:+.2f}" for k, (a, b) in r.items()) + "]"
    for other in ("skill", "sensitizing"):
        cs = []
        for pc in (off(keep=keep), on(pi=0.0), life()):
            m, se = pair(pc, other)
            t, v = cell(m, se)
            cs.append((t + (kept_txt(pc) if other == "skill" else ""), v))
        report("7 activities vs purchases",
               f"7{'a' if other == 'skill' else 'b'} a {other} source added at t=100 holds its gain better than a "
               f"purchase: (late-early) {other} - (late-early) material > 0", iso, *cs,
               note="'off' keeps reference points, loss aversion and satiety spillover (all in the isolated model)")


# ======================================================================= F9 arousal
def f9():
    print("\nF9. Calm beats keyed-up (isolated: hx_arousal.py T1)")
    A = {(a, e): AR.avg(a=a, e=e)[0] for a in (0.2, 0.5, 0.8) for e in (0.0, 0.8)}
    keep = ("CAPT",)
    mods = {"off": off(keep=keep, shocks=True, inflow=H.P["INFLOW"], S0=1.0),
            "on": on(pi=0.0), "life": life()}

    def grid(pc, s):
        return {(a, e): run(pc, s, a=a, e=e)[0].mean() for a in (0.2, 0.5, 0.8) for e in (0.0, 0.8)}
    G = {k: [grid(pc, s) for s in range(SEEDS)] for k, pc in mods.items()}

    def c(k, f):
        d = np.array([f(g) for g in G[k]])
        return cell(d.mean(), d.std(ddof=1) / np.sqrt(len(d)))
    checks = [
        ("9a moderate arousal beats low: V(0.5) - V(0.2) > 0 (no equanimity)", lambda g: g[(0.5, 0)] - g[(0.2, 0)]),
        ("9b moderate arousal beats high: V(0.5) - V(0.8) > 0 (no equanimity)", lambda g: g[(0.5, 0)] - g[(0.8, 0)]),
        ("9c high arousal is worst without equanimity: V(0.2) - V(0.8) > 0", lambda g: g[(0.2, 0)] - g[(0.8, 0)]),
        ("9d equanimity helps more at high arousal: gain(0.8) - gain(0.2) > 0",
         lambda g: (g[(0.8, 0.8)] - g[(0.8, 0)]) - (g[(0.2, 0.8)] - g[(0.2, 0)])),
    ]
    for lab, f in checks:
        x = f(A)
        report("9 arousal", lab, iso_sign(x, f"{x:+.2f} (felt valence; e=0: a.2 {A[(0.2, 0)]:.2f}, "
                                              f"a.5 {A[(0.5, 0)]:.2f}, a.8 {A[(0.8, 0)]:.2f})"),
               c("off", f), c("on", f), c("life", f),
               note="'off' keeps distress (the combined model's only aversive channel) and its capture of "
                    "attention; the isolated model's aversive parts are always present" if lab.startswith("9a") else "")


# ======================================================================= F13 return rule
def f13():
    print("\nF13. Return past the point where you'd normally leave (isolated: hx_foraging.py)")
    ra, rb = FO.avg("A", SEEDS), FO.avg("B", SEEDS)
    late = ST.paired(lambda s: FO.run("A", seed=s)["late"], lambda s: FO.run("B", seed=s)["late"], SEEDS)
    edge0 = late["diff"]
    edge5 = ST.paired(lambda s: FO.run("A", seed=s, s=0.5)["late"],
                      lambda s: FO.run("B", seed=s, s=0.5)["late"], SEEDS)["diff"]
    # combined analogue. Leave rule: the combined model's own myopic liking chooser with the taste in its
    # pool from the start (ACQ_N=0, nothing scheduled). Return rule: 12 committed tries every 2 periods
    # (ACQ_N=12; C0 huge so a try is never abandoned below S=5), then judged by the same chooser.
    LEAVE = (dict(ACQ_N=0), dict(acq=True))
    RET = (dict(ACQ_N=12, C0=1e9), dict(acq=True, sched={"acquired": 2}, burst=1))

    def arm(pc, s, arm_, **kw):
        p, c = arm_
        out = run(pc, s, extra_p=p, **dict(c, **kw))
        x = next(w for w in out[1]["W"] if w["kind"] == "acquired")
        rested = x["l"] + H.P["ACQ_A"] * (1 - np.exp(-x["F"] / H.P["ACQ_SIG"])) * x["ma"]
        free = x["uses"] - min(x["n"], p["ACQ_N"])
        return float(rested > 0 and free > 0), out[0][200:].mean(), free, float(rested > 0)

    def acq(pc, **kw):
        return contrast(lambda s: arm(pc, s, RET, **kw)[0] - arm(pc, s, LEAVE, **kw)[0])

    def edge(pc, **kw):
        return contrast(lambda s: arm(pc, s, RET, **kw)[1] - arm(pc, s, LEAVE, **kw)[1])

    def shrink(pc, inflow, **kw):
        def f(s):
            e0 = arm(pc, s, RET, **kw)[1] - arm(pc, s, LEAVE, **kw)[1]
            e1 = arm(pc, s, RET, inflow=inflow, **kw)[1] - arm(pc, s, LEAVE, inflow=inflow, **kw)[1]
            return e0 - e1
        return contrast(f)

    def free_txt(pc, **kw):
        a = np.mean([arm(pc, s, LEAVE, **kw)[2] for s in range(SEEDS)])
        r = [arm(pc, s, RET, **kw) for s in range(SEEDS)]
        b, lk = np.mean([x[2] for x in r]), np.mean([x[3] for x in r])
        return f" [free uses of the taste: leave {a:.0f}, return {b:.0f}; liked at end after returns {lk:.0%}]"
    po = off(keep=("GS",))
    ons, lf = on(pi=0.0), life()
    c = [cell(*acq(po)), cell(*acq(ons)), cell(*acq(lf))]
    c = [(t + free_txt(pc), v) for (t, v), pc in zip(c, (po, ons, lf))]
    report("13 return rule", "13a committed returns acquire more complex tastes than the leave rule",
           iso_sign(rb["acq"] - ra["acq"], f"acquired {rb['acq']:.2f} vs {ra['acq']:.2f} of 4"), *c,
           note="hx_combined has no MVT leave rule; its myopic liking chooser stands in (it, like the oracle "
                "leave rule, scores a source by its true next value and ignores the capital later uses would add). "
                "One candidate taste (K=2, l0=-0.5), not four (K~6). Acquired = liked at end AND chosen freely afterwards"
                + (". With --ant the stand-in is no longer myopic: it anticipates the taste's growth, so it "
                   "acquires the taste without committed returns and a tie means anticipation did the returns' job"
                   if ANT is not None else ""))
    report("13 return rule", "13b committed returns raise long-run pleasure: V(return) - V(leave), t200-300",
           iso_sign(edge0, f"late pleasure {late['diff']:+.3f} ±{late['se']:.3f}"),
           cell(*edge(po)), cell(*edge(ons)), cell(*edge(lf)),
           note="in 'on' the acquired taste takes slots from the sensitizing source (whose value builds with "
                "regular use); the isolated habitat has no growing sources to displace")
    report("13 return rule", "13c distress shrinks the returns' edge: edge(calm) - edge(chronic inflow 0.15) > 0",
           iso_sign(edge0 - edge5, f"edge s=0 {edge0:+.3f} vs s=0.5 {edge5:+.3f}"),
           cell(*shrink(po, 0.15, shocks=True)), cell(*shrink(ons, 0.15)), cell(*shrink(lf, 0.15)),
           note="'off' keeps distress blocking learning (GS), the isolated model's SG")
    report("13 return rule", "13d a feed cuts the leave rule's acquisitions (poor habitat)",
           ("0.90 -> 0.35..0.65 (from results/hx_foraging.txt)", "holds"),
           ("leave rule acquires nothing even without a feed", "n/a"), ("as off", "n/a"), ("as off", "n/a"),
           note="untestable in hx_combined: its leave-rule stand-in is already at zero, and it has no "
                "poor-habitat setting (familiar sources are always liked)")


# ======================================================================= F14 budget
def f14():
    print("\nF14. Depth and breadth compete once skills cost upkeep (isolated: hx_digestion_budget.py)")
    I = {b: DB.interaction(b) for b in (None, "units", "skills")}
    I_nl = (DB.V([8] * 8, None, loss=False) - DB.V([8] * 2, None, loss=False)
            - DB.V([1] * 8, None, loss=False) + DB.V([1] * 2, None, loss=False))
    print(f"  isolated interaction I (<0: compete): no budget {I[None]:+.3f}, units {I['units']:+.3f}, "
          f"skills {I['skills']:+.3f}; no budget and no loss {I_nl:+.3f}")
    orig = H.world

    def world(cfg):
        W = orig(cfg)
        for _ in range(cfg.get("nsk", 0)):
            W.append(H.src("skill", 0.5, struct=cfg["depth"]))
        return W

    def V(pc, s, n, depth, **kw):
        return run(pc, s, nsk=n, depth=depth, skill=False, **kw)[0][150:].mean()

    def inter(pc, **kw):       # +I: positive = complements (no competition)
        def f(s):
            return V(pc, s, 8, 2.0, **kw) - V(pc, s, 2, 2.0, **kw) - V(pc, s, 8, 0.5, **kw) + V(pc, s, 2, 0.5, **kw)
        return contrast(f)
    H.world = world
    try:
        c = [cell(*inter(off(), profs=[])), cell(*inter(on(pi=0.0), profs=[])), cell(*inter(life()))]
    finally:
        H.world = orig
    report("14 budget", "14a with a budget, depth and breadth compete: interaction I < 0",
           iso_sign(-I["skills"], f"I = {I['units']:+.3f} (units budget), {I['skills']:+.3f} (skills budget)"),
           ("no budget in hx_combined", "n/a"), ("no budget in hx_combined", "n/a"),
           ("no budget in hx_combined", "n/a"),
           note="hx_combined has no upkeep, no forgetting of skill and no loss of non-social sources")
    iso_nb = (f"I = {I_nl:+.3f} (no budget, no loss: complements), {I[None]:+.3f} (no budget, loss on)",
              "holds" if I_nl > 0 else "FAILS")
    report("14 budget", "14b analogue without budget or loss (time is the only shared cost): I > 0, they don't compete",
           iso_nb, *c,
           note="combined: 2 vs 8 copies of its skill source, shallow (struct 0.5) vs deep (struct 2.0), liking-"
                "driven, V t150-300; I shown as V(8d)-V(2d)-V(8s)+V(2s). Isolated rotates round robin")


def table():
    print("\nSUMMARY (direction only; holds / tie / FAILS / n/a)")
    print(f"  {'check':<92} {'iso':6} {'off':6} {'on':6} {'life':6}")
    for f, chk, iso, o, n, lf, _ in ROWS:
        print(f"  {chk[:92]:<92} {iso[1]:6} {o[1]:6} {n[1]:6} {lf[1]:6}")


if __name__ == "__main__":
    print(__doc__.split("\n")[0])
    if ANT is not None:
        print(f"--ant: hx_combined's anticipated-growth hook ON (cfg ant={ANT}) in every combined run; "
              "'off' keeps LP.")
    print(f"{SEEDS} paired seeds per combined contrast unless noted; 'holds' needs > 2 SE in the isolated direction.")
    for fn in (f1, f4, f5, f6, f7, f9, f13, f14):
        fn()
    table()
