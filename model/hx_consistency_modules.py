"""Do findings 13-24 survive with every module on together? A second cross-model consistency check.

hx_consistency.py asked whether hx_combined reproduces findings 1-14 one at a time. Since then the
forager mechanisms behind findings 13-24 (the leave rule, committed returns, upkeep and forgetting,
discovery costs, drift, co-foragers, variation, memory, engagement and bridges, search dials, inner
work and its pleasure side) have been added to hx_combined.py as switchable modules (all off by
default). This script asks, for each finding, whether its direction (sign, never size) holds:

  saved       the isolated script's saved result (quoted from results/, not rerun here)
  alone       hx_combined at ordinary settings (liking-driven, its standard world), with only the
              modules that finding needs switched on, at that finding's settings
  all on      the same contrast with EVERY module on together (hx_combined.ALL_ON), each at its own
              finding's setting; the contrast's own switches override ALL_ON where they collide
  + budget    all on, with finding 14's skills budget (CAP_N = 3) in place of plain forgetting; a
              sensitivity column, not counted in the tally (skip with --no-budget)

Each check is a paired contrast over SEEDS seeds (common random numbers), oriented so that positive
is the isolated finding's direction. "holds" = more than 2 standard errors in that direction, "tie" =
within 2 SE, "FAILS" = more than 2 SE the other way. For "no gain" claims (marked <=0) "holds" means
not significantly positive. Comparing all on with alone:
  holds    all on holds (more than 2 SE in the isolated direction; sizes are printed but not judged,
           because the alone and all-on worlds differ in scale, e.g. 4 known candidates vs 60 to find)
  weakens  all on is a tie
  flips    all on FAILS
  n/r      not reproduced with the module alone (a tie there), and a tie with everything on
Seed noise only: invented parameters are not redrawn here. A period is 3 slots and the default horizon is
900 slots, shorter than the isolated scripts' 2000-5000, so counts are smaller; directions are compared.
The full-length run (--T 1000, 3,000 slots, 100 seeds, --no-budget) is the reference since Dec 2026.
Environment: HX_SEEDS (default 10) shrinks or grows the run (about 25 minutes on one core at 10).
--drift d sets the drift module's rate multiplier in ALL_ON and in finding 19's checks (default 1 =
hx_drift's per-slot rates; results/hx_consistency_modules_drift3.txt is --drift 3).
--dur lasts|equal|wears reruns everything with the candidates' durability variant from hx_durability.py
(refitted to Szpunar et al. 2004); the default is the repo's form ("lasts"). Saved: results/
hx_consistency_modules.txt (default) and hx_consistency_modules_wears.txt (--dur wears --no-budget).
--only 14,16,22 runs only those findings. --T n sets the horizon to n periods (default hx_combined's 300,
i.e. 900 slots; results/hx_consistency_modules_T1000.txt is --T 1000, 3,000 slots, comparable to the isolated
scripts); "late" is always the last third. HX_PROCS > 1 spreads each contrast's seeds over processes
(same numbers). Search sessions run every look (Dec 2026 default); --first-find restores the earlier rule
(stop at the first adoption), which the saved default, _drift3, _wears and _seeds100 files used. results/hx_consistency_modules_seeds100.txt is HX_SEEDS=100
--no-diagnose (Dec 2026 audit): at 10 seeds several "weakens" were seed noise.
"""
import contextlib
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hx_combined as H  # noqa: E402

SEEDS = int(os.environ.get("HX_SEEDS", 10))
DRIFT = float(sys.argv[sys.argv.index("--drift") + 1]) if "--drift" in sys.argv else 1.0   # drift setting
H.ALL_ON["drift"] = DRIFT
BUDGET = "--no-budget" not in sys.argv              # third column: all on plus finding 14's skills budget
DUR = sys.argv[sys.argv.index("--dur") + 1] if "--dur" in sys.argv else None   # durability variant
if DUR:
    import hx_durability as DU  # noqa: E402
    _ctx = lambda: DU.variant(DU.VARIANTS[DUR])
else:
    _ctx = contextlib.nullcontext
BASE = dict(pi=0.0)                                   # hx_combined's claim-test world, liking steers
TLEN = int(sys.argv[sys.argv.index("--T") + 1]) if "--T" in sys.argv else None   # horizon in periods
if TLEN:
    BASE["T"] = TLEN
if "--first-find" in sys.argv:                        # the pre-Dec 2026 search sessions (stop at the first adoption)
    BASE["session"] = "first"
PROCS = int(os.environ.get("HX_PROCS", 1))
_CACHE = {}


def key(cfg):
    return repr(sorted((k, repr(v)) for k, v in cfg.items()))


def run(cfg, s):
    k = (key(cfg), s)
    if k not in _CACHE:
        with _ctx():
            V, log = H.run(dict(cfg), s)
        _CACHE[k] = dict(V=V.mean(), late=V[len(V) - len(V) // 3:].mean(), liked=log.get("liked", 0),
                         liked_all=log.get("liked_all", 0), curve=log.get("curve", []),
                         shared=sum(1 for w in log["W"] if w.get("cand") and w["shared"] and w["rested"]
                                    and min(w["rested"]) >= H.PM["THETA"] and w["l00"] < 0))
    return _CACHE[k]


_F = None


def _one(s):
    """One seed of the current contrast in a worker; returns the value and the runs it added to the cache."""
    before = set(_CACHE)
    v = _F(s)
    return v, {k: _CACHE[k] for k in _CACHE if k not in before}


def contrast(f):
    global _F
    if PROCS > 1:
        _F = f
        with mp.get_context("fork").Pool(PROCS) as pool:
            out = pool.map(_one, range(SEEDS))
        for _, c in out:
            _CACHE.update(c)
        d = np.array([v for v, _ in out], float)
    else:
        d = np.array([f(s) for s in range(SEEDS)], float)
    return d.mean(), d.std(ddof=1) / np.sqrt(len(d))


def verdict(m, se, le0=False):
    if le0:
        return "FAILS" if m > 2 * se else "holds"
    if abs(m) <= 2 * se:
        return "tie"
    return "holds" if m > 0 else "FAILS"


def compare(a, b, le0=False):
    (ma, sa), (mb, sb) = a, b
    vb = verdict(mb, sb, le0)
    if vb == "FAILS":
        return "flips"
    if le0:
        return "holds"
    if verdict(ma, sa) != "holds":                    # not reproduced with the module alone
        return "holds" if vb == "holds" else "n/r"
    return "weakens" if vb == "tie" else "holds"


ROWS = []


def check(fid, label, saved, alone, arms, metric="liked", le0=False, all_over=None, fn=None, note="",
          nobud=False):
    """arms = (A, B): cfg overrides; contrast = metric(B) - metric(A). fn(backdrop, s) overrides."""
    allc = {**BASE, **H.ALL_ON, **(all_over or {})}
    budc = dict(allc, upkeep="skills")
    alonec = dict(BASE, **alone)

    def f(back):
        if fn:
            return lambda s: fn(back, s)
        A, B = arms
        return lambda s: run(dict(back, **B), s)[metric] - run(dict(back, **A), s)[metric]
    t0 = time.time()
    a, b = contrast(f(alonec)), contrast(f(allc))
    cmp = compare(a, b, le0)
    c = contrast(f(budc)) if BUDGET and not nobud else None
    cmpc = compare(a, c, le0) if c else "-"
    ROWS.append((fid, label, verdict(*a, le0), verdict(*b, le0), cmp, cmpc))
    print(f"  {label}{'  [<=0 claim]' if le0 else ''}")
    print(f"    saved     {saved}")
    print(f"    alone     {verdict(*a, le0):6s} {a[0]:+.3f} ±{a[1]:.3f}")
    print(f"    all on    {verdict(*b, le0):6s} {b[0]:+.3f} ±{b[1]:.3f}   -> {cmp}   ({time.time() - t0:.0f}s)")
    if c:
        print(f"    + budget  {verdict(*c, le0):6s} {c[0]:+.3f} ±{c[1]:.3f}   -> {cmpc}")
    if note:
        print(f"    note: {note}")
    sys.stdout.flush()


C4 = dict(cands=4)                                    # hx_foraging's four candidates, all known
DISC = dict(cands=60, discover="schedule")           # hx_discovery's plane, found by a fixed schedule
LEAVE, RET = dict(forage="leave"), dict(forage="returns")


def f13():
    print("\nF13. Count what a return builds (hx_foraging, hx_learning_forager)")
    check(13, "13a committed returns acquire more tastes (LIKED) than the leave rule",
          "2.8 vs 0.05 of 4 (results/hx_foraging.txt)", C4, (LEAVE, RET))
    check(13, "13b committed returns raise late pleasure (last third)",
          "+0.66 per slot if complex tastes last longer", C4, (LEAVE, RET), metric="late")
    check(13, "13c anticipating growth (ant hook) acquires without committed returns: LIKED(ant) - LIKED(leave)",
          "3.65 vs 0.05 of 4 (results/hx_learning_forager.txt)", C4, (LEAVE, dict(LEAVE, ant=1.0)))


def f14():
    print("\nF14. Depth and breadth compete once skills cost upkeep (hx_digestion_budget)")

    def inter(back, s, budget):
        b = dict(back, upkeep=budget, ant=1.0, cand_l0=0.0)
        b.pop("discover", None)
        v = {(n, K): run(dict(b, cands=n, cand_K=K), s)["late"] for n in (2, 8) for K in (1.0, 8.0)}
        return v[8, 8.0] - v[2, 8.0] - v[8, 1.0] + v[2, 1.0]
    check(14, "14a a budget makes depth and breadth compete more: I(no budget) - I(skills budget) > 0",
          "budget made the competition stronger in 90-100% of worlds", dict(cands=2),
          None, fn=lambda back, s: inter(back, s, "forget") - inter(back, s, "skills"),
          note="2 vs 8 candidates of K=1 vs K=8 at l0=0, chosen with the ant hook; discovery off (a given "
               "portfolio); 'all on' keeps every other module", nobud=True)


def f15():
    print("\nF15. Others' feeds: crowding relief on rival pleasures, collapse on shared ones (hx_coforager)")
    b = dict(C4, **RET)
    check(15, "15a all rival: others on feeds (p=0.6) raise pleasure: V(p.6) - V(p0)",
          "crowding relief helped in 100% of all-rival worlds", b,
          (dict(cofor=(0.0, 0.0)), dict(cofor=(0.0, 0.6))), metric="V")
    check(15, "15b all shared: others on feeds (p=0.8) lower pleasure: V(p0) - V(p.8)",
          "the shared loss held in 85% of worlds", b,
          (dict(cofor=(1.0, 0.8)), dict(cofor=(1.0, 0.0))), metric="V")
    check(15, "15c all shared, past the tip: acquired tastes still LIKED fall: LIKED(p0) - LIKED(p.8)",
          "4.0 -> 2.7 of 4 in an all-shared life (a half-shared life kept 3.9-4.0)",
          b, (dict(cofor=(1.0, 0.8)), dict(cofor=(1.0, 0.0))), metric="shared")


def f16():
    print("\nF16. Return to a region, not an item (hx_variation)")
    check(16, "16a varying within the region (spread 0.4 = one kernel width) beats replay: V(0.4) - V(0)",
          "1.4x replay at the same spacing; best spread interior in 80% of worlds", {},
          (dict(vary=0.0), dict(vary=0.4)), metric="V")
    check(16, "16b too wide leaves the liked region: V(0.4) - V(2.0)", "too far leaves what you like", {},
          (dict(vary=2.0), dict(vary=0.4)), metric="V")


def f17():
    print("\nF17. Remember what you're learning to like (hx_memory)")

    def asym(back, s):
        lk = lambda pol, mem: run(dict(back, forage=pol, memory=mem), s)["liked"]
        return (lk("returns", None) - lk("returns", ("poor", None))) - (lk("leave", None) - lk("leave", ("poor", None)))
    check(17, "17a forgetting costs committed returns more than the leave rule (LIKED)",
          "75-78% of worlds; up to half a lasting taste of 4", C4, None, fn=asym)
    check(17, "17b a to-try list beats a liked-only log under poor memory (LIKED)",
          "80-88% of worlds", dict(C4, **RET),
          (dict(memory=("poor", "liked")), dict(memory=("poor", "try"))))


def f18():
    print("\nF18. Finding new tastes costs time; how you search decides what you find (hx_discovery)")
    check(18, "18a with discovery costs, committed returns still acquire more than the leave rule",
          "100% of worlds (LIKED)", DISC, (LEAVE, RET))
    check(18, "18b searching only when bored finds fewer than a fixed schedule (LIKED, returns)",
          "fewer acquisitions than a schedule in 95% of worlds", dict(DISC, **RET),
          (dict(discover="bored"), dict(discover="schedule")))
    check(18, "18c a recommender ranked by present liking finds fewer acquirable tastes than browsing",
          "3.4 vs 9.0 (90% of worlds)", dict(DISC, **RET), (dict(channel="narrow"), dict(channel="browse")))


def f19():
    print("\nF19. In a changing world, expansion is upkeep (hx_drift)")
    b = dict(DISC, upkeep="forget")

    def edge(back, s):
        e = lambda d: run(dict(back, forage="returns", drift=d), s)["late"] - run(dict(back, forage="leave", drift=d), s)["late"]
        return e(0.0) - e(DRIFT)
    check(19, "19a change shrinks the returns' pleasure edge: edge(static) - edge(drift)",
          "+0.4 static vs +0.11 moving (results/hx_drift.txt)", b, None, fn=edge,
          note=f"drift={DRIFT:g} x hx_drift's per-slot rates; the horizon is {BASE.get('T', H.P['T']) * H.P['SLOTS']} slots, not 5000")

    def level(back, s):
        g = lambda up: (lambda c: c[-1] - c[len(c) // 2 - 1])(run(dict(back, forage="returns", upkeep=up), s)["curve"])
        return g(None) - g("forget")
    check(19, "19b forgetting levels the liked count off: late growth without forgetting - with",
          "steady size under forgetting; keeps growing without", dict(DISC, drift=DRIFT), None, fn=level,
          note="growth of the count of learned-and-liked candidates over the second half", nobud=True)


def f20():
    print("\nF20. Bridges: engage with a foothold; what blocks the way in (hx_engagement, hx_bridges)")
    b = dict(C4, **RET, engage=True)
    check(20, "20a engaged returns learn more than background replay (LIKED, engage module)",
          "63% vs 5% of a disliked region; 94% of worlds", b, (dict(bg=1.0), dict(bg=0.0)))
    check(20, "20b a social push gets the leave rule into tastes it never tried (LIKED)",
          "social and pairing beat the drug bridge; the leave rule got in", dict(C4, **LEAVE),
          (dict(push=False), dict(push=True)), all_over=dict(LEAVE))
    check(20, "20c distress slows learning: LIKED(calm) - LIKED(chronic inflow 0.15), engaged returns",
          "88-94% of worlds", b, (dict(inflow=0.15), {}))


def f21():
    print("\nF21. When exploring, the returns matter more than the axis (hx_axes)")
    check(21, "21a four spaced returns per find beat none (LIKED)", "17.5 vs 2.2 (85% of worlds)", DISC,
          (LEAVE, dict(forage="returns", n_try=5)))
    check(21, "21b returning only to the best first impression loses most of it (LIKED)", "85% of worlds",
          DISC, (dict(forage="returns_best", n_try=5), dict(forage="returns", n_try=5)))


def f22():
    print("\nF22. Search more when nothing is still growing, not when pleasure dips (hx_search_inner a)")
    b = dict(DISC, **RET, upkeep="forget")
    check(22, "22a growth dial finds more lasting tastes than the pleasure dial (LIKED)",
          "13.8 vs 8.3 of 300 (95-100% of worlds)", b,
          (dict(discover="dial_pleasure"), dict(discover="dial_growth")))
    check(22, "22b growth dial vs fixed schedule, pleasure (weak in the isolated model)",
          "+0.09 at defaults; 45-60% of worlds (a coin flip)", b,
          (dict(discover="schedule"), dict(discover="dial_growth")), metric="V")


def f23():
    print("\nF23. General inner work raises the ceiling, costs time; aim decides (hx_search_inner b)")
    b = dict(DISC, **RET, upkeep="forget", pjoy=0.0)
    nop, X, N = dict(practice=None, sched={}), dict(practice="X", sched={"practice": 3}), dict(practice="N", sched={"practice": 3})
    ao = dict(pjoy=0.0)
    check(23, "23a general practice (1 slot in 9) raises lasting tastes (LIKED)", "9.1 -> 12.1 (95%)", b, (nop, X),
          all_over=ao)
    check(23, "23b ... and costs whole-life pleasure: V(none) - V(practice)", "about -0.1 per slot (95-100%)", b,
          (X, nop), metric="V", all_over=ao)
    check(23, "23c aimed at needing less, it widens taste less: LIKED(X) - LIKED(N)", "general +3 (80-90%)", b,
          (N, X), all_over=ao)


def f24():
    print("\nF24. The practice's pleasure side: reset refreshes, doesn't widen (hx_search_inner b3)")
    b = dict(DISC, **RET, upkeep="forget", pjoy=0.0, sched={"practice": 3})
    null, ronly = dict(practice="0", reset=False), dict(practice="X", expand=False, reset=True)
    ao = dict(pjoy=0.0)
    check(24, "24a reset alone gives back pleasure against an equally long null practice", "+0.05 to +0.08 per slot",
          b, (null, ronly), metric="V", all_over=ao)
    check(24, "24b reset alone does not raise lasting tastes: LIKED(reset) - LIKED(null)",
          "not raised in 80-100% of worlds", b, (null, ronly), le0=True, all_over=ao)
    check(24, "24c reset lowers the expanding practice's cost: V(X + reset) - V(X)",
          "break-even 0.32-0.46 vs 0.8-0.95 of a slot", b,
          (dict(practice="X", reset=False), dict(practice="X", reset=True)), metric="V", all_over=ao)


MODS = {"discover": ("discover",), "upkeep": ("upkeep",), "drift": ("drift",), "cofor": ("cofor",),
        "vary": ("vary",), "memory": ("memory",), "engage": ("engage",), "push": ("push",),
        "practice": ("practice", "sched", "reset")}


def diagnose():
    """Leave one module out of ALL_ON: which removal brings a weakened contrast back?"""
    seeds = max(3, SEEDS // 2)
    print(f"\nWHICH MODULE DOES IT? Leave-one-out from ALL_ON ({seeds} seeds; contrast as in the check)")
    tests = [("13a/18a returns - leave, LIKED", (LEAVE, RET), "liked"),
             ("20a engaged - background, LIKED", (dict(bg=1.0), dict(bg=0.0)), "liked"),
             ("23a general practice - none, LIKED",
              (dict(practice=None, sched={}, pjoy=0.0), dict(practice="X", sched={"practice": 3}, pjoy=0.0)), "liked"),
             ("16a vary 0.4 - replay, V", (dict(vary=0.0), dict(vary=0.4)), "V")]
    for lab, (A, B), m in tests:
        row = []
        for name, keys in [("none", ())] + list(MODS.items()):
            back = {k: v for k, v in {**BASE, **H.ALL_ON}.items() if k not in keys}
            if name == "discover":
                back["cands"] = 4                     # hx_foraging's known candidates instead
            d = np.array([run(dict(back, **B), s)[m] - run(dict(back, **A), s)[m] for s in range(seeds)])
            base_l = np.mean([run(dict(back, **B), s)["liked"] for s in range(seeds)])
            row.append(f"-{name} {d.mean():+.2f}" + (f" ({base_l:.1f})" if m == "liked" else ""))
        print(f"  {lab}:\n    " + "  ".join(row[:5]) + "\n    " + "  ".join(row[5:]))
        sys.stdout.flush()
    print("  (in brackets: LIKED in the treatment arm; '-discover' uses hx_foraging's 4 known candidates)")


def table():
    print("\nSUMMARY (direction only)")
    print(f"  {'check':<100} {'alone':6} {'all on':6} {'result':8} +budget")
    for fid, lab, a, b, c, d in ROWS:
        print(f"  {lab[:100]:<100} {a:6} {b:6} {c:8} {d}")
    tally = {}
    for fid in sorted({r[0] for r in ROWS}):
        cs = [r[4] for r in ROWS if r[0] == fid]
        tally[fid] = ("flips" if "flips" in cs else "weakens" if "weakens" in cs else
                      "holds" if "holds" in cs else "n/r")
    print("\n  by finding: " + ", ".join(f"{k} {v}" for k, v in tally.items()))
    print("  checks: " + ", ".join(f"{x} {sum(r[4] == x for r in ROWS)}" for x in ("holds", "weakens", "flips", "n/r")))
    if BUDGET:
        print("  checks with the skills budget added: " + ", ".join(
            f"{x} {sum(r[5] == x for r in ROWS)}" for x in ("holds", "weakens", "flips", "n/r")) + " (not run where -)")


if __name__ == "__main__":
    print(__doc__.split("\n")[0])
    print(f"{SEEDS} paired seeds per contrast. ALL_ON = {H.ALL_ON}")
    print(f"Horizon {BASE.get('T', H.P['T'])} periods ({BASE.get('T', H.P['T']) * H.P['SLOTS']} slots); search sessions: "
          + ("stop at the first adoption (--first-find)" if BASE.get("session") == "first" else "every look (default since Dec 2026)"))
    if DUR:
        print(f"Durability variant: {DUR} (beta = {DU.VARIANTS[DUR]:+.0f})")
    ONLY = ({int(x) for x in sys.argv[sys.argv.index("--only") + 1].split(",")} if "--only" in sys.argv
            else None)                                # e.g. --only 14,16,22: rerun some findings
    for fn in (f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23, f24):
        if ONLY is None or int(fn.__name__[1:]) in ONLY:
            fn()
    if "--no-diagnose" not in sys.argv:
        diagnose()
    table()
