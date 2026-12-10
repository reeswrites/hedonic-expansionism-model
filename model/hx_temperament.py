"""Advice by temperament: which of the model's "Try" lines hold for different kinds of forager?

Most scripts run one kind of forager. People differ, stably, in how they meet new things and how
fast they tire of old ones. This script adds no machinery. A temperament is a bundle of values for
parameters the models already have, each set from a trait studied in the literature (direction
from the cited work; every size is [assumed]; see docs/assumptions.md, "Temperaments"):

  reference   the repo's defaults.
  neophobic   food neophobia / trait anxiety (Pliner and Hobden 1992 via Jaeger, Chheang and Prescott
              2021: neophobia goes with trait anxiety, and induced fear or arousal cut novel-food
              choice; Knaapila et al. 2011; Cooke, Haworth and Wardle 2007: heritable, so stable).
              Deeper first dislike of new things (hx_foraging CAND_L0 x1.5; hx_search_inner SLOPE
              x1.4: liking falls faster with distance from current taste), a higher bar to try
              (ADOPT +0.2), a standing mild distress s = 0.3 (hx_foraging: learned gain x(1 - 0.5s),
              try and continue probabilities x(1 - s)), lower equanimity (e 0.2 vs 0.5) and a lower
              ideal arousal (0.3) in hx_arousal.
  open        high openness to experience (Knaapila et al. 2011: neophobia r = -0.23 with Openness;
              Rentfrow and Gosling 2003: Openness goes with liking "reflective and complex" music).
              Shallower first dislike (CAND_L0 x0.67, SLOPE x0.7), a lower bar to try (ADOPT -0.15),
              try and continue probabilities 0.8 and 0.9 (hx_foraging policy C; defaults 0.6, 0.8).
  seeker      high sensation seeking / optimum stimulation level (Zuckerman, Eysenck and Eysenck
              1978: boredom susceptibility and experience seeking; Raju 1980: OSL relates to
              exploratory behaviour; Byrnes and Hayes 2012: sensation seeking goes with liking spicy
              food at the same perceived burn; Jaeger et al. 2021: neophobia goes with lower
              sensation seeking; Lydon-Staley et al. 2021: high sensation-seeking days build looser
              knowledge networks). Faster wear-out (satiation and novelty wear per use x1.5:
              hx_acquired_taste A0; hx_model_v1 ALPHA in the arousal model), shallower first dislike
              (CAND_L0 x0.8, SLOPE x0.85, ADOPT -0.1), twice the search effort (dial range and
              habitual rate x2), mixed local and long looks, try probability 0.75, ideal arousal 0.8.
  low_osl     low sensation seeking / low OSL: the mirror (wear x0.67, CAND_L0 x1.2, SLOPE x1.15,
              ADOPT +0.1, search x0.5, local looks only, try probability 0.5, ideal arousal 0.2).
  hunter      Lydon-Staley et al. 2021's "hunter" (deprivation curiosity: tight networks of related
              concepts, more returns to concepts already visited): local looks only, continue
              probability 0.95. Affect at defaults.
  busybody    their "busybody" (loose networks of diverse concepts): mixed local and long looks,
              continue probability 0.6. Affect at defaults.

Advice tested (each test is an effect; > 0 means the finding's "Try" line holds for that forager):
  F13  committed returns (B) vs the leave rule (A) and vs the temperament's own continue-probability
       habit (C), on hx_foraging's habitat (hx_durability.forage, which adds LIKED); best number of
       tries and best spacing for B (finding 6's "every few days").
  F18/F22  hx_search_inner's world: the fixed exploration schedule vs searching only when nothing
       known is above average (pleasure_mvt); the growth dial vs the boredom (pleasure) dial; the
       growth dial vs the fixed schedule.
  F14  hx_digestion_budget: a few deep vs many shallow pursuits (no budget); whether a skills budget
       makes depth and breadth compete more; whether a mix beats pure depth.
  F9   hx_arousal: is moderate arousal best? (best of 0.3 / 0.5 / 0.7 vs best of 0.1 / 0.9), with
       the temperament's ideal arousal, equanimity and habituation; fit bonus 0.2 as in the repo,
       and 0.4 and 0.8 as a sensitivity.
Every comparison is rerun under hx_durability's three variants (complex tastes last longer / equal
wear / wear faster), except F9 (no acquired-taste curve). Robustness: 20 worlds with each module's
invented parameters redrawn within 3x (4 seeds each), "lasts" variant, and the temperament bundles
at half and double strength.
Run from model/: python3 hx_temperament.py  (HX_WORLDS shrinks the robustness sweep for smoke tests);
python3 hx_temperament.py parts  runs parts 7 and 8 alone (each piece of the neophobic and seeker bundles;
search effort by policy).
"""
import contextlib
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hx_acquired_taste as AT  # noqa: E402
import hx_foraging as FO  # noqa: E402
import hx_search_inner as SI  # noqa: E402
import hx_digestion_budget as DB  # noqa: E402
import hx_durability as DU  # noqa: E402
import hx_model_v1 as V1  # noqa: E402
import hx_arousal as AR  # noqa: E402
import hx_stats as ST  # noqa: E402

# Multipliers (WEAR, L0, SLOPE, SRCH) scale a default; ADOPT and s are offsets; P0, C0, ideal and e
# are targets; look is a search style. Everything not listed stays at the repo default.  [assumed sizes]
TEMPS = {
    "reference": dict(),
    "neophobic": dict(L0=1.5, SLOPE=1.4, ADOPT=0.2, s=0.3, e=0.2, ideal=0.3),
    "open": dict(L0=0.67, SLOPE=0.7, ADOPT=-0.15, P0=0.8, C0=0.9),
    "seeker": dict(WEAR=1.5, L0=0.8, SLOPE=0.85, ADOPT=-0.1, SRCH=2.0, look="mixed", P0=0.75, ideal=0.8),
    "low_osl": dict(WEAR=0.67, L0=1.2, SLOPE=1.15, ADOPT=0.1, SRCH=0.5, look="local", P0=0.5, ideal=0.2),
    "hunter": dict(look="local", C0=0.95),
    "busybody": dict(look="mixed", C0=0.6),
}
NAMES = list(TEMPS)
DEF = dict(e=0.5, ideal=0.5, s=0.0, look="any", srch=1.0)   # what the reference forager gets
R0 = 0.05                                                    # habitual steady search share (hx_search_inner default)


class Cur:
    """The active temperament's non-parameter settings (read by the tests)."""
    e, ideal, s, look, srch = DEF["e"], DEF["ideal"], DEF["s"], DEF["look"], DEF["srch"]


@contextlib.contextmanager
def temperament(name, k=1.0):
    """Apply a temperament at strength k (0 = reference, 1 = as listed, 2 = twice as far)."""
    t = TEMPS[name]
    saved = (AT.A0, V1.ALPHA, dict(FO.P), dict(SI.P), dict(DB.P),
             (Cur.e, Cur.ideal, Cur.s, Cur.look, Cur.srch))
    try:
        AT.A0 = AT.A0 * t.get("WEAR", 1.0) ** k
        V1.ALPHA = min(0.95, V1.ALPHA * t.get("WEAR", 1.0) ** k)
        FO.P["CAND_L0"] *= t.get("L0", 1.0) ** k
        for key in ("P0", "C0"):
            if key in t:
                FO.P[key] = float(np.clip(FO.P[key] + (t[key] - FO.P[key]) * k, 0, 1))
        SI.P["SLOPE"] *= t.get("SLOPE", 1.0) ** k
        SI.P["ADOPT"] += t.get("ADOPT", 0.0) * k
        srch = t.get("SRCH", 1.0) ** k
        SI.P["R_LO"] *= srch
        SI.P["R_HI"] *= srch
        Cur.srch = srch
        Cur.s = t.get("s", 0.0) * k
        Cur.e = float(np.clip(DEF["e"] + (t.get("e", DEF["e"]) - DEF["e"]) * k, 0, 0.95))
        Cur.ideal = float(np.clip(DEF["ideal"] + (t.get("ideal", DEF["ideal"]) - DEF["ideal"]) * k, 0, 1))
        Cur.look = t.get("look", "any") if k > 0 else "any"
        yield
    finally:
        AT.A0, V1.ALPHA = saved[0], saved[1]
        FO.P.clear(); FO.P.update(saved[2])
        SI.P.clear(); SI.P.update(saved[3])
        DB.P.clear(); DB.P.update(saved[4])
        Cur.e, Cur.ideal, Cur.s, Cur.look, Cur.srch = saved[5]


# ------------------------------------------------------------ the advice tests
_C = {}


def _state(P):
    return (AT.A0, AT.A1, AT.S1, AT.params, Cur.s, Cur.look, Cur.srch, tuple(sorted(P.items())))


def cached(P, f, *key):
    k = (_state(P),) + key
    if k not in _C:
        if len(_C) > 200000:
            _C.clear()
        _C[k] = f()
    return _C[k]


def fo(pol, key, seeds, **kw):
    return np.array([cached(FO.P, lambda sd=sd: DU.forage(pol, s=Cur.s, seed=sd, **kw), "fo", pol, sd,
                            tuple(sorted(kw.items())))[key] for sd in range(seeds)], float)


def si(pol, key, seeds, **kw):
    kw.setdefault("look", Cur.look)
    if pol == "steady":
        kw.setdefault("r0", R0 * Cur.srch)
    return np.array([cached(SI.P, lambda sd=sd: SI.run(pol=pol, seed=sd, **kw), "si", pol, sd,
                            tuple(sorted(kw.items())))[key] for sd in range(seeds)], float)


def db(Ks, budget, seeds):
    return np.array([cached(DB.P, lambda sd=sd: DB.run(Ks, budget, seed=sd)["late"], "db", tuple(Ks), budget, sd)
                     for sd in range(seeds)], float)


DEEP, SHALLOW = [8] * 2, [1] * 8
MIXES = [DB.PORTS[k] for k in DB.MIXES]
PURE_DEEP = [DB.PORTS[k] for k in DB.PURE_DEEP]


def interaction(budget, seeds):
    return db([8] * 8, budget, seeds) - db([8] * 2, budget, seeds) - db([1] * 8, budget, seeds) + db([1] * 2, budget, seeds)


def mix_minus_depth(budget, seeds):
    return (np.max([db(p, budget, seeds) for p in MIXES], axis=0)
            - np.max([db(p, budget, seeds) for p in PURE_DEEP], axis=0))


# name, finding, per-seed effect (seeds) -> array; "> 0" = the advice holds
TESTS = [
    ("F13 returns: more LIKED tastes than the leave rule", "13",
     lambda n: fo("B", "LIKED", n) - fo("A", "LIKED", n)),
    ("F13 returns: more long-run pleasure than the leave rule", "13",
     lambda n: fo("B", "late", n) - fo("A", "late", n)),
    ("F13 returns: more LIKED than own try/continue habit (C)", "13",
     lambda n: fo("B", "LIKED", n) - fo("C", "LIKED", n)),
    ("F13 returns: more long-run pleasure than own habit (C)", "13",
     lambda n: fo("B", "late", n) - fo("C", "late", n)),
    ("F18 schedule: more LIKED than search-when-all-below-avg", "18",
     lambda n: si("schedule", "liked", n) - si("pleasure_mvt", "liked", n)),
    ("F18 schedule: more pleasure than search-when-all-below-avg", "18",
     lambda n: si("schedule", "pl", n) - si("pleasure_mvt", "pl", n)),
    ("F22 growth dial: more LIKED than boredom dial", "22",
     lambda n: si("growth", "liked", n) - si("pleasure", "liked", n)),
    ("F22 growth dial: more pleasure than boredom dial", "22",
     lambda n: si("growth", "pl", n) - si("pleasure", "pl", n)),
    ("F22 growth dial: more pleasure than fixed schedule", "22",
     lambda n: si("growth", "pl", n) - si("schedule", "pl", n)),
    ("F18 schedule: more LIKED than own habitual steady rate", "18",
     lambda n: si("schedule", "liked", n) - si("steady", "liked", n)),
    ("F14 a few deep beat many shallow (no budget)", "14",
     lambda n: db(DEEP, None, n) - db(SHALLOW, None, n)),
    ("F14 a skills budget makes depth and breadth compete more", "14",
     lambda n: interaction(None, n) - interaction("skills", n)),
    ("F14 a mix does not beat pure depth (no budget)", "14",
     lambda n: -mix_minus_depth(None, n)),
]
SEEDS = dict(FO=20, SI=20, DB=6)


def nseeds(name):
    return SEEDS["DB"] if name.startswith("F14") else SEEDS["FO"] if name.startswith("F13") else SEEDS["SI"]


def cell(d):
    se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.0
    mark = "+" if d.mean() > 2 * se else "-" if d.mean() < -2 * se else "~"
    return f"{d.mean():+7.3f}{mark}"


def section_main():
    print("\n1. ADVICE BY TEMPERAMENT at defaults (mean paired effect; > 0 = the advice holds).")
    print("   Mark: + / - when the mean is more than 2 SE from zero (seed noise only), ~ otherwise.")
    print(f"   Seeds: F13 {SEEDS['FO']}, F18/F22 {SEEDS['SI']}, F14 {SEEDS['DB']} (DB's own default).")
    res = {}
    for vn, b in DU.VARIANTS.items():
        t0 = time.time()
        print(f"\n   durability: {vn}")
        print(f"   {'test':58s}" + "".join(f"{n:>11s}" for n in NAMES))
        with DU.variant(b):
            for name, _, f in TESTS:
                row = []
                for tn in NAMES:
                    with temperament(tn):
                        d = f(nseeds(name))
                    res[(vn, name, tn)] = d
                    row.append(cell(d))
                print(f"   {name:58s}" + "".join(f"{c:>11s}" for c in row))
        print(f"   ({time.time() - t0:.0f} s)")
    return res


def section_levels():
    print("\n2. LEVELS: what each temperament gets under the advice (durability 'lasts', 20 seeds).")
    print(f"   {'':10s} {'A LIKED':>8s} {'B LIKED':>8s} {'C LIKED':>8s} {'A late':>8s} {'B late':>8s} |"
          f" {'sched LIKED':>11s} {'sched pl':>8s} {'mvt LIKED':>9s} {'mvt srch':>8s} {'grow srch':>9s} | {'deep':>6s} {'shallow':>7s}")
    with DU.variant(DU.VARIANTS["lasts"]):
        for tn in NAMES:
            with temperament(tn):
                n = 20
                print(f"   {tn:10s} {fo('A', 'LIKED', n).mean():8.2f} {fo('B', 'LIKED', n).mean():8.2f} "
                      f"{fo('C', 'LIKED', n).mean():8.2f} {fo('A', 'late', n).mean():+8.3f} {fo('B', 'late', n).mean():+8.3f} |"
                      f" {si('schedule', 'liked', n).mean():11.2f} {si('schedule', 'pl', n).mean():+8.3f}"
                      f" {si('pleasure_mvt', 'liked', n).mean():9.2f} {si('pleasure_mvt', 'search', n).mean():8.1%}"
                      f" {si('growth', 'search', n).mean():9.1%} |"
                      f" {db(DEEP, None, 6).mean():+6.3f} {db(SHALLOW, None, 6).mean():+7.3f}")


def section_tries():
    print("\n3. HOW MANY TRIES, HOW FAR APART (committed returns B; hx_foraging habitat; 20 seeds).")
    print("   Best number of tries (of 6 / 12 / 24) and best spacing in slots (of 2 / 4 / 8 / 16), by LIKED and by")
    print("   long-run pleasure; LIKED / late pleasure at each value shown. Repo default: 12 tries, spacing 4.")
    for vn, b in DU.VARIANTS.items():
        print(f"   durability: {vn}")
        with DU.variant(b):
            for tn in NAMES:
                with temperament(tn):
                    out = []
                    for par, vals in (("N_TRY", [6, 12, 24]), ("GAP", [2, 4, 8, 16])):
                        old = FO.P[par]
                        L, Pl = [], []
                        for v in vals:
                            FO.P[par] = v
                            L.append(fo("B", "LIKED", 20).mean())
                            Pl.append(fo("B", "late", 20).mean())
                        FO.P[par] = old
                        out.append(f"{'tries' if par == 'N_TRY' else 'gap'} best {vals[int(np.argmax(L))]:>2}/"
                                   f"{vals[int(np.argmax(Pl))]:<2} [" + " ".join(f"{x:.2f}/{y:+.2f}" for x, y in zip(L, Pl)) + "]")
                    print(f"   {tn:10s} " + "  ".join(out))


def section_arousal():
    print("\n4. FINDING 9: IS MODERATE AROUSAL BEST? (hx_arousal, 20 seeds; ideal, equanimity and habituation per")
    print("   temperament). Best arousal of 0.1-0.9, and moderate (best of 0.3/0.5/0.7) minus extreme (best of 0.1/0.9).")
    AS = [0.1, 0.3, 0.5, 0.7, 0.9]
    out = {}
    print(f"   {'':10s} {'ideal':>5s} {'e':>4s} {'ALPHA':>5s} | " + " | ".join(f"fit {f:<3}: best  mod-ext" for f in (0.2, 0.4, 0.8)))
    for tn in NAMES:
        with temperament(tn):
            cells = []
            for fit in (0.2, 0.4, 0.8):
                v = np.array([AR.avg(a=a, e=Cur.e, ideal=Cur.ideal, fit=fit)[0] for a in AS])
                best = AS[int(np.argmax(v))]
                me = max(v[1:4]) - max(v[0], v[4])
                out[(tn, fit)] = (best, me)
                cells.append(f"        {best:.1f}  {me:+.3f}")
            print(f"   {tn:10s} {Cur.ideal:5.2f} {Cur.e:4.2f} {V1.ALPHA:5.2f} | " + " | ".join(cells))
    return out


def section_strength():
    print("\n5. DOSE: the temperament bundles at half and double strength (durability 'lasts'; same seeds as section 1).")
    print("   Each cell: effect at strength 0.5 / 1 / 2. A sign change between strengths marks a threshold.")
    print(f"   {'test':58s}" + "".join(f"{n:>27s}" for n in NAMES[1:]))
    with DU.variant(DU.VARIANTS["lasts"]):
        for name, _, f in TESTS:
            row = []
            for tn in NAMES[1:]:
                vals = []
                for k in (0.5, 1.0, 2.0):
                    with temperament(tn, k):
                        vals.append(f(nseeds(name)).mean())
                row.append("/".join(f"{x:+.2f}" for x in vals))
            print(f"   {name:58s}" + "".join(f"{c:>27s}" for c in row))


# ------------------------------------------------------------ robustness
NW = int(os.environ.get("HX_WORLDS", 20))
ROB_SEEDS = 4


def module_of(name):
    return (FO.P, FO.KEYS) if name.startswith("F13") else (DB.P, DB.KEYS) if name.startswith("F14") else (SI.P, SI.ROB_KEYS)


def section_robust():
    print(f"\n6. ROBUSTNESS: {NW} worlds, each module's invented parameters redrawn within 3x (hx_stats.perturbed),")
    print(f"   {ROB_SEEDS} seeds each, durability 'lasts'; the temperament is applied on top of the redrawn world.")
    print("   Cell: share of worlds where the advice holds (effect > 0), ties in brackets.")
    print(f"   {'test':58s}" + "".join(f"{n:>11s}" for n in NAMES))
    out = {}
    with DU.variant(DU.VARIANTS["lasts"]):
        for i, (name, _, f) in enumerate(TESTS):
            P, keys = module_of(name)
            row = []
            for tn in NAMES:
                rng = np.random.default_rng(700 + (0 if P is FO.P else 1 if P is SI.P else 2))  # same worlds per module
                vals = []
                for _ in range(NW):
                    with ST.perturbed(P, rng, keys, 3.0):
                        if P is SI.P:
                            P["R_HI"] = max(P["R_HI"], P["R_LO"])
                        with temperament(tn):
                            vals.append(float(f(ROB_SEEDS).mean()))
                v = np.array(vals)
                out[(name, tn)] = v
                tie = np.mean(np.abs(v) < 1e-12)
                row.append(f"{100 * np.mean(v > 1e-12):3.0f}%" + (f" ({100 * tie:.0f})" if tie else "     "))
            print(f"   {name:58s}" + "".join(f"{c:>11s}" for c in row))
    return out


# ------------------------------------------------------------ which part of a bundle does it (argument "parts")
PARTS = {
    "neophobic": [("dislike only (L0, SLOPE)", dict(L0=1.5, SLOPE=1.4)),
                  ("bar to try only (ADOPT)", dict(ADOPT=0.2)),
                  ("distress only (s)", dict(s=0.3))],
    "seeker": [("faster wear only (WEAR)", dict(WEAR=1.5)),
               ("search only (SRCH, look)", dict(SRCH=2.0, look="mixed")),
               ("milder dislike only (L0, SLOPE, ADOPT, P0)", dict(L0=0.8, SLOPE=0.85, ADOPT=-0.1, P0=0.75))],
}
PART_TESTS = {"neophobic": [0, 1, 2], "seeker": [4, 5, 6, 7, 9]}


def section_parts():
    print("\n7. WHICH PART OF THE BUNDLE DOES IT? Each part of a bundle alone, at strength 1 and 2 (durability 'lasts';")
    print("   seeds as section 1). Cell: effect at strength 1 / 2.")
    with DU.variant(DU.VARIANTS["lasts"]):
        for tn, parts in PARTS.items():
            print(f"\n   {tn}")
            print(f"   {'test':58s}" + "".join(f"{lab[:30]:>32s}" for lab, _ in [("whole bundle", None)] + parts))
            for ti in PART_TESTS[tn]:
                name, _, f = TESTS[ti]
                row = []
                for lab, bundle in [("whole bundle", TEMPS[tn])] + parts:
                    TEMPS["_part"] = bundle
                    vals = []
                    for k in (1.0, 2.0):
                        with temperament("_part", k):
                            vals.append(f(nseeds(name)).mean())
                    row.append("/".join(f"{x:+.2f}" for x in vals))
                TEMPS.pop("_part", None)
                print(f"   {name:58s}" + "".join(f"{c:>32s}" for c in row))


def section_effort():
    print("\n8. SEARCH EFFORT BY POLICY (hx_search_inner world, durability 'lasts', 20 seeds): LIKED / share of time")
    print("   searching / whole-life pleasure. The schedule runs full sessions (8 looks), so its share differs.")
    pols = [("schedule", {}), ("steady", {}), ("pleasure_mvt", {}), ("pleasure", {}), ("growth", {})]
    print(f"   {'':16s}" + "".join(f"{p + (' (habit)' if p == 'steady' else ''):>26s}" for p, _ in pols))
    with DU.variant(DU.VARIANTS["lasts"]):
        for tn in NAMES:
            for k in ((1.0, 2.0) if tn == "seeker" else (1.0,)):
                with temperament(tn, k):
                    row = [f"{si(p, 'liked', 20, **kw).mean():5.1f} / {si(p, 'search', 20, **kw).mean():5.1%} / "
                           f"{si(p, 'pl', 20, **kw).mean():+.2f}" for p, kw in pols]
                print(f"   {tn + (' x2' if k == 2 else ''):16s}" + "".join(f"{c:>26s}" for c in row))


if __name__ == "__main__" and sys.argv[1:] == ["parts"]:
    print(__doc__.split("\n")[0] + " (parts 7 and 8: which part of a bundle does it; search effort by policy)")
    section_parts()
    section_effort()
    sys.exit()

if __name__ == "__main__":
    T0 = time.time()
    print(__doc__.split("\n")[0])
    print("Temperament bundles (multipliers on defaults unless noted; all sizes [assumed]):")
    for tn, t in TEMPS.items():
        print(f"   {tn:10s} " + (", ".join(f"{k}={v}" for k, v in t.items()) or "repo defaults"))
    section_main()
    section_levels()
    section_tries()
    section_arousal()
    section_strength()
    section_robust()
    print(f"\n(total {time.time() - T0:.0f} s)")
