"""Does digestion have a budget? Depth versus breadth when learned capital costs upkeep.

The acquired-taste mechanism of hx_acquired_taste.py is reused unchanged: each source has
complexity K, learning ("digestion", consumption) capital S, fast freshness h and slow novelty m;
a use gives  v = l0 + A_K (1 - exp(-S/sig_K)) h m  and then S += 1, h *= 1 - a_K, m *= 1 - d_K.
New here, all [assumed]:
  forgetting   capital not used this slot decays: S *= 1 - LAM0
  budget       keeping capital costs upkeep from a fixed capacity CAP. With load L over CAP, every
               capital decays faster: S *= 1 - min(0.5, LAMB (L/CAP - 1)) per slot. Two readings
               of what the capacity counts (the model cannot pick one):
                 units   L = sum_i S_i                     (each unit of skill costs the same)
                 skills  L = sum_i (1 - exp(-S_i/S_SKILL)) (each skill held costs about 1, however
                         deep: the "few prey types" reading of Tinker, Mangel & Estes 2009)
  loss risk    (second draft, on by default) each source is lost w.p. Q per slot and replaced by
               an unlearned one of the same complexity (capital, freshness, novelty reset); grief
               GRIEF * (its share of recent pleasure)^2 is added to suffering D, which fades at FADE;
               value per slot = pleasure - LAM * D. Convex grief as in hx_model.expected_grief and
               hx_broad_social_vs_solo (GRIEF=10, FADE=0.05, LAM=1.5 from the latter, per slot here).
Motivation: in Tinker et al.'s model, foragers can keep complex handling skills for only a few
prey types, which favours specialization. That is a model assumption there, not a measurement.

Portfolios get equal time: a fixed rotation (round robin) over n sources of complexity K, all
starting unliked-neutral (l0 = 0, S = 0). "Depth" = higher K (higher ceiling, slower satiation,
more capital needed to reach it); "breadth" = more sources. Long-run pleasure = mean experienced
value per slot (pleasure minus weighted grief) over the second half of the horizon.

The README says depth and breadth are "the same move at different scales". Tests here:
  (1) best portfolio with and without a budget;
  (2) do they compete? interaction  I = V(nH,KH) - V(nL,KH) - V(nH,KL) + V(nL,KL);
      I < 0 means adding breadth is worth less when sources are deep (substitutes, rivals);
  (3) does a budget hit deep-few and shallow-many equally? If "same move" held under a budget,
      their ratio would not move.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hx_acquired_taste as AT  # noqa: E402
import hx_stats as ST  # noqa: E402

P = dict(
    RHO=AT.RHO, EPS=AT.EPS,
    H=3000.0,        # horizon, slots [assumed]
    LAM0=0.002,      # forgetting of unused capital per slot [assumed]
    LAMB=0.02,       # extra decay per unit of relative overload [assumed]
    CAP_U=40.0,      # units budget: total capital that can be kept without overload [assumed]
    CAP_N=3.0,       # skills budget: number of skills that can be kept ("a few prey types") [assumed]
    S_SKILL=5.0,     # capital at which a skill counts as about two-thirds held [assumed]
    Q=0.001,         # loss risk: chance per slot that each favourite is lost [assumed]
    GRIEF=10.0,      # grief = GRIEF * (share of pleasure the lost source carried)^2 (hx_broad_social_vs_solo)
    FADE=0.05,       # grief (suffering) fades per slot (hx_broad_social_vs_solo fade)
    LAM=1.5,         # suffering weight (hx_broad_social_vs_solo LAM)
    SHARE=0.01,      # rate of the running average of each source's pleasure, used for its share [assumed]
)
LOSS = True          # loss risk on by default (second draft); LOSS=False reproduces the first draft


def run(Ks, budget=None, l0=0.0, H=None, seed=0, loss=None):
    """Round robin over sources with complexities Ks. budget in (None, 'units', 'skills').
    With loss risk, each source is lost w.p. Q per slot and replaced by a new, unlearned source of
    the same complexity; grief GRIEF * share^2 adds to suffering D, which fades at FADE.
    Value per slot = pleasure - LAM * D."""
    loss = LOSS if loss is None else loss
    rng = np.random.default_rng(seed)
    Ks = np.asarray(Ks, float)
    n = len(Ks)
    A, sig, a, d = np.array([AT.params(k) for k in Ks]).T
    S, h, m = np.zeros(n), np.ones(n), np.ones(n)
    H = int(H or P["H"])
    rh, rm = np.exp(-P["RHO"]), np.exp(-P["EPS"])
    vals = np.empty(H)
    ema, D = np.zeros(n), 0.0
    keep0 = 1 - P["LAM0"]
    for t in range(H):
        i = t % n
        S[i] += 1
        h[i] *= 1 - a[i]
        m[i] *= 1 - d[i]
        y = l0 + A[i] * (1 - np.exp(-S[i] / sig[i])) * h[i] * m[i]
        ema *= 1 - P["SHARE"]
        ema[i] += P["SHARE"] * n * y            # per-slot pleasure attributable to i (used 1 in n slots)
        vals[t] = y - P["LAM"] * D
        D *= 1 - P["FADE"]
        if loss:
            for j in np.where(rng.random(n) < P["Q"])[0]:
                pos = np.maximum(ema, 0)
                share = pos[j] / pos.sum() if pos.sum() > 0 else 1.0 / n
                D += P["GRIEF"] * share ** 2
                S[j], h[j], m[j], ema[j] = 0.0, 1.0, 1.0, 0.0
        rest = np.arange(n) != i
        h[rest] = 1 - (1 - h[rest]) * rh
        m[rest] = 1 - (1 - m[rest]) * rm
        S[rest] *= keep0
        if budget:
            L = S.sum() / P["CAP_U"] if budget == "units" else (1 - np.exp(-S / P["S_SKILL"])).sum() / P["CAP_N"]
            if L > 1:
                S *= 1 - min(0.5, P["LAMB"] * (L - 1))
    return dict(late=vals[H // 2:].mean(), pl=vals.mean(), S=S)


SEEDS = 6


def V(Ks, budget=None, seeds=None, loss=None):
    lo = LOSS if loss is None else loss
    k = 1 if not lo else (seeds or SEEDS)
    return np.mean([run(Ks, budget, seed=sd, loss=lo)["late"] for sd in range(k)])


PORTS = {
    "shallow-many (8 x K=1)": [1] * 8,
    "shallow-some (4 x K=1)": [1] * 4,
    "deep-few (2 x K=8)": [8] * 2,
    "deep-three (3 x K=8)": [8] * 3,
    "mix (1 x K=8 + 4 x K=1)": [8] + [1] * 4,
    "mix (2 x K=8 + 4 x K=1)": [8, 8] + [1] * 4,
    "mix (2 x K=8 + 2 x K=1)": [8, 8, 1, 1],
    "mix (3 x K=8 + 3 x K=1)": [8] * 3 + [1] * 3,
}
PURE_DEEP = ["deep-few (2 x K=8)", "deep-three (3 x K=8)"]
MIXES = [k for k in PORTS if k.startswith("mix")]
NS = [1, 2, 3, 4, 6, 8, 12]
KS = [0.5, 1, 2, 4, 8, 16]
BUDGETS = [None, "units", "skills"]
BNAME = {None: "no budget", "units": "budget: units", "skills": "budget: skills"}


def grid(budget):
    return np.array([[V([k] * n, budget) for k in KS] for n in NS])


def interaction(budget, nL=2, nH=8, kL=1, kH=8):
    return V([kH] * nH, budget) - V([kH] * nL, budget) - V([kL] * nH, budget) + V([kL] * nL, budget)


def ratio(budget):
    return V([8] * 2, budget) / V([1] * 8, budget)


def mix_vs_depth(budget, seeds=None):
    """Best mix minus best pure-depth portfolio (> 0: some mix beats pure depth)."""
    return (max(V(PORTS[k], budget, seeds) for k in MIXES) - max(V(PORTS[k], budget, seeds) for k in PURE_DEEP))


def mix_vs_all(budget, seeds=None):
    """Best mix minus best pure portfolio of either kind (> 0: a mix is the best portfolio)."""
    pure = [k for k in PORTS if not k.startswith("mix")]
    return max(V(PORTS[k], budget, seeds) for k in MIXES) - max(V(PORTS[k], budget, seeds) for k in pure)


KEYS = ["H", "LAM0", "LAMB", "CAP_U", "CAP_N", "S_SKILL", "RHO", "EPS", "Q", "GRIEF", "FADE", "SHARE"]

if __name__ == "__main__":
    print(__doc__.split("\n")[0])
    print(f"Acquired-taste fit reused: A1={AT.A1:.2f} s1={AT.S1:.2f} a0={AT.A0:.3f}")
    print("Invented parameters:", ", ".join(f"{k}={v:g}" for k, v in P.items()))
    print("K -> ceiling A_K, capital scale sig_K: " + "  ".join(
        f"K={k}: {AT.params(k)[0]:.2f}, {AT.params(k)[1]:.1f}" for k in KS))
    print(f"Loss risk on (second draft): each source lost w.p. Q per slot, grief convex in its share; "
          f"means over {SEEDS} seeds. 'no loss' columns reproduce the first draft.")

    print("\n1. Named portfolios, equal time (round robin): long-run value per slot (pleasure - LAM * grief)")
    print("   " + " " * 26 + "".join(f"{BNAME[b]:>16s}" for b in BUDGETS) + " |" +
          "".join(f"{'no loss, ' + BNAME[b].replace('budget: ', ''):>20s}" for b in BUDGETS))
    for name, Ks in PORTS.items():
        print(f"   {name:26s}" + "".join(f"{V(Ks, b):16.3f}" for b in BUDGETS) + " |" +
              "".join(f"{V(Ks, b, loss=False):20.3f}" for b in BUDGETS))
    for lo in [True, False]:
        for b in BUDGETS:
            sc = {k: V(Ks, b, loss=lo) for k, Ks in PORTS.items()}
            print(f"   best named portfolio, {BNAME[b]}{'' if lo else ', no loss'}: {max(sc, key=sc.get)}")

    print("\n2. Grid: n sources (rows) x complexity K (columns), long-run value, loss risk on")
    for b in BUDGETS:
        g = grid(b)
        i, j = np.unravel_index(np.argmax(g), g.shape)
        print(f"  {BNAME[b]}: best n={NS[i]}, K={KS[j]} ({g[i, j]:.3f})")
        print("     n\\K " + " ".join(f"{k:6g}" for k in KS))
        for r, n in enumerate(NS):
            print(f"     {n:3d} " + " ".join(f"{x:6.3f}" for x in g[r]))
        best_n = [NS[int(np.argmax(g[:, c]))] for c in range(len(KS))]
        print("     best n for each K: " + " ".join(f"K={k}:{bn}" for k, bn in zip(KS, best_n)))

    print("\n3. Do depth and breadth compete? I = V(8 deep) - V(2 deep) - V(8 shallow) + V(2 shallow)")
    print("   (deep K=8, shallow K=1; I < 0: breadth is worth less when sources are deep)")
    for lo in [True, False]:
        LOSS = lo
        for b in BUDGETS:
            print(f"   {'loss' if lo else 'no loss':7s} {BNAME[b]:15s} I = {interaction(b):+.3f}   breadth gain when deep "
                  f"{V([8]*8, b) - V([8]*2, b):+.3f}, when shallow {V([1]*8, b) - V([1]*2, b):+.3f}")
    LOSS = True

    print("\n4. Does a budget treat deep-few and shallow-many alike? ratio V(2 x K=8) / V(8 x K=1), loss on")
    for b in BUDGETS:
        print(f"   {BNAME[b]:15s} {ratio(b):.3f}")

    print("\n5. Loss risk Q and grief size: value of pure depth, pure breadth and the mixes (skills budget / none)")
    oq, og = P["Q"], P["GRIEF"]
    for q, gr in [(0.0, 10), (0.001, 10), (0.002, 10), (0.004, 10), (0.001, 40), (0.004, 40), (0.01, 40)]:
        P["Q"], P["GRIEF"] = q, gr
        for b in [None, "skills"]:
            sc = {k: V(Ks, b, loss=q > 0) for k, Ks in PORTS.items()}
            best = max(sc, key=sc.get)
            bm = max(MIXES, key=sc.get)
            print(f"   Q={q:.3f} GRIEF={gr:2d} {BNAME[b]:15s} best {best:26s} best mix {sc[bm]:+.3f}"
                  f" vs best pure depth {max(sc[k] for k in PURE_DEEP):+.3f} vs shallow-many {sc['shallow-many (8 x K=1)']:+.3f}")
    P["Q"], P["GRIEF"] = oq, og

    print("\n6. Budget tightness (skills budget CAP_N; units budget CAP_U), loss on: best named portfolio")
    for key, vals in [("CAP_N", [1, 2, 3, 5, 8]), ("CAP_U", [10, 20, 40, 80, 160])]:
        old = P[key]
        b = "skills" if key == "CAP_N" else "units"
        for v in vals:
            P[key] = v
            sc = {k: V(Ks, b) for k, Ks in PORTS.items()}
            best = max(sc, key=sc.get)
            print(f"   {key}={v:4g}: best {best:26s} deep-few {sc['deep-few (2 x K=8)']:.3f}  "
                  f"shallow-many {sc['shallow-many (8 x K=1)']:.3f}  mix(1+4) {sc['mix (1 x K=8 + 4 x K=1)']:.3f}")
        P[key] = old

    print("\n7. Robustness: invented parameters (including Q, GRIEF, FADE) redrawn log-uniformly within 3x;")
    print("   loss on unless marked; 3 seeds per world. Redrawn:", ", ".join(KEYS), "(acquired-taste fit and LAM fixed)")
    SEEDS = 3

    def nl(f):
        def g():
            global LOSS
            LOSS = False
            try:
                return f()
            finally:
                LOSS = True
        return g
    tests = [
        ("no budget: depth and breadth compete (I < 0)", lambda: -interaction(None)),
        ("units budget: depth and breadth compete (I < 0)", lambda: -interaction("units")),
        ("skills budget: depth and breadth compete (I < 0)", lambda: -interaction("skills")),
        ("units budget: competition stronger than no budget", lambda: interaction(None) - interaction("units")),
        ("skills budget: competition stronger than no budget", lambda: interaction(None) - interaction("skills")),
        ("NO LOSS, units budget: depth and breadth compete", nl(lambda: -interaction("units"))),
        ("NO LOSS, skills budget: depth and breadth compete", nl(lambda: -interaction("skills"))),
        ("units budget shifts the deep/shallow ratio toward deep", lambda: ratio("units") - ratio(None)),
        ("skills budget shifts the deep/shallow ratio toward deep", lambda: ratio("skills") - ratio(None)),
        ("deep-few beats shallow-many, no budget", lambda: V([8] * 2) - V([1] * 8)),
        ("deep-few beats shallow-many, skills budget", lambda: V([8] * 2, "skills") - V([1] * 8, "skills")),
        ("a mix beats pure depth, no budget", lambda: mix_vs_depth(None)),
        ("a mix beats pure depth, skills budget", lambda: mix_vs_depth("skills")),
        ("a mix beats pure depth, units budget", lambda: mix_vs_depth("units")),
        ("a mix is the best portfolio overall, no budget", lambda: mix_vs_all(None)),
        ("a mix is the best portfolio overall, skills budget", lambda: mix_vs_all("skills")),
    ]
    for i, (name, f) in enumerate(tests):
        r = ST.sweep(P, f, KEYS, draws=40, seed=i)
        print(f"   {name:56s} median {r['median']:+.3f}, middle half {r['q1']:+.3f} to {r['q3']:+.3f},"
              f" holds in {100 * r['pos']:.0f}% of {r['n']} worlds")
