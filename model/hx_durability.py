"""Durability decoupled from complexity: which conclusions need "complex tastes last longer"?

Why. README finding 6 says complex things "take longer to like but last much longer". The research
note on learnability rates "complexity = slower but lasting" MIXED: Hargreaves 1984
found liking rise then fall with repetition (and avant-garde jazz stayed disliked); Madison &
Schioelde 2017 found steady rises at every complexity level; nothing establishes that complex
acquisitions last longer. In the repo the claim is not a result but an input:
    hx_acquired_taste.params:  a_K = a0 / (1 + K)   (satiation of freshness h per use)
                               d_K = a_K / 5        (wear of slow novelty m per use)
so a K = 8 source wears 9x more slowly than a K = 0 one. Every script that reuses params()
inherits it.

Here durability D is a separate parameter of a source, a = a0 / D, d = a / 5 [assumed: d/a = 5 kept],
and three variants say how D relates to complexity (D = (1 + K)^beta):
    lasts  beta = +1   D = 1 + K        complex lasts longer (the repo's current form, reproduced exactly)
    equal  beta =  0   D = 1            durability independent of complexity
    wears  beta = -1   D = 1 / (1 + K)  complex wears out faster (expert boredom) [assumed mirror image]
params(K, D=...) also takes D directly, so a source's durability can be set with no reference to K.

Calibration. Each variant is refitted (A1, s1, a0) to the same Szpunar et al. 2004 points that
hx_acquired_taste.calibrate uses, so every variant is equally anchored to the data ("refit", the
default). A second mode, "anchor", keeps the repo's fit and pins every variant's wear rate at the
calibration's complexity K = 2 (D = 3^(1-beta) (1+K)^beta): it changes the ordering of durability
without changing its overall level. Learning (A_K ceiling, sig_K slowness) is untouched in both.

Rerun, compactly, by importing the existing scripts and swapping AT.params (they all look it up at
call time): finding 6 (hx_acquired_taste: spacing, distress, complexity), finding 7
(hx_adaptation_ladder: skill vs purchase; there durability of a skill is its satiety rate ALPHA,
mapped [assumed] to skill/sensory = 2/3, 1, 3/2), finding 13 (hx_foraging A vs B, rerun with a
LIKED metric, the loop copied from hx_foraging.run and checked to reproduce it), finding 14
(hx_digestion_budget) and the drift model (hx_drift A vs B vs T).

LIKED (foraging): a candidate is LIKED if it was used at least MINU = 10 times in the last third and
its mean experienced value there (wear and switch cost included) was above THR = 0.3, as in hx_drift.
The old "acquired" metric uses fresh liking l0 + G(S), which ignores h and m, so it is blind to
durability by construction.

Robustness: 20 worlds, the invented parameters of each script redrawn log-uniformly within 3x
(hx_stats.sweep); the same 20 worlds for every variant; the acquired-taste fit held fixed per variant.
"""
import contextlib
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hx_acquired_taste as AT  # noqa: E402
import hx_stats as ST  # noqa: E402
import hx_foraging as FO  # noqa: E402
import hx_digestion_budget as DB  # noqa: E402
import hx_adaptation_ladder as LAD  # noqa: E402
import hx_drift as DR  # noqa: E402

VARIANTS = {"lasts": 1.0, "equal": 0.0, "wears": -1.0}
BETAS = [1.0, 0.5, 0.0, -0.5, -1.0]
ORIG = dict(params=AT.params, A1=AT.A1, S1=AT.S1, A0=AT.A0, RHO=AT.RHO, EPS=AT.EPS)
K_ANCHOR = 2.0          # "anchor" mode: all variants share the repo's wear rate at K = 2 (Szpunar orchestral)
DRAWS = 20              # robustness worlds per test
A_CAP = 0.9             # satiation per use capped (as in the calibration bounds) [assumed]


def durability(K, beta, mode="refit"):
    """D(K) for a variant. refit: D = (1+K)^beta. anchor: equal to the repo's D at K = K_ANCHOR."""
    if mode == "anchor":
        return (1 + K_ANCHOR) ** (1 - beta) * (1 + K) ** beta
    return (1 + K) ** beta


def make_params(beta, mode="refit"):
    def params(K, gain=1.0, D=None):
        D = durability(K, beta, mode) if D is None else D
        a = min(A_CAP, AT.A0 / D)
        return gain * AT.A1 * K / (1 + K), AT.S1 * (1 + K), a, a / 5
    return params


FITS = {}


def fit(beta):
    """Refit A1, s1, a0 to Szpunar et al. 2004 under durability exponent beta (cached)."""
    if beta not in FITS:
        old = (AT.params, AT.A1, AT.S1, AT.A0)
        AT.params = make_params(beta)
        rmse = AT.calibrate()
        FITS[beta] = (AT.A1, AT.S1, AT.A0, rmse)
        AT.params, AT.A1, AT.S1, AT.A0 = old
    return FITS[beta]


@contextlib.contextmanager
def variant(beta, mode="refit"):
    old = (AT.params, AT.A1, AT.S1, AT.A0)
    if mode == "refit":
        AT.A1, AT.S1, AT.A0, _ = fit(beta)
    else:
        AT.A1, AT.S1, AT.A0 = ORIG["A1"], ORIG["S1"], ORIG["A0"]
    AT.params = make_params(beta, mode)
    try:
        yield
    finally:
        AT.params, AT.A1, AT.S1, AT.A0 = old


def sweep(P, f, keys, seed):
    return ST.sweep(P, f, keys, draws=DRAWS, seed=seed)


def fmt_sw(r):
    v = r["vals"]
    return (f"{100 * r['pos']:3.0f}% (tie {100 * np.mean(v == 0):2.0f}%) med {r['median']:+.3g}"
            f" [{r['q1']:+.3g},{r['q3']:+.3g}]")


def robust_table(tests, P, keys, setup=None):
    """tests: [(name, f)]. Runs each test in the same 20 worlds under each variant."""
    print(f"   {'test (holds = share of worlds > 0)':58s}" + "".join(f" | {v:38s}" for v in VARIANTS))
    out = {}
    for i, (name, f) in enumerate(tests):
        cells = []
        for vn, b in VARIANTS.items():
            with variant(b):
                r = sweep(P, f, keys, seed=100 + i)
            out[(name, vn)] = r
            cells.append(fmt_sw(r))
        print(f"   {name:58s}" + "".join(f" | {c:38s}" for c in cells))
    return out


# ============================================================ finding 6: acquired-taste curve
P6 = dict(RHO=AT.RHO, EPS=AT.EPS,   # recovery of freshness / novelty per slot (repo values) [assumed]
          L0=0.5,                    # depth of the initial dislike |l0| [assumed]
          K=2.0,                     # complexity of the target (Szpunar orchestral) [assumed]
          O=0.5,                     # outside option per slot [assumed]
          GAP=3.0,                   # "every few days" spacing [assumed]
          KLO=1.0, KHI=8.0)          # simple vs complex contrast [assumed]
GAPS = [0, 1, 2, 3, 5, 8, 12, 20, 40]


@contextlib.contextmanager
def at_rates():
    o = (AT.RHO, AT.EPS)
    AT.RHO, AT.EPS = P6["RHO"], P6["EPS"]
    try:
        yield
    finally:
        AT.RHO, AT.EPS = o


def life(K, gap, N=600):
    v = AT.stream(K, 0.0, gap, N)
    return dict(peak_n=int(np.argmax(v)) + 1, peak=v.max(), v600=v[-1], keep=v[-1] / v.max(), cum=v.sum())


def f6_tests():
    g = lambda: int(round(P6["GAP"]))  # noqa: E731

    def best_gap():
        with at_rates():
            r = [AT.avg_rate(P6["K"], -P6["L0"], gp, P6["O"])[0] for gp in GAPS]
        return GAPS[int(np.argmax(r))]                # the best gap; > 0 iff not massed

    def spaced_vs_massed():
        with at_rates():
            return AT.avg_rate(P6["K"], -P6["L0"], g(), P6["O"])[0] - AT.avg_rate(P6["K"], -P6["L0"], 0, P6["O"])[0]

    def pacq_spaced():
        with at_rates():
            return AT.p_acquire(P6["K"], -P6["L0"], g(), 0)[0] - AT.p_acquire(P6["K"], -P6["L0"], 0, 0)[0]

    def pacq_calm():
        with at_rates():
            return (AT.p_acquire(P6["K"], -P6["L0"], g(), 0, stress_gain=0.5)[0]
                    - AT.p_acquire(P6["K"], -P6["L0"], g(), 0.5, stress_gain=0.5)[0])

    def keep():
        with at_rates():
            return life(P6["KHI"], g())["keep"] - life(P6["KLO"], g())["keep"]

    def cum():
        with at_rates():
            return life(P6["KHI"], g())["cum"] - life(P6["KLO"], g())["cum"]

    def late():
        with at_rates():
            return life(P6["KHI"], g())["v600"] - life(P6["KLO"], g())["v600"]

    def slower():
        with at_rates():
            return life(P6["KHI"], g())["peak_n"] - life(P6["KLO"], g())["peak_n"]
    return [
        ("6a best gap (value shown) >= 1, i.e. not massed", best_gap),
        ("6a spaced (gap 3) beats massed, avg pleasure/slot", spaced_vs_massed),
        ("6a P(acquire) spaced > massed", pacq_spaced),
        ("6b distress (s=.5) lowers P(acquire)", pacq_calm),
        ("6c complex takes longer to peak (KHI vs KLO)", slower),
        ("6c complex keeps more of its peak after 600 uses", keep),
        ("6c complex liked more at the 600th use", late),
        ("6c complex gives more total liking over 600 uses", cum),
    ]


def section_f6():
    print("\n2. Finding 6 (hx_acquired_taste), defaults: K=2, l0=-0.5, o=0.5")
    print(f"   {'':8s} {'best gap':>8s} {'rate g0':>8s} {'rate g3':>8s} {'v* g0':>7s} {'v* g3':>7s}"
          f" {'P(acq) g0':>9s} {'g3':>5s} {'g3,s=.5':>8s} | complexity, l0=0, gap 3: peak n / v@600 / kept / cum600")
    for vn, b in VARIANTS.items():
        with variant(b):
            rates = [AT.avg_rate(2, -0.5, gp, 0.5)[0] for gp in GAPS]
            st = lambda gp: -0.5 + AT.params(2)[0] * AT.steady(2, gp)  # noqa: E731
            pa = [AT.p_acquire(2, -0.5, gp, s, stress_gain=0.5)[0] for gp, s in [(0, 0), (3, 0), (3, 0.5)]]
            cx = "  ".join(f"K={K}: {life(K, 3)['peak_n']:3d}/{life(K, 3)['v600']:.2f}/{life(K, 3)['keep']:.0%}/"
                           f"{life(K, 3)['cum']:4.0f}" for K in [0.5, 1, 8])
            print(f"   {vn:8s} {GAPS[int(np.argmax(rates))]:8d} {rates[0]:+8.3f} {rates[3]:+8.3f} {st(0):+7.2f} {st(3):+7.2f}"
                  f" {pa[0]:9.2f} {pa[1]:5.2f} {pa[2]:8.2f} | {cx}")
    print("   ratio K=8 / K=0.5 total liking over 600 uses (the 'about 6x' in docs/assumptions.md):")
    for vn, b in VARIANTS.items():
        with variant(b):
            print(f"     {vn:6s} {life(8, 3)['cum'] / life(0.5, 3)['cum']:.1f}x   (anchor mode: ", end="")
        with variant(b, "anchor"):
            print(f"{life(8, 3)['cum'] / life(0.5, 3)['cum']:.1f}x)")
    print("   Robustness (redrawn: RHO, EPS, L0, K, O, GAP, KLO, KHI):")
    robust_table(f6_tests(), P6, list(P6))


# ============================================================ finding 7: adaptation ladder
P7 = dict(K_REF=LAD.K_REF, REC=LAD.REC, SPILL=LAD.SPILL, LOSS=LAD.LOSS,
          PHI_MAT=0.9, PHI_SKILL=0.15, PHI_SENS=0.5, PHI_SOC=0.2, PHI_SENSIT=0.2,   # E7 calibrated, varied activity
          ALPHA_SENS=0.30, ALPHA_SOC=0.20, ALPHA_SENSIT=0.15)
SKILL_RATIO = {"lasts": 2 / 3, "equal": 1.0, "wears": 1.5}   # skill satiety / sensory satiety [assumed mapping]
RATIO_OF_BETA = {1.0: 2 / 3, 0.0: 1.0, -1.0: 1.5}
SEEDS7 = 20
K7 = [k for k in P7 if not k.startswith("PHI")]   # invented keys; PHI is calibrated (adaptation_by_domain.md)


@contextlib.contextmanager
def ladder(ratio):
    old = dict(K_REF=LAD.K_REF, REC=LAD.REC, SPILL=LAD.SPILL, LOSS=LAD.LOSS, ALPHA=LAD.ALPHA)
    LAD.K_REF, LAD.REC, LAD.SPILL, LAD.LOSS = P7["K_REF"], P7["REC"], P7["SPILL"], P7["LOSS"]
    LAD.ALPHA = dict(LAD.ALPHA, sensory=P7["ALPHA_SENS"], social=P7["ALPHA_SOC"], sensitizing=P7["ALPHA_SENSIT"],
                     skill=min(0.95, ratio * P7["ALPHA_SENS"]))
    try:
        yield dict(material=P7["PHI_MAT"], skill=P7["PHI_SKILL"], sensory=P7["PHI_SENS"],
                   social=P7["PHI_SOC"], sensitizing=P7["PHI_SENSIT"])
    finally:
        for k, v in old.items():
            setattr(LAD, k, v)


def gains7(ratio, kinds=("material", "skill"), seeds=SEEDS7):
    with ladder(ratio) as phi:
        out = {}
        base = [LAD.run(s, phi=phi)[0] for s in range(seeds)]
        for k in kinds:
            d = np.array([LAD.run(s, add=k, phi=phi)[0] - base[s] for s in range(seeds)])
            out[k] = (d[:, 100:200].mean(), d[:, 300:400].mean())
    return out


def section_f7():
    print("\n3. Finding 7 (hx_adaptation_ladder, E7 calibrated phi, social as varied activity)")
    print("   durability of a skill = its satiety per use ALPHA_skill = ratio x ALPHA_sensory (0.30) [assumed mapping]")
    print(f"   {'variant':8s} {'ratio':>6s}  gain early/late: material      skill     sensory   | retention skill - material")
    for vn, ratio in SKILL_RATIO.items():
        g = gains7(ratio, ("material", "skill", "sensory"))
        ret = (g["skill"][1] - g["skill"][0]) - (g["material"][1] - g["material"][0])
        print(f"   {vn:8s} {ratio:6.2f}  " + "  ".join(f"{g[k][0]:+.2f}/{g[k][1]:+.2f}" for k in ("material", "skill", "sensory"))
              + f"   | {ret:+.3f}")
    print("   stress row: 'wears' plus skills adapting like sensory goods (PHI_SKILL 0.15 -> 0.5):")
    old = P7["PHI_SKILL"]
    P7["PHI_SKILL"] = 0.5
    g = gains7(1.5, ("material", "skill"))
    P7["PHI_SKILL"] = old
    print(f"   wears+phi {1.5:6.2f}  material {g['material'][0]:+.2f}/{g['material'][1]:+.2f}  skill "
          f"{g['skill'][0]:+.2f}/{g['skill'][1]:+.2f}")
    print("   Robustness (redrawn: K_REF, REC, SPILL, LOSS, ALPHA_*; calibrated PHI held fixed; 6 seeds per world):")

    def t_late(ratio):
        return lambda: (lambda g: g["skill"][1] - g["material"][1])(gains7(ratio, seeds=6))

    def t_ret(ratio):
        return lambda: (lambda g: (g["skill"][1] - g["skill"][0]) - (g["material"][1] - g["material"][0]))(
            gains7(ratio, seeds=6))
    print(f"   {'test (holds = share of worlds > 0)':58s}" + "".join(f" | {v:38s}" for v in VARIANTS))
    for i, (name, mk) in enumerate([("7 skill's late gain > purchase's late gain", t_late),
                                    ("7 skill retains its gain better than a purchase", t_ret)]):
        cells = [fmt_sw(sweep(P7, mk(SKILL_RATIO[vn]), K7, seed=200 + i)) for vn in VARIANTS]
        print(f"   {name:58s}" + "".join(f" | {c:38s}" for c in cells))


# ============================================================ finding 13: foraging with LIKED
THR, MINU = 0.3, 10   # LIKED threshold and minimum late uses (hx_drift convention) [assumed]


def forage(policy, F=None, s=0.0, seed=0, fm=None):
    """hx_foraging.run, copied, plus per-source tallies over the last third for LIKED."""
    P = FO.P
    fm = fm or FO.FEED_MODE
    K, l0, S = FO.habitat(seed)
    S = S.copy()
    n = len(K)
    par = np.array([AT.params(k) for k in K])
    A, sig, a, d = par.T
    A = A * (1 - P["SG"] * s)
    feed = F is not None
    if feed:
        fa = P["A_FEED"] if fm == "pure" else AT.A0
        A, sig = np.r_[A, F], np.r_[sig, 1e-9]
        a, d = np.r_[a, fa], np.r_[d, 0.0 if fm == "pure" else fa / 5]
        l0, S, K = np.r_[l0, 0.0], np.r_[S, 0.0], np.r_[K, 0.0]
        n += 1
    FAM, CAND = FO.FAM, FO.CAND
    cand = np.zeros(n, bool)
    cand[FAM:FAM + CAND] = True
    h, m = np.ones(n), np.ones(n)
    rng = np.random.default_rng(seed)
    H = int(P["H"])
    ntry, gap = max(1, int(round(P["N_TRY"]))), max(1, int(round(P["GAP"])))
    rh, rm = np.exp(-P["RHO"]), np.exp(-P["EPS"])
    tries = np.zeros(n, int)
    last = np.full(n, -10 ** 6)
    banned = np.zeros(n, bool)
    trial_open = cand.copy() if policy in "BC" else np.zeros(n, bool)
    if policy == "C":
        p_try = P["P0"] * (1 - s)
        for i in np.where(cand)[0]:
            if rng.random() > p_try:
                banned[i], trial_open[i] = True, False
    late_use = np.zeros(n, int)
    ln, lv = np.zeros(n), np.zeros(n)
    vals = np.empty(H)
    wanted = feed and fm == "wanted"
    fv, fw = (F if feed else 0.0), 0.0

    def predict():
        Sn = S + 1
        return l0 + A * (1 - np.exp(-Sn / sig)) * h * (1 - a) * m * (1 - d)

    cur, E = -1, None
    order = list(range(n))
    for t in range(H):
        if t < len(order):
            i = order[t]
        else:
            pred = predict()
            if wanted and rng.random() < P["PI"]:
                pred[-1] = P["SAL"] * (fv + fw)
            due = np.where(trial_open & (t - last >= gap))[0]
            if len(due):
                i = due[np.argmin(last[due])]
            else:
                ok = ~banned
                if ok[cur] and pred[cur] >= E:
                    i = cur
                else:
                    good = ok & (pred >= E)
                    pool = good if good.any() else ok
                    i = int(np.argmax(np.where(pool, pred, -np.inf)))
        S[i] += 1
        h[i] *= 1 - a[i]
        m[i] *= 1 - d[i]
        v = l0[i] + A[i] * (1 - np.exp(-S[i] / sig[i])) * h[i] * m[i]
        if i != cur and not (feed and i == n - 1):
            v -= P["SW"]
        vals[t] = v
        E = v if E is None else (E + (v - E) / (t + 1) if t < len(order) else E + P["EMA"] * (v - E))
        tries[i] += cand[i]
        last[i] = t
        if trial_open[i]:
            if policy == "C" and v + (P["SW"] if i != cur else 0) <= 0 and rng.random() > P["C0"] * (1 - s):
                trial_open[i], banned[i] = False, True
            elif tries[i] >= ntry:
                trial_open[i] = False
        if t >= 0.75 * H:
            late_use[i] += 1
        if t >= H - H // 3:
            ln[i] += 1
            lv[i] += v
        cur = i
        rec = np.ones(n, bool)
        rec[i] = False
        h[rec] = 1 - (1 - h[rec]) * rh
        m[rec] = 1 - (1 - m[rec]) * rm
        if feed and fm == "pure":
            m[-1] = 1.0
        if wanted:
            if i == n - 1:
                fv += P["ETA"] * (v - fv)
                fw += P["SENS"]
            fw *= 1 - P["WDECAY"]
    fresh = l0 + A * (1 - np.exp(-S / sig))
    meanv = np.where(ln > 0, lv / np.maximum(ln, 1), -np.inf)
    liked = cand & (ln >= MINU) & (meanv > THR)
    return dict(acq=int((cand & (fresh > 0) & (late_use > 0)).sum()), pl=vals.mean(), late=vals[-H // 3:].mean(),
                LIKED=int(liked.sum()), rested=float(np.mean((l0 + A * (1 - np.exp(-S / sig)) * m)[cand])))


def section_f13():
    print("\n4. Finding 13 (hx_foraging: A leave rule vs B committed returns vs C continue-prob), 20 seeds")
    ok = all(abs(forage(p, seed=sd)["late"] - FO.run(p, seed=sd)["late"]) < 1e-12 and
             forage(p, seed=sd)["acq"] == FO.run(p, seed=sd)["acq"] for p in "AB" for sd in range(3))
    print(f"   copied loop reproduces hx_foraging.run (A, B; 3 seeds; 'lasts' = repo): {ok}")
    print("   LIKED = candidate used >=10 times in the last third with mean experienced value > 0.3 (of 4);")
    print("   old = fresh-liked at the end and used late (blind to wear); rested = mean candidate l0 + G(S) m")
    print(f"   {'variant':7s} {'feed':5s} {'s':>4s} | {'A: old LIKED  late':>20s} | {'B: old LIKED  late':>20s} |"
          f" {'C: old LIKED':>13s} | B-A LIKED   B-A late (SE)")
    for vn, b, mode, conds in [(vn, b, mo, cs) for vn, b in VARIANTS.items()
                               for mo, cs in [("refit", [(None, 0.0), (1.0, 0.0), (None, 0.5)]), ("anchor", [(None, 0.0)])]]:
        if mode == "anchor" and b == 1.0:
            continue                                   # identical to the repo
        with variant(b, mode):
            for F, s in conds:
                r = {p: [forage(p, F=F, s=s, seed=sd) for sd in range(20)] for p in "ABC"}
                mu = {p: {k: np.mean([x[k] for x in r[p]]) for k in r[p][0]} for p in "ABC"}
                dl = np.array([y["late"] - x["late"] for x, y in zip(r["A"], r["B"])])
                dL = np.array([y["LIKED"] - x["LIKED"] for x, y in zip(r["A"], r["B"])])
                print(f"   {vn if mode == 'refit' else vn[:2] + '-anch':7s} {'none' if F is None else F:5} {s:4.2f} | {mu['A']['acq']:4.2f} {mu['A']['LIKED']:5.2f} "
                      f"{mu['A']['late']:+.3f} | {mu['B']['acq']:4.2f} {mu['B']['LIKED']:5.2f} {mu['B']['late']:+.3f} | "
                      f"{mu['C']['acq']:4.2f} {mu['C']['LIKED']:5.2f}  | {dL.mean():+.2f}±{dL.std(ddof=1) / np.sqrt(20):.2f}"
                      f"  {dl.mean():+.3f}±{dl.std(ddof=1) / np.sqrt(20):.3f}")
    print("   (xx-anch = anchor mode: the repo's fit; every variant's wear rate equals the repo's at K = 2)")
    print("   B's tries N (gap 4): LIKED / late pleasure, no feed, calm")
    old = FO.P["N_TRY"]
    for vn, b in VARIANTS.items():
        with variant(b):
            row = []
            for N in [3, 6, 12, 24]:
                FO.P["N_TRY"] = N
                rs = [forage("B", seed=sd) for sd in range(20)]
                row.append(f"N={N}: {np.mean([x['LIKED'] for x in rs]):.2f}/{np.mean([x['late'] for x in rs]):+.3f}")
            FO.P["N_TRY"] = old
            print(f"   {vn:7s} " + "  ".join(row))
    print("   Robustness (redrawn: hx_foraging KEYS; 4 seeds per world):")

    def d(pa, pb, key, **kw):
        return lambda: np.mean([forage(pb, seed=sd, **kw)[key] - forage(pa, seed=sd, **kw)[key] for sd in range(4)])

    def m1(pol, key, **kw):
        return np.mean([forage(pol, seed=sd, **kw)[key] for sd in range(4)])
    tests = [
        ("13 B more LIKED tastes than A (no feed)", d("A", "B", "LIKED")),
        ("13 B acquires more than A, old metric (no feed)", d("A", "B", "acq")),
        ("13 B long-run pleasure > A (no feed)", d("A", "B", "late")),
        ("13 B long-run pleasure > A (feed F=1.0)", d("A", "B", "late", F=1.0)),
        ("13 distress s=0.5 shrinks B's long-run edge", lambda: (m1("B", "late") - m1("A", "late"))
         - (m1("B", "late", s=0.5) - m1("A", "late", s=0.5))),
    ]
    return robust_table(tests, FO.P, FO.KEYS)


# ============================================================ finding 14: digestion budget
def section_f14():
    print("\n5. Finding 14 (hx_digestion_budget), loss risk on, 6 seeds; deep K=8, shallow K=1")
    print(f"   {'variant':7s} {'budget':7s} {'deep-few':>8s} {'deep-3':>7s} {'shal-8':>7s} {'best mix':>8s} |"
          f" {'I':>7s} {'+breadth deep':>13s} {'shallow':>8s} | best n: K=1  K=8")
    for vn, b in VARIANTS.items():
        with variant(b):
            for bud in [None, "units", "skills"]:
                sc = {k: DB.V(Ks, bud) for k, Ks in DB.PORTS.items()}
                bm = max(sc[k] for k in DB.MIXES)
                I = DB.interaction(bud)
                bn = {K: DB.NS[int(np.argmax([DB.V([K] * n, bud) for n in DB.NS]))] for K in [1, 8]}
                print(f"   {vn:7s} {str(bud):7s} {sc['deep-few (2 x K=8)']:8.3f} {sc['deep-three (3 x K=8)']:7.3f} "
                      f"{sc['shallow-many (8 x K=1)']:7.3f} {bm:8.3f} | {I:+7.3f} {DB.V([8]*8, bud) - DB.V([8]*2, bud):+13.3f} "
                      f"{DB.V([1]*8, bud) - DB.V([1]*2, bud):+8.3f} | {bn[1]:9d} {bn[8]:4d}")
    print("   Robustness (redrawn: hx_digestion_budget KEYS; 3 seeds per world):")
    old = DB.SEEDS
    DB.SEEDS = 3
    tests = [
        ("14 no budget: depth and breadth compete (I < 0)", lambda: -DB.interaction(None)),
        ("14 units budget: compete (I < 0)", lambda: -DB.interaction("units")),
        ("14 skills budget: compete (I < 0)", lambda: -DB.interaction("skills")),
        ("14 skills budget: competition stronger than none", lambda: DB.interaction(None) - DB.interaction("skills")),
        ("14 deep-few beats shallow-many, no budget", lambda: DB.V([8] * 2) - DB.V([1] * 8)),
        ("14 deep-few beats shallow-many, skills budget", lambda: DB.V([8] * 2, "skills") - DB.V([1] * 8, "skills")),
        ("14 a mix beats pure depth, no budget", lambda: DB.mix_vs_depth(None)),
        ("14 a mix is the best portfolio, skills budget", lambda: DB.mix_vs_all("skills")),
    ]
    out = robust_table(tests, DB.P, DB.KEYS)
    DB.SEEDS = old
    return out


# ============================================================ drift
def section_drift():
    print("\n6. Drift (hx_drift: A leave, B returns, T tracking), 6 seeds; LIKED = hx_drift's own metric")
    print(f"   {'variant':7s} {'DRIFT':>5s} | {'A: late LIKED':>15s} | {'B: late LIKED':>15s} | {'T: late LIKED':>15s} |"
          f" B-A late  B-A LIKED  T-A late")
    for vn, b in VARIANTS.items():
        with variant(b):
            for dr in [0.0, 1.0]:
                r = {p: [DR.run(p, seed=sd, drift=dr) for sd in range(6)] for p in "ABT"}
                mu = {p: {k: np.mean([x[k] for x in r[p]]) for k in ("late", "LIKED")} for p in "ABT"}
                print(f"   {vn:7s} {dr:5g} | " + " | ".join(f"{mu[p]['late']:+.3f} {mu[p]['LIKED']:5.1f}" for p in "ABT")
                      + f" | {mu['B']['late'] - mu['A']['late']:+.3f}   {mu['B']['LIKED'] - mu['A']['LIKED']:+5.1f}"
                      f"    {mu['T']['late'] - mu['A']['late']:+.3f}")
    print("   Robustness (redrawn: hx_drift RKEYS; 1 seed per world, changing world DRIFT=1):")

    def dd(p, k, dr=1.0):
        def f():
            DR.P["H"] = float(int(DR.P["H"]))
            return DR.run(p, seed=0, drift=dr)[k] - DR.run("A", seed=0, drift=dr)[k]
        return f
    tests = [("drift B pleasure > A (changing world)", dd("B", "late")),
             ("drift B LIKED > A (changing world)", dd("B", "LIKED")),
             ("drift T pleasure > A (changing world)", dd("T", "late")),
             ("drift B pleasure > A (static world)", dd("B", "late", 0.0))]
    return robust_table(tests, DR.P, DR.RKEYS)


# ============================================================ dose-response in beta, and anchor mode
def section_beta():
    print("\n7. Dose-response: durability exponent beta (D = (1+K)^beta), defaults; refit | anchor")
    print(f"   {'beta':>5s} {'RMSE':>6s} | {'K8/K1 kept':>10s} {'K8/K0.5 cum':>11s} | {'13 B-A LIKED':>12s} {'B-A late':>8s} |"
          f" {'14 deep2-shal8':>14s} {'I skills':>8s} {'I none':>7s}")
    for mode in ["refit", "anchor"]:
        for b in BETAS:
            with variant(b, mode):
                rm = fit(b)[3] if mode == "refit" else float("nan")
                kept = life(8, 3)["keep"] / life(1, 3)["keep"]
                cum = life(8, 3)["cum"] / life(0.5, 3)["cum"]
                r = [(forage("A", seed=sd), forage("B", seed=sd)) for sd in range(20)]
                dL = np.mean([y["LIKED"] - x["LIKED"] for x, y in r])
                dl = np.mean([y["late"] - x["late"] for x, y in r])
                dfs = DB.V([8] * 2) - DB.V([1] * 8)
                print(f"   {b:+5.1f} {rm:6.3f} | {kept:10.2f} {cum:11.1f} | {dL:+12.2f} {dl:+8.3f} | {dfs:+14.3f}"
                      f" {DB.interaction('skills'):+8.3f} {DB.interaction(None):+7.3f}   ({mode})")


def section_fit():
    print("1. Calibration per variant (refit A1, s1, a0 to Szpunar et al. 2004; same 8 points as hx_acquired_taste)")
    for b in BETAS:
        A1, S1, A0, rmse = fit(b)
        with variant(b):
            mod = " ".join(f"K{K}n{n}:{AT.stream(K, 0, 0, n)[-1]:+.2f}" for K, n, y in AT.DATA[:5])
            a = " ".join(f"a(K={K})={AT.params(K)[2]:.3f}" for K in [0, 1, 2, 8])
        tag = {1.0: "lasts (repo)", 0.0: "equal", -1.0: "wears"}.get(b, "")
        print(f"   beta={b:+.1f} {tag:13s} A1={A1:.2f} s1={S1:.2f} a0={A0:.3f} RMSE={rmse:.3f}  {a}")
        print(f"        model: {mod}")
    print("   data:  " + " ".join(f"K{K}n{n}:{y:+.2f}" for K, n, y in AT.DATA[:5]) + "  (K0 flat in data and every model)")
    with variant(1.0):
        same = all(np.allclose(AT.params(K), ORIG["params"](K)) for K in [0, 0.5, 1, 2, 6, 8])
    print(f"   'lasts' refit reproduces the repo's params exactly: {same}")


if __name__ == "__main__":
    t0 = time.time()
    print(__doc__.split("\n")[0])
    print(f"Variants: {VARIANTS} (beta in D = (1+K)^beta, a = a0/D, d = a/5); robustness: {DRAWS} worlds within 3x\n")
    section_fit()
    section_f6()
    print(f"   ({time.time() - t0:.0f}s)")
    section_f7()
    print(f"   ({time.time() - t0:.0f}s)")
    section_f13()
    print(f"   ({time.time() - t0:.0f}s)")
    section_f14()
    print(f"   ({time.time() - t0:.0f}s)")
    section_drift()
    print(f"   ({time.time() - t0:.0f}s)")
    section_beta()
    print(f"\n(total {time.time() - t0:.0f}s)")
