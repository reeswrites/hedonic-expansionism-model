"""A changing world and an expanding forager: drifting sources, a shifting liking field, and which policies expand.

Why: in hx_foraging.py the sources' qualities are stationary and only the learned capital S
changes, which is odd for a model of expansion. Here both sides move.

World (patch dynamics) [assumed throughout]. Sources are points x in a 2-D feature space, each with a
complexity K (log-uniform over K_MED x/÷ K_SPAN) and a quality q added to its value. Each slot:
  drift     x += XSD * N(0, I)                           (style wanders slowly; reflected at the box edge)
  quality   q follows an Ornstein-Uhlenbeck walk, mean 0, stationary sd QSD, rate THETA
  regime    w.p. JUMP a source shifts: q is redrawn from N(0, QSD^2) and x jumps by JX * N(0, I)
            (an artist's new release, a brewery changing its recipe)
  death     w.p. DEATH a source closes for good
  birth     Poisson(BIRTH) new sources appear at x ~ N(0, SPREAD^2 I) with fresh K and q
            (new releases); BIRTH = N0 * DEATH keeps the population near N0.
DRIFT scales XSD, THETA, JUMP, BIRTH and DEATH together; DRIFT = 0 is a static world like hx_foraging.

Forager (taste dynamics). Liking of a point x is an innate field plus learned capital, as in
hx_acquired_taste (calibrated A1, s1, a0 and complexity forms reused unchanged):
  innate    l0(x) = LPK exp(-|x|^2 / 2) - LB             (a home region; far away mildly disliked)
  capital   C(x) = sum over past uses at y_j of w_j exp(-|x - y_j|^2 / (2 WL^2))
            each use deposits weight 1 at the used source's position: learned capital generalizes to
            nearby features with width WL (as in the variation notes' learning kernel)
  forgetting  every weight decays by LAM0 per slot (unused tastes fade; used ones are re-deposited)
  budget    optional, as in hx_digestion_budget: over capacity, all capital decays faster by
            min(0.5, LAMB (L/CAP - 1)) per slot. units: L = total weight (CAP_U);
            area: L = sum over the grid of (1 - exp(-C/S_SKILL)) x cell area (CAP_A, in feature units^2)
  value of a use of source i (switch cost SW if it is not the source used last slot):
            v = l0(x_i) + q_i + A_K (1 - exp(-C(x_i) / sig_K)) h_i m_i,   then h_i *= 1 - a_K, m_i *= 1 - d_K
  every other source recovers freshness and novelty for one slot (RHO, EPS, repo rates).
C lives on a GRID x GRID lattice over [-BOX, BOX]^2 and is read by bilinear interpolation.

Memory. The forager knows its own taste (C, l0, its satiation h, m) but knows a source's position and
quality only as they were at its last visit; an unvisited source is predicted at the habitat average E
(running mean of experienced value, rate EMA). Births are noticed at once (scent: release news).

Policies (all sample the starting sources once, then):
  A   leave rule (MVT on memory): stay while the current source's predicted value >= E, else go to the
      best source predicted >= E, else the best source. Unknown sources are predicted at E.
  A*  oracle leave rule: as A, but predicts from the true current x and q (a reference, not a person).
  B   returns (finding 13): as A, but any source first met while not yet liked (fresh liking at x below
      THR) gets N_TRY committed spaced returns, every GAP slots.
  T   tracking: as A, but every TRK slots it revisits the known source with the stalest memory, if that
      memory is at least TSTALE slots old (revisiting old patches to detect change).
  BT  returns and tracking together.
  R   roam: unknown sources are predicted at E + NB (new things first), and a source it has left is
      not chosen again for ROAM_BAN slots unless nothing else is alive.

Measures.
  LIKED (new metric)  a source is LIKED if, over the last third of the horizon, it was used at least
      MINU times and its mean experienced value over those uses was above THR (sustained experienced
      liking). "acquired LIKED" counts those whose fresh liking when first met was below 0.
  old metric (hx_foraging) "acquired" = first met with fresh liking < 0, fresh liking > 0 at the end,
      and used in the last quarter ("used late").
  liked region  area (feature units^2) of the grid where fresh liking l0 + G_KREF(C) > THR, sampled at
      NCHK checkpoints. Sustained region = cells liked at every checkpoint in the last 20%.
      growth = sustained area - innate area (l0 > THR). late slope = area(H) / area(H/2) - 1.
      turnover = share of the region liked at H/2 that is no longer liked at H.
  pleasure  mean experienced value per slot over the last third; liked share = share of those slots
      with v > THR.
Every parameter in P is invented ([assumed]) except RHO, EPS (repo convention) and the acquired-taste fit.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hx_acquired_taste as AT  # noqa: E402  (calibrated acquired-taste curve, reused unchanged)
import hx_stats as ST  # noqa: E402

P = dict(
    RHO=AT.RHO, EPS=AT.EPS,   # freshness and novelty recovery per slot (repo convention)
    H=5000.0,                 # horizon, slots [assumed]
    N0=12.0,                  # sources alive at the start and on average [assumed]
    SPREAD=1.5,               # where sources sit and are born: N(0, SPREAD^2), feature units [assumed]
    K_MED=2.0, K_SPAN=4.0,    # complexity log-uniform in [K_MED/K_SPAN, K_MED*K_SPAN] [assumed]
    LPK=1.2, LB=0.6,          # innate liking: home peak +0.6, far away -0.6 (hx_foraging CAND_L0) [assumed]
    QSD=0.3,                  # quality spread across sources and over time [assumed]
    THETA=0.001,              # quality walk rate per slot (OU mean reversion) [assumed]
    XSD=0.01,                 # style drift per slot [assumed]
    JUMP=0.0005,              # regime-shift chance per source per slot [assumed]
    JX=0.5,                   # size of a regime shift in feature space [assumed]
    DEATH=0.0005,             # closure chance per source per slot (mean life 2000 slots) [assumed]
    WL=0.4,                   # learning-generalization width (variation notes used 0.3 Q) [assumed]
    LAM0=0.002,               # forgetting per slot (hx_digestion_budget LAM0) [assumed]
    THR=0.3,                  # liking threshold for LIKED and the liked region [assumed]
    MINU=10.0,                # uses in the last third needed for LIKED [assumed]
    EMA=0.02, SW=0.10,        # habitat-average rate and switch cost (hx_foraging)
    N_TRY=12.0, GAP=4.0,      # B: committed tries and spacing (hx_foraging)
    TRK=10.0, TSTALE=150.0,   # T: one tracking visit per TRK slots, to memories at least TSTALE old [assumed]
    NB=0.5, ROAM_BAN=400.0,   # R: novelty bonus and no-return window [assumed]
    LAMB=0.02,                # budget: extra decay per unit overload (hx_digestion_budget)
    CAP_U=150.0,              # budget, units reading: total weight kept without overload [assumed]
    CAP_A=6.0, S_SKILL=5.0,   # budget, area reading: capacity in feature units^2; capital "held" scale [assumed]
)
DRIFT = 1.0
BOX, GRID = 4.0, 41
G1 = np.linspace(-BOX, BOX, GRID)
DX = G1[1] - G1[0]
GX, GY = np.meshgrid(G1, G1, indexing="ij")
CELL = DX * DX
K_REF = 2.0
POLS = ["A", "A*", "B", "T", "BT", "R"]
NCHK = 20


def l0f(x, y):
    return P["LPK"] * np.exp(-(x * x + y * y) / 2) - P["LB"]


def lookup(C, X):
    """Bilinear interpolation of grid field C at points X (n, 2)."""
    u = np.clip((X + BOX) / DX, 0, GRID - 1 - 1e-9)
    i, j = u[:, 0].astype(int), u[:, 1].astype(int)
    fx, fy = u[:, 0] - i, u[:, 1] - j
    return (C[i, j] * (1 - fx) * (1 - fy) + C[i + 1, j] * fx * (1 - fy)
            + C[i, j + 1] * (1 - fx) * fy + C[i + 1, j + 1] * fx * fy)


def lookup1(C, x, y):
    """Bilinear lookup at one point (scalar, fast path)."""
    u = min(max((x + BOX) / DX, 0.0), GRID - 1 - 1e-9)
    w = min(max((y + BOX) / DX, 0.0), GRID - 1 - 1e-9)
    i, j = int(u), int(w)
    fx, fy = u - i, w - j
    return (C[i, j] * (1 - fx) * (1 - fy) + C[i + 1, j] * fx * (1 - fy)
            + C[i, j + 1] * (1 - fx) * fy + C[i + 1, j + 1] * fx * fy)


def run(policy, seed=0, drift=None, budget=None, H=None, lam0=None, full=False):
    drift = DRIFT if drift is None else drift
    lam0 = P["LAM0"] if lam0 is None else lam0
    H = int(H or P["H"])
    rng = np.random.default_rng(seed)        # policy-independent world draws come from wr
    wr = np.random.default_rng(10_000 + seed)
    N0 = int(round(P["N0"]))
    death, birth = P["DEATH"] * drift, P["N0"] * P["DEATH"] * drift
    xsd, theta, jump = P["XSD"] * drift, min(P["THETA"] * drift, 0.5), P["JUMP"] * drift
    NMAX = N0 + int(birth * H * 3) + 40
    # pre-draw every source's birth traits so all policies see the same world
    K = P["K_MED"] * np.exp(wr.uniform(-np.log(P["K_SPAN"]), np.log(P["K_SPAN"]), NMAX))
    X = np.clip(P["SPREAD"] * wr.standard_normal((NMAX, 2)), -BOX + 0.2, BOX - 0.2)
    Q = P["QSD"] * wr.standard_normal(NMAX)
    A_, sig, a, d = np.array([AT.params(k) for k in K]).T
    alive = np.zeros(NMAX, bool)
    alive[:N0] = True
    nsrc = N0
    known = np.zeros(NMAX, bool)
    Xh, Qh = X.copy(), Q.copy()
    h, m = np.ones(NMAX), np.ones(NMAX)
    last = np.full(NMAX, -10 ** 6)
    left = np.full(NMAX, -10 ** 6)
    first_fresh = np.full(NMAX, np.nan)
    tries = np.zeros(NMAX, int)
    trial = np.zeros(NMAX, bool)
    late_n, late_v, q4_use = np.zeros(NMAX), np.zeros(NMAX), np.zeros(NMAX)
    # capital field (raw * scale trick for global decay)
    Craw, scale, M = np.zeros((GRID, GRID)), 1.0, 0.0
    L0G = l0f(GX, GY)
    AK, SK = AT.params(K_REF)[:2]
    wl2 = 2 * P["WL"] ** 2
    rad = int(np.ceil(3 * P["WL"] / DX))
    rh, rm = np.exp(-P["RHO"]), np.exp(-P["EPS"])
    ntry, gap = max(1, int(round(P["N_TRY"]))), max(1, int(round(P["GAP"])))
    trk, tstale, rban = max(1, int(round(P["TRK"]))), P["TSTALE"], P["ROAM_BAN"]
    thr = P["THR"]
    vals = np.empty(H)
    chk_t = np.linspace(0, H, NCHK + 1).astype(int)
    masks = {}
    E, cur = None, -1
    oracle = policy == "A*"
    use_B, use_T, roam = policy in ("B", "BT"), policy in ("T", "BT"), policy == "R"

    def field():
        return Craw * scale

    def liked_mask():
        return (L0G + AK * (1 - np.exp(-field() / SK))) > thr

    masks[0] = liked_mask()
    for t in range(H):
        # ---- world changes
        if drift > 0 and t > 0:
            al = np.where(alive)[0]
            X[al] += xsd * wr.standard_normal((len(al), 2))
            Q[al] += -theta * Q[al] + P["QSD"] * np.sqrt(2 * theta) * wr.standard_normal(len(al))
            j = al[wr.random(len(al)) < jump]
            if len(j):
                Q[j] = P["QSD"] * wr.standard_normal(len(j))
                X[j] += P["JX"] * wr.standard_normal((len(j), 2))
            if len(j) or t % 20 == 0:
                np.clip(X, -BOX + 0.2, BOX - 0.2, out=X)
            dead = al[wr.random(len(al)) < death]
            alive[dead] = False
            for _ in range(wr.poisson(birth)):
                if nsrc < NMAX:
                    alive[nsrc] = True
                    nsrc += 1
        # ---- choose
        if t < N0:
            i = t
        else:
            al = alive.copy()
            if oracle:
                px, pq, kn = X, Q, al
            else:
                px, pq, kn = Xh, Qh, known & al
            idx = np.where(al)[0]
            Cx = lookup(Craw, px[idx]) * scale
            pred = np.full(NMAX, -np.inf)
            pv = (l0f(px[idx, 0], px[idx, 1]) + pq[idx]
                  + A_[idx] * (1 - np.exp(-(Cx + 1) / sig[idx])) * h[idx] * (1 - a[idx]) * m[idx] * (1 - d[idx]))
            pred[idx] = np.where(kn[idx], pv, E + (P["NB"] if roam else 0.0))
            i = -1
            if use_B:
                due = np.where(trial & al & (t - last >= gap))[0]
                if len(due):
                    i = due[np.argmin(last[due])]
            if i < 0 and use_T and t % trk == 0:
                st = np.where(known & al & (t - last >= tstale))[0]
                if len(st):
                    i = st[np.argmin(last[st])]
            if i < 0:
                ok = al.copy()
                if roam:
                    ban = ok & (t - left < rban) & (np.arange(NMAX) != cur)
                    if (ok & ~ban).any():
                        ok &= ~ban
                if cur >= 0 and ok[cur] and pred[cur] >= E:
                    i = cur
                else:
                    good = ok & (pred >= E)
                    pool = good if good.any() else ok
                    i = int(np.argmax(np.where(pool, pred, -np.inf)))
        # ---- use source i
        x0, x1 = float(X[i, 0]), float(X[i, 1])
        l0i = P["LPK"] * np.exp(-(x0 * x0 + x1 * x1) / 2) - P["LB"]
        if not known[i]:
            first_fresh[i] = l0i + A_[i] * (1 - np.exp(-lookup1(Craw, x0, x1) * scale / sig[i]))
        # deposit capital (generalizes over WL)
        ci, cj = int((x0 + BOX) / DX + 0.5), int((x1 + BOX) / DX + 0.5)
        i0, i1, j0, j1 = max(ci - rad, 0), min(ci + rad + 1, GRID), max(cj - rad, 0), min(cj + rad + 1, GRID)
        bump = np.exp(-(((G1[i0:i1, None] - x0) ** 2) + ((G1[None, j0:j1] - x1) ** 2)) / wl2)
        Craw[i0:i1, j0:j1] += bump / scale
        M += 1.0
        Cx = lookup1(Craw, x0, x1) * scale
        h[i] *= 1 - a[i]
        m[i] *= 1 - d[i]
        v = l0i + Q[i] + A_[i] * (1 - np.exp(-Cx / sig[i])) * h[i] * m[i]
        if i != cur:
            v -= P["SW"]
            if cur >= 0:
                left[cur] = t
        vals[t] = v
        E = v if E is None else (E + (v - E) / (t + 1) if t < N0 else E + P["EMA"] * (v - E))
        if not known[i]:
            known[i] = True
            if use_B and first_fresh[i] < thr:
                trial[i] = True
        Xh[i], Qh[i] = X[i], Q[i]
        last[i] = t
        if trial[i]:
            tries[i] += 1
            if tries[i] >= ntry:
                trial[i] = False
        if t >= H - H // 3:
            late_n[i] += 1
            late_v[i] += v
        if t >= 0.75 * H:
            q4_use[i] += 1
        cur = i
        # ---- recovery, forgetting, budget
        rec = alive.copy()
        rec[i] = False
        h[rec] = 1 - (1 - h[rec]) * rh
        m[rec] = 1 - (1 - m[rec]) * rm
        keep = 1 - lam0
        if budget == "units":
            Lr = M / P["CAP_U"]
            if Lr > 1:
                keep *= 1 - min(0.5, P["LAMB"] * (Lr - 1))
        elif budget == "area":
            Lr = (1 - np.exp(-field() / P["S_SKILL"])).sum() * CELL / P["CAP_A"]
            if Lr > 1:
                keep *= 1 - min(0.5, P["LAMB"] * (Lr - 1))
        scale *= keep
        M *= keep
        if scale < 1e-6:
            Craw *= scale
            scale = 1.0
        if t + 1 in chk_t:
            masks[t + 1] = liked_mask()
    # ---- measures
    F = field()
    fresh_end = l0f(X[:nsrc, 0], X[:nsrc, 1]) + A_[:nsrc] * (1 - np.exp(-lookup(F, X[:nsrc]) / sig[:nsrc]))
    started_dis = np.nan_to_num(first_fresh[:nsrc], nan=1.0) < 0
    meanv = np.where(late_n[:nsrc] > 0, late_v[:nsrc] / np.maximum(late_n[:nsrc], 1), -np.inf)
    LIKED = (late_n[:nsrc] >= P["MINU"]) & (meanv > thr)
    old_acq = started_dis & (fresh_end > 0) & (q4_use[:nsrc] > 0)
    area = np.array([masks[c].sum() * CELL for c in chk_t])
    tail = [c for c in chk_t if c >= 0.8 * H]
    sus = np.logical_and.reduce([masks[c] for c in tail])
    mid = masks[chk_t[NCHK // 2]]
    turnover = float((mid & ~masks[H]).sum() / max(mid.sum(), 1))
    lt = vals[H - H // 3:]
    out = dict(late=lt.mean(), liked_share=(lt > thr).mean(), LIKED=int(LIKED.sum()),
               acqLIKED=int((LIKED & started_dis).sum()), old=int(old_acq.sum()),
               area0=area[0], area_sus=sus.sum() * CELL, growth=sus.sum() * CELL - area[0],
               slope=area[-1] / max(area[NCHK // 2], 1e-9) - 1, turnover=turnover,
               mass=M, nsrc=nsrc, met=int(known[:nsrc].sum()))
    if full:
        out["area"] = area
    return out


KEYS_OUT = ["late", "liked_share", "LIKED", "acqLIKED", "old", "area_sus", "growth", "slope", "turnover"]


def avg(policy, seeds, **kw):
    rs = [run(policy, seed=sd, **kw) for sd in range(seeds)]
    o = {k: float(np.mean([r[k] for r in rs])) for k in rs[0] if k != "area"}
    if "area" in rs[0]:
        o["area"] = np.mean([r["area"] for r in rs], 0)
    return o, rs


def fmt(o):
    return (f"pleasure {o['late']:+.3f}  liked-share {o['liked_share']:4.0%}  LIKED {o['LIKED']:4.1f} "
            f"(acq {o['acqLIKED']:3.1f})  old acq {o['old']:3.1f} | region sus {o['area_sus']:5.2f} "
            f"growth {o['growth']:+5.2f} late-slope {o['slope']:+5.0%} turnover {o['turnover']:4.0%}")


SEEDS = 12
RKEYS = ["H", "SPREAD", "K_MED", "LPK", "LB", "QSD", "THETA", "XSD", "JUMP", "JX", "DEATH", "WL", "LAM0",
         "THR", "SW", "N_TRY", "GAP", "TRK", "TSTALE", "NB", "ROAM_BAN", "CAP_U", "CAP_A", "RHO", "EPS"]

if __name__ == "__main__":
    import time
    t0 = time.time()
    print(__doc__.split("\n")[0])
    print(f"Acquired-taste fit reused: A1={AT.A1:.2f} s1={AT.S1:.2f} a0={AT.A0:.3f}")
    print("Invented parameters:", ", ".join(f"{k}={v:g}" for k, v in P.items()))
    print(f"Grid {GRID}x{GRID} over [-{BOX},{BOX}]^2; K_REF={K_REF} for the region; {SEEDS} seeds (worlds) per cell")
    print(f"Innate liked area (l0 > THR): {(l0f(GX, GY) > P['THR']).sum() * CELL:.2f} feature units^2")

    print("\n1. Policies in a static world (DRIFT=0) and in the default changing world (DRIFT=1)")
    res = {}
    for dr in [0.0, 1.0]:
        print(f"  DRIFT={dr:g}")
        for pol in POLS:
            o, rs = avg(pol, SEEDS, drift=dr, full=True)
            res[(dr, pol)] = (o, rs)
            print(f"   {pol:3s} {fmt(o)}  (sources met {o['met']:.0f} of {o['nsrc']:.0f})")
    print("  Paired differences vs A (mean ± SE over seeds):")
    for dr in [0.0, 1.0]:
        for pol in ["B", "T", "BT", "R", "A*"]:
            row = []
            for k in ["late", "LIKED", "old", "growth"]:
                dd = np.array([b[k] - a_[k] for a_, b in zip(res[(dr, 'A')][1], res[(dr, pol)][1])])
                row.append(f"{k} {dd.mean():+.3f}±{dd.std(ddof=1) / np.sqrt(len(dd)):.3f}")
            print(f"   DRIFT={dr:g} {pol:3s}-A: " + "  ".join(row))

    print("\n2. Liked-region area over time (feature units^2; checkpoints at 0, 10%, ..., 100% of H), DRIFT=1")
    for pol in POLS:
        ar = res[(1.0, pol)][0]["area"]
        print(f"   {pol:3s} " + " ".join(f"{x:5.2f}" for x in ar[::2]))
    print("   static (DRIFT=0):")
    for pol in ["A", "B", "T", "BT"]:
        ar = res[(0.0, pol)][0]["area"]
        print(f"   {pol:3s} " + " ".join(f"{x:5.2f}" for x in ar[::2]))

    print(f"\n3. How fast the world changes: DRIFT x (pleasure | sustained region growth); {SEEDS} seeds at 0 and 1,"
          f" {SEEDS // 2 + 2} elsewhere")
    print("   DRIFT |" + "".join(f"{p:>17s}" for p in POLS))
    for dr in [0.0, 0.5, 1.0, 2.0, 4.0]:
        cells = []
        for pol in POLS:
            o = res[(dr, pol)][0] if (dr, pol) in res else avg(pol, SEEDS // 2 + 2, drift=dr)[0]
            cells.append(f"{o['late']:+.2f} | {o['growth']:+5.2f}")
        print(f"   {dr:5g} |" + "".join(f"{c:>17s}" for c in cells))

    print("\n4. Fixed point or keeps expanding? Long horizon (4H), area at 0, H/2, H, 2H, 3H, 4H; DRIFT=1")
    LS = 4
    for lam in [P["LAM0"], 0.0]:
        print(f"  forgetting LAM0={lam:g}")
        for pol in ["A", "B", "T", "BT", "R"]:
            o, _ = avg(pol, LS, H=4 * P["H"], lam0=lam, full=True)
            ar = o["area"]
            pts = [ar[0], ar[NCHK // 8], ar[NCHK // 4], ar[NCHK // 2], ar[3 * NCHK // 4], ar[-1]]
            print(f"   {pol:3s} " + " ".join(f"{x:5.2f}" for x in pts) +
                  f"   last-half slope {o['slope']:+5.0%}  turnover {o['turnover']:4.0%}  pleasure {o['late']:+.3f}")

    print("\n5. Digestion budget (hx_digestion_budget readings), DRIFT=1")
    for b in [None, "units", "area"]:
        print(f"  budget: {b or 'none'}")
        for pol in ["A", "B", "T", "BT", "R"]:
            o = res[(1.0, pol)][0] if b is None else avg(pol, SEEDS, budget=b)[0]
            print(f"   {pol:3s} {fmt(o)}")

    print(f"\n   (sections 1-5: {time.time() - t0:.0f}s)")
    print("\n6. Robustness: invented parameters redrawn log-uniformly within 3x (hx_stats.perturbed), 40 worlds,")
    print("   2 seeds per world; every test in a world uses the same draws. Redrawn:", ", ".join(RKEYS))
    SW_SEEDS, DRAWS = 2, 40
    rng = np.random.default_rng(2026)

    def m(pol, k, **kw):
        return np.mean([run(pol, seed=sd, **kw)[k] for sd in range(SW_SEEDS)])

    names = [
        "T pleasure > A (changing world)", "B pleasure > A (changing world)", "R pleasure > A (changing world)",
        "BT pleasure > A (changing world)",
        "T region growth > A", "B region growth > A", "R region growth > A", "BT region growth > A",
        "B LIKED > A", "T LIKED > A", "R LIKED > A",
        "B old-metric acq > A",
        "change raises T's pleasure edge over A", "change raises B's pleasure edge over A",
        "change raises R's pleasure edge over A",
        "returning (best of B,T,BT) beats roaming R on pleasure",
        "returning (best of B,T,BT) beats roaming R on growth",
        "B region still growing in last half (slope > 5%)", "A region still growing in last half (slope > 5%)",
        "units budget cuts B's region growth", "units budget shrinks B's growth lead over A",
        "area budget cuts B's region growth", "area budget shrinks B's growth lead over A",
        "units budget: B pleasure > A",
    ]
    rows = {n: [] for n in names}
    for w in range(DRAWS):
        with ST.perturbed(P, rng, RKEYS):
            P["H"] = float(int(P["H"]))
            r = {}
            for dr in [0.0, 1.0]:
                for pol in ["A", "B", "T", "BT", "R"]:
                    rs = [run(pol, seed=sd, drift=dr) for sd in range(SW_SEEDS)]
                    r[(dr, pol)] = {k: np.mean([x[k] for x in rs]) for k in KEYS_OUT}
            for b in ["units", "area"]:
                for pol in ["A", "B"]:
                    rs = [run(pol, seed=sd, budget=b) for sd in range(SW_SEEDS)]
                    r[(b, pol)] = {k: np.mean([x[k] for x in rs]) for k in KEYS_OUT}
        c = lambda p, k: r[(1.0, p)][k]  # noqa: E731
        s = lambda p, k: r[(0.0, p)][k]  # noqa: E731
        vals_w = [
            c("T", "late") - c("A", "late"), c("B", "late") - c("A", "late"), c("R", "late") - c("A", "late"),
            c("BT", "late") - c("A", "late"),
            c("T", "growth") - c("A", "growth"), c("B", "growth") - c("A", "growth"),
            c("R", "growth") - c("A", "growth"), c("BT", "growth") - c("A", "growth"),
            c("B", "LIKED") - c("A", "LIKED"), c("T", "LIKED") - c("A", "LIKED"), c("R", "LIKED") - c("A", "LIKED"),
            c("B", "old") - c("A", "old"),
            (c("T", "late") - c("A", "late")) - (s("T", "late") - s("A", "late")),
            (c("B", "late") - c("A", "late")) - (s("B", "late") - s("A", "late")),
            (c("R", "late") - c("A", "late")) - (s("R", "late") - s("A", "late")),
            max(c(p, "late") for p in ["B", "T", "BT"]) - c("R", "late"),
            max(c(p, "growth") for p in ["B", "T", "BT"]) - c("R", "growth"),
            c("B", "slope") - 0.05, c("A", "slope") - 0.05,
            c("B", "growth") - r[("units", "B")]["growth"],
            (c("B", "growth") - c("A", "growth")) - (r[("units", "B")]["growth"] - r[("units", "A")]["growth"]),
            c("B", "growth") - r[("area", "B")]["growth"],
            (c("B", "growth") - c("A", "growth")) - (r[("area", "B")]["growth"] - r[("area", "A")]["growth"]),
            r[("units", "B")]["late"] - r[("units", "A")]["late"],
        ]
        for n, v in zip(names, vals_w):
            rows[n].append(v)
    for n in names:
        v = np.array(rows[n])
        print(f"   {n:55s} median {np.median(v):+.3f}, middle half {np.percentile(v, 25):+.3f} to "
              f"{np.percentile(v, 75):+.3f}, holds (>0) in {100 * (v > 0).mean():.0f}% of {len(v)} worlds, "
              f"ties {100 * (v == 0).mean():.0f}%")
    print(f"\n   (total {time.time() - t0:.0f}s)")
