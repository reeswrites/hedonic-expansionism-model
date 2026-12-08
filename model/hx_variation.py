"""Regrowth by variation: replaying one item versus sampling new items from a liked region.

Framing. Someone may never repeat an item in beer or film, yet keep returning to a *region* of
features they like (hazy, fruity, not too sweet IPAs; directors with a style), while in music they
replay the same songs. Here a patch is a region of feature space; categories (brewery,
director) are scent that points to it; grain is how finely features are told apart.

Items are points x in a DIM-dimensional feature space (DIM = 2).

Liking field [assumed form]. A peaked region with an optional "taste grammar" interaction:
    L(x) = LPK * exp(-1/2 (x-c)' Sigma^-1 (x-c)) - LB,   Sigma = Q^2 [[1, GR], [GR, 1]]
GR != 0 means the features interact: e.g. fruity is liked only together with not-sweet, so the
liked region is a tilted ellipse, not a disc. Far from c every item is mildly disliked (-LB).

Satiation [assumed form; sensory-specific satiety generalizing by similarity]. Each use of an
item at y leaves two traces that spread to nearby items through a similarity kernel of width W,
    k(x, y) = exp(-|x - y|^2 / (2 W^2)),
a fast one (amplitude A_SAT, fading at RHO per slot: freshness h) and a slow one (amplitude
SLOW * A_SAT, fading at EPS per slot: novelty m). RHO and EPS are the repo's rates
(hx_acquired_taste: 0.3 and 0.005 per slot), A_SAT is its calibrated a0 for a K = 0 source, and
SLOW = 1/5 is its d_K = a_K / 5 convention.
    h(x) = 1 / (1 + A_SAT * sum_j k(x, y_j) exp(-RHO (t - t_j)))
    m(x) = 1 / (1 + SLOW A_SAT * sum_j k(x, y_j) exp(-EPS (t - t_j)))
(For one replayed item this has the same steady state as the repo's h *= 1 - a, recovery
1 - (1 - h) e^{-rho}, to first order in a: 1 - h = D / (1 + D); written as summed traces so
satiation left by different items adds up. [assumed form])
Experienced value of a use of item y at slot t (the trace of this use included, as in the repo):
    v = L(y) h(y) m(y)  if L(y) > 0,  else L(y)     (satiation dulls liking, not dislike)

Two kinds of patch, used once every GAP+1 slots (other slots: other things, everything recovers):
  replay  one exact item at the liking peak c, every time (the music case): regrows only by rest.
  region  each use is a new item drawn y ~ c + N(0, s^2 I) (or along the liking ellipse): regrows
          partly by variation, because a new item sits where the kernel has spread little satiation.
s = 0 is replay. Too narrow is replay; too wide leaves the liked region.

Questions
  Q1  region vs replay at the same spacing; best spread s* relative to kernel width W and liking
      width Q; how it depends on spacing; isotropic vs grammar-aligned spread.
  Q2  grain G: kernel W/G (finer discrimination, less generalization of satiation) and liking width
      Q/G^BETA_Q (sharper peak). Pleasure at a fixed market spread, at the best spread, and when
      choosing from a menu with perception noise PN*W/G; cost = share of uses that are disliked.
  Q3  category scent: NCAT categories with centers scattered SC around c; each category's items
      scattered TAU around its center. Each use, the menu holds one new item per category. The
      feature forager sees each item's features (noise PN*W) and picks the best predicted value;
      the category forager sees only labels (it knows each category's center) and picks the
      category whose center looks best, then gets a random item from it.
  Q4  region regrowth inside the acquired-taste stream of hx_acquired_taste (finding 13): replace
      the item's h, m by the field h, m and count exposures until liking turns positive.

  Q5  bridges into acquired tastes (one liked song as a way into an artist; coffee or beer carried
      by a "secondary reward" such as caffeine, alcohol or company):
      a) foothold: a disliked region with one liked anchor item; learned capital generalizes from
         used items through a learning kernel of width WL. Leave rule (hx_foraging policy A) vs a
         uniform region of the same average liking, and vs committed returns (policy B).
      b) secondary reward b per use (constant, or fading as the taste forms); how large b must be
         for the leave rule to acquire; also checked in hx_foraging itself (constant b).

Measure: mean experienced value per use over the second half of the horizon (sustainable pleasure).
Every parameter in P is invented ([assumed]) except RHO and EPS (repo convention) and the
acquired-taste fit used in Q4.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hx_acquired_taste as AT  # noqa: E402  (RHO, EPS and the calibrated acquired-taste stream)
import hx_stats as ST  # noqa: E402

P = dict(
    RHO=AT.RHO, EPS=AT.EPS,   # fast and slow recovery per slot (repo convention)
    A_SAT=AT.A0,              # satiation per use at the item itself: the calibrated a0 (K = 0 source)
    SLOW=0.2,                 # slow (novelty) satiation as a share of A_SAT (repo: d_K = a_K/5)
    W=0.4,                    # similarity-kernel width: how far satiation generalizes [assumed]
    Q=1.0,                    # liking-region width [assumed; sets the feature-space unit]
    LPK=1.3, LB=0.3,          # liking peak height and off-region dislike (peak net 1.0) [assumed]
    GAP=3.0,                  # rest slots between uses ("every few days") [assumed, as hx_foraging]
    H=2000.0,                 # horizon in slots [assumed]
    BETA_Q=0.5,               # Q2: liking width shrinks as G^-BETA_Q with grain G [assumed]
    PN=0.5,                   # Q2/Q3: perception noise, in units of the kernel width [assumed]
    MENU=6,                   # Q2: items on offer per use when choosing [assumed]
    MKT=0.75,                 # Q2: market spread around c, in units of Q (fixed in feature units) [assumed]
    NCAT=6,                   # Q3: categories (breweries, directors) on offer [assumed]
    SC=1.0,                   # Q3: scatter of category centers around c, in units of Q [assumed]
    TAU=0.5,                  # Q3: within-category scatter of items, in units of Q [assumed]
    # Q5 bridges into acquired tastes
    K_BR=2.0,                 # complexity of the region being acquired (hx_acquired_taste K) [assumed]
    L0B=-0.6,                 # region's baseline initial liking (hx_foraging CAND_L0) [assumed]
    BUMP=1.0,                 # foothold: extra initial liking at the anchor (anchor net +0.4) [assumed]
    AW=0.15,                  # foothold: width of the anchor's liked bump, units of Q [assumed]
    WL=0.3,                   # learning-generalization kernel width, units of Q [assumed]
    OUT=0.3,                  # leave threshold: value of the familiar alternative (hx_foraging FAM_L0) [assumed]
    N_TRY=12.0,               # committed returns (hx_foraging policy B) [assumed there]
    H_BR=1000.0,              # Q5 horizon in slots (acquisition happens early) [assumed]
)
DIM = 2
FASTW = 1.0                   # toggle: weight of the fast trace (1 = on; Q1c switches it off)
GR_DEMO = 0.7                 # taste-grammar correlation used in Q1c [assumed]
SPREADS = [0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]   # spread grid, in units of W
SEEDS = 8


def liking(x, Q=None, GR=0.0):
    Q = P["Q"] if Q is None else Q
    x = np.atleast_2d(x)
    if GR:
        a, b = x[:, 0], x[:, 1]
        z = (a * a - 2 * GR * a * b + b * b) / (1 - GR * GR)
    else:
        z = (x * x).sum(1)
    return P["LPK"] * np.exp(-0.5 * z / Q ** 2) - P["LB"]


class Field:
    """Satiation traces left by past uses; h, m evaluated anywhere in feature space."""

    def __init__(self, W):
        self.W, self.Y, self.T = W, np.zeros((0, DIM)), np.zeros(0)

    def add(self, y, t):
        self.Y, self.T = np.vstack([self.Y, y]), np.r_[self.T, t]

    def hm(self, X, t):
        X = np.atleast_2d(X)
        if not len(self.T):
            return np.ones(len(X))
        d2 = ((X[:, None, :] - self.Y[None, :, :]) ** 2).sum(-1)
        k = np.exp(-d2 / (2 * self.W ** 2))
        age = t - self.T
        fast = (k * np.exp(-P["RHO"] * age)).sum(1)
        slow = (k * np.exp(-P["EPS"] * age)).sum(1)
        return 1.0 / ((1 + P["A_SAT"] * FASTW * fast) * (1 + P["A_SAT"] * P["SLOW"] * slow))


def value(L, hm):
    return np.where(L > 0, L * hm, L)


def run(s=0.0, W=None, Q=None, GR=0.0, aligned=False, seed=0, gap=None, mode="random",
        menu=None, pn=None, mkt=None):
    """mode: random = draw one item from N(c, s^2); choose = best of MENU items drawn from the
    market spread mkt, judged with perception noise pn; returns dict of means over second half."""
    W = P["W"] if W is None else W
    Q = P["Q"] if Q is None else Q
    gap = int(round(P["GAP"] if gap is None else gap))
    H = int(P["H"])
    rng = np.random.default_rng(seed)
    F = Field(W)
    if aligned and GR:   # draw along the liking ellipse: same total variance, grammar-shaped
        C = s * s * np.array([[1, GR], [GR, 1]])
        Lc = np.linalg.cholesky(C)
    vals, dis = [], []
    for t in range(0, H, gap + 1):
        if mode == "random":
            z = rng.standard_normal(DIM)
            y = (Lc @ z) if (aligned and GR and s > 0) else s * z
        else:
            Xs = (mkt if mkt is not None else P["MKT"] * Q) * rng.standard_normal((menu or P["MENU"], DIM))
            noise = (pn if pn is not None else P["PN"] * W)
            Xp = Xs + noise * rng.standard_normal(Xs.shape)
            pred = value(liking(Xp, Q, GR), F.hm(Xp, t))
            y = Xs[int(np.argmax(pred))]
        F.add(y, t)
        L = liking(y, Q, GR)[0]
        v = value(L, F.hm(y, t)[0])
        if t >= H // 2:
            vals.append(v)
            dis.append(L < 0)
    return dict(pl=float(np.mean(vals)), dis=float(np.mean(dis)))


def mean_run(seeds=SEEDS, **kw):
    rs = [run(seed=sd, **kw) for sd in range(seeds)]
    return {k: float(np.mean([r[k] for r in rs])) for k in ("pl", "dis")}


def best_spread(seeds=4, grid=SPREADS, **kw):
    W = kw.get("W", P["W"])
    out = [(g, mean_run(seeds=seeds, s=g * W, **kw)["pl"]) for g in grid]
    i = int(np.argmax([v for _, v in out]))
    return out[i][0], out[i][1], out


# ------------------------------------------------------------------ Q3: category scent
def market(seed, Q=None):
    Q = P["Q"] if Q is None else Q
    r = np.random.default_rng(5000 + seed)
    return P["SC"] * Q * r.standard_normal((int(P["NCAT"]), DIM))


def run_cat(policy, seed=0, tau=None, W=None, gap=None):
    """policy: feature | category | random. One new item per category each use."""
    W = P["W"] if W is None else W
    tau = P["TAU"] * P["Q"] if tau is None else tau
    gap = int(round(P["GAP"] if gap is None else gap))
    H = int(P["H"])
    mu = market(seed)
    rng = np.random.default_rng(seed)
    F = Field(W)
    vals = []
    for t in range(0, H, gap + 1):
        X = mu + tau * rng.standard_normal(mu.shape)
        if policy == "feature":
            Xp = X + P["PN"] * W * rng.standard_normal(X.shape)
            j = int(np.argmax(value(liking(Xp), F.hm(Xp, t))))
        elif policy == "category":
            j = int(np.argmax(value(liking(mu), F.hm(mu, t))))
        else:
            j = int(rng.integers(len(mu)))
        y = X[j]
        F.add(y, t)
        v = value(liking(y)[0], F.hm(y, t)[0])
        if t >= H // 2:
            vals.append(v)
    return float(np.mean(vals))


def cat_mean(policy, seeds=SEEDS, **kw):
    return float(np.mean([run_cat(policy, seed=sd, **kw) for sd in range(seeds)]))


# ------------------------------------------------------------------ Q4: acquisition stream
def acq_stream(K, l0, gap, N, s, W=None, seed=0):
    """hx_acquired_taste.stream with the item's h*m replaced by the satiation field: each exposure
    is a new item from N(c, s^2) and capital S counts every exposure in the region [assumed: what is
    learned is the region's features, so it transfers fully between its items]. Traces use the
    calibrated a_K, d_K as amplitudes and the repo's RHO, EPS."""
    W = P["W"] if W is None else W
    A, sig, a, d = AT.params(K)
    rng = np.random.default_rng(seed)
    Y, T, out = np.zeros((0, DIM)), np.zeros(0), []
    S = 0.0
    for n in range(int(N)):
        t = n * (gap + 1)
        y = s * rng.standard_normal(DIM)
        Y, T = np.vstack([Y, y]), np.r_[T, t]
        k = np.exp(-((Y - y) ** 2).sum(1) / (2 * W ** 2))
        age = t - T
        hm = np.exp(-a * (k * np.exp(-AT.RHO * age)).sum() - d * (k * np.exp(-AT.EPS * age)).sum())
        S += 1
        out.append(l0 + A * (1 - np.exp(-S / sig)) * hm)
    return np.array(out)


def first_above(v, thr):
    i = np.where(v > thr)[0]
    return int(i[0]) + 1 if len(i) else np.inf


# ------------------------------------------------------------------ Q5: bridges into acquired tastes
def l0_field(X, foothold, dA):
    """Initial liking over the region. Foothold: baseline L0B plus one liked anchor bump at (dA, 0).
    Uniform: the same region-average liking everywhere (average over items drawn from N(0, Q^2))."""
    Q, aw = P["Q"], P["AW"] * P["Q"]
    X = np.atleast_2d(X)
    if foothold:
        return P["L0B"] + P["BUMP"] * np.exp(-((X - [dA, 0.0]) ** 2).sum(1) / (2 * aw ** 2))
    mean_bump = P["BUMP"] * aw ** 2 / (aw ** 2 + Q ** 2) * np.exp(-dA ** 2 / (2 * (aw ** 2 + Q ** 2)))
    return np.full(len(X), P["L0B"] + mean_bump)


def bridge(policy="A", foothold=True, dA=0.5, WL=None, b=0.0, fade=False, seed=0, gap=None):
    """Acquiring a disliked region with the leave rule (A) or committed returns (B).
    Every GAP+1 slots the forager is offered the anchor (foothold only; replayable, like a song) and
    MENU new region items from N(0, Q^2). Value of a use of x:
        v = l0(x) + A_K (1 - exp(-S(x)/sig_K)) h(x) m(x) + bonus
    Learned capital S(x) = sum_j exp(-|x - y_j|^2 / (2 WL^2)) generalizes from used items y_j through
    its own kernel (the mirror image of satiation generalization) and is never forgotten [assumed].
    Satiation as in Field, with the calibrated a_K, d_K. Bonus (secondary reward: caffeine, alcohol,
    company) is b per use, constant or fading as the taste forms there, b (1 - G(x)/A_K) [assumed].
    A: take the best predicted region option (oracle next value, bonus included) if it is >= OUT,
       else the familiar alternative (value OUT, nothing learned).
    B: the first N_TRY offers take a random new region item regardless, then as A.
    Returns: share of the region liked at the end (fresh l0 + G > 0, no bonus, on a fixed sample),
    region-use share and mean value per offer minus OUT, second half."""
    Q = P["Q"]
    WL = (P["WL"] if WL is None else WL) * Q
    gap = int(round(P["GAP"] if gap is None else gap))
    A, sig, a, d = AT.params(P["K_BR"])
    rng = np.random.default_rng(seed)
    test = Q * np.random.default_rng(777).standard_normal((300, DIM))
    anchor = np.array([[dA * Q, 0.0]])
    Y, T = np.zeros((0, DIM)), np.zeros(0)
    ntry = int(round(P["N_TRY"]))
    H = int(P["H_BR"])

    def cap(X):
        if not len(T):
            return np.zeros(len(X))
        return np.exp(-((X[:, None] - Y[None]) ** 2).sum(-1) / (2 * WL ** 2)).sum(1)

    def hm(X, t, own=0.0):
        if not len(T):
            f = s = np.zeros(len(X))
        else:
            k = np.exp(-((X[:, None] - Y[None]) ** 2).sum(-1) / (2 * P["W"] ** 2))
            f = (k * np.exp(-P["RHO"] * (t - T))).sum(1)
            s = (k * np.exp(-P["EPS"] * (t - T))).sum(1)
        return 1.0 / ((1 + a * (f + own)) * (1 + d * (s + own)))

    def val(X, t, own):
        G = A * (1 - np.exp(-(cap(X) + own) / sig))
        bon = b * (1 - G / A) if fade else np.full(len(X), b)
        return l0_field(X, foothold, dA * Q) + G * hm(X, t, own) + bon

    vals, used = [], []
    for n, t in enumerate(range(0, H, gap + 1)):
        menu = Q * rng.standard_normal((int(P["MENU"]), DIM))
        if foothold:
            menu = np.vstack([anchor, menu])
        if policy == "B" and n < ntry:
            y, go = menu[-1:], True
        else:
            pred = val(menu, t, 1.0)
            j = int(np.argmax(pred))
            y, go = menu[j:j + 1], pred[j] >= P["OUT"]
        if go:
            Y, T = np.vstack([Y, y]), np.r_[T, t]
            v = val(y, t, 0.0)[0]
        else:
            v = P["OUT"]
        if t >= H // 2:
            vals.append(v - P["OUT"])
            used.append(go)
    fresh = l0_field(test, foothold, dA * Q) + A * (1 - np.exp(-cap(test) / sig))
    return dict(liked=float((fresh > 0).mean()), use=float(np.mean(used)), gain=float(np.mean(vals)))


def bridge_mean(seeds=SEEDS, **kw):
    rs = [bridge(seed=sd, **kw) for sd in range(seeds)]
    return {k: float(np.mean([r[k] for r in rs])) for k in ("liked", "use", "gain")}


def foraging_bonus(b, policy="A", seeds=20):
    """hx_foraging, unchanged, with a constant secondary reward b added to every candidate's value
    (implemented as l0 + b). Acquired counts the taste itself: true l0 + learned gain > 0 at the
    end, and still in the diet (used in the last quarter)."""
    import hx_foraging as FO
    orig = FO.habitat

    def hab(seed):
        K, l0, S0 = orig(seed)
        l0 = l0.copy()
        l0[FO.FAM:] += b
        return K, l0, S0
    FO.habitat = hab
    try:
        acq, pl = [], []
        for sd in range(seeds):
            r = FO.run(policy, seed=sd, full=True)
            K, l0t = r["K"], r["l0"] - np.r_[np.zeros(FO.FAM), np.full(FO.CAND, b)]
            gain = np.array([AT.params(k)[0] * (1 - np.exp(-s / AT.params(k)[1])) for k, s in zip(K, r["S"])])
            cand = np.r_[np.zeros(FO.FAM, bool), np.ones(FO.CAND, bool)]
            acq.append(int((cand & (l0t + gain > 0) & (r["late_use"] > 0)).sum()))
            pl.append(r["late"])
        return float(np.mean(acq)), float(np.mean(pl))
    finally:
        FO.habitat = orig


KEYS = ["A_SAT", "SLOW", "W", "LPK", "LB", "GAP", "H", "BETA_Q", "PN", "MENU", "MKT",
        "NCAT", "SC", "TAU", "RHO", "EPS", "K_BR", "L0B", "BUMP", "AW", "WL", "OUT", "N_TRY", "H_BR"]


def intkeys():   # integer-valued parameters after a redraw
    P["MENU"] = max(2, int(round(P["MENU"])))
    P["NCAT"] = max(2, int(round(P["NCAT"])))


if __name__ == "__main__":
    print(__doc__.split("\n")[0])
    print("Invented parameters:", ", ".join(f"{k}={v:g}" for k, v in P.items()))
    print(f"Feature space DIM={DIM}; {SEEDS} seeds per cell; pleasure = mean value per use, second half.")
    print(f"Liking peak net {P['LPK'] - P['LB']:.2f}; liked region (L > 0) radius "
          f"{P['Q'] * np.sqrt(2 * np.log(P['LPK'] / P['LB'])):.2f} (Q={P['Q']}); kernel W={P['W']}")

    # ---------------------------------------------------------------- Q1
    print("\nQ1. Replay vs region at the same spacing: pleasure per use by spread s (in units of W)")
    print("    s = 0 is replay (one exact item). Rows: rest slots between uses (GAP).")
    print("    gap | " + " ".join(f"s={g:<4g}" for g in SPREADS) + " | best s/W  best/replay  s*/Q")
    for gap in [0, 1, 3, 7, 15]:
        row = [mean_run(s=g * P["W"], gap=gap)["pl"] for g in SPREADS]
        b = int(np.argmax(row))
        print(f"    {gap:3d} | " + " ".join(f"{v:+.3f}" for v in row) +
              f" |   {SPREADS[b]:<4g}    {row[b] / row[0]:5.2f}x     {SPREADS[b] * P['W'] / P['Q']:.2f}")
    print("    Share of uses disliked (L<0) at GAP=3 by spread: " + " ".join(
        f"s={g:g}:{mean_run(s=g * P['W'])['dis']:.0%}" for g in SPREADS))

    print("\n Q1b. Kernel width W relative to liking width Q (GAP=3): best spread and gain over replay")
    for Wr in [0.1, 0.2, 0.4, 0.7, 1.0, 1.5]:
        bs, bv, grid = best_spread(W=Wr * P["Q"])
        rep = grid[0][1]
        print(f"    W/Q={Wr:<4g}: replay {rep:+.3f}  best region {bv:+.3f} at s={bs:g}W (s*/Q={bs * Wr:.2f})"
              f"  gain {bv - rep:+.3f} ({(bv - rep) / abs(rep):+.0%})")

    print("\n Q1c. Which satiation drives the gain (GAP=3, s=W vs replay)")
    for lab, ch, fw in [("both fast and slow", {}, 1.0), ("fast only (SLOW=0)", dict(SLOW=0.0), 1.0),
                        ("slow only (fast trace off)", {}, 0.0)]:
        old = {k: P[k] for k in ch}
        P.update(ch)
        FASTW = fw
        rr, rg = mean_run(s=0.0)["pl"], mean_run(s=P["W"])["pl"]
        FASTW = 1.0
        P.update(old)
        print(f"    {lab:28s} replay {rr:+.3f}  region(s=W) {rg:+.3f}  gain {rg - rr:+.3f}")

    print(f"\n Q1d. Taste grammar (GR={GR_DEMO}): isotropic spread vs spread along the liked ellipse, GAP=3")
    for g in [0.5, 1.0, 1.5, 2.0, 3.0]:
        iso = mean_run(s=g * P["W"], GR=GR_DEMO)
        al = mean_run(s=g * P["W"], GR=GR_DEMO, aligned=True)
        print(f"    s={g:g}W: isotropic {iso['pl']:+.3f} (disliked {iso['dis']:.0%})  "
              f"aligned {al['pl']:+.3f} (disliked {al['dis']:.0%})")
    print(f"    replay under grammar: {mean_run(s=0.0, GR=GR_DEMO)['pl']:+.3f}")

    # ---------------------------------------------------------------- Q2
    print("\nQ2. Grain G: kernel W/G, liking width Q/G^BETA_Q. GAP=3.")
    print("    fixed market = random items from N(c, (MKT*Q)^2) in fixed feature units;"
          " best spread = expert targets the best s;")
    print("    choose = best of MENU market items, judged with perception noise PN*W/G")
    for bq in [0.0, 0.5, 1.0]:
        print(f"   BETA_Q={bq}{'  (default)' if bq == P['BETA_Q'] else ''}")
        for G in [0.5, 1, 2, 4]:
            W, Q = P["W"] / G, P["Q"] / G ** bq
            mk = mean_run(s=P["MKT"] * P["Q"], W=W, Q=Q)
            bs, bv, grid = best_spread(W=W, Q=Q)
            ch = mean_run(mode="choose", W=W, Q=Q, mkt=P["MKT"] * P["Q"], pn=P["PN"] * W)
            print(f"    G={G:<3g} W={W:.2f} Q={Q:.2f} | fixed market {mk['pl']:+.3f} disliked {mk['dis']:4.0%} | "
                  f"best spread {bv:+.3f} at s={bs:g}W, replay {grid[0][1]:+.3f} | "
                  f"choose {ch['pl']:+.3f} disliked {ch['dis']:4.0%}")

    # ---------------------------------------------------------------- Q3
    print(f"\nQ3. Category scent: {int(P['NCAT'])} categories, centers scattered SC={P['SC']}Q around c;"
          " one new item per category each use; GAP=3")
    print("    TAU (within-category scatter, units of Q) | feature  category  random | scent loss "
          "(feature-category)/(feature-random)")
    for tau in [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5]:
        f, c, r = (cat_mean(p, tau=tau * P["Q"]) for p in ("feature", "category", "random"))
        print(f"    TAU={tau:<4g}                                   | {f:+.3f}   {c:+.3f}   {r:+.3f} | "
              f"{(f - c) / (f - r):5.0%}")
    print("    (at TAU=0 a category is one point; the feature forager still sees with noise PN*W)")

    # ---------------------------------------------------------------- Q4
    print("\nQ4. Acquisition (finding 13): hx_acquired_taste stream, l0=-0.6, new item each exposure")
    print("    exposures until liking > 0 | liking at exposure 30 ; by spread s (units of W=%.1f)" % P["W"])
    for K in [0.5, 2, 6]:
        for gap in [0, 1, 3]:
            cells = []
            for g in [0, 1, 2]:
                vs = [acq_stream(K, -0.6, gap, 60, g * P["W"], seed=sd) for sd in range(SEEDS)]
                n0 = np.median([first_above(v, 0) for v in vs])
                v30 = np.mean([v[29] for v in vs])
                cells.append(f"s={g}W: {n0:>4g} | {v30:+.2f}")
            print(f"    K={K:<3g} gap={gap}:  " + "   ".join(cells))
    print("    (a_K = a0/(1+K), assumed: complex tastes satiate slowly, so variation has little to undo)")

    # ---------------------------------------------------------------- Q5
    print("\nQ5. Bridges into acquired tastes: a region that starts disliked (baseline l0=%+.1f, K=%g),"
          " familiar alternative worth OUT=%.1f" % (P["L0B"], P["K_BR"], P["OUT"]))
    print("    liked = share of the region liked at the end (no bonus); use = share of offers taken in the"
          " region (second half); gain = value per offer above OUT")
    A_, sig_, a_, d_ = AT.params(P["K_BR"])
    G1 = A_ * (1 - np.exp(-1 / sig_)) / ((1 + a_) * (1 + d_))
    fm = lambda r: f"liked {r['liked']:4.0%} use {r['use']:4.0%} gain {r['gain']:+.2f}"
    print(" Q5a. Foothold: one liked anchor (bump +%.1f, width %.2fQ) at distance dA from the center;"
          " learning generalizes with width WL" % (P["BUMP"], P["AW"]))
    print("    uniform = same region-average liking, no anchor. A = leave rule, B = committed returns")
    for dA in [0.0, 0.5, 1.0, 1.5, 2.0]:
        print(f"    dA={dA:<3g}Q  foothold A: {fm(bridge_mean(dA=dA))} | uniform A: "
              f"{fm(bridge_mean(dA=dA, foothold=False))}")
    print(f"    uniform B (12 committed tries): {fm(bridge_mean(policy='B', foothold=False))}")
    print(f"    foothold B (12 committed tries): {fm(bridge_mean(policy='B'))}")
    print("    learning width WL (dA=0.5Q):")
    for wl in [0.1, 0.2, 0.3, 0.5, 0.75, 1.0]:
        print(f"      WL={wl:<4g}Q foothold A: {fm(bridge_mean(WL=wl))}")
    print("    (the leave rule keeps replaying the anchor: it stays the best option, so the region is learned"
          " only as far as learning spreads from it)")

    print(" Q5b. Secondary reward b per use (caffeine, alcohol, company), uniform region, leave rule A")
    bc = P["OUT"] - P["L0B"] - G1
    bf = (P["OUT"] - P["L0B"] - G1) / (1 - G1 * (1 + a_) * (1 + d_) / A_)
    print(f"    first-try threshold (closed form): constant b* = OUT - l0 - G1 = {bc:.3f};"
          f" fading b(1 - G/A) needs b* = {bf:.3f}")
    for b in [0.25, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.8, 1.0]:
        rc, rf = bridge_mean(foothold=False, b=b), bridge_mean(foothold=False, b=b, fade=True)
        print(f"    b={b:<4g} constant: {fm(rc)} | fading: {fm(rf)}")
    print("    (gain includes the bonus while it lasts)")
    print(" Q5c. Same question in hx_foraging (unchanged; constant bonus added to the 4 candidates, 20 seeds)")
    print("    acquired = taste itself liked (true l0 + learned gain > 0) and still in the diet")
    for b in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2]:
        aa, pa = foraging_bonus(b, "A")
        ab, pb = foraging_bonus(b, "B")
        print(f"    b={b:<4g} A acquired {aa:.2f}/4 late {pa:+.3f} | B acquired {ab:.2f}/4 late {pb:+.3f}")

    # ---------------------------------------------------------------- robustness
    print("\nRobustness: invented parameters redrawn log-uniformly within 3x (hx_stats.sweep), 40 worlds,"
          " effect per world = mean over 4 seeds (2 for Q5)")
    print("   Redrawn:", ", ".join(KEYS))
    SW = 4

    def m(**kw):
        intkeys()
        return mean_run(seeds=SW, **kw)

    def interior():
        intkeys()
        bs, bv, grid = best_spread(seeds=SW)
        vals = [v for _, v in grid]
        return min(bv - vals[0], bv - vals[-1])   # > 0: best spread beats both replay and widest

    def gain_short_vs_long():
        intkeys()
        g = lambda gp: m(s=P["W"], gap=gp)["pl"] - m(s=0.0, gap=gp)["pl"]
        return g(1) - g(15)

    def fast_only():
        o = P["SLOW"]
        P["SLOW"] = 0.0
        try:
            return m(s=P["W"])["pl"] - m(s=0.0)["pl"]
        finally:
            P["SLOW"] = o

    def grain(Gf, bq=None, what="best"):
        def f():
            intkeys()
            b = P["BETA_Q"] if bq is None else bq
            out = []
            for G in (1.0, Gf):
                W, Q = P["W"] / G, P["Q"] / G ** b
                if what == "best":
                    out.append(best_spread(seeds=SW, W=W, Q=Q)[1])
                elif what == "choose":
                    out.append(m(mode="choose", W=W, Q=Q, mkt=P["MKT"] * P["Q"], pn=P["PN"] * W)["pl"])
                elif what == "dis":
                    out.append(m(s=P["MKT"] * P["Q"], W=W, Q=Q)["dis"])
                else:
                    out.append(m(s=P["MKT"] * P["Q"], W=W, Q=Q)["pl"])
            return out[1] - out[0]
        return f

    def bdiff(ka, kb, key="liked"):
        def f():
            intkeys()
            return np.mean([bridge(seed=sd, **kb)[key] - bridge(seed=sd, **ka)[key] for sd in range(2)])
        return f

    def bonus_test(x):
        def f():
            intkeys()
            A_, sig_, a_, d_ = AT.params(P["K_BR"])
            b = x * (P["OUT"] - P["L0B"] - A_ * (1 - np.exp(-1 / sig_)) / ((1 + a_) * (1 + d_)))
            return np.mean([bridge(seed=sd, foothold=False, b=b)["liked"] for sd in range(2)])
        return f

    def cat(pa, pb):
        def f():
            intkeys()
            return np.mean([run_cat(pb, seed=sd) - run_cat(pa, seed=sd) for sd in range(SW)])
        return f

    tests = [
        ("region (s=W) beats replay at the same spacing", lambda: m(s=P["W"])["pl"] - m(s=0.0)["pl"]),
        ("best spread is interior (beats replay and s=6W)", interior),
        ("region's gain over replay larger at gap 1 than 15", gain_short_vs_long),
        ("fast-only satiation: region (s=W) beats replay", fast_only),
        ("grain x2 raises pleasure at best spread", grain(2.0)),
        ("grain x2 raises pleasure when choosing from menu", grain(2.0, what="choose")),
        ("grain x2 raises disliked share at fixed market", grain(2.0, what="dis")),
        ("grain x2 raises pleasure at fixed market", grain(2.0, what="fixed")),
        ("feature choice beats category choice", cat("category", "feature")),
        ("category choice beats random", cat("random", "category")),
        ("foothold: leave rule likes more of region than uniform", bdiff(dict(foothold=False), {})),
        ("foothold: anchor at center beats anchor at 1.5Q", bdiff(dict(dA=1.5), dict(dA=0.0))),
        ("foothold: learning width x2 raises share liked", lambda: bdiff({}, dict(WL=2 * P["WL"]))()),
        ("committed returns (uniform) beat foothold leave rule", bdiff({}, dict(policy="B", foothold=False))),
        ("constant bonus 1.2 b* gets leave rule to like region", bonus_test(1.2)),
        ("bonus 1.2 b* acquires more than 0.8 b* (threshold)", lambda: bonus_test(1.2)() - bonus_test(0.8)()),
    ]
    for i, (name, f) in enumerate(tests):
        r = ST.sweep(P, f, KEYS, draws=40, seed=i)
        v = r["vals"]
        print(f"   {name:52s} median {r['median']:+.3f}, middle half {r['q1']:+.3f} to {r['q3']:+.3f}, "
              f"holds (>0) in {100 * r['pos']:.0f}% of {r['n']} worlds, ties (=0) {100 * np.mean(v == 0):.0f}%")
