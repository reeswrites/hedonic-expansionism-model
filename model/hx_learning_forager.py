"""A forager that learns how much a source can grow: does it rediscover "return past the leave point"?

Why. In hx_foraging.py the leave rule (policy A) sees every source's next value (up to the
switch cost) but ignores the capital that later visits would add, so it almost never acquires a complex taste, while committed
returns (B) acquire about 2.8 of 4. That comparison is unfair to foraging theory: a forager that
*counted* future growth might return on its own. Policy D is that fairer rival.

Setup. Everything about the world is hx_foraging's (imported, not copied): its parameters P, its
habitat() draw, its feed versions, its distress, its sampling round, its habitat average E and its
leave rule for every choice that is not a committed return. Policies A, B and C are hx_foraging.run.
The slot loop is re-implemented here only to add D's beliefs; with D's additions switched off it
reproduces hx_foraging.run("A") exactly (checked at the top of the output).

What D knows and does not know.
  Known: the acquired-taste form of hx_acquired_taste (v = l0 + A_K (1 - e^{-S/sig_K}) h m, with
  A_K, sig_K, a_K, d_K functions of complexity K), its own capital count S, the slots since each
  visit, its distress, and familiar sources' and the feed's next value (as oracle-like as A).
  Unknown, per candidate: complexity K and baseline liking l0. D holds a grid posterior over K
  (prior: log K ~ N(log PRIOR_K, PRIOR_SD), calibrated to hx_foraging's candidates by default) and,
  given K, a conjugate Gaussian posterior on l0 (prior N(0, L0_SD)). It sees each experienced value
  with Gaussian noise NOISE and updates exactly (Bayes) after every visit.

D's rule (Gittins-like index, information value ignored). When a candidate has rested GAP slots, D
asks: if I used it every GAP slots for n more uses, what is the expected discounted surplus over
the habitat average, sum_j delta^{GAP j} (E[v_j] - SW - E), including the capital each use adds?
If the best n gives a positive surplus, D returns to it now ("committed return", as in B, oldest
first); otherwise it leaves it to the leave rule, which judges it by D's posterior-mean next value.
Leaving is not final: the index is re-checked every GAP slots. For a known source, max over n of
that sum > 0 is exactly "Gittins index above E"; with uncertainty, using the posterior-mean stream
ignores what a visit teaches, so D's index is a lower bound on the Bayesian Gittins index.
Two brackets:
  D*  knows each candidate's true K and l0 (no noise): "the leave rule, plus counting future growth".
  D+  values each return as if the next visit revealed K and l0 exactly: E_theta[max_n surplus],
      an upper bound on the Gittins index (the most information value a visit could have).
The Bayesian-optimal learner sits between D and D+.

Every new parameter in PD is invented ([assumed]); the acquired-taste fit and hx_foraging's P are
held as they are.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hx_acquired_taste as AT  # noqa: E402
import hx_foraging as HF  # noqa: E402  (setup, habitat, policies A/B/C)
import hx_stats as ST  # noqa: E402

PD = dict(
    DISC=0.001,      # 1 - delta per slot: delta = 0.999, as in hx_acquired_taste.value_of_trying [assumed]
    NOISE=0.2,       # sd of the forager's reading of each experienced value [assumed]
    PRIOR_K=6.0,     # prior median complexity of a new source; 6 = hx_foraging's CAND_K (calibrated) [assumed]
    PRIOR_SD=1.0,    # prior sd of log K (true candidates spread +-0.7 in log K) [assumed]
    L0_SD=1.0,       # prior sd of baseline liking l0, prior mean 0 [assumed]
)
L0_MU = 0.0
PD_KEYS = list(PD)
KG = np.logspace(-1, 2, 36)          # complexity grid, 0.1 to 100 [assumed]
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(7)
GH_W = GH_W / GH_W.sum()
N_CAP = 600                           # look-ahead cap in uses (2400 slots at GAP 4) [assumed]


def _stream(Ag, sg, ag, dg, S0, h0, m0, N, gap):
    """Learned gain of the next N uses spaced `gap` slots apart, for each row's parameters.
    h0, m0 = freshness and novelty just before the first use. Closed form of the affine recursion
    h_{j+1} = 1 - (1 - h_j (1 - a)) r, r = e^{-RHO (gap - 1)} (hx_foraging: gap-1 resting slots)."""
    P = HF.P
    j = np.arange(N)[None, :]
    out = []
    for x0, b, rate in ((h0, ag, P["RHO"]), (m0, dg, P["EPS"])):
        r = np.exp(-rate * (gap - 1))
        c = r * (1 - b)
        xs = (1 - r) / np.maximum(1 - c, 1e-12)
        out.append(xs[:, None] + c[:, None] ** j * (x0 - xs)[:, None])
    hb, mb = out
    Sj = S0 + 1 + j
    return Ag[:, None] * (1 - np.exp(-Sj / sg[:, None])) * hb * (1 - ag)[:, None] * mb * (1 - dg)[:, None]


# LIKED metric (as hx_choice_mix): a candidate counts if it had at least LIKED_N uses and the mean
# experienced value of its last LIKED_N uses is above 0 and more than LIKED_MARGIN above its l0
# [assumed measurement choice]. Reported by --liked; the main run reports the old metric
# ("acquired" = fresh liking > 0 and used in the last quarter).
LIKED_N, LIKED_MARGIN = 10, 0.5


def run_D(policy="D", F=None, s=0.0, seed=0, full=False, fm=None):
    """policy: 'D' (Bayesian, index without information value), 'D+' (information upper bound),
    'D*' (knows K and l0), 'A0' (D's machinery off: must equal hx_foraging.run('A'))."""
    P = HF.P
    fm = fm or HF.FEED_MODE
    K, l0, S = HF.habitat(seed)
    S, l0 = S.copy(), l0.copy()
    n = len(K)
    A, sig, a, d = np.array([AT.params(k) for k in K]).T
    A = A * (1 - P["SG"] * s)
    feed = F is not None
    if feed:   # same feed as hx_foraging.run
        fa = P["A_FEED"] if fm == "pure" else AT.A0
        A, sig = np.r_[A, F], np.r_[sig, 1e-9]
        a, d = np.r_[a, fa], np.r_[d, 0.0 if fm == "pure" else fa / 5]
        l0, S, K = np.r_[l0, 0.0], np.r_[S, 0.0], np.r_[K, 0.0]
        n += 1
    cand = np.zeros(n, bool)
    cand[HF.FAM:HF.FAM + HF.CAND] = True
    ci = np.where(cand)[0]
    h, m = np.ones(n), np.ones(n)
    rng = np.random.default_rng(seed)
    nrng = np.random.default_rng(10 ** 6 + seed)   # perception noise, separate stream
    H = int(P["H"])
    gap = max(1, int(round(P["GAP"])))
    rh, rm = np.exp(-P["RHO"]), np.exp(-P["EPS"])
    last = np.full(n, -10 ** 6)
    late_use = np.zeros(n, int)
    tries = np.zeros(n, int)
    vals = np.empty(H)
    hist = [[] for _ in range(n)]          # experienced values per source (LIKED metric)
    wanted = feed and fm == "wanted"
    fv, fw = (F if feed else 0.0), 0.0
    learner = policy in ("D", "D+")
    useD = policy != "A0"

    # beliefs (grid over K, conjugate l0 | K)
    Ag, sg, ag, dg = (np.asarray(x, float) for x in AT.params(KG))
    Ag = Ag * (1 - P["SG"] * s)
    logprior = -0.5 * ((np.log(KG) - np.log(PD["PRIOR_K"])) / PD["PRIOR_SD"]) ** 2
    s2, t2 = max(PD["NOISE"], 0.02) ** 2, PD["L0_SD"] ** 2
    nk = len(KG)
    bh, bm = np.ones((n, nk)), np.ones((n, nk))
    nob, sr, sr2 = np.zeros(n), np.zeros((n, nk)), np.zeros((n, nk))
    cache = {}
    open_ = np.zeros(n, bool)
    evald = np.full(n, -10 ** 6)
    first_close = np.full(n, -1)          # tries at the first time D stopped committing
    below = np.zeros(n, int)              # candidate uses before its value first reached the habitat average
    reached = np.zeros(n, bool)
    delta = 1 - PD["DISC"]

    # look-ahead tables for the grid (fixed within a run): the closed form of _stream, precomputed
    jj = np.arange(N_CAP)[None, :]
    tab = []
    for b, rate in ((ag, P["RHO"]), (dg, P["EPS"])):
        r = np.exp(-rate * (gap - 1))
        c = r * (1 - b)
        tab.append(((1 - r) / np.maximum(1 - c, 1e-12), c[:, None] ** jj))
    (hs_g, Ph), (ms_g, Pm) = tab
    Ej = np.exp(-jj / sg[:, None])
    coef = (Ag * (1 - ag) * (1 - dg))[:, None]

    def gstream(S0, h0, m0, N):
        hb = hs_g[:, None] + Ph[:, :N] * (h0 - hs_g)[:, None]
        mb = ms_g[:, None] + Pm[:, :N] * (m0 - ms_g)[:, None]
        return coef * (1 - np.exp(-(S0 + 1) / sg)[:, None] * Ej[:, :N]) * hb * mb

    def post(i):
        if i not in cache:
            k = nob[i]
            ll = -0.5 * (sr2[i] / s2 - t2 * sr[i] ** 2 / (s2 * (s2 + k * t2))) - 0.5 * np.log(1 + k * t2 / s2)
            lw = logprior + ll
            w = np.exp(lw - lw.max())
            cache[i] = (w / w.sum(), L0_MU + t2 * sr[i] / (s2 + k * t2), 1 / (1 / t2 + k / s2))
        return cache[i]

    def grid_hm(i, t):
        rec = t - last[i] - 1
        return 1 - (1 - bh[i]) * rh ** rec, 1 - (1 - bm[i]) * rm ** rec

    def belief_pred(i, t):
        w, mu, _ = post(i)
        h0, m0 = grid_hm(i, t)
        g = Ag * (1 - np.exp(-(S[i] + 1) / sg)) * h0 * (1 - ag) * m0 * (1 - dg)
        return float(w @ (mu + g))

    def index(i, t, E):
        N = int(min(N_CAP, max(1, (H - t + gap - 1) // gap)))
        disc = delta ** (gap * np.arange(N))
        Dc = np.cumsum(disc)
        if policy == "D*":
            g = _stream(A[i:i + 1], sig[i:i + 1], a[i:i + 1], d[i:i + 1], S[i], h[i:i + 1], m[i:i + 1], N, gap)[0]
            return np.cumsum(disc * (l0[i] + g - P["SW"] - E)).max()
        w, mu, var = post(i)
        h0, m0 = grid_hm(i, t)
        Gc = np.cumsum(disc * (gstream(S[i], h0, m0, N) - P["SW"] - E), axis=1)
        if policy == "D":
            return (w @ (mu[:, None] * Dc + Gc)).max()
        l0q = mu[:, None] + np.sqrt(var) * GH_X[None, :]                   # D+: E_theta[max_n]
        best = (l0q[:, :, None] * Dc[None, None, :] + Gc[:, None, :]).max(axis=2)
        return float(w @ (best @ GH_W))

    def predict():
        return l0 + A * (1 - np.exp(-(S + 1) / sig)) * h * (1 - a) * m * (1 - d)

    cur, E = -1, None
    order = list(range(n))
    for t in range(H):
        if t < len(order):
            i = order[t]
        else:
            pred = predict()
            if learner:
                for c in ci:
                    pred[c] = belief_pred(c, t)
            if wanted and rng.random() < P["PI"]:
                pred[-1] = P["SAL"] * (fv + fw)
            due = np.array([], int)
            if useD:
                for c in ci:
                    if t - last[c] >= gap and t - evald[c] >= gap:
                        open_[c] = index(c, t, E) > 0
                        evald[c] = t
                        if not open_[c] and first_close[c] < 0:
                            first_close[c] = tries[c]
                due = np.where(open_ & (t - last >= gap))[0]
            if len(due):
                i = due[np.argmin(last[due])]
            else:
                if pred[cur] >= E:
                    i = cur
                else:
                    good = pred >= E
                    pool = good if good.any() else np.ones(n, bool)
                    i = int(np.argmax(np.where(pool, pred, -np.inf)))
        S[i] += 1
        h[i] *= 1 - a[i]
        m[i] *= 1 - d[i]
        v = l0[i] + A[i] * (1 - np.exp(-S[i] / sig[i])) * h[i] * m[i]
        sw = i != cur and not (feed and i == n - 1)
        if sw:
            v -= P["SW"]
        vals[t] = v
        hist[i].append(v + (P["SW"] if sw else 0.0))
        if cand[i] and not reached[i]:
            if t >= len(order) and v + (P["SW"] if sw else 0.0) >= E:
                reached[i] = True
            else:
                below[i] += 1
        E = v if E is None else (E + (v - E) / (t + 1) if t < len(order) else E + P["EMA"] * (v - E))
        if learner and cand[i]:       # Bayes update from a noisy reading of the experienced value
            rec = t - last[i] - 1
            bh[i] = (1 - (1 - bh[i]) * rh ** rec) * (1 - ag)
            bm[i] = (1 - (1 - bm[i]) * rm ** rec) * (1 - dg)
            gp = Ag * (1 - np.exp(-S[i] / sg)) * bh[i] * bm[i]
            y = v + (P["SW"] if sw else 0.0) + PD["NOISE"] * nrng.standard_normal()
            r = y - gp - L0_MU
            nob[i] += 1
            sr[i] += r
            sr2[i] += r * r
            cache.pop(i, None)
        tries[i] += cand[i]
        last[i] = t
        if t >= 0.75 * H:
            late_use[i] += 1
        cur = i
        rec_m = np.ones(n, bool)
        rec_m[i] = False
        h[rec_m] = 1 - (1 - h[rec_m]) * rh
        m[rec_m] = 1 - (1 - m[rec_m]) * rm
        if feed and fm == "pure":
            m[-1] = 1.0
        if wanted:
            if i == n - 1:
                fv += P["ETA"] * (v - fv)
                fw += P["SENS"]
            fw *= 1 - P["WDECAY"]
    fresh = l0 + A * (1 - np.exp(-S / sig))
    acq = int((cand & (fresh > 0) & (late_use > 0)).sum())
    likedx = sum(int(len(hist[c]) >= LIKED_N and np.mean(hist[c][-LIKED_N:]) > max(0.0, l0[c] + LIKED_MARGIN))
                 for c in ci)
    out = dict(acq=acq, pl=vals.mean(), late=vals[-H // 3:].mean(),
               feed=(late_use[-1] / late_use.sum()) if feed else 0.0, liked=int((cand & (fresh > 0)).sum()),
               likedx=likedx, tries=tries[ci].mean(), below=below[ci].mean(), quit=np.where(first_close[ci] >= 0, first_close[ci], tries[ci]))
    if full:
        out.update(fresh=fresh, S=S, late_use=late_use, l0=l0, K=K, tries_each=tries[ci],
                   first_close=first_close[ci])
    return out


_CACHE = {}


def run_any(pol, **kw):
    """Policy A/B/C from hx_foraging.run, D variants from run_D; memoized on every parameter."""
    key = (pol, HF.FEED_MODE, tuple(HF.P.items()), tuple(PD.items()), tuple(sorted(kw.items())))
    if key not in _CACHE:
        _CACHE[key] = HF.run(pol, **kw) if pol in "ABC" else run_D(pol, **kw)
    return _CACHE[key]


KEYS5 = ("acq", "pl", "late", "feed", "liked")


def avg(pol, seeds, **kw):
    rs = [run_any(pol, seed=sd, **kw) for sd in range(seeds)]
    out = {k: np.mean([r[k] for r in rs]) for k in KEYS5}
    out["tries"] = np.mean([r.get("tries", np.nan) for r in rs]) if pol not in "ABC" else np.nan
    out["below"] = np.mean([r.get("below", np.nan) for r in rs]) if pol not in "ABC" else np.nan
    if pol not in "ABC":
        q = np.concatenate([r["quit"] for r in rs])
        out["quit1"] = np.mean(q <= 1)          # share of candidates D stopped committing to after <= 1 try
    return out


def paired(pa, pb, key, seeds, **kw):
    return ST.paired(lambda sd: run_any(pa, seed=sd, **kw)[key], lambda sd: run_any(pb, seed=sd, **kw)[key], seeds)


def sweep2(effect, draws=40, seed=0, spread=3.0):
    """hx_stats.sweep over hx_foraging's KEYS and D's PD keys at once (same log-uniform 3x redraw)."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(draws):
        with ST.perturbed(HF.P, rng, HF.KEYS, spread), ST.perturbed(PD, rng, PD_KEYS, spread):
            vals.append(effect())
    v = np.array(vals)
    return dict(median=np.median(v), q1=np.percentile(v, 25), q3=np.percentile(v, 75),
                pos=(v > 0).mean(), zero=(v == 0).mean(), n=len(v), vals=v)


SEEDS = HF.SEEDS
POLS = [("A", "A leave rule (oracle)"), ("B", "B return N times"), ("C", "C continue-prob"),
        ("D*", "D* knows K, l0"), ("D", "D learns (Bayes)"), ("D+", "D+ info upper bnd")]


def fmt(r):
    s = (f"acquired {r['acq']:.2f}/{HF.CAND}  pleasure {r['pl']:+.3f}  late {r['late']:+.3f}  "
         f"feed {r['feed']:4.0%}")
    if not np.isnan(r.get("tries", np.nan)):
        s += (f"  uses/cand {r['tries']:5.0f}, below avg {r['below']:4.1f}  stopped after <=1 try {r['quit1']:4.0%}")
    return s


class _Set:
    """Temporarily set entries of a parameter dict."""
    def __init__(self, D, **kw):
        self.D, self.kw = D, kw

    def __enter__(self):
        self.old = {k: self.D[k] for k in self.kw}
        self.D.update(self.kw)

    def __exit__(self, *a):
        self.D.update(self.old)


def liked_report(seeds=20):
    """--liked: the LIKED metric next to the old one, at defaults (no robustness sweep)."""
    print(__doc__.split("\n")[0])
    print(f"LIKED (>= {LIKED_N} uses; mean experienced value of the last {LIKED_N} > max(0, l0 + {LIKED_MARGIN})) "
          f"vs old 'acquired' (fresh liking > 0 and used in the last quarter); {seeds} seeds, of {HF.CAND} candidates")
    print("  A0 = the leave rule (reproduces hx_foraging policy A exactly)")
    cases = [("default (calm, no feed)", {}, {}), ("feed F = 1.0", dict(F=1.0), {}),
             ("distress s = 0.5", dict(s=0.5), {}), ("distress s = 0.75", dict(s=0.75), {}),
             ("pessimistic prior (median K 1)", {}, dict(PRIOR_K=1.0))]
    for lab, kw, pd in cases:
        old_pd = dict(PD)
        PD.update(pd)
        try:
            row = []
            for pol in ("A0", "D", "D*", "D+"):
                rs = [run_D(pol, seed=sd, **kw) for sd in range(seeds)]
                row.append(f"{pol} {np.mean([r['likedx'] for r in rs]):.2f} (old {np.mean([r['acq'] for r in rs]):.2f})")
        finally:
            PD.clear()
            PD.update(old_pd)
        print(f"  {lab:32s} " + " | ".join(row))


if __name__ == "__main__" and "--liked" in sys.argv:
    liked_report()
    sys.exit()

if __name__ == "__main__":
    print(__doc__.split("\n")[0])
    print(f"Acquired-taste fit reused: A1={AT.A1:.2f} s1={AT.S1:.2f} a0={AT.A0:.3f}")
    print("hx_foraging parameters (unchanged):", ", ".join(f"{k}={v:g}" for k, v in HF.P.items()))
    print("New parameters for D [assumed]:", ", ".join(f"{k}={v:g}" for k, v in PD.items()),
          f"; K grid {KG[0]:g}-{KG[-1]:g} ({len(KG)} pts), look-ahead cap {N_CAP} uses")
    ok = all(abs(HF.run("A", seed=sd, F=F, s=s)["late"] - run_D("A0", seed=sd, F=F, s=s)["late"]) < 1e-12
             and HF.run("A", seed=sd, F=F, s=s)["acq"] == run_D("A0", seed=sd, F=F, s=s)["acq"]
             for sd in range(5) for F in (None, 1.0) for s in (0.0, 0.5))
    print(f"Check: D's loop with its additions off reproduces hx_foraging.run('A') exactly: {'yes' if ok else 'NO'}")
    print(f"Habitat as hx_foraging: {HF.FAM} familiar + {HF.CAND} complex candidates, {SEEDS} seeds")
    print("'uses/cand' = mean uses per candidate over the horizon; 'below avg' = uses before the"
          " candidate's value (before switch cost) first reached the habitat average E, i.e. how long the forager"
          " persisted through the not-yet-liked phase (B persists up to N_TRY=12 uses by design);"
          " 'stopped after <=1 try' = share of candidates D first declined to return to after only its sampling try")

    print("\n1. No feed, calm forager (s=0); means over seeds")
    for pol, name in POLS:
        print(f"  {name:22s} " + fmt(avg(pol, SEEDS)))
    for pa, pb in [("A", "D"), ("B", "D"), ("A", "D*"), ("D", "D+")]:
        for key, lab in [("acq", "acquired"), ("late", "long-run pleasure")]:
            print(f"  {pb} - {pa}, {lab}: " + ST.fmt_paired(paired(pa, pb, key, SEEDS)))

    r = run_D("D", seed=0, full=True)
    print("  seed 0, D: candidate K=" + " ".join(f"{k:.1f}" for k in r["K"][HF.FAM:HF.FAM + HF.CAND]) +
          "  l0=" + " ".join(f"{x:+.2f}" for x in r["l0"][HF.FAM:HF.FAM + HF.CAND]) +
          "  uses=" + " ".join(str(x) for x in r["tries_each"]) +
          "  first stopped committing after (tries; -1 never)=" + " ".join(str(x) for x in r["first_close"]))

    print("\n2. What would stop D from returning? One knob at a time (no feed, calm); B for reference:"
          f" acquired {avg('B', SEEDS)['acq']:.2f}, late {avg('B', SEEDS)['late']:+.3f}")
    knobs = [("PRIOR_K", "prior median complexity (pessimism)", [0.3, 0.5, 1.0, 2.0, 6.0, 18.0]),
             ("PRIOR_SD", "prior sd of log K (calibrated median 6)", [0.25, 0.5, 1.0, 2.0]),
             ("NOISE", "noise in reading experienced value", [0.0, 0.2, 0.5, 1.0, 2.0]),
             ("DISC", "discounting 1 - delta per slot", [0.0001, 0.001, 0.003, 0.01, 0.03])]
    for key, lab, xs in knobs:
        print(f"  {lab} ({key}):")
        for x in xs:
            with _Set(PD, **{key: x}):
                rd = avg("D", SEEDS)
                row = (f"   {key}={x:<7g} D acquired {rd['acq']:.2f} late {rd['late']:+.3f} below-avg returns"
                       f" {rd['below']:5.1f} stopped<=1 {rd['quit1']:4.0%}")
                if key in ("PRIOR_K", "PRIOR_SD"):
                    rp = avg("D+", SEEDS)
                    row += f" | D+ acquired {rp['acq']:.2f} late {rp['late']:+.3f} stopped<=1 {rp['quit1']:4.0%}"
                print(row)
    print("  pessimistic prior (PRIOR_K=1) with noise:")
    for x in [0.0, 0.2, 0.5, 1.0]:
        with _Set(PD, PRIOR_K=1.0, NOISE=x):
            rd = avg("D", SEEDS)
            print(f"   NOISE={x:<4g} D acquired {rd['acq']:.2f} late {rd['late']:+.3f} stopped<=1 {rd['quit1']:4.0%}")
    print("  pessimistic prior (PRIOR_K=1) with impatience:")
    for x in [0.0003, 0.001, 0.003, 0.01]:
        with _Set(PD, PRIOR_K=1.0, DISC=x):
            rd = avg("D", SEEDS)
            print(f"   DISC={x:<6g} D acquired {rd['acq']:.2f} late {rd['late']:+.3f} stopped<=1 {rd['quit1']:4.0%}")
    print("  candidates that may never be worth it: mean initial dislike CAND_L0 (default 0.6); B returns regardless")
    for cl in [0.6, 1.5, 2.5, 3.5]:
        with _Set(HF.P, CAND_L0=cl):
            ra, rb, rd, rs = avg("A", SEEDS), avg("B", SEEDS), avg("D", SEEDS), avg("D*", SEEDS)
            print(f"   CAND_L0={cl:.1f}: liked under B {rb['liked']:.2f} | A {ra['acq']:.2f} {ra['late']:+.3f} | "
                  f"B {rb['acq']:.2f} {rb['late']:+.3f} | D* {rs['acq']:.2f} {rs['late']:+.3f} | "
                  f"D {rd['acq']:.2f} {rd['late']:+.3f}   (acquired, late)")
    print("  habitat richness FAM_L0 (familiar baseline liking):")
    for fl in [-0.6, -0.3, 0.0, 0.3, 0.6]:
        with _Set(HF.P, FAM_L0=fl):
            ra, rb, rd, rs = avg("A", SEEDS), avg("B", SEEDS), avg("D", SEEDS), avg("D*", SEEDS)
            print(f"   FAM_L0={fl:+.1f}: A {ra['acq']:.2f} {ra['late']:+.3f} | B {rb['acq']:.2f} {rb['late']:+.3f} | "
                  f"D* {rs['acq']:.2f} {rs['late']:+.3f} | D {rd['acq']:.2f} {rd['late']:+.3f}   (acquired, late)")

    print("\n3. Realistic feed (hx_foraging default 'wanted': adapts, half the time chosen by an inflated urge)")
    for hab, fl in [("default habitat (FAM_L0=+0.3)", HF.P["FAM_L0"]), ("poor habitat (FAM_L0=-0.3)", -HF.P["FAM_L0"])]:
        print(f"  {hab}")
        with _Set(HF.P, FAM_L0=fl):
            for F in [None, 1.0, 2.4]:
                rows = {p: avg(p, SEEDS, F=F) for p in ("A", "B", "C", "D*", "D")}
                print(f"   feed {'none' if F is None else F:>4}: " + " | ".join(
                    f"{p} {rows[p]['acq']:.2f} {rows[p]['late']:+.3f} {rows[p]['feed']:3.0%}" for p in rows) +
                    "   (acquired, late, feed share)")

    print("\n4. Distress s (learned gain x(1 - SG s); D knows its own distress)")
    for F in [None, 1.0]:
        print(f"  feed {'none' if F is None else F}:")
        for s in [0.0, 0.25, 0.5, 0.75]:
            rows = {p: avg(p, SEEDS, F=F, s=s) for p in ("A", "B", "C", "D")}
            print(f"   s={s:.2f}  acquired " + " ".join(f"{p} {rows[p]['acq']:.2f}" for p in rows) +
                  " | late " + " ".join(f"{p} {rows[p]['late']:+.3f}" for p in rows) +
                  f" | D-A late {rows['D']['late'] - rows['A']['late']:+.3f}  B-A {rows['B']['late'] - rows['A']['late']:+.3f}")

    print("\n5. Robustness: hx_foraging's invented parameters AND D's (PD) redrawn log-uniformly within 3x;"
          " effect per world = mean over 4 seeds; feed = wanted")
    print("   Redrawn:", ", ".join(HF.KEYS + PD_KEYS), "(acquired-taste fit and K grid held fixed)")
    SW_SEEDS = 4

    def m1(pol, key, **kw):
        return np.mean([run_any(pol, seed=sd, **kw)[key] for sd in range(SW_SEEDS)])

    def dd(pa, pb, key, **kw):
        return lambda: m1(pb, key, **kw) - m1(pa, key, **kw)

    def poor(f):
        def g():
            with _Set(HF.P, FAM_L0=-abs(HF.P["FAM_L0"])):
                return f()
        return g

    def pess(f):
        def g():
            with _Set(PD, PRIOR_K=PD["PRIOR_K"] / 6):
                return f()
        return g

    def tol(f, eps):   # within eps of zero counts as "matches"
        return lambda: eps - abs(f())

    tests = [
        ("D acquires more than A (no feed)", dd("A", "D", "acq")),
        ("D long-run pleasure > A (no feed)", dd("A", "D", "late")),
        ("D long-run pleasure > A (feed F=1.0)", dd("A", "D", "late", F=1.0)),
        ("poor habitat: D long-run pleasure > A (feed F=1.0)", poor(dd("A", "D", "late", F=1.0))),
        ("D acquires at least as much as B (no feed; >= counts)", lambda: dd("B", "D", "acq")() + 1e-9),
        ("D long-run pleasure > B (no feed)", dd("B", "D", "late")),
        ("D matches B's acquisitions within 0.5 of 4 (no feed)", tol(dd("B", "D", "acq"), 0.5)),
        ("D* (knows K, l0) acquires more than A (no feed)", dd("A", "D*", "acq")),
        ("prior 6x more pessimistic cuts D's acquisitions", lambda: m1("D", "acq") - pess(lambda: m1("D", "acq"))()),
        ("6x-pessimistic prior: D still acquires more than A", pess(dd("A", "D", "acq"))),
        ("distress s=0.5 shrinks D's long-run edge over A", lambda: dd("A", "D", "late")() - dd("A", "D", "late", s=0.5)()),
        ("poor habitat: feed F=1.0 cuts D's acquisitions", poor(lambda: m1("D", "acq") - m1("D", "acq", F=1.0))),
    ]
    for i, (name, f) in enumerate(tests):
        r = sweep2(f, draws=40, seed=0)   # the same 40 worlds for every test
        print(f"   {name:56s} median {r['median']:+.3f}, middle half {r['q1']:+.3f} to {r['q3']:+.3f}, "
              f"holds (>0) in {100 * r['pos']:.0f}% of {r['n']} worlds, ties (=0) {100 * r['zero']:.0f}%", flush=True)
