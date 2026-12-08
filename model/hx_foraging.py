"""Pleasure foraging: a leave rule versus a return rule, and what an engineered feed does to both.

Framing. Pleasures are patches that deplete with use and regrow with rest (freshness h, slow
novelty m). The forager carries a state (distress s) and a "digestion" capital S per source:
the acquired-taste mechanism of hx_acquired_taste.py, reused unchanged (its calibrated A1, s1,
a0 and its complexity forms). Each slot the forager uses exactly one source; every other source
recovers for one slot. Experienced value of a use of source i (as in hx_acquired_taste.stream):
    S_i += 1; h_i *= 1 - a_K; m_i *= 1 - d_K
    v = l0_i + A_K (1 - exp(-S_i / sig_K)) (1 - SG*s) h_i m_i      (minus SW on a switch)

The habitat. FAM familiar sources (already learned, liked), CAND complex candidates (low or
negative initial liking l0, capital 0, high K), optionally a FEED: always available, no switch
cost, immediate value F, no capital (K = 0, nothing to learn). Three versions:
  pure     (first draft) novelty never wears off (m = 1), mild satiation A_FEED.
  adapted  satiates and wears like any K = 0 source (a = a0, d = a0/5), recovers with rest.
  wanted   (default) adapted, and with probability PI the urge steers: the feed is scored by the
           wanting signal of hx_combined.py, SAL * (cached value + sensitization), where the
           cached value tracks experienced value at rate ETA and sensitization grows SENS per use
           and decays WDECAY per slot. Wanting overstates the feed's experienced value.

Policies. All three first sample every source once. Then:
  A  MVT / Charnov: track the habitat average rate E (running mean of experienced value, rate
     EMA). Stay on the current source while its predicted next value is >= E; otherwise leave
     for the best source whose predicted value is >= E (if none, the best source). Predicted
     value is the true next value up to the switch cost, the generous "oracle" version, so A
     never undervalues a source's present state: predict() counts the capital the next use adds
     (S + 1) but not the capital of later uses, and leaves out the switch cost SW, so for any
     source other than the current one it overstates the next experienced value by SW.
     proofs/F1_leave_rule.md proves when A never returns to a once-sampled candidate.
  B  Return past the leave point: as A, but each candidate is revisited for N_TRY tries
     regardless of its current value; then it joins A's pool and is judged by A. "Tries" counts
     every use of the candidate, including the sampling-round use and any use A makes during the
     trial window, so N_TRY = 12 means 11 returns after the first sample. A candidate is due
     once at least GAP slots have passed since its last use; one due candidate is served per
     slot, the one used longest ago first, so with several candidates the spacing can exceed GAP.
  C  Continue-probability rule (hx_acquired_taste.p_acquire, Delaney et al.): try a candidate
     w.p. P0(1-s); after each try with v <= 0 continue w.p. C0(1-s), else file it as bad for
     good; otherwise as B.

Measures. Acquired = candidates with fresh liking l0 + gain(S) > 0 at the end that were still
in the diet (used in the last quarter): "liked AND still used". `liked` counts fresh liking > 0
alone (a once-sampled candidate can count there but not in `acq`). Later scripts add LIKED,
sustained experienced liking (see the README's note on what "acquired" means). Pleasure = mean experienced value per slot over the
whole horizon and over its last third (long run).

Every parameter in P is invented ([assumed]); the acquired-taste fit is held fixed.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hx_acquired_taste as AT  # noqa: E402  (calibrated Berlyne two-factor fit, reused)
import hx_stats as ST  # noqa: E402

P = dict(
    RHO=AT.RHO, EPS=AT.EPS,   # freshness and novelty recovery per slot (same as hx_acquired_taste)
    H=3000.0,                 # horizon in slots [assumed]
    EMA=0.02,                 # learning rate of the habitat average [assumed]
    SW=0.10,                  # switch (travel) cost [assumed]
    N_TRY=12.0, GAP=4.0,      # policy B/C: tries and spacing [assumed; "every few days"]
    P0=0.6, C0=0.8,           # policy C: try and continue probabilities (hx_acquired_taste)
    SG=0.5,                   # distress scales the learned gain by 1 - SG*s (hx_acquired_taste option)
    A_FEED=0.05,              # "pure" feed's satiation per use [assumed]
    PI=0.5,                   # "wanted" feed: chance the urge steers a choice (hx_combined DEFAULT pi)
    SAL=1.6, SENS=0.2,        # feed salience and sensitization per use (hx_combined SAL/SENS for feed)
    ETA=0.5, WDECAY=0.1,      # cached-value learning rate, sensitization decay per slot (hx_combined)
    FAM_L0=0.3,               # familiar sources' mean baseline liking, spread +-50% [assumed]
    FAM_K=0.5,                # familiar sources' complexity (fresh liking l0 + A_K ~ 1.3) [assumed]
    CAND_K=6.0,               # candidates' median complexity [assumed]
    CAND_L0=0.6,              # candidates' mean initial dislike |l0|, spread x0.25-1.75 [assumed]
)
FAM, CAND = 3, 4
FEED_MODE = "wanted"   # default feed: adapts and is chosen by an inflated wanting signal


def habitat(seed):
    """Draw one habitat: familiar and candidate sources. Shapes per seed, scale from P."""
    r = np.random.default_rng(1000 + seed)
    K = np.r_[P["FAM_K"] * np.exp(r.uniform(-0.5, 0.5, FAM)),
              P["CAND_K"] * np.exp(r.uniform(-0.7, 0.7, CAND))]
    l0 = np.r_[P["FAM_L0"] * r.uniform(0.5, 1.5, FAM),
               -P["CAND_L0"] * r.uniform(0.25, 1.75, CAND)]
    S0 = np.r_[np.full(FAM, 30.0), np.zeros(CAND)]
    return K, l0, S0


def run(policy, F=None, s=0.0, seed=0, full=False, fm=None):
    fm = fm or FEED_MODE
    K, l0, S = habitat(seed)
    S = S.copy()
    n = len(K)
    par = np.array([AT.params(k) for k in K])
    A, sig, a, d = par.T
    A = A * (1 - P["SG"] * s)
    feed = F is not None
    if feed:   # feed is the last source: value F*h*m from the first use (nothing to learn, no capital)
        # "pure": mild satiation, novelty never wears. "adapted"/"wanted": satiates and wears like a
        # K=0 source (a = a0, d = a0/5) and recovers with rest like every other source.
        fa = P["A_FEED"] if fm == "pure" else AT.A0
        A, sig = np.r_[A, F], np.r_[sig, 1e-9]
        a, d = np.r_[a, fa], np.r_[d, 0.0 if fm == "pure" else fa / 5]
        l0, S, K = np.r_[l0, 0.0], np.r_[S, 0.0], np.r_[K, 0.0]
        n += 1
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
    vals = np.empty(H)
    wanted = feed and fm == "wanted"
    fv, fw = (F if feed else 0.0), 0.0          # feed's cached value and sensitization (hx_combined)

    def predict():
        Sn = S + 1
        return l0 + A * (1 - np.exp(-Sn / sig)) * h * (1 - a) * m * (1 - d)

    cur, E = -1, None
    order = list(range(n))                         # sampling round
    for t in range(H):
        if t < len(order):
            i = order[t]
        else:
            pred = predict()
            if wanted and rng.random() < P["PI"]:      # the urge steers: the feed is scored by wanting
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
        # use source i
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
        cur = i
        # recovery of everything else for one slot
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
    acq = int((cand & (fresh > 0) & (late_use > 0)).sum())
    out = dict(acq=acq, pl=vals.mean(), late=vals[-H // 3:].mean(),
               feed=(late_use[-1] / late_use.sum()) if feed else 0.0, liked=int((cand & (fresh > 0)).sum()))
    if full:
        out.update(fresh=fresh, S=S, late_use=late_use, l0=l0, K=K)
    return out


def avg(policy, seeds, **kw):
    rs = [run(policy, seed=sd, **kw) for sd in range(seeds)]
    return {k: np.mean([r[k] for r in rs]) for k in ("acq", "pl", "late", "feed", "liked")}


def paired(pa, pb, key, seeds, **kw):
    return ST.paired(lambda sd: run(pa, seed=sd, **kw)[key], lambda sd: run(pb, seed=sd, **kw)[key], seeds)


KEYS = [k for k in P if k not in ("RHO", "EPS", "P0", "C0")] + ["RHO", "EPS"]
FS = [None, 0.6, 1.0, 1.4, 1.8, 2.4]
SEEDS = 20


def fmt_r(r):
    return f"acquired {r['acq']:.2f}/{CAND}  pleasure {r['pl']:+.3f}  late {r['late']:+.3f}  feed share {r['feed']:4.0%}"


if __name__ == "__main__":
    print(__doc__.split("\n")[0])
    print(f"Acquired-taste fit reused: A1={AT.A1:.2f} s1={AT.S1:.2f} a0={AT.A0:.3f}")
    print("Invented parameters:", ", ".join(f"{k}={v:g}" for k, v in P.items()))
    print(f"Habitat: {FAM} familiar + {CAND} complex candidates, {SEEDS} seeds (each seed redraws the sources)")
    r0 = run("A", seed=0, full=True)
    print("  seed 0 sources: K=" + " ".join(f"{k:.1f}" for k in r0["K"]) +
          "  l0=" + " ".join(f"{x:+.2f}" for x in r0["l0"]))

    print("\n1. Leave rule vs return rule, no feed, calm forager (s=0); means over seeds")
    for pol, name in [("A", "A MVT leave rule"), ("B", "B return N times"), ("C", "C continue-prob")]:
        print(f"  {name:18s} " + fmt_r(avg(pol, SEEDS)))
    for key, lab in [("acq", "acquired tastes"), ("late", "long-run pleasure (last third)"),
                     ("pl", "pleasure, whole horizon")]:
        print(f"  B - A, {lab}: " + ST.fmt_paired(paired("A", "B", key, SEEDS)))
    print(f"  C - A, acquired tastes: " + ST.fmt_paired(paired("A", "C", "acq", SEEDS)))

    print("\n1b. B's number of tries N (gap fixed), calm forager: acquired / long-run pleasure")
    old = P["N_TRY"]
    for N in [1, 3, 6, 12, 24, 48]:
        P["N_TRY"] = N
        r = avg("B", SEEDS)
        print(f"  N={N:2d}: acquired {r['acq']:.2f}  late {r['late']:+.3f}  whole {r['pl']:+.3f}")
    P["N_TRY"] = old

    print("\n1c. Habitat richness without a feed: familiar sources' baseline liking FAM_L0 (calm)")
    old = P["FAM_L0"]
    for fl in [-0.6, -0.3, 0.0, 0.3, 0.6]:
        P["FAM_L0"] = fl
        ra, rb = avg("A", SEEDS), avg("B", SEEDS)
        print(f"  FAM_L0={fl:+.1f}: A acquired {ra['acq']:.2f} late {ra['late']:+.3f} | "
              f"B acquired {rb['acq']:.2f} late {rb['late']:+.3f}")
    P["FAM_L0"] = old

    print("\n2. Engineered feed: raise its value F, in two habitats and three versions of the feed")
    print("   pure    = first draft: mild satiation, novelty never wears, chosen by its true value")
    print("   adapted = satiates and wears like any K=0 source, recovers with rest")
    print("   wanted  = adapted, and half the time (PI) scored by wanting SAL*(cached value + sensitization)")
    print("             instead of its true next value (the default feed from here on)")
    for hab, fl in [("default habitat (FAM_L0=+0.3)", P["FAM_L0"]), ("poor habitat (FAM_L0=-0.3)", -P["FAM_L0"])]:
        old = P["FAM_L0"]
        P["FAM_L0"] = fl
        print(f"  {hab}")
        print("   feed     F     | A: acquired  late   feed% | B: acquired  late   feed% | C: acquired late | B-A late")
        for fm in ["pure", "adapted", "wanted"]:
            for F in FS:
                if F is None and fm != "pure":
                    continue
                ra, rb, rc = (avg(p, SEEDS, F=F, fm=fm) for p in "ABC")
                lab = "none " if F is None else f"{F:4.1f} "
                print(f"   {fm if F is not None else '-':8s} {lab} |   {ra['acq']:.2f}   {ra['late']:+.3f}  {ra['feed']:4.0%} |   "
                      f"{rb['acq']:.2f}   {rb['late']:+.3f}  {rb['feed']:4.0%} |   {rc['acq']:.2f}  {rc['late']:+.3f} | "
                      f"{rb['late'] - ra['late']:+.3f}")
        P["FAM_L0"] = old
    print("   Best liking the candidates could reach (fresh l0 + A_K, mean over seeds): %.2f" % np.mean(
        [np.mean(habitat(sd)[1][FAM:] + [AT.params(k)[0] for k in habitat(sd)[0][FAM:]]) for sd in range(SEEDS)]))

    print("\n3. Forager state: distress s (learned gain x(1 - SG s); C's try/continue x(1 - s))")
    for F in [None, 1.0]:
        print(f"  feed {'none' if F is None else F}:")
        for s in [0.0, 0.25, 0.5, 0.75]:
            ra, rb, rc = (avg(p, SEEDS, F=F, s=s) for p in "ABC")
            print(f"   s={s:.2f}  acquired A {ra['acq']:.2f} B {rb['acq']:.2f} C {rc['acq']:.2f} | "
                  f"late A {ra['late']:+.3f} B {rb['late']:+.3f} C {rc['late']:+.3f} | B-A late {rb['late'] - ra['late']:+.3f}")

    print("\n4. Robustness: invented parameters redrawn log-uniformly within 3x (hx_stats.sweep);"
          " effect per world = mean over 4 seeds; feed = wanted unless marked PURE")
    print("   Redrawn:", ", ".join(KEYS), "(the acquired-taste fit held fixed)")
    SW_SEEDS = 4

    def d(pa, pb, key, **kw):
        return lambda: np.mean([run(pb, seed=sd, **kw)[key] - run(pa, seed=sd, **kw)[key] for sd in range(SW_SEEDS)])

    def m1(pol, key, **kw):
        return np.mean([run(pol, seed=sd, **kw)[key] for sd in range(SW_SEEDS)])

    def poor(f):   # the same effect in the poor habitat: familiar baseline liking flipped negative
        def g():
            old = P["FAM_L0"]
            P["FAM_L0"] = -abs(old)
            try:
                return f()
            finally:
                P["FAM_L0"] = old
        return g

    tests = [
        ("B acquires more than A (no feed)", d("A", "B", "acq")),
        ("B long-run pleasure > A (no feed)", d("A", "B", "late")),
        ("B long-run pleasure > A (feed F=1.0)", d("A", "B", "late", F=1.0)),
        ("A acquires more in a poor habitat than default", lambda: poor(lambda: m1("A", "acq"))() - m1("A", "acq")),
        ("poor habitat: feed F=1.0 cuts A's acquisitions", poor(lambda: m1("A", "acq") - m1("A", "acq", F=1.0))),
        ("poor habitat: feed F=1.0 cuts B's acquisitions", poor(lambda: m1("B", "acq") - m1("B", "acq", F=1.0))),
        ("poor habitat: feed cuts A's acquisitions more than B's", poor(lambda: (m1("A", "acq") - m1("A", "acq", F=1.0))
         - (m1("B", "acq") - m1("B", "acq", F=1.0)))),
        ("poor habitat: B long-run pleasure > A (feed F=1.0)", poor(d("A", "B", "late", F=1.0))),
        ("poor habitat: PURE feed F=1.0 cuts A's acquisitions", poor(lambda: m1("A", "acq") - m1("A", "acq", F=1.0, fm="pure"))),
        ("poor habitat: feed F=1.0 lowers A's long-run pleasure", poor(lambda: m1("A", "late") - m1("A", "late", F=1.0))),
        ("feed F=1.0 widens B's lead over A (else narrows)", lambda: (m1("B", "late", F=1.0) - m1("A", "late", F=1.0))
         - (m1("B", "late") - m1("A", "late"))),
        ("distress s=0.5 shrinks B's long-run edge over A", lambda: (m1("B", "late") - m1("A", "late"))
         - (m1("B", "late", s=0.5) - m1("A", "late", s=0.5))),
        ("B beats C on acquisitions at s=0.5", d("C", "B", "acq", s=0.5)),
    ]
    for i, (name, f) in enumerate(tests):
        r = ST.sweep(P, f, KEYS, draws=40, seed=i)
        v = r["vals"]
        print(f"   {name:55s} median {r['median']:+.3f}, middle half {r['q1']:+.3f} to {r['q3']:+.3f}, "
              f"holds (>0) in {100 * r['pos']:.0f}% of {r['n']} worlds, ties (=0) {100 * np.mean(v == 0):.0f}%")
