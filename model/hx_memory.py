"""Remembering what you liked: a pleasure forager whose knowledge of its patches is memory-limited.

Framing. hx_foraging.py's forager (patches that deplete with use and regrow with rest, the
calibrated acquired-taste mechanism of hx_acquired_taste.py, the MVT leave rule A and the
committed-return rule B) assumed perfect knowledge: every source was always on the menu and
valued at its true next value. Here the forager only chooses among sources it currently
remembers, and its memory fades.

  (1) Forgetting. Each slot a remembered source that is not used is forgotten with probability
          m_i = M / (1 + STAB * S_i)                                         [assumed form]
      (better-practised sources, larger capital S_i, are forgotten more slowly; spacing effects
      are otherwise ignored). A forgotten source is off the menu, so it is effectively left:
      the leave rule cannot return to it and the return rule cannot keep its spaced tries.
      A forgotten source comes back to mind by chance (an incidental cue: a friend mentions it,
      you walk past it) with probability P_SPONT per slot. The source in use is never forgotten;
      the engineered feed is never forgotten either (it is pushed at you, it cues itself).
      COMMIT mode: 'lost' (default) forgetting a candidate mid-trial also forgets the plan to
      keep returning, so its committed tries end (if it comes back to mind it is judged by the
      leave rule); 'paused' the plan survives and the tries resume when it is recalled.
  (2) Remembered value. VALUE mode
          true   remembered sources are valued at their true next value (hx_foraging's oracle);
                 isolates the menu effect of forgetting.                       (default)
          fade   the estimate drifts by -BIAS * (1 - exp(-m_i * tau_i)) as the memory ages
                 (tau_i = slots since last use or cue); BIAS > 0 fading memories seem worse,
                 BIAS < 0 rosy retrospection.
          stale  the estimate is the value experienced at the last use (credits no recovery);
                 a log review resets it to the best liking the log recorded.
          peakend  (hx_anticipation.py) remembered value of the last episode (a run of consecutive
                 uses of one source): (peak + end) / 2 of its felt values (Kahneman et al. 1993;
                 Alaybek et al. 2022). Credits no recovery; a log review does not change it. The
                 source in use is valued at its last felt value, as in 'stale'; memory covers the rest.
          epmean (hx_anticipation.py) the mean felt value of the last episode: the duration-weighted
                 comparison for peakend.
  (3) Recall cues: a liking log. Every LOG_GAP slots the forager reviews its log; every entry
      comes back to mind (and, in the value modes, its estimate is refreshed). LOG scope
          liked  an entry is written when a source is first experienced above LIKE_T, so a
                 complex taste that is not liked yet is not in the log;
          try    liked entries plus a to-try list of candidates whose committed tries are open;
                 a written plan is not forgotten, so their tries survive forgetting.
      Reviews are free on a schedule, or cost CUE_COST per entry reviewed (subtracted from that
      slot's experienced value).
  (4) Variety recall (optional, GALAK > 0): at each review, recalling the variety in the log
      speeds recovery from satiation: every logged source's freshness deficit 1 - h shrinks by
      the share GALAK (Galak, Redden & Kruger 2009). The un-cued forager never does this on its
      own ("variety amnesia").

Foragers: perfect (no forgetting; reproduces hx_foraging exactly), good memory (M_GOOD), poor
memory (M_POOR), poor memory with a liking log (and variants). Each runs rule A and rule B.

Measures.
  LIKED    candidates with sustained experienced liking: used at least N_SUST times in the last
           third, with mean experienced value of those uses above LIKE_T. A taste you like but
           have forgotten gives no experienced liking and does not count.
  acq      hx_foraging's old metric: fresh liking l0 + G(S) > 0 at the end and used in the last
           quarter (a single late use counts).
  late     mean experienced value per slot, last third (long-run pleasure).
  ltime    share of last-third slots experienced above LIKE_T (long-run liked experience).
Every new parameter is invented ([assumed]); hx_foraging's parameters and the acquired-taste fit
are reused unchanged.
"""
import multiprocessing as mp
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hx_acquired_taste as AT  # noqa: E402
import hx_foraging as FG  # noqa: E402
import hx_stats as ST  # noqa: E402

# hx_foraging's parameters, copied so this script can redraw them without touching FG.P
P = dict(FG.P)
P.update(
    M_POOR=0.05,      # poor memory: forgetting hazard per unused slot, unpractised source [assumed]
    M_GOOD=0.005,     # good memory [assumed]
    STAB=0.1,         # practice protects: hazard / (1 + STAB*S) [assumed]
    P_SPONT=0.005,    # chance per slot that a forgotten source is cued by accident [assumed]
    LOG_GAP=7.0,      # log reviewed every 7 slots ("weekly", if a slot is a day) [assumed]
    CUE_COST=0.02,    # cost per entry reviewed, in experienced-value units, paid mode [assumed]
    GALAK=0.3,        # share of the freshness deficit removed by recalling variety [assumed]
    BIAS=0.3,         # 'fade' value mode: how far a fully faded memory understates value [assumed]
    LIKE_T=0.5,       # LIKED threshold on experienced value; also the log-entry threshold [assumed]
    N_SUST=10.0,      # LIKED needs at least this many uses in the last third [assumed]
)
FAM, CAND = FG.FAM, FG.CAND
NEW_KEYS = ["M_POOR", "M_GOOD", "STAB", "P_SPONT", "LOG_GAP", "CUE_COST", "GALAK", "BIAS"]

# foragers: memory hazard key (None = perfect), log scope, paid reviews, variety recall
FORAGERS = {
    "perfect":        dict(mem=None),
    "good":           dict(mem="M_GOOD"),
    "poor":           dict(mem="M_POOR"),
    "poor+log":       dict(mem="M_POOR", log="liked"),
    "poor+log+try":   dict(mem="M_POOR", log="try"),
    "poor+log paid":  dict(mem="M_POOR", log="liked", paid=True),
    "poor+log+galak": dict(mem="M_POOR", log="liked", galak=True),
    "good+galak log": dict(mem="M_GOOD", log="liked", galak=True),
}


def habitat(seed):
    r = np.random.default_rng(1000 + seed)
    K = np.r_[P["FAM_K"] * np.exp(r.uniform(-0.5, 0.5, FAM)),
              P["CAND_K"] * np.exp(r.uniform(-0.7, 0.7, CAND))]
    l0 = np.r_[P["FAM_L0"] * r.uniform(0.5, 1.5, FAM),
               -P["CAND_L0"] * r.uniform(0.25, 1.75, CAND)]
    S0 = np.r_[np.full(FAM, 30.0), np.zeros(CAND)]
    return K, l0, S0


def run(policy, forager="poor", F=None, s=0.0, seed=0, value="true", cap_decay=0.0, commit="lost", full=False):
    """One life. policy 'A' (leave rule) or 'B' (committed returns). Feed mode is 'wanted'."""
    fo = FORAGERS[forager] if isinstance(forager, str) else forager
    M = 0.0 if fo.get("mem") is None else P[fo["mem"]]
    log_scope, paid, galak = fo.get("log"), fo.get("paid", False), fo.get("galak", False)
    K, l0, S = habitat(seed)
    S = S.copy()
    n = len(K)
    par = np.array([AT.params(k) for k in K])
    A, sig, a, d = par.T
    A = A * (1 - P["SG"] * s)
    feed = F is not None
    if feed:
        A, sig = np.r_[A, F], np.r_[sig, 1e-9]
        a, d = np.r_[a, AT.A0], np.r_[d, AT.A0 / 5]
        l0, S, K = np.r_[l0, 0.0], np.r_[S, 0.0], np.r_[K, 0.0]
        n += 1
    cand = np.zeros(n, bool)
    cand[FAM:FAM + CAND] = True
    isfeed = np.zeros(n, bool)
    if feed:
        isfeed[-1] = True
    h, mn = np.ones(n), np.ones(n)
    rng = np.random.default_rng(seed)              # same stream as hx_foraging (feed urges)
    mrng = np.random.default_rng(10 ** 6 + seed)   # separate stream for memory events
    H = int(P["H"])
    ntry, gap = max(1, int(round(P["N_TRY"]))), max(1, int(round(P["GAP"])))
    lgap = max(1, int(round(P["LOG_GAP"])))
    rh, rm = np.exp(-P["RHO"]), np.exp(-P["EPS"])
    tries = np.zeros(n, int)
    last = np.full(n, -10 ** 6)
    lastcue = np.full(n, -10 ** 6)
    trial_open = cand.copy() if policy == "B" else np.zeros(n, bool)
    known = np.ones(n, bool)                       # remembered (on the menu)
    logged = np.zeros(n, bool)
    logval = np.full(n, -np.inf)                   # best experienced value seen (what the log says)
    lastv = np.zeros(n)                            # value at last use ('stale' mode)
    ep_pk, ep_sum, ep_n = np.zeros(n), np.zeros(n), np.zeros(n)   # last episode ('peakend', 'epmean')
    mem_pe, mem_em = np.zeros(n), np.zeros(n)
    trace_i, trace_v, trace_due = np.zeros(H, int), np.zeros(H), np.zeros(H, bool)
    late_use = np.zeros(n, int)
    T3 = H - H // 3
    use3 = np.zeros(n, int)
    sum3 = np.zeros(n)
    vals = np.empty(H)
    fv, fw = (F if feed else 0.0), 0.0
    forgets, cue_cost, ncues = 0, 0.0, 0
    known_t = []

    def predict():
        Sn = S + 1
        return l0 + A * (1 - np.exp(-Sn / sig)) * h * (1 - a) * mn * (1 - d)

    def estimate(t):
        if value == "true":
            return predict()
        if value == "stale":
            return lastv.copy()
        if value in ("peakend", "epmean"):
            est = (mem_pe if value == "peakend" else mem_em).copy()
            if cur >= 0:
                est[cur] = lastv[cur]                  # the source in use is felt, not remembered
            return est
        tau = t - np.maximum(last, lastcue)
        mi = M / (1 + P["STAB"] * S)
        return predict() - P["BIAS"] * (1 - np.exp(-mi * tau))   # 'fade'

    cur, E = -1, None
    order = list(range(n))
    for t in range(H):
        cost_t = 0.0
        # log review: entries come back to mind (and optional variety recall)
        if log_scope and t >= n and t % lgap == 0:
            entries = logged | (trial_open if log_scope == "try" else False)
            entries = entries & ~isfeed
            known |= entries
            lastcue[entries] = t
            if value == "stale":
                lastv[entries & logged] = logval[entries & logged]
            if galak:
                gi = entries & logged
                h[gi] = 1 - (1 - h[gi]) * (1 - P["GALAK"])
            k = int(entries.sum())
            ncues += k
            if paid:
                cost_t = P["CUE_COST"] * k
        if t < len(order):
            i = order[t]
        else:
            pred = estimate(t)
            if feed and rng.random() < P["PI"]:
                pred[-1] = P["SAL"] * (fv + fw)
            avail = known.copy()
            avail[cur] = True
            due = np.where(trial_open & avail & (t - last >= gap))[0]
            if len(due):
                i = due[np.argmin(last[due])]
                trace_due[t] = True
            else:
                ok = avail
                if pred[cur] >= E:
                    i = cur
                else:
                    good = ok & (pred >= E)
                    pool = good if good.any() else ok
                    i = int(np.argmax(np.where(pool, pred, -np.inf)))
        S[i] += 1
        h[i] *= 1 - a[i]
        mn[i] *= 1 - d[i]
        v = l0[i] + A[i] * (1 - np.exp(-S[i] / sig[i])) * h[i] * mn[i]
        if i != cur and not isfeed[i]:
            v -= P["SW"]
        vals[t] = v - cost_t
        cue_cost += cost_t
        E = v if E is None else (E + (v - E) / (t + 1) if t < len(order) else E + P["EMA"] * (v - E))
        tries[i] += cand[i]
        last[i] = t
        lastv[i] = v
        known[i] = True
        vf = v + (P["SW"] if (i != cur and not isfeed[i]) else 0.0)   # felt liking, before travel
        logval[i] = max(logval[i], vf)
        if i != cur:                               # a new episode starts
            ep_pk[i], ep_sum[i], ep_n[i] = vf, 0.0, 0.0
        ep_pk[i] = max(ep_pk[i], vf); ep_sum[i] += vf; ep_n[i] += 1
        mem_pe[i], mem_em[i] = 0.5 * (ep_pk[i] + vf), ep_sum[i] / ep_n[i]
        trace_i[t], trace_v[t] = i, vf
        if vf > P["LIKE_T"] and not isfeed[i]:
            logged[i] = True
        if trial_open[i] and tries[i] >= ntry:
            trial_open[i] = False
        if t >= 0.75 * H:
            late_use[i] += 1
        if t >= T3:
            use3[i] += 1
            sum3[i] += vf
        cur = i
        rec = np.ones(n, bool)
        rec[i] = False
        h[rec] = 1 - (1 - h[rec]) * rh
        mn[rec] = 1 - (1 - mn[rec]) * rm
        if cap_decay > 0:
            S[rec & ~isfeed] *= 1 - cap_decay
        if feed:
            if i == n - 1:
                fv += P["ETA"] * (v - fv)
                fw += P["SENS"]
            fw *= 1 - P["WDECAY"]
        # memory: forgetting of unused sources, accidental recall of forgotten ones
        if M > 0 and t >= len(order):
            u = mrng.random(n)
            mi = M / (1 + P["STAB"] * S)
            lose = known & rec & ~isfeed & (u < mi)
            back = ~known & ~isfeed & (u < P["P_SPONT"])
            forgets += int(lose[cand].sum())
            if commit == "lost" and log_scope != "try":
                trial_open[lose] = False
            known[lose] = False
            known[back] = True
        if t >= T3:
            known_t.append(known[~isfeed].sum())
    fresh = l0 + A * (1 - np.exp(-S / sig))
    acq = int((cand & (fresh > 0) & (late_use > 0)).sum())
    mean3 = np.where(use3 > 0, sum3 / np.maximum(use3, 1), -np.inf)
    sust = use3 >= P["N_SUST"]
    liked = int((cand & sust & (mean3 > P["LIKE_T"])).sum())
    late = vals[T3:]
    out = dict(acq=acq, liked=liked, pl=vals.mean(), late=late.mean(),
               ltime=float((late > P["LIKE_T"]).mean()),
               feed=(late_use[-1] / late_use.sum()) if feed else 0.0,
               fresh_liked=int((cand & (fresh > 0)).sum()),
               known=float(np.mean(known_t)), forgets=forgets, cues=ncues / H, cost=cue_cost / H)
    if full:
        out.update(mean3=mean3, use3=use3, fresh=fresh, trace_i=trace_i, trace_v=trace_v, trace_due=trace_due,
                   vals=vals, cand=cand, n=n)
    return out


MKEYS = ("liked", "acq", "late", "ltime", "pl", "feed", "fresh_liked", "known", "forgets", "cues", "cost")


def avg(policy, forager, seeds, **kw):
    rs = [run(policy, forager, seed=sd, **kw) for sd in range(seeds)]
    return {k: float(np.mean([r[k] for r in rs])) for k in MKEYS}


def paired(pol_a, fo_a, pol_b, fo_b, key, seeds, kw_a=None, kw_b=None):
    return ST.paired(lambda sd: run(pol_a, fo_a, seed=sd, **(kw_a or {}))[key],
                     lambda sd: run(pol_b, fo_b, seed=sd, **(kw_b or {}))[key], seeds)


HABITATS = {   # name: (sign of FAM_L0, feed value); |FAM_L0| = P["FAM_L0"] = 0.3 by default
    "rich": (+1, None),            # hx_foraging's default habitat (FAM_L0 = +0.3)
    "poor": (-1, None),            # hx_foraging's poor habitat (FAM_L0 = -0.3)
    "feed": (-1, 1.0),             # poor habitat + the 'wanted' engineered feed, F = 1.0
}


class habitat_ctx:
    def __init__(self, name):
        self.sign, self.F = HABITATS[name]

    def __enter__(self):
        self.old = P["FAM_L0"]
        P["FAM_L0"] = self.sign * abs(self.old)
        return self.F

    def __exit__(self, *a):
        P["FAM_L0"] = self.old


SEEDS = 20
RMIN = dict(late=0.01, liked=0.1)   # recovery shares only where forgetting cost at least this much
FKEYS = [k for k in FG.KEYS if k not in ("A_FEED",)]   # hx_foraging's redrawn keys (pure feed unused)


def fmt(r):
    return (f"LIKED {r['liked']:.2f}  old acq {r['acq']:.2f}  late {r['late']:+.3f}  "
            f"liked-time {r['ltime']:4.0%}  remembered {r['known']:.1f}/{FAM + CAND}  "
            f"cand forgets {r['forgets']:5.1f}  feed {r['feed']:4.0%}")


def _world(draw):
    """Worker: one redrawn world (parameters drawn in the parent, so results do not depend on workers)."""
    P.update(draw)
    return world_effects(4)


def world_effects(seeds):
    """All robustness effects for one parameter world, from one set of runs."""
    R = {}

    def get(hab, pol, fo, **kw):
        key = (hab, pol, fo, tuple(sorted(kw.items())))
        if key not in R:
            with habitat_ctx(hab) as F:
                R[key] = avg(pol, fo, seeds, F=F, **kw)
        return R[key]

    def cost(hab, pol, k):
        return get(hab, pol, "good")[k] - get(hab, pol, "poor")[k]

    def rec_share(hab, pol, fo, k="late"):
        c = cost(hab, pol, k)
        return (get(hab, pol, fo)[k] - get(hab, pol, "poor")[k]) / c if c > RMIN[k] else np.nan

    e = {}
    for hab in HABITATS:
        e[f"{hab}: forgetting costs B long-run pleasure (good - poor)"] = cost(hab, "B", "late")
        e[f"{hab}: forgetting costs A long-run pleasure (good - poor)"] = cost(hab, "A", "late")
        e[f"{hab}: forgetting cuts B's LIKED tastes"] = cost(hab, "B", "liked")
        e[f"{hab}: forgetting costs B more than A (late)"] = cost(hab, "B", "late") - cost(hab, "A", "late")
        e[f"{hab}: free log beats no log, B (late)"] = get(hab, "B", "poor+log")["late"] - get(hab, "B", "poor")["late"]
        e[f"{hab}: free log recovers > half of B's loss (share - 0.5)"] = rec_share(hab, "B", "poor+log") - 0.5
        e[f"{hab}: log + to-try list beats liked-only log, B LIKED"] = (
            get(hab, "B", "poor+log+try")["liked"] - get(hab, "B", "poor+log")["liked"])
        e[f"{hab}: log + to-try recovers > half of B's LIKED loss (share - 0.5)"] = (
            rec_share(hab, "B", "poor+log+try", "liked") - 0.5)
        e[f"{hab}: variety recall adds to the log, B (late)"] = (
            get(hab, "B", "poor+log+galak")["late"] - get(hab, "B", "poor+log")["late"])
        e[f"{hab}: paid log (0.02/entry) still beats no log, B (late)"] = (
            get(hab, "B", "poor+log paid")["late"] - get(hab, "B", "poor")["late"])
        e[f"{hab}: variety recall adds to the log, A (late)"] = (
            get(hab, "A", "poor+log+galak")["late"] - get(hab, "A", "poor+log")["late"])
        e[f"{hab}: old metric exceeds LIKED, poor-memory B"] = get(hab, "B", "poor")["acq"] - get(hab, "B", "poor")["liked"]
        e[f"{hab}: old metric exceeds LIKED, poor-memory A"] = get(hab, "A", "poor")["acq"] - get(hab, "A", "poor")["liked"]
    e["rich: losing the plan (vs paused) cuts poor-memory B's LIKED"] = (
        get("rich", "B", "poor", commit="paused")["liked"] - get("rich", "B", "poor")["liked"])
    e["rich: losing the plan (vs paused) lowers poor-memory B's late pleasure"] = (
        get("rich", "B", "poor", commit="paused")["late"] - get("rich", "B", "poor")["late"])
    e["feed: forgetting raises A's feed share"] = get("feed", "A", "poor")["feed"] - get("feed", "A", "good")["feed"]
    e["feed: forgetting raises B's feed share"] = get("feed", "B", "poor")["feed"] - get("feed", "B", "good")["feed"]
    return e


if __name__ == "__main__":
    print(__doc__.split("\n")[0])
    print(f"Acquired-taste fit reused: A1={AT.A1:.2f} s1={AT.S1:.2f} a0={AT.A0:.3f}")
    print("Parameters (hx_foraging's unchanged; memory ones new, all [assumed]):")
    print("  " + ", ".join(f"{k}={P[k]:g}" for k in NEW_KEYS + ["LIKE_T", "N_SUST"]))
    print(f"Habitats: rich = FAM_L0 +0.3 (hx_foraging default), poor = FAM_L0 -0.3, "
          f"feed = poor + 'wanted' feed F=1.0; {SEEDS} seeds each")
    print("LIKED = candidate used >= N_SUST times in the last third with mean experienced value > LIKE_T;"
          " old acq = fresh liking > 0 and used in the last quarter")

    print("\n0. Check: the perfect forager reproduces hx_foraging (rule A and B, rich and feed)")
    for hab in ["rich", "feed"]:
        with habitat_ctx(hab) as F:
            old = FG.P["FAM_L0"]
            FG.P["FAM_L0"] = P["FAM_L0"]
            for pol in "AB":
                a_ = [run(pol, "perfect", F=F, seed=sd)["late"] for sd in range(5)]
                b_ = [FG.run(pol, F=F, seed=sd, fm="wanted")["late"] for sd in range(5)]
                print(f"   {hab} {pol}: max |difference| in late pleasure over 5 seeds = "
                      f"{np.max(np.abs(np.array(a_) - np.array(b_))):.2e}")
            FG.P["FAM_L0"] = old

    order = ["perfect", "good", "poor", "poor+log", "poor+log+try", "poor+log paid",
             "poor+log+galak", "good+galak log"]
    print("\n1. Main comparison: foragers x rules x habitats (means over seeds)")
    res = {}
    for hab in HABITATS:
        print(f"  {hab}")
        with habitat_ctx(hab) as F:
            for pol in "AB":
                for fo in order:
                    r = avg(pol, fo, SEEDS, F=F)
                    res[(hab, pol, fo)] = r
                    extra = f"  cues/slot {r['cues']:.2f} cost/slot {r['cost']:.3f}" if "log" in fo else ""
                    print(f"   {pol} {fo:15s} {fmt(r)}{extra}")

    print("\n2. How much forgetting costs, and how much a log recovers (good - poor; recovery = (log - poor)/(good - poor))")
    for hab in HABITATS:
        for pol in "AB":
            g, p = res[(hab, pol, "good")], res[(hab, pol, "poor")]
            line = f"   {hab:4s} {pol}: cost late {g['late'] - p['late']:+.3f} ({100 * (g['late'] - p['late']) / abs(g['late']):.0f}% of good)," \
                   f" LIKED {g['liked'] - p['liked']:+.2f}, liked-time {100 * (g['ltime'] - p['ltime']):+.0f} pts"
            for fo in ["poor+log", "poor+log+try", "poor+log paid", "poor+log+galak"]:
                q = res[(hab, pol, fo)]
                cl = g["late"] - p["late"]
                cL = g["liked"] - p["liked"]
                sh = f"{(q['late'] - p['late']) / cl:4.0%}" if cl > RMIN["late"] else "n/a"
                shL = f"{(q['liked'] - p['liked']) / cL:4.0%}" if cL > RMIN["liked"] else "n/a"
                line += (f"\n        {fo:15s} late {q['late'] - p['late']:+.3f}, LIKED {q['liked'] - p['liked']:+.2f} vs poor;"
                         f" recovers {sh} of the late loss, {shL} of the LIKED loss")
            print(line)
    print("   Paired seeds (rich habitat, rule B):")
    with habitat_ctx("rich"):
        for key in ["late", "liked"]:
            print(f"     good - poor, {key}: " + ST.fmt_paired(paired("B", "poor", "B", "good", key, SEEDS)))
            print(f"     log - poor,  {key}: " + ST.fmt_paired(paired("B", "poor", "B", "poor+log", key, SEEDS)))
            print(f"     log+try - log, {key}: " + ST.fmt_paired(paired("B", "poor+log", "B", "poor+log+try", key, SEEDS)))
    print("   Break-even review cost per entry (free log's late gain / entries reviewed per slot), rule B:")
    for hab in HABITATS:
        q, p = res[(hab, "B", "poor+log")], res[(hab, "B", "poor")]
        print(f"     {hab}: {(q['late'] - p['late']) / max(q['cues'], 1e-9):.3f} per entry "
              f"(gain {q['late'] - p['late']:+.3f}/slot, {q['cues']:.2f} entries/slot)")

    print("\n3. Interaction with the return rule: forgetting a new taste before it forms")
    print("   Rule B's edge over rule A (late pleasure; LIKED) by forager")
    for hab in HABITATS:
        row = "   " + f"{hab:4s} "
        for fo in ["perfect", "good", "poor", "poor+log", "poor+log+try"]:
            dl = res[(hab, 'B', fo)]['late'] - res[(hab, 'A', fo)]['late']
            dL = res[(hab, 'B', fo)]['liked'] - res[(hab, 'A', fo)]['liked']
            row += f"| {fo}: {dl:+.3f}, {dL:+.2f} "
        print(row)
    print("   Rich habitat: sweep the poor forager's forgetting hazard M_POOR")
    with habitat_ctx("rich"):
        old = P["M_POOR"]
        for mm in [0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]:
            P["M_POOR"] = mm
            rB, rA = avg("B", "poor", SEEDS), avg("A", "poor", SEEDS)
            rL, rT = avg("B", "poor+log", SEEDS), avg("B", "poor+log+try", SEEDS)
            print(f"     M={mm:5.3f}: B LIKED {rB['liked']:.2f} late {rB['late']:+.3f} | A LIKED {rA['liked']:.2f} late {rA['late']:+.3f}"
                  f" | B+log LIKED {rL['liked']:.2f} late {rL['late']:+.3f} | B+log+try LIKED {rT['liked']:.2f} late {rT['late']:+.3f}")
        P["M_POOR"] = old
    print("   COMMIT = 'paused' (the plan to return survives forgetting; tries resume when recalled):")
    for hab in HABITATS:
        with habitat_ctx(hab) as F:
            row = f"     {hab:4s}"
            for fo in ["good", "poor", "poor+log"]:
                r = avg("B", fo, SEEDS, F=F, commit="paused")
                row += f" | B {fo}: LIKED {r['liked']:.2f} late {r['late']:+.3f}"
            print(row)
    print("   Same, with learned capital also fading when unused (0.002/slot, hx_digestion_budget's rate):")
    with habitat_ctx("rich"):
        for fo in ["good", "poor", "poor+log", "poor+log+try"]:
            for pol in "AB":
                r = avg(pol, fo, SEEDS, cap_decay=0.002)
                print(f"     {pol} {fo:13s} {fmt(r)}")

    print("\n4. Remembered value biased or stale (rich habitat; VALUE mode; BIAS = +0.3 fade-worse, -0.3 rosy)")
    with habitat_ctx("rich"):
        for vm, bias in [("true", None), ("fade", 0.3), ("fade", -0.3), ("stale", None)]:
            old = P["BIAS"]
            if bias is not None:
                P["BIAS"] = bias
            lab = vm + ("" if bias is None else f" {bias:+.1f}")
            for pol in "AB":
                row = f"   {lab:10s} {pol}"
                for fo in ["good", "poor", "poor+log"]:
                    r = avg(pol, fo, SEEDS, value=vm)
                    row += f" | {fo}: LIKED {r['liked']:.2f} late {r['late']:+.3f}"
                print(row)
            P["BIAS"] = old

    print("\n5. Metric check: LIKED threshold (rich habitat, rule B); old acq for comparison")
    with habitat_ctx("rich"):
        old = P["LIKE_T"]
        for lt in [0.0, 0.5, 1.0]:
            P["LIKE_T"] = lt
            row = f"   LIKE_T={lt:.1f}"
            for fo in ["good", "poor", "poor+log", "poor+log+try"]:
                r = avg("B", fo, SEEDS)
                row += f" | {fo}: LIKED {r['liked']:.2f} (old {r['acq']:.2f})"
            print(row)
        P["LIKE_T"] = old
        print("   Note: the log-entry threshold moves with LIKE_T, so the log rows change too.")

    print("\n6. Distress s = 0.5 (rich habitat): does forgetting matter less when the returns pay less?")
    with habitat_ctx("rich"):
        for fo in ["good", "poor", "poor+log"]:
            row = f"   {fo:9s}"
            for pol in "AB":
                r = avg(pol, fo, SEEDS, s=0.5)
                row += f" | {pol}: LIKED {r['liked']:.2f} late {r['late']:+.3f}"
            print(row)

    print("\n7. Robustness: every invented parameter redrawn log-uniformly within 3x (hx_stats.perturbed),"
          " 40 worlds, effect per world = mean over 4 seeds")
    print("   Redrawn:", ", ".join(FKEYS + NEW_KEYS), "(acquired-taste fit, LIKE_T and N_SUST held fixed)")
    rng = np.random.default_rng(7)
    draws = []
    for w in range(40):
        with ST.perturbed(P, rng, FKEYS + NEW_KEYS):
            draws.append(dict(P))
    with mp.Pool(min(4, os.cpu_count() or 1)) as pool:
        rows = pool.map(_world, draws)
    names = list(rows[0])
    for nm in names:
        v = np.array([r[nm] for r in rows], float)
        v = v[np.isfinite(v)]
        print(f"   {nm:66s} median {np.median(v):+.3f}, middle half {np.percentile(v, 25):+.3f} to "
              f"{np.percentile(v, 75):+.3f}, holds (>0) in {100 * np.mean(v > 0):.0f}% of {len(v)} worlds,"
              f" ties {100 * np.mean(v == 0):.0f}%")
