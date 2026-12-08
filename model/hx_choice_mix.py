"""Choosing by a mix of signals: wanting, liking and anticipated liking growth, in the foraging habitats.

Question. "We should pick by liking", but real choice mixes signals. Which mix of three signals
best tracks long-run liked experience? How much does anticipating growth matter for acquired
tastes? What happens as wanting's weight rises, with and without an engineered feed?

World. hx_foraging.py's habitat and dynamics, reused unchanged (its habitat(), its P, the
calibrated acquired-taste curve of hx_acquired_taste.py): FAM familiar sources (learned, liked,
low complexity) and CAND complex candidates (disliked at first, capital 0), optionally the
"wanted" engineered feed (always there, nothing to learn, wears off with use). One source per
slot; every other source recovers for one slot. Experienced value of a use of source i:
    S_i += 1; h_i *= 1 - a_K; m_i *= 1 - d_K
    v = l0_i + A_K (1 - exp(-S_i / sig_K)) (1 - SG*s) h_i m_i            (minus SW on a switch)

Chooser. After sampling every source once, each slot the forager uses the source with the
highest score
    score_i = wW * want_i + wL * like_i + wG * grow_i
  want_i  wanting, the repo's urge, imported: hx_combined.src() state scored by
          hx_combined.want_score(), SAL_i * mot * (cached_i + sens_i) with mot = 1, updated as in
          hx_combined.run() (the mechanism hx_craving.py and hx_foraging's "wanted" feed use). cached_i is the experienced value of i, learned at rate
          ETA only when i is used, so it lags: it misses recovery and growth. sens_i (incentive
          sensitization) rises SENS_i per use and decays WDECAY per slot. Salience: feed 1.6,
          familiar 1.0, candidates 0.5 (hx_combined SAL for feed, sensory, acquired).
  like_i  liking. "present" (default): the true next experienced value (hx_foraging's oracle
          predict(), switch cost included). "remembered": the last experienced value of i,
          minus the switch cost (a liking log; it lags like wanting but carries no salience or
          sensitization).
  grow_i  anticipated liking growth, the expected capital gain of one more use: the rise in
          fresh liking from S_i to S_i + 1, times a horizon HZ of future uses that will enjoy it:
          HZ * A_K (1 - SG*s) (exp(-S_i/sig_K) - exp(-(S_i+1)/sig_K)). The feed has none.
          The forager knows each source's complexity (and so its curve): an oracle on structure.
          HZ defaults to hx_combined's curiosity horizon LP (= 10): this signal generalizes
          liking_score's LP bonus (flat for skill, sensitizing) to any source with a growth curve.
Weights are (wW, wL, wG); pure wanting = (1,0,0), pure present liking = (0,1,0), liking +
anticipation = (0,1,1). A contrast row uses a *mixture of policies* instead of a mix of
signals: with probability wW the urge alone picks, otherwise the liking/growth mix does
(the pi of hx_combined and hx_p7).

Habitats (hx_foraging's): rich (FAM_L0 = +0.6), default (+0.3), poor (-0.3), and the default and
poor habitats with the wanted feed at F = 1.0. Here the feed's urge enters only through wW; there
is no separate PI.

Outcomes (all liking-based). pleasure = mean experienced value per slot (whole run, and "late",
the last third: long-run liked experience); neg = share of late slots below zero.
Acquired, two definitions, both reported:
  OLD (hx_foraging): fresh liking l0 + gain(S) > 0 at the end AND used in the last quarter.
  NEW (liked): the candidate was used at least NLAST times and the mean experienced value of
       its last NLAST uses (without switch cost) is > 0 and > l0 + MARGIN. Sustained experienced
       liking, not lateness of use. STRICT additionally requires that mean to exceed the median,
       over familiar sources, of the same last-NLAST mean (as liked as a typical favourite; a
       familiar source used fewer than NLAST times counts at its fresh liking).

Every new parameter in Q is invented ([assumed]); hx_foraging's P and the acquired-taste fit
are reused unchanged. The two dicts are merged into one (P below is hx_foraging.P itself, with
Q's keys added at import time in this process only) so a robustness redraw moves both.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import contextlib  # noqa: E402
import math  # noqa: E402

import hx_acquired_taste as AT  # noqa: E402
import hx_combined as HC  # noqa: E402  (the urge: src() state and want_score(), reused)
import hx_foraging as FO  # noqa: E402
import hx_stats as ST  # noqa: E402

Q = dict(
    HZ=HC.P["LP"],    # anticipation horizon in future uses; = hx_combined's curiosity horizon LP [assumed]
    SAL_FAM=HC.P["SAL"]["sensory"],    # urge salience, familiar sources (hx_combined)
    SAL_CAND=HC.P["SAL"]["acquired"],  # urge salience, candidates (hx_combined)
    SENS_SRC=HC.P["SENS0"],            # sensitization per use, non-feed sources (hx_combined)
    NLAST=10.0,       # NEW metric: uses averaged at the end of a candidate's record [assumed]
    MARGIN=0.5,       # NEW metric: liked by at least this much above initial liking l0 [assumed]
)
P = FO.P
P.update(Q)
FAM, CAND = FO.FAM, FO.CAND

HABITATS = [("rich", 0.6, None), ("default", 0.3, None), ("poor", -0.3, None),
            ("feed", 0.3, 1.0), ("poor+feed", -0.3, 1.0)]

PURE_W, PURE_L, LIKE_ANT = (1, 0, 0), (0, 1, 0), (0, 1, 1)
NAMED = [("pure wanting", PURE_W, "present"),
         ("pure present liking", PURE_L, "present"),
         ("pure remembered liking", PURE_L, "remembered"),
         ("liking + anticipation", LIKE_ANT, "present"),
         ("remembered + anticipation", LIKE_ANT, "remembered"),
         ("mix W.25 L.5 G.25", (0.25, 0.5, 0.25), "present"),
         ("mix W.5 L.5 (no anticipation)", (0.5, 0.5, 0), "present"),
         ("mix W.5 L.25 G.25", (0.5, 0.25, 0.25), "present"),
         ("mix W.25 L.5 G.25, remembered", (0.25, 0.5, 0.25), "remembered")]


@contextlib.contextmanager
def urge_params():
    """Point hx_combined's urge parameters at this script's P (so a robustness redraw moves them),
    restore afterwards. The feed's SAL/SENS and ETA/WDECAY are hx_foraging's copies of the same values."""
    sal, sens = dict(HC.P["SAL"]), dict(HC.P["SENS"])
    old = {k: HC.P[k] for k in ("SENS0", "ETA", "WDECAY")}
    HC.P["SAL"].update(feed=P["SAL"], sensory=P["SAL_FAM"], acquired=P["SAL_CAND"])
    HC.P["SENS"]["feed"] = P["SENS"]
    HC.P.update(SENS0=P["SENS_SRC"], ETA=P["ETA"], WDECAY=P["WDECAY"])
    try:
        yield
    finally:
        HC.P["SAL"].clear(); HC.P["SAL"].update(sal)
        HC.P["SENS"].clear(); HC.P["SENS"].update(sens)
        HC.P.update(old)


def run(wts, **kw):
    with urge_params():
        return _run(wts, **kw)


def _run(wts, F=None, s=0.0, seed=0, like="present", fam_l0=None, policy_mix=False, full=False,
         duds=0, bias_sd=0.0):
    """One forager. wts = (wW, wL, wG). policy_mix: the urge alone picks w.p. wW (else the
    liking/growth mix, renormalised). duds: the first `duds` candidates never grow (true gain 0)
    but are believed to grow like any candidate of their complexity. bias_sd: the believed gain
    of every source is off by a lognormal factor exp(N(0, bias_sd)), drawn once per source."""
    old = P["FAM_L0"]
    if fam_l0 is not None:
        P["FAM_L0"] = fam_l0
    try:
        K, l0, S = FO.habitat(seed)
    finally:
        P["FAM_L0"] = old
    S = S.copy()
    n = len(K)
    par = np.array([AT.params(k) for k in K])
    A, sig, a, d = par.T
    A = A * (1 - P["SG"] * s)
    Ab = A.copy()                                  # believed gain, used only by the anticipation signal
    A[FAM:FAM + duds] = 0.0
    if bias_sd:
        Ab = Ab * np.exp(np.random.default_rng(777 + seed).normal(0, bias_sd, len(Ab)))
    kinds = ["sensory"] * FAM + ["acquired"] * CAND
    feed = F is not None
    if feed:   # hx_foraging "adapted"/"wanted" feed: value F h m, wears like a K = 0 source
        A, sig, Ab = np.r_[A, F], np.r_[sig, 1e-9], np.r_[Ab, 0.0]
        a, d = np.r_[a, AT.A0], np.r_[d, AT.A0 / 5]
        l0, S, K = np.r_[l0, 0.0], np.r_[S, 0.0], np.r_[K, 0.0]
        kinds.append("feed")
        n += 1
    # urge state per source: hx_combined's src() dicts (cached value v, sensitization w, mot fixed
    # at 1: hx_foraging has no motivation habituation); scored by hx_combined.want_score().
    U = [HC.src(k, 0.0) for k in kinds]
    ucfg = dict(sal="biased")
    cand = np.zeros(n, bool)
    cand[FAM:FAM + CAND] = True
    sw = np.full(n, P["SW"])
    if feed:
        sw[-1] = 0.0
    wW, wL, wG = (float(x) for x in wts)
    if policy_mix:
        pu, tot = wW, wL + wG
        wW, wL, wG = 0.0, (wL / tot if tot else 1.0), (wG / tot if tot else 0.0)
    # Inner loop in plain Python floats (n is ~8; numpy per-slot overhead dominated the run time).
    Al, Abl, sgl, al, dl, l0l, Sl, swl = (list(map(float, x)) for x in (A, Ab, sig, a, d, l0, S, sw))
    h, m = [1.0] * n, [1.0] * n
    ex = math.exp
    rng = np.random.default_rng(seed)
    H = int(P["H"])
    rh, rm = ex(-P["RHO"]), ex(-P["EPS"])
    eta, wdec = HC.P["ETA"], 1 - HC.P["WDECAY"]
    sens = [HC.P["SENS"].get(k, HC.P["SENS0"]) for k in kinds]
    lastv = [0.0] * n
    hist = [[] for _ in range(n)]
    late_use = np.zeros(n, int)
    vals = np.empty(H)
    hz = P["HZ"]
    R = range(n)
    cur = -1
    for t in range(H):
        if t < n:
            i = t
        else:
            want = [HC.want_score(u, None, ucfg) for u in U]
            if policy_mix and rng.random() < pu:
                i = max(R, key=want.__getitem__)
            else:
                sc = []
                for j in R:
                    e0, e1 = ex(-Sl[j] / sgl[j]), ex(-(Sl[j] + 1) / sgl[j])
                    if like == "present":
                        lk = l0l[j] + Al[j] * (1 - e1) * h[j] * (1 - al[j]) * m[j] * (1 - dl[j])
                    else:
                        lk = lastv[j]
                    lk -= 0.0 if j == cur else swl[j]
                    gr = 0.0 if (feed and j == n - 1) else hz * Abl[j] * (e0 - e1)
                    sc.append(wW * want[j] + wL * lk + wG * gr)
                i = max(R, key=sc.__getitem__)
        Sl[i] += 1
        h[i] *= 1 - al[i]
        m[i] *= 1 - dl[i]
        v = l0l[i] + Al[i] * (1 - ex(-Sl[i] / sgl[i])) * h[i] * m[i]
        hist[i].append(v)
        lastv[i] = v
        u = U[i]                                   # hx_combined's update of the urge, as in its run()
        u["v"] = v if len(hist[i]) == 1 else u["v"] + eta * (v - u["v"])
        u["w"] += sens[i]
        for u in U:
            u["w"] *= wdec
        vals[t] = v - (swl[i] if i != cur else 0.0)
        if t >= 0.75 * H:
            late_use[i] += 1
        cur = i
        for j in R:
            if j != i:
                h[j] = 1 - (1 - h[j]) * rh
                m[j] = 1 - (1 - m[j]) * rm
    S = np.array(Sl)
    fresh = l0 + A * (1 - np.exp(-S / sig))
    nl = max(1, int(round(P["NLAST"])))
    lastmean = np.array([np.mean(x[-nl:]) if len(x) >= nl else -np.inf for x in hist])
    # typical favourite: familiar sources' last-NLAST mean; a familiar source dropped after sampling
    # (too few uses) counts at its fresh liking instead
    fam_med = np.median(np.where(np.isfinite(lastmean[:FAM]), lastmean[:FAM], fresh[:FAM]))
    new = cand & (lastmean > 0) & (lastmean > l0 + P["MARGIN"])
    late = vals[-H // 3:]
    out = dict(acq_old=int((cand & (fresh > 0) & (late_use > 0)).sum()), acq_new=int(new.sum()),
               acq_strict=int((new & (lastmean > fam_med)).sum()), pl=vals.mean(), late=late.mean(),
               neg=(late < 0).mean(), feed=(late_use[-1] / late_use.sum()) if feed else 0.0,
               cand=late_use[cand].sum() / late_use.sum())
    if full:
        out.update(lastmean=lastmean, fresh=fresh, uses=np.array([len(x) for x in hist]), late_use=late_use)
    return out


KEYS_OUT = ("acq_old", "acq_new", "acq_strict", "pl", "late", "neg", "feed", "cand")


def avg(wts, seeds, **kw):
    rs = [run(wts, seed=sd, **kw) for sd in range(seeds)]
    return {k: np.mean([r[k] for r in rs]) for k in KEYS_OUT}


def hab_kw(name):
    for nm, fl, F in HABITATS:
        if nm == name:
            return dict(fam_l0=fl, F=F)
    raise KeyError(name)


def fmt(r):
    return (f"acq old {r['acq_old']:.2f} new {r['acq_new']:.2f} strict {r['acq_strict']:.2f} | "
            f"late {r['late']:+.3f} whole {r['pl']:+.3f} neg {r['neg']:4.0%} | cand {r['cand']:4.0%} feed {r['feed']:4.0%}")


def simplex(step):
    k = int(round(1 / step))
    return [(i / k, j / k, (k - i - j) / k) for i in range(k + 1) for j in range(k + 1 - i)]


SEEDS = 20
FKEYS = FO.KEYS + ["HZ", "SAL_FAM", "SAL_CAND", "SENS_SRC"]   # redrawn in the robustness check


if __name__ == "__main__":
    print(__doc__.split("\n")[0])
    print(f"Acquired-taste fit reused: A1={AT.A1:.2f} s1={AT.S1:.2f} a0={AT.A0:.3f}")
    print("hx_foraging parameters (unchanged):", ", ".join(f"{k}={P[k]:g}" for k in FO.P if k not in Q))
    print("New parameters [assumed]:", ", ".join(f"{k}={v:g}" for k, v in Q.items()))
    print(f"{FAM} familiar + {CAND} candidates; {SEEDS} seeds per cell; habitats: " +
          ", ".join(f"{nm} (FAM_L0 {fl:+.1f}{', feed F=%.1f' % F if F else ''})" for nm, fl, F in HABITATS))

    print("\n1. Named choosers in each habitat (means over seeds). acq = candidates acquired of 4:")
    print("   old = liked at the end and used in the last quarter (hx_foraging); new = sustained")
    print("   experienced liking over the last 10 uses (> 0 and > l0 + 0.5); strict = new and above the")
    print("   median familiar source. late = long-run pleasure (last third).")
    table = {}
    for hn, _, _ in HABITATS:
        print(f"  {hn}")
        for nm, w, lk in NAMED:
            r = avg(w, SEEDS, like=lk, **hab_kw(hn))
            table[hn, nm] = r
            print(f"   {nm:32s} " + fmt(r))
        rb = FO.avg("B", SEEDS, F=hab_kw(hn)["F"]) if hn in ("default", "feed") else None
        if rb:
            print(f"   {'(hx_foraging B committed returns)':32s} acq old {rb['acq']:.2f} (new n/a) | late {rb['late']:+.3f}")

    print("\n1b. Paired contrasts (20 seeds), long-run pleasure and NEW acquisitions")
    for hn, _, _ in HABITATS:
        kw = hab_kw(hn)
        for (na, wa, la), (nb, wb, lb) in [(("pure wanting", PURE_W, "present"), ("pure present liking", PURE_L, "present")),
                                           (("pure present liking", PURE_L, "present"), ("liking + anticipation", LIKE_ANT, "present")),
                                           (("pure remembered liking", PURE_L, "remembered"), ("pure present liking", PURE_L, "present"))]:
            for key in ("late", "acq_new"):
                r = ST.paired(lambda sd: run(wa, seed=sd, like=la, **kw)[key], lambda sd: run(wb, seed=sd, like=lb, **kw)[key], SEEDS)
                print(f"   {hn:9s} {nb} - {na}, {key:7s}: " + ST.fmt_paired(r))

    print("\n2. Which mix tracks long-run liked experience? Simplex grid step 0.25 over (wW, wL, wG),")
    print("   present liking, HZ=10; 10 seeds per cell. Top 3 and pure corners by late pleasure.")
    grid = simplex(0.25)
    for hn, _, _ in HABITATS:
        res = [(w, avg(w, 10, **hab_kw(hn))) for w in grid]
        res.sort(key=lambda x: -x[1]["late"])
        print(f"  {hn}")
        for w, r in res[:3]:
            print(f"   best  W{w[0]:.2f} L{w[1]:.2f} G{w[2]:.2f}  " + fmt(r))
        for w, r in res:
            if w in [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]:
                print(f"   pure  W{w[0]:.2f} L{w[1]:.2f} G{w[2]:.2f}  " + fmt(r) + f"   rank {res.index((w, r)) + 1}/{len(res)}")

    print("\n3. How much does anticipation matter for acquired tastes? Liking + anticipation (0,1,1),")
    print("   anticipation horizon HZ swept; default and poor habitats; remembered liking too")
    oldhz = P["HZ"]
    for hn in ("default", "poor", "feed"):
        print(f"  {hn}")
        for hz in [0, 1, 3, 10, 30, 100]:
            P["HZ"] = hz
            rp = avg(LIKE_ANT, SEEDS, **hab_kw(hn))
            rr = avg(LIKE_ANT, SEEDS, like="remembered", **hab_kw(hn))
            print(f"   HZ={hz:3d}  present: acq old {rp['acq_old']:.2f} new {rp['acq_new']:.2f} late {rp['late']:+.3f}"
                  f" | remembered: acq old {rr['acq_old']:.2f} new {rr['acq_new']:.2f} late {rr['late']:+.3f}")
    P["HZ"] = oldhz

    print("\n3b. Fallible anticipation (default habitat, HZ=10): some candidates are duds that never grow but")
    print("   are believed to; believed gains off by a lognormal factor (sd). Pure present liking for reference.")
    rl = avg(PURE_L, SEEDS)
    print(f"   pure present liking (no anticipation): acq new {rl['acq_new']:.2f} late {rl['late']:+.3f}")
    for duds in [0, 1, 2, 3, 4]:
        for bsd in [0.0, 1.0]:
            r = avg(LIKE_ANT, SEEDS, duds=duds, bias_sd=bsd)
            print(f"   duds {duds}/4, belief sd {bsd:.1f}: liking + anticipation acq new {r['acq_new']:.2f} "
                  f"late {r['late']:+.3f} (vs liking {r['late'] - rl['late']:+.3f}) cand {r['cand']:4.0%}")

    print("\n4. Raising wanting's weight. Signals mixed: (wW, (1-wW)/2, (1-wW)/2). Policies mixed: urge alone")
    print("   picks w.p. wW, else liking + anticipation (the pi of hx_combined).")
    for hn in ("default", "feed", "poor+feed"):
        print(f"  {hn}")
        for ww in [0.0, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0]:
            w = (ww, (1 - ww) / 2, (1 - ww) / 2)
            rs = avg(w, SEEDS, **hab_kw(hn))
            rp = avg(w, SEEDS, policy_mix=True, **hab_kw(hn))
            print(f"   wW={ww:.2f}  signals: acq new {rs['acq_new']:.2f} late {rs['late']:+.3f} feed {rs['feed']:4.0%}"
                  f" | policies: acq new {rp['acq_new']:.2f} late {rp['late']:+.3f} feed {rp['feed']:4.0%}")

    print("\n5. Distress s (learned gain x(1 - SG s)); default habitat")
    for s in [0.0, 0.25, 0.5, 0.75]:
        rl, ra, rm = (avg(w, SEEDS, s=s) for w in (PURE_L, LIKE_ANT, (0.25, 0.5, 0.25)))
        print(f"   s={s:.2f}  liking: new {rl['acq_new']:.2f} late {rl['late']:+.3f} | +anticipation: new {ra['acq_new']:.2f}"
              f" late {ra['late']:+.3f} | mix W.25 L.5 G.25: new {rm['acq_new']:.2f} late {rm['late']:+.3f}")

    print("\n6. Robustness: invented parameters redrawn log-uniformly within 3x (hx_stats.sweep), 40 worlds,")
    print("   effect per world = mean over 4 seeds. Redrawn: " + ", ".join(FKEYS) + " (acquired-taste fit fixed)")
    NS = 4
    MIX = (0.25, 0.5, 0.25)

    def m1(w, key, **kw):
        return np.mean([run(w, seed=sd, **kw)[key] for sd in range(NS)])

    def dlt(wa, wb, key, la="present", lb="present", **kw):
        return lambda: np.mean([run(wb, seed=sd, like=lb, **kw)[key] - run(wa, seed=sd, like=la, **kw)[key]
                                for sd in range(NS)])

    def metric_gap(w, **kw):   # old metric undercounts liked tastes (new - old)
        return lambda: np.mean([(lambda r: r["acq_new"] - r["acq_old"])(run(w, seed=sd, **kw)) for sd in range(NS)])

    def want_cost(hab):        # late pleasure lost going from wW=0 to wW=0.5 (signal mix)
        return lambda: m1(LIKE_ANT, "late", **hab_kw(hab)) - m1((0.5, 0.25, 0.25), "late", **hab_kw(hab))

    tests = [
        ("liking beats wanting, late (default)", dlt(PURE_W, PURE_L, "late", **hab_kw("default"))),
        ("liking beats wanting, late (feed)", dlt(PURE_W, PURE_L, "late", **hab_kw("feed"))),
        ("liking beats wanting, late (poor)", dlt(PURE_W, PURE_L, "late", **hab_kw("poor"))),
        ("anticipation raises late pleasure (default)", dlt(PURE_L, LIKE_ANT, "late", **hab_kw("default"))),
        ("anticipation raises late pleasure (rich)", dlt(PURE_L, LIKE_ANT, "late", **hab_kw("rich"))),
        ("anticipation raises late pleasure (poor)", dlt(PURE_L, LIKE_ANT, "late", **hab_kw("poor"))),
        ("anticipation raises late pleasure (feed)", dlt(PURE_L, LIKE_ANT, "late", **hab_kw("feed"))),
        ("anticipation raises NEW acquisitions (default)", dlt(PURE_L, LIKE_ANT, "acq_new", **hab_kw("default"))),
        ("liking+anticipation beats wanting, late (feed)", dlt(PURE_W, LIKE_ANT, "late", **hab_kw("feed"))),
        ("mix W.25 L.5 G.25 beats pure liking, late (default)", dlt(PURE_L, MIX, "late", **hab_kw("default"))),
        ("mix W.25 L.5 G.25 beats pure liking, late (feed)", dlt(PURE_L, MIX, "late", **hab_kw("feed"))),
        ("liking+anticipation beats mix W.25, late (feed)", dlt(MIX, LIKE_ANT, "late", **hab_kw("feed"))),
        ("wanting weight 0->0.5 lowers late pleasure (default)", want_cost("default")),
        ("wanting weight 0->0.5 lowers late pleasure (feed)", want_cost("feed")),
        ("...lowers it more with the feed than without", lambda: want_cost("feed")() - want_cost("default")()),
        ("remembered liking + anticipation beats pure present liking (default)",
         dlt(PURE_L, LIKE_ANT, "late", lb="remembered", **hab_kw("default"))),
        ("anticipation still pays with 2 of 4 candidates duds, belief sd 1 (default)",
         lambda: np.mean([run(LIKE_ANT, seed=sd, duds=2, bias_sd=1.0)["late"] - run(PURE_L, seed=sd)["late"]
                          for sd in range(NS)])),
        ("signal mix at wW=0.4 worse than policy mix at pi=0.4, late (feed)",
         lambda: m1((0.4, 0.3, 0.3), "late", policy_mix=True, **hab_kw("feed")) - m1((0.4, 0.3, 0.3), "late", **hab_kw("feed"))),
        ("NEW metric counts more than OLD (liking+anticipation, default)", metric_gap(LIKE_ANT, **hab_kw("default"))),
        ("NEW metric counts more than OLD (remembered + anticipation, default)",
         metric_gap(LIKE_ANT, like="remembered", **hab_kw("default"))),
        ("OLD metric counts more than NEW (pure present liking, poor)", lambda: -metric_gap(PURE_L, **hab_kw("poor"))()),
    ]
    for k, (name, f) in enumerate(tests):
        r = ST.sweep(P, f, FKEYS, draws=40, seed=k)
        v = r["vals"]
        print(f"   {name:70s} median {r['median']:+.3f}, middle half {r['q1']:+.3f} to {r['q3']:+.3f}, "
              f"holds (>0) in {100 * r['pos']:.0f}% of {r['n']} worlds, ties {100 * np.mean(v == 0):.0f}%")
