"""Non-grasping wanting: can liking grow while wanting stays flat, and what does wanting need?

Question. Wanting is fine "if we can shape wanting to things that are good for you, and it's not
like this like thirst... or like this grasping" (reeswrites, Dec 2026). Can liking grow while
wanting stays flat, and what does that cost or buy? Which of three properties of wanting are
necessary or sufficient for good outcomes when wanting steers choice?
  calibration  wanting tracks eventual liking: its level for each source is what using the source
               will actually feel like now plus the liking that use builds (the true growth), with
               no lag, no salience bias and no sensitization.
  no sting     unmet wanting is not felt as suffering.
  direction    wanting points at growth: it adds an extra pull toward sources whose use builds
               liking, by the believed growth (so it can be fooled by duds).

World. hx_choice_mix.py's forager, reused (hx_foraging's habitat and P, the calibrated acquired-
taste curve; 3 familiar sources, 4 complex candidates, optionally the engineered feed). One source
per slot; everything else recovers. Experienced value, liking (the oracle next value, switch cost
included) and believed growth grow_i = HZ * Ab_i * (exp(-S_i/sig_i) - exp(-(S_i+1)/sig_i)) are
hx_choice_mix's, computed the same way.

Wanting w_i, built from switches:
  base     calibration off: the repo's urge, hx_combined.want_score(): SAL_i * (cached_i + sens_i),
           with cached value learned at rate ETA only on use and sensitization SENS per use
           decaying WDECAY per slot (exactly as in hx_choice_mix).
           calibration on: like_i + HZ * A_i * (exp(-S_i/sig_i) - exp(-(S_i+1)/sig_i)), the true
           next value plus the true growth one more use brings.
           calibration "now" (a midpoint used in W4): like_i only, present liking with no lag,
           bias or sensitization, and no growth.
  + DW * grow_i  if direction is on (believed growth; the feed has none).
  flat     (optional) w scaled by 1 / max_j |w_j| every slot: same ranking, intensity held at 1.

Choice (a policy mix, the pi of hx_combined and hx_p7): with probability PI_W wanting picks
argmax w; otherwise the other chooser picks: "ant" = liking + anticipated growth (hx_choice_mix's
best chooser) or "present" = present liking only (myopic). A signal-mix variant (score =
PI_W * w + (1 - PI_W) * other) is used only to test flat wanting.

Sting. Each slot after the sampling round, unmet wanting is felt as
    sting = TAU * max(0, max_{j != chosen} w_j - w_chosen),
wanting something more than what you are doing (a frustrated urge). With sting off, TAU = 0.
Sting is felt only: it never changes a choice. Net value = experienced value - LAM * sting
(LAM = hx_combined's suffering weight). Note: hx_combined's opt-in tension counts each unchosen
source's wanting above its own liking instead; with calibrated wanting that would sting for every
growing source not chosen, which is not what "unmet wanting" means here.

Outcomes. late = mean experienced value in the last third (long-run liked experience); net = late
minus LAM * mean sting in the last third; LIKED = hx_choice_mix's NEW metric (sustained
experienced liking over a candidate's last 10 uses); liking growth = mean over candidates of the
experienced value of its last 10 uses minus its first use (how much liking the candidates gained);
wanting intensity = mean of max_j w_j over the first EARLY slots after sampling and over the last
third (unflattened).
"Good" = net within GOOD_TOL of the reference chooser (liking + anticipation, no wanting at all)
and LIKED within 0.5 of it.

New parameters [assumed]: TAU, DW, GOOD_TOL. Everything else is hx_choice_mix's (and through it
hx_foraging's and hx_combined's). All invented except the acquired-taste fit.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hx_acquired_taste as AT  # noqa: E402
import hx_choice_mix as CM  # noqa: E402  (its P is hx_foraging's P plus its Q)
import hx_combined as HC  # noqa: E402
import hx_foraging as FO  # noqa: E402
import hx_stats as ST  # noqa: E402

Q = dict(
    TAU=0.5,          # sting per unit of unmet wanting (hx_craving's larger tension value) [assumed]
    DW=1.0,           # weight of the direction pull, in units of believed growth [assumed]
    GOOD_TOL=0.05,    # "good": net long-run pleasure within this of the reference chooser [assumed]
    EARLY=150.0,      # "early" window for liking growth and wanting intensity: slots after sampling [assumed]
)
P = CM.P
P.update(Q)
LAM = HC.P["LAM"]
FAM, CAND = CM.FAM, CM.CAND
HABS = [("default", 0.3, None), ("feed", 0.3, 1.0), ("poor+feed", -0.3, 1.0)]


def run(cal=False, sting=True, dirn=False, pi=1.0, other="ant", flat=False, mix="policy",
        F=None, fam_l0=None, duds=0, bias_sd=0.0, seed=0, nowant=False):
    """One forager. nowant=True: the reference chooser (other alone, no wanting, no sting)."""
    with CM.urge_params():
        return _run(cal, sting, dirn, pi, other, flat, mix, F, fam_l0, duds, bias_sd, seed, nowant)


def _run(cal, sting, dirn, pi, other, flat, mix, F, fam_l0, duds, bias_sd, seed, nowant):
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
    Ab = A.copy()
    A[FAM:FAM + duds] = 0.0                      # duds never grow but are believed to
    if bias_sd:
        Ab = Ab * np.exp(np.random.default_rng(777 + seed).normal(0, bias_sd, len(Ab)))
    kinds = ["sensory"] * FAM + ["acquired"] * CAND
    feed = F is not None
    if feed:
        A, sig, Ab = np.r_[A, F], np.r_[sig, 1e-9], np.r_[Ab, 0.0]
        a, d = np.r_[a, AT.A0], np.r_[d, AT.A0 / 5]
        l0, S, K = np.r_[l0, 0.0], np.r_[S, 0.0], np.r_[K, 0.0]
        kinds.append("feed")
        n += 1
    U = [HC.src(k, 0.0) for k in kinds]
    ucfg = dict(sal="biased")
    cand = np.zeros(n, bool)
    cand[FAM:FAM + CAND] = True
    sw = np.full(n, P["SW"])
    if feed:
        sw[-1] = 0.0
    Al, Abl, sgl, al, dl, l0l, Sl, swl = (list(map(float, x)) for x in (A, Ab, sig, a, d, l0, S, sw))
    h, m = [1.0] * n, [1.0] * n
    ex = math.exp
    rng = np.random.default_rng(seed)
    H = int(P["H"])
    rh, rm = ex(-P["RHO"]), ex(-P["EPS"])
    eta, wdec = HC.P["ETA"], 1 - HC.P["WDECAY"]
    sens = [HC.P["SENS"].get(k, HC.P["SENS0"]) for k in kinds]
    hist = [[] for _ in range(n)]
    vals, stg, inten = np.zeros(H), np.zeros(H), np.full(H, np.nan)
    hz, tau, dw = P["HZ"], (P["TAU"] if sting and not nowant else 0.0), P["DW"]
    late_use = np.zeros(n, int)
    R = range(n)
    cur = -1
    for t in range(H):
        if t < n:
            i = t
        else:
            lk, gb, gt = [], [], []
            for j in R:
                e0, e1 = ex(-Sl[j] / sgl[j]), ex(-(Sl[j] + 1) / sgl[j])
                x = l0l[j] + Al[j] * (1 - e1) * h[j] * (1 - al[j]) * m[j] * (1 - dl[j])
                lk.append(x - (0.0 if j == cur else swl[j]))
                isf = feed and j == n - 1
                gb.append(0.0 if isf else hz * Abl[j] * (e0 - e1))
                gt.append(0.0 if isf else hz * Al[j] * (e0 - e1))
            oth = [lk[j] + gb[j] for j in R] if other == "ant" else lk
            if nowant:
                i = max(R, key=oth.__getitem__)
            else:
                if cal == "now":                 # calibrated to present liking only (no growth)
                    w = list(lk)
                elif cal:
                    w = [lk[j] + gt[j] for j in R]
                else:
                    w = [HC.want_score(u, None, ucfg) for u in U]
                if dirn:
                    w = [w[j] + dw * gb[j] for j in R]
                inten[t] = max(w)
                if flat:
                    z = max(abs(x) for x in w) or 1.0
                    w = [x / z for x in w]
                if mix == "policy":
                    i = max(R, key=w.__getitem__) if rng.random() < pi else max(R, key=oth.__getitem__)
                else:
                    sc = [pi * w[j] + (1 - pi) * oth[j] for j in R]
                    i = max(R, key=sc.__getitem__)
                if tau:
                    gap = max(w[j] for j in R if j != i) - w[i]
                    stg[t] = tau * max(0.0, gap)
        Sl[i] += 1
        h[i] *= 1 - al[i]
        m[i] *= 1 - dl[i]
        v = l0l[i] + Al[i] * (1 - ex(-Sl[i] / sgl[i])) * h[i] * m[i]
        hist[i].append(v)
        u = U[i]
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
    nl = max(1, int(round(P["NLAST"])))
    lastmean = np.array([np.mean(x[-nl:]) if len(x) >= nl else -np.inf for x in hist])
    liked = int((cand & (lastmean > 0) & (lastmean > l0 + P["MARGIN"])).sum())
    T3 = H - H // 3
    early = slice(n, n + int(P["EARLY"]))
    late = vals[T3:].mean()
    return dict(late=late, sting=stg[T3:].mean(), net=late - LAM * stg[T3:].mean(), liked=liked,
                lgrow=float(np.mean([np.mean(x[-nl:]) - x[0] for x in (hist[j] for j in np.where(cand)[0])])), int_e=np.nanmean(inten[early]) if not nowant else 0.0,
                int_l=np.nanmean(inten[T3:]) if not nowant else 0.0,
                feed=(late_use[-1] / late_use.sum()) if feed else 0.0, cand=late_use[cand].sum() / late_use.sum())


OUT = ("late", "sting", "net", "liked", "lgrow", "int_e", "int_l", "feed", "cand")


def avg(seeds=20, **kw):
    rs = [run(seed=sd, **kw) for sd in range(seeds)]
    return {k: float(np.mean([r[k] for r in rs])) for k in OUT}


def hk(name):
    for nm, fl, F in HABS:
        if nm == name:
            return dict(fam_l0=fl, F=F)
    raise KeyError(name)


def fmt(r):
    return (f"late {r['late']:+.3f} sting {r['sting']:.3f} net {r['net']:+.3f} LIKED {r['liked']:.2f} | "
            f"liking growth {r['lgrow']:+.3f}, wanting intensity {r['int_e']:.2f} -> {r['int_l']:.2f} | "
            f"cand {r['cand']:4.0%} feed {r['feed']:4.0%}")


COMBOS = [(c, s, d) for c in (False, True) for s in (True, False) for d in (False, True)]


def cname(c, s, d):
    cn = "cal(now)" if c == "now" else "cal"
    return "+".join([x for x, on in ((cn, c), ("nosting", not s), ("dir", d)) if on]) or "none"


SEEDS = 20

if __name__ == "__main__":
    print(__doc__.split("\n")[0])
    print("hx_choice_mix world; parameters:", ", ".join(f"{k}={P[k]:g}" for k in P))
    print(f"suffering weight LAM={LAM:g} (hx_combined); {SEEDS} seeds per cell")

    print("\nW1. Can liking grow while wanting stays flat? The reference chooser (liking + anticipation,")
    print("   no wanting) next to wanting that is computed but steers little or not at all (pi = 0, 0.1).")
    print("   Intensity = mean max_j w_j, first 150 slots vs last third.")
    for hn, _, _ in HABS:
        print(f"  {hn}")
        print(f"   {'reference (no wanting)':34s} " + fmt(avg(SEEDS, nowant=True, **hk(hn))))
        for pi in (0.0, 0.1):
            for c in (False, True):
                r = avg(SEEDS, cal=c, pi=pi, **hk(hn))
                print(f"   {('calibrated' if c else 'repo urge') + f', pi={pi}':34s} " + fmt(r))
            r = avg(SEEDS, cal=False, pi=pi, flat=True, **hk(hn))
            print(f"   {f'repo urge, flat, pi={pi}':34s} " + fmt(r))

    print("\nW2. Flat wanting: intensity held at 1 by rescaling every slot. Policy mix (wanting picks")
    print("   w.p. pi): choices identical by construction, only sting changes. Signal mix (pi * w +")
    print("   (1 - pi) * liking+anticipation): flat wanting's weight shrinks as liking grows.")
    for hn in ("feed", "poor+feed"):
        print(f"  {hn}")
        for mix in ("policy", "signal"):
            for pi in (0.25, 0.5):
                a_, b_ = avg(SEEDS, pi=pi, mix=mix, **hk(hn)), avg(SEEDS, pi=pi, mix=mix, flat=True, **hk(hn))
                print(f"   {mix:6s} pi={pi:.2f} raw : " + fmt(a_))
                print(f"   {mix:6s} pi={pi:.2f} flat: " + fmt(b_))

    print("\nW3. Factorial: calibration x no sting x direction, wanting steering w.p. pi, the rest by")
    print("   'ant' (liking + anticipation) or 'present' (myopic liking). Good = net within "
          f"{P['GOOD_TOL']:g} of the reference and LIKED within 0.5.")
    good = {}
    for hn, _, _ in HABS:
        ref = avg(SEEDS, nowant=True, **hk(hn))
        print(f"  {hn}: reference " + fmt(ref))
        for other in ("ant", "present"):
            for pi in (0.5, 1.0):
                if other == "present" and pi == 1.0:
                    continue                     # pi = 1: the other chooser never picks
                for c, s, d in COMBOS:
                    r = avg(SEEDS, cal=c, sting=s, dirn=d, pi=pi, other=other, **hk(hn))
                    ok = r["net"] >= ref["net"] - P["GOOD_TOL"] and r["liked"] >= ref["liked"] - 0.5
                    good[hn, other, pi, (c, s, d)] = ok
                    print(f"   {other:7s} pi={pi:.1f} {cname(c, s, d):20s} {'GOOD' if ok else '    '} " + fmt(r))

    print("\nW3b. Necessary / sufficient across the cells above (each property: on in every good cell?")
    print("   every cell with it on good?), and which combinations are good everywhere.")
    cells = sorted({k[:3] for k in good})
    for idx, nm in enumerate(("calibration", "no sting", "direction")):
        on = [good[c + (cb,)] for c in cells for cb in COMBOS if (cb[idx] if idx != 1 else not cb[1])]
        off = [good[c + (cb,)] for c in cells for cb in COMBOS if not (cb[idx] if idx != 1 else not cb[1])]
        print(f"   {nm:12s} good when on {sum(on)}/{len(on)}, good when off {sum(off)}/{len(off)}  -> "
              f"{'sufficient' if all(on) else 'not sufficient'}, {'necessary' if not any(off) else 'not necessary'}")
    for cb in COMBOS:
        g = [good[c + (cb,)] for c in cells]
        print(f"   {cname(*cb):20s} good in {sum(g)}/{len(g)} settings")

    print("\nW4. Taking calibration apart: calibrated to present liking only ('now': no lag, bias or")
    print("   sensitization, no growth) vs to eventual liking, with and without direction. pi = 0.5 and 1,")
    print("   other = present (myopic); feed habitat. Then fallible beliefs: 2 of 4 candidates duds (believed")
    print("   to grow, never do), believed growth off by a lognormal factor (sd 1).")
    LST = [(False, True, False), (False, True, True), ("now", True, False), ("now", True, True),
           (True, True, False), (True, True, True)]
    for lab, xk in [("true beliefs", {}), ("2 duds, belief sd 1", dict(duds=2, bias_sd=1.0))]:
        print(f"  {lab}: reference (liking + anticipation) " + fmt(avg(SEEDS, nowant=True, **xk, **hk("feed"))))
        for pi in (0.5, 1.0):
            for c, s, d in LST:
                print(f"   pi={pi:.1f} {cname(c, s, d):22s} " + fmt(avg(SEEDS, cal=c, sting=s, dirn=d, pi=pi, other="present",
                                                                         **xk, **hk("feed"))))

    print("\nW5. Robustness: invented parameters redrawn log-uniformly within 3x (hx_stats.sweep), 20 worlds,")
    print("   4 seeds each. Redrawn: " + ", ".join(CM.FKEYS + ["TAU"]) + ". Effects are differences in net")
    print("   (or LIKED) between the two named wantings on the same seeds.")
    NS = 4

    def dnet(ka, kb, key="net"):
        return lambda: np.mean([run(seed=sd, **kb)[key] - run(seed=sd, **ka)[key] for sd in range(NS)])

    U0 = dict(cal=False, sting=True, dirn=False)
    tests = [
        ("calibration raises net, pi=1 (feed)", dnet(dict(U0, pi=1.0, **hk("feed")), dict(U0, cal=True, pi=1.0, **hk("feed")))),
        ("calibration raises net, pi=0.5, present (default)", dnet(dict(U0, pi=0.5, other="present", **hk("default")),
                                                             dict(U0, cal=True, pi=0.5, other="present", **hk("default")))),
        ("calibrated wanting at pi=1 within 0.05 of reference (feed)",
         lambda: 0.05 + np.mean([run(seed=sd, cal=True, pi=1.0, **hk("feed"))["net"]
                                 - run(seed=sd, nowant=True, **hk("feed"))["net"] for sd in range(NS)])),
        ("direction raises net, uncalibrated, pi=0.5, present (feed)",
         dnet(dict(U0, pi=0.5, other="present", **hk("feed")), dict(U0, dirn=True, pi=0.5, other="present", **hk("feed")))),
        ("direction raises LIKED, uncalibrated, pi=0.5, present (feed)",
         dnet(dict(U0, pi=0.5, other="present", **hk("feed")), dict(U0, dirn=True, pi=0.5, other="present", **hk("feed")), "liked")),
        ("direction raises net, uncalibrated, pi=1 (feed)", dnet(dict(U0, pi=1.0, **hk("feed")), dict(U0, dirn=True, pi=1.0, **hk("feed")))),
        ("no sting raises net, uncalibrated, pi=0.5 (feed)", dnet(dict(U0, pi=0.5, **hk("feed")), dict(U0, sting=False, pi=0.5, **hk("feed")))),
        ("direction without calibration reaches the reference, pi=0.5, present (feed)",
         lambda: 0.05 + np.mean([run(seed=sd, dirn=True, sting=False, pi=0.5, other="present", **hk("feed"))["net"]
                                 - run(seed=sd, nowant=True, **hk("feed"))["net"] for sd in range(NS)])),
        ("flat wanting (signal mix pi=0.25) raises net (feed)",
         dnet(dict(U0, pi=0.25, mix="signal", **hk("feed")), dict(U0, pi=0.25, mix="signal", flat=True, **hk("feed")))),
        ("liking grows under the reference chooser (late - early, feed)",
         lambda: np.mean([run(seed=sd, nowant=True, **hk("feed"))["lgrow"] for sd in range(NS)])),
        ("repo urge's intensity rises as liking grows, pi=0 (feed)",
         lambda: np.mean([(lambda r: r["int_l"] - r["int_e"])(run(seed=sd, pi=0.0, **hk("feed"))) for sd in range(NS)])),
        ("calibration to now plus direction within 0.05 of reference, pi=1 (feed)",
         lambda: 0.05 + np.mean([run(seed=sd, cal="now", dirn=True, pi=1.0, **hk("feed"))["net"]
                                 - run(seed=sd, nowant=True, **hk("feed"))["net"] for sd in range(NS)])),
    ]
    keys = CM.FKEYS + ["TAU"]
    for k, (name, f) in enumerate(tests):
        r = ST.sweep(P, f, keys, draws=20, seed=k)
        v = r["vals"]
        print(f"   {name:78s} median {r['median']:+.3f}, middle half {r['q1']:+.3f} to {r['q3']:+.3f}, "
              f"holds (>0) in {100 * r['pos']:.0f}% of {r['n']} worlds, ties {100 * np.mean(v == 0):.0f}%")
