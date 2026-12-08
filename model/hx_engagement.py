"""Engagement vs exposure: splitting "digestion" into structural expertise and engagement capacity.

Re-tests the foothold bridge of hx_variation.py (Q5a: one liked anchor in a disliked region; the
leave rule learned 31% of the region at defaults) when learning needs active engagement.

Research basis (see the learnability notes):
  Belke, Leder & Carbon 2015: challenging ("non-fluent") artworks gained liking only through repeated
    ACTIVE evaluation, not mere exposure, and the gain did not transfer to new works by the same artist.
  Gordon & Holyoak 1983: liking from exposure generalizes to new items that share abstract structure
    (new strings of the same artificial grammar), with an orderly gradient as structure departs.

Items are points x = (u, z) in a 2-D feature space, as in hx_variation, with the axes now named:
  u (axis 0) = surface: which work, song or beer (Belke's "other works by the same artist" differ here)
  z (axis 1) = structure, the "reasons" axis: the grammar or reason the item is liked for
[assumed: one axis of each; the region is the same N(0, Q^2) cloud as hx_variation's]

Digestion splits in two [assumed forms]:
  (a) structural expertise E(z) = ETA * sum_j e_j exp(-(z - z_j)^2 / (2 WE^2))
      Built by uses y_j; e_j = 1 for an engaged use, PASS for a passive one. It generalizes along the
      structure axis only (any surface: all works sharing the grammar), with width WE, and grows slowly.
      It shortens distance: an item's starting liking moves toward liked, by up to XG,
          l0_eff(x) = l0(x) + XG (1 - exp(-E(z) / SE)).
  (b) engagement capacity C: a per-offer budget of attention or effort. An engaged use costs COST.
      C refills by R (1 - s) per offer up to CMAX, so distress s (0..1) or low reserves drain it.
  Item capital (hx_variation's learned capital) is now item-specific and also needs engagement:
          S(x) = sum_j e_j exp(-|x - y_j|^2 / (2 WI^2)),  WI narrow (Belke: no transfer by surface).
  Value of a use of x (hx_variation.bridge, unchanged otherwise):
          v = l0_eff(x) + A_K (1 - exp(-S(x)/sig_K)) h(x) m(x)
  Satiation h, m as in hx_variation (calibrated a_K, d_K, kernel W), from every use, engaged or not
  [assumed: passive exposure wears an item as much as engaged use]. Experienced value does not depend
  on whether the use is engaged [assumed: engagement changes what is learned, not what is felt now].

Legacy check: PASS = 1, XG = 0, WI = WL, unlimited C gives back hx_variation.bridge exactly.

Policies (each offer, every GAP+1 slots: the anchor, MENU new region items, or the familiar
alternative worth OUT; leave rule = take the best predicted option if >= OUT, as hx_variation A):
  passive    leave rule, every use passive (background replay of the anchor)
  engaged    leave rule, a use is engaged whenever C >= COST (engagement goes where the choice goes:
             in practice, engaged returns to the anchor)
  budgeted   when C >= COST, engage with the best-looking new item (a committed, engaged try, taken
             even below OUT); otherwise the leave rule, used passively (passive anchor replay)

Metrics, on a fixed sample of 300 region items, at the end of the run:
  OLD     hx_variation's share liked: fresh l0_eff + G > 0 (no satiation)
  LIKED   sustained experienced liking: the value of a use now, with the satiation the forager has
          built up, > max(0, l0 + MARGIN) (hx_choice_mix's NEW threshold applied per item). Items worn
          down by replay, or only barely above their start, do not count.
  inuse   share of seeds where the last NLAST uses of new (non-anchor) items had mean experienced value
          > max(0, their mean l0 + MARGIN): the forager actually enjoys the region, not just could
  branch  share of second-half offers taken on new items (not the anchor)
  LIKED at H/4: the same, a quarter of the way through (speed)
  gain    value per offer above OUT, second half (gainall: whole run, includes the cost of tries)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hx_acquired_taste as AT  # noqa: E402
import hx_stats as ST  # noqa: E402
import hx_variation as V  # noqa: E402

P = dict(
    # carried over from hx_variation (same values)
    RHO=V.P["RHO"], EPS=V.P["EPS"], W=V.P["W"], Q=V.P["Q"], GAP=V.P["GAP"], MENU=V.P["MENU"],
    K_BR=V.P["K_BR"], L0B=V.P["L0B"], BUMP=V.P["BUMP"], AW=V.P["AW"], WL=V.P["WL"],
    OUT=V.P["OUT"], H_BR=V.P["H_BR"],
    # new [assumed]
    WI=0.15,     # item-capital generalization width (narrow: Belke, no transfer to other works) [assumed]
    WE=0.5,      # expertise generalization width along the structure axis, units of Q [assumed]
    ETA=1.0,     # expertise per engaged use (only ETA/SE matters) [assumed]
    SE=30.0,     # expertise scale: about 21 engaged uses at one structure for half of XG [assumed]
    XG=1.0,      # max liking shift from full expertise (= the anchor's bump: the structure is why the
                 #   anchor is liked) [assumed]
    PASS=0.1,    # learning from a passive use, relative to an engaged one (Belke: ~none) [assumed]
    R=0.5,       # engagement budget refill per offer (one engaged use every other offer) [assumed]
    CMAX=2.0,    # budget cap [assumed]
    COST=1.0,    # budget cost of an engaged use (sets the unit of C)
    MARGIN=0.5,  # LIKED: above initial liking by this much (hx_choice_mix) [measurement choice]
    NLAST=10.0,  # inuse: last uses averaged (hx_choice_mix) [measurement choice]
)
DIM = 2
SEEDS = 8
TEST = np.random.default_rng(777).standard_normal((300, DIM))   # hx_variation's test sample (x Q)


def l0_field(X, foothold, anchor):
    Q, aw = P["Q"], P["AW"] * P["Q"]
    X = np.atleast_2d(X)
    if foothold:
        return P["L0B"] + P["BUMP"] * np.exp(-((X - anchor) ** 2).sum(1) / (2 * aw ** 2))
    d2 = (anchor ** 2).sum()
    mean_bump = P["BUMP"] * aw ** 2 / (aw ** 2 + Q ** 2) * np.exp(-d2 / (2 * (aw ** 2 + Q ** 2)))
    return np.full(len(X), P["L0B"] + mean_bump)


def bridge(policy="engaged", foothold=True, dA=0.5, zA=0.0, s=0.0, seed=0, legacy=False):
    """One run. dA: anchor's surface offset, zA: its structure offset (units of Q). s: distress.
    legacy=True: hx_variation's model (every use learns fully, isotropic kernel WL, no E, no budget)."""
    Q = P["Q"]
    gap = int(round(P["GAP"]))
    A, sig, a, d = AT.params(P["K_BR"])
    WI = (P["WL"] if legacy else P["WI"]) * Q
    WE = P["WE"] * Q
    XG = 0.0 if legacy else P["XG"]
    rng = np.random.default_rng(seed)
    test = Q * TEST
    anchor = np.array([[dA * Q, zA * Q]])
    H = int(P["H_BR"])
    nmax = H // (gap + 1) + 2
    Y = np.zeros((nmax, DIM)); T = np.zeros(nmax); EW = np.zeros(nmax); n = 0
    C = P["CMAX"]
    l0 = lambda X: l0_field(X, foothold, anchor)

    def cap(X):
        if not n:
            return np.zeros(len(X))
        k = np.exp(-((X[:, None] - Y[None, :n]) ** 2).sum(-1) / (2 * WI ** 2))
        return (k * EW[:n]).sum(1)

    def expo(X):
        if not n or XG == 0:
            return np.zeros(len(X))
        k = np.exp(-((X[:, None, 1] - Y[None, :n, 1]) ** 2) / (2 * WE ** 2))
        return P["ETA"] * (k * EW[:n]).sum(1)

    def hm(X, t, own):
        if not n:
            f = sl = np.zeros(len(X))
        else:
            k = np.exp(-((X[:, None] - Y[None, :n]) ** 2).sum(-1) / (2 * P["W"] ** 2))
            f = (k * np.exp(-P["RHO"] * (t - T[:n]))).sum(1)
            sl = (k * np.exp(-P["EPS"] * (t - T[:n]))).sum(1)
        return 1.0 / ((1 + a * (f + own)) * (1 + d * (sl + own)))

    def val(X, t, own, ew):
        """own = 1: value of using X now (its own use counted, learning weight ew); own = 0: after."""
        E = expo(X) + own * ew * P["ETA"]
        G = A * (1 - np.exp(-(cap(X) + own * ew) / sig))
        return l0(X) + XG * (1 - np.exp(-E / P["SE"])) + G * hm(X, t, own)

    def measure(tend):
        E = expo(test)
        base = l0(test) + XG * (1 - np.exp(-E / P["SE"]))
        G = A * (1 - np.exp(-cap(test) / sig))
        exp_now = base + G * hm(test, tend, 0.0)
        return float((exp_now > np.maximum(0.0, l0(test) + P["MARGIN"])).mean()), float((base + G > 0).mean())

    nq = max(1, (H // 4) // (gap + 1))      # checkpoint: a quarter of the horizon
    liked_q = 0.0
    vals, allv, newuse, newv, newl0 = [], [], [], [], []
    for k_, t in enumerate(range(0, H, gap + 1)):
        menu = Q * rng.standard_normal((int(P["MENU"]), DIM))
        if foothold:
            menu = np.vstack([anchor, menu])
        can = legacy or C >= P["COST"]
        if policy == "budgeted" and can and not legacy:
            new = menu[1:] if foothold else menu
            pred = val(new, t, 1.0, 1.0)
            j = int(np.argmax(pred))
            y, go, ew = new[j:j + 1], True, 1.0
        else:
            ew = 1.0 if (legacy or (policy != "passive" and can)) else P["PASS"]
            pred = val(menu, t, 1.0, ew)
            j = int(np.argmax(pred))
            y, go = menu[j:j + 1], pred[j] >= P["OUT"]
        if go:
            Y[n], T[n], EW[n] = y[0], t, ew; n += 1
            v = val(y, t, 0.0, 0.0)[0]
            if ew == 1.0 and not legacy:
                C -= P["COST"]
            isnew = not (foothold and np.allclose(y, anchor))
            if isnew:
                newv.append(v); newl0.append(l0(y)[0])
        else:
            v, isnew = P["OUT"], False
        C = min(P["CMAX"], C + P["R"] * (1 - s))
        allv.append(v - P["OUT"])
        if t >= H // 2:
            vals.append(v - P["OUT"])
            newuse.append(go and isnew)
        if k_ == nq - 1:
            liked_q = measure(float(t + gap + 1))[0]
    liked, old = measure(float(H))
    nl = int(round(P["NLAST"]))
    inuse = float(len(newv) >= nl and np.mean(newv[-nl:]) > max(0.0, np.mean(newl0[-nl:]) + P["MARGIN"]))
    return dict(liked=liked, old=old, liked_q=liked_q, inuse=inuse, branch=float(np.mean(newuse)),
                gain=float(np.mean(vals)), gainall=float(np.mean(allv)), ntried=float(len(newv)),
                engfrac=float(EW[:n].mean()) if n else 0.0)


KS = ("liked", "liked_q", "old", "inuse", "branch", "gain", "gainall", "ntried", "engfrac")


def bmean(seeds=SEEDS, **kw):
    rs = [bridge(seed=sd, **kw) for sd in range(seeds)]
    return {k: float(np.mean([r[k] for r in rs])) for k in KS}


def fm(r):
    return (f"LIKED {r['liked']:4.0%} (at H/4 {r['liked_q']:4.0%})  OLD {r['old']:4.0%}  inuse {r['inuse']:4.0%}  branch {r['branch']:4.0%}"
            f"  gain {r['gain']:+.2f} (all {r['gainall']:+.2f})  tried {r['ntried']:5.1f}  engaged {r['engfrac']:4.0%}")


class over:
    """Temporarily override entries of P."""

    def __init__(self, **kw):
        self.kw = kw

    def __enter__(self):
        self.old = {k: P[k] for k in self.kw}
        P.update(self.kw)

    def __exit__(self, *a):
        P.update(self.old)


KEYS = ["RHO", "EPS", "W", "GAP", "MENU", "K_BR", "L0B", "BUMP", "AW", "WL", "OUT", "H_BR",
        "WI", "WE", "SE", "XG", "PASS", "R", "CMAX"]


def intkeys():
    P["MENU"] = max(2, int(round(P["MENU"])))


POL = ("passive", "engaged", "budgeted")

if __name__ == "__main__":
    print("hx_engagement: does a foothold open a region when learning needs engagement?")
    print("Defaults:", ", ".join(f"{k}={P[k]:g}" for k in P))
    print(__doc__.split("Metrics,")[1].split('"""')[0].rstrip())

    # ------------------------------------------------------------ 0. legacy check
    print("\n0. Legacy check: this model with PASS=1, XG=0, WI=WL, no budget vs hx_variation.bridge (leave rule A)")
    rl = bmean(legacy=True)
    rv = V.bridge_mean()
    print(f"   this model, legacy: {fm(rl)}")
    print(f"   hx_variation.bridge: liked(OLD) {rv['liked']:4.0%}  gain {rv['gain']:+.2f}  (should equal OLD above)")

    # ------------------------------------------------------------ 1. foothold under the split
    print("\n1. Foothold vs uniform region, by policy (anchor at u=0.5Q, z=0; s=0)")
    for pol in POL:
        print(f"   {pol:9s} foothold: {fm(bmean(policy=pol))}")
        print(f"   {'':9s} uniform:  {fm(bmean(policy=pol, foothold=False))}")

    # ------------------------------------------------------------ 2. Foothold decomposition
    print("\n2. Decomposing 'liked one song, kept returning, found a way in' (foothold, leave rule)")
    rows = [
        ("engaged returns (default)", dict(policy="engaged"), {}),
        ("passive replay only", dict(policy="passive"), {}),
        ("exposure counts as engagement (PASS=1)", dict(policy="passive"), dict(PASS=1.0)),
        ("engaged, no structural expertise (XG=0)", dict(policy="engaged"), dict(XG=0.0)),
        ("engaged, XG=0, item learning wide (WI=WL)", dict(policy="engaged"), dict(XG=0.0, WI=P["WL"])),
        ("engaged, expertise only (WI=0.01)", dict(policy="engaged"), dict(WI=0.01)),
        ("engaged, unlimited budget (R=CMAX=1e9)", dict(policy="engaged"), dict(R=1e9, CMAX=1e9)),
    ]
    dec = {}
    for name, kw, ov in rows:
        with over(**ov):
            r = bmean(**kw)
        dec[name] = r
        print(f"   {name:44s} {fm(r)}")
    full, pas = dec["engaged returns (default)"]["liked"], dec["passive replay only"]["liked"]
    print(f"   share of the engaged LIKED gain that needs engagement (1 - passive/engaged): "
          f"{(1 - pas / full) if full else float('nan'):.0%}")
    noE = dec["engaged, no structural expertise (XG=0)"]["liked"]
    print(f"   share carried by structural expertise (1 - noE/full): {(1 - noE / full) if full else float('nan'):.0%}")

    # ------------------------------------------------------------ 3. distress
    print("\n3. Distress s drains the engagement budget (refill R(1-s))")
    for sv in [0.0, 0.25, 0.5, 0.75, 1.0]:
        print(f"   s={sv:<4g}")
        for pol in POL:
            print(f"     {pol:9s} {fm(bmean(policy=pol, s=sv))}")

    # ------------------------------------------------------------ 4. budget size
    print("\n4. Budget refill R per offer (s=0)")
    for Rv in [0.1, 0.25, 0.5, 1.0]:
        with over(R=Rv):
            print(f"   R={Rv:<4g} engaged:  {fm(bmean(policy='engaged'))}")
            print(f"   {'':6s} budgeted: {fm(bmean(policy='budgeted'))}")

    # ------------------------------------------------------------ 5. where the anchor sits
    print("\n5. Anchor position: surface offset u vs structure offset z (engaged / budgeted)")
    for dA, zA in [(0.5, 0.0), (1.5, 0.0), (0.0, 1.0), (0.5, 1.5)]:
        print(f"   u={dA}Q z={zA}Q engaged:  {fm(bmean(policy='engaged', dA=dA, zA=zA))}")
        print(f"   {'':10s} budgeted: {fm(bmean(policy='budgeted', dA=dA, zA=zA))}")
        print(f"   {'':10s} legacy:   {fm(bmean(legacy=True, dA=dA, zA=zA))}")

    # ------------------------------------------------------------ 6. structure width
    print("\n6. How far expertise generalizes along structure, WE (engaged / budgeted)")
    for we in [0.1, 0.25, 0.5, 1.0, 2.0]:
        with over(WE=we):
            print(f"   WE={we:<4g}Q engaged:  {fm(bmean(policy='engaged'))}")
            print(f"   {'':8s} budgeted: {fm(bmean(policy='budgeted'))}")

    # ------------------------------------------------------------ 7. passive learning share
    print("\n7. How much a passive use teaches, PASS (passive replay / engaged returns)")
    for pv in [0.0, 0.1, 0.25, 0.5, 1.0]:
        with over(PASS=pv):
            print(f"   PASS={pv:<4g} passive: {fm(bmean(policy='passive'))}")
            print(f"   {'':9s} engaged: {fm(bmean(policy='engaged'))}")

    # ------------------------------------------------------------ robustness
    NW = 20
    print(f"\nRobustness: parameters redrawn log-uniformly within 3x (hx_stats.perturbed), the same {NW} worlds for every claim, 2 seeds each")
    print("   Redrawn:", ", ".join(KEYS))

    # Every claim is evaluated in the same NW worlds, so ties can be read against "anchor taken".
    E_, PS, BU = dict(policy="engaged"), dict(policy="passive"), dict(policy="budgeted")
    runs = {
        "eng": (E_, {}), "pas": (PS, {}), "bud": (BU, {}), "leg": (dict(legacy=True), {}),
        "eng_u": (dict(policy="engaged", foothold=False), {}),
        "pas_u": (dict(policy="passive", foothold=False), {}),
        "bud_u": (dict(policy="budgeted", foothold=False), {}),
        "eng_noE": (E_, dict(XG=0.0)),
        "eng_s5": (dict(policy="engaged", s=0.5), {}), "bud_s5": (dict(policy="budgeted", s=0.5), {}),
        "eng_z": (dict(policy="engaged", zA=1.5), {}), "eng_u15": (dict(policy="engaged", dA=1.5), {}),
        "pas_P1": (PS, dict(PASS=1.0)),
    }
    claims = [
        ("engaged returns LIKED > passive replay LIKED (foothold)", lambda r: r["eng"]["liked"] - r["pas"]["liked"]),
        ("legacy (hx_variation) LIKED > passive replay LIKED", lambda r: r["leg"]["liked"] - r["pas"]["liked"]),
        ("legacy (hx_variation) OLD > passive replay OLD", lambda r: r["leg"]["old"] - r["pas"]["old"]),
        ("engaged returns LIKED > legacy LIKED", lambda r: r["eng"]["liked"] - r["leg"]["liked"]),
        ("exposure-as-engagement (PASS=1) LIKED > passive replay", lambda r: r["pas_P1"]["liked"] - r["pas"]["liked"]),
        ("foothold beats uniform, engaged returns (LIKED)", lambda r: r["eng"]["liked"] - r["eng_u"]["liked"]),
        ("foothold beats uniform, passive replay (LIKED)", lambda r: r["pas"]["liked"] - r["pas_u"]["liked"]),
        ("foothold beats uniform, budgeted (LIKED)", lambda r: r["bud"]["liked"] - r["bud_u"]["liked"]),
        ("foothold beats uniform, budgeted (late gain)", lambda r: r["bud"]["gain"] - r["bud_u"]["gain"]),
        ("budgeted LIKED > engaged returns LIKED", lambda r: r["bud"]["liked"] - r["eng"]["liked"]),
        ("budgeted LIKED at H/4 > engaged returns LIKED at H/4", lambda r: r["bud"]["liked_q"] - r["eng"]["liked_q"]),
        ("budgeted branches more than engaged (late new-item use)", lambda r: r["bud"]["branch"] - r["eng"]["branch"]),
        ("budgeted late gain > engaged returns late gain", lambda r: r["bud"]["gain"] - r["eng"]["gain"]),
        ("budgeted whole-run gain > engaged returns whole-run gain", lambda r: r["bud"]["gainall"] - r["eng"]["gainall"]),
        ("structural expertise raises engaged LIKED (XG on vs 0)", lambda r: r["eng"]["liked"] - r["eng_noE"]["liked"]),
        ("distress s=0.5 lowers engaged LIKED", lambda r: r["eng"]["liked"] - r["eng_s5"]["liked"]),
        ("distress s=0.5 lowers engaged LIKED at H/4", lambda r: r["eng"]["liked_q"] - r["eng_s5"]["liked_q"]),
        ("distress s=0.5 lowers budgeted LIKED", lambda r: r["bud"]["liked"] - r["bud_s5"]["liked"]),
        ("distress s=0.5 lowers budgeted LIKED at H/4", lambda r: r["bud"]["liked_q"] - r["bud_s5"]["liked_q"]),
        ("distress s=0.5: budgeted still > passive (LIKED)", lambda r: r["bud_s5"]["liked"] - r["pas"]["liked"]),
        ("anchor at structure edge (z=1.5Q) lowers engaged LIKED", lambda r: r["eng"]["liked"] - r["eng_z"]["liked"]),
        ("anchor at surface edge (u=1.5Q) lowers engaged LIKED", lambda r: r["eng"]["liked"] - r["eng_u15"]["liked"]),
        ("structure-edge anchor loses more than surface-edge anchor", lambda r: r["eng_u15"]["liked"] - r["eng_z"]["liked"]),
        ("engaged: OLD share > LIKED share (old metric overstates)", lambda r: r["eng"]["old"] - r["eng"]["liked"]),
    ]
    rng = np.random.default_rng(100)
    W_ = []
    for w in range(NW):
        with ST.perturbed(P, rng, KEYS):
            intkeys()
            r = {}
            for name, (kw, ov) in runs.items():
                with over(**ov):
                    rr = [bridge(seed=sd, **kw) for sd in range(2)]
                r[name] = {k: float(np.mean([x[k] for x in rr])) for k in KS}
            W_.append(r)
    act = np.array([r["eng"]["gain"] > 1e-9 for r in W_])
    print(f"   Anchor taken at all (engaged forager uses the region): {act.mean():.0%} of worlds; in the rest the")
    print("   redrawn anchor (L0B + BUMP) is not worth trying against OUT and nothing is learned by any leave-rule policy.")
    print("   Each effect is signed so that > 0 means the named claim holds. 'active' = among worlds where the anchor is taken.")
    for name, f in claims:
        v = np.array([f(r) for r in W_])
        tie = np.abs(v) < 1e-9
        print(f"   {name:58s} median {np.median(v):+.3f}, middle half {np.percentile(v, 25):+.3f} to "
              f"{np.percentile(v, 75):+.3f}, holds {100 * (v > 1e-9).mean():.0f}%, ties {100 * tie.mean():.0f}%"
              f" | active: holds {100 * (v[act] > 1e-9).mean():.0f}%, ties {100 * tie[act].mean():.0f}%")
