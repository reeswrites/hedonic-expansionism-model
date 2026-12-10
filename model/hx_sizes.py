"""Fixed sizes: are findings sensitive to "A = 3 attention slots" and "suffering is one scalar S"?
(gap 2 of the fixed-sizes and body-state review; README section "Are the fixed sizes load-bearing?").

Part A. Attention slots. hx_model_v1 (finding 2) and hx_arousal (finding 9) give every hour exactly A = 3
slots; aversive parts past the capture threshold take slots first, liked parts fill the rest. Both scripts now
take A_ (an int, or a callable per waking hour; default unchanged, results identical). Conditions:
  fixed A = 2, 4, 5
  day       A falls through the day as sleepiness builds (4, 4, 4, 3, 3, 3, 2, 2, 2 over the nine waking
            hours; mean 3) [assumed; direction: sleep loss impairs attention, Lim & Dinges 2010]
  random    A drawn from {2, 3, 4} each hour (mean 3)
  narrowing (arousal model only) A = round(3 (1.5 - a)): high arousal narrows attention, low arousal widens it
            (Easterbrook 1959 cue utilization; attention gain in prior-art/stimulation_challenge.md) [form assumed]
  worry     capture threshold x 0.6 (worry makes aversive parts grab attention sooner; Eysenck et al. 2007)
  pain      one slot held by a pain part (A = 2) and -0.3 felt per hour
Claims checked (directions, as stated in the README):
  F2a  without calm (e = 0), resolution backfires: V(r = 4) < V(r = 1) and V(r = 4) < best V
  F2b  calm that also releases capture (e = 0.8, tau x (1 + 2e)) keeps paying: V(4) > V(2)
  F2c  calm that only softens (e = 0.8, no release) peaks in the middle: best r is 2 or 3
  F9a  equanimity's gain (e 0 -> 0.8) is larger at high arousal (0.8) than at low (0.2)
  F9b  high arousal is worst: V(a = 0.8) < V(a = 0.5) at e = 0 and e = 0.8
  F9c  moderate arousal is best even for a person whose ideal is 0.8 (best a in 0.3-0.7)

Part B. Two kinds of suffering. Physical (pain, illness, exhaustion) and worry (anxiety, rumination). The
kinds differ in five properties [all INVENTED in size; directions from prior-art/body_state.md §3]:
                  numbs felt liking  blocks learning  relieved by rest  relieved by absorption  fades
  physical        x1.4               x0.6             0.35/unit         0                       0.10/period
  worry           x0.6               x1.4             0.15/unit         0.10/unit               0.02/period
  (directions: threat blunts reward learning, Bogdan & Pizzagalli 2006; anxiety captures attention and
  impairs control, Eysenck et al. 2007; separate neural representations for physical and social pain,
  Woo et al. 2014; behavioral activation relieves depression, theory §4.3; acute pain fades, worry lingers.)
  B1 finding 3 (hx_p4's model, two stocks; best threshold per policy, rollouts rather than the DP):
     F3a  relieving first beats expanding first from high distress (S0 = 8)
     F3b  the best policy relieves at all (best gate threshold < S0)
     F3c  a fixed 50/50 split loses to the best gate (all-or-none, not a constant share)
  B2 finding 4 (hx_relief_types2's model, two stocks; mu = 0.15, rebound 0.3; rebound split like the stock):
     F4a  habitual numbing (numb whenever S > 0.5) is worse than doing nothing
     F4b  the best policy numbs at most twice (a bridge, not a habit)
  B3 finding 6 (hx_acquired_taste.p_acquire): F6a distress lowers acquisition; F6b spacing beats massing
     under distress. Physical: the learned part is felt x (1 - 0.5 s) and persistence x (1 - 0.5 s);
     worry: learning x (1 - 0.5 s) and trying and persistence x (1 - s) [assumed].
Each check runs with all suffering of one kind, half and half, and the property swaps that isolate which
property matters. "scalar" reproduces the original script's setting.
Runtime about 15 seconds of CPU on one core.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hx_model_v1 as V1  # noqa: E402
import hx_arousal as AR  # noqa: E402
import hx_p4 as P4  # noqa: E402
import hx_relief_types2 as RT  # noqa: E402
import hx_acquired_taste as AT  # noqa: E402

SEEDS_V1, SEEDS_AR = 16, 10


# ------------------------------------------------------------------ Part A: attention slots
def day_A(k, rng):
    return (4, 4, 4, 3, 3, 3, 2, 2, 2)[min(k, 8)]


def rand_A(k, rng):
    return int(rng.integers(2, 5))


A_CONDS = {"A = 3 (repo)": dict(A_=None), "A = 2": dict(A_=2), "A = 4": dict(A_=4), "A = 5": dict(A_=5),
           "A falls through the day": dict(A_=day_A), "A random 2-4": dict(A_=rand_A),
           "A narrows with arousal": dict(A_="narrow"), "worry: capture x0.6": dict(A_=None, tau=0.6),
           "pain holds a slot": dict(A_=2, pain=0.3)}


def v1_mean(r, e, release, cond):
    old = V1.TAU
    V1.TAU = 0.8 * (1 + 2 * e if release else 1) * cond.get("tau", 1.0)
    A_ = cond["A_"] if cond["A_"] != "narrow" else None   # no arousal in v1: narrowing = repo A
    try:
        vals = [np.mean([v for _, v in V1.run(r, e, sd, days=30, A_=A_)]) for sd in range(SEEDS_V1)]
    finally:
        V1.TAU = old
    return np.mean(vals) - cond.get("pain", 0.0)


def ar_mean(a, e, cond, ideal=0.5):
    A_ = cond["A_"]
    if A_ == "narrow":
        A_ = max(1, int(round(3 * (1.5 - a))))
    old = V1.TAU
    V1.TAU = 0.8 * cond.get("tau", 1.0)
    try:
        v = AR.avg(seeds=SEEDS_AR, a=a, e=e, ideal=ideal, days=20, A_=A_)[0]
    finally:
        V1.TAU = old
    return v - cond.get("pain", 0.0)


def part_a():
    print("Part A. Attention slots. Mean felt valence per hour; claims as in the docstring.")
    print(f"  {'condition':<26} | v1 e=0 r1/r2/r3/r4        | e=.8 release r2/r4 | e=.8 soften r1..r4      | F2a F2b F2c")
    checks = {}
    for name, cond in A_CONDS.items():
        e0 = [v1_mean(r, 0.0, False, cond) for r in (1, 2, 3, 4)]
        rel = [v1_mean(r, 0.8, True, cond) for r in (2, 4)]
        sof = [v1_mean(r, 0.8, False, cond) for r in (1, 2, 3, 4)]
        f2a = e0[3] < e0[0] and e0[3] < max(e0)
        f2b = rel[1] > rel[0]
        f2c = int(np.argmax(sof)) in (1, 2)
        checks[name] = dict(F2a=f2a, F2b=f2b, F2c=f2c)
        print(f"  {name:<26} | " + "/".join(f"{x:+.2f}" for x in e0) + "   | " + "/".join(f"{x:+.2f}" for x in rel)
              + "        | " + "/".join(f"{x:+.2f}" for x in sof) + f" | {yn(f2a)} {yn(f2b)} {yn(f2c)}")
    print(f"\n  {'condition':<26} | arousal model, r=3: e=0 a.2/.5/.8 | e=.8 a.2/.5/.8 | best a, ideal .8 | F9a F9b F9c")
    for name, cond in A_CONDS.items():
        e0 = [ar_mean(a, 0.0, cond) for a in (0.2, 0.5, 0.8)]
        e8 = [ar_mean(a, 0.8, cond) for a in (0.2, 0.5, 0.8)]
        grid = [0.1, 0.3, 0.5, 0.7, 0.9]
        hi = [ar_mean(a, 0.5, cond, ideal=0.8) for a in grid]
        best = grid[int(np.argmax(hi))]
        f9a = (e8[2] - e0[2]) > (e8[0] - e0[0])
        f9b = e0[2] < e0[1] and e8[2] < e8[1]
        f9c = 0.3 <= best <= 0.7
        checks[name].update(F9a=f9a, F9b=f9b, F9c=f9c)
        print(f"  {name:<26} | " + "/".join(f"{x:+.2f}" for x in e0) + "        | "
              + "/".join(f"{x:+.2f}" for x in e8) + f" | {best:.1f}              | {yn(f9a)} {yn(f9b)} {yn(f9c)}")
    return checks


def yn(b):
    return "yes" if b else "NO "


# ------------------------------------------------------------------ Part B: two kinds of suffering
PHYS = dict(cg=1.4, cp=0.6, rho=0.35, psi=0.0, fade=0.10)
WORRY = dict(cg=0.6, cp=1.4, rho=0.15, psi=0.10, fade=0.02)
SPLITS = {"physical": (1.0, PHYS, WORRY), "worry": (0.0, PHYS, WORRY), "half and half": (0.5, PHYS, WORRY),
          "worry, rest relieves it like pain": (0.0, PHYS, dict(WORRY, rho=0.35)),
          "worry, no relief from absorption": (0.0, PHYS, dict(WORRY, psi=0.0)),
          "worry, fades like pain": (0.0, PHYS, dict(WORRY, fade=0.10)),
          "physical, lingers like worry": (1.0, dict(PHYS, fade=0.02), WORRY)}


def p4_two(share_p, kp, kw, S0=8.0, policy="gate", thr=1.0, scalar=None):
    """hx_p4's exp model with two stocks; same constants (T, DELTA, LAM, DELTA_L, KAPPA, P0, k = 0.25).
    scalar = (rho, fade): one stock with the repo's properties, for reference."""
    k = 0.25
    Sp, Sw, L, V = S0 * share_p, S0 * (1 - share_p), 1.0, 0.0
    if scalar is not None:
        kp = dict(cg=1, cp=1, rho=scalar[0], psi=0.0, fade=scalar[1]); kw = kp
    for t in range(P4.T):
        S = Sp + Sw
        g = np.exp(-k * (kp["cg"] * Sp + kw["cg"] * Sw))
        p = P4.P0 * np.exp(-k * (kp["cp"] * Sp + kw["cp"] * Sw))
        r = {"gate": float(S > thr), "expandFst": float(t >= P4.T // 2), "fixed50": 0.5,
             "never": 0.0}[policy]
        V += P4.DELTA ** t * (g * L - P4.LAM * S)
        Sp = Sp * (1 - kp["rho"] * r) - kp["psi"] * Sp * (1 - r)
        Sw = Sw * (1 - kw["rho"] * r) - kw["psi"] * Sw * (1 - r)
        Sp, Sw = max(0.0, Sp * (1 - kp["fade"])), max(0.0, Sw * (1 - kw["fade"]))
        L = (1 - P4.KAPPA) * L + P4.DELTA_L * p * (1 - r)
    return V


THRS = [0.25, 0.5, 1, 2, 3, 4, 6, 99]


def b1(share, kp, kw, scalar=None):
    gate = max((p4_two(share, kp, kw, policy="gate", thr=t, scalar=scalar), t) for t in THRS)
    exf = p4_two(share, kp, kw, policy="expandFst", scalar=scalar)
    f50 = p4_two(share, kp, kw, policy="fixed50", scalar=scalar)
    return dict(gate=gate[0], thr=gate[1], exf=exf, f50=f50,
                F3a=gate[0] > exf, F3b=gate[1] < 8, F3c=gate[0] > f50)


def rt_two(share_p, kp, kw, s_numb, thr, mu=0.15, reb=0.3, clean_ok=True, numb_ok=True, scalar=None):
    """hx_relief_types2.sim with two stocks (same constants; g and p are exp(-0.3 x weighted S))."""
    if scalar is not None:
        kp = dict(cg=1, cp=1, rho=RT.RHO_C, psi=0.0, fade=scalar); kw = kp
    Sp, Sw, L, c, V, pend, numbs = 8.0 * share_p, 8.0 * (1 - share_p), 1.0, 1.0, 0.0, 0.0, 0
    for t in range(RT.T):
        S = Sp + Sw
        if pend:
            Sp, Sw = Sp + pend * (Sp / S if S > 0 else share_p), Sw + pend * (Sw / S if S > 0 else 1 - share_p)
            pend = 0.0
        S = Sp + Sw
        g = np.exp(-0.3 * (kp["cg"] * Sp + kw["cg"] * Sw)); p = np.exp(-0.3 * (kp["cp"] * Sp + kw["cp"] * Sw))
        V += RT.DELTA ** t * (g * c * L - RT.LAM * S)
        if numb_ok and S > s_numb:
            Sp -= RT.RHO_N * Sp; Sw -= RT.RHO_N * Sw; c *= 1 - mu; pend = reb; numbs += 1
        elif clean_ok and S > thr:
            Sp -= kp["rho"] * Sp; Sw -= kw["rho"] * Sw
        else:
            L += RT.DLT * p * c
            Sp -= kp["psi"] * Sp; Sw -= kw["psi"] * Sw
        Sp *= 1 - kp["fade"]; Sw *= 1 - kw["fade"]
        c += RT.PSI * (1 - c)
    return V, numbs


def b2(share, kp, kw, scalar=None):
    habit = rt_two(share, kp, kw, 0.5, 99, clean_ok=False, scalar=scalar)[0]
    nothing = rt_two(share, kp, kw, 99, 99, scalar=scalar)[0]
    best = max((rt_two(share, kp, kw, sn, th, scalar=scalar), sn, th) for sn in RT.GRID for th in RT.GRID[:-1]
               if sn >= th)
    return dict(habit=habit, nothing=nothing, best=best[0][0], nb=best[0][1],
                F4a=habit < nothing, F4b=best[0][1] <= 2)


def p_acq_typed(kind, s, gap, K=2, l0=-1.0, p0=0.6, c0=0.8, N=100):
    """hx_acquired_taste.p_acquire with typed distress (see docstring)."""
    if kind == "scalar":
        return AT.p_acquire(K, l0, gap, s)[0]
    if kind == "physical":
        v = l0 + (AT.stream(K, 0.0, gap, N) * (1 - 0.5 * s))
        k = int((v <= 0).sum())
        return p0 * (1 - 0.5 * s) * (c0 * (1 - 0.5 * s)) ** k
    v = AT.stream(K, l0, gap, N, gain=1 - 0.5 * s)
    k = int((v <= 0).sum())
    return p0 * (1 - s) * (c0 * (1 - s)) ** k


def part_b():
    print("\nPart B. Two kinds of suffering. B1 = finding 3 (hx_p4 exp model, S0 = 8); B2 = finding 4")
    print("(hx_relief_types2, S0 = 8, mu 0.15, rebound 0.3). Values are discounted totals.")
    print(f"  {'composition':<36} | B1 best gate (thr) expandFst fixed50 | F3a F3b F3c | B2 habit nothing best(#numb) | F4a F4b")
    rows = {}
    refs = {"scalar, repo (P4: no fade; RT: d=0.1)": ((0.3, 0.0), 0.10),
            "scalar, RT d=0.03": ((0.3, 0.0), 0.03)}
    for name, (sc1, sc2) in refs.items():
        a = b1(1.0, PHYS, WORRY, scalar=sc1); b = b2(1.0, PHYS, WORRY, scalar=sc2)
        rows[name] = (a, b)
    for name, (share, kp, kw) in SPLITS.items():
        rows[name] = (b1(share, kp, kw), b2(share, kp, kw))
    checks = {}
    for name, (a, b) in rows.items():
        checks[name] = {k: a[k] for k in ("F3a", "F3b", "F3c")} | {k: b[k] for k in ("F4a", "F4b")}
        print(f"  {name:<36} | {a['gate']:7.1f} ({a['thr']:>4}) {a['exf']:8.1f} {a['f50']:7.1f} | "
              f"{yn(a['F3a'])} {yn(a['F3b'])} {yn(a['F3c'])} | {b['habit']:7.1f} {b['nothing']:7.1f} "
              f"{b['best']:6.1f}({b['nb']:>2}) | {yn(b['F4a'])} {yn(b['F4b'])}")
    print("\n  B3 = finding 6: P(acquire) for K = 2, l0 = -1, by distress s, spaced (gap 3) vs massed (gap 0)")
    for kind in ["scalar", "physical", "worry"]:
        cells = [f"s={s:.2f}: {p_acq_typed(kind, s, 3):.3f}/{p_acq_typed(kind, s, 0):.3f}" for s in (0.0, 0.25, 0.5)]
        f6a = p_acq_typed(kind, 0.5, 3) < p_acq_typed(kind, 0.0, 3)
        f6b = p_acq_typed(kind, 0.25, 3) > p_acq_typed(kind, 0.25, 0)
        checks.setdefault(kind + " (B3)", {}).update(F6a=f6a, F6b=f6b)
        print(f"  {kind:<9} " + "   ".join(cells) + f"   F6a {yn(f6a)} F6b {yn(f6b)}")
    return checks


def part_b_sweep(draws=40):
    """Redraw every typed property within 3x (log-uniform; rates capped at 0.95), 40 worlds."""
    rng = np.random.default_rng(3)
    res = {k: {c: [] for c in ("F3a", "F3b", "F3c", "F4a", "F4b")} for k in ("physical", "worry", "half and half")}
    thr = {k: [] for k in res}

    def redraw(d):
        out = {}
        for k, v in d.items():
            x = v * np.exp(rng.uniform(-np.log(3), np.log(3)))
            out[k] = min(x, 0.95) if k in ("rho", "psi", "fade") else x
        return out
    for _ in range(draws):
        kp, kw = redraw(PHYS), redraw(WORRY)
        for name, share in (("physical", 1.0), ("worry", 0.0), ("half and half", 0.5)):
            a, b = b1(share, kp, kw), b2(share, kp, kw)
            for c in ("F3a", "F3b", "F3c"):
                res[name][c].append(a[c])
            for c in ("F4a", "F4b"):
                res[name][c].append(b[c])
            thr[name].append(a["thr"])
    print(f"\n  Robustness: {draws} worlds with every typed property redrawn within 3x; share of worlds where each holds")
    for name in res:
        print(f"  {name:<15} " + "  ".join(f"{c} {np.mean(v):4.0%}" for c, v in res[name].items())
              + f"   median best relief threshold {np.median(thr[name]):.2g}")


if __name__ == "__main__":
    ca = part_a()
    cb = part_b()
    part_b_sweep()
    print("\nSummary: share of conditions in which each claim held")
    for lab, chk, keys in [("attention slots", ca, ["F2a", "F2b", "F2c", "F9a", "F9b", "F9c"]),
                           ("kinds of suffering", {k: v for k, v in cb.items() if "B3" not in k},
                            ["F3a", "F3b", "F3c", "F4a", "F4b"]),
                           ("kinds of suffering (B3)", {k: v for k, v in cb.items() if "B3" in k}, ["F6a", "F6b"])]:
        for k in keys:
            held = [n for n, c in chk.items() if c.get(k)]
            failed = [n for n, c in chk.items() if not c.get(k)]
            print(f"  {lab:<24} {k}: {len(held)}/{len(chk)}" + (f"   fails under: {', '.join(failed)}" if failed else ""))
