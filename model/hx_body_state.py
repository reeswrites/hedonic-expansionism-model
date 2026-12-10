"""Body state: sleep, hunger and time of day as a minimal physiological state (gap 1 of the fixed-sizes
and body-state review; README draft finding 29, assumptions.md "Body-state and fixed-size additions").

Why. Every other script treats a slot as a slot: the same hour of the same day of a rested, fed person.
Real liking moves with the body. Four findings bear on it (sources in prior-art/body_state.md):
  sleep loss lowers self-reported positive affect a lot (g = -0.94; three meta-analyses in one, Sleep 2021)
    and raises negative affect (g = 0.45); Palmer et al. 2024: positive affect down under every kind of
    sleep loss, anxiety up                                                                 [verified abstracts]
  but sleep loss AMPLIFIES reward-network reactivity and makes more pictures look pleasant (Gujar et al.
    2011)                                                                                    [verified abstract]
  one night without sleep impairs hippocampal encoding (Yoo et al. 2007); sleep after learning consolidates
    it (Diekelmann & Born 2010; Gais, Lucas & Born 2006: learning shortly before sleep is kept better)
                                                                       [verified / verified / partly verified]
  positive affect follows a circadian rhythm locked to core body temperature, not to the sleep-wake cycle
    (Murray et al. 2009: a 24-h sinusoid explained 13% of variance in daily life)          [verified abstract]
  alliesthesia: the pleasantness of a food depends on internal state (Cabanac 1971); hunger also goes with
    more anger and irritability and less pleasure in daily life (Swami et al. 2022)   [partly verified / verified]
Direction only. Every functional form and coefficient below is INVENTED.

State, hourly (h = hour of day; awake WAKE..BED-1; free hours FREE):
  sleepiness   z = Z_DAY * (h - WAKE)/16 + Z_DEBT * debt, clipped to [0, 1]
               debt' = DEBT_KEEP * debt + (8 - slept)/8 each morning; a bad night (prob P_BAD) is BAD_SLEEP h
  hunger       D += HUNGER per waking hour (lunch skipped with prob P_SKIP); meals at MEALS reset it and yield relief = hx_yield_reference
               .relief_yield(D) (reused: relief is measured against the deficit, so exempt from adaptation)
  circadian    C = cos(2 pi (h - PEAK)/24)
Modulators:
  capacity     non-food liking x (1 + K_CIRC C)(1 - K_SLEEP z)(1 - K_HUNGER D)      ["dull", default]
               sleep variant "amp" (Gujar): (1 + K_AMP z) in place of (1 - K_SLEEP z), for positives only
               food liking x (1 + K_CIRC C)(sleep term)(1 + K_ALLI D)                 [alliesthesia]
  distress     s = S_SLEEP z + S_HUNGER D (negative affect, irritability); dislikes felt x (1 + s)
  learning     encoded learning per try = (1 - K_ENC z)(1 - STRESS_LEARN s); it is fragile until sleep:
               x (1 - INTERF) per waking hour, then kept x (1 - K_CONS) on a bad night   [consolidation]
Sources:
  known        N_KNOWN renewing liked sources, liking 1, freshness h: x(1 - SAT) per use, recovers at
               hx_acquired_taste.RHO per free slot
  candidates   acquired tastes with hx_acquired_taste.params(K) (calibrated curve): felt liking
               cap * A_K (1 - exp(-S/sig_K)) h m + l0 (1 + s); half food, half not. S counts only
               consolidated learning plus what was encoded today. After an unpleasant try the person keeps
               trying with probability C0 (1 - s) (as hx_acquired_taste.p_acquire), else files it as a 'bad'.
Policies.
  A (scheduled tries, finding 6): every candidate gets a try every GAP days, N_TRY tries, at a fixed hour
    (7, 12, 17, 22 or a random free hour); "gated" postpones the day's try by a day after a bad night or when
    hungry (D > D_OK); "food-hungry" gates non-food tries the same way but tries new foods before a meal. After the
    tries, free choice by present liking.
  B (free choice, finding 5's anticipation): every free slot goes to the highest score; for a candidate the
    score adds the growth one more try would bring over a horizon LP (as hx_choice_mix / hx_combined `ant`).
    "aware" forecasts that growth with the current state (learning, distance to sleep); "blind" with its
    average. Which states do they try new things in, and does it pay?
Measures: LIKED = candidates used at least MINU times in the last third with mean felt liking above THR there;
  "learned" = rested liking l0 + G(S) above THR (state-free); pleasure = mean felt liking per free slot
  (meals' relief reported separately). Robustness: 20 worlds, invented parameters redrawn within 3x (hx_stats).
Runtime about 2 minutes on one core.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hx_acquired_taste as AT  # noqa: E402
import hx_stats as ST  # noqa: E402
import hx_yield_reference as YR  # noqa: E402

P = dict(DAYS=120, P_BAD=0.15, BAD_SLEEP=4.0, Z_DAY=0.3, Z_DEBT=0.6, DEBT_KEEP=0.5,
         K_CIRC=0.1, HUNGER=0.08, K_SLEEP=0.4, K_AMP=0.3, K_HUNGER=0.25, K_ALLI=0.5,
         S_SLEEP=0.35, S_HUNGER=0.25, K_ENC=0.4, INTERF=0.02, K_CONS=0.5, STRESS_LEARN=0.5,
         C0=0.8, SAT=0.5, P_SKIP=0.2, D_OK=0.45, GAP=4, N_TRY=12, LP=10.0)
WAKE, BED, PEAK = 7, 23, 17                    # PEAK: hour of the positive-affect peak [assumed, late afternoon]
FREE = (7, 12, 17, 18, 20, 21, 22)
MEALS = (8, 13, 19)
N_KNOWN = 4
CANDS = [(2, -0.5, "food"), (4, -1.0, "other"), (2, -0.5, "other"), (4, -1.0, "food")]   # K, l0, domain
THR, MINU = 0.3, 5
Z_DEP = 0.35                                   # "depleted": sleepiness above this, or hunger above D_OK
SWEEP_KEYS = ["P_BAD", "Z_DAY", "Z_DEBT", "K_CIRC", "HUNGER", "K_SLEEP", "K_HUNGER", "K_ALLI", "S_SLEEP",
              "S_HUNGER", "K_ENC", "INTERF", "K_CONS", "STRESS_LEARN", "P_SKIP"]


def body(h, debt, D, variant="dull"):
    """Modulators at hour h. Returns capacity for non-food and food, distress s, encoding rate."""
    z = min(1.0, P["Z_DAY"] * (h - WAKE) / 16 + P["Z_DEBT"] * debt)
    C = np.cos(2 * np.pi * (h - PEAK) / 24) if variant != "flat_circ" else 0.0
    circ = 1 + P["K_CIRC"] * C
    sleep = 1 + P["K_AMP"] * z if variant == "amp" else 1 - P["K_SLEEP"] * z
    s = min(0.95, P["S_SLEEP"] * z + P["S_HUNGER"] * D)
    enc = max(0.0, 1 - P["K_ENC"] * z) * (1 - P["STRESS_LEARN"] * s)
    return dict(z=z, D=D, cap=circ * sleep * (1 - P["K_HUNGER"] * D), capf=circ * sleep * (1 + P["K_ALLI"] * D),
                s=s, enc=enc)


def G(c, S):
    return c["A"] * (1 - np.exp(-S / c["sig"]))


def felt_cand(c, st):
    cap = st["capf"] if c["dom"] == "food" else st["cap"]
    return cap * G(c, c["S"] + c["pend"]) * c["h"] * c["m"] + c["l0"] * (1 + st["s"])


def keep_until_sleep(h, p_bad=None):
    """Expected share of today's encoding kept: interference until bed, then consolidation."""
    p_bad = P["P_BAD"] if p_bad is None else p_bad
    return (1 - P["INTERF"]) ** (BED - h) * (1 - P["K_CONS"] * p_bad)


def run(policy=("hour", 17, False), seed=0, variant="dull", mode="sched", aware=True, gate=False):
    """policy for mode "sched": (kind, hour, gate) with kind in {hour, random, food_hungry}.
    mode "free": anticipation chooser; aware = forecast growth with the current state; gate = never try a
    new thing after a bad night, nor a non-food one when hungry (the scheduled policies' gate)."""
    env, qrng, rng = (np.random.default_rng(seed + i * 10**6) for i in range(3))   # nights, quits, hours
    cands = []
    for i, (K, l0, dom) in enumerate(CANDS):
        A, sig, a, d = AT.params(K)
        cands.append(dict(A=A, sig=sig, a=a, d=d, l0=l0, dom=dom, S=0.0, pend=0.0, h=1.0, m=1.0,
                          n=0, quit=False, next=i, felt_late=[]))
    known = np.ones(N_KNOWN)
    debt, D = 0.0, 0.3
    days = P["DAYS"]
    late0 = days - days // 3
    plea, meal, n_free, n_dep, tries = 0.0, 0.0, 0, 0, []
    # average encoding for the blind forecaster: no debt, mid-day, mean hunger
    blind_enc = body(15, 0.0, 0.3, variant)["enc"]
    blind_keep = np.mean([keep_until_sleep(h) for h in FREE])
    for day in range(days):
        bad = env.random() < P["P_BAD"]
        skip = env.random() < P["P_SKIP"]                 # a busy day: lunch skipped
        slept = P["BAD_SLEEP"] if bad else 8.0
        for c in cands:                                   # the night: consolidate what was encoded
            c["S"] += c["pend"] * (1 - P["K_CONS"] * bad); c["pend"] = 0.0
        debt = P["DEBT_KEEP"] * debt + (8.0 - slept) / 8.0
        D = 0.3
        for h in range(WAKE, BED):
            if h in MEALS and not (h == MEALS[1] and skip):
                meal += YR.relief_yield(D); D = 0.0
            st = body(h, debt, D, variant)
            for c in cands:
                c["pend"] *= 1 - P["INTERF"]
            if h in FREE:
                n_free += 1
                n_dep += (st["z"] > Z_DEP) or (st["D"] > P["D_OK"])
                pick = None
                if mode == "sched":
                    kind, hour, gate = policy
                    due = [c for c in cands if not c["quit"] and c["n"] < P["N_TRY"] and c["next"] <= day]
                    for c in due:
                        if kind == "random" and "rh" not in c:
                            c["rh"] = FREE[rng.integers(len(FREE))]
                        hungry = st["D"] > P["D_OK"]
                        if kind == "food_hungry":
                            at = h in (12, 18) if c["dom"] == "food" else h == hour
                            blocked = bad or (hungry and c["dom"] != "food")
                        else:
                            at = h == (c["rh"] if kind == "random" else hour)
                            blocked = gate and (bad or hungry)
                        if at and blocked:
                            c["next"] = day + 1; c.pop("rh", None)
                        elif at and pick is None:
                            pick = c
                    if pick is None:                      # free choice: present liking
                        ready = [c for c in cands if not c["quit"] and c["n"] >= P["N_TRY"]]
                        opts = [(st["cap"] * known[j], ("k", j)) for j in range(N_KNOWN)]
                        opts += [(felt_cand(c, st), ("c", c)) for c in ready]
                        _, who = max(opts, key=lambda x: x[0])
                        pick = who[1] if who[0] == "c" else ("k", who[1])
                else:                                     # anticipation chooser
                    opts = [(st["cap"] * known[j], ("k", j)) for j in range(N_KNOWN)]
                    for c in cands:
                        if c["quit"] or (gate and (bad or (st["D"] > P["D_OK"] and c["dom"] != "food"))):
                            continue
                        enc = st["enc"] * keep_until_sleep(h) if aware else blind_enc * blind_keep
                        S0 = c["S"] + c["pend"]
                        grow = P["LP"] * c["A"] * (np.exp(-S0 / c["sig"]) - np.exp(-(S0 + enc) / c["sig"]))
                        opts.append((felt_cand(c, st) + grow, ("c", c)))
                    _, who = max(opts, key=lambda x: x[0])
                    pick = who[1] if who[0] == "c" else ("k", who[1])
                # use it
                if isinstance(pick, dict):
                    c = pick
                    c["pend"] += st["enc"]
                    v = felt_cand(c, st)
                    c["n"] += 1; c["h"] *= 1 - c["a"]; c["m"] *= 1 - c["d"]
                    tries.append((h, st["z"], st["D"], c["dom"], c["n"] <= P["N_TRY"]))
                    if day >= late0:
                        c["felt_late"].append(v)
                    if v <= 0 and c["n"] <= P["N_TRY"] + 20 and qrng.random() > P["C0"] * (1 - st["s"]):
                        c["quit"] = True
                    if mode == "sched" and c["n"] <= P["N_TRY"]:
                        c["next"] = day + P["GAP"]; c.pop("rh", None)
                    used_c = c
                else:
                    j = pick[1]
                    v = st["cap"] * known[j]
                    known[j] *= 1 - P["SAT"]
                    used_c = None
                plea += v
                rec = 1 - np.exp(-AT.RHO)
                for j in range(N_KNOWN):
                    if not (pick is not None and not isinstance(pick, dict) and pick[1] == j):
                        known[j] += rec * (1 - known[j])
                for c in cands:
                    if c is not used_c:
                        c["h"] = 1 - (1 - c["h"]) * np.exp(-AT.RHO)
                        c["m"] = 1 - (1 - c["m"]) * np.exp(-AT.EPS)
            D = min(1.0, D + P["HUNGER"])
    liked = sum(1 for c in cands if len(c["felt_late"]) >= MINU and np.mean(c["felt_late"]) > THR)
    learned = sum(1 for c in cands if not c["quit"] and c["l0"] + G(c, c["S"]) > THR)
    return dict(liked=liked, learned=learned, plea=plea / n_free, meal=meal / days, tries=tries,
                dep_slots=n_dep / n_free,
                quit=sum(c["quit"] for c in cands))


def avg(seeds=100, **kw):
    out = [run(seed=s, **kw) for s in range(seeds)]
    return {k: np.mean([o[k] for o in out]) for k in ("liked", "learned", "plea", "meal", "quit")}, out


SCHED = {"7:00": ("hour", 7, False), "12:00": ("hour", 12, False), "17:00": ("hour", 17, False),
         "22:00": ("hour", 22, False), "random hour": ("random", 0, False),
         "12:00 gated": ("hour", 12, True), "17:00 gated": ("hour", 17, True), "22:00 gated": ("hour", 22, True),
         "food before meals, rest 17:00 gated": ("food_hungry", 17, True)}


def state_of_tries(out, first_only=True):
    t = [x for o in out for x in o["tries"] if x[4] or not first_only]
    if not t:
        return "no tries"
    z = np.array([x[1] for x in t]); D = np.array([x[2] for x in t]); hrs = np.array([x[0] for x in t])
    food = np.array([x[3] == "food" for x in t])
    dep = (z > Z_DEP) | (D > P["D_OK"])
    fh = D[food].mean() if food.any() else np.nan
    oh = D[~food].mean() if (~food).any() else np.nan
    ds = np.mean([o["dep_slots"] for o in out])
    return (f"tries {len(t) / len(out):5.1f}/run, depleted {dep.mean():4.0%} (of all free slots {ds:4.0%}), mean hour {hrs.mean():4.1f}, "
            f"mean sleepiness {z.mean():.2f}, hunger at food tries {fh:.2f} vs other {oh:.2f}")


def effects(seeds=30):
    """Effects for the robustness sweep, computed in the current P."""
    def m(**kw):
        return avg(seeds=seeds, **kw)[0]
    base = m(policy=SCHED["17:00"]); gated = m(policy=SCHED["17:00 gated"])
    late = m(policy=SCHED["22:00"]); morn = m(policy=SCHED["7:00"])
    fh = m(policy=SCHED["food before meals, rest 17:00 gated"])
    aw = m(mode="free", aware=True); bl = m(mode="free", aware=False)
    ag = m(mode="free", aware=True, gate=True)
    return dict(free_gate_liked=ag["liked"] - aw["liked"], free_gate_plea=ag["plea"] - aw["plea"],gate_liked=gated["liked"] - base["liked"], gate_plea=gated["plea"] - base["plea"],
                late_vs_peak=late["liked"] - base["liked"], morn_vs_peak=morn["liked"] - base["liked"],
                foodhungry=fh["liked"] - gated["liked"], aware_liked=aw["liked"] - bl["liked"],
                aware_plea=aw["plea"] - bl["plea"])


if __name__ == "__main__":
    print("Body state: sleep, hunger and time of day (all forms and coefficients invented; directions from")
    print("prior-art/body_state.md). 4 candidate tastes (2 food, 2 not), 4 known favourites, 7 free hours a day,")
    print(f"{P['DAYS']} days, bad night with probability {P['P_BAD']}. 100 seeds (same nights across policies).\n")
    for variant, label in [("dull", "sleep loss dulls positive affect (default)"),
                           ("amp", "sleep loss amplifies positive reactivity (Gujar et al. 2011)"),
                           ("flat_circ", "no circadian rhythm")]:
        print(f"A. Scheduled tries (every {P['GAP']} days, {P['N_TRY']} tries) by hour and gating; {label}")
        print(f"   {'policy':<38} LIKED  learned  quit   pleasure/slot")
        for name, pol in SCHED.items():
            r, _ = avg(policy=pol, variant=variant)
            print(f"   {name:<38} {r['liked']:5.2f}  {r['learned']:5.2f}   {r['quit']:4.2f}   {r['plea']:6.3f}")
        print()
    print("A2. Which part of the body state moves the hour effect? (17:00 vs 22:00, LIKED; default variant)")
    for lab, kw in [("all on", {}), ("no consolidation (INTERF=0, K_CONS=0)", dict(INTERF=0.0, K_CONS=0.0)),
                    ("no sleepiness (Z_DAY=Z_DEBT=0)", dict(Z_DAY=0.0, Z_DEBT=0.0)),
                    ("no hunger effects (K_HUNGER=K_ALLI=S_HUNGER=0)", dict(K_HUNGER=0.0, K_ALLI=0.0, S_HUNGER=0.0)),
                    ("no bad nights (P_BAD=0)", dict(P_BAD=0.0))]:
        old = {k: P[k] for k in kw}; P.update(kw)
        a = avg(policy=SCHED["17:00"])[0]; b = avg(policy=SCHED["22:00"])[0]
        c = avg(policy=SCHED["17:00 gated"])[0]
        P.update(old)
        print(f"   {lab:<46} 17:00 {a['liked']:4.2f}  22:00 {b['liked']:4.2f}  17:00 gated {c['liked']:4.2f}")
    print("\nB. Free choice with anticipated growth: does a chooser that forecasts with its body state try new")
    print("   things at different times, and does it pay? (LIKED / learned / pleasure per slot)")
    for variant in ["dull", "amp"]:
        for aware, gate in [(True, False), (False, False), (True, True)]:
            r, out = avg(mode="free", aware=aware, variant=variant, gate=gate)
            lab = ("state-aware" if aware else "state-blind") + (", gated" if gate else "")
            print(f"   {variant:<5} {lab:<20} LIKED {r['liked']:4.2f}  "
                  f"learned {r['learned']:4.2f}  pleasure {r['plea']:.3f}")
            print(f"         {state_of_tries(out, first_only=False)}")
    _, out = avg(policy=SCHED["random hour"])
    print(f"\n   For reference, scheduled tries at a random hour: {state_of_tries(out)}")

    print("\nC. Robustness: 20 worlds, the invented body-state parameters redrawn within 3x (30 seeds each)")
    rng = np.random.default_rng(1)
    rows = []
    for _ in range(20):
        with ST.perturbed(P, rng, SWEEP_KEYS):
            rows.append(effects())
    for k, lab in [("gate_liked", "postponing tries after a bad night or when hungry: LIKED"),
                   ("gate_plea", "  ... pleasure per slot"),
                   ("late_vs_peak", "tries at 22:00 vs 17:00: LIKED"),
                   ("morn_vs_peak", "tries at 7:00 vs 17:00: LIKED"),
                   ("foodhungry", "new foods before meals (rest gated) vs all gated: LIKED"),
                   ("aware_liked", "state-aware vs state-blind anticipation: LIKED"),
                   ("aware_plea", "  ... pleasure per slot"),
                   ("free_gate_liked", "free choice: gated vs not (state-aware): LIKED"),
                   ("free_gate_plea", "  ... pleasure per slot")]:
        v = np.array([r[k] for r in rows])
        print(f"   {lab:<58} median {np.median(v):+.3f}  >0 in {np.mean(v > 0):4.0%}  <0 in {np.mean(v < 0):4.0%}")
