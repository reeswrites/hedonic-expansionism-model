"""Numerical sanity check for proofs/F1_leave_rule.md.

Imports the repo's model/ read-only. Re-implements hx_foraging.run() with logging (no change to the
logic), asserts that the replica reproduces run() exactly, then checks on every run:
  T1  ceiling:   a candidate's choice score never exceeds c(S) = l0 + A'(1 - exp(-(S+1)/sig)),
                 A' = A (1-a)(1-d), and while it rests it rises monotonically toward c(S);
  T1  choice:    whenever A's rule picks source i, score_i >= bar_i = min(E, max_{j!=i} score_j);
  C1  exclusion: if c(1) <= min_t bar_i(t) after the sampling round, the candidate is used once only
                 (policy A, no feed and with each feed version);
  C2  late use:  if bar_i(t) >= c(inf) = l0 + A' through the last quarter, no late use;
  T2  policy B:  after N tries a candidate is used again by the leave rule only if c(N) > bar at
                 some later slot; and the closed-form N_min matches a brute-force search.
Then prints the thresholds for the default parameters.

Run:  python3 hx_f1_check.py   (from model/ or anywhere; needs numpy, scipy)
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hx_acquired_taste as AT  # noqa: E402
import hx_foraging as HF  # noqa: E402

P = HF.P
FAM, CAND = HF.FAM, HF.CAND


# ---------------------------------------------------------------- closed forms (the proof's)
def ceil_S(l0, A, sig, a, d, S):
    """c(S): sup of the leave rule's score for a source with capital S that rests unused."""
    return l0 + A * (1 - a) * (1 - d) * (1 - math.exp(-(S + 1) / sig))


def ceil_inf(l0, A, a, d):
    return l0 + A * (1 - a) * (1 - d)


def n_min_code(l0, A, sig, a, d, E):
    """Smallest N >= 1 with c(N) > E (score ceiling after N tries beats E); inf if none."""
    Ap = A * (1 - a) * (1 - d)
    if E - l0 >= Ap:
        return math.inf
    if E - l0 < 0:
        return 1
    x = sig * math.log(Ap / (Ap - (E - l0)))
    return max(1, math.floor(x))


def n_min_nosat(l0, A, sig, E):
    """Smallest integer capital S with learned liking l0 + A(1-exp(-S/sig)) > E (no satiation):
    floor(n_be) + 1 with n_be = hx_acquired_taste.n_breakeven-style sig*ln(A/(A-(E-l0)))."""
    if E - l0 >= A:
        return math.inf
    if E - l0 < 0:
        return 0
    return math.floor(sig * math.log(A / (A - (E - l0)))) + 1


# ---------------------------------------------------------------- logged replica of HF.run
def run_log(policy, F=None, s=0.0, seed=0, fm=None):
    fm = fm or HF.FEED_MODE
    K, l0, S = HF.habitat(seed)
    S = S.copy()
    n = len(K)
    par = np.array([AT.params(k) for k in K])
    A, sig, a, d = par.T
    A = A * (1 - P["SG"] * s)
    feed = F is not None
    if feed:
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
    fv, fw = (F if feed else 0.0), 0.0

    def predict():
        Sn = S + 1
        return l0 + A * (1 - np.exp(-Sn / sig)) * h * (1 - a) * m * (1 - d)

    log = dict(i=np.empty(H, int), forced=np.zeros(H, bool), E=np.full(H, np.nan),
               score=np.full((H, n), np.nan), S=np.empty((H, n)), trial_close=np.full(n, -1))
    cur, E = -1, None
    order = list(range(n))
    for t in range(H):
        log["S"][t] = S
        if t < len(order):
            i = order[t]
            log["forced"][t] = True
        else:
            pred = predict()
            if wanted and rng.random() < P["PI"]:
                pred[-1] = P["SAL"] * (fv + fw)
            log["E"][t], log["score"][t] = E, pred
            due = np.where(trial_open & (t - last >= gap))[0]
            if len(due):
                i = due[np.argmin(last[due])]
                log["forced"][t] = True
            else:
                ok = ~banned
                if ok[cur] and pred[cur] >= E:
                    i = cur
                else:
                    good = ok & (pred >= E)
                    pool = good if good.any() else ok
                    i = int(np.argmax(np.where(pool, pred, -np.inf)))
        log["i"][t] = i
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
                log["trial_close"][i] = t
        if t >= 0.75 * H:
            late_use[i] += 1
        cur = i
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
    return out, log, dict(l0=l0, A=A, sig=sig, a=a, d=d, n=n, S=S, late_use=late_use, fresh=fresh, cand=cand,
                          banned=banned)


def bar_excl(log, i, n0):
    """bar_i(t) = min(E_t, max_{j != i} score_j(t)) for t >= n0 (after the sampling round)."""
    sc = log["score"][n0:].copy()
    sc[:, i] = -np.inf
    return np.minimum(log["E"][n0:], sc.max(1))


# ---------------------------------------------------------------- checks
def main():
    SEEDS = HF.SEEDS
    H = int(P["H"])
    configs = [("A", None, "wanted", 0.0)] + [("A", F, fm, 0.0) for fm in ("pure", "adapted", "wanted")
                                               for F in (0.6, 1.0, 2.4)] + \
              [("A", None, "wanted", s) for s in (0.25, 0.5, 0.75)] + \
              [("B", None, "wanted", 0.0), ("B", 1.0, "wanted", 0.0), ("B", None, "wanted", 0.5)]
    habitats = [("default", 0.3), ("poor", -0.3), ("rich", 0.6), ("FAM_L0=0", 0.0), ("very poor", -0.6)]
    old = P["FAM_L0"]
    tally = dict(replica=0, ceil=0, choice=0, c1_cond=0, c1_held=0, c1_viol=0, revisit=0, not_cond=0,
                 c2_cond=0, c2_viol=0, cands=0, b_post=0, b_post_viol=0, b_cands=0)
    acq_by_cond = {True: 0, False: 0}
    for hname, fl in habitats:
        P["FAM_L0"] = fl
        for pol, F, fm, s in configs:
            for sd in range(SEEDS):
                ref = HF.run(pol, F=F, s=s, seed=sd, fm=fm)
                out, log, st = run_log(pol, F=F, s=s, seed=sd, fm=fm)
                for k in ("acq", "pl", "late", "feed", "liked"):
                    assert ref[k] == out[k], (hname, pol, F, fm, s, sd, k, ref[k], out[k])
                tally["replica"] += 1
                n = st["n"]
                l0, A, sig, a, d = st["l0"], st["A"], st["sig"], st["a"], st["d"]
                # T1 ceiling, for every candidate and every logged slot
                for i in range(FAM, FAM + CAND):
                    c = np.array([ceil_S(l0[i], A[i], sig[i], a[i], d[i], Sx) for Sx in log["S"][n:, i]])
                    tally["ceil"] += int(np.all(log["score"][n:, i] <= c + 1e-12))
                    assert np.all(log["score"][n:, i] <= c + 1e-12)
                # T1 choice: every unforced pick satisfies score >= bar
                for t in range(n, H):
                    if log["forced"][t]:
                        continue
                    i = log["i"][t]
                    sc = log["score"][t].copy()
                    others = np.delete(sc, i)
                    bar = min(log["E"][t], others.max()) if len(others) else log["E"][t]
                    assert sc[i] >= bar - 1e-12, (t, i, sc[i], bar)
                tally["choice"] += 1
                if pol == "A":
                    for i in range(FAM, FAM + CAND):
                        tally["cands"] += 1
                        b = bar_excl(log, i, n)
                        c1 = ceil_S(l0[i], A[i], sig[i], a[i], d[i], 1)
                        uses = int(st["S"][i])
                        cond = c1 <= b.min()
                        if cond:
                            tally["c1_cond"] += 1
                            if uses == 1:
                                tally["c1_held"] += 1
                            else:
                                tally["c1_viol"] += 1
                        else:
                            tally["not_cond"] += 1
                            tally["revisit"] += int(uses > 1)
                        acq_i = bool(st["fresh"][i] > 0 and st["late_use"][i] > 0)
                        acq_by_cond[bool(cond)] += int(acq_i)
                        # C2: last quarter
                        q = int(math.ceil(0.75 * H)) - n
                        if b[q:].min() >= ceil_inf(l0[i], A[i], a[i], d[i]):
                            tally["c2_cond"] += 1
                            tally["c2_viol"] += int(st["late_use"][i] > 0)
                else:  # B: after trials close at capital N, a further pick needs c(N) > bar somewhere
                    for i in range(FAM, FAM + CAND):
                        tc = log["trial_close"][i]
                        if tc < 0:
                            continue
                        tally["b_cands"] += 1
                        N = int(round(P["N_TRY"]))
                        b = bar_excl(log, i, n)[tc + 1 - n:]
                        cN = ceil_S(l0[i], A[i], sig[i], a[i], d[i], N)
                        used_after = int(st["S"][i]) > N
                        tally["b_post"] += int(used_after)
                        if cN <= b.min() and used_after:
                            tally["b_post_viol"] += 1
    P["FAM_L0"] = old
    print("Replica reproduces hx_foraging.run exactly in", tally["replica"], "runs (5 habitats x 16 configs x 20 seeds)")
    print("T1 ceiling held for every candidate in every run; choice rule score >= bar held at every unforced slot")
    print(f"C1 (policy A): {tally['cands']} candidate-runs; exclusion condition c(1) <= min bar held in "
          f"{tally['c1_cond']}, and every one of these was used exactly once ({tally['c1_held']} held, "
          f"{tally['c1_viol']} violations)")
    print(f"   where the condition failed ({tally['not_cond']}): revisited {tally['revisit']}; "
          f"acquired (code's measure) when condition held: {acq_by_cond[True]}, when it failed: {acq_by_cond[False]}")
    print(f"C2 (policy A): last-quarter bar >= c(inf) in {tally['c2_cond']} candidate-runs, late use in "
          f"{tally['c2_viol']} of them")
    print(f"T2 (policy B): {tally['b_cands']} closed trials; used again by the leave rule in {tally['b_post']}; "
          f"used again although c(N) <= min bar: {tally['b_post_viol']}")

    # ---- brute-force check of the N_min closed forms
    bad = 0
    for K in np.linspace(0.5, 15, 30):
        A_, sg, a_, d_ = AT.params(K)
        for l0 in np.linspace(-1.5, 0.5, 21):
            for E in np.linspace(-0.5, 2.5, 31):
                nb = next((N for N in range(1, 5000) if ceil_S(l0, A_, sg, a_, d_, N) > E), math.inf)
                bad += nb != n_min_code(l0, A_, sg, a_, d_, E)
                ns = next((N for N in range(0, 5000) if l0 + A_ * (1 - math.exp(-N / sg)) > E), math.inf)
                bad += ns != n_min_nosat(l0, A_, sg, E)
    print("N_min closed forms vs brute force over a K x l0 x E grid: mismatches =", bad)

    # ---- thresholds at the default parameters
    print(f"\nThresholds (A1={AT.A1:.3f}, s1={AT.S1:.3f}, a0={AT.A0:.4f}, RHO={AT.RHO}, EPS={AT.EPS}, s=0)")
    print("  K     A_K    sig_K   a_K     A'_K   bonus c(1)-l0   c(inf)-l0")
    for K in [HF.P["CAND_K"] * math.exp(-0.7), 4.0, HF.P["CAND_K"], 8.0, HF.P["CAND_K"] * math.exp(0.7)]:
        A_, sg, a_, d_ = AT.params(K)
        Ap = A_ * (1 - a_) * (1 - d_)
        print(f"  {K:5.2f} {A_:6.3f} {sg:7.2f} {a_:7.4f} {Ap:6.3f}   {Ap * (1 - math.exp(-2 / sg)):6.3f}"
              f"          {Ap:6.3f}")
    A_, sg, a_, d_ = AT.params(P["CAND_K"])
    print(f"\n  Median candidate K={P['CAND_K']}: exclusion threshold E*(l0) = l0 + "
          f"{A_ * (1 - a_) * (1 - d_) * (1 - math.exp(-2 / sg)):.3f}")
    print("  l0 range of candidates:", -P["CAND_L0"] * 1.75, "to", -P["CAND_L0"] * 0.25)
    print("  Policy B minimum tries N_min (code rule c(N) > E; no-satiation fresh-liking rule in brackets):")
    print("   l0 \\ E   " + "  ".join(f"{E:>8.2f}" for E in [0.0, 0.25, 0.5, 0.75, 1.0, 1.25]))
    for l0 in [-0.15, -0.3, -0.6, -0.9, -1.05]:
        row = []
        for E in [0.0, 0.25, 0.5, 0.75, 1.0, 1.25]:
            nc, ns = n_min_code(l0, A_, sg, a_, d_, E), n_min_nosat(l0, A_, sg, E)
            row.append(f"{nc:>3}[{ns:>3}]".replace("inf", " oo"))
        print(f"   {l0:+.2f}   " + "  ".join(row))

    # observed E levels, default and poor habitat, policy A and B, no feed
    for hname, fl in [("default", 0.3), ("poor", -0.3)]:
        P["FAM_L0"] = fl
        for pol in "AB":
            Es = [run_log(pol, seed=sd)[1]["E"] for sd in range(SEEDS)]
            mins = [np.nanmin(e[e == e]) for e in Es]
            late = [np.nanmean(e[-H // 3:]) for e in Es]
            print(f"  {hname:8s} policy {pol}: habitat average E after sampling: min over run "
                  f"{np.mean(mins):+.3f} (mean over seeds), last-third mean {np.mean(late):+.3f}")
    P["FAM_L0"] = old

    # how tight the necessary conditions are (not part of the theorem: the sufficiency side)
    for hname, fl in [("default", 0.3), ("poor", -0.3)]:
        P["FAM_L0"] = fl
        nA = rA = nB = rB = 0
        for sd in range(SEEDS):
            _, log, st = run_log("A", seed=sd)
            for i in range(FAM, FAM + CAND):
                c1 = ceil_S(st["l0"][i], st["A"][i], st["sig"][i], st["a"][i], st["d"][i], 1)
                if c1 > bar_excl(log, i, st["n"]).min():
                    nA += 1
                    rA += int(st["S"][i] > 1)
            _, log, st = run_log("B", seed=sd)
            N = int(round(P["N_TRY"]))
            for i in range(FAM, FAM + CAND):
                tc = log["trial_close"][i]
                cN = ceil_S(st["l0"][i], st["A"][i], st["sig"][i], st["a"][i], st["d"][i], N)
                if cN > bar_excl(log, i, st["n"])[tc + 1 - st["n"]:].min():
                    nB += 1
                    rB += int(st["S"][i] > N)
        print(f"  {hname:8s}: A, c(1) > min bar in {nA} of {SEEDS * CAND} candidates, revisited {rA}; "
              f"B, c(N) > min bar after trials in {nB}, used again {rB}")
    P["FAM_L0"] = old

    # seed-by-seed table for the default habitat, policy A
    print("\n  Default habitat, policy A: candidate, c(1), min bar after sampling, uses")
    for sd in range(3):
        out, log, st = run_log("A", seed=sd)
        for i in range(FAM, FAM + CAND):
            c1 = ceil_S(st["l0"][i], st["A"][i], st["sig"][i], st["a"][i], st["d"][i], 1)
            print(f"   seed {sd} cand {i}: l0={st['l0'][i]:+.2f} c(1)={c1:+.3f} "
                  f"min bar={bar_excl(log, i, st['n']).min():+.3f} uses={int(st['S'][i])}")


if __name__ == "__main__":
    main()
