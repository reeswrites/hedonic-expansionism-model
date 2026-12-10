"""Anticipation and remembered value: do savoring, dread and peak-end memory change the advice?

prior-art/stimulation_challenge.md (section 7 and layer item 8) specifies two mechanisms: anticipatory
utility before scheduled pleasures (Loewenstein 1987: savoring and dread over the wait) and
remembered value of an episode about mean(peak, end), with duration nearly ignored (Kahneman et al.
1993; meta-analysis Alaybek et al. 2022). Before this script the repo had only stand-ins:
hx_combined credits ANT * max(cached value, 0) in the same period as each planned use (no lead
time, no dread); hx_lifespan adds a year-ahead anticipation term and scores whole lives and years by
peak-end, but nothing chose by remembered peak-end value. This script adds both as modules and asks
whether any finding's advice moves.

Modules.
  savoring/dread (hx_combined opt-in `savor` = L, `dread` = weight; and `anticipate()` below for the
      foragers): a use known k slots ahead is anticipated in each of the min(k, L) slots before it at
      ANT * remembered value per slot. A remembered value below zero is dread (weighted by `dread`).
      Felt only: anticipation never changes a choice. Spontaneous uses (chosen on the spot) are not
      anticipated.
  remembered value (hx_memory value modes 'peakend' and 'epmean'): sources not in use are valued at
      the remembered value of their last episode (a run of consecutive uses): (peak + end) / 2, or
      the episode's mean for comparison; 'stale' (end only) and 'true' are hx_memory's. The source in
      use is felt directly. Memory modes change choices.

Tests.
  C   combined model (hx_combined): the expansionist and default lives, the value of the expansionist
      life's skill/sensitizing plan (does scheduling pay once its anticipation is counted?), spaced vs
      massed exposure to the acquired taste (finding 6), with the existing ANT credit, none, and
      savoring with lead caps L = 1, 3, 8, and with dread weighted 2x (as a loss).
  F1  finding 13 (committed returns vs the leave rule; hx_memory's perfect forager = hx_foraging):
      anticipation credited to the scheduled returns (lead = slots since the source's last use), with
      the remembered value at that last use; whole-run, trial-window (first 300 slots) and late edge.
      Also "everything planned": every use anticipated with lead L, an upper bound on what planning
      ahead could add to either rule.
  F2  finding 17 (remember what you're learning to like; hx_memory): memory modes true / stale /
      epmean / peakend for the leave rule (A) and committed returns (B), perfect and poor memory with
      and without a to-try list; LIKED, late pleasure, share of late uses on candidates, episode length.
  F3  robustness: hx_memory's and hx_combined's invented parameters redrawn within 3x, 20 worlds x 4
      seeds.
New parameters [assumed]: the lead caps L, the dread weight, TRIAL (the trial window). ANT = 0.1 is
hx_combined's.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hx_combined as H  # noqa: E402
import hx_memory as MEM  # noqa: E402
import hx_stats as ST  # noqa: E402

ANT = H.P["ANT"]
TRIAL = 300
SEEDS = 20


def anticipate(r, L, dread=1.0, mode="sched"):
    """Anticipation credit per slot from a hx_memory full trace. mode 'sched': only scheduled returns
    (picked because due) are anticipated, over min(slots since last use, L) slots; 'all': every use
    after sampling is anticipated over L slots (planned L slots ahead). The anticipated value is the
    felt value of the source's previous use (what memory holds when the use is planned)."""
    tr, tv, due, n = r["trace_i"], r["trace_v"], r["trace_due"], r["n"]
    Hn = len(tr)
    add = np.zeros(Hn)
    lastt = np.full(n, -1)
    lastv = np.zeros(n)
    for t in range(Hn):
        i = tr[t]
        if t >= n and lastt[i] >= 0 and (mode == "all" or due[t]):
            lead = min(L, t - lastt[i]) if mode == "sched" else L
            av = ANT * lastv[i] * (dread if lastv[i] < 0 else 1.0)
            lo = max(0, t - lead)
            add[lo:t] += av
        lastt[i], lastv[i] = t, tv[t]
    return add


def edge(pol_a, pol_b, L, dread=1.0, mode="sched", F=None, seeds=SEEDS):
    """B - A pleasure edge (whole run, trial window, late third) without and with anticipation."""
    out = []
    for sd in range(seeds):
        ra, rb = (MEM.run(p, "perfect", F=F, seed=sd, full=True) for p in (pol_a, pol_b))
        row = []
        for r in (ra, rb):
            v0 = r["vals"]
            v1 = v0 + anticipate(r, L, dread, mode) if L else v0
            Hn = len(v0)
            row.append([v0.mean(), v0[:TRIAL].mean(), v0[Hn - Hn // 3:].mean(),
                        v1.mean(), v1[:TRIAL].mean(), v1[Hn - Hn // 3:].mean()])
        out.append(np.array(row[1]) - np.array(row[0]))
    return np.mean(out, 0)


def ep_len(r):
    tr = r["trace_i"]
    return np.diff(np.flatnonzero(np.r_[True, tr[1:] != tr[:-1], True])).mean()


def mem_row(pol, fo, value, F=None, seeds=SEEDS):
    rs = [MEM.run(pol, fo, F=F, seed=sd, value=value, full=True) for sd in range(seeds)]
    c = rs[0]["cand"]
    return dict(liked=np.mean([r["liked"] for r in rs]), late=np.mean([r["late"] for r in rs]),
                cand=np.mean([r["use3"][c].sum() / r["use3"].sum() for r in rs]),
                ep=np.mean([ep_len(r) for r in rs]), feed=np.mean([r["feed"] for r in rs]))


def comb(cfg, seeds=10, **kw):
    return H.M(dict(cfg, **kw), seeds)


ANT_MODES = [("existing ANT (same period, no dread)", {}), ("no anticipation (ANT credit off)", "zero"),
             ("savor L=1", dict(savor=1)), ("savor L=3", dict(savor=3)), ("savor L=8", dict(savor=8)),
             ("savor L=3, dread x2", dict(savor=3, dread=2.0))]


def with_mode(cfg, mode):
    return dict(cfg, **mode) if isinstance(mode, dict) else cfg


def comb_mode(cfg, mode, seeds=10):
    if mode == "zero":
        old = H.P["ANT"]; H.P["ANT"] = 0.0
        try:
            return H.M(cfg, seeds)
        finally:
            H.P["ANT"] = old
    return H.M(with_mode(cfg, mode), seeds)


NOPLAN = dict(sched={"acquired": 3, "practice": 3})          # hx_combined ABLATE "no skill/sensitizing plan"
MASSED = dict(sched={"skill": 3, "sensitizing": 4, "acquired": 1, "practice": 3}, burst=3)

if __name__ == "__main__":
    print(__doc__.split("\n")[0])
    print(f"ANT={ANT} (hx_combined), TRIAL={TRIAL}, {SEEDS} seeds for forager cells, 10 for the combined model")

    print("\nC. Combined model (mean V per period, 10 seeds). plan value = expansionist minus the same life")
    print("   without its skill/sensitizing schedule; spaced - massed = expansionist minus its massed-")
    print("   acquired-taste variant; c6 = acquired taste alone, spaced every 3 minus massed 3 per period.")
    C6S = dict(H.LIKE, acq=True, skill=False, sched={"acquired": 3})
    C6M = dict(H.LIKE, acq=True, skill=False, sched={"acquired": 1}, burst=3)
    for name, mode in ANT_MODES:
        x, d = comb_mode(H.EXPANSIONIST, mode), comb_mode(H.DEFAULT, mode)
        npl = comb_mode(dict(H.EXPANSIONIST, **NOPLAN), mode)
        ms = comb_mode(dict(H.EXPANSIONIST, **MASSED), mode)
        s6 = comb_mode(C6S, mode, 20) - comb_mode(C6M, mode, 20)
        print(f"   {name:38s} expansionist {x:.3f} default {d:+.3f} gap {x - d:+.3f} | plan value {x - npl:+.3f} | "
              f"spaced - massed {x - ms:+.3f} | c6 spaced - massed {s6:+.3f}")

    print("\nF1. Finding 13: committed returns (B) minus the leave rule (A), perfect memory (= hx_foraging).")
    print("   Columns: edge without anticipation (whole / first 300 slots / late third) -> with it.")
    for hab, F in (("default", None), ("feed", 1.0)):
        print(f"  {hab}")
        for name, L, dr, mode in [("scheduled returns, L=4", 4, 1.0, "sched"), ("scheduled returns, L=8", 8, 1.0, "sched"),
                                  ("scheduled returns, L=8, dread x2", 8, 2.0, "sched"),
                                  ("everything planned, L=4", 4, 1.0, "all")]:
            e = edge("A", "B", L, dr, mode, F=F)
            print(f"   {name:34s} {e[0]:+.3f} / {e[1]:+.3f} / {e[2]:+.3f}  ->  {e[3]:+.3f} / {e[4]:+.3f} / {e[5]:+.3f}")

    print("\nF2. Finding 17 and remembered value: memory modes for valuing sources not in use.")
    print("   true = recovery credited (hx_foraging's oracle); stale = last felt value; epmean = mean of the")
    print("   last episode; peakend = (peak + end) / 2 of the last episode.")
    for hab, F in (("default", None), ("feed", 1.0)):
        print(f"  {hab}")
        for fo in ("perfect", "poor", "poor+log", "poor+log+try"):
            for pol in "AB":
                cells = []
                for value in ("true", "stale", "epmean", "peakend"):
                    r = mem_row(pol, fo, value, F=F)
                    cells.append(f"{value} LIKED {r['liked']:.2f} late {r['late']:+.3f} cand {r['cand']:3.0%} ep {r['ep']:5.1f}")
                print(f"   {fo:13s} {pol}: " + " | ".join(cells))
    print("   To-try list's LIKED gain over a liked-only log (rule B), by memory mode:")
    for value in ("true", "stale", "epmean", "peakend"):
        a = mem_row("B", "poor+log", value)["liked"]
        b = mem_row("B", "poor+log+try", value)["liked"]
        print(f"   {value:8s} {b - a:+.2f}")

    print("\nF3. Robustness: invented parameters redrawn log-uniformly within 3x (hx_stats.sweep), 20 worlds,")
    print("   4 seeds each. Forager tests redraw hx_memory's keys (" + ", ".join(MEM.FKEYS + MEM.NEW_KEYS) + ");")
    print("   combined tests redraw " + ", ".join(["ANT", "REC", "K_REF", "ETA", "WDECAY", "INFLOW", "ACQ_SIG", "LP"]) + ".")
    NS = 4

    def f_edge_change(L, dr, mode):
        return lambda: (lambda e: e[3] - e[0])(edge("A", "B", L, dr, mode, seeds=NS))

    def f_mem(pol, fo, va, vb, key):
        return lambda: np.mean([MEM.run(pol, fo, seed=sd, value=vb)[key] - MEM.run(pol, fo, seed=sd, value=va)[key]
                                for sd in range(NS)])

    def f_try_gain(value):
        return lambda: np.mean([MEM.run("B", "poor+log+try", seed=sd, value=value)["liked"]
                                - MEM.run("B", "poor+log", seed=sd, value=value)["liked"] for sd in range(NS)])

    ftests = [
        ("anticipating scheduled returns raises B's whole-run edge (L=8)", f_edge_change(8, 1.0, "sched")),
        ("...with dread x2", f_edge_change(8, 2.0, "sched")),
        ("peak-end beats episode-mean memory on late pleasure (B, perfect)", f_mem("B", "perfect", "epmean", "peakend", "late")),
        ("peak-end beats episode-mean memory on LIKED (B, perfect)", f_mem("B", "perfect", "epmean", "peakend", "liked")),
        ("peak-end beats end-only (stale) memory on late pleasure (B, perfect)", f_mem("B", "perfect", "stale", "peakend", "late")),
        ("true value beats peak-end memory on late pleasure (B, perfect)", f_mem("B", "perfect", "peakend", "true", "late")),
        ("to-try list raises LIKED under peak-end memory (B, poor)", f_try_gain("peakend")),
        ("to-try list raises LIKED under true value (B, poor)", f_try_gain("true")),
    ]
    for k, (name, f) in enumerate(ftests):
        r = ST.sweep(MEM.P, f, MEM.FKEYS + MEM.NEW_KEYS, draws=20, seed=k)
        v = r["vals"]
        print(f"   {name:72s} median {r['median']:+.3f}, middle half {r['q1']:+.3f} to {r['q3']:+.3f}, "
              f"holds (>0) in {100 * r['pos']:.0f}% of {r['n']} worlds, ties {100 * np.mean(v == 0):.0f}%")

    CKEYS = ["ANT", "REC", "K_REF", "ETA", "WDECAY", "INFLOW", "ACQ_SIG", "LP"]

    def f_plan(mode):
        return lambda: comb_mode(H.EXPANSIONIST, mode, NS) - comb_mode(dict(H.EXPANSIONIST, **NOPLAN), mode, NS)

    ctests = [
        ("plan value rises with savoring L=3 vs existing ANT", lambda: f_plan(dict(savor=3))() - f_plan({})()),
        ("plan value positive with savoring L=8", f_plan(dict(savor=8))),
        ("plan value positive with existing ANT", f_plan({})),
        ("c6 spaced - massed falls with savoring L=3, dread x2 (vs existing ANT)",
         lambda: (comb_mode(C6S, {}, NS) - comb_mode(C6M, {}, NS))
         - (comb_mode(C6S, dict(savor=3, dread=2.0), NS) - comb_mode(C6M, dict(savor=3, dread=2.0), NS))),
        ("expansionist - default gap rises with savoring L=3 vs existing ANT",
         lambda: (comb_mode(H.EXPANSIONIST, dict(savor=3), NS) - comb_mode(H.DEFAULT, dict(savor=3), NS))
         - (comb_mode(H.EXPANSIONIST, {}, NS) - comb_mode(H.DEFAULT, {}, NS))),
    ]
    for k, (name, f) in enumerate(ctests):
        r = ST.sweep(H.P, f, CKEYS, draws=20, seed=100 + k)
        v = r["vals"]
        print(f"   {name:72s} median {r['median']:+.3f}, middle half {r['q1']:+.3f} to {r['q3']:+.3f}, "
              f"holds (>0) in {100 * r['pos']:.0f}% of {r['n']} worlds, ties {100 * np.mean(v == 0):.0f}%")
