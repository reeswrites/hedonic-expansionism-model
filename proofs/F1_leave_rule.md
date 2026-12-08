# F1. The leave rule and acquired tastes: when a candidate is never revisited, and how many committed returns it takes

## Setup

Following `model/hx_foraging.py` (`run`), which reuses the acquired-taste mechanism of `model/hx_acquired_taste.py` unchanged. Time is counted in slots; in each slot the forager uses exactly one of $n$ sources.

**A source.** Source $i$ has complexity $K$, initial liking $\ell_0$, capital $S$ (number of uses so far), freshness $h \in (0,1]$ and novelty $m \in (0,1]$. From `AT.params`, with distress $s$ entering as in `run` (`A = A * (1 - SG*s)`):

$$
A_K = (1 - \mathrm{SG}\,s)\,\frac{A_1 K}{1+K}, \qquad \sigma_K = s_1(1+K), \qquad a_K = \frac{a_0}{1+K}, \qquad d_K = \frac{a_K}{5}.
$$

The calibrated values are $A_1 = 3.00$, $s_1 = 1.457$, $a_0 = 0.157$; $\mathrm{RHO} = \rho = 0.3$, $\mathrm{EPS} = \varepsilon = 0.005$.

**A use** (lines 152–155): $S \leftarrow S+1$, $h \leftarrow (1-a_K)h$, $m \leftarrow (1-d_K)m$, and the experienced value is

$$
v = \ell_0 + A_K\bigl(1 - e^{-S/\sigma_K}\bigr)\,h\,m \;-\; \mathrm{SW}\cdot\mathbf 1[\text{switch}],
$$

evaluated after the update. **Rest** (lines 171–174): every source not used in the slot gets $h \leftarrow 1-(1-h)e^{-\rho}$, $m \leftarrow 1-(1-m)e^{-\varepsilon}$.

**The leave rule's score** (`predict`, line 129) is the next use's value without the switch cost:

$$
\pi_i(t) = \ell_0 + A_K\bigl(1-e^{-(S+1)/\sigma_K}\bigr)\,h(1-a_K)\,m(1-d_K),
$$

with $S, h, m$ the values at the start of slot $t$. For the "wanted" feed, with probability PI the feed's score is replaced by $\mathrm{SAL}(f_v + f_w)$ (line 139). Below, $\pi_j(t)$ always means the score actually used for choice in slot $t$.

**Habitat average** $E_t$ (line 159): the running mean of the experienced values during the sampling round, then $E \leftarrow E + \mathrm{EMA}\,(v-E)$.

**Policy A** (lines 140–150). Slots $0,\dots,n-1$ use each source once in index order (sampling round). In each later slot $t$, with current source $c$: stay on $c$ if $\pi_c(t) \ge E_t$; otherwise take the highest-scoring source among those with $\pi_j(t) \ge E_t$; if there are none, take the highest-scoring source overall (ties go to the lowest index).

**Policy B.** As A, except that while candidate $i$'s trial is open and $t - \mathrm{last}_i \ge \mathrm{GAP}$, a due candidate is used regardless of score (the one used longest ago). Every use of a candidate counts as a try, including its sampling-round use, and the trial closes once it has $N = \mathrm{N\_TRY}$ uses (lines 160–166).

**Acquired** (lines 182–183): at the horizon $H$, fresh liking $\ell_0 + A_K(1-e^{-S/\sigma_K}) > 0$ *and* at least one use in the last quarter ($t \ge 0.75H$).

**Notation.**

$$
A'_K = A_K(1-a_K)(1-d_K), \qquad c_i(S) = \ell_0 + A'_K\bigl(1-e^{-(S+1)/\sigma_K}\bigr), \qquad c_i(\infty) = \ell_0 + A'_K,
$$

$$
\beta_K = c_i(1) - \ell_0 = A'_K\bigl(1 - e^{-2/\sigma_K}\bigr) \quad\text{(the rest-recovered bonus after one sample)}.
$$

For $t \ge n$ and a source $i$, the **bar** is

$$
b_i(t) = \min\Bigl(E_t,\; \max_{j \ne i} \pi_j(t)\Bigr).
$$

## Assumptions

- (F1) $\mathrm{SG}\,s < 1$, so $A_K \ge 0$ (the script uses $\mathrm{SG} = 0.5$, $s \le 0.75$). $a_K, d_K \in (0,1)$, $\rho, \varepsilon > 0$.
- (F2) $n \le 0.75H$, so the sampling round is not in the last quarter (script: $n \le 8$, $H = 3000$).
- (F3) Arithmetic is exact. (In floating point $h$ rounds to 1 after about 110 rest slots, but $m < 1$ for the whole horizon because $\varepsilon$ is small, so the strict inequalities below still hold in the script; the numerical check confirms them.)

Nothing is assumed about the other sources, the feed, the random draws or $E$: the results are pathwise, so they hold in every run, with or without the feed and its random urge.

## Statement

**Lemma 1 (choice and ceiling).**
(a) Under policy A, and under policy B in any slot where no trial is due, source $i$ is chosen in slot $t \ge n$ only if $\pi_i(t) \ge b_i(t)$.
(b) If $i$ was last used at slot $u$, leaving capital $S$, freshness $h_u$ and novelty $m_u$, then at slot $u+k$ ($k \ge 1$, $i$ unused in between)

$$
\pi_i(u+k) = \ell_0 + A_K\bigl(1-e^{-(S+1)/\sigma_K}\bigr)(1-a_K)(1-d_K)\,\bigl[1-(1-h_u)e^{-\rho(k-1)}\bigr]\bigl[1-(1-m_u)e^{-\varepsilon(k-1)}\bigr],
$$

which increases in $k$ and stays strictly below $c_i(S)$; it tends to $c_i(S)$ as $k \to \infty$. In particular $\pi_i(t) < c_i(S_i(t))$ in every slot after $i$'s first use.
(c) $c_i(S)$ is strictly increasing in $S$, with limit $c_i(\infty)$.

**Theorem 1 (the leave rule doesn't revisit).** Policy A, any feed version, any $s$ satisfying (F1). Let $i$ be a candidate.

1. *Exclusion.* If
$$
b_i(t) \;\ge\; c_i(1) = \ell_0 + A'_K\bigl(1-e^{-2/\sigma_K}\bigr) \qquad \text{for all } t \ge n,
$$
then $i$ is used exactly once (in the sampling round) and is not acquired. Since this is pathwise, in a run with random draws it fails to be acquired with probability 1 on the event that the condition holds.
2. *Threshold on the habitat average.* A second use requires some $t \ge n$ with $b_i(t) < c_i(1)$, that is, $E_t < c_i(1)$ or every other source scoring below $c_i(1)$. When some other source always scores at least $c_i(1)$ (in the script, a rested familiar source), the condition is on the average alone:
$$
\text{revisit possible only if } E_t < E_i^* := \ell_0 + \beta_K \text{ for some } t \ge n.
$$
So "initial liking below the average" ($\ell_0 < E$) is not enough for exclusion. A candidate is shut out exactly when the average stays at or above $\ell_0 + \beta_K$: the one sample's capital, at full rest, can't lift it to the average. The window $\ell_0 < E < \ell_0 + \beta_K$ is where rest-recovered freshness alone can carry it back. $E_i^*$ doesn't depend on $\rho$ or $\varepsilon$; they only set how fast the score approaches it (Lemma 1(b)). After the sample ($h_u = 1-a_K$, $m_u = 1-d_K$, $S = 1$), the gap after $k$ slots is
$$
0 < c_i(1) - \pi_i(u+k) \le \beta_K\bigl(a_K e^{-\rho(k-1)} + d_K e^{-\varepsilon(k-1)}\bigr).
$$
3. *Late use.* If $b_i(t) \ge c_i(\infty) = \ell_0 + A'_K$ for every $t \ge 0.75H$, then $i$ is not acquired, whatever its capital. A candidate is never used by the leave rule while the bar is at or above $\ell_0 + A'_K$.
4. *Monotonicity.* For a fixed path of bars, raising $b_i$ can only shrink the set of slots where $i$ may be chosen. A higher average shuts the leave rule down further, given the bar. That a richer habitat or a feed actually raises the bar is simulated, not proved.

**Theorem 2 (committed returns: how many tries).** Policy B, any feed version, (F1)–(F3).

1. When candidate $i$'s trial closes, $S_i = N$. Afterwards, $i$ is used again only if $b_i(t) < c_i(N)$ for some later $t$; and it is never used in a slot where $b_i(t) \ge c_i(N')$, where $N'$ is its capital at that time.
2. *Minimum $N$ against an average $E$ (the code's rule, with satiation of the next use).* $c_i(N) > E$ iff $N \ge N_{\min}(E)$, where
$$
N_{\min}(E) = \begin{cases} 1 & E < \ell_0 + A'_K(1-e^{-2/\sigma_K}) \text{ (in particular if } E < \ell_0), \\[2pt] \max\Bigl(1, \Bigl\lfloor \sigma_K \ln \dfrac{A'_K}{A'_K - (E - \ell_0)} \Bigr\rfloor\Bigr) & 0 \le E - \ell_0 < A'_K, \\[8pt] \infty & E - \ell_0 \ge A'_K. \end{cases}
$$
(The first line is included in the second; it is written out to show where policy A already works.)
3. *Minimum $N$ with no satiation (the mechanism's breakeven).* The learned liking $\ell_0 + A_K(1-e^{-N/\sigma_K})$ beats $E$ iff $N \ge N_0(E)$, where
$$
N_0(E) = \lfloor n_{\mathrm{be}} \rfloor + 1, \qquad n_{\mathrm{be}} = \sigma_K \ln\frac{A_K}{A_K - (E-\ell_0)} = \texttt{hx\_acquired\_taste.n\_breakeven}(K, \ell_0, o{=}E),
$$
for $0 \le E - \ell_0 < A_K$; $N_0 = 0$ if $E < \ell_0$ and $\infty$ if $E - \ell_0 \ge A_K$. The two differ by one unit of capital (the score looks one use ahead) and by the factor $(1-a_K)(1-d_K)$; in the $K = 6$ table below they differ by at most 2, in either direction.
4. *Sufficiency (conditional).* Suppose that after every trial has closed: $E_t \le \bar E < c_i(N)$; every other source scores at most $c_i(N) - \delta$ for some $\delta > 0$; and the forager leaves its current source (current score $< E_t$) infinitely often. Then $i$ is used again.
5. *Distress.* All of the above hold with $A_K$ replaced by $(1-\mathrm{SG}\,s)A_K$. So $\beta_K$ and $A'_K$ shrink by the factor $1-\mathrm{SG}\,s$, $N_{\min}$ rises, and once $E - \ell_0 \ge (1-\mathrm{SG}\,s)A'_K$ no number of tries is enough.

## Proof

**Lemma 1.** (a) Read off the decision (lines 144–150). If $i$ is the current source and is kept, $\pi_i \ge E_t \ge b_i(t)$. If $i$ is chosen from the pool of sources at or above average, $\pi_i \ge E_t \ge b_i(t)$. If the pool is empty, $i$ is the argmax over all sources, so $\pi_i \ge \max_{j\ne i}\pi_j \ge b_i(t)$. Under B, a slot with no due trial runs the same code.

(b) After the use at $u$ there is no recovery for $i$ in slot $u$ (line 172 excludes the used source). So at the start of slot $u+k$, $i$ has had $k-1$ rest steps. The rest map $x \mapsto 1-(1-x)e^{-\rho}$ gives $1 - h = (1-h_u)e^{-\rho(k-1)}$, and likewise for $m$ with $\varepsilon$. Substituting into `predict` gives the formula. Each bracket is increasing in $k$, below 1 (since $h_u \le 1-a_K < 1$ and $m_u \le 1-d_K < 1$ after any use) and tends to 1. The coefficient in front is $\ge 0$ by (F1), and $S$ is unchanged while $i$ rests. Hence $\pi_i$ rises strictly toward $c_i(S)$ without reaching it (when $A_K > 0$; when $A_K = 0$, $\pi_i \equiv \ell_0 = c_i(S)$ and the strict claim is replaced by equality, which only strengthens Theorem 1).

(c) $1 - e^{-(S+1)/\sigma_K}$ is increasing in $S$ with limit 1, and $A'_K \ge 0$. $\square$

**Theorem 1.** (1) The sampling round uses $i$ once, so $S_i = 1$ from then on unless $i$ is chosen again. Suppose it is chosen again, and let $t \ge n$ be the first such slot. Until $t$, $i$ rests with $S_i = 1$, so by Lemma 1(b) $\pi_i(t) < c_i(1) \le b_i(t)$, which contradicts Lemma 1(a). So $i$ is used only in the sampling round, which by (F2) lies before $0.75H$. Then $i$ has no late use and fails the acquisition test, whatever its fresh liking.

(2) This is the contrapositive of (1). If $\max_{j\ne i}\pi_j(t) \ge c_i(1)$ for all $t$, then $b_i(t) < c_i(1)$ forces $E_t < c_i(1)$. The gap bound: from (b) with $S = 1$, $h_u = 1-a_K$, $m_u = 1-d_K$, we have $c_i(1) - \pi_i = \beta_K(1 - H_kM_k)$ with $H_k = 1 - a_Ke^{-\rho(k-1)}$ and $M_k = 1 - d_Ke^{-\varepsilon(k-1)}$, and $1 - H_kM_k \le (1-H_k) + (1-M_k)$.

(3) In any slot $t \ge 0.75H$ we have $\pi_i(t) < c_i(S_i(t)) \le c_i(\infty) \le b_i(t)$ (by (b) and (c); for the current source, $\pi_i \le c_i(S_i)$ still holds since $h, m \le 1$), so by (a) $i$ is not chosen. Its last-quarter use count is 0.

(4) Immediate from (a): the admissible set $\{t : \pi_i(t) \ge b_i(t)\}$ shrinks as $b_i$ rises. $\square$

**Theorem 2.** (1) `tries` counts every use of a candidate (line 160), so the trial closes at exactly $N$ uses. After closing, $i$ is chosen only by the leave rule, and the argument of Theorem 1(1) applies with $c_i(1)$ replaced by $c_i(N)$, and in general by $c_i(N')$ (Lemma 1(b),(c)).

(2) For $0 \le x := E - \ell_0 < A'_K$:
$$
c_i(N) > E \iff 1 - e^{-(N+1)/\sigma_K} > \frac{x}{A'_K} \iff N + 1 > \sigma_K \ln\frac{A'_K}{A'_K - x} =: y.
$$
The smallest integer $N$ with $N + 1 > y$ is $N = \lfloor y \rfloor$ (if $y$ is an integer, $N = y - 1$ fails and $N = y$ works; otherwise $N = \lfloor y\rfloor$ is the first with $N + 1 > y$). With $N \ge 1$, this gives the $\max(1, \cdot)$. If $x < 0$, $c_i(N) > \ell_0 > E$ for all $N$. If $x \ge A'_K$, $c_i(N) < c_i(\infty) \le E$ for all $N$.

(3) This is the same calculation with $A_K$ in place of $A'_K$ and $N$ in place of $N+1$: $\ell_0 + A_K(1 - e^{-N/\sigma_K}) > E \iff N > n_{\mathrm{be}}$, so $N_0 = \lfloor n_{\mathrm{be}}\rfloor + 1$. The function `n_breakeven` returns exactly $n_{\mathrm{be}} = -\sigma_K\ln(1 - (o-\ell_0)/A_K)$.

(4) By Lemma 1(b), $\pi_i \uparrow c_i(N)$ while $i$ rests, so there is $k_0$ with $\pi_i(t) > \max(\bar E,\ c_i(N) - \delta)$ once $i$ has rested $k_0$ slots. If $i$ isn't used again it rests forever. At the first slot after that where the forager leaves its current source, $i$ is in the pool ($\pi_i > \bar E \ge E_t$) and strictly beats every other source, so it is chosen. That contradicts $i$ resting forever. (Without the "leaves infinitely often" hypothesis the forager could stay on one source forever: one whose score sinks toward its $\ell_0$ while $E$ approaches the same level from below.)

(5) $s$ enters only through $A_K \to (1-\mathrm{SG}\,s)A_K$ (line 96), and every formula above is in terms of $A_K$. $\square$

## Numerical check

[`model/hx_f1_check.py`](../model/hx_f1_check.py) (imports the other scripts in `model/` and changes nothing there; output in [`results/hx_f1_check.txt`](../results/hx_f1_check.txt), about 5 minutes):

- **Replica.** A logged copy of `hx_foraging.run` reproduces `run`'s outputs (acquired, pleasure, late, feed share, liked) exactly in all 1,600 runs: 5 habitats ($\mathrm{FAM\_L0} \in \{-0.6, -0.3, 0, 0.3, 0.6\}$) × 16 configurations (policy A without a feed; with pure, adapted and wanted feeds at $F = 0.6, 1.0, 2.4$; at $s = 0.25, 0.5, 0.75$; and policy B without a feed, with the feed, and at $s = 0.5$) × 20 seeds.
- **Lemma 1** held in every slot of every run: candidate scores never exceed $c_i(S)$, and every unforced choice satisfies $\pi_i \ge b_i$.
- **Theorem 1(1).** Of 5,200 candidate-runs under policy A, the exclusion condition $c_i(1) \le \min_t b_i(t)$ held in 4,227, and all 4,227 candidates were used exactly once. Of the 973 where it failed, 355 were revisited and 354 acquired. So every acquisition by the leave rule came from a candidate that violated the condition.
- **Theorem 1(3).** In the 32 candidate-runs where the last-quarter bar stayed at or above $c_i(\infty)$, there was no late use.
- **Theorem 2(1).** Of 1,200 closed trials under B, none was used again with $c_i(N) \le \min b_i$ after closing; 777 were used again.
- **Theorem 2(2)–(3).** The closed forms match brute-force search over a grid of $K \in [0.5, 15]$, $\ell_0 \in [-1.5, 0.5]$ and $E \in [-0.5, 2.5]$ (0 mismatches).

**Thresholds at the default parameters** ($s = 0$):

| $K$ | $A_K$ | $\sigma_K$ | $a_K$ | $A'_K$ | $\beta_K = E^*_i - \ell_0$ |
| --- | --- | --- | --- | --- | --- |
| 2.98 (smallest drawn) | 2.246 | 5.80 | 0.040 | 2.140 | 0.624 |
| 6 (median) | 2.571 | 10.20 | 0.022 | 2.502 | 0.446 |
| 12.08 (largest drawn) | 2.771 | 19.06 | 0.012 | 2.731 | 0.272 |

Candidates have $\ell_0 \in [-1.05, -0.15]$, so $E^*_i$ ranges from about $-0.78$ to $+0.47$ (median candidate with $\ell_0 = -0.6$: $E^* = -0.15$). Under policy A without a feed, the habitat average after sampling has a mean minimum over the run of $+0.18$ and a last-third mean of $+0.47$ in the default habitat, against $-0.08$ and $+0.22$ in the poor habitat. So in the default habitat only candidates with $\ell_0$ near the top of the range and low $K$ clear the bar. In the runs, 8 of 80 had $c_i(1) > \min b_i$, 1 was revisited, and the script's mean is 0.05 acquired. In the poor habitat 31 of 80 passed the necessary condition and 18 were revisited (script: 0.90). Complexity cuts both ways: higher $K$ raises the eventual ceiling $c(\infty)$ but lowers the one-sample bonus $\beta_K$, because $\sigma_K$ grows faster than $A_K$.

**Policy B, median complexity $K = 6$:** $N_{\min}$ (code rule), with $N_0$ (no satiation) in brackets.

| $\ell_0$ \ $E$ | 0 | 0.25 | 0.5 | 0.75 | 1.0 | 1.25 |
| --- | --- | --- | --- | --- | --- | --- |
| −0.15 | 1 [1] | 1 [2] | 3 [3] | 4 [5] | 6 [7] | 8 [9] |
| −0.3 | 1 [2] | 2 [3] | 3 [4] | 5 [6] | 7 [8] | 9 [10] |
| −0.6 | 2 [3] | 4 [5] | 5 [6] | 7 [8] | 10 [10] | 13 [13] |
| −0.9 | 4 [5] | 6 [7] | 8 [9] | 10 [11] | 14 [14] | 19 [19] |
| −1.05 | 5 [6] | 7 [8] | 9 [10] | 12 [13] | 17 [17] | 25 [23] |

B raises its own bar: once it has acquired tastes, its long-run average is about $1.13$. Against that, the median candidate needs $y = 10.20\ln(2.502/0.771) = 12.003$, so $N_{\min} = 12$, which is exactly the script's N_TRY. This is why the 1b sweep's acquisitions keep rising past $N = 12$ (2.8 → 3.5 at 24): candidates with lower $\ell_0$ or higher $K$ need more. Against policy A's own late average (0.47) the same candidate would need only 5. Under distress, for $\ell_0 = -0.6$ and $E = 1.0$, $N_{\min}$ goes 10, 13, 19, $\infty$ at $s = 0, 0.25, 0.5, 0.75$ ($(1-\mathrm{SG}\,s)A'_K = 1.56 < 1.6$ at $s = 0.75$), matching the script's collapse of B's acquisitions under heavy distress (0.55 of 4).

## Status / limits

- **Proved:** Lemma 1 and Theorem 1 (pathwise, for every run of policy A, with or without a feed); Theorem 2(1)–(3) and (5); Theorem 2(4) under its stated hypotheses. **Simulated:** that a richer habitat or a feed actually raises the bar (Theorem 1(4) is conditional on the bar path), and how often the forager leaves (the hypothesis of Theorem 2(4)).
- **The exclusion condition is about the bar, not about $E$ alone.** $b_i = \min(E, \text{best other score})$; the reduction to $E < E^*_i$ needs another source scoring at least $c_i(1)$. The bar is endogenous. Note in particular that the sampling round's average includes the candidates' own unpleasant samples, so the minimum of the bar often comes right after sampling. The theorem gives a checkable condition on the realized path and an exact threshold given the bar, not an a priori bound on $E$ from the parameters.
- **Necessary, not sufficient.** $b_i(t) < c_i(1)$ somewhere does not guarantee a revisit (355 of 973 in the check). $\pi_i$ must actually exceed the bar at a slot where the forager is choosing and $i$ is the best above average. A revisit is also not an acquisition, though Lemma 1(c) makes each later step easier.
- **Not covered: stochasticity.** The results are pathwise, so they hold for every realization of the wanted feed's urge and of policy C's draws, but they don't compute probabilities. "Probability 0" means only "on the event the condition holds". Policy C (try and continue probabilities) isn't analysed.
- **Not covered: distress dynamics.** Distress here is a constant $s$ that only scales $A_K$. Time-varying distress, and its effect on $E$ through the familiar sources' values, aren't modelled in the script or treated here.
- **Not covered: the feed's urge channel.** The feed enters only as one more source in $\max_{j \ne i}\pi_j$. The wanting score can inflate that maximum, which only raises the bar, so Theorem 1 still holds. But how the feed moves $E$ (which falls if the feed disappoints, since $v$ is the true value) is not derived. The feed's own dynamics (cached value, sensitization) are outside this proof.
- **The oracle.** The score is the true next value without the switch cost: for a source other than the current one it overstates the experienced value by SW. It includes the capital of the use itself ($S+1$) but ignores later capital, which is what the leave rule "misses".
- Magnitudes come from invented parameters (except the calibrated acquired-taste fit); only the forms are general.
