# Body state and kinds of suffering

Literature behind [hx_body_state.py](../model/hx_body_state.py) (sleep, hunger and time of day) and the typed-suffering part of [hx_sizes.py](../model/hx_sizes.py). Checked for direction only: every functional form and coefficient in those scripts is invented.

Tags: **[verified]** = bibliographic details and the claim were checked against a fetched abstract or full text. **[partly verified]** = the title and venue were checked, but not the specific claim. **[memory]** = background knowledge not checked this session; treat it as a lead.

## 1. Sleep

| Source | Finding | Use in the model |
| --- | --- | --- |
| "The effect of sleep deprivation and restriction on mood, emotion, and emotion regulation: three meta-analyses in one." *Sleep* 44(6):zsaa289 (2021) [verified: abstract; authors not checked] | Sleep loss lowers positive mood a lot (g = −0.94) and raises negative mood moderately (g = 0.45). | Default ("dull") variant: sleepiness lowers liking of positives and makes dislikes felt more strongly. |
| Palmer, C. A. et al. (2024). "Sleep loss and emotion: a systematic review and meta-analysis of over 50 years of experimental research." *Psychological Bulletin* 150(4):440–463 [verified: abstract] | Every kind of sleep loss (total deprivation, restriction, fragmentation) lowered positive affect (SMD −0.27 to −1.14) and raised anxiety (0.57 to 0.63); effects on negative affect were mixed. | Same as above; the anxiety effect is why sleepiness adds to distress $s$. |
| Gujar, N., Yoo, S.-S., Hu, P. & Walker, M. P. (2011). "Sleep deprivation amplifies reactivity of brain reward networks, biasing the appraisal of positive emotional experiences." *J. Neuroscience* 31(12):4466–4474 [verified: abstract] | After a night without sleep, mesolimbic reward regions reacted more to pleasant pictures, and people rated more pictures as pleasant. | The "amp" variant: sleepiness *raises* felt liking of positives while learning is still impaired. It cuts against the meta-analyses (self-reported mood versus reactivity to a stimulus), so both variants are run. |
| Yoo, S.-S., Hu, P. T., Gujar, N., Jolesz, F. A. & Walker, M. P. (2007). "A deficit in the ability to form new human memories without sleep." *Nature Neuroscience* 10(3):385–392 [verified: abstract] | One night of sleep deprivation reduced hippocampal activity during encoding and worsened later retention. | Encoding rate per try falls with sleepiness ($K_{ENC}$). |
| Diekelmann, S. & Born, J. (2010). "The memory function of sleep." *Nature Reviews Neuroscience* 11:114–126 [verified: key points] | Sleep after learning consolidates and reorganizes memories, through replay in slow-wave sleep. | Today's learning is fragile until the night and is kept less well after a bad night ($K_{CONS}$). |
| Gais, S., Lucas, B. & Born, J. (2006). "Sleep after learning aids memory recall." *Learning & Memory* 13:259–262 [partly verified: title, journal, pages] | Learning shortly before sleep is kept better than learning followed by a day awake [memory]. | Interference: fragile learning decays per waking hour before sleep ($INTERF$). |
| Lim, J. & Dinges, D. F. (2010). "A meta-analysis of the impact of short-term sleep deprivation on cognitive variables." *Psychological Bulletin* 136(3):375–389 [verified: abstract and table 2] | Short-term sleep deprivation hurts simple attention most (lapses, g ≈ −0.78), complex attention less (accuracy −0.48). | Direction for "attention slots fall through the day" in hx_sizes.py. |
| Borbély's two-process model (homeostatic sleep pressure plus a circadian process) [memory] | Sleepiness builds with time awake and is modulated by the circadian clock. | Form of sleepiness $z$: rises with hours awake and with sleep debt. |

**Verdict.** Sleep loss lowers self-reported positive affect (strong, replicated) but can raise reward reactivity to a pleasant stimulus (one fMRI study). Sleep loss impairs encoding, and sleep after learning consolidates it. The model runs both directions for positive affect.

## 2. Time of day and hunger

| Source | Finding | Use in the model |
| --- | --- | --- |
| Murray, G. et al. (2009). "Nature's clocks and human mood: the circadian system modulates reward motivation." *Emotion* [verified: abstract; co-authors, volume and pages not checked] | A 24-hour sinusoid explained 13% of the variance in positive affect in daily life; under constant routine and forced desynchrony, positive affect followed the core-body-temperature rhythm, independent of the sleep–wake cycle. | Circadian term $1 + K_{CIRC}\cos(2\pi(h - 17)/24)$. The peak hour (late afternoon) is assumed [memory: core body temperature peaks in the late afternoon or early evening]. |
| Cabanac, M. (1971). "Physiological role of pleasure." *Science* 173(4002):1103–1107 [partly verified: citation; the specific experiments not re-read] | Alliesthesia: how pleasant a stimulus is depends on internal state, so a sweet taste is pleasant when needed and unpleasant after a glucose load [memory for the details]. Already cited in [evolution_cognition.md](evolution_cognition.md). | Hunger raises the felt liking of food ($K_{ALLI}$), and a meal's relief is [hx_yield_reference.py](../model/hx_yield_reference.py)'s deficit relief, reused. |
| Swami, V., Hochstöger, S., Kargl, E. & Stieger, S. (2022). "Hangry in the field: an experience sampling study on the impact of hunger on anger, irritability, and affect." *PLOS ONE* 17(7):e0269629 [verified: abstract and table] | In 9,142 reports from 64 people, more hunger went with more anger and irritability and less pleasure; hunger was not related to arousal. Fixed effects explained modest variance (pleasure 6%). | Hunger lowers non-food liking a little ($K_{HUNGER}$) and adds to distress $s$ ($S_{HUNGER}$). |
| Rolls, B. J., Rolls, E. T., Rowe, E. A. & Sweeney, K. (1981). "Sensory specific satiety in man." *Physiology & Behavior* 27:137–142 [partly verified: title] | The pleasantness of an eaten food falls more than that of uneaten foods. | Not modelled here; the repo's per-source freshness already covers it. |

## 3. Kinds of suffering

| Source | Finding | Use in hx_sizes.py |
| --- | --- | --- |
| Bogdan, R. & Pizzagalli, D. A. (2006). "Acute stress reduces reward responsiveness: implications for depression." *Biological Psychiatry* 60(10):1147–1154 [verified: already in [prior_art.md](prior_art.md)] | Threat of shock, but not negative performance feedback, blunted reward learning. | Worry (anticipatory threat) blocks learning more than physical suffering does. |
| Eysenck, M. W., Derakshan, N., Santos, R. & Calvo, M. G. (2007). "Anxiety and cognitive performance: attentional control theory." *Emotion* 7(2):336–353 [verified: abstract] | Anxiety weakens goal-directed attention, strengthens stimulus-driven attention, and increases attention to threat. | Worry lowers the capture threshold (Part A, "worry: capture × 0.6"). |
| Woo, C.-W., Koban, L., Kross, E., Lindquist, M. A., Banich, M. T., Ruzic, L., Andrews-Hanna, J. R. & Wager, T. D. (2014). "Separate neural representations for physical pain and social rejection." *Nature Communications* 5:5380 [verified: already in [assumptions.md](../docs/assumptions.md) §4] | Physical pain and social rejection share regions but have separable multivoxel patterns. | Motivates splitting suffering at all. |
| Behavioral activation (Dimidjian et al. 2006, via Kanter et al. 2012) [as in assumptions.md §4] | Scheduling engaging activities relieves depression. | Absorption (time spent expanding) relieves worry but not physical suffering ($\psi$). |

**Not found.** No study was found that compares, within one person, how pain and worry each respond to rest versus absorption, or how fast each fades. The property table in hx_sizes.py is a structured guess, and its sizes are redrawn within 3× in the robustness check.
