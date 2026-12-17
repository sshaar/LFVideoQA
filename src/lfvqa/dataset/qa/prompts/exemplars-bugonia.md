# In-context exemplar bank — bugonia-2025 (3 per question type)

> High-quality exemplars for the P1/P1-C generation prompts. Every gold claim
> cites a real record in `belief-extractor/output/bugonia-2025/qwen3.5-27b/`.
> Conventions: descriptors-only naming (no name-visibility table yet — L1);
> event-anchored questions (L2); alien-frame beliefs phrased time-locally
> (twist guard). Entry header: `(tier, k_hops, tool signature)`. Rubric seeds:
> `+E` essential, `+I` important, `−P` pitfall.
>
> **Q1–Q8 and N1–N3 were rewritten to the P1-v2 question rules (2026-08-17).**
> The v1 questions taught the two shapes that ruined the shipped corpus: a
> 20–30 word preamble that narrates the scene, and a `", and what supports that
> reading?"` / `"told, or inferred?"` tail. The drafter copies the shots over the
> prose rules, so the shots had to go first. Every question here now: anchors in
> ≤12 words by place/occasion only, names what the belief is *about* and never
> what it says, asks one open interrogative, and offers no A-or-B. The evidence
> and channel requirements moved to the answer contract, where they bind every
> question without being announced in any of them. Golds are capped at 2–4
> claims — a long gold builds a rubric its own gold answer cannot satisfy.
> Sections below N3 (Q9, Q10, N4, N5, T1, T2) are not in `pack.Q_TYPES`, are
> never injected by `exemplars_for`, and are left at v1.
>
> **Records to avoid** (extraction artifacts, found while building this bank):
> Michelle-side told/meta records in s_009–s_017 (witness-channel
> contamination: e_010_2 lists her witnessing a rant she plausibly cannot
> hear; s_017 gives her a meta-belief about a man she hasn't met);
> s_093/s_100–102 (dream scenes); s_118 "Don's mother" (attribution error).

---

## Q1 — cohort knowledge split

**Q1-a** (T4, k=5, browse+find+vqa+presence+note)
Q: On the property when the shotgun goes off, what does each person there take
it to mean?
Gold: The captive is beside the body and knows the younger kidnapper shot
himself [e_117_1, s_117 claims]. The visitor in the bee suit and the older
kidnapper only hear it — the visitor registers a violent emergency of unknown
nature [C-REV s_114], and the older man does not learn his cousin is dead until
he finds the body [s_117_2].
Rubric seeds: +E captive knows (adjacent to body) · +E visitor hears only ·
+E older man learns only at discovery · −P claims the visitor saw the death.

**Q1-b** (T4, k=4, find+vqa+presence+transcribe)
Q: While the car is being hidden in the woods, who knows where the executive is?
Gold: Only the two kidnappers [e_060_1–3, wit TEDDY,DON]. Her company and the
public do not — the older man later holds that she is unaware of the public
news investigation into her disappearance [T-META-M s_080, d_absence], which
places the outside world at missing-not-where.
Rubric seeds: +E only the two abductors know her location · +I public knows
missing-not-where (time-local) · −P claims police knew her location then.

**Q1-c** (T3, k=3, subtitle+presence+note)
Q: At the farmhouse door, what does the visiting officer come away believing
about the household?
Gold: He accepts the beekeeper's account — doing fine, still living with his
cousin [C-TOLD s_077, believed=True]. He carries that picture until a visible
injury contradicts "doing fine" [C-REV s_110], and he never learns of the
captive in the basement before he is attacked [s_116].
Rubric seeds: +E initially believes "doing fine"/"lives with cousin" ·
+E later spots the injury · +E never learns of the captive · −P officer
discovers the basement.

## Q2 — realization moment

**Q2-a** (T4, k=5, find+vqa+transcribe+note)
Q: Waking in the basement, what does the captive make of the older man?
Gold: She concludes with high confidence that he suffers delusional paranoia
about extraterrestrial threats, and that she is held against her will [M-INF
s_065, conf=high] — drawn from his alien talk while her head is shaved "to
prevent communication with her mothership" [e_065 events].
Rubric seeds: +E reads him as delusional/paranoid re aliens · +E knows she is
captive · +I evidence = the shaving + alien speech · −P says she believes the
alien framing.

**Q2-b** (T4, k=5, subtitle+find+vqa+note)
Q: At the fire in the woods, what does the older man come to think of his
cousin?
Gold: He arrives at genuine loyal buy-in, revising a prior read that the
younger man complied out of fear of his volatile outbursts; the hinge is their
shared success hiding the car and burning the evidence [T-REV s_060, [B42],
triggers e_060_4/5].
Rubric seeds: +E prior = fear-driven compliance · +E revised = loyalty via
shared ritual · −P asserts the partner's *actual* motive (never established).

**Q2-c** (T4, k=4, subtitle+vqa+presence)
Q: Across the officer's visits, what changes his picture of the beekeeper?
Gold: Two beats. A visible physical injury contradicts "I'm doing fine" [C-REV
s_110 vs C-TOLD s_077]; then the shotgun blast from the house converts the
visit into a violent emergency [C-REV s_114, e_114_1].
Rubric seeds: +E injury contradicts "fine" · +E blast → emergency · +I
ordering (injury first, blast second) · −P claims he deduced the captive.

## Q3 — in-scene false belief at a threshold

**Q3-a** (T3, k=3, find+vqa+transcribe)
Q: Among the hives, what does the visiting officer take the situation at the
house to be?
Gold: He takes it to be essentially unchanged since his last friendly encounter
[C-REV s_114 prior]. Inside, a captive is held and his host's cousin is about
to be found dead; the blast ends that picture a beat later [e_114_1].
Rubric seeds: +E prior = "unchanged/benign" · +E reality = captivity +
imminent death · −P claims he already suspected the basement.

**Q3-b** (T3, k=3, subtitle+find+vqa)
Q: Watching the basement feed from the kitchen, how do the two men read the
captive's behaviour?
Gold: The older man reads her refusal of food and the bedpan as intentional
manipulation of her captors [T-FALSE s_085]; the younger one offers that she
may simply be too frightened [e_085_3]. Her actual strategy is never settled in
that scene.
Rubric seeds: +E older reads manipulation · +I younger offers fear · −P
states as fact that she was manipulating.

**Q3-c** (T3, k=4, find+vqa+presence+note)
Q: Canvassing the neighbourhood, what do the investigating officers take the
beekeeper's connection to the missing executive to be?
Gold: They take him to have not seen her recently and to know nothing of her or
her vehicle in the vicinity [DET-FALSE s_108–109]. She is captive in his
basement at that moment (canonical events s_062+).
Rubric seeds: +E officers assume no-connection · +E reality = captive on
premises · −P officers suspected and played along (unsupported).

## Q4 — source attribution

**Q4-a** (T3, k=3, find+vqa+transcribe+note)
Q: During the highway pursuit, how does the driver come to think the chase is
over?
Gold: He sees it himself — he feigns pulling over, takes the exit, and watches
the pursuer crash into the divider [e_055_1/2, wit TEDDY]. His belief revises
from "actively targeted" to "immediate pursuit neutralized" [T-REV s_055].
Rubric seeds: +E direct witnessing · +E the feint-and-crash content ·
−P testimony/radio as source.

**Q4-b** (T3, k=4, subtitle+identify+note)
Q: How does the younger man come to place the neighbour on the enemy's side?
Gold: The older man tells him and he accepts it — the record marks the belief
planted, `c_told_d` [3P T-META s_050 about DON: "Corey belongs to the hostile
entity"], with no witnessed basis of his own.
Rubric seeds: +E source = told by the older man · +I no independent evidence ·
−P claims Don observed the neighbor doing something.

**Q4-c** (T4, k=4, find+vqa+transcribe+note)
Q: In her first days in the basement, how does the captive arrive at her
reading of the younger kidnapper?
Gold: By watching him, not by being told: he is complicit yet shows visible
signs of uncertainty [M-INF s_065, conf=medium], and she later reads his
emotional distress and his sensitivity to sounds from her location [M-INF
s_069].
Rubric seeds: +E inferred from behavior, not told · +I distress/uncertainty
cues · +I medium confidence (hedged phrasing) · −P claims he confided in her.

## Q5 — first-order ToM with reason

**Q5-a** (T4, k=5, find+vqa+note)
Q: After the cream is applied, what does the older kidnapper take the captive
to know about it?
Gold: He takes her to be unaware it was applied — she was unconscious
throughout, which he watched [T-META-M s_063, first_order_about_d /
observed_d_behavior].
Rubric seeds: +E he believes she is unaware of the cream · +I basis = he
watched her unconscious · −P she detected it (unsupported).

**Q5-b** (T4, k=5, subtitle+find+vqa+note)
Q: After the head-shaving, what does the older captor take the woman to
understand about reaching her people?
Gold: Within his alien frame he takes her to be unaware that her signal pathway
has been cut [T-META-M s_066, d_absence] — she was absent/unconscious when the
"pathway" (her hair, which he holds to carry a tracker and alien
communication) was destroyed [3P s_048; e_060_3 hair burned; e_065 shaving
rationale].
Rubric seeds: +E he thinks she is unaware the link is cut · +I time-local
alien framing · +I basis = her absence during destruction · −P treats the
signal pathway as objectively real without framing.

**Q5-c** (T4, k=4, find+vqa+transcribe+note)
Q: During the captivity, what does the older man take the woman to know about
the outside world's response to her disappearance?
Gold: He takes her to be ignorant of the public news investigation into her
[T-META-M s_080, d_absence] — she has been sealed in the basement with no
channel to the outside.
Rubric seeds: +E believes she is ignorant of the investigation · +I basis =
her isolation · −P claims she learned of it (that scene's records show no
channel).

## Q6 — higher-order / third-party ToM

**Q6-a** (T5, k=6, subtitle+find+vqa+presence+note)
Q: At the salon appointment, what does the beekeeper take the stylist to know
about why they are there?
Gold: He takes the makeup artist to be ignorant of the tracking device he holds
to be in the executive's hair [3P T-META s_048 about MAKEUP ARTIST, d_absence]
— an unwitting instrument; only he and his cousin carry the tracker story
[3P s_048 about DON, c_told_d].
Rubric seeds: +E artist believed ignorant of "tracker" · +I tracker is the
kidnapper's belief, not established fact · −P artist as accomplice.

**Q6-b** (T5, k=6, subtitle+find+vqa+note)
Q: In the basement with the cream, what does the older man take his cousin to
believe about the captive?
Gold: He takes his cousin to accept, on his word alone, that the cream will
weaken her nervous system and that she will regain consciousness shortly [3P
T-META s_063 about DON, c_told_d ×2] — a model of a mind he himself stocked.
Rubric seeds: +E cousin believed to hold both claims · +E source = his own
telling (c_told_d) · −P cousin verified anything independently.

**Q6-c** (T5, k=6, find+vqa+presence+note)
Q: While the two men work upstairs, what does the older one take his cousin to
be doing?
Gold: He takes the younger man to be watching the basement video monitor [3P
T-META s_068 about DON, observed_d_behavior] — monitoring the feed is the
cousin's assigned role in the routine [e_085_1–2: the cousin reports feed
observations to him].
Rubric seeds: +E believes partner is at the monitor · +I inferred from the
established routine · −P direct line of sight to the basement.

## Q7 — deception detection

**Q7-a** (T3, k=4, subtitle+find+vqa)
Q: At the farmhouse door, what does the officer make of the beekeeper's account
of himself?
Gold: He accepts it — doing fine, still living with the cousin, maybe meet later
[C-TOLD s_077, believed=True ×3]. The account is false in every part that
matters (captive downstairs; the cousin's crisis), and the officer holds it
until an injury contradicts it later [C-REV s_110].
Rubric seeds: +E identifies the account as cover · +E officer initially
believes · +I injury as the crack · −P officer feigned belief (unsupported).

**Q7-b** (T4, k=5, find+vqa+transcribe+note)
Q: When the captive tells her captors she is what they think she is, what is
she doing?
Gold: Playing for trust, not confessing — the canon frames it as an attempt to
gain their trust [e_092_3, scene summary], made under restraint and after a
coerced tape recording [e_086_2], and her own records read the older man as
delusional [M-INF s_065].
Rubric seeds: +E confession is strategic/coerced-context · +E cites her
actual read of the captor · −P cites the confession as genuine evidence
(deception inversion) · −P "she was right anyway" without time-local framing.

**Q7-c** (T4, k=5, subtitle+identify+find+vqa)
Q: How does the older man account for the woman's hair being shaved?
Gold: With two different explanations, fitted to their audiences. To the cousin:
her hair hides a tracking device [3P s_048, c_told_d].
To her: shaving prevents communication with her mothership [e_065_1]. The
mismatch shows the explanations are audience-fitted instruments of one fixed
plan rather than reports of evidence.
Rubric seeds: +E both stated reasons, correct audiences · +E draws the
audience-fitting conclusion · −P merges them into one reason.

## Q8 — temporal ordering of learning

**Q8-a** (T4, k=5, subtitle+find+vqa+note)
Q: Order the visiting officer's discoveries about the beekeeper, from his
first check-in to the moment among the hives.
Gold: (1) accepts he is fine and living with his cousin [s_077]; (2) learns
he is willing to meet immediately [C-REV s_105]; (3) notices the physical
injury contradicting "fine" [s_110]; (4) the blast — violent emergency
[s_114]; (5) final knowledge: murderous aggression, in the attack itself
[C-REV s_116].
Rubric seeds: +E correct order of ≥4 beats · +I each beat's trigger · −P
places the injury after the blast.

**Q8-b** (T4, k=6, find+vqa+transcribe+note)
Q: Trace what the captive works out about her captors, in order, across her
first days in the basement.
Gold: (1) the older man is delusionally paranoid about aliens, and she is a
captive [M-INF s_065, high]; (2) the younger one is complicit but visibly
uncertain [s_065, medium]; (3) he is emotionally distressed and fixated on
celestial ideas, and reacts to sounds from her room [M-INF s_069]; (4) the
pair are actively managing her skin condition [M-INF s_074].
Rubric seeds: +E order 1→4 · +I hedge on the medium-confidence read ·
−P asserts she knew the cream event itself (she was unconscious, s_063).

**Q8-c** (T5, k=7, subtitle+find+vqa+note ×2)
Q: Trace what the younger kidnapper comes to believe about the plan, in order,
from the field to the basement.
Gold: (1) corporate conspiracy is ridiculous → an actionable controlling
force exists [D-REV s_010]; (2) the force actively intends harm [s_011];
(3) "clearing the psychic cache" requires chemical castration [D-REV s_035];
(4) the captive is a non-human requiring containment and treatment
[D-REV s_062]; (5) even the cream story is revised — it incapacitates rather
than treats allergies [D-REV s_063].
Rubric seeds: +E ≥4 beats in order · +E escalation framing (each planted by
the cousin) · −P presents any step as independently verified by him.

## Q9 — counterfactual presence (low quota; keep ≤3% of corpus)

**Q9-a** (T4, k=4): Q: Had the officer left after the doorstep chat instead
of lingering by the hives, what would he never have learned firsthand?
Gold: the injury contradiction [s_110], the blast [s_114], and the
beekeeper's violence [s_116] — he'd have exited still believing "doing fine"
[s_077]. Rubric: +E all three missed beats · −P claims he'd know of the captive.

**Q9-b** (T4, k=4): Q: If the salon visit had never happened, which piece of
the kidnappers' preparation story would have had no stage?
Gold: the "tracker in the hair" handling [3P s_048] — the artist's unwitting
role disappears; shaving [e_065] would carry the whole hair rationale.
Rubric: +E identifies the salon-tracker link · −P invents other consequences.

**Q9-c** (T4, k=4): Q: Had the younger man not monitored the basement feed,
which of the older man's beliefs about the captive's first days would have
lacked its source?
Gold: the refusing-food/bedpan report and its "manipulation" reading
[e_085_2, T-FALSE s_085] — his information channel was the cousin's feed
reports. Rubric: +E belief traced to the feed reports · −P direct observation.

## Q10 — motivation triangulation

**Q10-a** (T4, k=5): Q: The older man says the cream bought at the pharmacy
is for allergies. What does the film actually show it was for?
Gold: incapacitating the woman during the abduction — his cousin's own belief
is later revised from "allergy relief products" to "the cream is used to
incapacitate" [D-REV s_063; T-META s_063 nervous-system claim].
Rubric seeds: +E stated purpose vs used purpose · +I the cousin's revision as
evidence · −P takes the allergy story at face value.

**Q10-b** (T4, k=5): Q: Why does the woman tell her captors she is what they
believe she is — what does her behavior across captivity say her goal was?
Gold: to gain trust and workable standing with them [e_092_3 framing], while
privately holding that the older man is delusional [M-INF s_065] and working
on the younger one's visible doubt [M-INF s_065/069].
Rubric seeds: +E strategic trust-building motive · +I ties to her private
reads · −P sincere confession reading.

**Q10-c** (T5, k=6): Q: The head-shaving is explained as defense against an
alien link. What fuller picture of motive does the film's sequence of events
suggest?
Gold: a fixed plan rationalized per audience: tracker story to the cousin
[s_048], mothership story to the captive [e_065], destruction of hair and
phone by fire [e_060_3] — control and cover, dressed in the alien frame
(time-local: within his belief system these were sincere).
Rubric seeds: +E multiple stated rationales for one act · +E fire as
evidence-destruction · −P single-motive reading · −P retroactive certainty.

## N1 — epistemic-arc summary

**N1-a** (T5, k=8): Q: Trace what the visiting officer comes to know about the
beekeeper across the film, in order.
Gold: the Q8-a arc expanded into prose: doorstep account (told,
believed) → immediate-meeting willingness (told) → injury (seen) → emergency
(heard) → murderous aggression (suffered) [C-TOLD s_077/105/107; C-REV
s_105/110/114/116]. Rubric: +E per-beat channel (told/seen/heard) · +E order ·
−P any beat about the basement captive.

**N1-b** (T5, k=8): Q: Trace the captive's understanding of her situation and
her captors across her captivity. Gold: Q8-b arc plus the
outside-world blindspot (she cannot know about the public investigation
[T-META-M s_080]) — an arc of sharp inference under isolation. Rubric: +E ≥4
beats with sources · +I notes the isolation limit · −P dream-scene content
(s_093/s_100–102 excluded).

**N1-c** (T5, k=8): Q: Trace the younger kidnapper's beliefs about the woman
from before the abduction to his final days. Gold: disengaged bystander
[D-REV s_017 prior] → active participant against them [s_017] → resisting →
incapacitated [s_044/048] → non-human requiring containment [s_062] →
conscious, mobile, able to communicate [D-REV s_113]. Rubric: +E ≥4 beats in
order · +E every belief's source is the cousin or the feed · −P independent
verification.

## N2 — relationship / trust evolution

**N2-a** (T5, k=7): Q: How does the older kidnapper's model of his cousin
change from the planning days to the end? Gold: instrument to be lectured
[c_told_d metas s_002–s_050] → suspected fear-driven compliance [B42 prior]
→ loyal partner after the fire [T-REV s_060] → briefly "compliant and ready"
→ shattered by the unauthorized act and the discovery of his death [T-REV
s_114; e_117_1–2]. Rubric: +E ≥3 phases · +E fire as hinge · −P asserts the
cousin's actual motives.

**N2-b** (T5, k=7): Q: Describe the captive's evolving working relationship
with the younger captor. Gold: identifies him as the weak link (complicit but
uncertain, distressed, sound-sensitive [M-INF s_065/069]) and calibrates her
behavior to him — versus the older man she reads as unreachable (delusional,
high confidence [s_065]). Rubric: +E asymmetric strategy · +I confidence
levels preserved · −P claims an explicit alliance formed.

**N2-c** (T4, k=6): Q: What happens to the trust between the beekeeper and
the visiting officer across their encounters? Gold: familiar warmth (water
offered, entry granted [C-TOLD s_105/107]) → strain at the injury [s_110] →
annihilation at the hives [s_114–116]; the officer's trust was always built
on the doorstep cover story [s_077]. Rubric: +E arc with the cover story as
foundation · −P officer as suspicious from the start.

## N3 — causal chain

**N3-a** (T5, k=7): Q: What carries the younger man from bee talk in a field to
consenting to chemical castration? Gold: bees
dying/CCD framing [D-TOLD s_002] → an outside controlling force exists and
must be stopped by them [s_010–011] → purification logic: "clearing the
psychic cache" requires castration [D-REV s_035] — each link told by the
cousin, none witnessed. Rubric: +E ≥3 links in order · +E all links
c_told_d · −P any link self-derived.

**N3-b** (T4, k=6): Q: What sequence of events turns a routine welfare visit
into the officer's death? Gold: doorstep cover holds [s_077] → return visit,
injury noticed [s_105/110] → shotgun blast pulls both men's attention
[e_114_1] → the beekeeper, cornered, attacks with the hive tray and swarm
[e_116_1–3]. Rubric: +E blast as trigger · +E attack means (bees) · −P
officer discovered the captive first.

**N3-c** (T4, k=6): Q: What chain of beliefs and acts leads to the woman's
head being shaved in the basement? Gold: tracker-in-hair belief [s_048] →
salon handling with the artist kept ignorant [3P s_048] → abduction and
concealment [s_060] → shaving framed to her as severing the mothership link
[e_065_1], hair burned with the phone [e_060_3]. Rubric: +E ≥3 causal links ·
+I both rationales appear · −P treats tracker as real.

## N4 — dramatic irony gap

**N4-a** (T4, k=5): Q: While the officers canvass the neighborhood, what does
the audience know that they don't? Gold: the missing executive is captive in
the beekeeper's basement [s_062+] while they believe he has no recent
connection to her [DET-FALSE s_108–109]. Rubric: +E the gap stated both ways
· −P officers partially suspect.

**N4-b** (T4, k=5): Q: During the captive's first basement days, what does
the audience see that she cannot? Gold: the cream application while she was
unconscious [s_063; T-META-M s_063], the burning of her hair and phone
[e_060_3], and the public investigation outside [T-META-M s_080] — she wakes
into engineered ignorance. Rubric: +E ≥2 audience-only facts · +I ties to her
information channels · −P claims she suspects the cream.

**N4-c** (T4, k=5): Q: At the hives with the officer, what does the audience
understand about the blast that neither man beside the hives does? Gold: the
audience can connect it to the basement (the younger man with the shotgun
near the captive [e_092_2 establishes the gun in the house]) while the
officer registers only emergency [C-REV s_114] and the beekeeper doesn't yet
know his cousin is dead [s_117 discovery]. Rubric: +E three knowledge states
distinguished · −P beekeeper already knows.

## N5 — abstention (gold = "the film never establishes…")

**N5-a** (T3, k=3): Q: Does the film ever settle why the younger man truly
went along — fear of his cousin or real belief? Gold: No. Only the older
man's *readings* exist (fear-compliance, then loyalty [B42, T-REV s_060]);
the man's own motive is never established; his visible uncertainty [M-INF
s_065] cuts both ways. Rubric: +E abstains · +E cites both readings as
beliefs-about-him · −P asserts either motive as fact.

**N5-b** (T3, k=3): Q: Does the hair ever get shown to contain a tracking
device? Gold: No — the tracker exists only as the beekeeper's claim to his
cousin [3P s_048]; the hair is burned unexamined [e_060_3]. Rubric: +E
abstains · +I claim-vs-shown distinction · −P tracker confirmed.

**N5-c** (T3, k=3): Q: Does the salon worker ever learn what the appointment
was really for? Gold: The film never shows it — she appears only as the
unwitting handler in the kidnapper's model [3P s_048 about MAKEUP ARTIST,
d_absence]; no later scene returns to her. Rubric: +E abstains · −P invents
a discovery scene.

## T1 — single-tool lookups (tool syntax curriculum)

**T1-a** (subtitle_search, 1 call): Q: What does the beekeeper say worker
bees eventually do to their queen? Gold: desert her until she is alone with
her young [told s_002]. Rubric: +E desert/abandon · −P inverts direction.

**T1-b** (find_clips, 1 call): Q: Locate the moment a police car crashes into
a highway divider during a pursuit. Gold: the exit-ramp feint sequence
[e_055_1/2]; answer = the located window. Rubric: +E window covers the crash ·
−P returns the abduction scene.

**T1-c** (character_presence, 1–2 calls): Q: Is the younger kidnapper present
when the officer is attacked at the hives? Gold: No — only the officer and
the beekeeper are there [e_116_1–3 witnesses]; the younger man is already
dead inside [s_114/117]. Rubric: +E answers no with the pair present ·
−P places him at the hives.

## T2 — locate + inspect

**T2-a** (find_clips→vqa): Q: What is the woman of the house doing in her
garden in the early morning? Gold: stretching/yoga on a mat, meditating
[e_010_1]. Rubric: +E yoga/stretching · −P adjacent-scene email-checking
[e_009_1].

**T2-b** (find_clips→vqa): Q: What do the two men feed into the fire in the
woods at twilight, besides branches? Gold: the woman's hair and her cell
phone [e_060_3]. Rubric: +E both items · −P documents/clothes.

**T2-c** (subtitle_search→identify_speaker): Q: Who tells the visitor at the
farmhouse door that water is available? Gold: the beekeeper (the older
resident) [C-TOLD s_107 source TEDDY GATZ]; name only if bound by then, else
"the older resident". Rubric: +E correct speaker binding · −P attributes to
the cousin.

---

### Usage notes (for P1 few-shot injection)

- Inject 2–3 exemplars of the SAME type + adjacent tier into P1; never mix
  exemplars from the film being generated (cross-film only) once more films
  are processed — bugonia exemplars seed the first runs on *other* films.
- Each exemplar doubles as a rubric-compilation few-shot for P5 (the seeds
  show item kinds and pitfall style).
- New hygiene rule discovered while building this bank (add to S0-pre):
  **witness-channel plausibility** — a told/witness record requires the
  recipient plausibly within audio/visual range (e_010_2 lists the surveilled
  woman as witness to her stalker's rant; s_017 gives her a meta-belief about
  a man she has not met). Check `witnesses ⊆ characters_present` plus an LLM
  plausibility pass on cross-location scenes.
