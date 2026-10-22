//! Ground-truth capture: wand-pose stream → uncertainty-bearing contact
//! points in the mocap frame.
//!
//! Reads a recorded `AUGASES` session, a pivot artifact
//! ([`crate::pivot_artifact`]) and a capture config, and emits dwell-detected
//! ground-truth contact points, each carrying its σ_gt. Held-out
//! wand points remain evaluation-only.
//!
//! # Tip trajectory
//!
//! For each tracking-valid [`RigidBodySample`] of the wand body (the body id
//! comes from the pivot artifact, which recorded which body it calibrated),
//! the tip position is `R·p + t` in the mocap/world frame, with `p` the
//! artifact's fitted tip offset. Invalid frames are already absent by the
//! seam contract.
//!
//! # Dwell detection
//!
//! A contact point is a **dwell**: the tip stationary within a configured
//! radius for a configured minimum duration. The exact rule, anchored so it
//! is reproducible from the config with no hidden defaults:
//!
//! - A candidate dwell starts at an *anchor* sample and extends over
//!   consecutive samples while (a) each next sample lies within
//!   `dwell.radius_m` of the **anchor** position and (b) the timestamp gap
//!   to the previous sample does not exceed `dwell.max_gap_s`. Both
//!   comparisons are exact at their own boundary — see *Thresholds are
//!   compared in whole nanoseconds* below.
//! - A gap larger than `max_gap_s` always **closes** the candidate — an
//!   occlusion gap is never silently bridged; the samples after the gap
//!   start a new candidate, so a dwell interrupted by a long occlusion
//!   yields **two** candidates, each tested independently (either may then
//!   fail the acceptance gates and emit nothing).
//! - A closed candidate becomes a contact point only if **all three** of
//!   these hold: its duration (`t_last − t_first`) is at least
//!   `dwell.min_duration_s`; it contains at least `dwell.min_samples`
//!   samples; and its **net displacement** — the distance from the anchor's
//!   position to the last sample's position — is at most half of
//!   `dwell.radius_m` ([`MAX_NET_DISPLACEMENT_FRACTION`]). Otherwise the
//!   scan re-anchors at the sample after the previous anchor, so a moving
//!   lead-in cannot mask a genuine dwell behind it.
//! - An accepted candidate's point is the **centroid** of its samples; its
//!   scatter is the RMS distance of the samples from that centroid.
//!
//! All four parameters come from the config; none has a default that could
//! silently loosen the definition. The net-displacement bound is *derived*
//! from `radius_m` rather than configured, so there is no fifth knob that
//! could be set wide enough to disable it.
//!
//! **All three coordinates are compared.** The radius test, the
//! net-displacement gate and the scatter are Euclidean distances over
//! `(x, y, z)`: a wand tapped on a sloped bed moves vertically, and that
//! motion counts against every one of them exactly as horizontal motion does.
//! The only planar rule here is the *stratum* assignment, which is a plan over
//! the bed's `(x, y)` extent and ignores height by design
//! ([`assign_stratum`]). Pinned by
//! `the_radius_gate_the_displacement_gate_and_the_scatter_read_all_three_axes`,
//! which runs one fixture on each axis in turn and asserts the same outcome.
//!
//! ## Thresholds are compared in whole nanoseconds
//!
//! Every instant on the session timeline is an `i64` count of nanoseconds
//! ([`auga_core::Timestamp`]), so both time gates compare **integers**:
//! `dwell.max_gap_s` and `dwell.min_duration_s` are converted to integer
//! nanoseconds **once, when the config is validated**, and the detector
//! never converts a span to seconds to compare it.
//!
//! The conversion is `round(seconds × 10⁹)` — round to nearest — and the
//! result must be at least 1 ns and at most `2⁵³` ns; a threshold outside
//! that range is refused by name at config-validation time rather than
//! clamped ([`CaptureError::ConfigInvalid`]).
//!
//! **Why round to nearest, and not the direction each comparison wants.**
//! The comparison a config author writes is against the *decimal* they
//! wrote, but the tool only ever sees the `f64` TOML parsed it into, and
//! `seconds × 10⁹` in `f64` does not reliably land on the integer that
//! decimal denotes. Measured over **10 000** decimals — every `k/10ʲ` for
//! `j = 0…9` and `k` = 1…1000, each formatted as decimal text and parsed
//! back, which is the population
//! `the_rounding_survey_reproduces_over_a_stated_population` enumerates and
//! asserts:
//!
//! | rounding of `seconds × 10⁹` | decimals whose nanosecond count it misses |
//! |---|---|
//! | `floor` | **187** (e.g. `4.1` → `4099999999.9999995` → 4 099 999 999) |
//! | `ceil` | **190** (e.g. `0.067` → `67000000.00000001` → 67 000 001) |
//! | `round` | **0** |
//!
//! `floor` and `ceil` are the *exact* integer equivalents of the two real
//! comparisons (`g > x` ⟺ `g > ⌊x⌋` and `d ≥ x` ⟺ `d ≥ ⌈x⌉` for integer
//! `g`, `d`) and they do point opposite ways — but applied to that product
//! they reintroduce the defect they were proposed to fix, on **~1.9 %** of
//! this population each.
//!
//! **Round-to-nearest is exact in every binade below `2⁵¹` ns (≈ 26 days),
//! and that is the statement to rely on** — it is a property of the magnitude
//! rather than of the sampled universe. It is an analytic bound, not a survey
//! result: with `u = 2⁻⁵³` the recovery condition is `N < 0.5/(2u + u²)`, and
//! that quantity **evaluated in `f64`** is exactly `2 251 799 813 685 248` =
//! `2⁵¹`, so no population needs to be quoted for it. In exact arithmetic it
//! is `2⁵¹/(1 + 2⁻⁵⁴)`, a fraction of a unit *below* `2⁵¹` — but `N` is an
//! integer and the largest integer below either quantity is `2⁵¹ − 1`, so the
//! bound is the same one under both readings. Above it misses exist and
//! **`4194305.572173 s` → 4 194 305 572 173 000 ns is one**, inside
//! `[2⁵¹, 2⁵²)` — a single named decimal a reader can check, rather than the
//! smallest of an unstated sampling, which is what this sentence used to
//! claim. **That example carries a premise worth stating**: its product is
//! exactly `4 194 305 572 173 000.5`, an exact half-nanosecond tie, so it is a
//! miss because `f64::round` resolves ties away from zero — under
//! round-half-to-even it would land back on the even `…000` and recover. Both
//! halves are asserted by
//! `the_rounding_survey_reproduces_over_a_stated_population`. Between `2⁵¹` ns
//! and the accepted cap of `2⁵³` ns the conversion can therefore be off by one
//! nanosecond; below `2⁵¹` ns it cannot. No dwell threshold comes near 26
//! days.
//!
//! **So the safe direction is applied where it is the only thing left to
//! decide: the exact half-nanosecond tie**, and there it does point opposite
//! ways, because the two comparisons do. A threshold landing exactly halfway
//! between two nanoseconds rounds **down** for `max_gap_s` (`>` — so the
//! smaller threshold splits more) and **up** for `min_duration_s` (`>=` — so
//! the larger threshold admits less). Both directions refuse more rather
//! than less: a sub-nanosecond residue the timeline cannot represent is
//! never resolved in favour of publishing a point.
//!
//! A gap of *exactly* `max_gap_s` is therefore kept and a duration of
//! *exactly* `min_duration_s` is therefore accepted, for every threshold the
//! conversion accepts — no longer a property of which decimal you wrote.
//!
//! ## What `radius_m` also decides: the resolution limit, and the sweep
//!
//! `radius_m` is not only a stationarity tolerance — it is **the minimum
//! separation at which two distinct contacts can be told apart**, and that
//! is the more consequential reading of the number.
//!
//! **What the caller gets instead depends on the tracking jitter, and one of
//! the outcomes is a silently dropped contact. Read this before relying on a
//! capture with closely-spaced targets.**
//!
//! | jitter amplitude | published | samples | positions |
//! |---|---|---|---|
//! | 0.0, 0.1, 0.2, 0.3, 0.5 mm | **1 point** | 60 | the **second** contact only |
//! | 0.7 mm | 2 points | 58, 60 | one per contact |
//! | 1.0 mm | 2 points | 59, 60 | one per contact |
//!
//! **The transition on this pair is at 0.5 mm, not at 0.6 mm**, and on this
//! pair it is a genuine edge: the last merged amplitude `5.000000000000004e-4 m`
//! and the first split one `5.000000000000006e-4 m` are **adjacent `f64`s**,
//! and the outcome flips exactly **once** over 10 001 consecutive `f64` around
//! them. (Not every transition here is an edge — the re-merge at `j+` is a
//! fringe; see the table below.) So **at 0.5 mm of jitter or
//! less on this 4 mm pair, the first contact is silently dropped** — a
//! perfectly still 60-sample, 0.59 s contact that clears every gate on its own
//! publishes nothing, because every anchor inside it yields a window that
//! reaches the second contact, whose net displacement is 4 mm and so fails the
//! half-radius bound. It
//! is visible only as an under-count in the coverage row, and nothing in the
//! output marks it. 0.5 mm is the *upper* end of the losing range rather than a
//! corner of it: every smaller amplitude loses the contact too.
//!
//! ### The gates are general; a table of outcomes is not
//!
//! Write `r` for `radius_m`, `s` for the separation, and `j` for **the
//! amplitude of this fixture's four-phase ±cycle** — not for tracking jitter in
//! general. `j±` below is a property of that cycle and does not transfer to
//! another noise shape.
//!
//! **Three gates, each a true statement about one comparison the loop makes.**
//! Each is a derivation from the rule stated at the top of this module, not an
//! empirical fit.
//!
//! - **The merged window.** The scan's first anchor sits `+j` toward the second
//!   contact in *x*, and the window's last sample sits `−j` in *y* —
//!   **perpendicular** to the separation, which is where the second square
//!   comes from. So `dx = s − j`, `dy = −j`, and the merged window's net
//!   displacement is `√((s − j)² + j²)` — smaller than `s` itself over a band
//!   of amplitudes. (Measured at `s` = 3.5, `j` = 1.5 mm: anchor
//!   `[1.0015, 1.0, 0.0]`, last sample `[1.0035, 0.9985, 0.0]`, `dx` = +2.000,
//!   `dy` = −1.500, net 2.500 mm.) It is accepted — publishing **one
//!   120-sample point at the pair's midpoint** — exactly while that is at most
//!   `r/2`, i.e. for `j` between the roots
//!
//!   ```text
//!   j± = [s ± √(r²/2 − s²)] / 2
//!   ```
//!
//!   which are real only for `s ≤ r/√2` (**3.536 mm** at `r` = 5 mm).
//! - **The phase-2 anchor** sits `−j` in *x*, so it sees `s + 2j` and closes
//!   its window once that exceeds `r`: `j > (r − s)/2`.
//! - **The phase-1 anchor** sits `+j` in *y*, so it sees
//!   `√((s + j)² + j²)` and closes once that exceeds `r`:
//!   `j > [−s + √(2r² − s²)]/2`.
//!
//! **One consequence of them is general, and it is the one to carry away:
//! above `j = r/2` nothing publishes at all** — both contacts are lost,
//! silently. The cycle's own peak-to-peak excursion is `2j`, so past half the
//! radius no window of more than two samples survives the radius test, and
//! every two-sample window is a pair of adjacent phases whose own displacement
//! `j√2` exceeds `r/2` well before that. Measured identically at **2, 3, 3.5, 4
//! and 4.5 mm** of separation — last publishing amplitude
//! `2.5000000000000022e-3` m, first silent `2.5000000000000027e-3` m at every
//! one — and independently at eleven separations from 0 to 50 mm. It does
//! **not** depend on `min_samples` or `min_duration_s`: measured with
//! `min_samples = 2` and `min_duration_s = 0.01 s`, `j` = 2.55, 3 and 4 mm
//! still publish nothing, because the displacement gate refuses the two-sample
//! window that the radius test would have let through.
//!
//! Two of those expressions cross at `s = r(4 + √6)/10` = **3.224745 mm** at
//! `r` = 5 mm — that is arithmetic between `(r − s)/2` and `j−`, checkable with
//! a calculator and independent of what the detector does.
//!
//! **What is *not* general is any formula for where the pair first splits.**
//! **Four** have been proposed for this module — `(r − s)/2` alone; a
//! three-row table built from two of the gates; `max(j+, j_reach)`; and `j+`
//! else `min(j_reach, (r − s)/2)` — and **each is refuted by a measured
//! counterexample**. The counterexamples are assertions in
//! `no_closed_form_predicts_where_the_pair_first_splits`, not numbers quoted
//! here, so a reader can check any one of them by running the suite rather
//! than by trusting a score. Deliberately no hit rates: a hit rate is a search
//! result that depends on a tolerance, a grid and a population, none of which
//! a reader could recover from the text.
//!
//! The gates survive because each describes one comparison against one anchor.
//! What defeats every summary is the **composition**: the scan re-anchors on
//! failure, so which anchor decides depends on the phase it lands on *and* on
//! whether that anchor's own truncated window then clears the displacement
//! bound — a search, not an expression. **Read the code for mechanism and the
//! measurement for an answer.** `the_pair_outcome_map_is_measured_not_derived`
//! is that measurement, executed on every build.
//!
//! **Two consequences an operator can act on, both verified exhaustively over
//! that grid.** They are in the *recovery* direction, so a table that gets them
//! wrong warns about a hazard that does not occur and stays silent about one
//! that does:
//!
//! - **Below `s = r(√3 − 1)/2` ≈ 1.83 mm the pair never splits at any
//!   amplitude.** Every separation from 0.05 to 1.80 mm publishes the midpoint
//!   phantom or one point, and then runs straight into silence at `j = r/2`.
//! - **At exactly `s = r/2` = 2.5 mm it never splits either** — an *isolated*
//!   separation, with 2.45 mm and 2.55 mm both splitting on either side of it,
//!   because `j+(r/2) = r/2` lands exactly on the silence edge.
//!
//! **There is a third phantom shape, and it does not sit at the midpoint.**
//! Above the merged window's band the scan re-anchors three samples in and can
//! still accept, publishing a **117-sample** window — the full pair minus its
//! first three samples. Its centroid is therefore the *weighted* mean of 57
//! samples at the first contact and 60 at the second,
//! `(57·x₁ + 60·x₂)/117`, which is displaced from the pair's midpoint by
//! exactly **`s/78`**. That is one line of arithmetic from the sample counts,
//! not a fit, and it is measured: **0.641, 6.410, 12.821 and 19.231 µm** off
//! the midpoint at separations of 0.05, 0.5, 1.0 and 1.5 mm — `s/78` at each,
//! to three digits. (The amplitude that produces the 117-sample window differs
//! per separation; the four `(s, j)` pairs are written out in the test rather
//! than here, so every number in this paragraph is reproducible from one of
//! the two.)
//!
//! So **a consumer cannot recognise a phantom by testing whether a point sits
//! exactly between two known targets.** This one does not, it is off in the
//! direction of the *second* contact, and the offset grows with the
//! separation. `scatter_m` remains the signal that it is not a contact, as for
//! the other two shapes. Pinned by
//! `the_pair_outcome_map_is_measured_not_derived`, which asserts the sample
//! count and the offset rather than only the point count.
//!
//! **Some of these transitions are edges and some are fringes, and which is
//! which is measurable per transition.** Neither universal is true, and this
//! module has now asserted both of them. Measured by stepping `f64` by `f64`
//! across each transition and counting how often the outcome changes:
//!
//! | transition | shape |
//! |---|---|
//! | the split at `(r − s)/2`, on the 4.0, 3.5, 4.5 and 4.9 mm pairs | an **edge**: the last unsplit and first split amplitudes are *adjacent* `f64`s at all four, and the single change of outcome sits at **+5, −761, −512 and −832 ULP** of `(r − s)/2` respectively — a *different* offset on each, so a window must be chosen from those positions and not around the formula |
//! | the re-merge at `j+`, on the 3.5 mm pair | a **bounded alternating region**: the outcome changes exactly **7** times, at seven `f64` offsets from `j+` — **−890, −763, −378, −250, −123, +261, +389 ULP** — and is constant on either side of them |
//!
//! **Those offsets are measured from a computed `j+`, and the frame is the
//! point.** `j+` here is the module's own expression evaluated on the shipped
//! `radius_m` — `(s + √(r²/2 − s²))/2` — which is **one ULP below** the literal
//! `2.0e-3`, because `r²/2 − s²` rounds to `2.499999999999993e-7`. Quote the
//! same seven flips against the literal instead and every number is one lower.
//! The regression fixture, `the_re_merge_transition_is_a_bounded_alternating_region`,
//! computes the origin from `radius_m` and asserts the one-ULP relationship,
//! pinning the frame used by the build.
//!
//! **Differences are frame-free; positions are not** — which is the whole of
//! it. A width obtained by scanning is a fact about the scan window: it is
//! *(the lower rim) + (the last merged offset)*. Both terms are measured from
//! the same origin, so their difference
//! survives a change of frame even though neither term does. That is why it
//! reports **3387** from either origin (3000 + 387 against the literal,
//! 2999 + 388 against `j+`) and **5387** when the half-window is 5000. Both are
//! arithmetic from the positions above and can be checked without re-running
//! anything — which is exactly what the original number did not allow.
//!
//! **The window-independent facts are the seven positions and the count**, and
//! the count is what is stable: 7 at every half-window from 1 000 to
//! 100 000 ULP, with the outcome constant at every sampled offset out to
//! ±10⁶ ULP on both sides. A window narrower than the region under-counts —
//! 5 flips at ±500 ULP — which is exactly how the artifact arose.
//! `the_re_merge_transition_is_a_bounded_alternating_region` varies that
//! parameter and asserts all of this, so the claim is checked rather than
//! described.
//!
//! **The count is exhaustive, not sampled, and that is part of its
//! definition.** A coarser step does not measure the same quantity badly, it
//! measures a different one — the flip count of the sub-sampled sequence — and
//! that quantity is not even stable under the things a sampler is free to
//! choose. Holding the window at ±1200 and the step at 150 and moving only the
//! **phase**, the count is **5** starting at the window's lower rim and **7**
//! starting **25 ULP** above it — the phase is measured in single `f64` steps,
//! not in multiples of the 150-ULP stride. Same window, same stride, different
//! answer.
//! `the_re_merge_transition_is_a_bounded_alternating_region` asserts that pair.
//!
//! An earlier version of this paragraph quoted a triple — 5, 3 and 1 at steps
//! of 150, 300 and 500 — which reproduces only at a half-window between 1100
//! and 2000 with the phase at the rim, and the window appeared nowhere in this
//! text while the phase appeared nowhere at all. So: a flip count over a
//! discrete domain is only defined at step 1, and "exhaustive" is the
//! resolution this one is quoted at. **Window, origin and phase are free
//! parameters a quantity must be invariant under; resolution is not one of
//! them, it is part of what the quantity *is*.**
//!
//! So a bisected boundary is worth quoting as a pair of adjacent `f64`s where
//! it is an edge, and must be quoted as *positions* rather than a width where
//! it is not — check before quoting. Either way the expressions locate a
//! transition to about **one part in 10¹³** and no better, and a bare
//! `f64`-step count is not the thing to ship, because it also depends on how
//! `s` is spelled: `4.5 * 1e-3` is one ULP from the literal `0.0045`, and the
//! cancellation in `(r − s)/2` turns that into eight.
//!
//! **The mechanism of the two-point rows is the jitter, not the separation —
//! but the two rows close on different anchors, and only one of them is the
//! `√(5² + 1²)` case.** The scan re-anchors in order, so a row is decided by
//! the first anchor whose window both closes early and then passes the
//! displacement gate. At ±1 mm that is the anchor at index **1**, which sits
//! `+j` in *y*, so the second contact's phase-0 samples land at
//! `√((separation + j)² + j²) = √(5² + 1²) = 5.099 mm` — outside the
//! **radius** test. At ±0.7 mm that same distance is only 4.752 mm, inside the
//! radius, so index 1's window still spans both contacts and is refused on
//! displacement; the row is decided one anchor later, at index **2**, which
//! sits `−j` in *x* and so sees `separation + 2j = 5.400 mm` in *x* alone.
//! The index-2 geometry is what the `(r − s)/2` branch of the map above is:
//! that anchor's own `−j` offset is where the factor of two comes from. Remove
//! the jitter and neither anchor ever closes.
//!
//! **The merge limit is fixture-dependent for the same reason.** On the
//! zero-jitter pair the boundary is exactly `radius_m/2`: separations
//! 0…2.5 mm merge into one 120-sample phantom at the midpoint, 2.6…5.0 mm
//! publish one 60-sample point at the second contact with the first lost, and
//! only at 5.1 mm — past a full `radius_m`, where the radius test itself
//! splits — do two points appear. With the ±1 mm cycle the merge persists to
//! about 3.2 mm, because the displacement measured is anchor-position to
//! last-sample-position and both are jittered.
//!
//! Every row above is pinned by
//! `two_contacts_inside_the_radius_are_recovered_only_when_jitter_crosses_the_radius`,
//! whose NULL control is the same pair at **zero** separation — one physical
//! contact, one point of 120 samples — so the outcomes come from the
//! separation and the jitter rather than from the fixture's two halves.
//!
//! **That is a property of this separation, not a general one, and the
//! midpoint phantom is not abolished** — it can still return. Four outcomes
//! were measured on this
//! fixture and there are no others between 0 and 3 mm of jitter. All four bands
//! are pinned by
//! `two_contacts_inside_the_radius_are_recovered_only_when_jitter_crosses_the_radius`.
//! The rule to carry away is the contract below, not a claim that midpoints
//! are gone.
//!
//! **A sweep that never stops used to be multiplied**, and is now bounded
//! rather than eliminated. Read the contract first, because it is the only
//! statement here that holds whatever the sampling does:
//!
//! > **Every published point's window has a net displacement of at most
//! > `radius_m / 2`.**
//!
//! **What is *proved*, and under exactly which premise.** For a
//! **uniformly-sampled** traverse, a candidate whose window closed *because
//! the tip left the anchor's ball* is refused whenever that window has three
//! or more samples: its last sample sits at `⌊radius_m/step⌋ · step`, which
//! exceeds `radius_m − step`, and a window of `m ≥ 3` samples forces
//! `step ≤ radius_m/2`. **The premise is "radius-closed and uniformly
//! sampled", and both halves are load-bearing.**
//!
//! **What happens when the premise fails, measured.** A window can also close
//! because the data ran out, or because a gap exceeded `max_gap_s`. Neither is
//! covered by the proof, and the second is ordinary operator behaviour:
//!
//! - **A dragged wand chopped by occlusion publishes a row of points.**
//!   Measured at the shipped config — `radius_m = 5 mm`,
//!   `min_duration_s = 0.5 s`, `min_samples = 5`, `max_gap_s = 50 ms`,
//!   100 Hz — with the tip dragged at **4 mm/s** and a **60 ms occlusion
//!   after every 60 samples** (a dropout above the 50 ms bound, i.e. a mocap
//!   occlusion, not an exotic input): **ten** published points, at ten
//!   distinct positions the tip only passed through, each of 60 samples
//!   spanning 2.36 mm over 590 ms, with full σ_gt and full coverage credit.
//!   The NULL control — the same fixture and the same gap pattern at **zero**
//!   speed — is also ten points, all at one position, so the row of *distinct*
//!   positions is the drag and not the gap pattern. Every one of the ten
//!   honours the contract above (2.36 mm ≤ 2.5 mm); what fails is any claim
//!   about *how many* points a traverse can leave.
//! - **A terminal window can publish**, where the trajectory simply ends
//!   inside half a radius of travel and the truncated window still clears
//!   `min_duration_s` and `min_samples`.
//!
//! Both are pinned by `a_traverse_publishes_only_where_its_window_does_not_close_on_the_radius`.
//!
//! **Two levers control this, and they are not the same one.** For a drag at
//! speed `v`, a gap-closed window that just clears `min_duration_s` has
//! travelled about `v · min_duration_s`, and it publishes only if that stays
//! inside `radius_m/2`. So the pair that decides whether a gap-closed window
//! can qualify **at all** is `min_duration_s` and `radius_m`, and the
//! inequality to satisfy is `v · min_duration_s > radius_m/2` for the slowest
//! drag worth refusing; `max_gap_s` does not appear in it. Measured on the
//! drag above, varying only `min_duration_s`: at **0.5 s** the travel is
//! 2.0 mm against a 2.5 mm bound and **ten** points publish; at **0.7 s** it
//! is 2.8 mm and **none** does.
//!
//! `max_gap_s` is the other lever, and what it decides is whether gap-closed
//! windows **exist**: a dropout at or below the bound is not a gap at all, so
//! the drag is never chopped into windows. Measured on the same drag, varying
//! only the periodic interval: **10, 20, 40 and 50 ms** each leave **one**
//! terminal point of 63 samples, and **51 ms** — the first interval above the
//! 50 ms bound — leaves **ten**. Set the two together, and screen a capture
//! taken through intermittent occlusion for rows of near-collinear,
//! near-equally-spaced points.
//!
//! **Travel and displacement are different quantities, and the gate is on
//! displacement.** A tip circling inside the anchor's radius never leaves
//! it at any speed, so distance travelled says nothing about whether a
//! candidate forms; what decides acceptance is where the tip *ended up*
//! relative to where the window anchored. The measured case that separates
//! the two — `radius_m = 5 mm`, `min_duration_s = 0.5 s`,
//! `min_samples = 5`, `max_gap_s = 50 ms`, 100 Hz, a **2 mm-radius circle
//! of 300 samples**, whose diameter is 4 mm and so never leaves a 5 mm
//! radius — is recorded on the unit test
//! `the_sweep_gate_is_on_displacement_not_travel`, with its outcome at 10,
//! 100 and 500 mm/s (travelling 29.9, 295.9 and 1135.0 mm) and with the
//! straight run of the same speed, sample count and travelled distance as
//! its control. Read the outcome from that test, which is executed on every
//! build, rather than from a number transcribed here.
//!
//! **A returning path whose *net displacement* stays inside half a radius
//! still publishes a centroid the tip never occupied**, and `scatter_m` is the
//! only signal a consumer has that it did. What the gate bounds is the
//! displacement, never the path: the 2 mm circle above has a 4 mm diameter, so
//! its samples reach **4.000 mm** from the window's anchor — well outside the
//! 2.5 mm half-radius — and its published point sits **1.817 / 1.990 /
//! 1.994 mm** from the nearest sample at 10 / 100 / 500 mm/s, with
//! `scatter_m` = **1.992 / 2.000 / 2.000 mm**. That is the number carried into
//! σ_gt.
//!
//! Nor is the effect confined to a small circle. A 2.5 mm-radius ring centred
//! 2.5 mm from the anchor and traced in the **x–z** plane — so it climbs as
//! well as turns — has samples reaching a full `radius_m` from the anchor, and
//! still publishes **one 300-sample point whose centroid is 2.500 mm from
//! every sample**, with `scatter_m` = 2.500 mm. `scatter_m` is an RMS distance
//! to the centroid, so it can never be smaller than the distance to the
//! nearest sample.
//!
//! Choose `radius_m` accordingly: it must exceed the tracking jitter of a
//! genuine dwell — by enough that a dwell's *first-to-last* excursion stays
//! inside half of it — and stay below the closest spacing of the intended
//! sampling plan. **The dominant effect of getting that wrong is truncation,
//! not refusal**: a jittery dwell whose excursion approaches `radius_m/2` is
//! usually still published, from a later anchor, with fewer samples and a
//! shorter `duration_s` — which moves the centroid without saying so. Outright
//! refusal takes a larger jitter still. A radius-plus-duration dwell rule with
//! no displacement gate has the multiplication behaviour described above; that
//! is a property of the rule, and this module states which rule it implements
//! rather than claiming anything about rules it does not.
//!
//! # σ_gt composition — the load-bearing part
//!
//! Every emitted point carries `σ_gt` composed from three named components:
//!
//! - **tracking** — `√(scatter² + m̄²)`, where `scatter` is the dwell's
//!   positional RMS about its centroid and `m̄` is the mean of the samples'
//!   [`mean_marker_error`](RigidBodySample::mean_marker_error). The scatter
//!   is deliberately **not** reduced by `√n`: tracking error within a dwell
//!   is not assumed independent sample-to-sample, so the centroid is not
//!   credited with averaging it away.
//!
//!   **`mean_marker_error` is a proxy, not a tip σ.** It is the tracker's
//!   mean *marker* residual for the rigid body — a fit-quality number about
//!   the marker cloud, in metres, which this rule reuses as though it were a
//!   positional standard deviation of the tip. It is not that. In
//!   particular the tip sits at the end of a lever arm from the body origin
//!   — the artifact's own `‖tip_offset_m‖`, so the number is in front of the
//!   reader rather than assumed — and the body's *orientation* error is
//!   amplified into tip position by roughly that arm length, which **this
//!   term does not model at all**.
//!   - **pivot** — the artifact's RMS pivot residual, **which is a floor on
//!   the pivot contribution and not a bound on it.**
//!
//!   The residual measures how consistently the pivot samples fit; it does
//!   *not* bound how wrong the fitted tip offset is. So a
//!   near-degenerate but *accepted* artifact can drive a σ_gt that is an
//!   order of magnitude too small with nothing in the arithmetic saying so.
//!   The observability measure `λ_min` is therefore carried into the output
//!   header as
//!   [`rotation_spread`](PivotArtifactIdentity::rotation_spread), so a
//!   consumer can see it — this tool reports it and never acts on it.
//!   - **penetration** — taken from the validated characterisation selected by
//!   `[material].material_id`; the config carries no σ value. The measured
//!   material σ is copied into every point and format-2 material identity.
//!
//! Composition rule: **sum in quadrature**,
//! `σ_gt = √(tracking² + pivot² + penetration²)`. Under the same stated model the tracking
//! sub-components (dwell scatter, marker residual) are composed in
//! quadrature too.
//!
//! Taking the two caveats above together: the composed σ_gt is honest about
//! *what it composed*, and every component is carried named into the output
//! so none of it is opaque — but it is a **lower bound** on the true
//! ground-truth uncertainty, not an estimate of it, for as long as the pivot
//! term is a residual and the tracking term is a marker-fit proxy.
//! An accuracy claim smaller than its own ground-truth uncertainty is not a claim;
//! a consumer must therefore read
//! `rotation_spread` alongside σ_gt rather than σ_gt alone.
//!
//! # The stratified plan
//!
//! The default plan covers ~200 points per pass: a stratified grid over the bed plus
//! deliberate clusters on the hard cases. The plan is declared in config —
//! a `rows × cols` grid over a configured bed extent with a per-cell target,
//! plus named cluster regions — and is **reproducible from config**, not
//! hardcoded. Stratum assignment is by the point's `(x, y)`:
//!
//! - cluster regions are checked first, in declaration order (a cluster is
//!   a deliberate oversampling *within* the bed, so it wins over the grid
//!   cell beneath it);
//! - otherwise the grid cell containing the point. **This is an interval
//!   convention with computable endpoints, not a division.** Cell `k`
//!   (`0 ≤ k < count`) is `[b(k), b(k+1))`, closed at the top for the last
//!   cell, where the boundary is
//!
//!   ```text
//!   b(k) = min + (max − min) * k / count
//!   ```
//!
//!   evaluated in `f64` in exactly that association whenever the intermediate
//!   product is finite. If multiplying the span by `k` would overflow, the
//!   equivalent fraction is formed first to keep the boundary finite. The
//!   assigned cell is
//!   the **largest `k` with `b(k) ≤ v`**, found by binary search rather than
//!   by dividing; `b` is non-decreasing in `k` because every operation in it
//!   is monotone in `k`, so the search is well defined. Columns index `x`,
//!   rows index `y`, and `b(0) = min`, so every point the extent test
//!   admitted lands in a cell.
//!
//!   The consequence, and the reason the rule is written this way: a point
//!   sitting **exactly on** `b(k)` lands in cell `k` — the upper cell —
//!   wherever `b` is **strictly** increasing, because the comparison is
//!   against the very `f64` the boundary is defined to be. `b` is only
//!   guaranteed *non-decreasing*, and where consecutive boundaries collide the
//!   collided cells are empty and the search returns the highest of them: on
//!   `x ∈ [1e10, 1e10 + 1e-6]` with 1000 columns — a config the validator
//!   accepts, since the extent is finite and non-empty — the per-cell width is
//!   far below one ULP of the origin and 998 of the 1000 boundaries do not
//!   land in their own cell. Equivalently: **the guarantee holds for every bed
//!   whose per-cell width exceeds one ULP of its boundary values**, which is
//!   every physically plausible bed and is not a claim about all of them. The previous rule,
//!   `⌊(v − min)/width⌋` with `width = (max − min)/count`, did not have that
//!   property: it is arithmetic on `f64`, and the **origin** participates
//!   through `v − min`, so a dyadic width is not enough. Under it,
//!   `x ∈ [0.4, 2.4]` with 2 columns — width exactly 1.0, the same width and
//!   column count as this crate's own test fixture — put the interior
//!   boundary `1.4` in column **0**, and on `x ∈ [1.83, 3.785]` with 13
//!   columns it misplaced **5 of the 12** interior boundaries (`b(1)`,
//!   `b(2)`, `b(4)`, `b(7)`, `b(9)`), each into its lower neighbour. Both
//!   beds are pinned by tests, and both tests use a non-zero origin, because
//!   a bed at the origin cannot see the defect.
//!
//!   **What this does *not* claim:** that `b(k)` equals the real midpoint of
//!   the extent. It is an `f64` computation and need not. Measured on the
//!   three same-width, 2-column beds the tests use, `b(1)` is bit-equal to
//!   the decimal `1.4` on `[0.4, 2.4]` and to `1.1` on `[0.1, 2.1]`, but on
//!   `[0.3, 2.3]` it is **one ULP below** `1.3`. The guarantee is the
//!   convention — a point at `b(k)` is in cell `k`, and the assignment is
//!   monotone in `v` — not the location of `b(k)` to the last bit. Both
//!   neighbouring cells are planned strata in any case, so a point within
//!   one ULP of a boundary is credited to a neighbour and nothing is lost or
//!   unplanned;
//! - otherwise the point is **unplanned** — reported as such, never
//!   dropped. The plan is a plan, not a filter: capture is never rejected
//!   for deviating from it; the deviation is what gets reported.

use std::io::{self, Read, Write};
use std::path::Path;

use auga_core::ground_truth::{
    Characterisation, ClusterPlan, ConfigEcho, CoverageRow, DwellEcho, DwellStats, GridPlan,
    GroundTruthFile, GroundTruthHeader, GtPoint, MaterialIdentity, OUTPUT_FORMAT_VERSION,
    PivotArtifactIdentity, PlanEcho, ProtocolIdentity, SigmaComponents,
};
use auga_core::{BodyId, RigidBodySample, Timestamp};
use auga_io::session::SessionReplayer;
use serde::{Deserialize, Serialize};

use crate::calibrate::{bodies_present, body_samples};
use crate::pivot_artifact::{ArtifactError, PivotArtifact, session_identity};

/// Maximum planned grid cells. The shipped plans found in assets, docs,
/// examples and tests are at most 2×2; 10,000 cells leaves room for finer
/// plans while bounding the coverage vector and its per-point label lookup.
const MAX_GRID_CELLS: u32 = 10_000;

/// Largest capture config [`CaptureConfig::load`] reads, bytes.
pub const MAX_CAPTURE_CONFIG_BYTES: usize = 1024 * 1024;

/// The fraction of `dwell.radius_m` a candidate's **net displacement** —
/// anchor position to last-sample position — may reach and still be
/// accepted as a contact.
///
/// Derived rather than configured, deliberately: it refines the meaning of
/// `radius_m` rather than adding an independent knob, and a knob is
/// something a capture could be widened until the sweep behaviour came
/// back. Two properties follow directly from the value being `0.5`, and
/// both are stated in the module docs and pinned by tests:
///
/// - any trajectory confined to a ball of radius `radius_m / 4` is accepted
///   by this gate, whatever path it takes inside that ball, because its
///   net displacement cannot exceed the ball's diameter;
/// - a uniformly-sampled straight traverse is refused for every candidate
///   window of three or more samples **that closed because the tip left the
///   anchor's ball**. That premise is load-bearing and is not a formality: a
///   window closed by an occlusion gap, or by the trajectory ending, is
///   outside it and can publish. The module docs measure a dragged wand
///   chopped by ordinary occlusions publishing ten points.
pub const MAX_NET_DISPLACEMENT_FRACTION: f64 = 0.5;

/// The largest threshold, in nanoseconds, [`CaptureConfig::parse`] will
/// accept for `min_duration_s` or `max_gap_s`.
///
/// `2⁵³` ns ≈ 104 days. Above it `i64 as f64` is itself lossy —
/// [`auga_core::Duration::as_secs_f64`] documents exactly that — so a
/// threshold there could not be reproduced from the value echoed into the
/// output header. Refused by name rather than clamped.
const MAX_THRESHOLD_NS: f64 = 9_007_199_254_740_992.0;

// Errors

/// Why a ground-truth capture produced no output. Every refusal is named.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum CaptureError {
    /// The capture config file could not be read.
    #[error("cannot read capture config {path}: {message}")]
    ConfigRead {
        /// The path that failed.
        path: String,
        /// The underlying I/O error.
        message: String,
    },
    /// The capture config is not the TOML this tool defines.
    #[error("invalid capture config {path}: {message}")]
    ConfigParse {
        /// The path that failed.
        path: String,
        /// The TOML error.
        message: String,
    },
    /// A non-σ config field violates its stated bound.
    #[error("invalid capture config {path}: {field}: {reason}")]
    ConfigInvalid {
        /// The path that failed.
        path: String,
        /// The offending field, TOML-path style.
        field: String,
        /// Which bound failed.
        reason: String,
    },
    /// A dwell's components compose a σ_gt above `f64::MAX`: the point
    /// has no representable uncertainty, so the capture publishes no file
    /// rather than a point with `σ_gt = inf`.
    #[error(
        "refused: the dwell starting at {t_start_ns} ns composes a non-finite \
         σ_gt (its scatter, marker residual, pivot RMS and penetration σ \
         overflow in quadrature)"
    )]
    SigmaNotFinite {
        /// The dwell's first sample stamp, nanoseconds.
        t_start_ns: i64,
    },
    /// The pivot artifact was refused (missing, tampered, unknown version).
    #[error(transparent)]
    Artifact(#[from] ArtifactError),
    /// The session file could not be read.
    #[error("cannot read session {path}: {message}")]
    SessionRead {
        /// The path that failed.
        path: String,
        /// The underlying I/O error.
        message: String,
    },
    /// The session bytes are not a valid `AUGASES` container.
    #[error("invalid session {path}: {message}")]
    SessionFormat {
        /// The path that failed.
        path: String,
        /// The container error.
        message: String,
    },
    /// The session replays no pose sample for the artifact's wand body.
    #[error(
        "body {body} (the pivot artifact's wand body) has no pose samples \
         in this session (bodies present: {seen})"
    )]
    BodyNotFound {
        /// The body the artifact calibrated.
        body: u32,
        /// Comma-separated ids of the bodies that do appear, or `"none"`;
        /// at most 32 ids, then `…`.
        seen: String,
    },
    /// A wand sample carries a non-finite position or an invalid marker
    /// residual; nothing is composed from data that is not a measurement.
    #[error(
        "refused: wand sample {index} carries a non-finite tip position or \
         a non-finite/negative mean marker error"
    )]
    InvalidSample {
        /// Zero-based index of the offending sample (in wand-sample order).
        index: usize,
    },
    /// The wand's tip trajectory is not non-decreasing in time.
    ///
    /// [`RigidBodySample::stamp`] is a clock-corrected per-sample field;
    /// nothing in the container, codec, recorder or replayer constrains it
    /// to agree with the record order the container is sorted by, so a
    /// clock correction — of one sample, of a run of samples, or of one of
    /// two interleaved sources — can present the samples out of order.
    /// [`detect_dwells`] scans in the order it is given and would silently
    /// drop, truncate or **duplicate** contacts; this refusal is why it
    /// never sees such a trajectory on the capture path.
    #[error(
        "refused: wand sample {index} is stamped {stamp_ns} ns, before its \
         predecessor's {previous_ns} ns — the tip trajectory must be \
         non-decreasing in time, and this session's per-sample stamps are \
         not; sort the samples by stamp, or fix the clock correction that \
         reordered them, before capturing ground truth"
    )]
    NonMonotonicTrajectory {
        /// Zero-based index of the out-of-order sample (in wand-sample
        /// order), so the offending record can be found in the session.
        index: usize,
        /// The preceding sample's stamp, nanoseconds.
        previous_ns: i64,
        /// The offending sample's stamp, nanoseconds — strictly less than
        /// `previous_ns`; equal stamps are permitted.
        stamp_ns: i64,
    },
    /// A wand pose's corrected stamp disagrees with the observation record.
    #[error("pose sample stamp differs from containing corrected observation")]
    ObservationStampMismatch,
    /// The allocator could not hold a session-sized working set.
    #[error("refused: cannot allocate {count} {what}")]
    AllocationFailed {
        /// What was being allocated.
        what: &'static str,
        /// How many elements were requested.
        count: usize,
    },
    /// The output could not be serialised or written.
    #[error("cannot write ground-truth output {path}: {message}")]
    OutputWrite {
        /// The path that failed.
        path: String,
        /// The underlying error.
        message: String,
    },
}

// Config: raw (serde) → validated

/// Unknown keys are refused: a typo must not silently drop a bound.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawCaptureConfig {
    dwell: RawDwellConfig,
    material: RawMaterialConfig,
    plan: RawPlanConfig,
}

/// Raw `[dwell]` section; every field required, no defaults that could
/// silently loosen the dwell definition.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawDwellConfig {
    radius_m: f64,
    min_duration_s: f64,
    min_samples: usize,
    max_gap_s: f64,
}

/// Raw `[material]` section identifying a validated characterisation.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawMaterialConfig {
    characterisation: String,
    material_id: String,
}

/// Raw `[plan]` section.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawPlanConfig {
    grid: GridPlan,
    #[serde(default)]
    cluster: Vec<ClusterPlan>,
}

//The output header echoes authored dwell values; derived nanosecond
//thresholds are not serialized.
#[derive(Debug, Clone, PartialEq)]
pub struct CaptureConfig {
    /// The dwell definition.
    pub dwell: DwellConfig,
    /// Validated protocol and material identity loaded from characterisation.
    pub material: CapturedMaterial,
    /// The stratified sampling plan.
    pub plan: PlanConfig,
}

/// The validated dwell definition (module docs for the exact semantics).
///
/// The two `_s` fields are the values the config author wrote and are what
/// the output header echoes; the two `_ns` fields are what
/// [`detect_dwells`] actually compares, resolved once here so no conversion
/// happens per sample. Build one with [`DwellConfig::resolve`] — a
/// hand-built literal can put the pair out of agreement, and nothing
/// downstream re-checks it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DwellConfig {
    /// Radius about the anchor sample within which the tip counts as
    /// stationary, metres. Explicitly positive.
    pub radius_m: f64,
    /// Minimum dwell duration `t_last − t_first`, seconds, as authored.
    /// Explicitly positive.
    pub min_duration_s: f64,
    /// Minimum number of samples in an accepted dwell, ≥ 1.
    pub min_samples: usize,
    /// Largest permissible timestamp gap between consecutive samples of one
    /// dwell, seconds, as authored; a larger gap (occlusion) always splits.
    /// Explicitly positive.
    pub max_gap_s: f64,
    /// [`Self::min_duration_s`] in whole nanoseconds — the value compared.
    /// `round(min_duration_s × 10⁹)`, ties **up** (module docs).
    pub min_duration_ns: i64,
    /// [`Self::max_gap_s`] in whole nanoseconds — the value compared.
    /// `round(max_gap_s × 10⁹)`, ties **down** (module docs).
    pub max_gap_ns: i64,
}

/// Which way a threshold that lands exactly halfway between two whole
/// nanoseconds is resolved. The two comparisons want opposite ties, and
/// both ties refuse more rather than less (module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tie {
    /// `max_gap_s`: the smaller threshold, so the gap comparison (`>`)
    /// splits at the tie rather than bridging it.
    Down,
    /// `min_duration_s`: the larger threshold, so the duration comparison
    /// (`>=`) rejects at the tie rather than admitting it.
    Up,
}

/// A positive-seconds threshold as whole nanoseconds, or `None` if it is
/// not finite, rounds below 1 ns, or exceeds [`MAX_THRESHOLD_NS`].
///
/// The rounding is to nearest, which is what recovers the decimal the
/// config author wrote; `tie` decides only the exact half-nanosecond case.
/// See the module docs for the measurement behind that choice.
fn threshold_ns(seconds: f64, tie: Tie) -> Option<i64> {
    let scaled = seconds * 1e9;
    if !scaled.is_finite() {
        return None;
    }
    let rounded = scaled.round();
    // `f64::round` is half-away-from-zero, i.e. half-up for a positive
    // threshold; `rounded - scaled == 0.5` identifies exactly that tie.
    let ns = if tie == Tie::Down && rounded - scaled == 0.5 {
        rounded - 1.0
    } else {
        rounded
    };
    if !(1.0..=MAX_THRESHOLD_NS).contains(&ns) {
        return None;
    }
    #[allow(
        clippy::cast_possible_truncation,
        reason = "range-checked against MAX_THRESHOLD_NS = 2^53 immediately above"
    )]
    Some(ns as i64)
}

/// Characterisation material values selected by capture config.
#[derive(Debug, Clone, PartialEq)]
pub struct CapturedMaterial {
    /// Protocol identity.
    pub protocol_identity: ProtocolIdentity,
    /// Material identity and measured σ.
    pub identity: MaterialIdentity,
}

/// The validated stratified plan.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PlanConfig {
    /// The grid stratum family over the bed extent.
    pub grid: GridPlan,
    /// Named cluster regions, checked before the grid in declaration order.
    pub cluster: Vec<ClusterPlan>,
}

impl DwellConfig {
    /// Validates the four authored `[dwell]` values and resolves the two
    /// time thresholds to the whole nanoseconds [`detect_dwells`] compares.
    ///
    /// This is the only constructor the tool uses, so the `_s` and `_ns`
    /// fields cannot disagree on any path the CLI takes.
    ///
    /// # Errors
    ///
    /// `(field, reason)` — the offending field TOML-path style and which
    /// bound it missed. [`CaptureConfig::parse`] renders the pair as
    /// [`CaptureError::ConfigInvalid`].
    pub fn resolve(
        radius_m: f64,
        min_duration_s: f64,
        min_samples: usize,
        max_gap_s: f64,
    ) -> Result<Self, (&'static str, String)> {
        let positive = |field: &'static str, value: f64| {
            if value.is_finite() && value > 0.0 {
                Ok(value)
            } else {
                Err((field, format!("{value} must be a positive finite number")))
            }
        };
        let radius_m = positive("dwell.radius_m", radius_m)?;
        let min_duration_s = positive("dwell.min_duration_s", min_duration_s)?;
        let max_gap_s = positive("dwell.max_gap_s", max_gap_s)?;
        if min_samples < 1 {
            return Err(("dwell.min_samples", "must be at least 1".to_owned()));
        }
        let unresolvable = |value: f64| {
            format!(
                "{value} s does not resolve to a whole number of nanoseconds in \
                 1..=2^53 (~104 days): session instants are i64 nanoseconds, so a \
                 threshold rounding below 1 ns has nothing to compare against, and \
                 one above 2^53 ns cannot be recovered from the seconds value the \
                 output header echoes"
            )
        };
        let min_duration_ns = threshold_ns(min_duration_s, Tie::Up)
            .ok_or_else(|| ("dwell.min_duration_s", unresolvable(min_duration_s)))?;
        let max_gap_ns = threshold_ns(max_gap_s, Tie::Down)
            .ok_or_else(|| ("dwell.max_gap_s", unresolvable(max_gap_s)))?;
        Ok(Self {
            radius_m,
            min_duration_s,
            min_samples,
            max_gap_s,
            min_duration_ns,
            max_gap_ns,
        })
    }
}

impl CaptureConfig {
    /// Parses and validates a capture config from TOML text.
    ///
    /// # Errors
    ///
    /// [`CaptureError::ConfigParse`] for malformed TOML or unknown keys;
    /// [`CaptureError::ConfigRead`] for unreadable characterisation;
    /// [`CaptureError::ConfigInvalid`] for invalid material or config values.
    pub fn parse(text: &str, path: &Path) -> Result<Self, CaptureError> {
        let path_str = path.display().to_string();
        let parsed: toml::Value = toml::from_str(text).map_err(|e| CaptureError::ConfigParse {
            path: path_str.clone(),
            message: e.to_string(),
        })?;
        if parsed
            .get("sigma")
            .and_then(toml::Value::as_table)
            .is_some_and(|sigma| sigma.contains_key("penetration_m"))
        {
            return Err(CaptureError::ConfigParse {
                path: path_str,
                message:
                    "unknown key `sigma.penetration_m`; σ must come from material characterisation"
                        .to_owned(),
            });
        }
        let raw: RawCaptureConfig = parsed.try_into().map_err(|e| CaptureError::ConfigParse {
            path: path_str.clone(),
            message: e.to_string(),
        })?;

        let characterisation_path = Path::new(&raw.material.characterisation);
        let characterisation_path = if characterisation_path.is_absolute() {
            characterisation_path.to_path_buf()
        } else {
            path.parent()
                .unwrap_or_else(|| Path::new("."))
                .join(characterisation_path)
        };
        let characterisation_text = read_characterisation(&characterisation_path)?;
        let characterisation =
            Characterisation::parse(&characterisation_text).map_err(|error| {
                CaptureError::ConfigInvalid {
                    path: path_str.clone(),
                    field: "material.characterisation".to_owned(),
                    reason: error.to_string(),
                }
            })?;
        let material = characterisation
            .materials
            .iter()
            .find(|item| item.material_id == raw.material.material_id)
            .ok_or_else(|| CaptureError::ConfigInvalid {
                path: path_str.clone(),
                field: "material.material_id".to_owned(),
                reason: format!("unknown material `{}`", raw.material.material_id),
            })?;
        let (protocol_identity, characterisation_hash) =
            characterisation
                .hashes()
                .map_err(|error| CaptureError::ConfigInvalid {
                    path: path_str.clone(),
                    field: "material.characterisation".to_owned(),
                    reason: error.to_string(),
                })?;

        let invalid = |field: &str, reason: String| CaptureError::ConfigInvalid {
            path: path_str.clone(),
            field: field.to_owned(),
            reason,
        };
        let dwell = DwellConfig::resolve(
            raw.dwell.radius_m,
            raw.dwell.min_duration_s,
            raw.dwell.min_samples,
            raw.dwell.max_gap_s,
        )
        .map_err(|(field, reason)| invalid(field, reason))?;

        let extent = |prefix: &str, x0: f64, x1: f64, y0: f64, y1: f64| {
            if !(x0.is_finite() && x1.is_finite() && y0.is_finite() && y1.is_finite()) {
                return Err(invalid(prefix, "extent bounds must be finite".to_owned()));
            }
            if x1 <= x0 || y1 <= y0 {
                return Err(invalid(
                    prefix,
                    format!("extent must be non-empty (x {x0}..{x1}, y {y0}..{y1})"),
                ));
            }
            if !(x1 - x0).is_finite() || !(y1 - y0).is_finite() {
                return Err(invalid(prefix, "extent spans must be finite".to_owned()));
            }
            Ok(())
        };
        let grid = raw.plan.grid;
        extent(
            "plan.grid",
            grid.x_min_m,
            grid.x_max_m,
            grid.y_min_m,
            grid.y_max_m,
        )?;
        if grid.rows < 1 || grid.cols < 1 {
            return Err(invalid(
                "plan.grid",
                format!(
                    "rows ({}) and cols ({}) must be at least 1",
                    grid.rows, grid.cols
                ),
            ));
        }
        if grid.rows > MAX_GRID_CELLS
            || grid.cols > MAX_GRID_CELLS
            || grid
                .rows
                .checked_mul(grid.cols)
                .is_none_or(|cells| cells > MAX_GRID_CELLS)
        {
            return Err(invalid(
                "plan.grid",
                format!(
                    "rows ({}) × cols ({}) must not exceed {MAX_GRID_CELLS} total cells",
                    grid.rows, grid.cols
                ),
            ));
        }
        let mut labels = std::collections::BTreeSet::new();
        for cluster in &raw.plan.cluster {
            if cluster.label.is_empty() {
                return Err(invalid(
                    "plan.cluster.label",
                    "must not be empty".to_owned(),
                ));
            }
            if !labels.insert(cluster.label.clone()) {
                return Err(invalid(
                    "plan.cluster.label",
                    format!("duplicate cluster label `{}`", cluster.label),
                ));
            }
            extent(
                "plan.cluster",
                cluster.x_min_m,
                cluster.x_max_m,
                cluster.y_min_m,
                cluster.y_max_m,
            )?;
        }

        Ok(Self {
            dwell,
            material: CapturedMaterial {
                protocol_identity,
                identity: MaterialIdentity {
                    material_id: material.material_id.clone(),
                    penetration_sigma_m: material.penetration_sigma_m,
                    maturity: material.maturity,
                    characterisation_hash,
                },
            },
            plan: PlanConfig {
                grid,
                cluster: raw.plan.cluster,
            },
        })
    }

    /// Reads and validates a capture config file.
    ///
    /// # Errors
    ///
    /// [`CaptureError::ConfigRead`] if the file cannot be read or exceeds
    /// [`MAX_CAPTURE_CONFIG_BYTES`], plus everything [`Self::parse`] refuses.
    pub fn load(path: &Path) -> Result<Self, CaptureError> {
        let read_error = |message: String| CaptureError::ConfigRead {
            path: path.display().to_string(),
            message,
        };
        let limit = u64::try_from(MAX_CAPTURE_CONFIG_BYTES)
            .map_err(|_| read_error("read limit overflow".to_owned()))?
            .saturating_add(1);
        let mut text = String::new();
        std::fs::File::open(path)
            .and_then(|file| file.take(limit).read_to_string(&mut text))
            .map_err(|e| read_error(e.to_string()))?;
        if text.len() > MAX_CAPTURE_CONFIG_BYTES {
            return Err(read_error(format!(
                "config exceeds the {MAX_CAPTURE_CONFIG_BYTES}-byte limit"
            )));
        }
        Self::parse(&text, path)
    }
}

fn read_characterisation(path: &Path) -> Result<String, CaptureError> {
    let path_string = path.display().to_string();
    let limit = u64::try_from(auga_core::ground_truth::MAX_CHARACTERISATION_BYTES)
        .map_err(|_| CaptureError::ConfigRead {
            path: path_string.clone(),
            message: "read limit overflow".to_owned(),
        })?
        .saturating_add(1);
    let mut text = String::new();
    std::fs::File::open(path)
        .and_then(|file| file.take(limit).read_to_string(&mut text))
        .map_err(|error| CaptureError::ConfigRead {
            path: path_string.clone(),
            message: error.to_string(),
        })?;
    if text.len() > auga_core::ground_truth::MAX_CHARACTERISATION_BYTES {
        return Err(CaptureError::ConfigRead {
            path: path_string,
            message: format!(
                "characterisation exceeds the {}-byte limit",
                auga_core::ground_truth::MAX_CHARACTERISATION_BYTES
            ),
        });
    }
    Ok(text)
}

// Tip trajectory

/// One tip sample: the wand tip position `R·p + t` at a tracked instant.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TipSample {
    /// The sample instant on the session timeline.
    pub stamp: Timestamp,
    /// Tip position in the mocap/world frame, metres.
    pub position_m: [f64; 3],
    /// The tracker's mean marker residual for this sample, metres.
    pub mean_marker_error: f64,
}

/// Extracts the wand tip trajectory from a replayed session: for every
/// [`RigidBodySample`] of `body`, the tip position `R·p + t` with `p` =
/// `tip_offset_m` (body frame). Samples arrive in the container's canonical
/// (time-sorted) order.
///
/// # What this refuses, and why it is refused *here*
///
/// The container orders and re-verifies records by
/// `(record stamp, source_id, seq)`, but the value read out of each payload
/// is [`RigidBodySample::stamp`] — a separate, clock-corrected per-sample
/// field. No code in the container, codec, recorder or replayer compares
/// the two, so the sequence this function returns is **not** guaranteed
/// monotone by anything upstream. [`detect_dwells`] requires it to be, and
/// cannot detect a violation from inside its own scan. Its gap comparison is
/// **one-sided** — `gap.as_nanos() > config.max_gap_ns` — so an inversion is
/// computed and compared like any other gap and simply *passes*: a backwards
/// step presents as a negative `gap`, and a negative number is not greater
/// than a positive threshold. Measured on the displaced-last-sample fixture
/// below, the loop computes `gap(58 → 59) = −1 000 000 ns` and admits it, and
/// the displaced stamp then reaches the window's statistics and puts a wrong
/// `t_end_ns` into the output file. Adding a negative-gap break inside the
/// loop would only **truncate** the window; it would not report that the
/// session's stamps are out of order, which is the thing a caller needs to
/// know.
///
/// So the check is here, beside the finiteness check, on the whole
/// trajectory: **a stamp strictly below its predecessor's is refused by
/// name** ([`CaptureError::NonMonotonicTrajectory`]), whatever produced it
/// — one displaced sample, a whole run displaced by a clock correction, or
/// two sources of the same body interleaving into an order neither source
/// had. Equal stamps are permitted; only a strict inversion is refused.
/// A caller whose data is legitimately out of order must sort by `stamp`
/// before capturing; interleaving two sources is a way to lose the order,
/// not a way to keep it.
///
/// # Errors
///
/// [`CaptureError::BodyNotFound`] when the session has no pose samples for
/// `body` (naming the bodies that do appear);
/// [`CaptureError::InvalidSample`] for a non-finite tip position or a
/// non-finite/negative marker residual;
/// [`CaptureError::NonMonotonicTrajectory`] for a stamp inversion;
/// [`CaptureError::ObservationStampMismatch`] for a pose sample whose stamp
/// differs from its containing record's;
/// [`CaptureError::AllocationFailed`] when the allocator cannot hold the
/// trajectory.
pub fn tip_trajectory(
    replayer: &SessionReplayer,
    body: BodyId,
    tip_offset_m: [f64; 3],
) -> Result<Vec<TipSample>, CaptureError> {
    let samples = body_samples(replayer, body).count();
    if samples == 0 {
        return Err(CaptureError::BodyNotFound {
            body: body.get(),
            seen: bodies_present(replayer),
        });
    }
    let mut tips = Vec::new();
    tips.try_reserve_exact(samples)
        .map_err(|_| CaptureError::AllocationFailed {
            what: "wand tip sample(s)",
            count: samples,
        })?;
    let mut stamp_mismatch = false;
    for (record_stamp, sample) in body_samples(replayer, body) {
        stamp_mismatch |= sample.stamp != record_stamp;
        tips.push(tip_of(sample, tip_offset_m));
    }
    let mut previous: Option<Timestamp> = None;
    for (index, tip) in tips.iter().enumerate() {
        let finite = tip.position_m.iter().all(|x| x.is_finite());
        if !finite || !tip.mean_marker_error.is_finite() || tip.mean_marker_error < 0.0 {
            return Err(CaptureError::InvalidSample { index });
        }
        if let Some(previous) = previous
            && tip.stamp < previous
        {
            return Err(CaptureError::NonMonotonicTrajectory {
                index,
                previous_ns: previous.as_nanos(),
                stamp_ns: tip.stamp.as_nanos(),
            });
        }
        previous = Some(tip.stamp);
    }
    if stamp_mismatch {
        return Err(CaptureError::ObservationStampMismatch);
    }
    Ok(tips)
}

/// The tip sample of one rigid-body sample: `R·p + t`.
fn tip_of(sample: &RigidBodySample, tip_offset_m: [f64; 3]) -> TipSample {
    TipSample {
        stamp: sample.stamp,
        position_m: sample.pose.transform_point(tip_offset_m),
        mean_marker_error: sample.mean_marker_error,
    }
}

// Dwell detection

/// One detected dwell: a contact point candidate with its statistics.
#[derive(Debug, Clone, PartialEq)]
pub struct Dwell {
    /// Centroid of the dwell's tip samples — the contact point, metres.
    pub centroid_m: [f64; 3],
    /// Number of samples in the dwell.
    pub samples: usize,
    /// First sample instant.
    pub t_start: Timestamp,
    /// Last sample instant.
    pub t_end: Timestamp,
    /// `t_end − t_start` in nanoseconds.
    ///
    /// Carried rather than recomputed: [`detect_dwells`] obtained it from
    /// [`Timestamp::checked_duration_since`] before accepting the window,
    /// and refuses the window when that returns `None`, so this field's
    /// existence is the proof that the span is representable. Nothing
    /// downstream needs a fallback for an unrepresentable duration, because
    /// no such dwell is ever constructed.
    pub duration_ns: i64,
    /// RMS distance of the samples from the centroid, metres.
    pub scatter_m: f64,
    /// Mean of the samples' tracker marker residuals, metres.
    pub mean_marker_error_m: f64,
}

/// Detects dwells over a time-ordered tip trajectory (module docs for the
/// exact anchor/gap/acceptance rule). Pure and deterministic.
///
/// # Preconditions
///
/// `samples` must be **non-decreasing in `stamp`**, and `config` must have
/// come from [`DwellConfig::resolve`] so its `_ns` thresholds agree with its
/// `_s` ones.
///
/// **On the capture path both are contracts, not hazards.**
/// [`tip_trajectory`] is the only producer of a trajectory here and it
/// refuses a stamp inversion by name
/// ([`CaptureError::NonMonotonicTrajectory`]) — one displaced sample, a
/// displaced run, or two interleaved sources alike — and
/// [`CaptureConfig::parse`] is the only producer of a config. This function
/// is `pub`, so a direct caller can still hand it either; it does not
/// re-check, and what it does with an unordered trajectory is **not
/// characterised**. Sort by `stamp` first.
///
/// ## What an unrepresentable span does
///
/// [`Timestamp::checked_duration_since`] is a `checked_sub` on `i64`
/// nanoseconds. A backwards step inside `i64` yields `Some(negative)`; a
/// span too large for `i64` yields `None`. **`None` fails both gates**: the
/// gap gate closes the candidate, and the duration gate refuses it.
///
/// Refusing is not dropping. The scan re-anchors as it does after any
/// refusal, so a run whose *whole* extent overflows still publishes the
/// longest sub-window that does not: measured on 1101 samples 9 × 10¹⁵ ns
/// apart, spanning 9.9 × 10¹⁸ ns, the published point has **1025** samples
/// and a finite `duration_ns` of 9.216 × 10¹⁸ instead of 1101 samples and
/// `inf`. Since [`CaptureConfig::parse`] caps both thresholds at `2⁵³` ns,
/// reaching the overflow at all needs more than 1024 samples at near-maximal
/// spacing; a two-sample window can never do it.
///
/// An accepted window whose centroid, mean marker residual or scatter is not
/// finite has no representable statistics: it publishes no dwell, and the
/// scan continues after it as it does after a published one.
///
/// # Complexity
///
/// O(n²) worst case: a failed candidate re-anchors at `anchor + 1` rather
/// than skipping the window, which is what lets a genuine dwell hidden
/// behind a moving lead-in still be found. The pathological case is a long
/// run that never satisfies the duration gate: every candidate is rescanned
/// from the next sample. No wall-clock figure is quoted here because it is
/// not reproducible from the parameters alone — it depends on the host and
/// the build profile, and repeated measurement of n = 20 000 under such a
/// config has returned a different figure each time it has been tried. This
/// is an offline CLI path, not a real-time one.
///
/// # Errors
///
/// [`CaptureError::AllocationFailed`] when the allocator cannot hold the
/// detected dwells.
pub fn detect_dwells(
    samples: &[TipSample],
    config: &DwellConfig,
) -> Result<Vec<Dwell>, CaptureError> {
    let mut dwells = Vec::new();
    let n = samples.len();
    let max_net_displacement_m = config.radius_m * MAX_NET_DISPLACEMENT_FRACTION;
    let mut anchor = 0;
    while anchor < n {
        let mut end = anchor;
        while end + 1 < n {
            let next = &samples[end + 1];
            // `None` — a span too large for `i64` — is not within any
            // bound, so it closes the candidate like an over-long gap.
            let Some(gap) = next.stamp.checked_duration_since(samples[end].stamp) else {
                break;
            };
            if gap.as_nanos() > config.max_gap_ns {
                break; // an occlusion gap always splits — never bridged
            }
            if distance(next.position_m, samples[anchor].position_m) > config.radius_m {
                break;
            }
            end += 1;
        }
        let count = end - anchor + 1;
        // The tip's net displacement over the window — anchor position to
        // last-sample position. Distinct from the scatter, which measures
        // spread about the centroid and is blind to a systematic traverse.
        let net_displacement_m = distance(samples[end].position_m, samples[anchor].position_m);
        // `None` — an unrepresentable span — fails the duration gate rather
        // than passing it, so no dwell is ever built from one.
        let accepted = samples[end]
            .stamp
            .checked_duration_since(samples[anchor].stamp)
            .map(auga_core::Duration::as_nanos)
            .filter(|duration_ns| {
                *duration_ns >= config.min_duration_ns
                    && count >= config.min_samples
                    && net_displacement_m <= max_net_displacement_m
            });
        if let Some(duration_ns) = accepted {
            if let Some(dwell) = dwell_of(&samples[anchor..=end], duration_ns) {
                dwells
                    .try_reserve(1)
                    .map_err(|_| CaptureError::AllocationFailed {
                        what: "dwell(s)",
                        count: dwells.len().saturating_add(1),
                    })?;
                dwells.push(dwell);
            }
            anchor = end + 1;
        } else {
            anchor += 1;
        }
    }
    Ok(dwells)
}

/// Euclidean distance between two points, metres.
fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    let squared = dx.mul_add(dx, dy.mul_add(dy, dz * dz));
    if squared.is_finite() && (squared > 0.0 || (dx == 0.0 && dy == 0.0 && dz == 0.0)) {
        squared.sqrt()
    } else {
        dx.hypot(dy).hypot(dz)
    }
}

/// The statistics of an accepted dwell window (non-empty by construction).
/// `duration_ns` is the span the caller already checked was representable.
fn dwell_of(window: &[TipSample], duration_ns: i64) -> Option<Dwell> {
    #[allow(
        clippy::cast_precision_loss,
        reason = "sample counts are far below 2^52"
    )]
    let n = window.len() as f64;
    let mut centroid = [0.0; 3];
    let mut mme = 0.0;
    for sample in window {
        for (c, p) in centroid.iter_mut().zip(sample.position_m) {
            *c += p;
        }
        mme += sample.mean_marker_error;
    }
    for (axis, mean) in centroid.iter_mut().enumerate() {
        if mean.is_finite() {
            *mean /= n;
        } else {
            // Preserve the historical sum/divide bits whenever its running
            // sum stays finite. If it overflows, scale by the largest
            // magnitude before summing so large finite coordinates retain a
            // representable mean.
            let scale = window
                .iter()
                .map(|sample| sample.position_m[axis].abs())
                .fold(0.0_f64, f64::max);
            *mean = if scale == 0.0 {
                0.0
            } else {
                let scaled_sum = window
                    .iter()
                    .map(|sample| sample.position_m[axis] / scale)
                    .sum::<f64>();
                (scaled_sum / n) * scale
            };
        }
    }
    if mme.is_finite() {
        mme /= n;
    } else {
        let scale = window
            .iter()
            .map(|sample| sample.mean_marker_error.abs())
            .fold(0.0_f64, f64::max);
        mme = if scale == 0.0 {
            0.0
        } else {
            (window
                .iter()
                .map(|sample| sample.mean_marker_error / scale)
                .sum::<f64>()
                / n)
                * scale
        };
    }
    let mut max_distance = 0.0_f64;
    for sample in window {
        let d = distance(sample.position_m, centroid);
        if !d.is_finite() {
            return None;
        }
        max_distance = max_distance.max(d);
    }
    let scatter_m = if max_distance == 0.0 {
        0.0
    } else {
        (window
            .iter()
            .map(|sample| {
                let d = distance(sample.position_m, centroid) / max_distance;
                d * d
            })
            .sum::<f64>()
            / n)
            .sqrt()
            * max_distance
    };
    if !centroid.iter().all(|v| v.is_finite()) || !mme.is_finite() || !scatter_m.is_finite() {
        return None;
    }
    Some(Dwell {
        centroid_m: centroid,
        samples: window.len(),
        t_start: window[0].stamp,
        t_end: window[window.len() - 1].stamp,
        duration_ns,
        scatter_m,
        mean_marker_error_m: mme,
    })
}

// σ_gt composition

/// Composes σ_gt from its named components by sum in quadrature (module
/// docs state the independence model this assumes). Returns the composed
/// σ_gt and the component breakdown.
///
/// The plain sum of squares is used whenever it neither overflows nor
/// underflows; otherwise the terms are combined with `hypot`, so finite
/// components whose squares overflow still compose a finite σ_gt when the
/// result is representable. A σ_gt above `f64::MAX` is `inf`;
/// [`capture_ground_truth`] refuses it
/// ([`CaptureError::SigmaNotFinite`]).
#[must_use]
pub fn compose_sigma(
    scatter_m: f64,
    mean_marker_error_m: f64,
    pivot_m: f64,
    penetration_m: f64,
) -> (f64, SigmaComponents) {
    let tracking_m = scatter_m.hypot(mean_marker_error_m);
    let squared = tracking_m * tracking_m + pivot_m * pivot_m + penetration_m * penetration_m;
    let all_zero = tracking_m == 0.0 && pivot_m == 0.0 && penetration_m == 0.0;
    let sigma_gt_m = if squared.is_finite() && (squared.is_normal() || all_zero) {
        squared.sqrt()
    } else {
        tracking_m.hypot(pivot_m).hypot(penetration_m)
    };
    (
        sigma_gt_m,
        SigmaComponents {
            scatter_m,
            mean_marker_error_m,
            tracking_m,
            pivot_m,
            penetration_m,
        },
    )
}

// Stratum assignment and coverage

/// A point's assigned stratum.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stratum {
    /// Inside a named cluster region (checked first, declaration order).
    Cluster(String),
    /// Inside grid cell (`row`, `col`) of the bed grid.
    Grid {
        /// Row index along `y`, `0..rows`.
        row: u32,
        /// Column index along `x`, `0..cols`.
        col: u32,
    },
    /// Matching no planned stratum — reported, never dropped.
    Unplanned,
}

impl Stratum {
    /// The stratum's stable output label: `cluster:<label>`,
    /// `grid:r<row>:c<col>`, or `unplanned`.
    #[must_use]
    pub fn label(&self) -> String {
        match self {
            Self::Cluster(label) => format!("cluster:{label}"),
            Self::Grid { row, col } => format!("grid:r{row}:c{col}"),
            Self::Unplanned => "unplanned".to_owned(),
        }
    }
}

#[must_use]
pub fn assign_stratum(plan: &PlanConfig, x: f64, y: f64) -> Stratum {
    for cluster in &plan.cluster {
        if in_extent(
            x,
            y,
            cluster.x_min_m,
            cluster.x_max_m,
            cluster.y_min_m,
            cluster.y_max_m,
        ) {
            return Stratum::Cluster(cluster.label.clone());
        }
    }
    let grid = &plan.grid;
    if in_extent(x, y, grid.x_min_m, grid.x_max_m, grid.y_min_m, grid.y_max_m) {
        let col = cell_index(x, grid.x_min_m, grid.x_max_m, grid.cols);
        let row = cell_index(y, grid.y_min_m, grid.y_max_m, grid.rows);
        return Stratum::Grid { row, col };
    }
    Stratum::Unplanned
}

/// Whether `(x, y)` lies in the closed rectangle.
fn in_extent(x: f64, y: f64, x0: f64, x1: f64, y0: f64, y1: f64) -> bool {
    x >= x0 && x <= x1 && y >= y0 && y <= y1
}

/// The `k`-th cell boundary of `count` equal cells over `[min, max]`:
/// `min + (max − min) · k / count`. Preserve that association when the
/// intermediate product stays finite; otherwise form the fraction first to
/// prevent overflow.
///
/// Non-decreasing in `k`, because every operation in it is monotone in `k`
/// and `max > min` is validated. `boundary(_, _, _, 0) == min` exactly.
fn cell_boundary(min: f64, max: f64, count: u32, k: u32) -> f64 {
    let span = max - min;
    let scaled = span * f64::from(k);
    let offset = if scaled.is_finite() {
        scaled / f64::from(count)
    } else {
        span * (f64::from(k) / f64::from(count))
    };
    min + offset
}

/// The cell index of `v` in `count` equal cells over `[min, max]`: the
/// largest `k` with [`cell_boundary`]`(k) ≤ v`, i.e. the half-open interval
/// convention `[b(k), b(k+1))` with the max edge belonging to the last
/// cell. Caller guarantees `min ≤ v ≤ max`.
///
/// A point exactly on `b(k)` therefore lands in cell `k` for **every**
/// origin and width — the comparison is against the very `f64` the boundary
/// is defined to be, so no rounding stands between them. The previous
/// `⌊(v − min)/width⌋` did not have that property (module docs).
///
/// Binary search rather than a scan: `count` is a `u32` from config, so a
/// linear walk would be unbounded work per point.
fn cell_index(v: f64, min: f64, max: f64, count: u32) -> u32 {
    // `count == 0` is refused by `CaptureConfig::parse` (`rows < 1 ||
    // cols < 1`) and `auga_cli` is bin-only, so this is defence rather than
    // a reachable branch — but it removes the `count - 1` underflow that
    // the previous body carried.
    if count <= 1 {
        return 0;
    }
    // Invariant: `b(lo) <= v`, which holds initially because `b(0) == min`
    // and the caller guarantees `min <= v`.
    let mut lo = 0u32;
    let mut hi = count - 1;
    while lo < hi {
        let mid = lo + (hi - lo).div_euclid(2) + 1;
        if cell_boundary(min, max, count, mid) <= v {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

/// Coverage against the plan over assigned strata: one row per planned
/// stratum (clusters in declaration order, then grid cells row-major),
/// target vs captured, plus the count of unplanned points — reported, not
/// dropped.
///
/// # Errors
///
/// [`CaptureError::AllocationFailed`] when the allocator cannot hold the
/// rows.
pub fn coverage(
    plan: &PlanConfig,
    assigned: &[Stratum],
) -> Result<(Vec<CoverageRow>, u32), CaptureError> {
    let grid_cells = usize::try_from(plan.grid.rows)
        .ok()
        .zip(usize::try_from(plan.grid.cols).ok())
        .and_then(|(rows, cols)| rows.checked_mul(cols));
    let count = grid_cells.and_then(|cells| cells.checked_add(plan.cluster.len()));
    let mut rows = Vec::new();
    count
        .and_then(|count| rows.try_reserve_exact(count).ok())
        .ok_or(CaptureError::AllocationFailed {
            what: "coverage row(s)",
            count: count.unwrap_or(usize::MAX),
        })?;
    for cluster in &plan.cluster {
        rows.push(CoverageRow {
            stratum: Stratum::Cluster(cluster.label.clone()).label(),
            target: cluster.target,
            captured: 0,
        });
    }
    for row in 0..plan.grid.rows {
        for col in 0..plan.grid.cols {
            rows.push(CoverageRow {
                stratum: Stratum::Grid { row, col }.label(),
                target: plan.grid.target_per_cell,
                captured: 0,
            });
        }
    }
    let mut unplanned = 0u32;
    for stratum in assigned {
        if *stratum == Stratum::Unplanned {
            unplanned = unplanned.saturating_add(1);
            continue;
        }
        let label = stratum.label();
        if let Some(row) = rows.iter_mut().find(|r| r.stratum == label) {
            row.captured = row.captured.saturating_add(1);
        }
    }
    Ok((rows, unplanned))
}

// Output format

impl From<&CaptureConfig> for ConfigEcho {
    fn from(config: &CaptureConfig) -> Self {
        Self {
            dwell: DwellEcho {
                radius_m: config.dwell.radius_m,
                min_duration_s: config.dwell.min_duration_s,
                min_samples: config.dwell.min_samples,
                max_gap_s: config.dwell.max_gap_s,
            },
            plan: PlanEcho {
                grid: config.plan.grid,
                cluster: config.plan.cluster.clone(),
            },
        }
    }
}

// The capture run

/// Builds the ground-truth file from an opened session, a verified
/// artifact and a validated config — the pure composition the CLI runs and
/// tests attack directly (no I/O, no clock, no RNG).
///
/// # Errors
///
/// Everything [`tip_trajectory`], [`detect_dwells`] and [`coverage`] refuse,
/// and [`CaptureError::SigmaNotFinite`].
pub fn capture_ground_truth(
    replayer: &SessionReplayer,
    artifact: &PivotArtifact,
    config: &CaptureConfig,
) -> Result<GroundTruthFile, CaptureError> {
    let body = BodyId::new(artifact.fit.body);
    let tips = tip_trajectory(replayer, body, artifact.fit.tip_offset_m)?;
    let dwells = detect_dwells(&tips, &config.dwell)?;

    let allocation = CaptureError::AllocationFailed {
        what: "ground-truth point(s)",
        count: dwells.len(),
    };
    let mut points = Vec::new();
    points
        .try_reserve_exact(dwells.len())
        .map_err(|_| allocation.clone())?;
    let mut assigned = Vec::new();
    assigned
        .try_reserve_exact(dwells.len())
        .map_err(|_| allocation)?;
    for dwell in &dwells {
        let (sigma_gt_m, sigma) = compose_sigma(
            dwell.scatter_m,
            dwell.mean_marker_error_m,
            artifact.fit.rms_m,
            config.material.identity.penetration_sigma_m,
        );
        if !sigma_gt_m.is_finite() {
            return Err(CaptureError::SigmaNotFinite {
                t_start_ns: dwell.t_start.as_nanos(),
            });
        }
        let stratum = assign_stratum(&config.plan, dwell.centroid_m[0], dwell.centroid_m[1]);
        // Reported, not compared — and representable by construction: a
        // `Dwell` exists only for a window whose span `detect_dwells`
        // obtained from `checked_duration_since`, so there is no
        // `duration_s = inf` to fall back to.
        let duration_s = auga_core::Duration::from_nanos(dwell.duration_ns).as_secs_f64();
        points.push(GtPoint {
            position_m: dwell.centroid_m,
            sigma_gt_m,
            sigma,
            stratum: stratum.label(),
            dwell: DwellStats {
                samples: dwell.samples,
                duration_s,
                scatter_m: dwell.scatter_m,
            },
            t_start_ns: dwell.t_start.as_nanos(),
            t_end_ns: dwell.t_end.as_nanos(),
        });
        assigned.push(stratum);
    }
    let (coverage_rows, unplanned_points) = coverage(&config.plan, &assigned)?;

    Ok(GroundTruthFile {
        format_version: OUTPUT_FORMAT_VERSION,
        header: GroundTruthHeader {
            tool: "auga capture ground-truth".to_owned(),
            tool_version: env!("CARGO_PKG_VERSION").to_owned(),
            body: artifact.fit.body,
            protocol_identity: config.material.protocol_identity.clone(),
            material: config.material.identity.clone(),
            session: session_identity(replayer)?,
            pivot_artifact: PivotArtifactIdentity {
                tip_offset_m: artifact.fit.tip_offset_m,
                rms_m: artifact.fit.rms_m,
                rotation_spread: artifact.fit.rotation_spread,
                sample_count: artifact.fit.sample_count,
                session_config_hash: artifact.session.config_hash.clone(),
                session_calibration_hash: artifact.session.calibration_hash.clone(),
                session_stream_hash: artifact.session.stream_hash.clone(),
            },
            config: ConfigEcho::from(config),
        },
        points,
        coverage: coverage_rows,
        unplanned_points,
    })
}

/// The `auga capture ground-truth` entry point: loads the three inputs,
/// captures, writes the output file, and prints the coverage summary.
///
/// The config is validated first, with its characterisation file and
/// selected material (so a missing or invalid characterisation, or a
/// material it does not define, is refused before any other input is
/// touched), then the artifact (re-verified on load), then the session.
///
/// # Errors
///
/// Every [`CaptureError`], rendered to the `String` that `main` puts on
/// stderr with a nonzero exit.
pub fn run_capture(
    session: &Path,
    artifact_path: &Path,
    config_path: &Path,
    output: &Path,
    out: &mut dyn Write,
) -> Result<(), String> {
    let config = CaptureConfig::load(config_path).map_err(|e| e.to_string())?;
    let artifact = PivotArtifact::load(artifact_path)
        .map_err(CaptureError::from)
        .map_err(|e| e.to_string())?;
    let bytes = std::fs::read(session).map_err(|e| {
        CaptureError::SessionRead {
            path: session.display().to_string(),
            message: e.to_string(),
        }
        .to_string()
    })?;
    let replayer = SessionReplayer::open(&bytes).map_err(|e| {
        CaptureError::SessionFormat {
            path: session.display().to_string(),
            message: e.to_string(),
        }
        .to_string()
    })?;

    let file = capture_ground_truth(&replayer, &artifact, &config).map_err(|e| e.to_string())?;
    let toml_text = toml::to_string(&file).map_err(|e| {
        CaptureError::OutputWrite {
            path: output.display().to_string(),
            message: e.to_string(),
        }
        .to_string()
    })?;
    write_ground_truth(output, |destination| {
        destination.write_all(toml_text.as_bytes())
    })
    .map_err(|e| e.to_string())?;

    render_summary(&file, output, out).map_err(|e| e.to_string())
}

/// Writes the new ground-truth file at `path` through
/// [`crate::write_new_file`]: created without replacing anything, synced
/// before success, and on a failed write or sync left in place and named rather than removed by path.
fn write_ground_truth(
    path: &Path,
    write: impl FnOnce(&mut dyn Write) -> io::Result<()>,
) -> Result<(), CaptureError> {
    crate::write_new_file(path, write).map_err(|e| CaptureError::OutputWrite {
        path: path.display().to_string(),
        message: e.to_string(),
    })
}

#[cfg(test)]
mod output_cleanup_tests {
    use std::io;

    #[test]
    fn failed_ground_truth_write_leaves_partial_file_and_names_it() {
        let path = std::env::temp_dir().join(format!(
            "auga-capture-write-failure-{}-{}.toml",
            std::process::id(),
            std::thread::current().name().unwrap_or("test")
        ));
        let result = super::write_ground_truth(&path, |file| {
            file.write_all(b"partial")?;
            Err(io::Error::other("injected writer failure"))
        });
        let shown = path.display().to_string();
        match result {
            Err(super::CaptureError::OutputWrite {
                path: named,
                message,
            }) => {
                assert_eq!(named, shown);
                assert_eq!(
                    message,
                    format!(
                        "injected writer failure; a partial file remains at {shown} and must \
                         be removed before retrying"
                    )
                );
            }
            other => panic!("expected OutputWrite, got {other:?}"),
        }
        assert_eq!(
            std::fs::read(&path).expect("the partial file remains"),
            b"partial"
        );
        std::fs::remove_file(&path).expect("remove test output");
    }
}

/// Prints the human summary of a capture to `out`.
fn render_summary(
    file: &GroundTruthFile,
    output: &Path,
    out: &mut dyn Write,
) -> std::io::Result<()> {
    writeln!(
        out,
        "ground-truth capture: {} contact point(s)",
        file.points.len()
    )?;
    writeln!(out, "  body:                {}", file.header.body)?;
    writeln!(
        out,
        "  penetration sigma:   {:.4} mm (characterisation-sourced)",
        file.header.material.penetration_sigma_m * 1e3
    )?;
    writeln!(out, "  output:              {}", output.display())?;
    writeln!(out, "  coverage vs plan:")?;
    for row in &file.coverage {
        writeln!(
            out,
            "    {:<24} {:>4} / {:>4}",
            row.stratum, row.captured, row.target
        )?;
    }
    writeln!(out, "  unplanned points:    {}", file.unplanned_points)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "tests may panic on a failed contract")]

    use auga_core::config::ConfigHash;
    use auga_core::{Body, Observation, Pose, Recorder, Rotation, SourceId, World};
    use auga_io::session::{SessionHeader, SessionRecorder};

    use crate::pivot_artifact::{ARTIFACT_FORMAT_VERSION, ArtifactFit};

    use super::*;
    use auga_core::{Payload, SessionEvent};
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT_CHARACTERISATION_FIXTURE: AtomicUsize = AtomicUsize::new(0);

    /// [`super::detect_dwells`] for fixtures small enough that its
    /// allocation cannot fail; shadows the glob import above.
    fn detect_dwells(samples: &[TipSample], config: &DwellConfig) -> Vec<Dwell> {
        super::detect_dwells(samples, config).expect("a fixture's dwells fit in memory")
    }

    /// A tip sample at `ms` milliseconds with position `p` and marker
    /// residual `mme`.
    fn sample(ms: i64, p: [f64; 3], mme: f64) -> TipSample {
        TipSample {
            stamp: Timestamp::from_nanos(ms * 1_000_000),
            position_m: p,
            mean_marker_error: mme,
        }
    }

    #[test]
    fn a_config_over_the_read_limit_is_refused() {
        let path = std::env::temp_dir().join(format!(
            "auga-capture-config-limit-{}.toml",
            std::process::id()
        ));
        let mut text = String::from("#");
        text.push_str(&" ".repeat(MAX_CAPTURE_CONFIG_BYTES));
        std::fs::write(&path, text).unwrap();
        let result = CaptureConfig::load(&path);
        std::fs::remove_file(&path).unwrap();
        match result {
            Err(CaptureError::ConfigRead { message, .. }) => {
                assert!(
                    message.contains("exceeds the 1048576-byte limit"),
                    "{message}"
                );
            }
            other => panic!("expected the read limit, got {other:?}"),
        }
    }

    #[test]
    fn overflowing_centroid_sum_falls_back_and_finite_sum_keeps_its_bits() {
        let huge = (0..51)
            .map(|i| sample(10 * i, [1.0e308; 3], 1.0e-4))
            .collect::<Vec<_>>();
        let dwells = detect_dwells(&huge, &dwell_config());
        assert_eq!(dwells.len(), 1, "{dwells:?}");
        assert_eq!(dwells[0].samples, 51);
        assert_eq!(dwells[0].centroid_m, [1.0e308; 3]);
        assert!(dwells[0].centroid_m.iter().all(|value| value.is_finite()));

        let ordinary = vec![
            sample(0, [0.1, -0.2, 1.25], 1e-4),
            sample(10, [0.3, 0.4, -0.75], 1e-4),
            sample(20, [-0.8, 0.6, 2.5], 1e-4),
        ];
        let mut historical = [0.0; 3];
        for point in &ordinary {
            for (sum, value) in historical.iter_mut().zip(point.position_m) {
                *sum += value;
            }
        }
        for value in &mut historical {
            *value /= ordinary.len() as f64;
        }
        let result = dwell_of(&ordinary, 20_000_000).unwrap();
        assert_eq!(
            result.centroid_m.map(f64::to_bits),
            historical.map(f64::to_bits),
            "finite running sums must retain the historical sum/divide bits"
        );
    }

    #[test]
    fn finite_max_inputs_have_finite_aggregates_and_nonfinite_stats_are_rejected() {
        let max = f64::MAX;
        let samples = [
            sample(0, [max, 0.0, 0.0], max),
            sample(1, [max, 0.0, 0.0], max),
        ];
        let dwell = dwell_of(&samples, 1_000_000).unwrap();
        assert_eq!(dwell.centroid_m[0], max);
        assert_eq!(dwell.mean_marker_error_m, max);
        assert_eq!(dwell.scatter_m, 0.0);
        assert!(dwell.centroid_m.iter().all(|value| value.is_finite()));
        assert!(dwell.mean_marker_error_m.is_finite());
        assert!(dwell.scatter_m.is_finite());

        // A separation larger than f64::MAX can still have a finite RMS
        // scatter when the mean and the statistic are representable.
        let wide_separation = [
            sample(0, [max, 0.0, 0.0], 0.0),
            sample(1, [-max, 0.0, 0.0], 0.0),
        ];
        let wide_dwell = dwell_of(&wide_separation, 1_000_000).unwrap();
        assert!(wide_dwell.scatter_m.is_finite());
    }

    /// The `[dwell]` section most tests share: 5 mm radius, 0.5 s minimum,
    /// 5 samples minimum, 50 ms maximum intra-dwell gap.
    const DWELL_TOML: &str = "\
[dwell]
radius_m = 0.005
min_duration_s = 0.5
min_samples = 5
max_gap_s = 0.05";

    /// The `[plan]` section the config fixtures share: a 2×2 grid over a
    /// 2 m × 2 m bed at the origin plus one named cluster.
    const PLAN_TOML: &str = r#"
[plan.grid]
x_min_m = 0.0
x_max_m = 2.0
y_min_m = 0.0
y_max_m = 2.0
rows = 2
cols = 2
target_per_cell = 10

[[plan.cluster]]
label = "crater_rim"
x_min_m = 0.5
x_max_m = 1.0
y_min_m = 0.5
y_max_m = 1.0
target = 20
"#;

    /// A validated [`DwellConfig`] from a `[dwell]` section written as TOML.
    ///
    /// **Every dwell test in this module goes through this helper**, so
    /// every threshold reaches the detector the way a config author's
    /// decimal does — parsed from text and converted once by the code under
    /// test — and never as a value the test round-tripped through that same
    /// conversion. Where a boundary is asserted below, the *span* is written as
    /// an integer nanosecond literal, so the two sides of the comparison
    /// have no arithmetic in common.
    fn dwell_from_toml(dwell_section: &str) -> DwellConfig {
        let material_config = material_config_toml();
        CaptureConfig::parse(
            &format!("{dwell_section}\n\n{material_config}\n\n{PLAN_TOML}"),
            Path::new("capture.toml"),
        )
        .unwrap()
        .dwell
    }

    /// The dwell config most tests share ([`DWELL_TOML`]).
    fn dwell_config() -> DwellConfig {
        dwell_from_toml(DWELL_TOML)
    }

    /// `n` samples at 100 Hz around `centre` starting at `start_ms`, with a
    /// deterministic ±1 mm jitter cycle (well inside the 5 mm radius).
    fn dwell_samples(start_ms: i64, centre: [f64; 3], n: usize) -> Vec<TipSample> {
        let jitter = [
            [0.001, 0.0, 0.0],
            [0.0, 0.001, 0.0],
            [-0.001, 0.0, 0.0],
            [0.0, -0.001, 0.0],
        ];
        (0..n)
            .map(|i| {
                let j = jitter[i % jitter.len()];
                sample(
                    start_ms + 10 * i as i64,
                    [centre[0] + j[0], centre[1] + j[1], centre[2] + j[2]],
                    1.0e-4,
                )
            })
            .collect()
    }

    /// `n` motion samples at 100 Hz departing `from`, stepping 5 cm per
    /// sample (each step is far beyond the 5 mm dwell radius; the first
    /// sample is already 5 cm away, so no motion sample is ever inside the
    /// preceding dwell's radius).
    fn motion_samples(start_ms: i64, from: [f64; 3], n: usize) -> Vec<TipSample> {
        (0..n)
            .map(|i| {
                sample(
                    start_ms + 10 * i as i64,
                    [from[0] + 0.05 * (i as f64 + 1.0), from[1], from[2]],
                    1.0e-4,
                )
            })
            .collect()
    }

    // -- dwell detection ---------------------------------------------------

    /// Two dwells separated by motion → exactly two points, at the dwell
    /// centres, with dwell statistics matching construction.
    #[test]
    fn two_dwells_separated_by_motion_are_two_points() {
        let a = [1.0, 1.0, 0.0];
        let b = [2.0, 1.5, 0.0];
        let mut samples = dwell_samples(0, a, 60);
        samples.extend(motion_samples(600, [1.0, 1.0, 0.0], 30));
        samples.extend(dwell_samples(900, b, 60));

        let dwells = detect_dwells(&samples, &dwell_config());
        assert_eq!(dwells.len(), 2, "{dwells:?}");
        for (dwell, centre) in dwells.iter().zip([a, b]) {
            // The ±1 mm jitter cycle averages out over 60 samples (15 full
            // cycles), so the centroid is the constructed centre exactly up
            // to floating-point summation error.
            for (got, want) in dwell.centroid_m.iter().zip(centre) {
                assert!((got - want).abs() < 1e-12, "{dwell:?}");
            }
            assert_eq!(dwell.samples, 60);
            // Jitter magnitude is exactly 1 mm on every sample, so the RMS
            // scatter about the centroid is exactly 1 mm.
            assert!((dwell.scatter_m - 0.001).abs() < 1e-12, "{dwell:?}");
            assert!((dwell.mean_marker_error_m - 1.0e-4).abs() < 1e-15);
        }
        // Timestamp spans match construction: 60 samples at 100 Hz.
        assert_eq!(dwells[0].t_start.as_nanos(), 0);
        assert_eq!(dwells[0].t_end.as_nanos(), 590 * 1_000_000);
        assert_eq!(dwells[1].t_start.as_nanos(), 900 * 1_000_000);
        assert_eq!(dwells[1].t_end.as_nanos(), 1490 * 1_000_000);
    }

    /// An occlusion gap longer than the configured bound always splits: two
    /// halves that each pass the gates become two points at the same
    /// location…
    #[test]
    fn occlusion_gap_splits_a_dwell_into_two_points() {
        let c = [1.0, 1.0, 0.0];
        let mut samples = dwell_samples(0, c, 60); // 0..590 ms
        samples.extend(dwell_samples(800, c, 60)); // 210 ms gap > 50 ms
        let dwells = detect_dwells(&samples, &dwell_config());
        assert_eq!(dwells.len(), 2, "{dwells:?}");
        assert_eq!(dwells[0].samples, 60);
        assert_eq!(dwells[1].samples, 60);

        // Control: the same 120 samples without the gap are one dwell.
        let mut contiguous = dwell_samples(0, c, 60);
        contiguous.extend(dwell_samples(600, c, 60));
        let merged = detect_dwells(&contiguous, &dwell_config());
        assert_eq!(merged.len(), 1, "{merged:?}");
        assert_eq!(merged[0].samples, 120);
    }

    /// …and two halves that each fail the duration gate emit **nothing**,
    /// even though the bridged window would have passed — the gap is never
    /// silently bridged.
    #[test]
    fn occlusion_gap_is_never_bridged_into_an_accepted_dwell() {
        let c = [1.0, 1.0, 0.0];
        let mut samples = dwell_samples(0, c, 30); // 0..290 ms < 500 ms
        samples.extend(dwell_samples(500, c, 30)); // 210 ms gap; 500..790 ms
        // Bridged, the window would span 790 ms ≥ 500 ms — the gap must
        // prevent exactly that.
        assert_eq!(detect_dwells(&samples, &dwell_config()), vec![]);
    }

    /// **An accepted window consumes its samples: the scan re-anchors at the
    /// sample *after* the published window, never on its last sample.**
    ///
    /// Each of the three acceptance gates is pinned by a test in this module,
    /// but the step the accept branch takes *afterwards* was pinned by
    /// nothing: before this test, replacing `anchor = end + 1` with
    /// `anchor = end` left the whole `auga_cli` suite green, while
    /// `anchor = end + 2` is killed. The mutation is not equivalent. Under it
    /// the last sample of a published window becomes the anchor of the next
    /// candidate, so that sample is published **twice**. On this fixture the
    /// sample in question is the **departure** sample: it entered the first
    /// window under a radius test measured from the *previous* anchor, it
    /// sits 1.5 mm from the first contact and 2.0 mm from the second, and it
    /// was recorded while the tip was leaving the first. That is what the
    /// second point gains.
    ///
    /// What that does to a published point follows from the definition of a
    /// dwell — the centroid of its samples. Adding a sample at `t` to a mean
    /// `m` over `n` samples moves the mean to `m + (t − m)/(n + 1)`. Here the
    /// second contact's mean is `215.5/61` mm and the re-used sample sits at
    /// 1.5 mm, so the published point moves `(1.5 − 215.5/61)/62` mm =
    /// **−32.8 µm**, back toward the contact the tip was leaving, while its
    /// `samples` count rises from 61 to 62 with no new measurement behind it.
    /// This is an evaluation instrument whose per-point σ a later accuracy
    /// claim reads, and neither of those is visible downstream. The two points
    /// also stop being disjoint in time: `t_start` of the second becomes
    /// exactly `t_end` of the first, and the second `duration_ns` grows by the
    /// span it now shares.
    ///
    /// Fixture: 60 still samples at the origin; one departure sample 1.5 mm
    /// out — inside the 5 mm radius, so it joins the first window and is
    /// published with it; one at 5.5 mm, outside it, which closes that window;
    /// then 60 samples of a second contact at 3.5 mm. Two points of 61
    /// samples, and `61 + 61` is every sample in the fixture: the published
    /// windows **partition** it.
    ///
    /// **Control — the same fixture with the departure sample removed.** The
    /// first point loses exactly that sample (61 → 60) and the second point is
    /// unchanged field for field, so what is asserted here is carried by that
    /// one sample rather than by the two-contact shape. Under `anchor = end`
    /// the control does not move at all, which is why a two-contact fixture
    /// with no departure sample in it cannot see this defect.
    ///
    /// A second fixture built a different way — the `z` axis at 200 Hz under
    /// its own parsed config, 6 mm radius — repeats all of it at 81 + 81.
    ///
    /// What it would fail on: an accept branch that re-anchors on the
    /// published window's last sample or before it; any published window
    /// re-using a sample of the window before it; two published points whose
    /// spans touch.
    #[test]
    fn an_accepted_window_consumes_its_samples_and_the_next_anchors_past_it() {
        let config = dwell_config();
        // The fixture anchors at the origin, so each coordinate *is* the
        // distance from the first anchor and every gate can be read off it.
        let at = |ms: i64, x_mm: f64| sample(ms, [x_mm * 1e-3, 0.0, 0.0], 1.0e-4);
        let contact = |start_ms: i64, x_mm: f64| -> Vec<TipSample> {
            (0..60).map(|i| at(start_ms + 10 * i, x_mm)).collect()
        };

        let mut samples = contact(0, 0.0); // 0..590 ms
        samples.push(at(600, 1.5)); // departure, inside the 5 mm radius
        samples.push(at(610, 5.5)); // outside it — this closes the window
        samples.extend(contact(620, 3.5)); // 620..1210 ms
        assert_eq!(samples.len(), 122);

        let dwells = detect_dwells(&samples, &config);
        assert_eq!(dwells.len(), 2, "{dwells:?}");
        // Every sample is published exactly once.
        assert_eq!(dwells[0].samples + dwells[1].samples, samples.len());
        assert_eq!(dwells[0].samples, 61, "{dwells:?}");
        assert_eq!(dwells[1].samples, 61, "{dwells:?}");
        // The first point is sixty samples at the origin plus the departure
        // sample, so its centroid is `1.5/61` mm. Asserted because the µm
        // figure in this test's doc comment is computed from that 1.5, and
        // without this line moving the departure sample leaves the suite
        // green and the doc comment stale.
        assert!(
            (dwells[0].centroid_m[0] - 2.459_016_393_442_623e-5).abs() < 1e-15,
            "{dwells:?}"
        );
        // So the second point is the mean of 5.5 mm and sixty of 3.5 mm —
        // `215.5/61` mm — and not 3.5 mm: it carries the sample that closed
        // the first window and not the departure sample that was published
        // with it.
        assert!(
            (dwells[1].centroid_m[0] - 3.532_786_885_245_901_6e-3).abs() < 1e-15,
            "{dwells:?}"
        );
        // Disjoint in time as well as in samples.
        assert_eq!(dwells[0].t_end.as_nanos(), 600_000_000, "{dwells:?}");
        assert_eq!(dwells[1].t_start.as_nanos(), 610_000_000, "{dwells:?}");
        assert!(
            dwells[1].t_start.as_nanos() > dwells[0].t_end.as_nanos(),
            "{dwells:?}"
        );

        // Control: the same fixture without the departure sample. Only the
        // first point moves, and only by that sample; the second is identical.
        let mut without = contact(0, 0.0);
        without.push(at(610, 5.5));
        without.extend(contact(620, 3.5));
        assert_eq!(without.len(), 121);
        let control = detect_dwells(&without, &config);
        assert_eq!(control.len(), 2, "{control:?}");
        assert_eq!(control[0].samples + control[1].samples, without.len());
        assert_eq!(control[0].samples, 60, "{control:?}");
        assert_eq!(control[1], dwells[1], "{control:?}");

        // A second fixture built a different way: the z axis at 200 Hz under
        // its own parsed config — 6 mm radius, 0.3 s minimum, 20 ms gap —
        // with the departure sample at 2 mm, the closing sample at 7 mm and
        // the second contact at 4.5 mm.
        let lifted = dwell_from_toml(
            "[dwell]\nradius_m = 0.006\nmin_duration_s = 0.3\nmin_samples = 5\nmax_gap_s = 0.02",
        );
        let at_z = |ms: i64, z_mm: f64| sample(ms, [0.0, 0.0, z_mm * 1e-3], 1.0e-4);
        let contact_z = |start_ms: i64, z_mm: f64| -> Vec<TipSample> {
            (0..80).map(|i| at_z(start_ms + 5 * i, z_mm)).collect()
        };
        let mut climb = contact_z(0, 0.0); // 0..395 ms
        climb.push(at_z(400, 2.0));
        climb.push(at_z(405, 7.0));
        climb.extend(contact_z(410, 4.5)); // 410..805 ms
        assert_eq!(climb.len(), 162);
        let lifts = detect_dwells(&climb, &lifted);
        assert_eq!(lifts.len(), 2, "{lifts:?}");
        assert_eq!(lifts[0].samples + lifts[1].samples, climb.len());
        assert_eq!(lifts[0].samples, 81, "{lifts:?}");
        assert_eq!(lifts[1].samples, 81, "{lifts:?}");
        // `(7 + 80 × 4.5)/81` mm = `367/81` mm, not 4.5 mm.
        assert!(
            (lifts[1].centroid_m[2] - 4.530_864_197_530_864e-3).abs() < 1e-15,
            "{lifts:?}"
        );
        assert!(
            lifts[1].t_start.as_nanos() > lifts[0].t_end.as_nanos(),
            "{lifts:?}"
        );
    }

    /// A sub-duration touch emits nothing.
    #[test]
    fn sub_duration_touch_emits_nothing() {
        let samples = dwell_samples(0, [1.0, 1.0, 0.0], 20); // 190 ms
        assert_eq!(detect_dwells(&samples, &dwell_config()), vec![]);
    }

    #[test]
    fn a_slow_drift_is_not_a_dwell() {
        let drift: Vec<TipSample> = (0..60)
            .map(|i| sample(10 * i, [1.0 + 0.001 * i as f64, 1.0, 0.0], 1.0e-4))
            .collect();
        // Every consecutive step is inside the radius…
        for pair in drift.windows(2) {
            assert!(distance(pair[0].position_m, pair[1].position_m) < dwell_config().radius_m);
        }
        // …and the total excursion is far outside it.
        assert!(
            distance(drift[0].position_m, drift[59].position_m) > 10.0 * dwell_config().radius_m
        );
        assert_eq!(detect_dwells(&drift, &dwell_config()), vec![]);
    }

    /// A window long enough in duration but below the sample minimum emits
    /// nothing (sparse samples under a generous gap bound).
    #[test]
    fn below_minimum_sample_count_emits_nothing() {
        let config = dwell_from_toml(&DWELL_TOML.replace("max_gap_s = 0.05", "max_gap_s = 0.5"));
        // 3 samples over 0.6 s: duration passes, count 3 < 5 fails.
        let samples = vec![
            sample(0, [1.0, 1.0, 0.0], 1e-4),
            sample(300, [1.0, 1.0, 0.0], 1e-4),
            sample(600, [1.0, 1.0, 0.0], 1e-4),
        ];
        assert_eq!(detect_dwells(&samples, &config), vec![]);
    }

    /// Dwell statistics are exact on a constructed window: centroid,
    /// scatter, marker-error mean, span.
    #[test]
    fn dwell_statistics_match_construction_exactly() {
        let config = dwell_from_toml(
            "\
[dwell]
radius_m = 0.005
min_duration_s = 0.5
min_samples = 4
max_gap_s = 0.25",
        );
        let c = [2.0, 3.0, 0.5];
        let d = 0.001;
        let samples = vec![
            sample(0, [c[0] + d, c[1], c[2]], 1.0e-4),
            sample(200, [c[0], c[1] + d, c[2]], 2.0e-4),
            sample(400, [c[0] - d, c[1], c[2]], 3.0e-4),
            sample(600, [c[0], c[1] - d, c[2]], 4.0e-4),
        ];
        let dwells = detect_dwells(&samples, &config);
        assert_eq!(dwells.len(), 1, "{dwells:?}");
        let dwell = &dwells[0];
        for (got, want) in dwell.centroid_m.iter().zip(c) {
            assert!((got - want).abs() < 1e-12);
        }
        // Every sample sits exactly `d` from the centroid → RMS = d.
        assert!((dwell.scatter_m - d).abs() < 1e-12, "{dwell:?}");
        assert!((dwell.mean_marker_error_m - 2.5e-4).abs() < 1e-15);
        assert_eq!(dwell.samples, 4);
        assert_eq!(dwell.t_start.as_nanos(), 0);
        assert_eq!(dwell.t_end.as_nanos(), 600 * 1_000_000);
    }

    // -- σ composition -----------------------------------------------------

    /// The quadrature composition reproduces by hand on a 3-4-5 case, and
    /// the components are carried through named.
    #[test]
    fn sigma_composition_reproduces_by_hand() {
        let (sigma_gt, parts) = compose_sigma(3.0e-3, 4.0e-3, 2.0e-3, 4.0e-3);
        // tracking = √(3² + 4²) mm = 5 mm exactly.
        assert!((parts.tracking_m - 5.0e-3).abs() < 1e-18, "{parts:?}");
        // σ_gt = √(5² + 2² + 4²) mm = √45 mm.
        let expected = 45.0_f64.sqrt() * 1e-3;
        assert!((sigma_gt - expected).abs() < 1e-18, "{sigma_gt}");
        assert_eq!(parts.scatter_m, 3.0e-3);
        assert_eq!(parts.mean_marker_error_m, 4.0e-3);
        assert_eq!(parts.pivot_m, 2.0e-3);
        assert_eq!(parts.penetration_m, 4.0e-3);
    }

    /// σ_gt is strictly positive whenever the penetration term is (the
    /// config requires it positive), even for a zero-scatter dwell.
    #[test]
    fn sigma_is_positive_for_a_perfect_dwell() {
        let (sigma_gt, _) = compose_sigma(0.0, 0.0, 0.0, 1.0e-3);
        assert!((sigma_gt - 1.0e-3).abs() < 1e-18);
    }

    /// Finite components whose squares overflow still compose a finite
    /// σ_gt; components whose quadrature sum exceeds `f64::MAX` compose
    /// `inf`, which the capture refuses.
    #[test]
    fn sigma_composition_survives_overflowing_squares() {
        let (sigma_gt, _) = compose_sigma(0.0, 1.0e200, 0.0, 1.0e-3);
        assert_eq!(sigma_gt, 1.0e200);
        let (sigma_gt, _) = compose_sigma(0.0, f64::MAX, f64::MAX, 1.0e-3);
        assert!(sigma_gt.is_infinite());
    }

    // -- config ------------------------------------------------------------

    /// A complete valid config for the parse tests.
    fn material_config_toml() -> String {
        let id = NEXT_CHARACTERISATION_FIXTURE.fetch_add(1, Ordering::Relaxed);
        let characterisation_path = std::env::temp_dir().join(format!(
            "auga-characterisation-{}-{id}.toml",
            std::process::id()
        ));
        std::fs::write(
            &characterisation_path,
            "\
[protocol]\n\
schema_version = 1\n\
protocol_id = \"probe-v1\"\n\
protocol_version = \"1\"\n\
description = \"fixture protocol\"\n\
contact_force_levels_n = [1.0, 2.0]\n\
repeats_per_location = 3\n\
[[materials]]\n\
material_id = \"sand\"\n\
penetration_sigma_m = 0.003\n\
maturity = \"provisional\"\n",
        )
        .unwrap();
        format!(
            "[material]\ncharacterisation = {:?}\nmaterial_id = \"sand\"",
            characterisation_path.display().to_string()
        )
    }

    fn config_toml(_old_sigma_section: &str) -> String {
        format!("{DWELL_TOML}\n\n{}\n\n{PLAN_TOML}", material_config_toml())
    }

    /// A valid config parses, with every field carried through.
    #[test]
    fn valid_config_parses_and_validates() {
        let config = CaptureConfig::parse(
            &config_toml("[sigma]\npenetration_m = 0.003"),
            Path::new("capture.toml"),
        )
        .unwrap();
        assert_eq!(config.dwell.radius_m, 0.005);
        assert_eq!(config.dwell.min_samples, 5);
        assert_eq!(config.material.identity.penetration_sigma_m, 0.003);
        assert_eq!(config.plan.grid.rows, 2);
        assert_eq!(config.plan.cluster.len(), 1);
        assert_eq!(config.plan.cluster[0].label, "crater_rim");
    }

    /// The largest shipped grid is 2×2; the configured ceiling stays small
    /// enough to bound coverage work while allowing finer plans than those
    /// fixtures. Parsing the exact cell ceiling allocates no coverage rows.
    #[test]
    fn grid_cell_limit_accepts_ceiling_and_refuses_oversized_plans() {
        let base = config_toml("[sigma]\npenetration_m = 0.003");
        let ceiling = base
            .replace("rows = 2", "rows = 100")
            .replace("cols = 2", "cols = 100");
        let accepted = CaptureConfig::parse(&ceiling, Path::new("capture.toml")).unwrap();
        assert_eq!(
            accepted.plan.grid.rows * accepted.plan.grid.cols,
            MAX_GRID_CELLS
        );

        for (rows, cols) in [(MAX_GRID_CELLS + 1, 1), (101, 100)] {
            let oversized = base
                .replace("rows = 2", &format!("rows = {rows}"))
                .replace("cols = 2", &format!("cols = {cols}"));
            match CaptureConfig::parse(&oversized, Path::new("capture.toml")).unwrap_err() {
                CaptureError::ConfigInvalid { field, reason, .. } => {
                    assert_eq!(field, "plan.grid");
                    assert!(reason.contains("10000"), "{reason}");
                    assert!(reason.contains("total cells"), "{reason}");
                }
                other => panic!("expected ConfigInvalid, got {other:?}"),
            }
        }
    }

    /// Finite endpoints whose subtraction overflows are not usable extents.
    #[test]
    fn extent_with_non_finite_span_is_refused() {
        let text = config_toml("[sigma]\npenetration_m = 0.003").replace(
            "x_min_m = 0.0\nx_max_m = 2.0",
            "x_min_m = -1e308\nx_max_m = 1e308",
        );
        let err = CaptureConfig::parse(&text, Path::new("capture.toml")).unwrap_err();
        match err {
            CaptureError::ConfigInvalid { field, reason, .. } => {
                assert_eq!(field, "plan.grid");
                assert!(
                    reason.contains("span") && reason.contains("finite"),
                    "{reason}"
                );
            }
            other => panic!("expected ConfigInvalid, got {other:?}"),
        }
    }

    /// A legacy configured σ is refused explicitly by key; no config value
    /// can override the characterisation measurement.
    #[test]
    fn configured_penetration_sigma_is_refused_by_name() {
        let legacy =
            config_toml("").replace("[material]", "[sigma]\npenetration_m = 0.003\n\n[material]");
        let err = CaptureConfig::parse(&legacy, Path::new("capture.toml")).unwrap_err();
        assert!(matches!(err, CaptureError::ConfigParse { .. }), "{err:?}");
        assert!(err.to_string().contains("sigma.penetration_m"), "{err}");
    }

    #[test]
    fn comment_and_string_words_do_not_trigger_legacy_sigma_refusal() {
        let text = config_toml("").replace(
            "material_id = \"sand\"",
            "material_id = \"sigma penetration_m\"",
        ) + "\n# legacy example: [sigma] penetration_m = 0.003\n";
        let error = CaptureConfig::parse(&text, Path::new("capture.toml")).unwrap_err();
        assert!(
            matches!(error, CaptureError::ConfigInvalid { .. }),
            "{error:?}"
        );
        assert!(
            !error
                .to_string()
                .contains("unknown key `sigma.penetration_m`")
        );
    }

    /// A typo'd σ key is a parse error, not a silently-missing term.
    #[test]
    fn unknown_config_key_is_refused_not_ignored() {
        let text = config_toml("").replace(
            "material_id = \"sand\"",
            "material_id = \"sand\"\nunknown_key = 1",
        );
        let err = CaptureConfig::parse(&text, Path::new("capture.toml")).unwrap_err();
        assert!(matches!(err, CaptureError::ConfigParse { .. }), "{err:?}");
    }

    /// Dwell bounds are validated with the offending field named.
    #[test]
    fn non_positive_dwell_parameters_are_refused_by_field() {
        let text = config_toml("[sigma]\npenetration_m = 0.003")
            .replace("radius_m = 0.005", "radius_m = 0.0");
        let err = CaptureConfig::parse(&text, Path::new("capture.toml")).unwrap_err();
        match err {
            CaptureError::ConfigInvalid { field, .. } => {
                assert_eq!(field, "dwell.radius_m");
            }
            other => panic!("expected ConfigInvalid, got {other:?}"),
        }
    }

    /// Duplicate cluster labels are refused (coverage rows would be
    /// ambiguous).
    #[test]
    fn duplicate_cluster_labels_are_refused() {
        let mut text = config_toml("[sigma]\npenetration_m = 0.003");
        text.push_str(
            "\n[[plan.cluster]]\nlabel = \"crater_rim\"\nx_min_m = 1.5\n\
             x_max_m = 1.8\ny_min_m = 1.5\ny_max_m = 1.8\ntarget = 5\n",
        );
        let err = CaptureConfig::parse(&text, Path::new("capture.toml")).unwrap_err();
        match err {
            CaptureError::ConfigInvalid { field, reason, .. } => {
                assert_eq!(field, "plan.cluster.label");
                assert!(reason.contains("crater_rim"), "{reason}");
            }
            other => panic!("expected ConfigInvalid, got {other:?}"),
        }
    }

    // -- stratification ----------------------------------------------------

    /// The 2×2-grid-plus-one-cluster plan of the config fixture.
    fn plan() -> PlanConfig {
        CaptureConfig::parse(
            &config_toml("[sigma]\npenetration_m = 0.003"),
            Path::new("capture.toml"),
        )
        .unwrap()
        .plan
    }

    /// A grid over `0…2 × 0…2` with the given clusters — built directly so
    /// the boundary tests below can use extents the TOML fixture does not
    /// have.
    fn plan_with(cluster: Vec<ClusterPlan>) -> PlanConfig {
        PlanConfig {
            grid: GridPlan {
                x_min_m: 0.0,
                x_max_m: 2.0,
                y_min_m: 0.0,
                y_max_m: 2.0,
                rows: 2,
                cols: 2,
                target_per_cell: 10,
            },
            cluster,
        }
    }

    /// One cluster, named, with an explicit extent.
    fn cluster(label: &str, x: (f64, f64), y: (f64, f64)) -> ClusterPlan {
        ClusterPlan {
            label: label.to_owned(),
            x_min_m: x.0,
            x_max_m: x.1,
            y_min_m: y.0,
            y_max_m: y.1,
            target: 5,
        }
    }

    /// Overlapping clusters resolve in **declaration order** — the module
    /// doc says "in declaration order" and nothing else pins it. A point
    /// inside both goes to the first declared, whichever way the pair is
    /// written.
    #[test]
    fn overlapping_clusters_resolve_in_declaration_order() {
        let a = cluster("first", (0.0, 1.0), (0.0, 1.0));
        let b = cluster("second", (0.5, 1.5), (0.5, 1.5));
        // (0.75, 0.75) is inside both extents.
        assert!(0.75 >= a.x_min_m && 0.75 <= a.x_max_m);
        assert!(0.75 >= b.x_min_m && 0.75 <= b.x_max_m);

        let forward = plan_with(vec![a.clone(), b.clone()]);
        assert_eq!(
            assign_stratum(&forward, 0.75, 0.75),
            Stratum::Cluster("first".to_owned())
        );
        // Reversing the declaration reverses the winner — so the rule is
        // order, not label ordering or extent size.
        let reversed = plan_with(vec![b, a]);
        assert_eq!(
            assign_stratum(&reversed, 0.75, 0.75),
            Stratum::Cluster("second".to_owned())
        );
    }

    /// A cluster extent is tested against `(x, y)` in that order. Every
    /// other cluster fixture here is square, which cannot tell an x/y swap
    /// from the truth; this one is deliberately asymmetric.
    #[test]
    fn cluster_extent_is_not_axis_symmetric() {
        // x ∈ 0.2…0.4, y ∈ 1.2…1.8 — disjoint intervals, so a swap moves
        // every point out of the extent.
        let plan = plan_with(vec![cluster("rim", (0.2, 0.4), (1.2, 1.8))]);
        assert_eq!(
            assign_stratum(&plan, 0.3, 1.5),
            Stratum::Cluster("rim".to_owned())
        );
        // The transposed point is *not* in the cluster; it falls through to
        // the grid.
        assert_eq!(
            assign_stratum(&plan, 1.5, 0.3),
            Stratum::Grid { row: 0, col: 1 }
        );
    }

    /// A wide but finite span must not overflow while locating a cell.
    #[test]
    fn finite_wide_extent_boundaries_do_not_overflow() {
        assert_eq!(cell_index(0.0, -8.0e307, 8.0e307, 4), 2);
        // Existing ordinary extents retain their bin assignments.
        let p = plan();
        assert_eq!(
            assign_stratum(&p, 1.5, 0.25),
            Stratum::Grid { row: 0, col: 1 }
        );
    }

    /// A grid over an arbitrary bed with no clusters, so the boundary tests
    /// can use extents the TOML fixture does not have.
    fn grid_over(x: (f64, f64), y: (f64, f64), cols: u32, rows: u32) -> PlanConfig {
        PlanConfig {
            grid: GridPlan {
                x_min_m: x.0,
                x_max_m: x.1,
                y_min_m: y.0,
                y_max_m: y.1,
                rows,
                cols,
                target_per_cell: 10,
            },
            cluster: Vec::new(),
        }
    }

    #[test]
    fn grid_cell_index_takes_the_lower_cell_rather_than_the_nearest() {
        let plan = plan_with(Vec::new());
        assert_eq!(
            assign_stratum(&plan, 0.6, 0.25),
            Stratum::Grid { row: 0, col: 0 }
        );
        // Same discrimination on the row axis.
        assert_eq!(
            assign_stratum(&plan, 0.25, 0.6),
            Stratum::Grid { row: 0, col: 0 }
        );
        // …and the cell above the midpoint is still reached.
        assert_eq!(
            assign_stratum(&plan, 1.4, 1.4),
            Stratum::Grid { row: 1, col: 1 }
        );
    }

    #[test]
    fn the_interior_boundary_is_the_upper_cell_on_a_bed_off_the_origin() {
        // (min, max, decimal midpoint, the cell one ULP below it belongs to)
        let beds = [
            (0.4, 2.4, 1.4, 0u32),
            (0.3, 2.3, 1.3, 1),
            (0.1, 2.1, 1.1, 0),
            (0.0, 2.0, 1.0, 0),
        ];
        for (min, max, midpoint, below_col) in beds {
            let plan = grid_over((min, max), (min, max), 2, 2);
            assert_eq!(
                assign_stratum(&plan, midpoint, midpoint),
                Stratum::Grid { row: 1, col: 1 },
                "bed [{min}, {max}], midpoint {midpoint}"
            );
            let below = f64::from_bits(midpoint.to_bits() - 1);
            assert_eq!(
                assign_stratum(&plan, below, below),
                Stratum::Grid {
                    row: below_col,
                    col: below_col
                },
                "bed [{min}, {max}], one ULP below {midpoint}"
            );
            // …and that expectation is exactly whether `b(1)` is the
            // decimal or one ULP under it, stated here so a future reader
            // does not have to rediscover which bed is which.
            assert_eq!(
                cell_boundary(min, max, 2, 1) == midpoint,
                below_col == 0,
                "bed [{min}, {max}]"
            );
        }
    }

    #[test]
    fn every_grid_boundary_assigns_to_its_upper_cell() {
        let (min, max, count) = (1.83_f64, 3.785_f64, 13u32);
        // `b(0)`…`b(12)` of this bed, as decimal literals.
        let boundaries = [
            1.83,
            1.980_384_615_384_615_4,
            2.130_769_230_769_230_7,
            2.281_153_846_153_846_3,
            2.431_538_461_538_461_4,
            2.581_923_076_923_077,
            2.732_307_692_307_692_5,
            2.882_692_307_692_307_7,
            3.033_076_923_076_923_2,
            3.183_461_538_461_538_3,
            3.333_846_153_846_154,
            3.484_230_769_230_769_5,
            3.634_615_384_615_385,
        ];
        let plan = grid_over((min, max), (0.0, 1.0), count, 1);
        for k in 0..count {
            let b = cell_boundary(min, max, count, k);
            assert_eq!(
                b, boundaries[k as usize],
                "boundary {k} is not where it was"
            );
            assert_eq!(
                assign_stratum(&plan, b, 0.5),
                Stratum::Grid { row: 0, col: k },
                "boundary {k} = {b}"
            );
            if k > 0 {
                let below = f64::from_bits(b.to_bits() - 1);
                assert_eq!(
                    assign_stratum(&plan, below, 0.5),
                    Stratum::Grid { row: 0, col: k - 1 },
                    "one ULP below boundary {k}"
                );
            }
        }
        // The bed's max edge is closed and belongs to the last cell.
        assert_eq!(
            assign_stratum(&plan, max, 0.5),
            Stratum::Grid {
                row: 0,
                col: count - 1
            }
        );

        // Separator rows pin association edge cases not covered by the primary
        // thirteen fixtures, including power-of-two counts 2 and 16.
        let separators = [
            // count 2: C differs here, so "any association agrees at a power
            // of two" is false at the very count that fixture uses.
            (0.1_f64, 0.5_f64, 2u32, 1u32, 0.300_000_000_000_000_04_f64),
            // count 16, a power of two: C and D both differ.
            (0.4, 2.4, 16, 3, 0.775),
            // A, C and D differ.
            (0.4, 2.4, 14, 9, 1.685_714_285_714_286),
            // B, C and D differ.
            (0.3, 2.3, 13, 12, 2.146_153_846_153_845_6),
        ];
        for (lo, hi, cells, k, want) in separators {
            assert_eq!(
                cell_boundary(lo, hi, cells, k),
                want,
                "bed [{lo}, {hi}], {cells} cells, boundary {k}"
            );
        }
    }

    #[test]
    fn the_dwell_radius_boundary_is_inclusive() {
        let config = dwell_config();
        // Anchor at the origin, so the distance is the coordinate itself and
        // the comparison is against the very same f64 the config holds.
        let at = |x: f64| -> Vec<TipSample> {
            (0..61)
                .map(|i| sample(10 * i, [if i % 2 == 0 { 0.0 } else { x }, 0.0, 0.0], 1e-4))
                .collect()
        };
        let exact = at(config.radius_m);
        assert_eq!(
            distance(exact[1].position_m, exact[0].position_m),
            config.radius_m,
            "the fixture must sit exactly on the boundary"
        );
        let dwells = detect_dwells(&exact, &config);
        assert_eq!(dwells.len(), 1, "{dwells:?}");
        assert_eq!(dwells[0].samples, 61);

        // One ULP beyond: every candidate collapses to a single sample, so
        // nothing survives the duration gate.
        let beyond = at(f64::from_bits(config.radius_m.to_bits() + 1));
        assert!(distance(beyond[1].position_m, beyond[0].position_m) > config.radius_m);
        assert_eq!(detect_dwells(&beyond, &config), vec![]);
    }

    #[test]
    fn the_gap_threshold_is_the_decimal_the_config_declares() {
        // (literal as written in the config, its nanosecond count as an
        // independent integer literal).
        let cases: [(&str, i64); 12] = [
            ("0.05", 50_000_000),
            ("0.1", 100_000_000),
            ("0.2", 200_000_000),
            ("0.25", 250_000_000),
            ("0.5", 500_000_000),
            ("0.3", 300_000_000),
            ("0.6", 600_000_000),
            ("0.7", 700_000_000),
            ("0.011", 11_000_000),
            ("0.013", 13_000_000),
            // `floor` lands one nanosecond short here…
            ("4.1", 4_100_000_000),
            // …and `ceil` one nanosecond long here.
            ("0.067", 67_000_000),
        ];
        // Two 30-sample halves at 100 Hz (290 ms each, both over the 250 ms
        // minimum on their own), separated by the gap under test. Every
        // literal above is at least 11 ms — above the 10 ms sample spacing —
        // so the separating gap is the only thing that can close a
        // candidate.
        let run = |gap_ns: i64| -> Vec<TipSample> {
            let mut samples: Vec<TipSample> = (0..30)
                .map(|i| sample(10 * i, [1.0, 1.0, 0.0], 1e-4))
                .collect();
            let resume = 290_000_000 + gap_ns;
            samples.extend((0..30).map(|i| TipSample {
                stamp: Timestamp::from_nanos(resume + 10_000_000 * i),
                position_m: [1.0, 1.0, 0.0],
                mean_marker_error: 1e-4,
            }));
            samples
        };
        for (literal, gap_ns) in cases {
            let config = dwell_from_toml(&format!(
                "\
[dwell]
radius_m = 0.005
min_duration_s = 0.25
min_samples = 5
max_gap_s = {literal}"
            ));
            assert_eq!(
                config.max_gap_ns, gap_ns,
                "`max_gap_s = {literal}` must resolve to {gap_ns} ns"
            );
            // Exactly the bound: one dwell spanning both halves.
            let joined = detect_dwells(&run(gap_ns), &config);
            assert_eq!(joined.len(), 1, "{literal}: {joined:?}");
            assert_eq!(joined[0].samples, 60, "{literal}");
            // NULL control — the mechanism removed by one nanosecond: two
            // dwells, each half on its own.
            let split = detect_dwells(&run(gap_ns + 1), &config);
            assert_eq!(split.len(), 2, "{literal}: {split:?}");
            assert_eq!(split[0].samples, 30, "{literal}");
            assert_eq!(split[1].samples, 30, "{literal}");
        }
    }

    /// The same for the duration gate, which is inclusive ("at least"): a
    /// window spanning exactly the declared decimal is a dwell, one
    /// nanosecond short is not.
    ///
    /// The threshold is a decimal in a config string and the span is an
    /// integer nanosecond literal, as above.
    ///
    /// What it would fail on: `ceil(min_duration_s × 1e9)` lands one
    /// nanosecond above the decimal on **`0.067`** (`67000000.00000001`), so
    /// the exactly-67 ms window is rejected where acceptance is asserted;
    /// `floor` lands one nanosecond below on **`4.1`**
    /// (`4099999999.9999995`), so the one-nanosecond-short window is
    /// admitted where the NULL control asserts refusal. `0.5` and `0.3` are
    /// integral under all three roundings and are here as controls — they
    /// pin the operator, not the conversion.
    #[test]
    fn the_duration_threshold_is_the_decimal_the_config_declares() {
        for (literal, span_ns) in [
            ("0.5", 500_000_000i64),
            ("0.3", 300_000_000),
            ("4.1", 4_100_000_000),
            ("0.067", 67_000_000),
        ] {
            let config = dwell_from_toml(&format!(
                "\
[dwell]
radius_m = 0.005
min_duration_s = {literal}
min_samples = 5
max_gap_s = 5.0"
            ));
            assert_eq!(config.min_duration_ns, span_ns, "{literal}");
            // Five samples evenly spanning the threshold plus a sixth at
            // the instant under test, so every inter-sample gap is a fifth
            // of the span and well inside `max_gap_s`.
            let run = |last_ns: i64| -> Vec<TipSample> {
                let mut samples: Vec<TipSample> = (0..5)
                    .map(|i| TipSample {
                        stamp: Timestamp::from_nanos(i * (span_ns / 5)),
                        position_m: [1.0, 1.0, 0.0],
                        mean_marker_error: 1e-4,
                    })
                    .collect();
                samples.push(TipSample {
                    stamp: Timestamp::from_nanos(last_ns),
                    position_m: [1.0, 1.0, 0.0],
                    mean_marker_error: 1e-4,
                });
                samples
            };
            let dwells = detect_dwells(&run(span_ns), &config);
            assert_eq!(dwells.len(), 1, "{literal}: {dwells:?}");
            assert_eq!(dwells[0].samples, 6, "{literal}");
            assert_eq!(dwells[0].duration_ns, span_ns, "{literal}");
            // NULL control: one nanosecond short of the threshold, nothing.
            assert_eq!(
                detect_dwells(&run(span_ns - 1), &config),
                vec![],
                "{literal}"
            );
        }
    }

    #[test]
    fn the_rounding_survey_reproduces_over_a_stated_population() {
        let (mut total, mut floor_misses, mut ceil_misses, mut round_misses) =
            (0u32, 0u32, 0u32, 0u32);
        for j in 0..=9u32 {
            for k in 1..=1000u64 {
                let scale = 10u64.pow(j);
                let text = if j == 0 {
                    format!("{k}")
                } else {
                    format!("{}.{:0width$}", k / scale, k % scale, width = j as usize)
                };
                let parsed: f64 = text.parse().unwrap();
                // The doc comment's contrast, measured rather than assumed:
                // both operands are exact, so the division returns the same
                // `f64` the text parses to — on every member, not on average.
                #[allow(
                    clippy::cast_precision_loss,
                    reason = "k <= 1000 and 10^j <= 10^9 are both exact in f64"
                )]
                let divided = k as f64 / scale as f64;
                assert_eq!(parsed.to_bits(), divided.to_bits(), "{text}");
                let intended = k * 10u64.pow(9 - j);
                #[allow(clippy::cast_precision_loss, reason = "intended is far below 2^53")]
                let intended_f = intended as f64;
                let scaled = parsed * 1e9;
                total += 1;
                if scaled.floor() != intended_f {
                    floor_misses += 1;
                }
                if scaled.ceil() != intended_f {
                    ceil_misses += 1;
                }
                if scaled.round() != intended_f {
                    round_misses += 1;
                }
            }
        }
        assert_eq!(total, 10_000);
        assert_eq!(
            round_misses, 0,
            "round-to-nearest recovers every decimal here"
        );
        assert_eq!(floor_misses, 187, "floor misses ~1.9 % of them");
        assert_eq!(ceil_misses, 190, "ceil misses ~1.9 % of them");
        // The two worked examples the module docs name, each checked directly
        // so a reader can verify one without running the population.
        let four_one: f64 = "4.1".parse().unwrap();
        assert_eq!((four_one * 1e9).floor(), 4_099_999_999.0);
        let sixty_seven: f64 = "0.067".parse().unwrap();
        assert_eq!((sixty_seven * 1e9).ceil(), 67_000_001.0);
        // The module docs' named decimal above the `2⁵¹` bound, and the
        // premise its status as a miss rests on: the product is an exact
        // half-nanosecond tie, so it misses only because `f64::round`
        // resolves ties away from zero. Under round-half-to-even it would
        // land back on the even `…000` and recover.
        let above_bound: f64 = "4194305.572173".parse().unwrap();
        let scaled = above_bound * 1e9;
        assert_eq!(scaled, 4_194_305_572_173_000.5_f64);
        assert_eq!(scaled.round(), 4_194_305_572_173_001.0);
    }

    /// A threshold that does not resolve to a whole number of nanoseconds
    /// in `1..=2^53` is refused at config-validation time, by field name —
    /// not clamped to zero (which would make every gap over-long, or every
    /// duration acceptable) and not saturated.
    ///
    /// What it would fail on: a conversion that returned `0` for a
    /// sub-nanosecond threshold, or that let `seconds × 1e9` saturate into
    /// an `i64` cast for an over-large one.
    #[test]
    fn a_threshold_outside_nanosecond_resolution_is_refused_by_field() {
        let cases = [
            ("max_gap_s = 0.05", "max_gap_s = 4e-10", "dwell.max_gap_s"),
            (
                "min_duration_s = 0.5",
                "min_duration_s = 4e-10",
                "dwell.min_duration_s",
            ),
            ("max_gap_s = 0.05", "max_gap_s = 1e12", "dwell.max_gap_s"),
            (
                "min_duration_s = 0.5",
                "min_duration_s = 1e12",
                "dwell.min_duration_s",
            ),
        ];
        for (from, to, field) in cases {
            let text = config_toml("[sigma]\npenetration_m = 0.003").replace(from, to);
            assert!(text.contains(to), "replacement `{from}` did not apply");
            let err = CaptureConfig::parse(&text, Path::new("capture.toml")).unwrap_err();
            match err {
                CaptureError::ConfigInvalid {
                    field: got, reason, ..
                } => {
                    assert_eq!(got, field, "{to}");
                    assert!(reason.contains("nanosecond"), "{to}: {reason}");
                }
                other => panic!("{to}: expected ConfigInvalid, got {other:?}"),
            }
        }
        // The control: one nanosecond, the smallest threshold that does
        // resolve, is accepted for both fields.
        let text = config_toml("[sigma]\npenetration_m = 0.003")
            .replace("max_gap_s = 0.05", "max_gap_s = 1e-9")
            .replace("min_duration_s = 0.5", "min_duration_s = 1e-9");
        let dwell = CaptureConfig::parse(&text, Path::new("capture.toml"))
            .unwrap()
            .dwell;
        assert_eq!(dwell.max_gap_ns, 1);
        assert_eq!(dwell.min_duration_ns, 1);

        // **The cap's value, not merely that some large value is refused.**
        // `9007199.254740992 s` is exactly 2^53 ns and `9007199.254740994 s`
        // is exactly one f64 step above it. Without this pair, moving
        // `MAX_THRESHOLD_NS` to any larger number leaves the suite green —
        // and the "a two-sample window can never overflow" bound in
        // `detect_dwells`' docs is a consequence of this exact value.
        let at_cap = config_toml("[sigma]\npenetration_m = 0.003")
            .replace("max_gap_s = 0.05", "max_gap_s = 9007199.254740992");
        assert_eq!(
            CaptureConfig::parse(&at_cap, Path::new("capture.toml"))
                .unwrap()
                .dwell
                .max_gap_ns,
            9_007_199_254_740_992,
        );
        let past_cap = config_toml("[sigma]\npenetration_m = 0.003")
            .replace("max_gap_s = 0.05", "max_gap_s = 9007199.254740994");
        match CaptureConfig::parse(&past_cap, Path::new("capture.toml")).unwrap_err() {
            CaptureError::ConfigInvalid { field, .. } => assert_eq!(field, "dwell.max_gap_s"),
            other => panic!("expected ConfigInvalid, got {other:?}"),
        }
    }

    /// A threshold landing exactly halfway between two nanoseconds resolves
    /// **down** for `max_gap_s` and **up** for `min_duration_s` — the
    /// direction that refuses more in each case (module docs).
    ///
    /// `1.5e-9 s` is 1.5 ns exactly. What it would fail on: the opposite
    /// tie. With `max_gap_s` rounding up to 2 ns a 2 ns gap would be bridged
    /// and the first assertion would see one dwell; with `min_duration_s`
    /// rounding down to 1 ns a 1 ns window would be admitted and the second
    /// would see one instead of none. The NULL control at the end shows the
    /// fixtures are not vacuous: at 2 ns the duration gate does admit.
    #[test]
    fn a_half_nanosecond_tie_resolves_toward_refusal() {
        let gap = dwell_from_toml(
            "\
[dwell]
radius_m = 0.005
min_duration_s = 1e-9
min_samples = 2
max_gap_s = 1.5e-9",
        );
        assert_eq!(gap.max_gap_ns, 1, "the gap tie rounds down");
        let two_ns_apart = vec![
            TipSample {
                stamp: Timestamp::from_nanos(0),
                position_m: [1.0, 1.0, 0.0],
                mean_marker_error: 1e-4,
            },
            TipSample {
                stamp: Timestamp::from_nanos(2),
                position_m: [1.0, 1.0, 0.0],
                mean_marker_error: 1e-4,
            },
        ];
        assert_eq!(detect_dwells(&two_ns_apart, &gap), vec![]);

        let duration = dwell_from_toml(
            "\
[dwell]
radius_m = 0.005
min_duration_s = 1.5e-9
min_samples = 2
max_gap_s = 1e-6",
        );
        assert_eq!(duration.min_duration_ns, 2, "the duration tie rounds up");
        let one_ns_apart = vec![
            TipSample {
                stamp: Timestamp::from_nanos(0),
                position_m: [1.0, 1.0, 0.0],
                mean_marker_error: 1e-4,
            },
            TipSample {
                stamp: Timestamp::from_nanos(1),
                position_m: [1.0, 1.0, 0.0],
                mean_marker_error: 1e-4,
            },
        ];
        assert_eq!(detect_dwells(&one_ns_apart, &duration), vec![]);
        // NULL control: two nanoseconds clears the same gate.
        let admitted = detect_dwells(&two_ns_apart, &duration);
        assert_eq!(admitted.len(), 1, "{admitted:?}");
        assert_eq!(admitted[0].duration_ns, 2);
    }

    /// Stratum assignment on a **dyadic** bed, where the cell arithmetic is
    /// exact: clusters first, interior boundaries in the upper cell, bed max
    /// edges closed, outside → unplanned.
    #[test]
    fn stratum_assignment_covers_grid_cluster_edges_and_unplanned() {
        let plan = plan();
        // Grid cells (cols index x, rows index y; cells are [min, next)).
        assert_eq!(
            assign_stratum(&plan, 0.25, 0.25),
            Stratum::Grid { row: 0, col: 0 }
        );
        assert_eq!(
            assign_stratum(&plan, 1.5, 0.25),
            Stratum::Grid { row: 0, col: 1 }
        );
        assert_eq!(
            assign_stratum(&plan, 0.25, 1.5),
            Stratum::Grid { row: 1, col: 0 }
        );
        // Interior edge x = 1.0 belongs to the upper cell (half-open).
        assert_eq!(
            assign_stratum(&plan, 1.0, 0.0),
            Stratum::Grid { row: 0, col: 1 }
        );
        // The bed's max corner belongs to the last cell (closed max edge).
        assert_eq!(
            assign_stratum(&plan, 2.0, 2.0),
            Stratum::Grid { row: 1, col: 1 }
        );
        // Inside the cluster: the cluster wins over the grid cell under it.
        assert_eq!(
            assign_stratum(&plan, 0.75, 0.75),
            Stratum::Cluster("crater_rim".to_owned())
        );
        // Cluster edges are closed.
        assert_eq!(
            assign_stratum(&plan, 0.5, 0.5),
            Stratum::Cluster("crater_rim".to_owned())
        );
        // Off the bed entirely: unplanned, not dropped and not an error.
        assert_eq!(assign_stratum(&plan, 3.0, 1.0), Stratum::Unplanned);
        assert_eq!(assign_stratum(&plan, -0.1, 0.5), Stratum::Unplanned);
    }

    /// Coverage against the plan is exact: per-stratum target vs captured,
    /// unplanned counted separately, empty strata still reported.
    #[test]
    fn coverage_report_is_exact_and_reports_unplanned() {
        let plan = plan();
        let assigned = vec![
            Stratum::Grid { row: 0, col: 0 },
            Stratum::Grid { row: 0, col: 0 },
            Stratum::Grid { row: 1, col: 1 },
            Stratum::Cluster("crater_rim".to_owned()),
            Stratum::Unplanned,
        ];
        let (rows, unplanned) = coverage(&plan, &assigned).unwrap();
        // 1 cluster + 4 grid cells, cluster first, grid row-major.
        assert_eq!(rows.len(), 5);
        assert_eq!(
            rows[0],
            CoverageRow {
                stratum: "cluster:crater_rim".to_owned(),
                target: 20,
                captured: 1
            }
        );
        assert_eq!(
            rows[1],
            CoverageRow {
                stratum: "grid:r0:c0".to_owned(),
                target: 10,
                captured: 2
            }
        );
        assert_eq!(
            rows[2],
            CoverageRow {
                stratum: "grid:r0:c1".to_owned(),
                target: 10,
                captured: 0
            }
        );
        assert_eq!(
            rows[3],
            CoverageRow {
                stratum: "grid:r1:c0".to_owned(),
                target: 10,
                captured: 0
            }
        );
        assert_eq!(
            rows[4],
            CoverageRow {
                stratum: "grid:r1:c1".to_owned(),
                target: 10,
                captured: 1
            }
        );
        assert_eq!(unplanned, 1);
    }

    // -- tip trajectory ----------------------------------------------------

    /// Records one wand pose per entry with the container's **record**
    /// stamps strictly increasing in entry order, while each **payload**
    /// stamp is whatever the entry says. That is the shape the ordering
    /// refusal exists for: the container's canonical order is intact and
    /// the replayer accepts it, but `RigidBodySample::stamp` — the field
    /// `tip_trajectory` actually reads — is not monotone.
    fn session_bytes_with_record_order(
        poses: &[(i64, Pose<Body, World>, f64)],
        wand: u32,
    ) -> Vec<u8> {
        let header = SessionHeader::new(ConfigHash::from_bytes([0; 32]), String::new());
        let mut recorder = SessionRecorder::new(header).unwrap();
        for (i, (ms, pose, mme)) in poses.iter().enumerate() {
            recorder
                .record(&SessionEvent::Observation(Observation {
                    source: SourceId::new(1),
                    seq: i as u64,
                    stamp: Timestamp::from_nanos(i as i64 * 10_000_000),
                    payload: Payload::Poses(vec![auga_core::RigidBodySample {
                        body: BodyId::new(wand),
                        stamp: Timestamp::from_nanos(ms * 1_000_000),
                        pose: *pose,
                        mean_marker_error: *mme,
                    }]),
                }))
                .unwrap();
        }
        recorder.finish().unwrap()
    }

    /// As [`session_bytes_with_record_order`], but the payload stamp is
    /// given in **nanoseconds**, so a sub-millisecond inversion can be built.
    fn session_bytes_with_record_order_ns(
        poses: &[(i64, Pose<Body, World>, f64)],
        wand: u32,
    ) -> Vec<u8> {
        let header = SessionHeader::new(ConfigHash::from_bytes([0; 32]), String::new());
        let mut recorder = SessionRecorder::new(header).unwrap();
        for (i, (ns, pose, mme)) in poses.iter().enumerate() {
            recorder
                .record(&SessionEvent::Observation(Observation {
                    source: SourceId::new(1),
                    seq: i as u64,
                    stamp: Timestamp::from_nanos(i as i64 * 10_000_000),
                    payload: Payload::Poses(vec![auga_core::RigidBodySample {
                        body: BodyId::new(wand),
                        stamp: Timestamp::from_nanos(*ns),
                        pose: *pose,
                        mean_marker_error: *mme,
                    }]),
                }))
                .unwrap();
        }
        recorder.finish().unwrap()
    }

    /// Records nanosecond poses with the same enclosing observation stamp.
    fn session_bytes_with_matching_stamps_ns(
        poses: &[(i64, Pose<Body, World>, f64)],
        wand: u32,
    ) -> Vec<u8> {
        let header = SessionHeader::new(ConfigHash::from_bytes([0; 32]), String::new());
        let mut recorder = SessionRecorder::new(header).unwrap();
        for (i, (ns, pose, mme)) in poses.iter().enumerate() {
            let stamp = Timestamp::from_nanos(*ns);
            recorder
                .record(&SessionEvent::Observation(Observation {
                    source: SourceId::new(1),
                    seq: i as u64,
                    stamp,
                    payload: Payload::Poses(vec![auga_core::RigidBodySample {
                        body: BodyId::new(wand),
                        stamp,
                        pose: *pose,
                        mean_marker_error: *mme,
                    }]),
                }))
                .unwrap();
        }
        recorder.finish().unwrap()
    }

    /// Records one wand pose sample per entry through the real recorder.
    fn session_bytes(poses: &[(i64, Pose<Body, World>, f64)], wand: u32) -> Vec<u8> {
        let header = SessionHeader::new(ConfigHash::from_bytes([0; 32]), String::new());
        let mut recorder = SessionRecorder::new(header).unwrap();
        for (i, (ms, pose, mme)) in poses.iter().enumerate() {
            let stamp = Timestamp::from_nanos(ms * 1_000_000);
            recorder
                .record(&SessionEvent::Observation(Observation {
                    source: SourceId::new(1),
                    seq: i as u64,
                    stamp,
                    payload: Payload::Poses(vec![auga_core::RigidBodySample {
                        body: BodyId::new(wand),
                        stamp,
                        pose: *pose,
                        mean_marker_error: *mme,
                    }]),
                }))
                .unwrap();
        }
        recorder.finish().unwrap()
    }

    /// Tip positions are `R·p + t` to numerical precision — checked against
    /// an analytically known case and against an independent rotation of
    /// the offset.
    #[test]
    fn tip_trajectory_is_r_p_plus_t_exactly() {
        let p = [0.1, -0.05, 0.21];
        // Analytic case: 90° about +z maps p to (0.05, 0.1, 0.21).
        let quarter =
            Rotation::from_axis_angle([0.0, 0.0, 1.0], core::f64::consts::FRAC_PI_2).unwrap();
        let poses = vec![
            (
                0i64,
                Pose::<Body, World>::from_parts(BodyId::new(7), (), [10.0, 20.0, 30.0], quarter)
                    .expect("finite pose"),
                1e-4,
            ),
            (
                10i64,
                Pose::<Body, World>::from_parts(
                    BodyId::new(7),
                    (),
                    [1.0, 2.0, 3.0],
                    Rotation::from_axis_angle([0.577, 0.577, 0.578], 1.1).unwrap(),
                )
                .expect("finite pose"),
                2e-4,
            ),
        ];
        let bytes = session_bytes(&poses, 7);
        let replayer = SessionReplayer::open(&bytes).unwrap();
        let tips = tip_trajectory(&replayer, BodyId::new(7), p).unwrap();
        assert_eq!(tips.len(), 2);

        let analytic = [10.0 + 0.05, 20.0 + 0.1, 30.0 + 0.21];
        for (got, want) in tips[0].position_m.iter().zip(analytic) {
            assert!((got - want).abs() < 1e-12, "{tips:?}");
        }
        // Independent check via rotate_vector + translation.
        for (tip, (_, pose, mme)) in tips.iter().zip(&poses) {
            let rp = pose.rotation().rotate_vector(p);
            let t = pose.translation();
            for axis in 0..3 {
                assert!((tip.position_m[axis] - (rp[axis] + t[axis])).abs() < 1e-12);
            }
            assert_eq!(tip.mean_marker_error, *mme);
        }
        assert_eq!(tips[0].stamp.as_nanos(), 0);
        assert_eq!(tips[1].stamp.as_nanos(), 10_000_000);
    }

    #[test]
    fn tip_trajectory_rejects_pose_stamp_different_from_record_stamp() {
        let pose = Pose::<Body, World>::from_parts(
            BodyId::new(7),
            (),
            [1.0, 2.0, 3.0],
            Rotation::identity(),
        )
        .expect("finite pose");
        let bytes = session_bytes_with_record_order(&[(1, pose, 0.0)], 7);
        let replayer = SessionReplayer::open(&bytes).unwrap();
        let error = tip_trajectory(&replayer, BodyId::new(7), [0.0; 3]).unwrap_err();
        assert_eq!(
            error.to_string(),
            "pose sample stamp differs from containing corrected observation"
        );
    }

    /// An absent wand body names the bodies that do exist.
    #[test]
    fn absent_body_is_an_error_naming_present_bodies() {
        let pose = Pose::<Body, World>::from_parts(
            BodyId::new(7),
            (),
            [0.0, 0.0, 0.0],
            Rotation::identity(),
        )
        .expect("finite pose");
        let bytes = session_bytes(&[(0, pose, 1e-4)], 7);
        let replayer = SessionReplayer::open(&bytes).unwrap();
        let err = tip_trajectory(&replayer, BodyId::new(3), [0.0; 3]).unwrap_err();
        assert_eq!(
            err,
            CaptureError::BodyNotFound {
                body: 3,
                seen: "7".to_owned()
            }
        );
    }

    // -- end to end over a real session ------------------------------------

    /// A pivot artifact constructed directly (fields are honest: an
    /// accepted-fit-shaped artifact for the capture tests).
    fn artifact(body: u32, tip_offset_m: [f64; 3], rms_m: f64) -> PivotArtifact {
        PivotArtifact {
            format_version: ARTIFACT_FORMAT_VERSION,
            fit: ArtifactFit {
                body,
                tip_offset_m,
                pivot_world_m: [0.0; 3],
                rms_m,
                rotation_spread: 0.5,
                sample_count: 60,
            },
            session: crate::pivot_artifact::SessionIdentity {
                config_hash: "00".repeat(32),
                calibration_hash: "11".repeat(32),
                stream_hash: "22".repeat(32),
            },
        }
    }

    /// Full chain over a recorded session: dwells → points with composed
    /// σ_gt, strata assigned, coverage exact, header identities carried.
    #[test]
    fn capture_over_a_recorded_session_composes_points_and_coverage() {
        let wand = 3;
        let p = [0.1, 0.0, 0.2];
        // Identity rotations: tip = p + t, so t = target − p.
        let place = |target: [f64; 3]| [target[0] - p[0], target[1] - p[1], target[2] - p[2]];
        // Dwell 1 inside the cluster; dwell 2 in grid r1c1; plus motion and
        // one dwell far off the bed (unplanned).
        let mut poses = Vec::new();
        let push_dwell = |poses: &mut Vec<(i64, Pose<Body, World>, f64)>,
                          start_ms: i64,
                          target: [f64; 3]| {
            for i in 0..60i64 {
                poses.push((
                    start_ms + 10 * i,
                    Pose::from_parts(BodyId::new(wand), (), place(target), Rotation::identity())
                        .expect("finite pose"),
                    2.0e-4,
                ));
            }
        };
        push_dwell(&mut poses, 0, [0.75, 0.75, 0.1]);
        for i in 0..20i64 {
            poses.push((
                600 + 10 * i,
                Pose::from_parts(
                    BodyId::new(wand),
                    (),
                    place([0.75 + 0.05 * (i as f64 + 1.0), 0.75, 0.1]),
                    Rotation::identity(),
                )
                .expect("finite pose"),
                2.0e-4,
            ));
        }
        push_dwell(&mut poses, 900, [1.5, 1.5, 0.05]);
        push_dwell(&mut poses, 1800, [5.0, 5.0, 0.0]);

        let bytes = session_bytes(&poses, wand);
        let replayer = SessionReplayer::open(&bytes).unwrap();
        let artifact = artifact(wand, p, 2.0e-4);
        let config = CaptureConfig::parse(
            &config_toml("[sigma]\npenetration_m = 0.003"),
            Path::new("capture.toml"),
        )
        .unwrap();

        let file = capture_ground_truth(&replayer, &artifact, &config).unwrap();
        assert_eq!(file.format_version, OUTPUT_FORMAT_VERSION);
        assert_eq!(file.points.len(), 3);
        assert_eq!(file.unplanned_points, 1);

        let expected = [
            ([0.75, 0.75, 0.1], "cluster:crater_rim"),
            ([1.5, 1.5, 0.05], "grid:r1:c1"),
            ([5.0, 5.0, 0.0], "unplanned"),
        ];
        for (point, (position, stratum)) in file.points.iter().zip(expected) {
            for (got, want) in point.position_m.iter().zip(position) {
                assert!((got - want).abs() < 1e-12, "{point:?}");
            }
            assert_eq!(point.stratum, stratum);
            // Zero-scatter dwells: σ_gt = √(mme² + pivot² + penetration²)
            // exactly, reproduced by hand.
            let by_hand = (2.0e-4_f64 * 2.0e-4 + 2.0e-4 * 2.0e-4 + 0.003 * 0.003).sqrt();
            assert!((point.sigma_gt_m - by_hand).abs() < 1e-15, "{point:?}");
            assert!(point.sigma.scatter_m < 1e-12);
            assert_eq!(point.sigma.penetration_m, 0.003);
            assert_eq!(point.sigma.pivot_m, 2.0e-4);
            assert_eq!(point.dwell.samples, 60);
            assert!((point.dwell.duration_s - 0.59).abs() < 1e-12);
        }

        // Coverage: cluster 1/20, r1c1 1/10, other cells 0/10.
        let row = |label: &str| {
            file.coverage
                .iter()
                .find(|r| r.stratum == label)
                .unwrap()
                .clone()
        };
        assert_eq!(row("cluster:crater_rim").captured, 1);
        assert_eq!(row("grid:r1:c1").captured, 1);
        assert_eq!(row("grid:r0:c0").captured, 0);

        // Header: identities and the σ terms used.
        assert_eq!(file.header.body, wand);
        assert_eq!(file.header.material.penetration_sigma_m, 0.003);
        assert_eq!(file.header.pivot_artifact.rms_m, 2.0e-4);
        assert_eq!(
            file.header.pivot_artifact.rotation_spread,
            artifact.fit.rotation_spread
        );
        assert_eq!(file.header.pivot_artifact.rotation_spread, 0.5);
        assert_eq!(
            file.header.pivot_artifact.session_stream_hash,
            "22".repeat(32)
        );
        assert_eq!(
            file.header.session.config_hash,
            ConfigHash::from_bytes([0; 32]).to_hex()
        );
        assert_eq!(file.header.config.dwell.radius_m, 0.005);

        // The file round-trips through its own TOML form.
        let text = toml::to_string(&file).unwrap();
        let back: GroundTruthFile = toml::from_str(&text).unwrap();
        assert_eq!(back, file);
    }

    #[test]
    fn point_without_sigma_gt_is_unrepresentable() {
        let with_sigma = r#"
position_m = [1.0, 2.0, 3.0]
sigma_gt_m = 0.0031
stratum = "unplanned"
t_start_ns = 0
t_end_ns = 590000000

[sigma]
scatter_m = 0.001
mean_marker_error_m = 0.0002
tracking_m = 0.00102
pivot_m = 0.0002
penetration_m = 0.003

[dwell]
samples = 60
duration_s = 0.59
scatter_m = 0.001
"#;
        assert!(toml::from_str::<GtPoint>(with_sigma).is_ok());
        let without = with_sigma.replace("sigma_gt_m = 0.0031\n", "");
        let err = toml::from_str::<GtPoint>(&without).unwrap_err();
        assert!(err.to_string().contains("sigma_gt_m"), "{err}");
    }

    // -- the sweep refusal -------------------------------------------------

    /// `n` samples at 100 Hz on a circle of radius `radius_m` about
    /// `centre`, travelled at `speed_m_s`, and the straight-line run of the
    /// same speed, sample count and travelled distance.
    fn circle_and_straight(
        centre: [f64; 3],
        radius_m: f64,
        speed_m_s: f64,
        n: i64,
    ) -> (Vec<TipSample>, Vec<TipSample>) {
        let step_rad = speed_m_s * 0.01 / radius_m;
        #[allow(clippy::cast_precision_loss, reason = "n is 300 in every caller")]
        let at = |i: i64| i as f64;
        let circle = (0..n)
            .map(|i| {
                let a = at(i) * step_rad;
                sample(
                    10 * i,
                    [
                        centre[0] + radius_m * a.cos(),
                        centre[1] + radius_m * a.sin(),
                        centre[2],
                    ],
                    1e-4,
                )
            })
            .collect();
        // The control steps by the circle's own **chord**, so it covers the
        // identical distance in the identical time and differs from the
        // circle in exactly one thing: it never comes back.
        let chord_m = 2.0 * radius_m * (step_rad / 2.0).sin();
        let straight = (0..n)
            .map(|i| {
                sample(
                    10 * i,
                    [centre[0] + chord_m * at(i), centre[1], centre[2]],
                    1e-4,
                )
            })
            .collect();
        (circle, straight)
    }

    /// Total path length of a trajectory, metres.
    fn travelled_m(samples: &[TipSample]) -> f64 {
        samples
            .windows(2)
            .map(|w| distance(w[0].position_m, w[1].position_m))
            .sum()
    }

    #[test]
    fn the_sweep_gate_is_on_displacement_not_travel() {
        let config = dwell_config();
        // An independent Euclidean norm — plain multiplies and adds, no `fma`
        // and no call to `distance` — so the fixture properties asserted with
        // it cannot be made true by the same edit they are meant to catch.
        let norm = |a: [f64; 3], b: [f64; 3]| {
            let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
            (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
        };
        // (speed, travelled mm, window samples, scatter mm, nearest sample mm)
        let expected = [
            (0.010, 29.9, 279usize, 1.992, 1.817),
            (0.100, 295.9, 300, 2.000, 1.990),
            (0.500, 1135.0, 300, 2.000, 1.994),
        ];
        for (speed_m_s, travel_mm, samples, scatter_mm, nearest_mm) in expected {
            let (circle, straight) = circle_and_straight([1.0, 1.0, 0.0], 0.002, speed_m_s, 300);
            assert!(
                (travelled_m(&circle) * 1e3 - travel_mm).abs() < 0.05,
                "{speed_m_s}: travelled {} mm, expected {travel_mm}",
                travelled_m(&circle) * 1e3
            );
            // The *path* is not inside half a radius: its samples reach a full
            // diameter, 4 mm, from where the first window anchored. Only the
            // net displacement is bounded.
            let excursion = circle
                .iter()
                .map(|s| norm(s.position_m, circle[0].position_m))
                .fold(0.0_f64, f64::max);
            assert!(
                (excursion * 1e3 - 4.0).abs() < 0.002,
                "{speed_m_s}: excursion {} mm",
                excursion * 1e3
            );
            let dwells = detect_dwells(&circle, &config);
            assert_eq!(dwells.len(), 1, "{speed_m_s}: {dwells:?}");
            assert_eq!(dwells[0].samples, samples, "{speed_m_s}");
            // The published centroid is a position the tip never occupied, and
            // `scatter_m` is the signal that says so: it is an RMS distance to
            // the centroid, so it is never below the nearest-sample distance.
            assert!(
                (dwells[0].scatter_m * 1e3 - scatter_mm).abs() < 0.002,
                "{speed_m_s}: scatter {} mm",
                dwells[0].scatter_m * 1e3
            );
            let nearest = circle
                .iter()
                .map(|s| norm(s.position_m, dwells[0].centroid_m))
                .fold(f64::INFINITY, f64::min);
            assert!(
                (nearest * 1e3 - nearest_mm).abs() < 0.002,
                "{speed_m_s}: nearest sample {} mm",
                nearest * 1e3
            );
            assert!(dwells[0].scatter_m >= nearest, "{speed_m_s}");
            // The control travels the same distance in the same time and is
            // refused outright.
            assert!(
                (travelled_m(&straight) - travelled_m(&circle)).abs() < 1.0e-9,
                "{speed_m_s}: the control must travel the same distance ({} vs {})",
                travelled_m(&straight),
                travelled_m(&circle)
            );
            assert_eq!(detect_dwells(&straight, &config), vec![], "{speed_m_s}");
        }
    }

    /// The NULL control is the same fixture at zero speed — a stationary run
    /// of the same length and sample count — which publishes one point. That
    /// is what shows the refusals are the traverse and not the fixture.
    ///
    /// What it would fail on: any net-displacement bound above
    /// `radius_m − step`, which is what a departing window's last sample
    /// reaches. At `min_samples = 5` and 100 Hz the tightest of these
    /// traverses has `step = 0.099 mm` and a window spanning 4.95 mm, so a
    /// bound anywhere above 0.99 `radius_m` would let all four back through.
    #[test]
    fn a_traverse_publishes_nothing() {
        #[allow(
            clippy::cast_precision_loss,
            reason = "sample indices and intervals are small integers"
        )]
        let run = |speed_m_s: f64, dt_ms: i64, min_samples: usize| -> Vec<Dwell> {
            let config = dwell_from_toml(
                &DWELL_TOML.replace("min_samples = 5", &format!("min_samples = {min_samples}")),
            );
            let samples: Vec<TipSample> = (0..300)
                .map(|i| {
                    sample(
                        dt_ms * i,
                        [1.0 + speed_m_s * (dt_ms as f64 * 1e-3) * i as f64, 1.0, 0.0],
                        1e-4,
                    )
                })
                .collect();
            detect_dwells(&samples, &config)
        };
        for (speed_m_s, dt_ms, min_samples) in [
            (0.0099, 10i64, 5usize),
            (0.0099, 30, 5),
            (0.0085, 10, 60),
            (0.0085, 10, 5),
        ] {
            assert_eq!(
                run(speed_m_s, dt_ms, min_samples),
                vec![],
                "{speed_m_s} m/s, {dt_ms} ms, min_samples {min_samples}"
            );
        }
        // NULL control: the same fixtures at zero speed publish.
        for (dt_ms, min_samples) in [(10i64, 5usize), (30, 5), (10, 60)] {
            let dwells = run(0.0, dt_ms, min_samples);
            assert_eq!(dwells.len(), 1, "{dt_ms} ms, min_samples {min_samples}");
            assert_eq!(dwells[0].samples, 300);
        }
    }

    /// **A traverse publishes exactly where its window closes on something
    /// other than the radius, and an occlusion is such a something.**
    ///
    /// The proof in the module docs covers only *radius-closed, uniformly
    /// sampled* windows. This test is the two ways out of that premise, and
    /// the second is ordinary operator behaviour rather than a corner:
    ///
    /// - **terminal**: the trajectory ends inside half a radius of travel and
    ///   the truncated window clears `min_duration_s` — one point;
    /// - **gap-closed**: a 4 mm/s drag chopped by a 60 ms occlusion after
    ///   every 60 samples — a dropout above the shipped 50 ms bound — leaves
    ///   **ten** points at ten distinct positions the tip only passed through.
    ///
    /// Both honour the contract the module docs lead with, which this test
    /// also asserts directly: **every published window's net displacement is
    /// at most `radius_m/2`.** That is the statement a consumer may rely on,
    /// and it is true for both fixtures.
    ///
    /// What it would fail on: the mistaken claim that a traverse can leave "at most
    /// one" published point (the gapped fixture leaves ten); a claim that a
    /// traverse can never publish (the terminal fixture publishes one); the
    /// displacement gate being absent or widened, since then the gapped
    /// fixture's windows would not be bounded by half a radius. The NULL
    /// control for the gapped row is the **same gap pattern at zero speed**,
    /// which also publishes ten points — all at one position — so what the
    /// ten distinct positions measure is the drag and not the chopping.
    ///
    /// The last two blocks pin the **two operator levers separately**, one
    /// variable each, because the module docs used to name only one of them
    /// and named the wrong one for the inequality it stated. Varying only the
    /// periodic interval — 10, 20, 40, 50, 51 ms — moves the outcome from one
    /// terminal point to ten exactly at the 50 ms bound, so `max_gap_s`
    /// controls whether gap-closed windows *exist*. Varying only
    /// `min_duration_s` — 0.5 s against 0.7 s on the identical 60 ms-chopped
    /// fixture — moves it from ten points to none, so `min_duration_s` and
    /// `radius_m` control whether such a window can *qualify*:
    /// `v · min_duration_s` against `radius_m/2` is 2.0 mm against 2.5 mm at
    /// 0.5 s and 2.8 mm against 2.5 mm at 0.7 s. What these would fail on: any
    /// instruction that puts `max_gap_s` inside the qualifying inequality,
    /// since the 0.5/0.7 s rows move with `max_gap_s` held fixed.
    #[test]
    fn a_traverse_publishes_only_where_its_window_does_not_close_on_the_radius() {
        #[allow(clippy::cast_precision_loss, reason = "300 sample indices")]
        let samples: Vec<TipSample> = (0..300)
            .map(|i| sample(10 * i, [1.0 + 0.0099 * 0.01 * i as f64, 1.0, 0.0], 1e-4))
            .collect();
        let short =
            dwell_from_toml(&DWELL_TOML.replace("min_duration_s = 0.5", "min_duration_s = 0.2"));
        let dwells = detect_dwells(&samples, &short);
        assert_eq!(dwells.len(), 1, "{dwells:?}");
        assert_eq!(dwells[0].samples, 26);
        assert_eq!(dwells[0].t_end.as_nanos(), 2_990_000_000, "at the very end");
        assert!(
            distance(samples[299].position_m, samples[274].position_m)
                <= short.radius_m * MAX_NET_DISPLACEMENT_FRACTION
        );
        // NULL control: the same traverse under the 0.5 s gate publishes
        // nothing, so the row above is the duration gate letting it through,
        // not the displacement gate failing.
        assert_eq!(detect_dwells(&samples, &dwell_config()), vec![]);

        // -- the gapped drag, at the shipped config ------------------------
        let config = dwell_config();
        #[allow(clippy::cast_precision_loss, reason = "600 sample indices")]
        let dragged = |speed_m_s: f64, interval_ms: i64| -> Vec<TipSample> {
            let mut samples = Vec::with_capacity(600);
            let mut ms = 0i64;
            for i in 0..600i64 {
                samples.push(sample(
                    ms,
                    [1.0 + speed_m_s * 0.01 * i as f64, 1.0, 0.0],
                    1e-4,
                ));
                // A periodic interval after every 60 samples; 10 ms otherwise.
                ms += if (i + 1) % 60 == 0 { interval_ms } else { 10 };
            }
            samples
        };
        let gapped = dragged(0.004, 60);
        let points = detect_dwells(&gapped, &config);
        assert_eq!(points.len(), 10, "{points:?}");
        for point in &points {
            assert_eq!(point.samples, 60);
            assert_eq!(point.duration_ns, 590_000_000);
        }
        // Ten *distinct* positions, monotonically advancing — a row of
        // contacts where no contact happened.
        for pair in points.windows(2) {
            assert!(
                pair[1].centroid_m[0] - pair[0].centroid_m[0] > 1.0e-4,
                "{points:?}"
            );
        }
        assert!(
            (points[0].centroid_m[0] - 1.00118).abs() < 1.0e-5,
            "{points:?}"
        );
        assert!(
            (points[9].centroid_m[0] - 1.02278).abs() < 1.0e-5,
            "{points:?}"
        );
        // NULL control: the same 600 samples and the same gap pattern at zero
        // speed — ten points, every one at the same place.
        let still = detect_dwells(&dragged(0.0, 60), &config);
        assert_eq!(still.len(), 10, "{still:?}");
        for point in &still {
            assert!((point.centroid_m[0] - 1.0).abs() < 1.0e-12, "{still:?}");
        }

        // -- the two operator levers, one variable each --------------------
        // `max_gap_s` decides whether gap-closed windows exist at all. Only
        // the periodic interval changes: at or below the 50 ms bound the drag
        // is never chopped and one terminal window publishes; one millisecond
        // above it, ten do.
        for interval_ms in [10i64, 20, 40, 50] {
            let d = detect_dwells(&dragged(0.004, interval_ms), &config);
            assert_eq!(d.len(), 1, "interval {interval_ms} ms: {d:?}");
            assert_eq!(d[0].samples, 63, "interval {interval_ms} ms");
        }
        assert_eq!(
            detect_dwells(&dragged(0.004, 51), &config).len(),
            10,
            "51 ms is the first interval above the 50 ms bound"
        );
        // `min_duration_s` and `radius_m` decide whether a gap-closed window
        // can qualify at all: the window travels `v · min_duration_s`, and it
        // publishes only while that stays inside `radius_m/2` = 2.5 mm. Only
        // `min_duration_s` changes here: 0.5 s travels 2.0 mm and publishes
        // ten, 0.7 s travels 2.8 mm and publishes none.
        let slower =
            dwell_from_toml(&DWELL_TOML.replace("min_duration_s = 0.5", "min_duration_s = 0.7"));
        assert_eq!(detect_dwells(&gapped, &slower), vec![]);

        // The contract, asserted on every published window of both fixtures:
        // net displacement ≤ radius_m/2. Independent of sampling, unlike the
        // theorem.
        let bound = config.radius_m * MAX_NET_DISPLACEMENT_FRACTION;
        for (samples, published) in [(&gapped, &points), (&dragged(0.0, 60), &still)] {
            for point in published {
                let first = samples
                    .iter()
                    .find(|s| s.stamp == point.t_start)
                    .expect("the window's first sample");
                let last = samples
                    .iter()
                    .rev()
                    .find(|s| s.stamp == point.t_end)
                    .expect("the window's last sample");
                assert!(
                    distance(last.position_m, first.position_m) <= bound,
                    "{point:?}"
                );
            }
        }
    }

    #[test]
    fn two_contacts_inside_the_radius_are_recovered_only_when_jitter_crosses_the_radius() {
        let config = dwell_config();
        // A pair of 60-sample contacts `separation_m` apart with a
        // four-phase ±`jitter_m` cycle applied to both.
        let pair = |separation_m: f64, jitter_m: f64| -> Vec<TipSample> {
            let phase = |i: usize| -> [f64; 3] {
                match i % 4 {
                    0 => [jitter_m, 0.0, 0.0],
                    1 => [0.0, jitter_m, 0.0],
                    2 => [-jitter_m, 0.0, 0.0],
                    _ => [0.0, -jitter_m, 0.0],
                }
            };
            let mut samples: Vec<TipSample> = (0..60)
                .map(|i| {
                    let j = phase(i);
                    sample(10 * i as i64, [1.0 + j[0], 1.0 + j[1], j[2]], 1e-4)
                })
                .collect();
            samples.extend((0..60).map(|i| {
                let j = phase(i);
                sample(
                    600 + 10 * i as i64,
                    [1.0 + separation_m + j[0], 1.0 + j[1], j[2]],
                    1e-4,
                )
            }));
            samples
        };

        // The jitter sweep at the documented 4 mm separation.
        for jitter_m in [0.0, 0.0001, 0.0002, 0.0003, 0.0005] {
            let dwells = detect_dwells(&pair(0.004, jitter_m), &config);
            assert_eq!(dwells.len(), 1, "jitter {jitter_m}: {dwells:?}");
            assert_eq!(dwells[0].samples, 60, "jitter {jitter_m}");
            // The *second* contact. The first is gone, with no trace.
            assert!(
                (dwells[0].centroid_m[0] - 1.004).abs() < 1.0e-12,
                "jitter {jitter_m}: {dwells:?}"
            );
        }
        for (jitter_m, first_samples) in [(0.00055, 58usize), (0.0007, 58), (0.001, 59)] {
            let dwells = detect_dwells(&pair(0.004, jitter_m), &config);
            assert_eq!(dwells.len(), 2, "jitter {jitter_m}: {dwells:?}");
            assert_eq!(dwells[0].samples, first_samples, "jitter {jitter_m}");
            assert_eq!(dwells[1].samples, 60, "jitter {jitter_m}");
            assert!((dwells[0].centroid_m[0] - 1.0).abs() < 2.0e-5, "{dwells:?}");
            assert!(
                (dwells[1].centroid_m[0] - 1.004).abs() < 1.0e-12,
                "{dwells:?}"
            );
        }
        // No row, at any jitter, puts a point at the pair's midpoint.
        for jitter_m in [0.0, 0.0005, 0.001] {
            for dwell in detect_dwells(&pair(0.004, jitter_m), &config) {
                assert!(
                    (dwell.centroid_m[0] - 1.002).abs() > 1.0e-3,
                    "a point at the midpoint of the pair: {dwell:?}"
                );
            }
        }

        // The zero-jitter merge limit is exactly `radius_m/2`, not `radius_m`.
        for (separation_m, points, samples) in [
            (0.0024, 1usize, 120usize),
            (0.0025, 1, 120),
            (0.0026, 1, 60),
            (0.005, 1, 60),
        ] {
            let dwells = detect_dwells(&pair(separation_m, 0.0), &config);
            assert_eq!(dwells.len(), points, "sep {separation_m}: {dwells:?}");
            assert_eq!(dwells[0].samples, samples, "sep {separation_m}");
        }
        // Only past a full radius, where the radius test itself splits, do
        // two points appear without jitter.
        let split = detect_dwells(&pair(0.0051, 0.0), &config);
        assert_eq!(split.len(), 2, "{split:?}");
        assert_eq!(split[0].samples, 60);
        assert_eq!(split[1].samples, 60);

        // NULL control: zero separation is one contact and one point, at
        // every jitter amplitude in the sweep.
        for jitter_m in [0.0, 0.0005, 0.001] {
            let merged = detect_dwells(&pair(0.0, jitter_m), &config);
            assert_eq!(merged.len(), 1, "jitter {jitter_m}: {merged:?}");
            assert_eq!(merged[0].samples, 120, "jitter {jitter_m}");
        }

        for jitter_m in [0.0006, 0.001, 0.0024] {
            let dwells = detect_dwells(&pair(0.003, jitter_m), &config);
            assert_eq!(dwells.len(), 1, "sep 3 mm, jitter {jitter_m}: {dwells:?}");
            assert_eq!(dwells[0].samples, 120, "sep 3 mm, jitter {jitter_m}");
            assert!(
                (dwells[0].centroid_m[0] - 1.0015).abs() < 1.0e-5,
                "sep 3 mm, jitter {jitter_m}: {dwells:?}"
            );
        }
        // NULL controls on both sides of that band, on the same 3 mm pair: at
        // 0.5 mm the merged window's net displacement is 2.550 mm, outside the
        // 2.5 mm bound, and only the second contact publishes; past 2.435 mm
        // it is outside again and the pair splits. So the midpoint rows are
        // the amplitude and not the fixture.
        let below = detect_dwells(&pair(0.003, 0.0005), &config);
        assert_eq!(below.len(), 1, "{below:?}");
        assert_eq!(below[0].samples, 60);
        assert!(
            (below[0].centroid_m[0] - 1.003).abs() < 1.0e-12,
            "{below:?}"
        );
        let above = detect_dwells(&pair(0.003, 0.00244), &config);
        assert_eq!(above.len(), 2, "{above:?}");
        assert!((above[0].centroid_m[0] - 1.0).abs() < 1.0e-5, "{above:?}");
        assert!((above[1].centroid_m[0] - 1.003).abs() < 1.0e-5, "{above:?}");

        // …and the split band ends too. Above `radius_m/2` of jitter the
        // four-phase cycle's own peak-to-peak excursion `2j` exceeds the
        // radius, so no window survives at all and **both** contacts are lost.
        // That edge does not depend on the separation: every one of these five
        // publishes at 2.5 mm and is silent at 2.55 mm.
        for separation_m in [0.002, 0.003, 0.0035, 0.004, 0.0045] {
            assert!(
                !detect_dwells(&pair(separation_m, 0.0025), &config).is_empty(),
                "sep {separation_m}: 2.5 mm of jitter is exactly radius_m/2 and must still publish"
            );
            assert_eq!(
                detect_dwells(&pair(separation_m, 0.00255), &config),
                vec![],
                "sep {separation_m}: past radius_m/2 of jitter nothing survives the radius test"
            );
        }

        // **The re-merge band, which is the row a reader would not guess.**
        // Between `radius_m(4 + √6)/10` = 3.225 mm and `radius_m/√2` =
        // 3.536 mm of separation the pair splits, then **re-merges into the
        // midpoint phantom**, then splits again. At 3.5 mm the closed form puts
        // that band at `j−` = 1.5 mm to `j+` = 2.0 mm; these rows are on both
        // sides of it and inside it.
        for (jitter_m, points, samples) in [
            (0.001, 2usize, 58usize),
            (0.0015, 1, 120),
            (0.0019, 1, 120),
            (0.002, 2, 57),
        ] {
            let dwells = detect_dwells(&pair(0.0035, jitter_m), &config);
            assert_eq!(
                dwells.len(),
                points,
                "sep 3.5 mm, jitter {jitter_m}: {dwells:?}"
            );
            assert_eq!(dwells[0].samples, samples, "sep 3.5 mm, jitter {jitter_m}");
        }
        // The two inside rows sit at the pair's own midpoint, 1.00175 m — the
        // assertion that makes them the phantom rather than merely one point.
        for jitter_m in [0.0015, 0.0019] {
            let dwells = detect_dwells(&pair(0.0035, jitter_m), &config);
            assert!(
                (dwells[0].centroid_m[0] - 1.00175).abs() < 1.0e-5,
                "sep 3.5 mm, jitter {jitter_m}: {dwells:?}"
            );
        }
    }

    #[test]
    fn the_net_displacement_bound_is_inclusive() {
        let config = dwell_config();
        assert_eq!(MAX_NET_DISPLACEMENT_FRACTION, 0.5);
        assert_eq!(config.radius_m, 0.005);
        let bound = config.radius_m * 0.5;
        assert_eq!(bound, 0.0025);
        let run = |last_x: f64| -> Vec<TipSample> {
            let mut samples: Vec<TipSample> = (0..59)
                .map(|i| sample(10 * i, [0.0, 0.0, 0.0], 1e-4))
                .collect();
            samples.push(sample(590, [last_x, 0.0, 0.0], 1e-4));
            samples
        };
        let exact = run(bound);
        assert_eq!(
            distance(exact[59].position_m, exact[0].position_m),
            bound,
            "the fixture must sit exactly on the bound"
        );
        let dwells = detect_dwells(&exact, &config);
        assert_eq!(dwells.len(), 1, "{dwells:?}");
        assert_eq!(dwells[0].samples, 60);
        // NULL control: one ULP beyond, and nothing else changed. The last
        // sample is still well inside `radius_m` (2.5 mm against 5 mm), so
        // the radius test never closes the window early — every anchor's
        // window still reaches it, and every one is refused on displacement
        // alone.
        let beyond = run(f64::from_bits(bound.to_bits() + 1));
        assert!(distance(beyond[59].position_m, beyond[0].position_m) > bound);
        assert!(distance(beyond[59].position_m, beyond[0].position_m) < config.radius_m);
        assert_eq!(detect_dwells(&beyond, &config), vec![]);
    }

    /// **The pair's outcome map, measured rather than derived.**
    ///
    /// Three closed forms for "where does the pair first split" have now been
    /// proposed for this module and all three were false: `(radius_m − s)/2`
    /// alone, a three-row table built from two gates, and `max(j+, j_reach)`
    /// built from three. The gates themselves survive — each describes one
    /// comparison against one anchor — but their **composition** through a scan
    /// that re-anchors on failure is a search, not an expression: which anchor
    /// decides depends on the phase it lands on and on whether that anchor's
    /// own truncated window then clears the displacement bound.
    ///
    /// So this test asserts the *measurement* instead. It is the artifact the
    /// module docs point a reader at, and it is executed on every build.
    ///
    /// Outcome classes, **named for what the detector actually produces** and
    /// not for what one separation happens to show: **0** nothing published;
    /// **1** one point that is not the full merged window — measured, this is
    /// either a **117-sample phantom** at or near the pair's midpoint or a
    /// 57- or 60-sample point at the second contact, and which of those it is
    /// varies with the separation; **2** one 120-sample midpoint phantom;
    /// **3** two points.
    ///
    /// An earlier version of this test called class 1 "one 60-sample point at
    /// the second contact". Re-derived from the separations this test sweeps as
    /// it now stands — **seven** of them: 0.05, 0.5, 1.0, 1.5, 1.8, 1.9 and
    /// 2.5 mm — that description matches **none** of them. At **four** (0.05,
    /// 0.5, 1.0, 1.5 mm) class 1 is reached as a 117-sample phantom first and a
    /// 57-sample point after; at **two** (1.8, 1.9 mm) only the 57-sample point
    /// occurs; at 2.5 mm there is no class-1 outcome at all. The 60-sample
    /// shape exists at 2.55 mm, which the shape block below asserts directly
    /// and which this test does **not** sweep.
    ///
    /// **A count over a set is a
    /// claim about the code beside it, and it has to be re-derived whenever
    /// that set changes**, not carried. The class-1 block below asserts both
    /// shapes, so the label cannot drift from the assertions again.
    ///
    /// Below `r(√3 − 1)/2` the order as `j` grows is **2 → 1 → 0** — midpoint
    /// phantom, then one point, then silence — never class 3. The class
    /// numbering above is not that order.
    ///
    /// What it would fail on, and what each block is for:
    ///
    /// - the two operator-facing consequences, which are the reason this is
    ///   worth executing: **below `radius_m(√3 − 1)/2` ≈ 1.83 mm of separation
    ///   the pair never splits at any amplitude**, and **at exactly
    ///   `radius_m/2` = 2.5 mm it never splits either**. Both were measured
    ///   over a 0.5 µm grid across 0.05…6.00 mm of separation; the rows below
    ///   re-run a coarser sweep of the same thing. Any of the three refuted
    ///   formulas predicts a split in at least one of these places;
    /// - the 2.5 mm row is an **island**, so 2.45 mm and 2.55 mm are asserted
    ///   to split on either side of it. Without those two the row would also
    ///   pass under "nothing ever splits near 2.5 mm", which is false;
    /// - all four outcome classes are asserted to occur, so the classifier
    ///   itself cannot be vacuous.
    #[test]
    fn the_pair_outcome_map_is_measured_not_derived() {
        let config = dwell_config();
        let pair = |separation_m: f64, jitter_m: f64| -> Vec<TipSample> {
            let phase = |i: usize| -> [f64; 3] {
                match i % 4 {
                    0 => [jitter_m, 0.0, 0.0],
                    1 => [0.0, jitter_m, 0.0],
                    2 => [-jitter_m, 0.0, 0.0],
                    _ => [0.0, -jitter_m, 0.0],
                }
            };
            let mut samples: Vec<TipSample> = (0..60)
                .map(|i| {
                    let j = phase(i);
                    sample(10 * i as i64, [1.0 + j[0], 1.0 + j[1], j[2]], 1e-4)
                })
                .collect();
            samples.extend((0..60).map(|i| {
                let j = phase(i);
                sample(
                    600 + 10 * i as i64,
                    [1.0 + separation_m + j[0], 1.0 + j[1], j[2]],
                    1e-4,
                )
            }));
            samples
        };
        let outcome = |s: f64, j: f64| -> u8 {
            let d = detect_dwells(&pair(s, j), &config);
            match d.len() {
                0 => 0,
                1 if d[0].samples == 120 => 2,
                1 => 1,
                _ => 3,
            }
        };
        // The sweep every block below shares: 0 to 3 mm of amplitude, which
        // reaches past the `radius_m/2` silence edge at 2.5 mm.
        let sweep = |s: f64| -> Vec<u8> {
            (0..=120)
                .map(|k| outcome(s, f64::from(k) * 0.025e-3))
                .collect()
        };

        // Below about 1.83 mm the pair never splits, at any amplitude.
        for s_mm in [0.05, 0.5, 1.0, 1.5, 1.8] {
            let seen = sweep(s_mm * 1e-3);
            assert!(
                !seen.contains(&3),
                "sep {s_mm} mm must never split at any amplitude, got {seen:?}"
            );
        }
        // …and at exactly `radius_m/2` it never splits either.
        let at_half = sweep(config.radius_m / 2.0);
        assert!(
            !at_half.contains(&3),
            "sep radius_m/2 must never split, got {at_half:?}"
        );
        // …which is an island: both neighbours do split. Without these two the
        // row above would pass under a false "nothing splits near 2.5 mm".
        //
        // **The amplitudes here are taken from the measured band, not from the
        // sweep grid.** At 2.45 and 2.55 mm the pair splits only for `j` in
        // [2.49951, 2.50000] mm and [2.49949, 2.50000] mm — bands about
        // **0.5 µm** wide whose upper end is exactly `radius_m/2`, measured by
        // scanning the amplitude on a **10 nm** grid, which is the resolution
        // those two endpoints are quoted to and the only thing a reader needs
        // in order to reproduce them. The
        // 121-point sweep lands inside them at exactly one amplitude, its
        // last, so using the sweep here would make the guard depend on the
        // grid step: 0.025 → 0.024 mm would fail both assertions with the
        // behaviour unchanged. These two amplitudes sit inside both bands.
        for s in [0.00245, 0.00255] {
            for j in [0.0024998, 0.0025] {
                assert_eq!(
                    outcome(s, j),
                    3,
                    "sep {s} must split at {j}, inside its measured band"
                );
            }
            // …and outside the band it does not, which is what makes those a
            // band rather than "this separation always splits".
            assert_ne!(outcome(s, 0.00249), 3, "sep {s} at 2.49 mm");
            assert_ne!(outcome(s, 0.002505), 3, "sep {s} past radius_m/2");
        }
        // The first separation that splits at all sits just above 1.83 mm.
        assert!(!sweep(0.0018).contains(&3));
        assert!(sweep(0.0019).contains(&3));

        // All four outcome classes occur, so the classifier is not vacuous…
        for (class, s, j) in [
            (0u8, 0.004, 0.00255),
            (1, 0.004, 0.0),
            (2, 0.003, 0.001),
            (3, 0.004, 0.001),
        ] {
            assert_eq!(outcome(s, j), class, "sep {s}, jitter {j}");
        }
        // …and class 1 is *both* of its shapes, which is what its label used
        // to get wrong. The 117-sample phantom sits near the pair's midpoint
        // and is displaced further from it as the separation grows, so it
        // cannot be recognised by testing for the exact midpoint.
        for (s, j, samples, centroid_x) in [
            (0.00005, 0.0018, 117usize, 1.000_025_641),
            (0.0005, 0.002, 117, 1.000_256_410),
            (0.001, 0.0022, 117, 1.000_512_821),
            (0.0015, 0.002_375, 117, 1.000_769_231),
            (0.0018, 0.002_425, 57, 1.0018),
            (0.00255, 0.0, 60, 1.00255),
        ] {
            let d = detect_dwells(&pair(s, j), &config);
            assert_eq!(d.len(), 1, "sep {s}, jitter {j}: {d:?}");
            assert_eq!(d[0].samples, samples, "sep {s}, jitter {j}");
            assert!(
                (d[0].centroid_m[0] - centroid_x).abs() < 1.0e-9,
                "sep {s}, jitter {j}: {d:?}"
            );
        }
        // …and the 117-sample rows are *not* at the midpoint. The window is
        // the full pair minus its first three samples, so its centroid is the
        // weighted mean of 57 samples at one contact and 60 at the other and
        // sits `s/78` past the midpoint — one line of arithmetic from the
        // counts, asserted here rather than described.
        for (s, j) in [
            (0.00005, 0.0018),
            (0.0005, 0.002),
            (0.001, 0.0022),
            (0.0015, 0.002_375),
        ] {
            let d = detect_dwells(&pair(s, j), &config);
            let offset = d[0].centroid_m[0] - (1.0 + s / 2.0);
            assert!(
                (offset - s / 78.0).abs() < 1.0e-12,
                "sep {s}: 117-sample phantom offset {offset}, expected s/78 = {}",
                s / 78.0
            );
        }
        // Below the split threshold the order as `j` grows is 2 → 1 → 0, and
        // never 3: the midpoint phantom runs into silence without the pair
        // ever being recovered.
        for s_mm in [0.05, 1.0, 1.8] {
            let mut order: Vec<u8> = Vec::new();
            for k in 0..=120 {
                let c = outcome(s_mm * 1e-3, f64::from(k) * 0.025e-3);
                if order.last() != Some(&c) {
                    order.push(c);
                }
            }
            assert_eq!(order, vec![2, 1, 0], "sep {s_mm} mm");
        }
    }

    /// **The re-merge transition is a bounded alternating region, and its
    /// window-independent facts are the flip positions and the flip count.**
    ///
    /// This test exists because a *width* does not survive contact with a
    /// second observer. Three separate measurements put this transition at "≈3387 steps
    /// wide" and agreed — by reusing one scan window that none of them wrote
    /// down. 3387 was that window's lower rim (−3000 ULP, inside the flat
    /// merged region and not a flip at all) plus the outermost real flip at
    /// +388. Under a 10 001-step window the same recipe gives 5387. A quantity
    /// that scales with a free parameter is a fact about the parameter.
    ///
    /// So the free parameter is varied *here*, and what is asserted is what
    /// does not move:
    ///
    /// - the outcome changes exactly **7** times, at the seven `f64` offsets
    ///   from `j+` named below — positions, not a width;
    /// - the count is **7** over every window wide enough to contain the
    ///   region, and the assertions below take it over three nested windows;
    /// - a window **narrower** than the region under-counts — 5 flips at
    ///   ±500 ULP — which is the mechanism by which the artifact arose, so it
    ///   is asserted too rather than merely explained;
    /// - beyond the region the outcome is constant on each side at every
    ///   sampled offset out to **±10⁶ ULP**, which is what makes "bounded" a
    ///   measured claim rather than an assumption from one scan.
    ///
    /// What it would fail on: any change that moves a flip, adds one, or makes
    /// the region unbounded — and, specifically, on the reasoning that produced
    /// the artifact, since a width computed from these positions would have to
    /// name its window to be reproduced at all.
    #[test]
    fn the_re_merge_transition_is_a_bounded_alternating_region() {
        let config = dwell_config();
        let pair = |separation_m: f64, jitter_m: f64| -> Vec<TipSample> {
            let phase = |i: usize| -> [f64; 3] {
                match i % 4 {
                    0 => [jitter_m, 0.0, 0.0],
                    1 => [0.0, jitter_m, 0.0],
                    2 => [-jitter_m, 0.0, 0.0],
                    _ => [0.0, -jitter_m, 0.0],
                }
            };
            let mut samples: Vec<TipSample> = (0..60)
                .map(|i| {
                    let j = phase(i);
                    sample(10 * i as i64, [1.0 + j[0], 1.0 + j[1], j[2]], 1e-4)
                })
                .collect();
            samples.extend((0..60).map(|i| {
                let j = phase(i);
                sample(
                    600 + 10 * i as i64,
                    [1.0 + separation_m + j[0], 1.0 + j[1], j[2]],
                    1e-4,
                )
            }));
            samples
        };
        // **The origin, computed and not transcribed.** Every offset below is
        // in `f64` steps from `j+` on the 3.5 mm pair, and `j+` is evaluated
        // here from the module's own `radius_m` by the same expression the
        // module docs give. It is *not* the literal `2.0e-3`: the discriminant
        // `r²/2 − s²` rounds to `2.499999999999993e-7`, so `j+` lands one ULP
        // **below** `2.0e-3`, and every position below would be one lower if
        // the literal were used as the zero. An earlier version of this test
        // did exactly that, and its seven numbers were each off by one — not
        // because any measurement moved, but because the frame did.
        let separation_m = 0.0035_f64;
        let nominal = (separation_m
            + (config.radius_m * config.radius_m / 2.0 - separation_m * separation_m).sqrt())
            / 2.0;
        assert_eq!(
            nominal.to_bits() + 1,
            2.0e-3_f64.to_bits(),
            "j+ must be one ULP below the literal 2.0e-3; the frame is pinned by this line"
        );
        let at = |ulp: i64| -> f64 {
            if ulp >= 0 {
                f64::from_bits(nominal.to_bits() + ulp.unsigned_abs())
            } else {
                f64::from_bits(nominal.to_bits() - ulp.unsigned_abs())
            }
        };
        let merged = |ulp: i64| -> bool {
            let d = detect_dwells(&pair(separation_m, at(ulp)), &config);
            d.len() == 1 && d[0].samples == 120
        };

        // One exhaustive scan wide enough to contain the whole region; every
        // window below is a sub-range of it, so no assertion depends on a
        // window the others cannot see.
        let widest = 1200i64;
        let outcomes: Vec<bool> = (-widest..=widest).map(merged).collect();
        let flips_within = |half: i64| -> Vec<i64> {
            let mut at_ulp = Vec::new();
            for u in (-half + 1)..=half {
                let i = (u + widest) as usize;
                if outcomes[i] != outcomes[i - 1] {
                    at_ulp.push(u);
                }
            }
            at_ulp
        };

        // The positions, named. These are the window-independent fact.
        assert_eq!(
            flips_within(widest),
            vec![-890, -763, -378, -250, -123, 261, 389],
            "the seven flip positions, in f64 steps from the computed j+"
        );
        // The count does not move with the window, over three nested windows
        // that all contain the region.
        for half in [1000i64, 1100, 1200] {
            assert_eq!(flips_within(half).len(), 7, "half-window {half} ULP");
        }
        // …and a window narrower than the region under-counts, which is the
        // mechanism the artifact came from. Asserted, not just explained.
        assert_eq!(
            flips_within(500).len(),
            5,
            "a too-narrow window under-counts"
        );

        // **Sub-sampling measures a different quantity, and an unstable one.**
        // Same window, same stride, only the phase moves: starting at the rim
        // gives 5, starting 25 ULP above it gives 7. The `phase` argument is
        // in single `f64` steps, not in strides of 150. This is why no
        // sub-sampled count is quoted anywhere for this region — it is not a
        // property of the function, and the module docs say so with these two
        // numbers.
        let sampled_flips = |phase: i64, step: i64| -> usize {
            let mut count = 0usize;
            let mut previous = merged(-widest + phase);
            let mut ulp = -widest + phase + step;
            while ulp <= widest {
                let now = merged(ulp);
                if now != previous {
                    count += 1;
                    previous = now;
                }
                ulp += step;
            }
            count
        };
        assert_eq!(sampled_flips(0, 150), 5, "stride 150 from the rim");
        assert_eq!(
            sampled_flips(25, 150),
            7,
            "stride 150, phase shifted 25 ULP"
        );

        // Bounded: constant on each side out to a million steps, which no
        // single scan window could establish.
        for ulp in [-1_000_000i64, -100_000, -10_000, -2_000, -1_000] {
            assert!(merged(ulp), "merged at {ulp} ULP");
        }
        for ulp in [1_000i64, 2_000, 10_000, 100_000, 1_000_000] {
            assert!(!merged(ulp), "split at {ulp} ULP");
        }
        // NULL control: the same procedure on a transition that is an *edge*
        // finds exactly one flip, so the machinery above is not reporting 7 for
        // any transition it is pointed at. The 4 mm pair's split at
        // `(r − s)/2` = 0.5 mm is that edge.
        // **All four edge pairs, and a window chosen from the measured
        // positions rather than assumed.** The single flip sits at a different
        // offset on each pair — +5, −761, −512 and −832 ULP from `(r − s)/2` —
        // so a ±600 window centred there contains *no* flip at all on two of
        // them. An earlier version of this test scanned ±600 on the 4.0 mm
        // pair alone and described the result as holding for four.
        for (separation, flip_at) in [
            (0.004_f64, 5i64),
            (0.0035, -761),
            (0.0045, -512),
            (0.0049, -832),
        ] {
            let base = (config.radius_m - separation) / 2.0;
            let split_at = |ulp: i64| -> bool {
                let j = if ulp >= 0 {
                    f64::from_bits(base.to_bits() + ulp.unsigned_abs())
                } else {
                    f64::from_bits(base.to_bits() - ulp.unsigned_abs())
                };
                detect_dwells(&pair(separation, j), &config).len() == 2
            };
            let mut positions = Vec::new();
            let mut previous = split_at(-1000);
            for ulp in -999..=1000i64 {
                let now = split_at(ulp);
                if now != previous {
                    positions.push(ulp);
                    previous = now;
                }
            }
            assert_eq!(
                positions,
                vec![flip_at],
                "sep {separation}: one flip, at a named offset from (r - s)/2"
            );
            // …and that edge is bounded on the same terms as the region above,
            // so "one flip" is not itself a statement about the window.
            assert!(!split_at(-1_000_000), "sep {separation}: unsplit far below");
            assert!(split_at(1_000_000), "sep {separation}: split far above");
        }
    }

    /// **No closed form predicts where the pair first splits**, and four have
    /// been proposed for this module. Each is refuted here by a measured
    /// counterexample, so the claim is checkable by running one assertion
    /// rather than by trusting a score.
    ///
    /// Deliberately *not* a hit rate. A score over a swept surface depends on a
    /// tolerance convention, a grid step and a population definition, none of
    /// which a reader can recover from the number; no convention reproduces it. A
    /// counterexample has no such freedom: one separation, one amplitude, one
    /// outcome.
    ///
    /// What this would fail on: any of the four expressions turning out to be
    /// right after all, which is the only way these assertions can break.
    #[test]
    fn no_closed_form_predicts_where_the_pair_first_splits() {
        let config = dwell_config();
        let r = config.radius_m;
        let pair = |separation_m: f64, jitter_m: f64| -> Vec<TipSample> {
            let phase = |i: usize| -> [f64; 3] {
                match i % 4 {
                    0 => [jitter_m, 0.0, 0.0],
                    1 => [0.0, jitter_m, 0.0],
                    2 => [-jitter_m, 0.0, 0.0],
                    _ => [0.0, -jitter_m, 0.0],
                }
            };
            let mut samples: Vec<TipSample> = (0..60)
                .map(|i| {
                    let j = phase(i);
                    sample(10 * i as i64, [1.0 + j[0], 1.0 + j[1], j[2]], 1e-4)
                })
                .collect();
            samples.extend((0..60).map(|i| {
                let j = phase(i);
                sample(
                    600 + 10 * i as i64,
                    [1.0 + separation_m + j[0], 1.0 + j[1], j[2]],
                    1e-4,
                )
            }));
            samples
        };
        let splits = |s: f64, j: f64| detect_dwells(&pair(s, j), &config).len() == 2;
        let j_plus = |s: f64| (s + (r * r / 2.0 - s * s).sqrt()) / 2.0;
        let j_reach = |s: f64| (-s + (2.0 * r * r - s * s).sqrt()) / 2.0;

        // 1. `(r − s)/2` alone. At s = 3 mm it gives 1.0 mm; the pair does not
        //    split there, nor at 2.4 mm of amplitude.
        assert!(!splits(0.003, (r - 0.003) / 2.0));
        assert!(!splits(0.003, 0.0024));
        // 2. A rule whose small-separation branch is `j+`. At s = 2.5 mm that
        //    predicts a split at j+ = 2.5 mm; the pair never splits at 2.5 mm
        //    of separation, at that amplitude or any other.
        assert!((j_plus(0.0025) - r / 2.0).abs() < 1.0e-9);
        assert!(!splits(0.0025, j_plus(0.0025)));
        // 3. `max(j+, j_reach)`. At s = 3.5 mm it gives 2.0 mm, but the pair
        //    has already split at 0.8 mm — far below the prediction.
        let predicted = j_plus(0.0035).max(j_reach(0.0035));
        assert!((predicted - 0.002).abs() < 1.0e-6);
        assert!(splits(0.0035, 0.0008), "split well below the prediction");
        // 4. `j+`, else `min(j_reach, (r − s)/2)`. At s = 3.25 mm, where j+ is
        //    real, it gives 2.32 mm; the pair splits at 0.88 mm.
        assert!((j_plus(0.00325) - 0.00232).abs() < 1.0e-5);
        assert!(splits(0.00325, 0.00088), "split well below the prediction");
        // NULL controls, each of which fails independently of the assertion it
        // controls. The first two say the "does not split" rows publish
        // *something* — the assertions above only say "not two points", which
        // an empty result would also satisfy.
        assert!(!detect_dwells(&pair(0.003, 0.0024), &config).is_empty());
        assert!(!detect_dwells(&pair(0.0025, j_plus(0.0025)), &config).is_empty());
        // The next two are the controls for the "splits far below the
        // prediction" rows, and they move one variable: a slightly *smaller*
        // amplitude does not split. Without them "splits at 0.8 mm" would be
        // compatible with the pair splitting at every amplitude, which would
        // make it no evidence about where the split begins. An earlier version
        // of this test restated `splits(…)` here instead, which could not fail
        // unless the assertion it controlled had already failed.
        assert!(
            !splits(0.0035, 0.0007),
            "3.5 mm pair does not split at 0.7 mm"
        );
        assert!(
            !splits(0.00325, 0.00087),
            "3.25 mm pair does not split at 0.87 mm"
        );
    }

    // -- the third axis ----------------------------------------------------

    #[test]
    fn the_radius_gate_the_displacement_gate_and_the_scatter_read_all_three_axes() {
        let config = dwell_config();
        let bound = config.radius_m * MAX_NET_DISPLACEMENT_FRACTION;
        let norm = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let along = |axis: usize, d: f64| {
            let mut v = [0.0; 3];
            v[axis] = d;
            v
        };

        // **The `fma`-association claim, over a population this test
        // enumerates.** `distance` is a sum of three squares, so exchanging the
        // `dx` and `dz` terms can only change the `fma` association. Over every
        // point of a 20 x 20 x 20 grid of whole millimetres measured from the
        // origin, the two orderings differ on some and never by more than one
        // ULP. The grid is written here rather than sampled, so the population
        // is the shipped code.
        let swapped = |a: [f64; 3], b: [f64; 3]| -> f64 {
            let dx = a[2] - b[2];
            let dy = a[1] - b[1];
            let dz = a[0] - b[0];
            dx.mul_add(dx, dy.mul_add(dy, dz * dz)).sqrt()
        };
        let mut differing = 0usize;
        let mut worst_ulp = 0i64;
        for i in 1..=20i64 {
            for j in 1..=20i64 {
                for k in 1..=20i64 {
                    #[allow(clippy::cast_precision_loss, reason = "i, j, k are at most 20")]
                    let a = [i as f64 * 1e-3, j as f64 * 1e-3, k as f64 * 1e-3];
                    let direct = distance(a, [0.0; 3]);
                    let exchanged = swapped(a, [0.0; 3]);
                    if direct != exchanged {
                        differing += 1;
                        worst_ulp = worst_ulp
                            .max((direct.to_bits() as i64 - exchanged.to_bits() as i64).abs());
                    }
                }
            }
        }
        assert_eq!(worst_ulp, 1, "the exchange may only move the last bit");
        assert_eq!(
            differing, 1128,
            "and it does move it, on this many of the 8000"
        );
        // The named pair from the doc comment, so one differing case is
        // readable without running the grid.
        assert_ne!(
            distance([0.001, 0.001, 0.002], [0.0; 3]),
            swapped([0.001, 0.001, 0.002], [0.0; 3])
        );

        // -- 1. the radius test --------------------------------------------
        // 61 samples alternating between the origin and one point `d` along a
        // single axis. The count is odd, so the last sample is back at the
        // anchor and the net-displacement gate cannot be what decides — the
        // shape `the_dwell_radius_boundary_is_inclusive` uses for the x axis.
        // Anchoring at the origin is what makes the boundary exact: the
        // distance is the coordinate itself.
        let alternating = |v: [f64; 3]| -> Vec<TipSample> {
            (0..61)
                .map(|i| sample(10 * i, if i % 2 == 0 { [0.0; 3] } else { v }, 1e-4))
                .collect()
        };
        for axis in 0..3 {
            let exact = along(axis, config.radius_m);
            assert_eq!(
                norm(exact),
                config.radius_m,
                "axis {axis}: the fixture must sit exactly on the radius"
            );
            let dwells = detect_dwells(&alternating(exact), &config);
            assert_eq!(dwells.len(), 1, "axis {axis}: {dwells:?}");
            assert_eq!(dwells[0].samples, 61, "axis {axis}");
            // NULL control: one ULP beyond the radius on the same axis. Every
            // candidate collapses to a single sample, so nothing clears the
            // duration gate. An axis the radius test does not read would keep
            // all 61 samples here and publish.
            let beyond = along(axis, f64::from_bits(config.radius_m.to_bits() + 1));
            assert!(norm(beyond) > config.radius_m, "axis {axis}");
            assert_eq!(
                detect_dwells(&alternating(beyond), &config),
                vec![],
                "axis {axis}"
            );
        }

        // -- 2. the net-displacement gate ----------------------------------
        // 59 samples at the anchor and one displaced last sample. The
        // displacement is well inside `radius_m`, so the radius test never
        // closes the window and this gate is the only thing that can refuse.
        let from_origin = |v: [f64; 3]| -> Vec<TipSample> {
            let mut samples: Vec<TipSample> =
                (0..59).map(|i| sample(10 * i, [0.0; 3], 1e-4)).collect();
            samples.push(sample(590, v, 1e-4));
            samples
        };
        for axis in 0..3 {
            let at_bound = along(axis, bound);
            assert_eq!(norm(at_bound), bound, "axis {axis}");
            let dwells = detect_dwells(&from_origin(at_bound), &config);
            assert_eq!(dwells.len(), 1, "axis {axis}: {dwells:?}");
            assert_eq!(dwells[0].samples, 60, "axis {axis}");
            // NULL control: one ULP beyond the bound on the same axis.
            let beyond = along(axis, f64::from_bits(bound.to_bits() + 1));
            assert!(
                norm(beyond) > bound && norm(beyond) < config.radius_m,
                "axis {axis}"
            );
            assert_eq!(
                detect_dwells(&from_origin(beyond), &config),
                vec![],
                "axis {axis}"
            );
        }

        // Hold x/y displacement at 1.7 mm each on an offset bed; vary only z.
        // Norms are 2.404, 2.456, and 2.604 mm for dz=0, 0.5, and 1.0 mm.
        // The 2.5 mm bound accepts the first two, rejecting the last; ignoring
        // z or reading it from x would fail this control.
        let bed = [1.0, 1.0, 0.25];
        let tilted = |dz: f64| -> Vec<TipSample> {
            let mut samples: Vec<TipSample> = (0..59).map(|i| sample(10 * i, bed, 1e-4)).collect();
            samples.push(sample(
                590,
                [bed[0] + 0.0017, bed[1] + 0.0017, bed[2] + dz],
                1e-4,
            ));
            samples
        };
        assert!(norm([0.0017, 0.0017, 0.0]) < bound);
        assert!(norm([0.0017, 0.0017, 0.0005]) < bound);
        assert!(norm([0.0017, 0.0017, 0.001]) > bound);
        for dz in [0.0, 0.0005] {
            let dwells = detect_dwells(&tilted(dz), &config);
            assert_eq!(dwells.len(), 1, "dz {dz}: {dwells:?}");
            assert_eq!(dwells[0].samples, 60, "dz {dz}");
        }
        assert_eq!(detect_dwells(&tilted(0.001), &config), vec![]);

        // -- 3. the scatter -------------------------------------------------
        // A 60-sample contact whose jitter is a two-phase ±1 mm cycle on one
        // axis. Every sample then sits exactly 1 mm from the centroid, so the
        // RMS scatter is exactly 1 mm — a number written here rather than
        // computed from the fixture. An axis the scatter does not read would
        // report 0.
        for axis in 0..3 {
            let j = along(axis, 0.001);
            let samples: Vec<TipSample> = (0..60)
                .map(|i| {
                    let s = if i % 2 == 0 { 1.0 } else { -1.0 };
                    sample(
                        10 * i,
                        [bed[0] + s * j[0], bed[1] + s * j[1], bed[2] + s * j[2]],
                        1e-4,
                    )
                })
                .collect();
            let dwells = detect_dwells(&samples, &config);
            assert_eq!(dwells.len(), 1, "axis {axis}: {dwells:?}");
            assert_eq!(dwells[0].samples, 60, "axis {axis}");
            for (got, want) in dwells[0].centroid_m.iter().zip(bed) {
                assert!((got - want).abs() < 1.0e-12, "axis {axis}: {dwells:?}");
            }
            assert!(
                (dwells[0].scatter_m - 0.001).abs() < 1.0e-12,
                "axis {axis}: {dwells:?}"
            );
        }
        // …and once with all three axes at once, a six-phase cycle whose
        // samples are also each exactly 1 mm from the centroid. Dropping one
        // axis' term leaves four of the six phases contributing, so the
        // scatter reads 1 mm · √(4/6) = 0.816 mm instead of 1 mm.
        let six = [
            [0.001, 0.0, 0.0],
            [0.0, 0.001, 0.0],
            [0.0, 0.0, 0.001],
            [-0.001, 0.0, 0.0],
            [0.0, -0.001, 0.0],
            [0.0, 0.0, -0.001],
        ];
        let tumbling: Vec<TipSample> = (0..60)
            .map(|i| {
                let j = six[(i % 6) as usize];
                sample(10 * i, [bed[0] + j[0], bed[1] + j[1], bed[2] + j[2]], 1e-4)
            })
            .collect();
        let dwells = detect_dwells(&tumbling, &config);
        assert_eq!(dwells.len(), 1, "{dwells:?}");
        assert_eq!(dwells[0].samples, 60);
        assert!((dwells[0].scatter_m - 0.001).abs() < 1.0e-12, "{dwells:?}");
        for (got, want) in dwells[0].centroid_m.iter().zip(bed) {
            assert!((got - want).abs() < 1.0e-12, "{dwells:?}");
        }

        // -- 4. a returning path that climbs -------------------------------
        // The module docs' second returning-path row: a 2.5 mm-radius ring
        // centred 2.5 mm from the anchor, traced in the **x–z** plane, so its
        // samples reach a full `radius_m` from the anchor while the window's
        // net displacement stays near zero. It publishes one 300-sample point
        // whose centroid is 2.5 mm from every sample the tip occupied, and
        // `scatter_m` is the only signal that says so.
        let ring: Vec<TipSample> = (0..300)
            .map(|i| {
                let a = core::f64::consts::PI + 2.0 * core::f64::consts::PI * f64::from(i) / 300.0;
                sample(
                    10 * i64::from(i),
                    [1.0 + 0.0025 + 0.0025 * a.cos(), 1.0, 0.0025 * a.sin()],
                    1e-4,
                )
            })
            .collect();
        let excursion = ring
            .iter()
            .map(|s| {
                norm([
                    s.position_m[0] - ring[0].position_m[0],
                    s.position_m[1] - ring[0].position_m[1],
                    s.position_m[2] - ring[0].position_m[2],
                ])
            })
            .fold(0.0_f64, f64::max);
        assert!(
            (excursion * 1e3 - 5.0).abs() < 0.002,
            "the ring must reach a full radius: {} mm",
            excursion * 1e3
        );
        let dwells = detect_dwells(&ring, &config);
        assert_eq!(dwells.len(), 1, "{dwells:?}");
        assert_eq!(dwells[0].samples, 300);
        assert!(
            (dwells[0].scatter_m * 1e3 - 2.500).abs() < 0.002,
            "{dwells:?}"
        );
        let nearest = ring
            .iter()
            .map(|s| {
                norm([
                    s.position_m[0] - dwells[0].centroid_m[0],
                    s.position_m[1] - dwells[0].centroid_m[1],
                    s.position_m[2] - dwells[0].centroid_m[2],
                ])
            })
            .fold(f64::INFINITY, f64::min);
        assert!(
            (nearest * 1e3 - 2.500).abs() < 0.002,
            "the centroid must be 2.5 mm from every sample: {} mm",
            nearest * 1e3
        );
        // NULL control: the same ring flattened into the bed plane — the same
        // 300 samples and the same x coordinates, with the height removed. It
        // is then a line segment swept back and forth, its samples reach only
        // 5 mm in x, and the published point sits *on* the path: the nearest
        // sample is at the centroid rather than 2.5 mm away.
        let flat: Vec<TipSample> = ring
            .iter()
            .map(|s| TipSample {
                stamp: s.stamp,
                position_m: [s.position_m[0], s.position_m[1], 0.0],
                mean_marker_error: s.mean_marker_error,
            })
            .collect();
        let flattened = detect_dwells(&flat, &config);
        assert_eq!(flattened.len(), 1, "{flattened:?}");
        let flat_nearest = flat
            .iter()
            .map(|s| {
                norm([
                    s.position_m[0] - flattened[0].centroid_m[0],
                    s.position_m[1] - flattened[0].centroid_m[1],
                    s.position_m[2] - flattened[0].centroid_m[2],
                ])
            })
            .fold(f64::INFINITY, f64::min);
        assert!(
            flat_nearest * 1e3 < 0.05,
            "the flattened ring's centroid should sit on its own path: {} mm",
            flat_nearest * 1e3
        );
    }

    #[test]
    fn the_published_stratum_reads_the_centroid_x_then_y() {
        let wand = 11;
        let p = [0.02, -0.03, 0.04];
        let place = |t: [f64; 3]| [t[0] - p[0], t[1] - p[1], t[2] - p[2]];
        // A plan whose cluster is 0.2…0.4 in x and 1.2…1.8 in y — disjoint
        // intervals, so no point can be inside it under both orders.
        let config = CaptureConfig::parse(
            &format!(
                "{DWELL_TOML}\n\n{}\n\
                 \n[plan.grid]\nx_min_m = 0.0\nx_max_m = 2.0\ny_min_m = 0.0\n\
                 y_max_m = 2.0\nrows = 2\ncols = 2\ntarget_per_cell = 10\n\
                 \n[[plan.cluster]]\nlabel = \"rim\"\nx_min_m = 0.2\n\
                 x_max_m = 0.4\ny_min_m = 1.2\ny_max_m = 1.8\ntarget = 5\n",
                material_config_toml()
            ),
            Path::new("capture.toml"),
        )
        .unwrap();

        let run = |lift: f64| -> GroundTruthFile {
            let mut poses: Vec<(i64, Pose<Body, World>, f64)> = Vec::new();
            for (contact, target) in [[0.25, 1.9, 0.05], [1.9, 0.25, 0.11], [0.3, 1.5, 0.07]]
                .into_iter()
                .enumerate()
            {
                for i in 0..60i64 {
                    poses.push((
                        600 * contact as i64 + 10 * i,
                        Pose::from_parts(
                            BodyId::new(wand),
                            (),
                            place([target[0], target[1], target[2] + lift]),
                            Rotation::identity(),
                        )
                        .expect("finite pose"),
                        2.0e-4,
                    ));
                }
            }
            let bytes = session_bytes(&poses, wand);
            let replayer = SessionReplayer::open(&bytes).unwrap();
            capture_ground_truth(&replayer, &artifact(wand, p, 2.0e-4), &config).unwrap()
        };

        let file = run(0.0);
        assert_eq!(file.points.len(), 3, "{file:?}");
        let expected = [
            ([0.25, 1.9, 0.05], "grid:r1:c0"),
            ([1.9, 0.25, 0.11], "grid:r0:c1"),
            ([0.3, 1.5, 0.07], "cluster:rim"),
        ];
        for (point, (position, stratum)) in file.points.iter().zip(expected) {
            assert_eq!(point.stratum, stratum, "{point:?}");
            // The centroid still carries all three coordinates into the file;
            // it is only the *stratum* that is planar.
            for (got, want) in point.position_m.iter().zip(position) {
                assert!((got - want).abs() < 1.0e-12, "{point:?}");
            }
        }
        // The coverage table moves with the labels, so a transposition cannot
        // hide in a row that happens to balance.
        let captured = |label: &str| {
            file.coverage
                .iter()
                .find(|r| r.stratum == label)
                .unwrap_or_else(|| panic!("no coverage row {label}"))
                .captured
        };
        assert_eq!(captured("cluster:rim"), 1);
        assert_eq!(captured("grid:r1:c0"), 1);
        assert_eq!(captured("grid:r0:c1"), 1);
        assert_eq!(captured("grid:r0:c0"), 0);
        assert_eq!(captured("grid:r1:c1"), 0);
        assert_eq!(file.unplanned_points, 0);

        // NULL control on the third axis: lift every contact by half a metre
        // and the strata must not move, because the plan is over `(x, y)`.
        let lifted = run(0.5);
        for (point, (_, stratum)) in lifted.points.iter().zip(expected) {
            assert_eq!(point.stratum, stratum, "lifted: {point:?}");
        }
        assert!((lifted.points[0].position_m[2] - 0.55).abs() < 1.0e-12);
    }

    /// Finite poses and offsets can overflow the transformed tip on any axis.
    /// Refuse those results, a NaN offset, and non-finite/negative residuals;
    /// the finite, zero-residual control remains accepted.
    #[test]
    fn a_non_finite_sample_is_refused_on_every_axis() {
        let wand = 5;
        let pose_at = |t: [f64; 3]| {
            Pose::<Body, World>::from_parts(BodyId::new(wand), (), t, Rotation::identity())
                .expect("finite pose")
        };
        let run = |second: [f64; 3], mme: f64, offset: [f64; 3]| {
            let poses = vec![
                (0i64, pose_at([1.0, 1.0, 0.25]), 1.0e-4),
                (10i64, pose_at(second), mme),
            ];
            let bytes = session_bytes(&poses, wand);
            let replayer = SessionReplayer::open(&bytes).unwrap();
            tip_trajectory(&replayer, BodyId::new(wand), offset)
        };
        for axis in 0..3 {
            for value in [f64::MAX, -f64::MAX] {
                let mut position = [1.0, 1.0, 0.25];
                position[axis] = value;
                let mut offset = [0.0; 3];
                offset[axis] = value;
                match run(position, 1.0e-4, offset).unwrap_err() {
                    CaptureError::InvalidSample { index } => {
                        assert_eq!(index, 1, "axis {axis}, {value}");
                    }
                    other => panic!("axis {axis}, {value}: expected InvalidSample, got {other:?}"),
                }
            }
        }
        assert!(matches!(
            run([1.0, 1.0, 0.25], 1.0e-4, [f64::NAN, 0.0, 0.0]),
            Err(CaptureError::InvalidSample { index: 0 })
        ));
        for bad in [f64::INFINITY, f64::NAN, -1.0e-9] {
            match run([1.0, 1.0, 0.25], bad, [0.0; 3]).unwrap_err() {
                CaptureError::InvalidSample { index } => assert_eq!(index, 1, "mme {bad}"),
                other => panic!("mme {bad}: expected InvalidSample, got {other:?}"),
            }
        }
        assert_eq!(run([1.0, 1.0, 0.25], 0.0, [0.0; 3]).unwrap().len(), 2);
    }

    // -- unrepresentable spans and ordering --------------------------------

    #[test]
    fn an_unrepresentable_span_is_refused_by_both_time_gates() {
        // `max_gap_s` at the largest value the config accepts, 2^53 ns, so
        // a candidate can be extended across enormous gaps and the window's
        // *total* span is what overflows.
        let config = dwell_from_toml(
            "\
[dwell]
radius_m = 0.005
min_duration_s = 0.3
min_samples = 3
max_gap_s = 9.0e6",
        );
        assert_eq!(config.max_gap_ns, 9_000_000_000_000_000);
        // Accumulated rather than `first_ns + i * step_ns`: the product
        // alone would overflow `i64` before the sum brought it back.
        let run = |first_ns: i64, step_ns: i64| -> Vec<TipSample> {
            let mut stamp = first_ns;
            let mut samples = Vec::with_capacity(1101);
            for _ in 0..=1100 {
                samples.push(TipSample {
                    stamp: Timestamp::from_nanos(stamp),
                    position_m: [1.0, 1.0, 0.0],
                    mean_marker_error: 1e-4,
                });
                stamp += step_ns;
            }
            samples
        };
        // 1101 samples 9e15 ns apart: every gap is exactly `max_gap_ns`, so
        // nothing closes the candidate, and the window spans 9.9e18 ns —
        // beyond `i64::MAX`.
        let overflowing = run(-4_600_000_000_000_000_000, 9_000_000_000_000_000);
        assert!(
            overflowing[1100]
                .stamp
                .checked_duration_since(overflowing[0].stamp)
                .is_none(),
            "the fixture must actually overflow"
        );
        let dwells = detect_dwells(&overflowing, &config);
        assert_eq!(dwells.len(), 1, "{dwells:?}");
        // Not the 1101-sample window the old fallback published: the scan
        // re-anchored until the remaining span fitted in `i64`.
        assert_eq!(dwells[0].samples, 1025);
        assert_eq!(dwells[0].duration_ns, 9_216_000_000_000_000_000);
        assert!(
            auga_core::Duration::from_nanos(dwells[0].duration_ns)
                .as_secs_f64()
                .is_finite()
        );

        // NULL control: the same 1101 samples with a step of 8e15 ns
        // instead — same shape, same count, every gap still inside the
        // bound, but the total span is representable.
        let representable = run(-4_400_000_000_000_000_000, 8_000_000_000_000_000);
        let dwells = detect_dwells(&representable, &config);
        assert_eq!(dwells.len(), 1, "{dwells:?}");
        assert_eq!(dwells[0].samples, 1101);
        assert_eq!(dwells[0].duration_ns, 8_800_000_000_000_000_000);

        // And an unrepresentable **gap** closes the candidate rather than
        // bridging it: three samples whose consecutive spans are 4.7e18 ns
        // each, so neither `checked_duration_since` succeeds.
        let leaping = vec![
            TipSample {
                stamp: Timestamp::from_nanos(-4_700_000_000_000_000_000),
                position_m: [1.0, 1.0, 0.0],
                mean_marker_error: 1e-4,
            },
            TipSample {
                stamp: Timestamp::from_nanos(0),
                position_m: [1.0, 1.0, 0.0],
                mean_marker_error: 1e-4,
            },
            TipSample {
                stamp: Timestamp::from_nanos(4_700_000_000_000_000_000),
                position_m: [1.0, 1.0, 0.0],
                mean_marker_error: 1e-4,
            },
        ];
        assert!(
            leaping[2]
                .stamp
                .checked_duration_since(leaping[0].stamp)
                .is_none()
        );
        assert_eq!(detect_dwells(&leaping, &config), vec![]);
    }

    /// A trajectory whose per-sample stamps are not non-decreasing is
    /// refused by name, before any dwell scan — one displaced sample, a
    /// displaced **run**, and two interleaved sources alike.
    ///
    /// Each case is built through the real recorder, so the container's own
    /// `(record stamp, source_id, seq)` order is canonical and the replayer
    /// accepts it; only the payload stamps are displaced.
    ///
    /// What it would fail on: a check placed inside `detect_dwells`' scan
    /// instead of here — the "index 59 back 1 ms" case below displaces the
    /// *last* sample of the accepted window, which no gap comparison in that
    /// loop ever sees, and which reached the output file as a wrong
    /// `t_end_ns`. It would also fail on a check that only compared
    /// neighbours within a candidate, since the run-shift case inverts at a
    /// single index far from any gap.
    #[test]
    fn a_non_monotonic_trajectory_is_refused_by_name() {
        let pose = |x: f64| {
            Pose::<Body, World>::from_parts(BodyId::new(9), (), [x, 0.0, 0.0], Rotation::identity())
                .expect("finite pose")
        };
        // (name, stamps in ms, the index the refusal must name)
        let displaced_one: Vec<i64> = (0..60)
            .map(|i| if i == 59 { 579 } else { 10 * i })
            .collect();
        let displaced_run: Vec<i64> = (0..60)
            .map(|i| if i >= 3 { 10 * i - 300 } else { 10 * i })
            .collect();
        let displaced_first: Vec<i64> =
            (0..60).map(|i| if i == 1 { -40 } else { 10 * i }).collect();
        // Two sources of the same body, source 2 skewed 7 ms back.
        let interleaved: Vec<i64> = (0..60)
            .map(|i| if i % 2 == 0 { 5 * i } else { 5 * i - 7 })
            .collect();
        for (name, stamps, index) in [
            ("one displaced sample (last)", displaced_one, 59usize),
            ("a displaced run", displaced_run, 3),
            ("a displaced first sample", displaced_first, 1),
            ("two interleaved sources", interleaved, 1),
        ] {
            let poses: Vec<_> = stamps
                .iter()
                .map(|ms| (*ms, pose(1.0), 1.0e-4))
                .collect::<Vec<_>>();
            let bytes = session_bytes_with_record_order(&poses, 9);
            let replayer = SessionReplayer::open(&bytes).unwrap();
            let err = tip_trajectory(&replayer, BodyId::new(9), [0.0; 3]).unwrap_err();
            match err {
                CaptureError::NonMonotonicTrajectory {
                    index: got,
                    previous_ns,
                    stamp_ns,
                } => {
                    assert_eq!(got, index, "{name}");
                    assert!(stamp_ns < previous_ns, "{name}");
                }
                other => panic!("{name}: expected NonMonotonicTrajectory, got {other:?}"),
            }
            let message = err.to_string();
            assert!(
                message.contains("non-decreasing in time"),
                "{name}: {message}"
            );
        }
        // NULL control: the undisplaced trajectory of the same shape is
        // accepted, so the refusal is the displacement and not the fixture.
        let ordered: Vec<_> = (0..60).map(|i| (10 * i, pose(1.0), 1.0e-4)).collect();
        let bytes = session_bytes_with_record_order(&ordered, 9);
        let replayer = SessionReplayer::open(&bytes).unwrap();
        let tips = tip_trajectory(&replayer, BodyId::new(9), [0.0; 3]).unwrap();
        assert_eq!(tips.len(), 60);

        // **The boundary of the claim, which every row above misses by a
        // millisecond.** `NonMonotonicTrajectory`'s doc says "strictly less
        // than `previous_ns`; equal stamps are permitted", so the refusal
        // must fire at one nanosecond and must not fire at zero. Without
        // both rows, tolerating a 1 ns inversion passes the suite.
        let mut stamps: Vec<(i64, Pose<Body, World>, f64)> = (0..60)
            .map(|i| (i * 1_000_000, pose(1.0), 1.0e-4))
            .collect();
        // One nanosecond behind its predecessor, and nothing else moved.
        stamps[30].0 = 29 * 1_000_000 - 1;
        let bytes = session_bytes_with_record_order_ns(&stamps, 9);
        let replayer = SessionReplayer::open(&bytes).unwrap();
        match tip_trajectory(&replayer, BodyId::new(9), [0.0; 3]).unwrap_err() {
            CaptureError::NonMonotonicTrajectory {
                index,
                previous_ns,
                stamp_ns,
            } => {
                assert_eq!(index, 30);
                assert_eq!(previous_ns - stamp_ns, 1, "a one-nanosecond inversion");
            }
            other => panic!("expected NonMonotonicTrajectory, got {other:?}"),
        }
        // …and equal stamps are permitted, end to end: 60 samples, every one
        // stamped identically.
        let duplicated: Vec<(i64, Pose<Body, World>, f64)> =
            (0..60).map(|_| (0i64, pose(1.0), 1.0e-4)).collect();
        let bytes = session_bytes_with_matching_stamps_ns(&duplicated, 9);
        let replayer = SessionReplayer::open(&bytes).unwrap();
        assert_eq!(
            tip_trajectory(&replayer, BodyId::new(9), [0.0; 3])
                .unwrap()
                .len(),
            60
        );
    }

    // -- regression pins -------------------------------------------------------

    /// These assertions pin three behaviours: scatter contributes to σ_gt,
    /// the artifact body id reaches the header, and dwell endpoints reach the
    /// serialized output.
    ///
    /// The three regression cases covered:
    /// - taking the `√n` credit the module docs refuse
    /// (`scatter_m / √samples` into `compose_sigma`), which on this 60-sample
    /// dwell would shrink the scatter term by ~7.7× and understate σ_gt;
    /// - ignoring the artifact's `body` and hard-coding a wand id,
    /// which this fixture's body 214 would then not match;
    /// - emitting `t_start_ns` and `t_end_ns` swapped.
    #[test]
    fn scatter_body_and_window_endpoints_are_pinned() {
        let wand = 214;
        let p = [0.05, -0.01, 0.2];
        let place = |t: [f64; 3]| [t[0] - p[0], t[1] - p[1], t[2] - p[2]];
        let jitter = [
            [0.001, 0.0, 0.0],
            [0.0, 0.001, 0.0],
            [0.0, 0.0, 0.001],
            [-0.001, 0.0, 0.0],
            [0.0, -0.001, 0.0],
            [0.0, 0.0, -0.001],
        ];
        let centre = [1.5, 1.5, 0.05];
        let poses: Vec<_> = (0..60i64)
            .map(|i| {
                let j = jitter[(i % 6) as usize];
                (
                    10 * i,
                    Pose::<Body, World>::from_parts(
                        BodyId::new(wand),
                        (),
                        place([centre[0] + j[0], centre[1] + j[1], centre[2] + j[2]]),
                        Rotation::identity(),
                    )
                    .expect("finite pose"),
                    2.0e-4,
                )
            })
            .collect();
        let bytes = session_bytes(&poses, wand);
        let replayer = SessionReplayer::open(&bytes).unwrap();
        let artifact = artifact(wand, p, 2.0e-4);
        let config = CaptureConfig::parse(
            &config_toml("[sigma]\npenetration_m = 0.003"),
            Path::new("capture.toml"),
        )
        .unwrap();
        let file = capture_ground_truth(&replayer, &artifact, &config).unwrap();
        assert_eq!(file.points.len(), 1, "{file:?}");
        let point = &file.points[0];

        // the wand id in the header is the artifact's, not a constant.
        assert_eq!(file.header.body, wand);

        // the raw scatter enters σ_gt — no √n credit. On 60 samples
        // the credited value would be 1 mm/√60 = 0.129 mm, which composes to
        // a visibly smaller σ_gt.
        assert!((point.sigma.scatter_m - 0.001).abs() < 1.0e-12, "{point:?}");
        let by_hand =
            (0.001_f64 * 0.001 + 2.0e-4 * 2.0e-4 + 2.0e-4 * 2.0e-4 + 0.003 * 0.003).sqrt();
        assert!((point.sigma_gt_m - by_hand).abs() < 1.0e-15, "{point:?}");
        let credited = ((0.001_f64 / 60.0_f64.sqrt()).powi(2)
            + 2.0e-4 * 2.0e-4
            + 2.0e-4 * 2.0e-4
            + 0.003 * 0.003)
            .sqrt();
        assert!(
            point.sigma_gt_m - credited > 1.0e-5,
            "the √n credit would be visible here: {} vs {credited}",
            point.sigma_gt_m
        );

        // the window endpoints reach the file in order, with the
        // constructed values.
        assert_eq!(point.t_start_ns, 0);
        assert_eq!(point.t_end_ns, 590_000_000);
        assert!(point.t_start_ns < point.t_end_ns);
        assert!((point.dwell.duration_s - 0.59).abs() < 1.0e-12);
    }
}
