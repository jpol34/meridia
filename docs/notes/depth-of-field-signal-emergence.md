# Next-phase idea: depth-of-field / circle-of-confusion accumulation

Recovered from the `signal-emergence` worktree's session-local `HANDOFF.md`, which was
gitignored and destroyed when that worktree was removed after PR #31 merged. Preserved
here since Jordan explicitly asked for it to be noted for a future phase.

## Source

Anders Hoff's inconvergent.net article, referenced via a reply from Jaume Sanchez Elias's
X post found while researching adjacent techniques during the signal-emergence prototype
work (2026-08-23).

## Technique

For each "true" point, scatter multiple jittered copies within a "circle of confusion"
disc:
- `m` — disc size (radius of the jitter distribution)
- `e` — a shape/falloff parameter controlling how jitter is distributed within the disc
  (uniform vs. concentrated toward center vs. edge)

Accumulate many of these jittered draws over frames/iterations onto the same canvas.
Individually each draw is grainy/sparse; the accumulation converges to something smooth.
It's a Monte-Carlo depth-of-field analogue — the same math a camera's circle of confusion
follows, just used as a generative/accumulation technique rather than a lens simulation.

## Why it's relevant here

- **Architecturally compatible with Shimryn today.** Shimryn's `AdditiveCanvas` +
  `RenderSettings.trail_decay` (shipped in PR #3) already does temporal accumulation onto
  a canvas across frames — the same primitive this technique needs. No new Shimryn
  capability may be required, or only a small one (adding per-point jitter-disc sampling
  before the additive composite).
- **Potential simplification of the coherence knob.** TransitForge's current
  `signal_emergence.py` lerps four separate constants (`harmonic_amp_scale`,
  `fuzz_amp_scale`, `curl_scale`, `elongation_scale`) between chaotic and structured
  endpoints — chosen somewhat ad hoc to get a good visual read. A defocus-radius
  formulation could replace some or all of that with one physically-grounded parameter:
  **defocus radius as inverse confidence** — a real detection score or `tau_q` margin maps
  directly to `m` (tight disc = high confidence/in-focus = structured signal; wide disc =
  low confidence/out-of-focus = amorphous noise). This is more principled than four
  hand-tuned lerp constants and gives a natural path to wiring real detector data (the
  deliberately-deferred "Step 6" of the signal-emergence plan).

## Scope note

This is explicitly a **future phase**, not current work. Jordan's instruction mid-session
was "finish shipping the current plan first" — this idea surfaced while researching an
unrelated X post during that work and was intentionally set aside. Do not start designing
this without going through Discuss → Plan → `/plan-review` first, same as any other
non-trivial change.

## Status as of 2026-08-23

Not designed, not planned, not started. Purely a research note.
