# LLM model landscape for the mutation-generation task (2026-09-07 snapshot)

Informational research doc, not a decision record. Written after Phase 0-2's infrastructure work
landed and the project's own author asked what models — frontier or otherwise — are actually
available for the evolution loop's mutation-generation call, now that the infra (prompting,
selection math, promotion gates) is solid enough to make a model choice worth revisiting. Sonnet 5
has been the only model used so far, chosen for infra-development convenience, not because it was
evaluated against alternatives.

**Numbers below are a point-in-time snapshot (September 2026) and will go stale.** Treat this as a
starting point for a future evaluation, not a standing recommendation — re-verify pricing/
benchmarks against each vendor's own docs before acting on anything here, especially the items
flagged as sourced from third-party aggregators rather than primary vendor pages.

## What's actually wired up in this codebase today

- `src/meridia/llm/provider.py` defines `LLMProvider` as a vendor-agnostic Protocol
  (`model: str` + `generate()`), designed for multiple implementations.
- `src/meridia/llm/anthropic_provider.py` is the **only** concrete implementation — its own
  docstring says "the only LLMProvider implementation for Milestone 3." It wraps the `anthropic`
  SDK directly.
- `cli/main.py`'s `--model` flag (default `claude-sonnet-5`) is a free-text string, not an
  enum — swapping to a different **Anthropic** model needs zero code changes, just a
  `configs/llm_pricing.yaml` entry (an unpriced model currently raises `KeyError` in
  `estimate_cost_usd`).
- Swapping to a **different vendor** needs a new class implementing `LLMProvider` (the interface
  is clean and ready for this) plus a pricing-table entry and CLI wiring — a scoped, moderate
  piece of work, not a rearchitecture.
- Only `ANTHROPIC_API_KEY` exists anywhere in this repo's config/env references today. No
  OpenAI/Google/xAI/DeepSeek key is referenced anywhere — any non-Anthropic option starts from a
  clean slate (new key, new adapter, new pricing entry).

## Current frontier lineup (cross-checked against primary sources where reachable)

**Anthropic** (confirmed via anthropic.com's Sonnet 5 launch post):
- Sonnet 5 — $2/$10 per MTok (in/out). Currently in use.
- Opus 5 — stronger reasoning/agentic tier above Sonnet. Zero integration cost to try (same
  provider class, just a config/pricing change).
- **Fable 5.1** (released 2026-09-01) — Anthropic's top tier, above Opus. 1M context, up to 128K
  output, adaptive thinking on by default. On the third-party Artificial Analysis Intelligence
  Index (an independent aggregate, not a vendor's own number), scored **65.7** — ahead of OpenAI's
  new flagship below.
- Haiku 4.5 — fast/cheap tier, 200K context.

**OpenAI**:
- GPT-6 Astra (released 2026-09-03, confirmed via OpenRouter's model page) — $10/$50 per MTok,
  1.05M context, 128K output, GPQA Diamond 94.6%. OpenAI's own framing calls it their most
  intelligent model yet, but it scored **61.2** on the same Artificial Analysis index Fable 5.1
  scored 65.7 on — a real discrepancy between vendor framing and independent aggregate benchmarks,
  worth keeping in mind for any vendor's own claims generally.
- GPT-5.6 tier (Sol/Terra/Luna) sits below Astra at lower price points. Sol's exact pricing had
  conflicting numbers across sources ($4 vs $5 per MTok input in different aggregator writeups) —
  unresolved, verify directly against OpenAI's pricing page before relying on it.

**Google**:
- Per Google's own API docs, **Gemini 3.1 Pro is still in Preview**, not GA — it's the closest
  thing to a flagship "Pro" reasoning model right now. A contemporaneous Fortune piece noted Google
  has shipped four Gemini Flash models recently but its actual frontier flagship "is still nowhere
  to be seen" — Google looks visibly behind on this specific axis as of this snapshot.
- Gemini 3 Pro (non-".1", if distinct from above) cited for strong math: 23.4% on MathArena Apex,
  91.9% GPQA Diamond, 37.5% on Humanity's Last Exam (no-tools).

**xAI**: Grok 4.3 is the current flagship (Grok 4.5 in private beta as of this snapshot). Strong on
pure reasoning/agentic tool-calling per LMArena/EQ-Bench, 1M context.

**DeepSeek** — the standout on cost, confirmed via DeepSeek's own official API docs
(api-docs.deepseek.com) and cross-checked against DeepSeek-V4's arXiv technical paper and its
HuggingFace model card:
- V4-Pro: 1.6T total params (49B active), 1M context, **$0.435/M input (cache miss) / $0.87/M
  output** as of the 2026-08-16 price update — roughly **1/10th to 1/50th the cost** of any
  Western frontier model above.
- Benchmarks (mixed primary/third-party sourcing): SWE-bench Verified 80.6% (within 0.2pt of
  Claude Opus 4.6), leads Claude on LiveCodeBench (93.5% vs 88.8%) and Codeforces rating (3206),
  but Opus 4.6 still leads specifically on HMMT 2026 math (96.2% vs 95.2%).

## Source-quality note

A lot of current-model-landscape content online right now comes from SEO/aggregator blogs
(several "best AI models" listicles, pricing-comparison sites) that were NOT treated as reliable
on their own for this doc — numbers here were cross-checked against vendor blogs, official docs,
OpenRouter, HuggingFace, and arXiv wherever reachable. One number (GPT-5.6 Sol's exact pricing)
remains unresolved due to conflicting aggregator numbers; everything else above either came from a
primary source directly or was corroborated across at least two independent sources.

## Relevance to meridia specifically

The task this project needs a model for — writing correct, non-trivial numerical/statistical
Python (periodograms, matched filters, bootstrap significance tests) and iteratively
self-correcting from execution feedback (the FunSearch/AlphaEvolve/OpenEvolve pattern) — rewards
strong code + math reasoning specifically, not general chat quality. The two most interesting real
options beyond current Sonnet 5, on that basis:

1. **Fable 5.1** — best-in-class on the one cross-vendor independent benchmark aggregate found,
   zero integration cost (same Anthropic provider class), a natural first experiment.
2. **DeepSeek-V4-Pro** — genuinely competitive on coding benchmarks specifically, dramatically
   cheaper — interesting less as a 1:1 model swap and more as a lever to widen
   population/generations at the same budget, if a new provider adapter is worth building.

## Adjacent benchmark: UnsolvedMath (not a model-selection score)

`ulamai/UnsolvedMath` on HuggingFace (released 2026-02-03, CC BY 4.0). Note a size discrepancy
across sources, not yet resolved: the HF dataset-card auto-summary reports 15,500 rows, but the
primary source (ulam.ai's own blog/paper) states **1,146 genuinely open problems across 12 math
domains** — dominated by the Erdős Problems collection (632 items), plus Millennium Prize Problems,
Hilbert's 23, Smale's Problems, DARPA's 23 Math Challenges, and others. Domain split: Number Theory
43.4%, Graph Theory 18.7%, Combinatorics 17.0%. Fields per problem: LaTeX statement, background,
difficulty tier L1-L5 (L5 ~ Millennium-Prize-equivalent), status, proposer, year.

**Not a scoreable benchmark** — problems are unsolved by construction, so there's no ground-truth
answer key. It's judged on proof-attempt quality (technique selection, argument structure,
recognizing failed approaches) and partial progress, not pass/fail. Reported highlights (vendor/
third-party framing, not independently verified here): GPT-5.2 credited with the first AI-generated
partial result on an open Erdős problem; "Aristotle AI" reportedly surfaced a cross-domain
additive-combinatorics/ergodic-theory connection.

**Relevance to meridia: low-to-moderate, noted for completeness, not added to the frontier lineup
above.** Meridia's mutation-generation task is applied numerical/statistical coding with tight
execution feedback (periodograms, matched filters, bootstrap tests) — closer to SWE-bench/
LiveCodeBench-style coding competence than pure-math theorem-proving, and this dataset has no code
component and no automated scoring, so it can't feed the quantitative comparisons the table above
uses. Its actual relevance is narrower: a qualitative reference for reasoning-under-uncertainty /
novel-approach-generation capability, conceptually adjacent to what mutation-generation needs
(proposing untested approaches, not retrieving known solutions) — worth knowing about, not worth
benchmarking against.

## Next step (not yet scoped): benchmark testing infrastructure

Once the current roadmap phases (docs/ROADMAP.md) are further along, this project will need real
benchmark-testing infrastructure to evaluate a candidate model swap on its own merits — i.e. run
the SAME evolve pipeline (same funnel, same injection set, same selection math) with a different
`LLMProvider` and compare F(q)/pAUC outcomes, the same way Phase 1/2's own clean-arm A/B gates
compare prompting/selection changes. This is not yet built and not yet scoped in detail; noting it
here so it isn't lost, to be designed properly (a `LLMProvider` adapter per vendor being
evaluated, a model-comparison arm of the existing clean-arm gate protocol, and a cost-normalized
comparison given the vendors above span more than an order of magnitude in price) when the roadmap
reaches a point where it's the right lever to pull.
