# Prospector

An AI-assisted SDR workflow: score accounts against a written ICP, draft
outreach grounded in evidence, check it mechanically, have a human approve it,
and export to a sequencer.

```
accounts.csv -> score (why) -> draft (grounded) -> check (guards) -> review (human) -> export
```

Built for selling an AI route-to-market platform into CPG — the ICP that ships
is for FMCG manufacturers whose growth is constrained by distributor execution
and secondary-sales visibility — but the ICP is a YAML file, so the domain is
configuration, not code.

**118 tests, no network required.** The tool runs end to end with no API key.

## What this is not

It does not send email. Sending needs a warmed domain, SPF, DKIM, DMARC and a
suppression list; a tool that offers a one-click blast without those is a tool
that burns your domain. Prospector hands a CSV to a system that already solves
deliverability.

It does not scrape or buy data. Accounts come from a file the operator
supplies, so the tool makes no claim about where a prospect's details came from.

It does not send anything a human has not approved. That is a product decision,
not a limitation: the rep's name is on the email.

## The four ideas worth arguing with

**1. An ICP in code is arguable; an ICP in your head is not.**
A rep who says "this account is a fit" makes a claim nobody can check. Every
criterion here carries a weight and a one-line rationale, so a score arrives
with its reasons and can be challenged against what actually converted.

The shipped weights encode a view: distributor-network scale and an
*existing but underperforming* SFA/DMS footprint predict fit better than
headline revenue, because the pain is execution visibility rather than budget.
Revenue is weighted lowest on purpose — it qualifies the deal size, not the
pain. Disagree, change the YAML, re-run `score --explain`, see who moves.

**2. Missing data is not a failed criterion.**
If an account has no distributor count, that criterion leaves both the
numerator and the denominator rather than scoring zero. Otherwise the tool
systematically buries accounts whose *export* was thin, which says nothing
about the prospect. The same logic applies to disqualification: unknown
industry is not wrong industry.

The cost of that choice is that an account matching one field out of seven
scores 1.00. So tier 1 requires a high score **and** at least half the ICP
actually observed — otherwise thin data floats to the top of the work list.

**3. One invented detail ends the conversation.**
A model handed an account record will produce "congratulations on your Vietnam
expansion" when no such fact was supplied. In a cold email to a Chief Sales
Officer, that is unrecoverable, and it damages the sender's company and not
just the rep.

So the prompt states the evidence it may use and forbids anything else, and
`unsupported_claims` checks the output back against the input for two classes of
invention: numbers that appear nowhere in the brief, and capitalised
multi-word phrases that were never supplied. It over-flags deliberately. A
false positive costs five seconds of review; a false negative costs a
relationship.

**4. A sequence's most important job is stopping.**
Every damaging outbound failure is a failure to stop: step 3 going out after a
reply, the breakup email arriving after a meeting is booked, a cadence
continuing after someone asked to be removed. So terminal states are terminal,
`record_event` is the only way state changes, and recording a send against an
ended sequence raises rather than proceeding quietly — if upstream tries it,
that is a bug and it should be loud.

Open tracking is recorded and deliberately changes nothing. Post-MPP it is
unreliable enough that branching on it adds noise, not signal.

## Install and run

```bash
pip install -e ".[dev]"
pytest
```

Score a list and see the reasoning:

```bash
python -m prospector.cli score data/sample_accounts.csv --explain
```

```
Northfield Foods: score 1.00 (tier 1)
  data coverage 100%
  + Industry: meets target (FMCG)
  + Distributor network size: meets target (820)
  + Retail outlets served: meets target (310000)
  + Operating markets: meets target (7)
  + Existing SFA/DMS in place: meets target (True)
  + Stated growth or digitisation priority: meets target (digital transformation)
  + Revenue scale: meets target (1450)
```

Draft outreach for everything tier 2 and better:

```bash
python -m prospector.cli draft data/sample_accounts.csv \
  --sender "Your Name" --company "Your Company" \
  --claim "The one outcome claim you are allowed to make." \
  --steps 1 3 --digest review.md --approve-clean
```

Export what was approved:

```bash
python -m prospector.cli export review_queue.json --out sequencer_import.csv
```

`--provider` is `auto` by default: it uses Claude or GPT when a key is in the
environment and falls back to a deterministic template provider otherwise, so
the same command works on a laptop with keys and in CI without them. The
template is not a stub — it produces sendable copy under the same constraints,
so every stage can be exercised and the model's output compared against it.

## The ICP

`data/icp_cpg.yaml` is the shipped profile written out so it can be edited
without touching Python. A test asserts the YAML and the built-in profile rank
the sample list identically, so the two cannot drift.

Match types: `any_of`, `at_least`, `at_most`, `contains_any`, `is_true`. Any
criterion can be marked `disqualifying`.

## Tests

| File | Covers |
|---|---|
| `test_scoring.py` (23) | Missing data excluded from the denominator; unknown industry not disqualified; thin data demoted out of tier 1; inclusive numeric boundaries; `is_true` treating non-booleans as unknown; ranking, and ties preferring an account with a reachable buyer |
| `test_sequence.py` (22) | Reply, booked meeting, bounce and opt-out each stopping the cadence; a reply in the same tick as a send still winning; sending after a terminal state raising; step spacing on an injected clock; the most overdue sequence surfacing first; response rate computed over started enrollments only |
| `test_personalize.py` (39) | Invented numbers and place names caught; supplied names and acronyms allowed; sentence-initial words not flagged; every cliché, length, question-count, placeholder and salutation rule; each cadence step producing distinct copy |
| `test_pipeline.py` (34) | One-row-per-contact exports merged into one account; `Ltd.`/`Limited` deduped; gaps filled without overwriting good data; bulk approval skipping flagged messages; edits keeping the original; export writing approved rows only; CRM export including rejected accounts |

The clock is injectable throughout, so a three-day gap is tested in
microseconds rather than three days.

## Layout

```
prospector/icp.py          criteria, weights, rationale, tier bands
prospector/accounts.py     CSV load, type coercion, contact seniority, dedupe
prospector/scoring.py      transparent scoring with per-criterion reasons
prospector/llm.py          provider abstraction, the prompt, completion parsing
prospector/personalize.py  generation plus the guards that stop a bad send
prospector/sequence.py     cadence state machine and stop conditions
prospector/review.py       human approval queue
prospector/export.py       sequencer CSV, CRM CSV, markdown digest
prospector/cli.py          score | draft | export
```

## Limitations

- The ICP weights are a hypothesis, not a fitted model. With enough closed-won
  data they should be learned rather than asserted; until then they are an
  argument, and the `--explain` output is how you have it.
- `unsupported_claims` is heuristic. It catches numbers and proper nouns, not a
  fluent sentence that is simply untrue.
- Dedupe is suffix-based. It merges `Ltd.` and `Limited`; it will not catch
  `P&G` and `Procter & Gamble`.
- No persistence layer. State lives in the files each command writes.
- Evaluated against a worked sample list, not a real book of business.

## Licence

MIT.
