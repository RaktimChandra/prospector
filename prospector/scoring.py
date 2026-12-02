"""Transparent ICP scoring.

Two rules shape everything here.

**Every score carries its reasons.** The output is not a number, it is a number
plus the list of criteria that fired and the ones that did not. A rep opening
tier 1 should be able to see, in one glance, the three facts that put it there
— those facts are also the raw material for the first email.

**Missing data is not a failure.** If an account has no distributor count, that
criterion is excluded from both the numerator and the denominator rather than
scored zero. Otherwise the tool systematically buries accounts whose data
happens to be thin, which is a property of the export, not of the prospect.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .accounts import Account
from .icp import Criterion, Icp, MatchType


@dataclass(frozen=True)
class CriterionResult:
    criterion: Criterion
    matched: bool
    evaluated: bool          # False when the account has no data for it
    observed: Any = None

    @property
    def reason(self) -> str:
        if not self.evaluated:
            return f"{self.criterion.label}: no data"
        verb = "meets" if self.matched else "misses"
        return f"{self.criterion.label}: {verb} target ({self._observed_str()})"

    def _observed_str(self) -> str:
        v = self.observed
        if isinstance(v, float) and v.is_integer():
            return str(int(v))
        if isinstance(v, str) and len(v) > 60:
            return v[:57] + "..."
        return str(v)


@dataclass
class Score:
    account: Account
    value: float                       # 0.0 - 1.0
    tier: int                          # 1 work now, 2 sequence, 3 skip
    disqualified: bool = False
    disqualified_by: str = ""
    results: list[CriterionResult] = field(default_factory=list)
    coverage: float = 0.0              # share of ICP weight we had data for

    @property
    def matched_reasons(self) -> list[str]:
        return [r.reason for r in self.results if r.evaluated and r.matched]

    @property
    def missed_reasons(self) -> list[str]:
        return [r.reason for r in self.results if r.evaluated and not r.matched]

    @property
    def missing_data(self) -> list[str]:
        return [r.criterion.label for r in self.results if not r.evaluated]

    @property
    def top_signals(self) -> list[str]:
        """The highest-weight criteria that matched -- what to open the email with."""
        hits = [r for r in self.results if r.evaluated and r.matched]
        hits.sort(key=lambda r: -r.criterion.weight)
        return [r.criterion.label for r in hits[:3]]

    def explain(self) -> str:
        lines = [f"{self.account.name}: score {self.value:.2f} (tier {self.tier})"]
        if self.disqualified:
            lines.append(f"  DISQUALIFIED by {self.disqualified_by}")
            return "\n".join(lines)
        lines.append(f"  data coverage {self.coverage:.0%}")
        for r in self.results:
            mark = "  +" if (r.evaluated and r.matched) else ("  -" if r.evaluated else "  ?")
            lines.append(f"{mark} {r.reason}")
        return "\n".join(lines)

    def as_dict(self) -> dict:
        return {
            "account": self.account.name,
            "score": round(self.value, 4),
            "tier": self.tier,
            "disqualified": self.disqualified,
            "disqualified_by": self.disqualified_by,
            "coverage": round(self.coverage, 4),
            "matched": self.matched_reasons,
            "missed": self.missed_reasons,
            "missing_data": self.missing_data,
            "top_signals": self.top_signals,
        }


def _evaluate(criterion: Criterion, account: Account) -> CriterionResult:
    raw = account.get(criterion.key)

    if raw is None or raw == "":
        return CriterionResult(criterion, matched=False, evaluated=False, observed=None)

    m = criterion.match
    if m is MatchType.ANY_OF:
        observed = str(raw).strip().lower()
        targets = {str(t).strip().lower() for t in criterion.target}
        return CriterionResult(criterion, observed in targets, True, raw)

    if m is MatchType.CONTAINS_ANY:
        hay = str(raw).lower()
        hit = next((t for t in criterion.target if str(t).lower() in hay), None)
        return CriterionResult(criterion, hit is not None, True, hit or raw)

    if m is MatchType.AT_LEAST:
        try:
            return CriterionResult(criterion, float(raw) >= float(criterion.target), True, raw)
        except (TypeError, ValueError):
            return CriterionResult(criterion, False, False, raw)

    if m is MatchType.AT_MOST:
        try:
            return CriterionResult(criterion, float(raw) <= float(criterion.target), True, raw)
        except (TypeError, ValueError):
            return CriterionResult(criterion, False, False, raw)

    if m is MatchType.IS_TRUE:
        if not isinstance(raw, bool):
            return CriterionResult(criterion, False, False, raw)
        return CriterionResult(criterion, raw is True, True, raw)

    return CriterionResult(criterion, False, False, raw)


def score_account(account: Account, icp: Icp) -> Score:
    results = [_evaluate(c, account) for c in icp.criteria]

    # A disqualifying criterion that was evaluated and failed ends it. Note the
    # "evaluated" guard: unknown industry is not the same as wrong industry, and
    # throwing away an account on absent data loses real pipeline.
    for r in results:
        if r.criterion.disqualifying and r.evaluated and not r.matched:
            return Score(
                account=account,
                value=0.0,
                tier=3,
                disqualified=True,
                disqualified_by=r.criterion.label,
                results=results,
                coverage=0.0,
            )

    evaluated_weight = sum(r.criterion.weight for r in results if r.evaluated)
    matched_weight = sum(r.criterion.weight for r in results if r.evaluated and r.matched)

    value = (matched_weight / evaluated_weight) if evaluated_weight > 0 else 0.0
    coverage = (evaluated_weight / icp.total_weight) if icp.total_weight else 0.0

    # Thin data makes a high score unreliable, so a tier-1 claim requires both a
    # high score and enough of the ICP actually observed. Without this, an
    # account with one matching field scores 1.00 and goes to the top.
    tier = icp.tier_for(value)
    if tier == 1 and coverage < 0.5:
        tier = 2

    return Score(
        account=account,
        value=value,
        tier=tier,
        results=results,
        coverage=coverage,
    )


def score_all(accounts: list[Account], icp: Icp) -> list[Score]:
    """Scores and ranks. Ties break towards accounts with a known buyer contact,
    because a perfect-fit account with nobody to email is not yet workable."""
    scores = [score_account(a, icp) for a in accounts]
    scores.sort(
        key=lambda s: (
            s.disqualified,
            -s.value,
            not s.account.has_buyer_contact,
            -s.coverage,
            s.account.name,
        )
    )
    return scores


def summarise(scores: list[Score]) -> dict:
    live = [s for s in scores if not s.disqualified]
    return {
        "total": len(scores),
        "disqualified": len(scores) - len(live),
        "tier_1": sum(1 for s in live if s.tier == 1),
        "tier_2": sum(1 for s in live if s.tier == 2),
        "tier_3": sum(1 for s in live if s.tier == 3),
        "workable": sum(1 for s in live if s.tier <= 2 and s.account.has_buyer_contact),
        "mean_coverage": round(
            sum(s.coverage for s in live) / len(live), 4
        ) if live else 0.0,
    }
