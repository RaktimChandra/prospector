"""Ideal Customer Profile: the thing an SDR is actually paid to apply.

The point of writing an ICP down as data rather than keeping it in your head is
that it becomes arguable. A rep who says "this account is a fit" is making a
claim nobody can check. A rubric that says *which* criteria fired, with what
weight, can be challenged, corrected, and improved from what actually converted.

Every criterion carries an explicit weight and a plain-language rationale, so
the score a rep acts on comes with the reason attached.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import yaml


class MatchType(str, Enum):
    """How a criterion compares an account field against its target."""

    ANY_OF = "any_of"          # categorical overlap, e.g. region in {APAC, LATAM}
    AT_LEAST = "at_least"      # numeric floor, e.g. revenue >= 500
    AT_MOST = "at_most"        # numeric ceiling
    CONTAINS_ANY = "contains_any"  # keyword present in free text
    IS_TRUE = "is_true"        # boolean flag


@dataclass(frozen=True)
class Criterion:
    """One scored attribute of the ICP.

    `weight` is relative, not a percentage: scores are normalised against the
    total weight of criteria that could be evaluated, so an account missing a
    data point is not silently penalised as though it had failed.
    """

    key: str                 # which account field to read
    label: str               # human-readable name, used in the reason string
    match: MatchType
    target: Any
    weight: float
    rationale: str = ""      # why this predicts fit, in one line
    disqualifying: bool = False  # a hard no, regardless of everything else

    def __post_init__(self) -> None:
        if self.weight <= 0:
            raise ValueError(f"criterion {self.key!r} must have a positive weight")
        if self.match in (MatchType.ANY_OF, MatchType.CONTAINS_ANY) and not isinstance(
            self.target, (list, tuple, set)
        ):
            raise ValueError(f"criterion {self.key!r} with {self.match.value} needs a list target")
        if self.match in (MatchType.AT_LEAST, MatchType.AT_MOST) and not isinstance(
            self.target, (int, float)
        ):
            raise ValueError(f"criterion {self.key!r} with {self.match.value} needs a number")


@dataclass
class Icp:
    name: str
    description: str = ""
    criteria: list[Criterion] = field(default_factory=list)
    # Score bands. An SDR's real question is not "what is the score" but
    # "do I spend an hour on this today", so the bands carry the action.
    tier_1_min: float = 0.75   # work now, personally researched
    tier_2_min: float = 0.50   # worth a sequence
    # Below tier_2_min: do not spend a human minute on it.

    def __post_init__(self) -> None:
        if not 0 < self.tier_2_min < self.tier_1_min <= 1.0:
            raise ValueError("require 0 < tier_2_min < tier_1_min <= 1.0")

    @property
    def total_weight(self) -> float:
        return sum(c.weight for c in self.criteria)

    def tier_for(self, score: float) -> int:
        if score >= self.tier_1_min:
            return 1
        if score >= self.tier_2_min:
            return 2
        return 3

    @staticmethod
    def from_dict(d: dict) -> "Icp":
        criteria = []
        for raw in d.get("criteria", []):
            criteria.append(
                Criterion(
                    key=raw["key"],
                    label=raw.get("label", raw["key"].replace("_", " ").title()),
                    match=MatchType(raw["match"]),
                    target=raw.get("target"),
                    weight=float(raw["weight"]),
                    rationale=raw.get("rationale", ""),
                    disqualifying=bool(raw.get("disqualifying", False)),
                )
            )
        icp = Icp(
            name=d["name"],
            description=d.get("description", ""),
            criteria=criteria,
        )
        if "tier_1_min" in d:
            icp.tier_1_min = float(d["tier_1_min"])
        if "tier_2_min" in d:
            icp.tier_2_min = float(d["tier_2_min"])
        icp.__post_init__()
        return icp

    @staticmethod
    def from_yaml(path: str) -> "Icp":
        with open(path, "r", encoding="utf-8") as fh:
            return Icp.from_dict(yaml.safe_load(fh))


def default_cpg_icp() -> Icp:
    """A worked ICP for selling an AI route-to-market platform into CPG.

    The weights encode a view that is worth arguing with, which is the point:
    distributor-network scale and an existing-but-underperforming SFA/DMS
    footprint predict fit better than headline revenue, because the pain is
    execution visibility rather than budget.
    """
    return Icp(
        name="CPG / FMCG enterprise — AI route-to-market",
        description=(
            "Manufacturers selling through fragmented general trade, where "
            "secondary-sales visibility and distributor execution are the "
            "constraint on growth."
        ),
        criteria=[
            Criterion(
                key="industry",
                label="Industry",
                match=MatchType.ANY_OF,
                target=["cpg", "fmcg", "food and beverage", "personal care", "confectionery"],
                weight=3.0,
                rationale="The platform is built for CPG route-to-market; adjacent industries need a different story.",
                disqualifying=True,
            ),
            Criterion(
                key="distributor_count",
                label="Distributor network size",
                match=MatchType.AT_LEAST,
                target=200,
                weight=3.0,
                rationale="Below a few hundred distributors, spreadsheets still work and there is no urgency.",
            ),
            Criterion(
                key="outlet_reach",
                label="Retail outlets served",
                match=MatchType.AT_LEAST,
                target=50_000,
                weight=2.5,
                rationale="Outlet count is the best available proxy for general-trade fragmentation.",
            ),
            Criterion(
                key="markets",
                label="Operating markets",
                match=MatchType.AT_LEAST,
                target=3,
                weight=1.5,
                rationale="Multi-market operators feel inconsistent RTM execution most sharply.",
            ),
            Criterion(
                key="existing_sfa",
                label="Existing SFA/DMS in place",
                match=MatchType.IS_TRUE,
                target=True,
                weight=2.0,
                rationale=(
                    "Counter-intuitive but reliable: an incumbent system proves budget and "
                    "mandate exist, and low adoption of it is the opening."
                ),
            ),
            Criterion(
                key="notes",
                label="Stated growth or digitisation priority",
                match=MatchType.CONTAINS_ANY,
                target=[
                    "digital transformation",
                    "route to market",
                    "distribution expansion",
                    "sales uplift",
                    "general trade",
                    "modern trade",
                    "eb2b",
                ],
                weight=2.0,
                rationale="A public commitment gives the first email a reason to exist.",
            ),
            Criterion(
                key="revenue_usd_mn",
                label="Revenue scale",
                match=MatchType.AT_LEAST,
                target=250,
                weight=1.0,
                rationale="Weighted low on purpose: scale qualifies the deal size, not the pain.",
            ),
        ],
    )
