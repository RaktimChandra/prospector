"""Scoring: the behaviours that decide whether a rep's day is well spent."""

import pytest

from prospector.accounts import Account, Contact
from prospector.icp import Criterion, Icp, MatchType, default_cpg_icp
from prospector.scoring import score_account, score_all, summarise


def acct(name="Test Co", **fields):
    contacts = fields.pop("contacts", None)
    return Account(name=name, fields=fields, contacts=contacts or [])


def full_account(**overrides):
    base = dict(
        industry="FMCG",
        distributor_count=800.0,
        outlet_reach=300_000.0,
        markets=7.0,
        existing_sfa=True,
        notes="Announced a digital transformation programme",
        revenue_usd_mn=1400.0,
    )
    base.update(overrides)
    return acct(**base)


# -- ICP validation ---------------------------------------------------------
def test_criterion_rejects_non_positive_weight():
    with pytest.raises(ValueError):
        Criterion("x", "X", MatchType.AT_LEAST, 1, weight=0)


def test_criterion_rejects_wrong_target_type():
    with pytest.raises(ValueError):
        Criterion("x", "X", MatchType.ANY_OF, "not-a-list", weight=1)
    with pytest.raises(ValueError):
        Criterion("x", "X", MatchType.AT_LEAST, ["not-a-number"], weight=1)


def test_icp_rejects_inverted_tier_bands():
    with pytest.raises(ValueError):
        Icp(name="bad", tier_1_min=0.4, tier_2_min=0.8)


def test_default_icp_is_well_formed():
    icp = default_cpg_icp()
    assert icp.total_weight > 0
    assert any(c.disqualifying for c in icp.criteria)
    assert all(c.rationale for c in icp.criteria), "every criterion needs a stated rationale"


# -- the core scoring behaviours --------------------------------------------
def test_perfect_account_scores_one_and_lands_tier_1():
    s = score_account(full_account(), default_cpg_icp())
    assert s.value == pytest.approx(1.0)
    assert s.tier == 1
    assert not s.disqualified
    assert s.coverage == pytest.approx(1.0)


def test_wrong_industry_is_disqualified_regardless_of_everything_else():
    """A perfect fit on every other axis must not rescue the wrong industry."""
    s = score_account(full_account(industry="Industrial Machinery"), default_cpg_icp())
    assert s.disqualified
    assert s.disqualified_by == "Industry"
    assert s.value == 0.0
    assert s.tier == 3


def test_unknown_industry_is_not_disqualified():
    """Absent data is not the same as failing data -- throwing away an account
    because a column was empty loses real pipeline."""
    a = full_account()
    a.fields["industry"] = ""
    s = score_account(a, default_cpg_icp())
    assert not s.disqualified
    assert "Industry" in s.missing_data


def test_missing_data_is_excluded_from_the_denominator():
    """An account with thin data must not be penalised as though it failed."""
    sparse = acct(industry="FMCG", distributor_count=800.0)  # everything else absent
    s = score_account(sparse, default_cpg_icp())
    assert s.value == pytest.approx(1.0)  # both known criteria matched
    assert s.coverage < 0.5
    assert len(s.missing_data) == 5


def test_thin_data_cannot_claim_tier_1():
    """A 1.00 score on two fields out of seven is not a tier-1 account."""
    sparse = acct(industry="FMCG", distributor_count=800.0)
    s = score_account(sparse, default_cpg_icp())
    assert s.value == pytest.approx(1.0)
    assert s.tier == 2, "high score on low coverage must be demoted"


def test_good_coverage_keeps_tier_1():
    s = score_account(full_account(), default_cpg_icp())
    assert s.coverage >= 0.5 and s.tier == 1


def test_small_account_falls_to_tier_3():
    s = score_account(
        full_account(
            distributor_count=20.0, outlet_reach=900.0, markets=1.0,
            existing_sfa=False, notes="no plans", revenue_usd_mn=10.0,
        ),
        default_cpg_icp(),
    )
    assert s.tier == 3
    assert s.value < 0.5


# -- match types ------------------------------------------------------------
def test_at_least_boundary_is_inclusive():
    icp = Icp(name="t", criteria=[Criterion("n", "N", MatchType.AT_LEAST, 200, 1.0)])
    assert score_account(acct(n=200.0), icp).value == pytest.approx(1.0)
    assert score_account(acct(n=199.0), icp).value == pytest.approx(0.0)


def test_at_most_boundary_is_inclusive():
    icp = Icp(name="t", criteria=[Criterion("n", "N", MatchType.AT_MOST, 10, 1.0)])
    assert score_account(acct(n=10.0), icp).value == pytest.approx(1.0)
    assert score_account(acct(n=11.0), icp).value == pytest.approx(0.0)


def test_any_of_is_case_insensitive():
    icp = Icp(name="t", criteria=[Criterion("k", "K", MatchType.ANY_OF, ["fmcg"], 1.0)])
    assert score_account(acct(k="FMCG"), icp).value == pytest.approx(1.0)
    assert score_account(acct(k="  fmcg  "), icp).value == pytest.approx(1.0)
    assert score_account(acct(k="Mining"), icp).value == pytest.approx(0.0)


def test_contains_any_reports_the_matched_phrase():
    icp = Icp(name="t", criteria=[
        Criterion("notes", "Notes", MatchType.CONTAINS_ANY, ["route to market"], 1.0)
    ])
    s = score_account(acct(notes="Named ROUTE TO MARKET a board priority"), icp)
    assert s.value == pytest.approx(1.0)
    assert "route to market" in s.matched_reasons[0]


def test_is_true_treats_non_boolean_as_missing():
    """'unknown' must not read as False -- that would invent a negative signal."""
    icp = Icp(name="t", criteria=[Criterion("f", "F", MatchType.IS_TRUE, True, 1.0)])
    assert score_account(acct(f=True), icp).value == pytest.approx(1.0)
    assert score_account(acct(f=False), icp).value == pytest.approx(0.0)
    s = score_account(acct(f="maybe"), icp)
    assert s.missing_data == ["F"]


# -- explanation ------------------------------------------------------------
def test_score_carries_its_reasons():
    s = score_account(full_account(), default_cpg_icp())
    assert len(s.matched_reasons) == 7
    assert s.missed_reasons == []
    text = s.explain()
    assert "Distributor network size" in text and "score 1.00" in text


def test_top_signals_are_ordered_by_weight():
    """What the email opens with must be the heaviest matched criterion."""
    s = score_account(full_account(), default_cpg_icp())
    assert len(s.top_signals) == 3
    assert "Industry" in s.top_signals or "Distributor network size" in s.top_signals
    weights = {c.label: c.weight for c in default_cpg_icp().criteria}
    picked = [weights[label] for label in s.top_signals]
    assert picked == sorted(picked, reverse=True)


def test_disqualified_explanation_says_why():
    s = score_account(full_account(industry="Mining"), default_cpg_icp())
    assert "DISQUALIFIED by Industry" in s.explain()


# -- ranking ----------------------------------------------------------------
def test_ranking_puts_best_first_and_disqualified_last():
    accounts = [
        full_account(industry="Mining", name="Disqualified Co"),
        acct("Weak Co", industry="FMCG", distributor_count=5.0, outlet_reach=10.0,
             markets=1.0, existing_sfa=False, notes="none", revenue_usd_mn=1.0),
        full_account(name="Strong Co"),
    ]
    ranked = score_all(accounts, default_cpg_icp())
    assert ranked[0].account.name == "Strong Co"
    assert ranked[-1].account.name == "Disqualified Co"


def test_ties_prefer_the_account_with_a_reachable_buyer():
    """Two identical accounts: the one with someone to email is workable today."""
    with_buyer = full_account(name="Has Buyer")
    with_buyer.contacts = [Contact("A Person", "Chief Sales Officer", "a@x.com")]
    without = full_account(name="No Buyer")

    ranked = score_all([without, with_buyer], default_cpg_icp())
    assert ranked[0].account.name == "Has Buyer"


def test_summarise_counts_tiers_and_workable():
    strong = full_account(name="Strong")
    strong.contacts = [Contact("P", "Chief Sales Officer", "p@x.com")]
    accounts = [strong, full_account(industry="Mining", name="DQ")]
    out = summarise(score_all(accounts, default_cpg_icp()))
    assert out["total"] == 2
    assert out["disqualified"] == 1
    assert out["tier_1"] == 1
    assert out["workable"] == 1


def test_score_serialises():
    d = score_account(full_account(), default_cpg_icp()).as_dict()
    for key in ("account", "score", "tier", "coverage", "matched", "top_signals"):
        assert key in d
