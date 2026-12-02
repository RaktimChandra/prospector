"""Accounts, review, export, and one run of the whole thing."""

import csv
import json

import pytest

from prospector.accounts import Account, Contact, dedupe, load_csv, normalise_row
from prospector.export import export_crm_csv, export_markdown_digest, export_sequencer_csv
from prospector.icp import Icp, default_cpg_icp
from prospector.llm import TemplateProvider, get_provider
from prospector.personalize import generate
from prospector.review import Decision, ReviewItem, ReviewQueue
from prospector.scoring import score_all

SAMPLE = "data/sample_accounts.csv"


# -- account loading --------------------------------------------------------
def test_normalise_row_types_numbers_and_booleans():
    a = normalise_row({
        "account": "Test Co", "distributor_count": "1,200", "markets": "4",
        "existing_sfa": "yes", "revenue_usd_mn": "", "industry": " FMCG ",
    })
    assert a.name == "Test Co"
    assert a.get("distributor_count") == 1200.0
    assert a.get("markets") == 4.0
    assert a.get("existing_sfa") is True
    assert a.get("revenue_usd_mn") is None
    assert a.get("industry") == "FMCG"


def test_unknown_boolean_stays_unknown_not_false():
    """'maybe' must not become False -- that invents a negative signal."""
    assert normalise_row({"account": "X", "existing_sfa": "maybe"}).get("existing_sfa") is None


def test_row_without_an_account_name_is_rejected():
    with pytest.raises(ValueError):
        normalise_row({"industry": "FMCG"})


def test_unexpected_columns_are_carried_through():
    """A new column from a new data source must not be silently dropped."""
    a = normalise_row({"account": "X", "some_new_field": "keep me"})
    assert a.get("some_new_field") == "keep me"


def test_load_csv_merges_repeated_account_rows_into_one_account():
    """Exports carry one row per contact; five rows is not five companies."""
    accounts = load_csv(SAMPLE)
    northfield = next(a for a in accounts if a.name == "Northfield Foods")
    assert len(northfield.contacts) == 2
    assert {c.name for c in northfield.contacts} == {"Asha Menon", "Rahul Iyer"}


def test_load_csv_fills_gaps_from_later_rows_without_overwriting():
    accounts = load_csv(SAMPLE)
    orchard = next(a for a in accounts if a.name.startswith("Orchard"))
    assert orchard.get("distributor_count") == 610.0, "good data must survive a sparse later row"
    assert len(orchard.contacts) == 2


def test_dedupe_collapses_legal_suffix_variants():
    """'Ltd.' and 'Limited' are the same company; emailing both burns a domain."""
    accounts = dedupe(load_csv(SAMPLE))
    cordial = [a for a in accounts if "cordial" in a.name.lower()]
    assert len(cordial) == 1, f"expected one Cordial, got {[a.name for a in cordial]}"


def test_dedupe_is_idempotent():
    once = dedupe(load_csv(SAMPLE))
    assert len(dedupe(once)) == len(once)


# -- contacts ---------------------------------------------------------------
@pytest.mark.parametrize("title,is_buyer", [
    ("Chief Sales Officer", True),
    ("Sales Transformation Lead", True),
    ("Head of Digital Commerce", False),
    ("Route to Market Director", True),
    ("Software Engineer", False),
    ("IT Director", False),
])
def test_buyer_titles_are_recognised(title, is_buyer):
    assert Contact("A Person", title).is_buyer is is_buyer


def test_best_contact_prefers_the_more_senior_buyer():
    a = Account("X", contacts=[
        Contact("Ops Person", "Sales Operations Manager"),
        Contact("Chief Person", "Chief Sales Officer"),
    ])
    assert a.best_contact.name == "Chief Person"


def test_best_contact_is_none_when_there_are_no_contacts():
    assert Account("X").best_contact is None
    assert not Account("X").has_buyer_contact


# -- providers --------------------------------------------------------------
def test_get_provider_returns_the_template_when_asked():
    assert get_provider("template").name == "template"


def test_get_provider_auto_falls_back_without_keys(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert get_provider("auto").name == "template"


def test_get_provider_rejects_nonsense():
    with pytest.raises(ValueError):
        get_provider("not-a-provider")


# -- review -----------------------------------------------------------------
def _queue_of(n_flagged=1, n_clean=2):
    from prospector.personalize import Message
    items = []
    for i in range(n_flagged):
        items.append(Message("Flagged Co", "P", "p@x.com", 1, "s", "body", "t",
                             issues=["cliche: 'synergy'"]))
    for i in range(n_clean):
        items.append(Message(f"Clean Co {i}", "P", "p@x.com", 1, "s", "body", "t"))
    return ReviewQueue.from_messages(items)


def test_queue_puts_flagged_messages_first():
    q = _queue_of()
    assert q.items[0].needs_attention
    assert not q.items[-1].needs_attention


def test_approve_clean_skips_flagged_messages():
    """The review step would be decorative if bulk approval swept up the bad ones."""
    q = _queue_of(n_flagged=1, n_clean=2)
    assert q.approve_clean(reviewer="R") == 2
    assert len(q.sendable) == 2
    assert q.flagged[0].decision is Decision.PENDING


def test_approve_clean_respects_a_limit():
    q = _queue_of(n_flagged=0, n_clean=5)
    assert q.approve_clean(limit=2) == 2
    assert len(q.pending) == 3


def test_editing_keeps_the_original_for_comparison():
    q = _queue_of(n_flagged=1, n_clean=0)
    item = q.items[0]
    item.edit("A human rewrote this properly. Shall we talk?", reviewer="Raktim")
    assert item.decision is Decision.EDITED
    assert item.original_body == "body"
    assert item.message.issues == [], "the human has taken responsibility for the copy"
    assert item.is_sendable


def test_an_empty_edit_is_refused():
    item = ReviewItem(_queue_of(n_flagged=1, n_clean=0).items[0].message)
    with pytest.raises(ValueError):
        item.edit("   ")


def test_rejection_is_not_sendable():
    q = _queue_of(n_flagged=0, n_clean=1)
    q.items[0].reject(reviewer="R", note="wrong persona")
    assert not q.items[0].is_sendable
    assert q.summary()["sendable"] == 0


def test_queue_summary_groups_issues_by_kind():
    q = _queue_of(n_flagged=2, n_clean=1)
    s = q.summary()
    assert s["total"] == 3 and s["flagged"] == 2
    assert s["issues_by_kind"].get("cliche") == 2


# -- export -----------------------------------------------------------------
def test_sequencer_export_writes_approved_rows_only(tmp_path):
    q = _queue_of(n_flagged=1, n_clean=2)
    q.approve_clean()
    out = tmp_path / "seq.csv"
    rows = export_sequencer_csv(q.items, str(out))
    assert rows == 2
    with open(out, newline="", encoding="utf-8") as fh:
        data = list(csv.DictReader(fh))
    assert len(data) == 2
    assert all(r["company_name"].startswith("Clean") for r in data)
    assert "Flagged Co" not in {r["company_name"] for r in data}


def test_sequencer_export_skips_rows_with_no_email(tmp_path):
    from prospector.personalize import Message
    q = ReviewQueue.from_messages([Message("No Email Co", "P", "", 1, "s", "b", "t")])
    q.approve_clean()
    assert export_sequencer_csv(q.items, str(tmp_path / "s.csv")) == 0


def test_sequencer_export_splits_names(tmp_path):
    from prospector.personalize import Message
    q = ReviewQueue.from_messages([Message("C", "Asha Menon", "a@x.com", 1, "s", "b", "t")])
    q.approve_clean()
    out = tmp_path / "s.csv"
    export_sequencer_csv(q.items, str(out))
    row = list(csv.DictReader(open(out, newline="", encoding="utf-8")))[0]
    assert row["first_name"] == "Asha" and row["last_name"] == "Menon"


def test_crm_export_includes_the_accounts_we_rejected(tmp_path):
    """'We looked and it did not fit, here is why' stops two reps repeating work."""
    scores = score_all(dedupe(load_csv(SAMPLE)), default_cpg_icp())
    out = tmp_path / "crm.csv"
    rows = export_crm_csv(scores, str(out))
    assert rows == len(scores)
    data = list(csv.DictReader(open(out, newline="", encoding="utf-8")))
    assert any(r["ICP Tier"] == "DQ" for r in data)
    assert any(r["Missing Data"] for r in data)


def test_markdown_digest_separates_flagged_from_clean(tmp_path):
    q = _queue_of(n_flagged=1, n_clean=1)
    out = tmp_path / "digest.md"
    assert export_markdown_digest(q.items, str(out)) == 2
    text = out.read_text(encoding="utf-8")
    assert "Needs attention (1)" in text and "Clean (1)" in text


# -- the whole thing --------------------------------------------------------
def test_full_pipeline_from_csv_to_approved_export(tmp_path):
    accounts = dedupe(load_csv(SAMPLE))
    scores = score_all(accounts, default_cpg_icp())

    messages = [
        generate(
            s, TemplateProvider(),
            sender_name="Raktim Chandra", sender_company="Salescode.ai",
            value_claim="We guarantee a minimum 3% sales uplift, contractually.",
            step=1,
        )
        for s in scores
        if not s.disqualified and s.tier <= 2 and s.account.best_contact is not None
    ]
    assert messages, "the sample list must yield workable accounts"

    # Nothing disqualified may be written to.
    assert "Stonebridge Mills" not in {m.account for m in messages}

    queue = ReviewQueue.from_messages(messages)
    approved = queue.approve_clean(reviewer="Raktim Chandra")
    assert approved == len(messages), "template copy should pass every check"

    seq = tmp_path / "sequencer.csv"
    assert export_sequencer_csv(queue.items, str(seq), tiers={m.account: 1 for m in messages}) == len(messages)

    qjson = tmp_path / "queue.json"
    queue.write_json(str(qjson))
    payload = json.loads(qjson.read_text(encoding="utf-8"))
    assert payload["summary"]["sendable"] == len(messages)
    assert len(payload["items"]) == len(messages)


def test_icp_yaml_matches_the_builtin_profile():
    """The shipped YAML is the built-in ICP written out; they must not drift."""
    from_yaml = Icp.from_yaml("data/icp_cpg.yaml")
    builtin = default_cpg_icp()
    assert {c.key for c in from_yaml.criteria} == {c.key for c in builtin.criteria}
    assert from_yaml.total_weight == pytest.approx(builtin.total_weight)
    assert from_yaml.tier_1_min == builtin.tier_1_min


def test_yaml_and_builtin_rank_the_sample_list_identically():
    accounts = dedupe(load_csv(SAMPLE))
    a = [s.account.name for s in score_all(accounts, Icp.from_yaml("data/icp_cpg.yaml"))]
    b = [s.account.name for s in score_all(accounts, default_cpg_icp())]
    assert a == b
