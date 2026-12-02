"""Message generation and, mainly, the checks that stop a bad one going out.

`unsupported_claims` is the test block that matters. A model handed an account
record will cheerfully produce "congratulations on your Vietnam expansion" when
no such fact was supplied, and one invented detail in a cold email to a CSO ends
the conversation and embarrasses the sender's company.
"""

import pytest

from prospector.accounts import Account, Contact
from prospector.icp import default_cpg_icp
from prospector.llm import Brief, TemplateProvider, parse_completion
from prospector.personalize import (
    BANNED_PHRASES,
    Message,
    build_brief,
    check,
    generate,
    ordered_signals,
    unsupported_claims,
)
from prospector.scoring import score_account


def make_account(notes="Announced a route to market programme"):
    return Account(
        name="Northfield Foods",
        fields=dict(
            industry="FMCG", distributor_count=800.0, outlet_reach=300_000.0,
            markets=7.0, existing_sfa=True, notes=notes, revenue_usd_mn=1400.0,
        ),
        contacts=[Contact("Asha Menon", "Chief Sales Officer", "asha@example.com")],
    )


def make_brief(step=1, max_words=90):
    score = score_account(make_account(), default_cpg_icp())
    return build_brief(
        score,
        make_account().contacts[0],
        sender_name="Raktim Chandra",
        sender_company="Salescode.ai",
        value_claim="We guarantee a minimum 3% sales uplift, contractually.",
        step=step,
        max_words=max_words,
    )


def msg(body, subject="a subject line", step=1, contact="Asha Menon"):
    return Message(
        account="Northfield Foods", contact=contact, contact_email="asha@example.com",
        step=step, subject=subject, body=body, provider="test",
    )


# -- the brief --------------------------------------------------------------
def test_brief_carries_only_supplied_evidence():
    b = make_brief()
    assert b.evidence == ["Announced a route to market programme"]
    assert b.account_name == "Northfield Foods"


def test_prompt_forbids_invention_explicitly():
    p = make_brief().to_prompt()
    assert "Invent nothing" in p
    assert "EVIDENCE ON FILE" in p
    assert "SUBJECT:" in p and "BODY:" in p


def test_prompt_changes_with_sequence_step():
    assert "first touch" in make_brief(step=1).to_prompt()
    assert "Second touch" in make_brief(step=2).to_prompt()
    assert "Final touch" in make_brief(step=4).to_prompt()


def test_signals_are_ordered_strongest_first_and_industry_last():
    """Opening with 'you are a CPG company' says nothing; it is table stakes."""
    score = score_account(make_account(), default_cpg_icp())
    signals = ordered_signals(score)
    assert signals, "a matching account must produce signals"
    assert "Industry" not in signals[0], "the disqualifying criterion must not lead"


# -- parsing ----------------------------------------------------------------
def test_parse_completion_reads_subject_and_body():
    s, b = parse_completion("SUBJECT: a line\nBODY: the message")
    assert s == "a line" and b == "the message"


def test_parse_completion_tolerates_model_preamble():
    """Models add 'Here is the email:' even when told not to."""
    s, b = parse_completion("Sure! Here you go:\n\nSUBJECT: a line\nBODY: the message")
    assert s == "a line" and b == "the message"


def test_parse_completion_joins_a_multiline_body():
    _, b = parse_completion("SUBJECT: x\nBODY: first part\nsecond part")
    assert b == "first part second part"


def test_parse_completion_raises_rather_than_sending_half_a_message():
    with pytest.raises(ValueError):
        parse_completion("I'd rather not write that.")
    with pytest.raises(ValueError):
        parse_completion("SUBJECT: only a subject")


# -- the hallucination guard ------------------------------------------------
def test_invented_number_is_caught():
    b = make_brief()
    out = unsupported_claims("Asha - I saw your 42% growth last year.", b)
    assert any("42" in p for p in out)


def test_number_present_in_the_evidence_is_allowed():
    score = score_account(make_account(notes="Targeting 12% volume growth"), default_cpg_icp())
    b = build_brief(
        score, make_account().contacts[0],
        sender_name="R", sender_company="S", value_claim="x", step=1,
    )
    assert not any("12" in p for p in unsupported_claims("Your 12% target stood out.", b))


def test_invented_place_name_is_caught():
    b = make_brief()
    out = unsupported_claims("Asha - congratulations on the Vietnam expansion.", b)
    assert any("Vietnam" in p for p in out)


def test_names_from_the_brief_are_allowed():
    b = make_brief()
    out = unsupported_claims("Asha - Northfield Foods caught my eye.", b)
    assert out == [], f"should allow supplied names, got {out}"


def test_acronyms_are_not_flagged():
    """RTM, SFA, AI are vocabulary, not invented proper nouns."""
    b = make_brief()
    assert unsupported_claims("Asha - most RTM and SFA rollouts stall on adoption.", b) == []


def test_sentence_initial_words_are_not_flagged():
    b = make_brief()
    assert unsupported_claims("Asha - one thought. Distribution is the constraint.", b) == []


def test_the_claim_we_supplied_is_allowed():
    b = make_brief()
    assert unsupported_claims("We guarantee a minimum 3% sales uplift, contractually.", b) == []


# -- the mechanical checks --------------------------------------------------
@pytest.mark.parametrize("phrase", ["I hope this finds you well", "reaching out", "synergy",
                                    "game-changer", "quick question", "circle back"])
def test_cliches_are_flagged(phrase):
    body = f"Asha - {phrase} about distribution. Shall we talk?"
    issues = check(msg(body), make_brief())
    assert any("cliche" in i for i in issues), f"{phrase!r} should be flagged"


def test_banned_phrase_list_is_lowercase_for_matching():
    assert all(p == p.lower() for p in BANNED_PHRASES)


def test_over_length_body_is_flagged():
    body = "Asha - " + ("distribution " * 120) + "shall we talk?"
    assert any("too long" in i for i in check(msg(body), make_brief(max_words=90)))


def test_trivially_short_body_is_flagged():
    assert any("too short" in i for i in check(msg("Asha - hi?"), make_brief()))


def test_missing_question_is_flagged():
    body = "Asha - I looked at Northfield Foods and thought the distribution footprint was notable."
    assert any("no question" in i for i in check(msg(body), make_brief()))


def test_too_many_questions_is_flagged():
    body = ("Asha - is distribution a priority? Are you measuring it? Who owns it? "
            "Should we talk about Northfield Foods?")
    assert any("questions: pick one" in i for i in check(msg(body), make_brief()))


def test_exclamation_mark_is_flagged():
    body = "Asha - Northfield Foods looks like a great fit! Shall we talk?"
    assert any("exclamation" in i for i in check(msg(body), make_brief()))


def test_long_subject_is_flagged():
    long_subject = "this is a very long subject line indeed for an email"
    body = "Asha - a thought on distribution at Northfield Foods. Worth a chat?"
    assert any("subject too long" in i for i in check(msg(body, subject=long_subject), make_brief()))


def test_subject_ending_in_punctuation_is_flagged():
    body = "Asha - a thought on distribution at Northfield Foods. Worth a chat?"
    assert any("punctuation" in i for i in check(msg(body, subject="a thought."), make_brief()))


def test_not_addressing_the_recipient_is_flagged():
    body = "Hello there - a thought on distribution at Northfield Foods. Worth a chat?"
    assert any("by name" in i for i in check(msg(body), make_brief()))


@pytest.mark.parametrize("placeholder", ["{{first_name}}", "[company]", "<Name>"])
def test_unfilled_placeholders_are_flagged(placeholder):
    body = f"Asha - a thought for {placeholder} on distribution. Worth a chat?"
    assert any("placeholder" in i for i in check(msg(body), make_brief()))


def test_a_good_message_passes_every_check():
    body = ("Asha - I looked at Northfield Foods because of the distributor network size. "
            "Announced a route to market programme. We guarantee a minimum 3% sales uplift, "
            "contractually. Is distributor execution visibility on your list this year?")
    assert check(msg(body), make_brief()) == []


# -- generation end to end --------------------------------------------------
def test_generate_produces_a_clean_sendable_message_offline():
    score = score_account(make_account(), default_cpg_icp())
    m = generate(
        score, TemplateProvider(),
        sender_name="Raktim Chandra", sender_company="Salescode.ai",
        value_claim="We guarantee a minimum 3% sales uplift, contractually.",
    )
    assert m.subject and m.body
    assert m.contact == "Asha Menon"
    assert m.issues == [], f"template output should be clean, got {m.issues}"
    assert m.clean and m.word_count < 90


def test_generate_picks_the_most_senior_buyer():
    account = make_account()
    account.contacts = [
        Contact("Junior Person", "Sales Executive", "j@example.com"),
        Contact("Asha Menon", "Chief Sales Officer", "asha@example.com"),
    ]
    score = score_account(account, default_cpg_icp())
    m = generate(score, TemplateProvider(), sender_name="R", sender_company="S",
                 value_claim="x.")
    assert m.contact == "Asha Menon"


def test_generate_raises_when_there_is_nobody_to_write_to():
    account = make_account()
    account.contacts = []
    score = score_account(account, default_cpg_icp())
    with pytest.raises(ValueError, match="no contact"):
        generate(score, TemplateProvider(), sender_name="R", sender_company="S", value_claim="x.")


def test_every_cadence_step_generates_distinct_copy():
    score = score_account(make_account(), default_cpg_icp())
    bodies = {
        step: generate(score, TemplateProvider(), sender_name="R", sender_company="Salescode.ai",
                       value_claim="We guarantee a 3% uplift.", step=step).body
        for step in (1, 2, 3, 4)
    }
    assert len(set(bodies.values())) == 4, "each touch must say something new"


def test_message_serialises():
    d = msg("Asha - a thought. Worth a chat?").as_dict()
    for key in ("account", "contact", "subject", "body", "words", "issues", "clean"):
        assert key in d
