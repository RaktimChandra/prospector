"""Cadence: every test here is about stopping at the right moment.

The failures that damage a sender's reputation are all failures to stop, so
these are the tests that decide whether the thing is safe to point at real
people.
"""

from datetime import datetime, timedelta, timezone

import pytest

from prospector.sequence import (
    BREAKUP_STEP,
    DEFAULT_CADENCE,
    Enrollment,
    Event,
    State,
    Step,
    build_cadence,
    due_today,
    summarise,
)

T0 = datetime(2026, 12, 3, 9, 0, tzinfo=timezone.utc)


def enroll(**kw) -> Enrollment:
    base = dict(account="Test Co", contact="A Person", contact_email="a@example.com")
    base.update(kw)
    return Enrollment(**base)


# -- shape ------------------------------------------------------------------
def test_step_rejects_negative_wait():
    with pytest.raises(ValueError):
        Step(1, "email", -1, "nonsense")


def test_default_cadence_is_multichannel_and_spaced():
    assert len(DEFAULT_CADENCE) == 4
    assert {s.channel for s in DEFAULT_CADENCE} == {"email", "linkedin", "call"}
    assert DEFAULT_CADENCE[0].wait_days == 0, "first touch goes out immediately"
    assert all(s.wait_days >= 2 for s in DEFAULT_CADENCE[1:]), "no same-day double touch"
    assert all(s.intent for s in DEFAULT_CADENCE), "every touch needs a stated purpose"


def test_build_cadence_can_append_a_breakup():
    assert len(build_cadence(include_breakup=True)) == 5
    assert build_cadence(include_breakup=True)[-1] == BREAKUP_STEP
    assert len(build_cadence(include_breakup=False)) == 4


def test_terminal_states_are_marked_terminal():
    assert State.REPLIED.is_terminal
    assert State.MEETING_BOOKED.is_terminal
    assert State.BOUNCED.is_terminal
    assert State.OPTED_OUT.is_terminal
    assert State.EXHAUSTED.is_terminal
    assert not State.PENDING.is_terminal
    assert not State.IN_SEQUENCE.is_terminal


# -- the stop conditions ----------------------------------------------------
def test_a_reply_stops_the_sequence():
    e = enroll()
    e.record_event(Event.SENT, T0)
    assert e.state is State.IN_SEQUENCE
    e.record_event(Event.REPLIED, T0 + timedelta(hours=2))
    assert e.state is State.REPLIED
    allowed, reason = e.can_advance(T0 + timedelta(days=30))
    assert not allowed and "replied" in reason


def test_a_booked_meeting_stops_the_sequence():
    e = enroll()
    e.record_event(Event.SENT, T0)
    e.record_event(Event.MEETING_BOOKED, T0 + timedelta(days=1))
    assert e.state is State.MEETING_BOOKED
    assert e.next_step is None
    assert not e.can_advance(T0 + timedelta(days=99))[0]


def test_an_opt_out_stops_the_sequence_permanently():
    e = enroll()
    e.record_event(Event.SENT, T0)
    e.record_event(Event.OPTED_OUT, T0 + timedelta(minutes=5))
    assert e.state is State.OPTED_OUT
    assert not e.can_advance(T0 + timedelta(days=365))[0]


def test_a_bounce_stops_the_sequence():
    e = enroll()
    e.record_event(Event.SENT, T0)
    e.record_event(Event.BOUNCED, T0 + timedelta(minutes=1))
    assert e.state is State.BOUNCED
    assert not e.can_advance(T0 + timedelta(days=10))[0]


def test_sending_after_a_terminal_state_raises_rather_than_silently_proceeding():
    """If upstream tries to send to someone who replied, that is a bug and it
    should be loud. Swallowing it is how prospects get emailed after replying."""
    e = enroll()
    e.record_event(Event.SENT, T0)
    e.record_event(Event.REPLIED, T0 + timedelta(hours=1))
    with pytest.raises(ValueError):
        e.record_event(Event.SENT, T0 + timedelta(days=3))


def test_a_reply_in_the_same_tick_as_a_send_still_wins():
    """The race that matters: a reply landing the moment a step goes out."""
    e = enroll()
    e.record_event(Event.SENT, T0)
    e.record_event(Event.REPLIED, T0)
    assert e.state is State.REPLIED
    assert not e.can_advance(T0)[0]


def test_an_open_changes_nothing():
    """Open tracking is unreliable post-MPP; branching on it adds noise."""
    e = enroll()
    e.record_event(Event.SENT, T0)
    before = (e.state, e.current_step)
    e.record_event(Event.OPENED, T0 + timedelta(hours=1))
    assert (e.state, e.current_step) == before
    assert any(ev == "opened" for _, ev, _ in e.history), "but it is still recorded"


# -- timing -----------------------------------------------------------------
def test_first_step_is_due_immediately():
    e = enroll(started_at=T0)
    assert e.is_due(T0)
    assert e.can_advance(T0)[0]


def test_next_step_waits_the_configured_gap():
    e = enroll(started_at=T0)
    e.record_event(Event.SENT, T0)                 # step 1 sent
    gap = DEFAULT_CADENCE[1].wait_days
    assert not e.is_due(T0 + timedelta(days=gap - 1))
    assert e.is_due(T0 + timedelta(days=gap))


def test_can_advance_explains_why_it_will_not():
    e = enroll(started_at=T0)
    e.record_event(Event.SENT, T0)
    allowed, reason = e.can_advance(T0 + timedelta(hours=1))
    assert not allowed and "not due until" in reason


def test_an_email_step_without_an_address_is_blocked():
    e = enroll(contact_email="", started_at=T0)
    allowed, reason = e.can_advance(T0)
    assert not allowed and "no email address" in reason


def test_sequence_exhausts_after_the_last_step():
    e = enroll(started_at=T0)
    now = T0
    for step in DEFAULT_CADENCE:
        now = now + timedelta(days=step.wait_days)
        assert e.can_advance(now)[0], f"step {step.number} should be due at {now}"
        e.record_event(Event.SENT, now)
    assert e.state is State.EXHAUSTED
    assert e.steps_remaining == 0
    assert e.next_step is None
    assert not e.can_advance(now + timedelta(days=30))[0]


def test_steps_remaining_counts_down():
    e = enroll(started_at=T0)
    assert e.steps_remaining == 4
    e.record_event(Event.SENT, T0)
    assert e.steps_remaining == 3


# -- the work list ----------------------------------------------------------
def test_due_today_returns_only_due_and_non_terminal():
    due_now = enroll(account="Due", started_at=T0)
    replied = enroll(account="Replied", started_at=T0)
    replied.record_event(Event.SENT, T0)
    replied.record_event(Event.REPLIED, T0)
    not_yet = enroll(account="Waiting", started_at=T0)
    not_yet.record_event(Event.SENT, T0)

    out = due_today([due_now, replied, not_yet], T0 + timedelta(hours=1))
    assert [e.account for e in out] == ["Due"]


def test_due_today_puts_the_most_overdue_first():
    """A slipped sequence is worth more than a fresh one -- catch it up first."""
    old = enroll(account="Overdue", started_at=T0 - timedelta(days=10))
    new = enroll(account="Fresh", started_at=T0)
    out = due_today([new, old], T0 + timedelta(hours=1))
    assert [e.account for e in out] == ["Overdue", "Fresh"]


def test_summarise_reports_response_rate_over_started_only():
    """Reporting a rate over un-started enrollments would flatter the number."""
    started = enroll(account="A")
    started.record_event(Event.SENT, T0)
    started.record_event(Event.REPLIED, T0)
    never_started = enroll(account="B")

    out = summarise([started, never_started])
    assert out["total"] == 2
    assert out["responded"] == 1
    assert out["response_rate"] == pytest.approx(1.0), "1 of 1 started, not 1 of 2"


def test_summarise_response_rate_is_none_before_anything_sends():
    assert summarise([enroll(), enroll()])["response_rate"] is None


def test_history_is_a_replayable_log():
    e = enroll()
    e.record_event(Event.SENT, T0, detail="step 1")
    e.record_event(Event.OPENED, T0 + timedelta(hours=1))
    e.record_event(Event.REPLIED, T0 + timedelta(hours=3), detail="asked for pricing")
    events = [ev for _, ev, _ in e.history]
    assert events == ["sent", "opened", "replied"]
    assert e.history[-1][2] == "asked for pricing"
    assert e.as_dict()["state"] == "replied"
