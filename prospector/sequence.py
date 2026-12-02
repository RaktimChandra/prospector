"""Cadence state machine.

A sequence is not a list of emails on a timer. It is a state machine whose most
important job is *stopping*. The failures that matter in outbound are all
failures to stop:

  * a reply arrives and step 3 goes out anyway, so the prospect is answered by
    a robot after answering a human
  * a meeting is booked and the "should I close your file" email follows
  * someone asks to be removed and the cadence keeps running, which is both
    rude and, for marketing email, a legal problem

So every advance goes through `can_advance`, and terminal states are terminal.
`record_event` is the only way state changes, which makes the whole thing
replayable from an event log and testable without any clock.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum


class State(str, Enum):
    PENDING = "pending"        # approved, nothing sent yet
    IN_SEQUENCE = "in_sequence"
    REPLIED = "replied"        # terminal: a human takes over
    MEETING_BOOKED = "meeting_booked"  # terminal: the goal
    BOUNCED = "bounced"        # terminal: bad address
    OPTED_OUT = "opted_out"    # terminal: never contact again
    EXHAUSTED = "exhausted"    # terminal: all steps sent, no response

    @property
    def is_terminal(self) -> bool:
        return self in {
            State.REPLIED,
            State.MEETING_BOOKED,
            State.BOUNCED,
            State.OPTED_OUT,
            State.EXHAUSTED,
        }


class Event(str, Enum):
    SENT = "sent"
    OPENED = "opened"          # recorded, but never used to decide anything
    REPLIED = "replied"
    MEETING_BOOKED = "meeting_booked"
    BOUNCED = "bounced"
    OPTED_OUT = "opted_out"


@dataclass(frozen=True)
class Step:
    """One touch. `wait_days` is the gap *after* the previous step."""

    number: int
    channel: str               # email | linkedin | call
    wait_days: int
    intent: str                # what this touch is for, in one line

    def __post_init__(self) -> None:
        if self.wait_days < 0:
            raise ValueError("wait_days cannot be negative")


# A four-touch, three-channel cadence over two weeks. The shape matters more
# than the exact numbers: enough spacing to not feel automated, few enough
# touches to stop before it becomes harassment.
DEFAULT_CADENCE: tuple[Step, ...] = (
    Step(1, "email", 0, "Earn one reply. Reference why them, specifically."),
    Step(2, "linkedin", 2, "Connect without pitching. Name recognition for step 3."),
    Step(3, "email", 3, "Add one new piece of value. Offer a specific next step."),
    Step(4, "call", 4, "Live attempt, referencing the emails rather than restarting."),
)

BREAKUP_STEP = Step(5, "email", 5, "Close the loop. Make a 'not now' easy to say.")


@dataclass
class Enrollment:
    """One account's journey through the cadence."""

    account: str
    contact: str
    contact_email: str
    cadence: tuple[Step, ...] = DEFAULT_CADENCE
    state: State = State.PENDING
    current_step: int = 0                     # 0 = nothing sent yet
    history: list[tuple[str, str, str]] = field(default_factory=list)  # (iso, event, detail)
    started_at: datetime | None = None
    last_sent_at: datetime | None = None

    # -- querying ---------------------------------------------------------
    @property
    def steps_remaining(self) -> int:
        return max(0, len(self.cadence) - self.current_step)

    @property
    def next_step(self) -> Step | None:
        if self.state.is_terminal or self.current_step >= len(self.cadence):
            return None
        return self.cadence[self.current_step]

    def due_at(self) -> datetime | None:
        """When the next step becomes due. None if there is no next step."""
        step = self.next_step
        if step is None:
            return None
        if self.last_sent_at is None:
            return self.started_at or datetime.now(timezone.utc)
        return self.last_sent_at + timedelta(days=step.wait_days)

    def is_due(self, now: datetime | None = None) -> bool:
        """Whether the next step should go out. The clock is injectable so the
        tests do not have to wait three days to check a three-day gap."""
        if self.state.is_terminal:
            return False
        due = self.due_at()
        if due is None:
            return False
        return (now or datetime.now(timezone.utc)) >= due

    def can_advance(self, now: datetime | None = None) -> tuple[bool, str]:
        """Returns (allowed, reason). The reason is for the audit trail -- an
        operator asking 'why did nothing send to this account' gets an answer."""
        if self.state.is_terminal:
            return False, f"sequence ended: {self.state.value}"
        if self.next_step is None:
            return False, "no steps remaining"
        if not self.is_due(now):
            due = self.due_at()
            return False, f"not due until {due.isoformat() if due else 'unknown'}"
        if not self.contact_email and (self.next_step.channel == "email"):
            return False, "no email address on file"
        return True, "due"

    # -- state changes ----------------------------------------------------
    def record_event(self, event: Event, at: datetime | None = None, detail: str = "") -> State:
        """The single entry point for changing state.

        A response event is honoured whatever the current step, including one
        that arrives in the same tick as a send -- that race is exactly how
        prospects get emailed after replying.
        """
        ts = at or datetime.now(timezone.utc)
        self.history.append((ts.isoformat(), event.value, detail))

        if event is Event.SENT:
            if self.state.is_terminal:
                # Defensive: a send recorded against an ended sequence is a bug
                # upstream, and silently accepting it would hide the bug.
                raise ValueError(f"cannot send: sequence already {self.state.value}")
            if self.state is State.PENDING:
                self.state = State.IN_SEQUENCE
                self.started_at = self.started_at or ts
            self.current_step += 1
            self.last_sent_at = ts
            if self.current_step >= len(self.cadence):
                self.state = State.EXHAUSTED
        elif event is Event.REPLIED:
            self.state = State.REPLIED
        elif event is Event.MEETING_BOOKED:
            self.state = State.MEETING_BOOKED
        elif event is Event.BOUNCED:
            self.state = State.BOUNCED
        elif event is Event.OPTED_OUT:
            self.state = State.OPTED_OUT
        # OPENED is recorded and deliberately changes nothing: open tracking is
        # unreliable enough post-MPP that branching on it adds noise, not signal.

        return self.state

    def as_dict(self) -> dict:
        due = self.due_at()
        return {
            "account": self.account,
            "contact": self.contact,
            "contact_email": self.contact_email,
            "state": self.state.value,
            "current_step": self.current_step,
            "steps_remaining": self.steps_remaining,
            "next_channel": self.next_step.channel if self.next_step else None,
            "due_at": due.isoformat() if due else None,
            "history": [
                {"at": a, "event": e, "detail": d} for a, e, d in self.history
            ],
        }


def build_cadence(include_breakup: bool = True) -> tuple[Step, ...]:
    return DEFAULT_CADENCE + ((BREAKUP_STEP,) if include_breakup else ())


def due_today(enrollments: list[Enrollment], now: datetime | None = None) -> list[Enrollment]:
    """The day's work list, highest-priority first.

    Ordered by how overdue each one is, so a cadence that slipped gets caught up
    before a fresh one starts -- a half-finished sequence is worth more than a
    newly started one.
    """
    ts = now or datetime.now(timezone.utc)
    due = [e for e in enrollments if e.is_due(ts)]
    due.sort(key=lambda e: (e.due_at() or ts, e.account))
    return due


def summarise(enrollments: list[Enrollment]) -> dict:
    counts: dict[str, int] = {}
    for e in enrollments:
        counts[e.state.value] = counts.get(e.state.value, 0) + 1
    active = [e for e in enrollments if not e.state.is_terminal]
    responded = sum(
        1 for e in enrollments if e.state in (State.REPLIED, State.MEETING_BOOKED)
    )
    started = sum(1 for e in enrollments if e.started_at is not None)
    return {
        "total": len(enrollments),
        "active": len(active),
        "by_state": counts,
        "responded": responded,
        # Only meaningful once sequences have actually started; reporting a rate
        # over un-started enrollments would flatter the number.
        "response_rate": round(responded / started, 4) if started else None,
    }
