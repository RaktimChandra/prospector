"""Human-in-the-loop approval.

Nothing generated here reaches a prospect without a person approving it. That
is a product decision, not a technical limitation: an SDR's name is on the
email, and a tool that sends on their behalf without their sign-off is
borrowing their reputation.

The queue exists to make approving fast rather than to make it optional.
Messages arrive sorted so the ones most likely to need an edit are seen first,
and each carries the issues the checker found, so review is reading three
flagged lines rather than re-reading ninety words.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum

from .personalize import Message


class Decision(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    EDITED = "edited"       # approved, but the human rewrote it
    REJECTED = "rejected"


@dataclass
class ReviewItem:
    message: Message
    decision: Decision = Decision.PENDING
    reviewer: str = ""
    note: str = ""
    decided_at: str | None = None
    original_body: str | None = None   # kept when edited, so edits are learnable

    @property
    def needs_attention(self) -> bool:
        return bool(self.message.issues)

    @property
    def is_sendable(self) -> bool:
        return self.decision in (Decision.APPROVED, Decision.EDITED)

    def approve(self, reviewer: str = "", note: str = "") -> None:
        self.decision = Decision.APPROVED
        self.reviewer = reviewer
        self.note = note
        self.decided_at = datetime.now(timezone.utc).isoformat()

    def edit(self, new_body: str, reviewer: str = "", note: str = "",
             new_subject: str | None = None) -> None:
        """Accepts a human rewrite and keeps the original.

        The pair of (what the model wrote, what the human sent) is the only
        honest signal about whether the prompt is any good, so it is worth
        storing even though nothing reads it yet.
        """
        if not new_body.strip():
            raise ValueError("an edit cannot be empty; reject it instead")
        self.original_body = self.message.body
        self.message.body = new_body.strip()
        if new_subject is not None:
            self.message.subject = new_subject.strip()
        # The edit may have fixed the problems, or introduced new ones, but the
        # human has now taken responsibility for the copy either way.
        self.message.issues = []
        self.decision = Decision.EDITED
        self.reviewer = reviewer
        self.note = note
        self.decided_at = datetime.now(timezone.utc).isoformat()

    def reject(self, reviewer: str = "", note: str = "") -> None:
        self.decision = Decision.REJECTED
        self.reviewer = reviewer
        self.note = note
        self.decided_at = datetime.now(timezone.utc).isoformat()

    def as_dict(self) -> dict:
        d = {
            "decision": self.decision.value,
            "reviewer": self.reviewer,
            "note": self.note,
            "decided_at": self.decided_at,
            **self.message.as_dict(),
        }
        if self.original_body is not None:
            d["original_body"] = self.original_body
        return d


@dataclass
class ReviewQueue:
    items: list[ReviewItem] = field(default_factory=list)

    @staticmethod
    def from_messages(messages: list[Message]) -> "ReviewQueue":
        """Flagged messages first, then by step, then by account.

        Reviewing the flagged ones first means the reviewer is warmed up on what
        the generator gets wrong before they start rubber-stamping clean ones.
        """
        items = [ReviewItem(m) for m in messages]
        items.sort(key=lambda i: (not i.needs_attention, i.message.step, i.message.account))
        return ReviewQueue(items)

    @property
    def pending(self) -> list[ReviewItem]:
        return [i for i in self.items if i.decision is Decision.PENDING]

    @property
    def flagged(self) -> list[ReviewItem]:
        return [i for i in self.items if i.needs_attention and i.decision is Decision.PENDING]

    @property
    def sendable(self) -> list[ReviewItem]:
        return [i for i in self.items if i.is_sendable]

    def approve_clean(self, reviewer: str = "", limit: int | None = None) -> int:
        """Bulk-approves only the messages with no issues.

        The limit exists so a careful operator can say 'approve twenty and let
        me see what happens' rather than approving two hundred at once.
        """
        approved = 0
        for item in self.pending:
            if item.needs_attention:
                continue
            if limit is not None and approved >= limit:
                break
            item.approve(reviewer=reviewer, note="bulk-approved: no issues found")
            approved += 1
        return approved

    def summary(self) -> dict:
        by_decision: dict[str, int] = {}
        for i in self.items:
            by_decision[i.decision.value] = by_decision.get(i.decision.value, 0) + 1
        issue_counts: dict[str, int] = {}
        for i in self.items:
            for issue in i.message.issues:
                kind = issue.split(":")[0]
                issue_counts[kind] = issue_counts.get(kind, 0) + 1
        return {
            "total": len(self.items),
            "by_decision": by_decision,
            "flagged": len([i for i in self.items if i.needs_attention]),
            "sendable": len(self.sendable),
            "issues_by_kind": dict(sorted(issue_counts.items(), key=lambda kv: -kv[1])),
        }

    def write_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(
                {"summary": self.summary(), "items": [i.as_dict() for i in self.items]},
                fh,
                indent=2,
            )
