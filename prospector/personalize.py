"""Turning a score into a message, and checking the message before anyone sees it.

The generation step is the easy half. The half that decides whether this is
usable is `check()`: a set of mechanical guards that catch the specific ways
LLM-written outreach goes wrong.

The most important of these is `unsupported_claims`. A model given an account
record will happily produce "I saw your recent expansion into Vietnam" when no
such fact was supplied. One invented detail in a cold email to a CSO ends the
conversation and damages the sender's company, so numbers and proper nouns in
the output are checked back against the evidence that went in.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .accounts import Account, Contact
from .llm import Brief, Provider, parse_completion
from .scoring import Score

# Phrases that mark outreach as mass-produced. Not exhaustive, and deliberately
# conservative: each one is a phrase a reader has seen a hundred times.
BANNED_PHRASES = (
    "i hope this email finds you well",
    "i hope this finds you well",
    "reaching out",
    "touch base",
    "circle back",
    "synergy",
    "synergies",
    "game-changer",
    "game changer",
    "revolutionary",
    "cutting-edge",
    "best-in-class",
    "world-class",
    "leverage our",
    "quick question",
    "picking your brain",
    "as per my last",
    "kindly do the needful",
)


@dataclass
class Message:
    account: str
    contact: str
    contact_email: str
    step: int
    subject: str
    body: str
    provider: str
    signals: list[str] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)

    @property
    def word_count(self) -> int:
        return len(self.body.split())

    @property
    def clean(self) -> bool:
        return not self.issues

    def as_dict(self) -> dict:
        return {
            "account": self.account,
            "contact": self.contact,
            "contact_email": self.contact_email,
            "step": self.step,
            "subject": self.subject,
            "body": self.body,
            "words": self.word_count,
            "provider": self.provider,
            "signals": self.signals,
            "issues": self.issues,
            "clean": self.clean,
        }


def _evidence_for(account: Account) -> list[str]:
    """The facts a message is allowed to reference. Only free-text fields the
    operator supplied -- never the derived score, which is our opinion."""
    out: list[str] = []
    for key in ("notes", "trigger", "news", "source"):
        v = account.get(key)
        if isinstance(v, str) and v.strip():
            out.append(v.strip())
    return out


def ordered_signals(score: Score, limit: int = 4) -> list[str]:
    """Matched criteria, most informative first.

    Two orderings are applied. Qualifying criteria sort ahead of disqualifying
    ones, because "they are a CPG company" is table stakes and opening an email
    with it says nothing; and within each group, heavier weights come first.

    This matters beyond tidiness: whatever lands first in the brief is what the
    model leads the email with, so declaration order would put the weakest
    signal in the first sentence.
    """
    hits = [r for r in score.results if r.evaluated and r.matched]
    hits.sort(key=lambda r: (r.criterion.disqualifying, -r.criterion.weight))
    return [r.reason for r in hits[:limit]]


def build_brief(
    score: Score,
    contact: Contact,
    *,
    sender_name: str,
    sender_company: str,
    value_claim: str,
    step: int = 1,
    max_words: int = 90,
) -> Brief:
    signal_reasons = ordered_signals(score)
    return Brief(
        account_name=score.account.name,
        contact_name=contact.name,
        contact_title=contact.title,
        signals=signal_reasons,
        evidence=_evidence_for(score.account),
        sender_name=sender_name,
        sender_company=sender_company,
        value_claim=value_claim,
        step=step,
        max_words=max_words,
    )


def unsupported_claims(body: str, brief: Brief) -> list[str]:
    """Finds specifics in the output that were not in the input.

    Checks two classes of hallucination that matter most in outreach:
      * numbers the model produced that appear nowhere in the brief
      * capitalised multi-word phrases (place names, product names, people)
        that were never supplied

    It is intentionally allowed to over-flag. A false positive costs a human
    five seconds in review; a false negative costs a relationship.
    """
    allowed_text = " ".join(
        [brief.account_name, brief.contact_name, brief.contact_title, brief.value_claim]
        + brief.signals
        + brief.evidence
    ).lower()

    problems: list[str] = []

    for num in re.findall(r"\b\d[\d,]*\.?\d*%?\b", body):
        if num.lower() not in allowed_text:
            problems.append(f"number not in evidence: {num}")

    # Proper nouns, skipping sentence-initial words and anything already allowed.
    sentences = re.split(r"(?<=[.!?])\s+", body)
    for sentence in sentences:
        words = sentence.split()
        for i, w in enumerate(words):
            token = w.strip(".,!?;:()\"'")
            if i == 0 or len(token) < 3:
                continue
            if token[0].isupper() and token.lower() not in allowed_text:
                if token.isupper():  # acronyms like RTM, SFA, AI
                    continue
                problems.append(f"unverified proper noun: {token}")

    return sorted(set(problems))


def check(message: Message, brief: Brief) -> list[str]:
    """Every mechanical reason not to send this. Empty list means it is sendable."""
    issues: list[str] = []
    body_l = message.body.lower()

    for phrase in BANNED_PHRASES:
        if phrase in body_l:
            issues.append(f"cliche: '{phrase}'")

    if message.word_count > brief.max_words:
        issues.append(f"too long: {message.word_count} words (limit {brief.max_words})")
    if message.word_count < 15:
        issues.append(f"too short to say anything: {message.word_count} words")

    if len(message.subject.split()) > 8:
        issues.append(f"subject too long: {len(message.subject.split())} words")
    if message.subject.endswith((".", "!")):
        issues.append("subject ends with punctuation")

    q = message.body.count("?")
    if q == 0:
        issues.append("no question: nothing to reply to")
    elif q > 2:
        issues.append(f"{q} questions: pick one")

    if "!" in message.body:
        issues.append("exclamation mark")

    first_name = brief.contact_name.split()[0] if brief.contact_name else ""
    if first_name and first_name.lower() not in body_l:
        issues.append("does not address the recipient by name")

    # Unreplaced merge fields are the classic embarrassment.
    if re.search(r"\{\{?\s*\w+\s*\}?\}|\[\s*\w+\s*\]|<\s*\w+\s*>", message.body):
        issues.append("unfilled placeholder left in body")

    issues.extend(unsupported_claims(message.body, brief))
    return issues


def generate(
    score: Score,
    provider: Provider,
    *,
    sender_name: str,
    sender_company: str,
    value_claim: str,
    step: int = 1,
    max_words: int = 90,
    contact: Contact | None = None,
) -> Message:
    """Generates one message and attaches every issue found with it.

    Note what this does not do: it never discards a flagged message silently.
    The issues ride along to the review queue, because a human deciding 'that
    proper noun is fine, it is their own brand' is a better filter than a regex
    deciding for them.
    """
    target = contact or score.account.best_contact
    if target is None:
        raise ValueError(f"{score.account.name} has no contact to write to")

    brief = build_brief(
        score,
        target,
        sender_name=sender_name,
        sender_company=sender_company,
        value_claim=value_claim,
        step=step,
        max_words=max_words,
    )
    raw = provider.complete(brief.to_prompt())
    subject, body = parse_completion(raw)

    message = Message(
        account=score.account.name,
        contact=target.name,
        contact_email=target.email,
        step=step,
        subject=subject,
        body=body,
        provider=provider.name,
        signals=score.top_signals,
    )
    message.issues = check(message, brief)
    return message
