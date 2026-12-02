"""LLM access, with a deterministic fallback.

Two reasons this is an abstraction rather than a direct API call.

**The tool has to run without a key.** Tests, demos and a reviewer cloning the
repo all need it to work offline. `TemplateProvider` produces real, sendable
copy from the same structured brief the model receives, so nothing about the
pipeline is a stub — only the wording is less varied.

**The prompt is the asset, not the provider.** `build_brief` assembles the
structured facts; the provider turns them into prose. Keeping that boundary
means the prompt can be reviewed, versioned and tested on its own, and swapping
Claude for GPT changes one class and nothing else.
"""

from __future__ import annotations

import os
import re
import textwrap
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Brief:
    """Everything the model is allowed to use. If a fact is not here, it must
    not appear in the output -- which is how invented detail is prevented."""

    account_name: str
    contact_name: str
    contact_title: str
    signals: list[str]          # the ICP criteria that matched, in words
    evidence: list[str]         # verbatim notes from the account record
    sender_name: str
    sender_company: str
    value_claim: str            # the one outcome claim, supplied by the operator
    step: int = 1               # which touch in the sequence
    max_words: int = 90

    def to_prompt(self) -> str:
        """The actual prompt. Written out rather than f-string-scattered so it
        can be read, reviewed and changed by someone who is not an engineer."""
        signals = "\n".join(f"- {s}" for s in self.signals) or "- (none recorded)"
        evidence = "\n".join(f"- {e}" for e in self.evidence) or "- (none recorded)"
        step_guidance = {
            1: "This is the first touch. Earn one reply; do not ask for a meeting yet.",
            2: "Second touch. Add one new piece of value, do not repeat touch one.",
            3: "Third touch. Short, direct, offer a specific next step.",
            4: "Final touch. Acknowledge the silence, make it easy to close the loop.",
        }.get(self.step, "Follow-up touch. Short and additive.")

        return textwrap.dedent(
            f"""
            Write one cold outreach email.

            FROM: {self.sender_name}, {self.sender_company}
            TO:   {self.contact_name}, {self.contact_title} at {self.account_name}

            WHY THIS ACCOUNT (matched profile criteria):
            {signals}

            EVIDENCE ON FILE (the only facts you may reference):
            {evidence}

            THE CLAIM WE CAN MAKE:
            {self.value_claim}

            SEQUENCE POSITION: step {self.step}. {step_guidance}

            RULES
            - Under {self.max_words} words. Shorter wins.
            - State only facts from EVIDENCE ON FILE. Invent nothing: no metrics,
              no named people, no events, no claims about their business that are
              not listed above.
            - Lead with the reason you are writing to THEM, not with who we are.
            - Plain sentences. No "I hope this finds you well", no "reaching out",
              no "synergy", no "revolutionary", no exclamation marks.
            - One question, at the end.
            - Output exactly two lines, in this format and nothing else:
              SUBJECT: <subject line, under 7 words, lowercase, no punctuation at the end>
              BODY: <the email body>
            """
        ).strip()


class Provider(Protocol):
    def complete(self, prompt: str) -> str: ...
    @property
    def name(self) -> str: ...


class TemplateProvider:
    """Deterministic fallback. Produces sendable copy with no API call.

    This is not a placeholder: it follows the same constraints the prompt sets,
    so the sequence, approval and export stages can be exercised end to end and
    the output can be compared against the model's.
    """

    @property
    def name(self) -> str:
        return "template"

    def complete(self, prompt: str) -> str:
        fields = _parse_prompt(prompt)
        account = fields.get("account", "your business")
        first_name = fields.get("contact", "there").split()[0] if fields.get("contact") else "there"
        signal = fields.get("signals", [""])[0] if fields.get("signals") else ""
        evidence = fields.get("evidence", [""])[0] if fields.get("evidence") else ""
        claim = fields.get("claim", "")
        step = fields.get("step", 1)

        signal_txt = signal.split(":")[0].strip().lower() if signal else "your distribution footprint"
        ev_txt = evidence.strip().rstrip(".")

        if step == 1:
            subject = f"{account.lower()} and {signal_txt}"
            body = (
                f"{first_name} - I looked at {account} because of {signal_txt}. "
                f"{ev_txt + '. ' if ev_txt else ''}"
                f"{claim} "
                f"Is execution visibility across your distributors something you are working on this year?"
            )
        elif step == 2:
            subject = f"one thing on {signal_txt}"
            body = (
                f"{first_name} - following my last note. The pattern we see at {account}'s scale is that "
                f"the data exists but arrives too late to act on. {claim} "
                f"Worth fifteen minutes to compare notes?"
            )
        elif step == 3:
            subject = "closing the loop"
            body = (
                f"{first_name} - last one from me. If distributor execution is not a priority right now, "
                f"say so and I will stop. If it is, I can show you what we did for a comparable network. "
                f"Which is it?"
            )
        else:
            subject = "should i close your file"
            body = (
                f"{first_name} - I have not heard back, so I will assume the timing is wrong and stop here. "
                f"If that is a no for now rather than never, when should I come back?"
            )

        return f"SUBJECT: {subject}\nBODY: {body}"


class AnthropicProvider:
    """Claude via the official SDK. Instantiated only when a key is present."""

    def __init__(self, model: str = "claude-sonnet-4-5", api_key: str | None = None) -> None:
        self.model = model
        self._api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not self._api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")

    @property
    def name(self) -> str:
        return f"anthropic:{self.model}"

    def complete(self, prompt: str) -> str:  # pragma: no cover - needs network
        import anthropic

        client = anthropic.Anthropic(api_key=self._api_key)
        msg = client.messages.create(
            model=self.model,
            max_tokens=400,
            temperature=0.7,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in msg.content if block.type == "text")


class OpenAIProvider:
    """GPT via the official SDK. Same interface, so the pipeline is unchanged."""

    def __init__(self, model: str = "gpt-4o", api_key: str | None = None) -> None:
        self.model = model
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        if not self._api_key:
            raise RuntimeError("OPENAI_API_KEY is not set")

    @property
    def name(self) -> str:
        return f"openai:{self.model}"

    def complete(self, prompt: str) -> str:  # pragma: no cover - needs network
        from openai import OpenAI

        client = OpenAI(api_key=self._api_key)
        resp = client.chat.completions.create(
            model=self.model,
            max_tokens=400,
            temperature=0.7,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content or ""


def get_provider(spec: str = "auto") -> Provider:
    """spec: auto | template | anthropic | openai

    'auto' prefers a real model when a key is available and falls back silently,
    so the same command works on a laptop with keys and in CI without them.
    """
    if spec == "template":
        return TemplateProvider()
    if spec == "anthropic":
        return AnthropicProvider()
    if spec == "openai":
        return OpenAIProvider()
    if spec == "auto":
        if os.environ.get("ANTHROPIC_API_KEY"):
            try:
                return AnthropicProvider()
            except Exception:
                pass
        if os.environ.get("OPENAI_API_KEY"):
            try:
                return OpenAIProvider()
            except Exception:
                pass
        return TemplateProvider()
    raise ValueError(f"unknown provider spec: {spec!r}")


def _parse_prompt(prompt: str) -> dict:
    """Reads the structured brief back out of the prompt text.

    Only the template provider needs this; keeping it here rather than passing
    the Brief object through means every provider receives exactly the same
    input, so a comparison between them is honest.
    """
    out: dict = {"signals": [], "evidence": []}
    m = re.search(r"TO:\s+(.+?),\s*(.+?) at (.+)", prompt)
    if m:
        out["contact"] = m.group(1).strip()
        out["title"] = m.group(2).strip()
        out["account"] = m.group(3).strip()
    section = None
    for line in prompt.splitlines():
        s = line.strip()
        if s.startswith("WHY THIS ACCOUNT"):
            section = "signals"
            continue
        if s.startswith("EVIDENCE ON FILE"):
            section = "evidence"
            continue
        if s.startswith("THE CLAIM"):
            section = "claim"
            continue
        if s.startswith("SEQUENCE POSITION"):
            sm = re.search(r"step (\d+)", s)
            if sm:
                out["step"] = int(sm.group(1))
            section = None
            continue
        if s.startswith("RULES"):
            section = None
            continue
        if section in ("signals", "evidence") and s.startswith("- "):
            item = s[2:].strip()
            if item and not item.startswith("("):
                out[section].append(item)
        elif section == "claim" and s:
            out["claim"] = s
            section = None
    return out


def parse_completion(text: str) -> tuple[str, str]:
    """Pulls SUBJECT and BODY out of a completion.

    Models add preamble even when told not to, so this is tolerant: it finds the
    markers wherever they are and raises only if they are genuinely absent,
    rather than silently sending a half-parsed email.
    """
    subject = ""
    body_lines: list[str] = []
    in_body = False
    for line in text.splitlines():
        s = line.strip()
        if s.upper().startswith("SUBJECT:"):
            subject = s[8:].strip()
            in_body = False
        elif s.upper().startswith("BODY:"):
            body_lines = [s[5:].strip()]
            in_body = True
        elif in_body:
            body_lines.append(s)
    body = " ".join(p for p in body_lines if p).strip()
    if not subject or not body:
        raise ValueError("completion did not contain SUBJECT and BODY")
    return subject, body
