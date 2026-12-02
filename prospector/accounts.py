"""Target accounts and the people inside them.

Deliberately plain: an account is a dict-backed record loaded from CSV, because
that is what an SDR actually receives — an export from Apollo, ZoomInfo, a
conference attendee list, or a spreadsheet a manager put together. The job is
to make that usable, not to insist it arrives clean.

Everything here is load-and-normalise. No scraping, no third-party calls: data
comes from a file the operator supplies, so the tool is testable offline and
makes no claim about where a prospect's details came from.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from typing import Any, Iterable


def _to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(str(value).replace(",", "").strip())
    except ValueError:
        return None


def _to_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    s = str(value).strip().lower()
    if s in ("true", "yes", "y", "1"):
        return True
    if s in ("false", "no", "n", "0"):
        return False
    return None  # unknown, not false -- the distinction matters for scoring


@dataclass
class Contact:
    """A person at an account. Seniority drives who gets approached first."""

    name: str
    title: str
    email: str = ""
    linkedin: str = ""

    # Titles that own the problem this product solves, best first. A rep
    # emailing the CIO about distributor execution is emailing the wrong person.
    PRIORITY_TITLES = (
        "chief sales officer",
        "chief commercial officer",
        "sales transformation",
        "head of sales",
        "national sales",
        "route to market",
        "rtm",
        "general trade",
        "trade marketing",
        "sales operations",
        "chief digital",
        "digital transformation",
    )

    @property
    def seniority_rank(self) -> int:
        """Lower is better. 99 means 'not an obvious buyer'."""
        t = self.title.lower()
        for i, pattern in enumerate(self.PRIORITY_TITLES):
            if pattern in t:
                return i
        return 99

    @property
    def is_buyer(self) -> bool:
        return self.seniority_rank < 99


@dataclass
class Account:
    name: str
    fields: dict[str, Any] = field(default_factory=dict)
    contacts: list[Contact] = field(default_factory=list)

    def get(self, key: str, default: Any = None) -> Any:
        return self.fields.get(key, default)

    @property
    def best_contact(self) -> Contact | None:
        if not self.contacts:
            return None
        return sorted(self.contacts, key=lambda c: (c.seniority_rank, c.name))[0]

    @property
    def has_buyer_contact(self) -> bool:
        return any(c.is_buyer for c in self.contacts)

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            **self.fields,
            "contacts": [
                {"name": c.name, "title": c.title, "email": c.email, "linkedin": c.linkedin}
                for c in self.contacts
            ],
        }


# Columns parsed into typed values; everything else is carried through as text
# so an unexpected column from a new data source is never dropped.
NUMERIC_FIELDS = ("distributor_count", "outlet_reach", "markets", "revenue_usd_mn")
BOOLEAN_FIELDS = ("existing_sfa",)


def normalise_row(row: dict[str, Any]) -> Account:
    name = str(row.get("account") or row.get("name") or "").strip()
    if not name:
        raise ValueError("every row needs an account name")

    fields: dict[str, Any] = {}
    for key, raw in row.items():
        if key in (None, "account", "name"):
            continue
        k = key.strip()
        if k in NUMERIC_FIELDS:
            fields[k] = _to_float(raw)
        elif k in BOOLEAN_FIELDS:
            fields[k] = _to_bool(raw)
        else:
            fields[k] = (raw or "").strip() if isinstance(raw, str) else raw

    contacts: list[Contact] = []
    if row.get("contact_name"):
        contacts.append(
            Contact(
                name=str(row.get("contact_name", "")).strip(),
                title=str(row.get("contact_title", "")).strip(),
                email=str(row.get("contact_email", "")).strip(),
                linkedin=str(row.get("contact_linkedin", "")).strip(),
            )
        )
    return Account(name=name, fields=fields, contacts=contacts)


def load_csv(path: str) -> list[Account]:
    """Loads a CSV, merging repeated account rows into one account with many contacts.

    Exports routinely carry one row per contact, so the same company appears
    five times. Treating those as five accounts inflates the pipeline and gets
    the same company emailed five times, which is how a domain gets burned.
    """
    merged: dict[str, Account] = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if not any((v or "").strip() for v in row.values() if isinstance(v, str)):
                continue  # blank line
            account = normalise_row(row)
            key = account.name.strip().lower()
            if key in merged:
                existing = merged[key]
                existing.contacts.extend(account.contacts)
                # Fill gaps from the later row rather than overwriting good data.
                for k, v in account.fields.items():
                    if existing.fields.get(k) in (None, "") and v not in (None, ""):
                        existing.fields[k] = v
            else:
                merged[key] = account
    return list(merged.values())


def dedupe(accounts: Iterable[Account]) -> list[Account]:
    """Collapses accounts whose names normalise to the same thing.

    'Perfetti Van Melle', 'Perfetti Van Melle Ltd.' and 'perfetti van melle'
    are one company. Suffix stripping is crude but catches the common case,
    and over-merging is less damaging here than double-emailing.
    """
    suffixes = (" ltd", " ltd.", " limited", " pvt", " pvt.", " private",
                " inc", " inc.", " plc", " llc", " gmbh", " sa", " nv", " bv")

    def key(name: str) -> str:
        n = " ".join(name.lower().split())
        changed = True
        while changed:
            changed = False
            for s in suffixes:
                if n.endswith(s):
                    n = n[: -len(s)].strip(" ,.")
                    changed = True
        return n

    out: dict[str, Account] = {}
    for a in accounts:
        k = key(a.name)
        if k in out:
            out[k].contacts.extend(a.contacts)
            for f, v in a.fields.items():
                if out[k].fields.get(f) in (None, "") and v not in (None, ""):
                    out[k].fields[f] = v
        else:
            out[k] = a
    return list(out.values())


def write_json(accounts: Iterable[Account], path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump([a.as_dict() for a in accounts], fh, indent=2)
