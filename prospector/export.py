"""Export to the tools that actually send.

This deliberately does not send anything. Sending needs a warmed domain, SPF,
DKIM, DMARC and a suppression list, and a tool that hands you a one-click
blast without those is a tool that burns your domain. So the output is a file
for a system that already solves deliverability — a sequencer or a CRM.

Column names follow what Instantly, Smartlead and HubSpot expect on import, so
the file loads without remapping.
"""

from __future__ import annotations

import csv
from typing import Iterable

from .review import Decision, ReviewItem
from .scoring import Score

SEQUENCER_COLUMNS = [
    "email",
    "first_name",
    "last_name",
    "company_name",
    "title",
    "subject",
    "body",
    "step",
    "icp_tier",
    "signals",
]

CRM_COLUMNS = [
    "Company",
    "Contact Name",
    "Job Title",
    "Email",
    "Lifecycle Stage",
    "Lead Source",
    "ICP Score",
    "ICP Tier",
    "Matched Criteria",
    "Missing Data",
]


def _split_name(full: str) -> tuple[str, str]:
    parts = full.strip().split()
    if not parts:
        return "", ""
    if len(parts) == 1:
        return parts[0], ""
    return parts[0], " ".join(parts[1:])


def export_sequencer_csv(
    items: Iterable[ReviewItem],
    path: str,
    *,
    tiers: dict[str, int] | None = None,
) -> int:
    """Writes approved messages only. Returns the row count.

    The approval filter is the whole point: an export that quietly included
    rejected drafts would make the review step decorative.
    """
    tiers = tiers or {}
    rows = 0
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SEQUENCER_COLUMNS)
        writer.writeheader()
        for item in items:
            if not item.is_sendable:
                continue
            m = item.message
            if not m.contact_email:
                continue  # a row with no address is a row the sequencer rejects
            first, last = _split_name(m.contact)
            writer.writerow(
                {
                    "email": m.contact_email,
                    "first_name": first,
                    "last_name": last,
                    "company_name": m.account,
                    "title": "",
                    "subject": m.subject,
                    "body": m.body,
                    "step": m.step,
                    "icp_tier": tiers.get(m.account, ""),
                    "signals": "; ".join(m.signals),
                }
            )
            rows += 1
    return rows


def export_crm_csv(scores: Iterable[Score], path: str, *, lead_source: str = "Outbound") -> int:
    """Writes every scored account, including the ones we are not working.

    Exporting the rejects matters: next quarter, 'we looked at this account and
    it did not fit, here is why' is more useful than silence, and it stops two
    reps researching the same company twice.
    """
    rows = 0
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CRM_COLUMNS)
        writer.writeheader()
        for s in scores:
            contact = s.account.best_contact
            writer.writerow(
                {
                    "Company": s.account.name,
                    "Contact Name": contact.name if contact else "",
                    "Job Title": contact.title if contact else "",
                    "Email": contact.email if contact else "",
                    "Lifecycle Stage": "Lead" if s.tier <= 2 and not s.disqualified else "Other",
                    "Lead Source": lead_source,
                    "ICP Score": f"{s.value:.2f}",
                    "ICP Tier": s.tier if not s.disqualified else "DQ",
                    "Matched Criteria": "; ".join(s.matched_reasons),
                    "Missing Data": "; ".join(s.missing_data),
                }
            )
            rows += 1
    return rows


def export_markdown_digest(items: Iterable[ReviewItem], path: str) -> int:
    """A readable file for review away from a screen full of JSON."""
    items = list(items)
    written = 0
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("# Outreach review\n\n")
        flagged = [i for i in items if i.needs_attention]
        if flagged:
            fh.write(f"## Needs attention ({len(flagged)})\n\n")
            for item in flagged:
                _write_item(fh, item)
                written += 1
        clean = [i for i in items if not i.needs_attention]
        if clean:
            fh.write(f"## Clean ({len(clean)})\n\n")
            for item in clean:
                _write_item(fh, item)
                written += 1
    return written


def _write_item(fh, item: ReviewItem) -> None:
    m = item.message
    fh.write(f"### {m.account} — {m.contact} (step {m.step})\n\n")
    fh.write(f"**Subject:** {m.subject}\n\n")
    fh.write(f"{m.body}\n\n")
    fh.write(f"*{m.word_count} words · {m.provider}*")
    if m.signals:
        fh.write(f" · signals: {', '.join(m.signals)}")
    fh.write("\n\n")
    if m.issues:
        fh.write("**Issues:**\n\n")
        for issue in m.issues:
            fh.write(f"- {issue}\n")
        fh.write("\n")
    if item.decision is not Decision.PENDING:
        fh.write(f"**Decision:** {item.decision.value}")
        if item.reviewer:
            fh.write(f" by {item.reviewer}")
        fh.write("\n\n")
    fh.write("---\n\n")
