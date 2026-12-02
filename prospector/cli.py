"""Command line: score, draft, review, export.

Four verbs matching the four things an SDR does with a list before anything is
sent. Each writes files rather than holding state in memory, so a run can be
inspected, corrected by hand and re-run from the middle.
"""

from __future__ import annotations

import argparse
import json
import sys

from .accounts import dedupe, load_csv
from .export import export_crm_csv, export_markdown_digest, export_sequencer_csv
from .icp import Icp, default_cpg_icp
from .llm import get_provider
from .personalize import generate
from .review import ReviewQueue
from .scoring import score_all, summarise


def _load_icp(path: str | None) -> Icp:
    return Icp.from_yaml(path) if path else default_cpg_icp()


def cmd_score(args: argparse.Namespace) -> int:
    accounts = dedupe(load_csv(args.accounts))
    icp = _load_icp(args.icp)
    scores = score_all(accounts, icp)

    print(f"ICP: {icp.name}", file=sys.stderr)
    print(f"Accounts: {len(accounts)} after dedupe\n", file=sys.stderr)

    for s in scores:
        if args.tier and s.tier != args.tier:
            continue
        if args.explain:
            print(s.explain())
            print()
        else:
            flag = "DQ" if s.disqualified else f"T{s.tier}"
            contact = s.account.best_contact
            who = f"{contact.name} ({contact.title})" if contact else "no contact"
            print(f"{flag}  {s.value:.2f}  {s.account.name:<34} {who}")

    print(f"\n{json.dumps(summarise(scores), indent=2)}", file=sys.stderr)
    if args.out:
        export_crm_csv(scores, args.out)
        print(f"wrote {args.out}", file=sys.stderr)
    return 0


def cmd_draft(args: argparse.Namespace) -> int:
    accounts = dedupe(load_csv(args.accounts))
    icp = _load_icp(args.icp)
    scores = score_all(accounts, icp)
    provider = get_provider(args.provider)
    print(f"provider: {provider.name}", file=sys.stderr)

    messages = []
    skipped = 0
    for s in scores:
        if s.disqualified or s.tier > args.max_tier:
            continue
        if s.account.best_contact is None:
            skipped += 1
            continue
        for step in args.steps:
            try:
                messages.append(
                    generate(
                        s,
                        provider,
                        sender_name=args.sender,
                        sender_company=args.company,
                        value_claim=args.claim,
                        step=step,
                        max_words=args.max_words,
                    )
                )
            except Exception as exc:  # a bad completion must not kill the batch
                print(f"  ! {s.account.name} step {step}: {exc}", file=sys.stderr)

    queue = ReviewQueue.from_messages(messages)
    if args.approve_clean:
        n = queue.approve_clean(reviewer=args.sender, limit=args.approve_limit)
        print(f"auto-approved {n} message(s) with no issues", file=sys.stderr)

    queue.write_json(args.out)
    print(f"wrote {args.out}", file=sys.stderr)
    if args.digest:
        export_markdown_digest(queue.items, args.digest)
        print(f"wrote {args.digest}", file=sys.stderr)
    if skipped:
        print(f"skipped {skipped} account(s) with no contact", file=sys.stderr)

    print(json.dumps(queue.summary(), indent=2), file=sys.stderr)

    for item in queue.items[: args.show]:
        m = item.message
        print(f"\n--- {m.account} / {m.contact} / step {m.step} ---")
        print(f"Subject: {m.subject}")
        print(m.body)
        print(f"[{m.word_count} words]", end="")
        if m.issues:
            print("  ISSUES: " + "; ".join(m.issues))
        else:
            print("  clean")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    with open(args.queue, "r", encoding="utf-8") as fh:
        payload = json.load(fh)

    from .personalize import Message
    from .review import Decision, ReviewItem

    items = []
    for raw in payload.get("items", []):
        msg = Message(
            account=raw["account"],
            contact=raw["contact"],
            contact_email=raw.get("contact_email", ""),
            step=raw.get("step", 1),
            subject=raw["subject"],
            body=raw["body"],
            provider=raw.get("provider", ""),
            signals=raw.get("signals", []),
            issues=raw.get("issues", []),
        )
        item = ReviewItem(msg)
        item.decision = Decision(raw.get("decision", "pending"))
        items.append(item)

    rows = export_sequencer_csv(items, args.out)
    print(f"wrote {rows} approved row(s) to {args.out}", file=sys.stderr)
    if rows == 0:
        print("nothing approved yet -- review the queue first", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="prospector",
        description="AI-assisted SDR workflow: score accounts against an ICP, "
                    "draft personalised outreach, review it, export to a sequencer.",
    )
    p.add_argument("--icp", help="path to an ICP YAML file (default: built-in CPG profile)")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("score", help="rank accounts against the ICP")
    s.add_argument("accounts", help="CSV of target accounts")
    s.add_argument("--explain", action="store_true", help="show every criterion and why")
    s.add_argument("--tier", type=int, choices=[1, 2, 3], help="show only this tier")
    s.add_argument("--out", help="write a CRM-ready CSV here")
    s.set_defaults(func=cmd_score)

    d = sub.add_parser("draft", help="generate outreach for qualified accounts")
    d.add_argument("accounts", help="CSV of target accounts")
    d.add_argument("--sender", required=True, help="your name")
    d.add_argument("--company", required=True, help="your company")
    d.add_argument("--claim", required=True,
                   help="the one outcome claim you are allowed to make")
    d.add_argument("--provider", default="auto",
                   choices=["auto", "template", "anthropic", "openai"])
    d.add_argument("--steps", type=int, nargs="+", default=[1],
                   help="which cadence steps to draft (e.g. --steps 1 3)")
    d.add_argument("--max-tier", type=int, default=2,
                   help="skip accounts scoring below this tier (default 2)")
    d.add_argument("--max-words", type=int, default=90)
    d.add_argument("--out", default="review_queue.json")
    d.add_argument("--digest", help="also write a readable markdown digest here")
    d.add_argument("--approve-clean", action="store_true",
                   help="auto-approve messages with no issues found")
    d.add_argument("--approve-limit", type=int, default=None)
    d.add_argument("--show", type=int, default=3, help="print this many drafts")
    d.set_defaults(func=cmd_draft)

    e = sub.add_parser("export", help="export approved messages to a sequencer CSV")
    e.add_argument("queue", help="review_queue.json from the draft step")
    e.add_argument("--out", default="sequencer_import.csv")
    e.set_defaults(func=cmd_export)

    args = p.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
