"""Prospector -- AI-assisted SDR workflow for CPG route-to-market.

Score accounts against a written ICP, draft personalised outreach from only the
evidence on file, check it mechanically, have a human approve it, and export to
a sequencer that owns deliverability.
"""

from .accounts import Account, Contact, dedupe, load_csv
from .export import export_crm_csv, export_markdown_digest, export_sequencer_csv
from .icp import Criterion, Icp, MatchType, default_cpg_icp
from .llm import Brief, TemplateProvider, get_provider, parse_completion
from .personalize import (
    Message, build_brief, check, generate, ordered_signals, unsupported_claims,
)
from .review import Decision, ReviewItem, ReviewQueue
from .scoring import Score, score_account, score_all, summarise
from .sequence import DEFAULT_CADENCE, Enrollment, Event, State, due_today

__version__ = "0.1.0"

__all__ = [
    "Account", "Brief", "Contact", "Criterion", "DEFAULT_CADENCE", "Decision",
    "Enrollment", "Event", "Icp", "MatchType", "Message", "ReviewItem",
    "ReviewQueue", "Score", "State", "TemplateProvider", "build_brief", "check",
    "dedupe", "default_cpg_icp", "due_today", "export_crm_csv",
    "export_markdown_digest", "export_sequencer_csv", "generate", "get_provider",
    "load_csv", "ordered_signals", "parse_completion", "score_account", "score_all",
    "summarise",
    "unsupported_claims",
]
