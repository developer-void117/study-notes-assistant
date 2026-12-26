"""Study Notes Assistant: Streamlit UI.

Run:  streamlit run ui/streamlit_app.py

- Accounts: sign in, create an account, or continue as a guest (a few free prompts).
  Each user has a private library, a study streak and a profile page.
- API mode: talks only to the FastAPI backend (X-API-Key added server-side, never sent to
  the browser). Embedded mode (APP_MODE=embedded, for Streamlit Community Cloud): runs the
  same pipeline in-process through ``ui.local_backend.LocalBackend``.
- Streams answers with citation chips and source cards (file + page), live indexing
  progress, usage in the sidebar.
- Responsive: works from small phones to wide desktop screens.
- Optional site password (UI_PASSWORD) in front of everything, for private deployments.
"""

from __future__ import annotations

import base64
import contextlib
import hmac
import html
import ipaddress
import os
import re
import sys
import time
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.accounts.passwords import MIN_PASSWORD  # noqa: E402
from app.accounts.service import timezones  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.logging_config import get_logger  # noqa: E402
from app.rag.prompt import strip_page_refs  # noqa: E402
from app.study.focus import SHORT_BREAK, format_minutes  # noqa: E402
from ui.api_client import ApiClient, ApiError  # noqa: E402
from ui.intents import resolve_notes  # noqa: E402
from ui.notes_pdf import notes_to_pdf  # noqa: E402

log = get_logger(__name__)

if TYPE_CHECKING:  # pragma: no cover
    from ui.local_backend import LocalBackend

LOGO = ROOT / "ui" / "assets" / "logo.svg"
GOOGLE_G = ROOT / "ui" / "assets" / "google-g.svg"
USER_AVATAR = ":material/person:"
BOT_AVATAR = ":material/auto_stories:"


def load_hosted_secrets() -> int:
    """Streamlit Community Cloud: copy root-level secrets into the environment.

    The host stores secrets in ``st.secrets`` (a TOML box in the app settings), not in
    ``.env``. Settings read the environment, so the values are copied there before the
    settings load. Real environment variables win. Returns how many were copied.
    """
    try:
        items = st.secrets.to_dict()
    except Exception:  # no secrets.toml: local runs use .env
        return 0
    copied = 0
    for key, value in items.items():
        if isinstance(value, str | int | float | bool) and key.upper() not in os.environ:
            os.environ[key.upper()] = str(value)
            copied += 1
    google = (items.get("auth") or {}).get("google") or {}
    if google.get("client_id") and "GOOGLE_CLIENT_ID" not in os.environ:
        os.environ["GOOGLE_CLIENT_ID"] = str(google["client_id"])  # the ID-token audience
        copied += 1
    return copied


_GOOGLE_KEYS = ("client_id", "client_secret", "redirect_uri", "cookie_secret")


def _secrets_dict() -> dict[str, Any]:
    try:
        return st.secrets.to_dict()
    except Exception:  # no secrets at all
        return {}


PASSWORD_HELP = (
    f"At least {MIN_PASSWORD} characters. Avoid common passwords, sequences like 12345678, "
    "repeated characters and your username. A short phrase is easy to remember and hard "
    "to guess."
)


def google_problem() -> str | None:
    """Why Sign in with Google is off (None when fully configured). Never includes values."""
    raw = _secrets_dict()
    if any(k in raw for k in _GOOGLE_KEYS):
        return "Google lines are at the top level: put them under [auth] / [auth.google]"
    auth_raw = raw.get("auth") if isinstance(raw.get("auth"), dict) else {}
    if any(k.isupper() for k in auth_raw):
        return "settings such as GEMINI_API_KEY ended up inside [auth]: move [auth] to the bottom"
    client_id = settings.google_client_id or ""
    if not client_id:
        return "no [auth.google] client_id in the secrets"
    if client_id.startswith("your-") or not client_id.endswith(".apps.googleusercontent.com"):
        return "[auth.google] client_id is a placeholder or not a Google OAuth client ID"
    try:
        auth = st.secrets["auth"]
    except (KeyError, FileNotFoundError, AttributeError):
        return "no [auth] section in the secrets"
    try:
        google = auth.get("google") or {}
        secret = str(google.get("client_secret") or "")
        cookie = str(auth.get("cookie_secret") or "")
        redirect = str(auth.get("redirect_uri") or "")
    except AttributeError:
        return "the [auth] section is not a table"
    if not secret or secret.startswith("your-"):
        return "[auth.google] client_secret is missing or a placeholder"
    if not redirect:
        return "[auth] redirect_uri is missing"
    if not redirect.endswith("/oauth2callback"):
        return "[auth] redirect_uri must end with /oauth2callback"
    if len(cookie) < 32:
        return "[auth] cookie_secret is missing or shorter than 32 characters"
    tokens = auth.get("expose_tokens")
    exposed = [tokens] if isinstance(tokens, str) else list(tokens or [])
    if "id" not in exposed:
        # Without it Google signs the user in but the app never sees who they are (BUG-052).
        return '[auth] expose_tokens = "id" is missing'
    return None


@st.cache_resource(show_spinner=False)
def _google_logged() -> set[str]:
    """Reasons already logged in this server process (the script re-runs on every click)."""
    return set()


def google_enabled() -> bool:
    """True when Sign in with Google is fully configured ([auth] + [auth.google] secrets)."""
    problem = google_problem()
    raw = _secrets_dict()
    tried = "auth" in raw or any(k in raw for k in _GOOGLE_KEYS)
    logged = _google_logged()
    if problem and tried and problem not in logged:
        # The owner set Google up but something is off: say what, once (no values).
        logged.add(problem)
        log.warning("google_signin_disabled", reason=problem)
    return problem is None


if load_hosted_secrets():
    get_settings.cache_clear()
settings = get_settings()

st.set_page_config(
    page_title="Study Notes Assistant",
    page_icon=":material/auto_stories:",
    layout="centered",
    initial_sidebar_state="auto",  # collapsed on phones, open on desktop
    menu_items={"About": "Ask questions about your own course PDFs, with cited answers."},
)

# --------------------------------------------------------------------------- styles
# Palette ("Study Hard"): brown #6B5646, sand #E3BE92, cream #DFD3B3, stone #C4BFBC,
# olive #6B6F32, ink #363636. Theme colours live in .streamlit/config.toml.
st.html(
    """
<style>
/* No fade while a click is processed: Streamlit dims everything being redrawn after 0.5 s,
   which on the hosted app (remote database) made each click look like a white reload. */
[data-stale="true"], [data-stale="true"] * { opacity: 1 !important; transition: none !important; }
:root {
  --sna-brown: #6B5646; --sna-brown-soft: #8A705C; --sna-sand: #E3BE92;
  --sna-cream: #DFD3B3; --sna-stone: #C4BFBC; --sna-olive: #6B6F32; --sna-ink: #363636;
  --sna-paper: #FFFDF8; --sna-line: #E4DAC6; --sna-wash: #F6EEDF;
}

/* Readable line length on desktop, more room on very wide screens. */
[data-testid="stMainBlockContainer"] { max-width: 880px; padding-top: 4.5rem; }
@media (min-width: 1400px) { [data-testid="stMainBlockContainer"] { max-width: 980px; } }

/* Long file names, URLs and formulas wrap instead of forcing horizontal scroll. */
[data-testid="stChatMessage"], [data-testid="stExpander"], [data-testid="stSidebar"] {
  overflow-wrap: anywhere; word-break: break-word;
}
[data-testid="stChatMessage"] pre, [data-testid="stChatMessage"] table {
  max-width: 100%; overflow-x: auto; display: block;
}
img, video, iframe { max-width: 100%; height: auto; }

/* Header */
.sna-hero { display: flex; align-items: center; gap: .9rem; margin: .25rem 0 .35rem; }
.sna-hero img { width: 46px; height: 46px; flex: none; border-radius: 12px;
  box-shadow: 0 6px 18px rgba(107,86,70,.25); }
.sna-hero h1 { font-size: 1.65rem; line-height: 1.2; margin: 0; padding: 0; }
.sna-hero p { margin: .15rem 0 0; opacity: .75; font-size: .95rem; }
.sna-chips { display: flex; flex-wrap: wrap; gap: .4rem; margin: .5rem 0 1.1rem; }
.sna-chip { display: inline-flex; align-items: center; gap: .35rem; font-size: .78rem;
  padding: .18rem .65rem; border: 1px solid var(--sna-line); border-radius: 999px;
  background: var(--sna-paper); white-space: nowrap; }
.sna-chip.warm { background: #F6E7D2; border-color: #E9CFA9; }
.sna-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--sna-olive); }
.sna-dot.busy { background: #D2A26B; }

/* Cards */
.sna-card { background: var(--sna-paper); border: 1px solid var(--sna-line);
  border-radius: 16px; padding: 1rem 1.1rem; }

/* Welcome steps */
.sna-steps { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
  gap: .75rem; margin: .4rem 0 1rem; }
.sna-step { border: 1px solid var(--sna-line); border-radius: 14px; padding: .95rem 1rem;
  background: var(--sna-paper); }
.sna-step .n { display: inline-grid; place-items: center; width: 24px; height: 24px;
  border-radius: 8px; font-size: .78rem; font-weight: 700; color: #FBF3E6;
  background: var(--sna-brown); margin-bottom: .5rem; }
.sna-step > b { display: block; font-size: .95rem; margin-bottom: .2rem; }
.sna-step span { font-size: .86rem; opacity: .78; line-height: 1.45; }
.sna-key { display: inline-grid; place-items: center; min-width: 1.35em; height: 1.35em;
  padding: 0 .3em; border: 1px solid var(--sna-stone); border-radius: 6px; font-weight: 700;
  line-height: 1; vertical-align: .05em; background: #fff; }
.sna-empty { text-align: center; border: 1.5px dashed var(--sna-stone); border-radius: 16px;
  padding: 1.6rem 1rem 1.1rem; margin: .5rem 0 .75rem; background: var(--sna-paper); }
.sna-empty b { font-size: 1.05rem; } .sna-empty p { opacity: .75; margin: .3rem 0 0; }

/* Study streak */
.sna-streak { display: grid; grid-template-columns: 1fr auto; align-items: center;
  grid-template-areas: "head ring" "week ring"; column-gap: 1rem;
  background: linear-gradient(135deg, #F5E9D6 0%, #EBDCC1 100%);
  border: 1px solid #E2CFAE; border-radius: 18px; padding: 1.05rem 1.15rem; margin: .2rem 0 1rem; }
.sna-streak-top { display: flex; align-items: baseline; gap: .55rem; flex-wrap: wrap; }
.sna-streak-num { font-family: Fraunces, Georgia, serif; font-size: 2.1rem; font-weight: 700;
  line-height: 1; color: var(--sna-brown); }
.sna-streak-label { font-weight: 600; }
.sna-streak-sub { font-size: .8rem; opacity: .75; margin-top: .2rem; }
.sna-streak-head { grid-area: head; min-width: 0; }
.sna-streak .sna-ring { grid-area: ring; }
.sna-week { grid-area: week; display: flex; gap: .35rem; margin-top: .75rem; flex-wrap: wrap; }
.sna-day { display: grid; justify-items: center; gap: .2rem; font-size: .68rem; opacity: .85; }
.sna-day i { font-style: normal; display: grid; place-items: center; width: 28px; height: 28px;
  border-radius: 50%; font-size: .72rem; font-weight: 600; background: rgba(255,255,255,.65);
  border: 1px solid #DCCBAE; }
.sna-day.on i { background: var(--sna-olive); color: #F7F3E6; border-color: var(--sna-olive); }
.sna-day.today i { box-shadow: 0 0 0 2px var(--sna-brown); }
.sna-day.future { opacity: .45; }
.sna-ring { --p: 0; width: 86px; height: 86px; border-radius: 50%; display: grid;
  place-items: center; background: conic-gradient(var(--sna-olive) calc(var(--p) * 1%),
  rgba(255,255,255,.7) 0); }
.sna-ring div { width: 66px; height: 66px; border-radius: 50%; background: #F6ECDC;
  display: grid; place-items: center; text-align: center; line-height: 1.05; }
.sna-ring b { font-family: Fraunces, Georgia, serif; font-size: 1.15rem; color: var(--sna-brown); }
.sna-ring small { display: block; font-size: .62rem; opacity: .7; }

/* Guest banner */
.sna-guest { display: flex; gap: .8rem; align-items: center; flex-wrap: wrap;
  background: #F6E7D2; border: 1px solid #E9CFA9; border-radius: 14px;
  padding: .75rem .95rem; margin: .2rem 0 .8rem; font-size: .9rem; }
.sna-guest b { color: var(--sna-brown); }
.sna-pill { display: inline-block; font-size: .74rem; font-weight: 600; padding: .1rem .55rem;
  border-radius: 999px; background: var(--sna-brown); color: #FBF3E6; }

/* Answers and notes: headings sized for a chat bubble, not a page. */
[data-testid="stChatMessage"] h1 { font-size: 1.35rem; margin: .4rem 0 .5rem; }
[data-testid="stChatMessage"] h2 { font-size: 1.15rem; margin: 1rem 0 .4rem; }
[data-testid="stChatMessage"] h3 { font-size: 1.02rem; margin: .8rem 0 .3rem; }
[data-testid="stChatMessage"] h4 { font-size: .95rem; }

/* Citations under an answer, and source cards */
.sna-cites { display: flex; flex-wrap: wrap; gap: .35rem; margin: .35rem 0 .15rem; }
.sna-cite { font-size: .76rem; padding: .12rem .6rem; border-radius: 999px;
  background: rgba(227,190,146,.35); border: 1px solid rgba(107,86,70,.22); }
.sna-src { border: 1px solid var(--sna-line); border-left: 3px solid var(--sna-olive);
  border-radius: 10px; padding: .6rem .8rem; margin-bottom: .55rem; background: var(--sna-paper); }
.sna-src-head { display: flex; flex-wrap: wrap; align-items: center; gap: .45rem;
  font-size: .86rem; font-weight: 600; margin-bottom: .3rem; }
.sna-num { display: inline-grid; place-items: center; min-width: 20px; height: 20px;
  border-radius: 6px; font-size: .72rem; color: #FBF3E6; background: var(--sna-brown); }
.sna-snip { font-size: .86rem; line-height: 1.5; opacity: .82; }

/* Sidebar */
.sna-side-title { font-size: .72rem; font-weight: 700; letter-spacing: .08em;
  text-transform: uppercase; opacity: .6; margin: .35rem 0 .1rem; }
.sna-user { display: flex; gap: .65rem; align-items: center; padding: .2rem 0 .6rem; }
.sna-avatar { flex: none; width: 40px; height: 40px; border-radius: 50%; display: grid;
  place-items: center; font-weight: 700; font-size: .9rem; color: #FBF3E6;
  background: linear-gradient(135deg, var(--sna-brown-soft), var(--sna-brown)); }
.sna-avatar.big { width: 64px; height: 64px; font-size: 1.3rem; }
.sna-user b { display: block; font-size: .95rem; line-height: 1.2; }
.sna-user small { display: block; font-size: .76rem; opacity: .7; }
.sna-doc { display: flex; gap: .55rem; align-items: flex-start; padding: .45rem 0;
  border-bottom: 1px solid var(--sna-line); font-size: .86rem; }
.sna-doc:last-child { border-bottom: 0; }
.sna-doc .ic { flex: none; width: 26px; height: 30px; border-radius: 5px; font-size: .55rem;
  font-weight: 700; display: grid; place-items: center; color: #FBF3E6;
  background: var(--sna-brown); }
.sna-doc-name { font-size: .86rem; line-height: 1.3; }
.sna-doc-name small { display: block; opacity: .65; font-size: .74rem; }
.sna-files { display: flex; flex-wrap: wrap; gap: .35rem; margin-top: .4rem; }
.sna-file { display: inline-flex; align-items: center; gap: .35rem; font-size: .78rem;
  padding: .2rem .55rem .2rem .25rem; border: 1px solid var(--sna-line); border-radius: 8px;
  background: var(--sna-paper); }
.sna-file b { font-size: .55rem; color: #FBF3E6; background: var(--sna-brown);
  border-radius: 4px; padding: .15rem .3rem; }
.sna-foot { font-size: .74rem; opacity: .6; margin-top: .75rem; line-height: 1.45; }

/* Profile */
.sna-profile-head { display: flex; gap: 1rem; align-items: center; margin: .2rem 0 1rem; }
.sna-profile-head h2 { margin: 0; padding: 0; font-size: 1.5rem; }
.sna-profile-head p { margin: .1rem 0 0; opacity: .7; font-size: .88rem; }
.sna-stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
  gap: .6rem; margin: .2rem 0 1rem; }
.sna-stat { background: var(--sna-paper); border: 1px solid var(--sna-line);
  border-radius: 14px; padding: .75rem .85rem; }
.sna-stat b { font-family: Fraunces, Georgia, serif; display: block; font-size: 1.55rem;
  color: var(--sna-brown); line-height: 1.1; }
.sna-stat span { font-size: .78rem; opacity: .72; }

/* Sign-in card */
.st-key-auth, .st-key-login { max-width: 440px; margin: 6vh auto 0; }
.sna-login-head { text-align: center; margin-bottom: .8rem; }
.sna-login-head img { width: 56px; height: 56px; border-radius: 15px;
  box-shadow: 0 8px 22px rgba(107,86,70,.28); }
.sna-login-head h2 { font-size: 1.55rem; margin: .75rem 0 .2rem; padding: 0; }
.sna-login-head p { opacity: .72; font-size: .92rem; margin: 0; }
.sna-or { display: flex; align-items: center; gap: .6rem; margin: .9rem 0 .6rem;
  font-size: .78rem; opacity: .6; }
.sna-or::before, .sna-or::after { content: ""; flex: 1; height: 1px; background: var(--sna-line); }
.sna-perks { display: grid; gap: .3rem; font-size: .82rem; opacity: .8; margin: .4rem 0 0; }

/* Sidebar rows (a document and its menu) stay on one line at
   every width: Streamlit stacks columns below 640px, which pushed each menu onto its own
   row. The sidebar never scrolls sideways (a swipe could hide its left edge). */
[data-testid="stSidebarContent"] { overflow-x: hidden; }
[class*="st-key-docrow_"] [data-testid="stHorizontalBlock"] {
  flex-wrap: nowrap !important; gap: .5rem; align-items: center;
}
[class*="st-key-docrow_"] [data-testid="stColumn"] {
  min-width: 0 !important; width: auto !important; flex: 1 1 0 !important;
}
[class*="st-key-docrow_"] [data-testid="stColumn"]:last-child { flex: 0 0 auto !important; }
[class*="st-key-docrow_"] [data-testid="stColumn"]:last-child button {
  width: auto !important; min-width: 40px;
}

/* Main area: lay out by the space the content really has (the sidebar takes 300px on
   tablets), so the three steps are one row or one column, never 2 + 1. */
[data-testid="stMainBlockContainer"] { container-type: inline-size; }
@container (max-width: 640px) {
  .sna-steps { grid-template-columns: 1fr; }
}
/* Narrow: the ring stays beside the streak number (smaller), and the week strip spans the
   full width with the seven days spread evenly, instead of the ring dropping below. */
@container (max-width: 560px) {
  .sna-streak { grid-template-areas: "head ring" "week week"; padding: .95rem 1rem; }
  .sna-streak-num { font-size: 1.8rem; }
  .sna-week { display: grid; grid-template-columns: repeat(7, 1fr); gap: .2rem; }
  .sna-day i { width: 30px; height: 30px; }
  .sna-streak .sna-ring { width: 72px; height: 72px; }
  .sna-streak .sna-ring div { width: 56px; height: 56px; }
  .sna-streak .sna-ring b { font-size: 1rem; }
  .sna-streak .sna-ring small { font-size: .56rem; }
}
@container (min-width: 641px) {
  .sna-steps { grid-template-columns: repeat(3, 1fr); }
}

/* Quick-start chips: each as wide as its file name, wrapping onto new lines as needed. */
.st-key-quickstart { flex-direction: row !important; flex-wrap: wrap; gap: .5rem !important; }
.st-key-quickstart > div { width: auto !important; max-width: 100%; flex: 0 1 auto; }
.st-key-quickstart button { max-width: 100%; text-align: left; }
.st-key-quickstart button p { white-space: normal; }

/* Sign out lives at the bottom of the sidebar (pinned while the library scrolls), in red. */
[data-testid="stSidebarContent"] { display: flex; flex-direction: column; }
[data-testid="stSidebarUserContent"] { flex: 1 0 auto; display: flex; flex-direction: column;
  padding-bottom: .75rem !important; }
[data-testid="stSidebarUserContent"] > div { flex: 1 0 auto; display: flex;
  flex-direction: column; }
[data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"] { flex: 1 0 auto; }
[data-testid="stLayoutWrapper"]:has(> .st-key-side_bottom) { margin-top: auto; position: sticky;
  bottom: 0; z-index: 3; }
.st-key-side_bottom { background: #F4EEE2; padding: .65rem 0 .2rem;
  border-top: 1px solid var(--sna-line); }
.st-key-side_signout button { color: #B3261E; border-color: #E9B8B2; background: #FDF4F2; }
.st-key-side_signout button:hover, .st-key-side_signout button:focus-visible {
  color: #8C1D18; border-color: #B3261E; background: #F9E2DE; }
.st-key-side_signout button:active { background: #F3CFC9; }

/* "Continue with Google": the familiar white, rounded button with Google's G. */
.st-key-google_login button { background: #FFFFFF !important; color: #1F1F1F !important;
  border: 1px solid #DADCE0 !important; border-radius: 999px !important; min-height: 46px;
  font-weight: 500; box-shadow: none; }
.st-key-google_login button:hover { background: #F8F9FA !important;
  border-color: #C6C8CC !important; box-shadow: 0 1px 3px rgba(60, 64, 67, .25); }

/* Focus timer and calendar (sidebar) */
.sna-focus-head { display: flex; justify-content: space-between; align-items: baseline; }
.sna-focus-head small { font-size: .74rem; opacity: .7; }
.st-key-calnav [data-testid="stHorizontalBlock"] { flex-wrap: nowrap !important;
  align-items: center; gap: .25rem; }
.st-key-calnav [data-testid="stColumn"] { min-width: 0 !important; width: auto !important;
  flex: 0 0 auto !important; }
.st-key-calnav [data-testid="stColumn"]:nth-child(2) { flex: 1 1 0 !important; }
.st-key-calnav button { min-height: 32px; padding: 0 .55rem; }
.sna-cal-month { text-align: center; font-weight: 600; font-size: .86rem; }
.sna-cal { display: grid; grid-template-columns: repeat(7, 1fr); gap: 3px; margin-top: .2rem; }
.sna-cal b { font-size: .62rem; text-align: center; opacity: .55; font-weight: 600; }
.sna-cal span { aspect-ratio: 1; display: grid; place-items: center; border-radius: 7px;
  font-size: .72rem; background: rgba(255,255,255,.55); border: 1px solid #E6DCC9;
  position: relative; }
.sna-cal span.blank { background: none; border: 0; }
.sna-cal span.l1 { background: #ECE9D2; border-color: #DCD8B5; }
.sna-cal span.l2 { background: #D3D3A6; border-color: #C2C28E; }
.sna-cal span.l3 { background: #A3A766; border-color: #8F9356; color: #FBF8EC; }
.sna-cal span.l4 { background: var(--sna-olive); border-color: var(--sna-olive); color: #FBF8EC; }
.sna-cal span.act::after { content: ""; position: absolute; bottom: 3px; width: 4px; height: 4px;
  border-radius: 50%; background: var(--sna-brown); }
.sna-cal span.today { box-shadow: 0 0 0 2px var(--sna-brown); }
.sna-cal span.future { opacity: .45; }
.sna-cal-head { display: grid; grid-template-columns: repeat(7, 1fr); gap: 3px;
  margin-top: .2rem; }
.sna-cal-head b { font-size: .62rem; text-align: center; opacity: .55; font-weight: 600; }
.st-key-calgrid [data-testid="stButtonGroup"] > div { display: grid !important;
  grid-template-columns: repeat(7, 1fr); gap: 3px !important; width: 100%; }
.st-key-calgrid [data-testid="stButtonGroup"] > div > button { aspect-ratio: 1; min-height: 0;
  min-width: 0; width: 100%; padding: 0; border-radius: 7px; font-size: .72rem;
  background: rgba(255,255,255,.55); border: 1px solid #E6DCC9; color: inherit;
  position: relative; justify-content: center; }
.st-key-calgrid [data-testid="stButtonGroup"] > div > button p { font-size: .72rem; }
.st-key-calgrid [data-testid="stButtonGroup"] > div > button:hover {
  border-color: var(--sna-brown); }
.st-key-calgrid [data-testid="stButtonGroup"] > div > button[aria-checked="true"] {
  outline: 2px solid var(--sna-brown); outline-offset: 1px; font-weight: 700; }
.sna-daycard { background: rgba(255,255,255,.6); border: 1px solid #E6DCC9; border-radius: 12px;
  padding: .55rem .7rem; margin-top: .45rem; font-size: .8rem; text-align: left; }
.sna-daycard h5 { margin: 0 0 .2rem; font-size: .84rem; color: var(--sna-brown); }
.sna-daycard .big { font-size: 1.05rem; font-weight: 700; color: var(--sna-olive); }
.sna-daycard ul { margin: .25rem 0 .2rem !important; padding-left: 1rem; }
.sna-daycard ul, .sna-daycard li { margin: 0; font-size: .8rem; line-height: 1.45; }
.sna-daycard .muted { opacity: .65; }
.sna-cal-sum { display: grid; grid-template-columns: repeat(3, 1fr); gap: .3rem;
  margin: .5rem 0 .2rem; text-align: center; }
.sna-cal-sum div { background: rgba(255,255,255,.55); border: 1px solid #E6DCC9;
  border-radius: 10px; padding: .3rem .2rem; }
.sna-cal-sum b { display: block; font-size: .84rem; color: var(--sna-brown); }
.sna-cal-sum small { font-size: .64rem; opacity: .7; }
.sna-cal-key { font-size: .66rem; opacity: .65; margin-top: .25rem; display: flex; gap: .35rem;
  align-items: center; flex-wrap: wrap; }
.sna-cal-key i { display: inline-block; width: 10px; height: 10px; border-radius: 3px; }

/* Pop-up messages sit above the message box instead of over the page title. */
[data-testid="stToastContainer"] { top: auto !important; bottom: 7rem !important; }

/* Phones and small tablets. */
@media (max-width: 640px) {
  /* Keep the top padding: Streamlit's header is fixed and would cover the title (BUG-009). */
  [data-testid="stMainBlockContainer"] { padding: 4.25rem 0.75rem 1rem 0.75rem; }
  .sna-hero h1 { font-size: 1.3rem; } .sna-hero img { display: none; }  /* logo is in the top bar */
  .sna-hero p { font-size: .86rem; }
  [data-testid="stChatMessage"] { padding: 0.5rem 0.25rem; }
  .st-key-auth, .st-key-login { margin-top: 2vh; }
}

/* Comfortable tap targets on touch screens. */
@media (pointer: coarse) { button { min-height: 44px; } }

@media (prefers-reduced-motion: reduce) {
  * { animation: none !important; transition: none !important; }
}
</style>
"""
)


# --------------------------------------------------------------------------- caching
@st.cache_resource(show_spinner="Starting up...")
def get_client() -> ApiClient | LocalBackend:
    """One backend per process: a pooled HTTP client (API mode) or the in-process pipeline."""
    if settings.app_mode == "embedded":
        from ui.local_backend import LocalBackend

        return LocalBackend(settings)
    key = settings.app_api_key.get_secret_value() if settings.app_api_key else ""
    return ApiClient(settings.api_base_url, key, timeout=settings.ui_request_timeout_seconds)


@st.cache_data(ttl=15, show_spinner=False)
def cached_usage() -> dict[str, Any]:
    """App-wide AI usage; a short TTL avoids an API call per rerun."""
    return get_client().usage()


@st.cache_data(ttl=60, show_spinner=False)
def cached_documents(token: str) -> list[dict[str, Any]]:
    """This user's library; cleared explicitly after uploads and deletes."""
    return get_client().documents(token)


@st.cache_data(ttl=30, show_spinner=False)
def cached_me(token: str, ip: str | None) -> dict[str, Any]:
    """Profile, streak and guest prompts; cleared after every question or notes."""
    return get_client().me(token, ip)


@st.cache_data(ttl=20, show_spinner=False)
def cached_focus(token: str) -> dict[str, Any]:
    """The running focus session and today's minutes; cleared on start and stop."""
    return get_client().focus_state(token)


@st.cache_data(ttl=60, show_spinner=False)
def cached_calendar(token: str, month: str | None) -> dict[str, Any]:
    """One month of focus minutes and study actions; cleared on start and stop."""
    return get_client().calendar(token, month)


@st.cache_data(ttl=60, show_spinner=False)
def cached_day(token: str, day: str) -> dict[str, Any]:
    """One day of focus sessions and study actions; cleared on start and stop."""
    return get_client().calendar_day(token, day)


@st.cache_data(ttl=30, show_spinner=False)
def cached_revision(token: str) -> dict[str, Any]:
    """Today's due questions; cleared after every answer."""
    return get_client().revision(token)


@st.cache_data(ttl=10, show_spinner=False)
def api_is_up() -> bool:
    """Health check, cached briefly so every rerun does not ping the API."""
    return get_client().health()


@st.cache_resource(show_spinner=False)
def google_g_style() -> str:
    """CSS that puts Google's G in front of "Continue with Google" (a button can't hold an SVG)."""
    uri = "data:image/svg+xml;base64," + base64.b64encode(GOOGLE_G.read_bytes()).decode()
    return (
        '<style>.st-key-google_login button::before { content: ""; flex: none; width: 20px; '
        f'height: 20px; margin-right: 12px; background: url("{uri}") center / contain no-repeat; }}'
        "</style>"
    )


def logo_data_uri() -> str:
    """The logo as a data URI, so header HTML needs no static file server."""
    return "data:image/svg+xml;base64," + base64.b64encode(LOGO.read_bytes()).decode()


def end_user_ip() -> str | None:
    """The browser's IP, forwarded so the API can rate-limit each user separately."""
    candidate: str | None = None
    if settings.trust_proxy_headers:
        forwarded = st.context.headers.get("X-Forwarded-For", "")
        candidate = forwarded.split(",")[0].strip() or None
    candidate = candidate or st.context.ip_address
    try:
        return str(ipaddress.ip_address(candidate)) if candidate else None
    except ValueError:
        return None


def esc(value: object) -> str:
    """HTML-escape any value shown inside custom markup (names, file names, snippets)."""
    return html.escape(str(value), quote=True)


_MD_SPECIAL = re.compile(r"([\\`*_\[\]<>#|$~])")


def md(value: object) -> str:
    """Show AI-written text literally in Markdown widgets (quiz questions, options, topics).

    Without this, ``grep '\\..*$'`` loses its backslash and ``$...$`` turns into maths,
    which changes the meaning of code answers.
    """
    return _MD_SPECIAL.sub(r"\\\1", str(value))


def short_date(iso: str, fmt: str = "%b %d") -> str:
    """``2026-12-25T18:00:00+00:00`` -> ``Dec 25`` in the display timezone."""
    try:
        when = datetime.fromisoformat(iso).astimezone(ZoneInfo(settings.display_timezone))
    except (ValueError, KeyError):
        return ""
    return when.strftime(fmt).replace(" 0", " ")


def plural(n: int, word: str) -> str:
    """``1 file`` / ``3 files``."""
    return f"{n} {word}{'' if n == 1 else 's'}"


def initials(name: str) -> str:
    """Up to two initials for the avatar."""
    parts = [p for p in name.replace("_", " ").replace(".", " ").split() if p]
    letters = "".join(p[0] for p in parts[:2]) or "?"
    return letters.upper()


# --------------------------------------------------------------------------- session
def current_token() -> str | None:
    """This browser session's account token (kept only in server-side session state)."""
    return st.session_state.get("token")


def refresh_study_caches() -> None:
    """Forget the profile, streak and calendar after anything that counts as studying.

    The calendar shows study actions too, so it must refresh with the streak (BUG-048).
    """
    cached_me.clear()
    cached_calendar.clear()
    cached_day.clear()


def clear_user_caches() -> None:
    """Forget cached per-user data (after sign-in, sign-out, uploads, questions)."""
    cached_documents.clear()
    refresh_study_caches()
    cached_usage.clear()
    cached_revision.clear()


def start_session(payload: dict[str, Any], welcome: str) -> None:
    """Store a new session token and start fresh."""
    for key in ("messages", "focus", "pending", "delete_request"):
        st.session_state.pop(key, None)
    st.session_state.token = payload["token"]
    st.session_state.view = "chat"
    st.session_state.flash = welcome
    clear_user_caches()
    st.rerun()


def end_session(message: str | None = None) -> None:
    """Forget the session locally (the caller has already told the server, if possible)."""
    for key in ("token", "messages", "focus", "pending", "delete_request", "view"):
        st.session_state.pop(key, None)
    clear_user_caches()
    if message:
        st.session_state.flash = message


def handle_api_error(err: ApiError) -> None:
    """A 401 means the session ended: back to the sign-in screen."""
    if err.status == 401:
        end_session("Your session ended. Please sign in again.")
        st.rerun()


# --------------------------------------------------------------------------- site password
def password_gate() -> None:
    """Stop the script until the correct UI_PASSWORD is entered (if one is configured)."""
    if settings.ui_password is None or st.session_state.get("authenticated"):
        return
    expected = settings.ui_password.get_secret_value()
    with st.container(key="login"):
        st.html(
            f'<div class="sna-login-head"><img src="{logo_data_uri()}" alt="">'
            "<h2>Study Notes Assistant</h2>"
            "<p>This workspace is private. Enter the access password to continue.</p></div>"
        )
        locked_until = st.session_state.get("locked_until", 0.0)
        if time.time() < locked_until:
            wait = int(locked_until - time.time()) + 1
            st.error(f"Too many attempts. Try again in {wait} s.", icon=":material/lock_clock:")
            st.stop()
        with st.form("login_form", border=True):
            password = st.text_input("Password", type="password", placeholder="Access password")
            submitted = st.form_submit_button(
                "Continue", type="primary", icon=":material/login:", use_container_width=True
            )
        if submitted:
            if hmac.compare_digest(password.encode(), expected.encode()):
                st.session_state.authenticated = True
                st.session_state.failed_logins = 0
                st.rerun()
            failures = st.session_state.get("failed_logins", 0) + 1
            st.session_state.failed_logins = failures
            time.sleep(1.0)  # slow down guessing
            if failures >= 5:
                st.session_state.locked_until = time.time() + 60
                st.session_state.failed_logins = 0
            st.error("Wrong password.", icon=":material/error:")
        st.caption("Ask the person who shared this link for the password.")
    st.stop()


# --------------------------------------------------------------------------- sign in / up
def auth_screen(guest_token: str | None = None) -> None:
    """Sign in, create an account, or continue as a guest."""
    client = get_client()
    ip = end_user_ip()
    with st.container(key="auth"):
        if guest_token:
            sub = "Create a free account to keep your library and build a study streak."
        else:
            sub = "Ask questions about your course PDFs and get answers with their sources."
        st.html(
            f'<div class="sna-login-head"><img src="{logo_data_uri()}" alt="">'
            f"<h2>Study Notes Assistant</h2><p>{esc(sub)}</p></div>"
        )
        if flash := st.session_state.pop("flash", None):
            st.info(flash, icon=":material/info:")
        if google_enabled():
            st.html(google_g_style())
            if st.button(
                "Continue with Google",
                key="google_login",
                width="stretch",
                help="Signs you in, or creates your account the first time.",
            ):
                st.login("google")
            st.html('<div class="sna-or">or use a username</div>')
        default = st.session_state.pop("auth_mode", "Sign in")
        sign_in_tab, sign_up_tab = st.tabs(["Sign in", "Create account"], default=default)
        with sign_in_tab, st.form("signin_form", border=False):
            username = st.text_input("Username", key="si_user", autocomplete="username")
            password = st.text_input(
                "Password", type="password", key="si_pass", autocomplete="current-password"
            )
            if st.form_submit_button(
                "Sign in", type="primary", icon=":material/login:", use_container_width=True
            ):
                try:
                    payload = client.login(username, password, ip, guest_token=guest_token)
                except ApiError as err:
                    st.error(str(err), icon=":material/error:")
                else:
                    name = payload["user"]["display_name"]
                    start_session(payload, f"Welcome back, {name}!")
        with sign_up_tab, st.form("signup_form", border=False):
            display = st.text_input("Your name", key="su_name", max_chars=40)
            new_user = st.text_input(
                "Username",
                key="su_user",
                max_chars=32,
                autocomplete="username",
                help="3-32 characters: letters, numbers, dots, dashes, underscores.",
            )
            new_pass = st.text_input(
                "Password",
                type="password",
                key="su_pass",
                autocomplete="new-password",
                help=PASSWORD_HELP,
            )
            confirm = st.text_input(
                "Confirm password", type="password", key="su_confirm", autocomplete="new-password"
            )
            if st.form_submit_button(
                "Create account",
                type="primary",
                icon=":material/person_add:",
                use_container_width=True,
            ):
                if new_pass != confirm:
                    st.error("The passwords don't match.", icon=":material/error:")
                else:
                    try:
                        payload = client.register(
                            new_user, new_pass, display or None, ip, guest_token=guest_token
                        )
                    except ApiError as err:
                        st.error(str(err), icon=":material/error:")
                    else:
                        name = payload["user"]["display_name"]
                        start_session(payload, f"Welcome, {name}! Your account is ready.")
        st.html('<div class="sna-or">or</div>')
        if guest_token:
            if st.button(
                "Back to the guest session", icon=":material/arrow_back:", width="stretch"
            ):
                st.session_state.view = "chat"
                st.rerun()
        else:
            if st.button("Continue as guest", icon=":material/person_outline:", width="stretch"):
                try:
                    payload = client.start_guest(ip)
                except ApiError as err:
                    st.error(str(err), icon=":material/error:")
                else:
                    limit = settings.guest_prompt_limit
                    start_session(payload, f"You're a guest: {plural(limit, 'free prompt')}.")


# --------------------------------------------------------------------------- header
def header(docs: list[dict[str, Any]] | None, me: dict[str, Any] | None) -> None:
    """Logo, title, tagline and status chips."""
    chips: list[str] = []
    if docs is not None:
        pages = sum(int(d.get("num_pages", 0)) for d in docs)
        chips.append(f'<span class="sna-chip">{esc(plural(len(docs), "document"))}</span>')
        if pages:
            chips.append(f'<span class="sna-chip">{pages:,} pages</span>')
    if me:
        if me["user"]["is_guest"]:
            left = me.get("guest_prompts_left") or 0
            chips.append(
                f'<span class="sna-chip warm">Guest · {esc(plural(left, "prompt"))} left</span>'
            )
        elif me.get("stats"):
            streak = int(me["stats"]["current_streak"])
            text = f"🔥 {streak}-day streak" if streak else "Start a streak today"
            chips.append(f'<span class="sna-chip warm">{esc(text)}</span>')
    busy = st.session_state.get("indexing_busy", False)
    status = (
        '<span class="sna-chip"><span class="sna-dot busy"></span>Building search…</span>'
        if busy
        else '<span class="sna-chip"><span class="sna-dot"></span>Ready</span>'
    )
    st.html(
        f'<div class="sna-hero"><img src="{logo_data_uri()}" alt="">'
        "<div><h1>Study Notes Assistant</h1>"
        "<p>Answers from your own course PDFs, with the source of every claim.</p>"
        f'</div></div><div class="sna-chips">{status}{"".join(chips)}</div>'
    )


# --------------------------------------------------------------------------- streak
def streak_card(stats: dict[str, Any]) -> None:
    """Current streak, this week's strip and today's goal ring."""
    current = int(stats["current_streak"])
    if current and not stats["active_today"]:
        sub = "Study today to keep it going."
    elif current:
        sub = f"Longest {plural(int(stats['longest_streak']), 'day')} · keep it up!"
    else:
        sub = "Ask a question or make notes to start one."
    days = "".join(
        f'<div class="sna-day{" on" if d["active"] else ""}{" today" if d["today"] else ""}'
        f'{" future" if d["future"] else ""}"><i>{esc(d["day"])}</i>{esc(d["label"])}</div>'
        for d in stats["week"]
    )
    done, goal = int(stats["today"]["done"]), max(1, int(stats["today"]["goal"]))
    percent = min(100, round(100 * done / goal))
    # Past the goal "15/5" read like an error: show the count and that the goal is met.
    if done >= goal:
        centre = f"<b>{done}</b><small>goal met &#10003;</small>"
    else:
        centre = f"<b>{done}/{goal}</b><small>today&rsquo;s goal</small>"
    tip = (
        f"{done} study {'action' if done == 1 else 'actions'} today (questions, notes, uploads "
        f"and quizzes). Daily goal: {goal}. Change it in Profile."
    )
    st.html(
        '<div class="sna-streak"><div class="sna-streak-head">'
        '<div class="sna-streak-top">'
        f'<span class="sna-streak-num">{current}</span>'
        f'<span class="sna-streak-label">day streak 🔥</span></div>'
        f'<div class="sna-streak-sub">{esc(sub)}</div></div>'
        f'<div class="sna-ring" style="--p:{percent}" title="{esc(tip)}"><div><span>'
        f"{centre}</span></div></div>"
        f'<div class="sna-week">{days}</div></div>'
    )


def guest_banner(me: dict[str, Any]) -> None:
    """Explain the guest limits and offer an account."""
    left = int(me.get("guest_prompts_left") or 0)
    limit = int(me.get("guest_prompt_limit") or settings.guest_prompt_limit)
    cols = st.columns([5, 2], vertical_alignment="center")
    cols[0].html(
        '<div class="sna-guest"><span class="sna-pill">'
        f"{left} of {limit} left</span><span><b>You're trying it as a guest.</b> "
        "Create a free account to keep your PDFs and build a study streak.</span></div>"
    )
    if cols[1].button(
        "Create account", icon=":material/person_add:", key="guest_cta", width="stretch"
    ):
        st.session_state.view = "auth"
        st.session_state.auth_mode = "Create account"
        st.rerun()


# --------------------------------------------------------------------------- rendering
def file_chips(names: list[str]) -> None:
    """Attachment chips under a user message."""
    if names:
        chips = "".join(f'<span class="sna-file"><b>PDF</b>{esc(n)}</span>' for n in names)
        st.html(f'<div class="sna-files">{chips}</div>')


def render_citations(sources: list[dict[str, Any]]) -> None:
    """Compact file chips right under the answer, then expandable source cards (no pages)."""
    if not sources:
        return
    seen: list[str] = []
    for s in sources:
        name = str(s.get("file", ""))
        if name not in seen:
            seen.append(name)
    chips = "".join(f'<span class="sna-cite">{esc(f)}</span>' for f in seen[:6])
    st.html(f'<div class="sna-cites">{chips}</div>')
    with st.expander(f"Sources ({len(sources)})", icon=":material/menu_book:", expanded=False):
        cards = []
        for s in sources:
            cards.append(
                '<div class="sna-src"><div class="sna-src-head">'
                f'<span class="sna-num">{esc(s.get("n", ""))}</span>'
                f"<span>{esc(s.get('file', ''))}</span></div>"
                f'<div class="sna-snip">{esc(s.get("snippet", ""))}</div></div>'
            )
        st.html("".join(cards))


def render_answer_footer(status: str, sources: list[dict[str, Any]]) -> None:
    """Badges and sources shown under an answer (live and from history)."""
    if status == "not_found":
        st.badge("Not in your notes", icon=":material/search_off:", color="orange")
        st.caption(
            "Try the terms your notes use, ask something more specific, or attach the PDF "
            "that covers this topic. For a summary of a whole file, ask for notes on it."
        )
    if status == "answered":
        render_citations(sources)


@st.cache_data(max_entries=20, show_spinner=False)
def notes_pdf_bytes(markdown: str, source_file: str) -> bytes:
    """The notes as a PDF, built once per notes text (reruns reuse it)."""
    return notes_to_pdf(markdown, source_file)


def render_notes_footer(message: dict[str, Any], key: str) -> None:
    """Badge, coverage note and a download button under generated study notes."""
    info = message.get("notes", {})
    st.badge(f"Study notes · {info.get('file', '')}", icon=":material/edit_note:", color="primary")
    if info.get("truncated"):
        st.caption(
            f"This document is long: the notes cover pages {info.get('pages')} of "
            f"{info.get('total_pages')}."
        )
    source = str(info.get("file", "notes"))
    stem = source.rsplit(".", 1)[0] or "notes"
    try:
        pdf = notes_pdf_bytes(str(message["content"]), source)
    except Exception:  # never lose the notes over a layout problem: offer the text instead
        log.exception("notes_pdf_failed")
        st.download_button(
            "Download notes",
            data=message["content"],
            file_name=f"{stem} - notes.md",
            mime="text/markdown",
            icon=":material/download:",
            key=f"dl_{key}",
        )
    else:
        st.download_button(
            "Download notes (PDF)",
            data=pdf,
            file_name=f"{stem} - notes.pdf",
            mime="application/pdf",
            icon=":material/picture_as_pdf:",
            key=f"dl_{key}",
        )
    if info.get("doc_id") and st.button(
        "Quiz me",
        icon=":material/quiz:",
        key=f"quiz_{key}",
        type="primary",
        help="10 multiple-choice questions from this PDF, in your exam's style",
    ):
        start_quiz(str(info["doc_id"]))


def render_actions(message: dict[str, Any], key: str) -> None:
    """Follow-up buttons (make notes / pick a document) on the latest message only."""
    actions = message.get("actions", [])
    if not actions:
        return
    cols = st.columns(min(len(actions), 3))
    for i, action in enumerate(actions):
        if cols[i % len(cols)].button(
            action["label"],
            icon=":material/edit_note:",
            key=f"act_{key}_{i}",
            use_container_width=True,
        ):
            st.session_state.pending = {"doc_ids": action["doc_ids"], "label": action["label"]}
            st.rerun()


def render_message(message: dict[str, Any], key: str, latest: bool) -> None:
    """Draw one chat message from history."""
    is_user = message["role"] == "user"
    with st.chat_message(message["role"], avatar=USER_AVATAR if is_user else BOT_AVATAR):
        kind = message.get("kind", "answer")
        if kind == "error":
            st.warning(message["content"], icon=":material/error:")
        elif kind == "limit":
            st.info(message["content"], icon=":material/lock:")
            if latest and st.button(
                "Create a free account", icon=":material/person_add:", key=f"lim_{key}"
            ):
                st.session_state.view = "auth"
                st.session_state.auth_mode = "Create account"
                st.rerun()
        else:
            if message.get("content"):
                st.markdown(strip_page_refs(message["content"]))
            if is_user:
                file_chips(message.get("files", []))
            elif kind == "notes":
                render_notes_footer(message, key)
            elif kind == "answer":
                render_answer_footer(message.get("status", "answered"), message.get("sources", []))
        if latest and not is_user:
            render_actions(message, key)


def notes_actions(docs: list[dict[str, Any]], doc_ids: list[str]) -> list[dict[str, Any]]:
    """One "Make notes" button per document."""
    names = {str(d["doc_id"]): str(d["filename"]) for d in docs}
    return [{"label": f"Notes: {names.get(d, 'document')}", "doc_ids": [d]} for d in doc_ids[:6]]


def welcome(docs: list[dict[str, Any]], me: dict[str, Any] | None) -> None:
    """First screen: streak (or guest limits), how to start, quick notes for recent PDFs."""
    if me and me["user"]["is_guest"]:
        guest_banner(me)
    elif me and me.get("stats"):
        streak_card(me["stats"])
    if me:
        revision_card(me)
    if not docs:
        st.html(
            '<div class="sna-empty"><b>Your library is empty</b>'
            "<p>Click <b class='sna-key'>+</b> in the message box below to attach one or "
            "more PDFs: lecture notes, slides or textbook chapters.</p></div>"
        )
        return
    st.html(
        '<div class="sna-steps">'
        '<div class="sna-step"><div class="n">1</div><b>Attach PDFs</b>'
        "<span>Click <b class='sna-key'>+</b> in the message box. "
        "Add one file or several at once.</span></div>"
        '<div class="sna-step"><div class="n">2</div><b>Ask or make notes</b>'
        "<span>Ask “What is a semaphore?” or type “make notes on os notes”.</span></div>"
        '<div class="sna-step"><div class="n">3</div><b>Check the sources</b>'
        "<span>Every claim shows which file it came from, so you can verify it.</span></div>"
        "</div>"
    )
    st.caption("Quick start: study notes for a recent document")
    quick = st.container(key="quickstart")
    for doc in docs[:3]:
        if quick.button(
            str(doc["filename"]),
            icon=":material/edit_note:",
            key=f"quick_{doc['doc_id']}",
            help="Make study notes for this document",
        ):
            st.session_state.pending = {
                "doc_ids": [str(doc["doc_id"])],
                "label": f"Make notes on {doc['filename']}",
            }
            st.rerun()


# --------------------------------------------------------------------------- indexing progress
def _job_line(job: dict[str, Any]) -> None:
    name = str(job["filename"])
    if job["state"] in ("queued", "indexing"):
        st.progress(
            int(job["percent"]) / 100,
            text=f"Building smart search for **{name}** · {job['percent']}%",
        )
    elif job["state"] == "paused":
        st.info(f"{name}: {job['message']}", icon=":material/pause_circle:")
    elif job["state"] == "failed":
        st.warning(f"{name}: {job['message']}", icon=":material/error:")


def indexing_panel(token: str) -> None:
    """Progress of background indexing, as of this redraw.

    It never polls: the page only changes when the user does something (they asked for no
    automatic refreshes). "Check progress" redraws on demand.
    """
    try:
        status = get_client().indexing(token)
    except ApiError:
        return
    busy = any(j["state"] in ("queued", "indexing") for j in status["jobs"])
    st.session_state.indexing_busy = busy
    if busy:
        with st.container(border=True):
            st.caption(
                ":material/info: You can ask questions and make notes already. "
                "Smart (meaning-based) search is being added in the background."
            )
            for job in status["jobs"]:
                _job_line(job)
            st.button("Check progress", icon=":material/refresh:", key="index_check")
    else:
        for job in status["jobs"]:
            if job["state"] in ("paused", "failed"):
                _job_line(job)


# --------------------------------------------------------------------------- focus timer
_COUNTDOWN = """<style>
body { margin: 0; font-family: Inter, "Segoe UI", system-ui, sans-serif; color: #363636; }
.w { display: flex; align-items: baseline; gap: .55rem; }
.t { font: 700 1.85rem/1 Fraunces, Georgia, serif; color: #6B5646;
  font-variant-numeric: tabular-nums; }
.l { font-size: .74rem; opacity: .7; }
.bar { height: 5px; background: #E4DAC6; border-radius: 5px; margin-top: .5rem; overflow: hidden; }
.bar i { display: block; height: 100%; width: 0; transition: width 1s linear; }
</style>
<div class="w"><span class="t" id="t">--:--</span><span class="l" id="l"></span></div>
<div class="bar"><i id="b"></i></div>
<script>
// Everything runs in the browser from fixed end times, so a page redraw never resets it
// and the server is never polled. Focus, then the break, then "Ready".
const focusEnd = __END__, focusLen = __TOTAL__ * 1000, breakLen = __BREAK__ * 1000;
const breakEnd = focusEnd + breakLen;
let phase = "";
function beep() {
  try {
    const c = new (window.AudioContext || window.webkitAudioContext)();
    const o = c.createOscillator(), g = c.createGain();
    o.frequency.value = 880; g.gain.value = 0.07; o.connect(g); g.connect(c.destination);
    o.start(); setTimeout(() => { o.stop(); c.close(); }, 450);
  } catch (e) {}
}
function mmss(ms) {
  const m = Math.floor(ms / 60000), s = Math.floor((ms % 60000) / 1000);
  return String(m).padStart(2, "0") + ":" + String(s).padStart(2, "0");
}
function tick() {
  const now = Date.now(), t = document.getElementById("t"), l = document.getElementById("l");
  const b = document.getElementById("b");
  let next;
  if (now < focusEnd) {
    next = "focus"; t.textContent = mmss(focusEnd - now); l.textContent = "focusing";
    b.style.background = "#6B6F32"; b.style.width = (100 * (1 - (focusEnd - now) / focusLen)) + "%";
  } else if (now < breakEnd) {
    next = "break"; t.textContent = mmss(breakEnd - now);
    l.textContent = "break: stretch, drink water";
    b.style.background = "#C9A36F"; b.style.width = (100 * (1 - (breakEnd - now) / breakLen)) + "%";
  } else {
    next = "done"; t.textContent = "Ready"; l.textContent = "for another session";
    b.style.width = "100%"; clearInterval(timer);
  }
  if (phase && next !== phase) beep();
  phase = next;
}
const timer = setInterval(tick, 1000); tick();
</script>"""


def _countdown(focus_ends_at: float, total_minutes: int) -> None:
    """Live focus + break countdown drawn in the browser. The HTML only depends on the
    session's end time, so redraws leave the running timer alone (no reruns, no polling)."""
    page = (
        _COUNTDOWN.replace("__END__", str(int(focus_ends_at * 1000)))
        .replace("__TOTAL__", str(max(1, int(total_minutes)) * 60))
        .replace("__BREAK__", str(SHORT_BREAK * 60))
    )
    components.html(page, height=62)


def _refresh_focus() -> None:
    cached_focus.clear()
    refresh_study_caches()


def _stop_focus(token: str) -> None:
    """Stop the running session early; the server works out the minutes."""
    try:
        result = get_client().focus_stop(token)
    except ApiError as err:
        handle_api_error(err)
        st.session_state.delete_error = str(err)
        return
    _refresh_focus()
    st.session_state.pop("focus_session", None)  # stopped by hand: no break timer
    minutes = int(result.get("minutes", 0))
    if result.get("completed"):
        st.session_state.flash = f"Focus session done: {minutes} min added to today."
    elif minutes:
        st.session_state.flash = f"Stopped. {minutes} min added to today."
    else:
        st.session_state.flash = "Stopped. Under a minute, so nothing was added."


def focus_panel(token: str) -> None:
    """Pomodoro timer: pick a length, start; the browser counts down, the server records.

    Nothing here re-runs on a timer. A session that ran out is credited by the server the
    next time the page is drawn for any reason.
    """
    try:
        state = cached_focus(token)
        active = state.get("active")
        if active and float(active["ends_at"]) <= time.time():  # cached from before it ended
            cached_focus.clear()
            state = cached_focus(token)
            active = state.get("active")
    except ApiError:
        return
    if state.get("just_finished"):
        refresh_study_caches()
        done = int(state["just_finished"].get("minutes", 0))
        st.toast(f"Focus session done: {done} min added to today.", icon=":material/timer:")
    today = int(state.get("today_minutes", 0))
    st.html(
        '<div class="sna-focus-head" style="margin-top:.9rem">'
        '<div class="sna-side-title">Focus timer</div>'
        f"<small>Today: {esc(format_minutes(today))}</small></div>"
    )
    if active:
        ends_at, planned = float(active["ends_at"]), int(active["planned_minutes"])
        st.session_state.focus_session = (ends_at, planned)  # lets the break show after it
        _countdown(ends_at, planned)
        if st.button(
            "Stop", icon=":material/stop_circle:", key="focus_stop", width="stretch",
            help="Whole minutes so far are added to today.",
        ):  # fmt: skip
            _stop_focus(token)
            st.rerun()
        return
    last = st.session_state.get("focus_session")
    if last and time.time() < last[0] + SHORT_BREAK * 60:
        _countdown(*last)  # same HTML as during the session: the break keeps running
        if st.button("Skip break", icon=":material/skip_next:", key="break_skip",
                     width="stretch"):  # fmt: skip
            st.session_state.pop("focus_session", None)
            st.rerun()
        return
    choices = [int(c) for c in state.get("choices", [15, 25, 50])]
    length = st.segmented_control(
        "Focus length",
        choices,
        default=25 if 25 in choices else choices[0],
        format_func=lambda m: f"{m} min",
        key="focus_len",
        label_visibility="collapsed",
        width="stretch",
    )
    if st.button(
        "Start focus", icon=":material/timer:", key="focus_start", type="primary",
        width="stretch",
    ):  # fmt: skip
        try:
            get_client().focus_start(token, int(length or 25))
        except ApiError as err:
            handle_api_error(err)
            st.toast(str(err), icon=":material/error:")
            return
        st.session_state.pop("focus_session", None)
        _refresh_focus()
        st.rerun()


# --------------------------------------------------------------------------- calendar
def _shift_month(month: str, step: int) -> str:
    year, mon = (int(x) for x in month.split("-"))
    index = year * 12 + (mon - 1) + step
    return f"{index // 12:04d}-{index % 12 + 1:02d}"


def _level(minutes: int) -> str:
    if minutes <= 0:
        return ""
    if minutes < 25:
        return "l1"
    if minutes < 60:
        return "l2"
    return "l3" if minutes < 120 else "l4"


def _calendar_css(days: list[dict[str, Any]], first_weekday: int) -> str:
    """Per-day look for the clickable grid: offset, shading, today ring, studied dot."""
    sel = '.st-key-calgrid [data-testid="stButtonGroup"] > div > button'
    rules = [f"{sel}:first-child {{ grid-column-start: {first_weekday + 1}; }}"]
    groups: dict[str, list[str]] = {}
    for n, d in enumerate(days, start=1):
        for cls in (
            _level(int(d["minutes"])),
            "act" if int(d["actions"]) else "",
            "today" if d["today"] else "",
            "future" if d["future"] else "",
        ):
            if cls:
                groups.setdefault(cls, []).append(f"{sel}:nth-child({n})")
    looks = {
        "l1": "background:#ECE9D2;border-color:#DCD8B5;",
        "l2": "background:#D3D3A6;border-color:#C2C28E;",
        "l3": "background:#A3A766;border-color:#8F9356;color:#FBF8EC;",
        "l4": "background:#6B6F32;border-color:#6B6F32;color:#FBF8EC;",
        "today": "box-shadow:0 0 0 2px #6B5646;",
        "future": "opacity:.45;",
    }
    for cls, look in looks.items():
        if groups.get(cls):
            rules.append(f"{', '.join(groups[cls])} {{ {look} }}")
    if groups.get("act"):
        after = ", ".join(f"{g}::after" for g in groups["act"])
        rules.append(
            f'{after} {{ content:""; position:absolute; bottom:3px; left:50%; width:4px;'
            " height:4px; margin-left:-2px; border-radius:50%; background:#6B5646; }"
        )
    return "\n".join(rules)


def day_card(token: str, day: str) -> None:
    """What happened on one day: focus sessions with start times, and study actions."""
    try:
        info = cached_day(token, day)
    except ApiError:
        return
    title = datetime.strptime(day, "%Y-%m-%d").strftime("%A %d %B")
    if info.get("today"):
        title += " (today)"
    if info.get("future"):
        st.html(
            f'<div class="sna-daycard"><h5>{esc(title)}</h5>'
            '<span class="muted">This day is still ahead.</span></div>'
        )
        return
    sessions = info.get("sessions", [])
    lines = []
    for item in sessions:
        done = int(item["minutes"])
        planned = int(item["planned_minutes"])
        what = f"{done} min" if item["completed"] else f"{done} of {planned} min (stopped)"
        lines.append(f"<li>{esc(item['start'])} · {esc(what)}</li>")
    questions, notes, uploads = (int(info.get(k, 0)) for k in ("questions", "notes", "uploads"))
    acts = [plural(questions, "question")] if questions else []
    if notes:
        acts.append(f"{notes} {'set' if notes == 1 else 'sets'} of notes")
    if uploads:
        acts.append(plural(uploads, "upload"))
    if not sessions and not acts:
        body = '<span class="muted">Nothing recorded on this day.</span>'
    else:
        body = (
            f'<span class="big">{esc(format_minutes(int(info.get("minutes", 0))))}</span>'
            f' <span class="muted">focus · {esc(plural(len(sessions), "session"))}</span>'
        )
        if lines:
            body += f"<ul>{''.join(lines)}</ul>"
        body += (
            f'<div class="muted">Studied: {esc(", ".join(acts))}</div>'
            if acts
            else '<div class="muted">No questions, notes or uploads.</div>'
        )
    st.html(f'<div class="sna-daycard"><h5>{esc(title)}</h5>{body}</div>')


@st.fragment
def calendar_panel(token: str) -> None:
    """Month view: each day shaded by focus minutes, a dot for study actions, totals.

    A fragment: picking a day or month redraws only the calendar, not the whole page.
    """
    month = st.session_state.get("cal_month")
    try:
        cal = cached_calendar(token, month)
    except ApiError:
        return
    month = str(cal["month"])
    st.html('<div class="sna-side-title" style="margin-top:.9rem">Calendar</div>')
    with st.container(key="calnav"):
        prev, title, nxt = st.columns([1, 4, 1], vertical_alignment="center")
        if prev.button("", icon=":material/chevron_left:", key="cal_prev", help="Previous month"):
            st.session_state.cal_month = _shift_month(month, -1)
            st.rerun(scope="fragment")
        label = datetime.strptime(month + "-01", "%Y-%m-%d").strftime("%B %Y")
        title.html(f'<div class="sna-cal-month">{esc(label)}</div>')
        at_today = month >= str(cal["today"])[:7]
        if nxt.button("", icon=":material/chevron_right:", key="cal_next", help="Next month",
                      disabled=at_today):  # fmt: skip
            st.session_state.cal_month = _shift_month(month, 1)
            st.rerun(scope="fragment")
    days = cal["days"]
    st.html(
        '<div class="sna-cal-head"><b>M</b><b>T</b><b>W</b><b>T</b><b>F</b><b>S</b><b>S</b></div>'
    )
    st.html(f"<style>{_calendar_css(days, int(cal['first_weekday']))}</style>")
    today_day = next((int(d["day"][-2:]) for d in days if d["today"]), None)
    with st.container(key="calgrid"):
        picked = st.pills(
            "Day",
            [int(d["day"][-2:]) for d in days],
            default=today_day,
            key=f"calday_{month}",
            label_visibility="collapsed",
            width="stretch",
        )
    short = datetime.strptime(month + "-01", "%Y-%m-%d").strftime("%b")
    day_minutes, week_minutes = int(cal["today_minutes"]), int(cal["week_minutes"])
    day_label, week_label = "today", "this week"
    info = None
    if picked:
        try:
            info = cached_day(token, f"{month}-{int(picked):02d}")
        except ApiError:
            info = None
    if info and not info.get("today"):
        day_minutes, week_minutes = int(info["minutes"]), int(info.get("week_minutes", 0))
        day_label = f"on {int(picked)} {short}"
        week_label = "that week"
    st.html(
        '<div class="sna-cal-key">Less <i style="background:#ECE9D2"></i>'
        '<i style="background:#D3D3A6"></i><i style="background:#A3A766"></i>'
        '<i style="background:#6B6F32"></i> More · • studied</div>'
        '<div class="sna-cal-sum">'
        f"<div><b>{esc(format_minutes(day_minutes))}</b><small>{esc(day_label)}</small></div>"
        f"<div><b>{esc(format_minutes(week_minutes))}</b><small>{esc(week_label)}</small></div>"
        f"<div><b>{esc(format_minutes(int(cal['month_minutes'])))}</b><small>in {esc(short)}"
        "</small></div></div>"
    )
    if picked:
        day_card(token, f"{month}-{int(picked):02d}")


# --------------------------------------------------------------------------- sidebar
def _delete_now(doc_id: str, filename: str) -> None:
    """Menu callback: delete this document right away.

    It runs only when this document's own Delete button is clicked (a callback with the
    id bound as an argument), never on an idle rerun, so a stale menu cannot delete the
    wrong file (BUG-027). The user asked for no confirmation step.
    """
    try:
        get_client().delete_document(current_token() or "", doc_id, end_user_ip())
    except ApiError as err:
        handle_api_error(err)
        st.session_state.delete_error = str(err)
        return
    cached_documents.clear()
    refresh_study_caches()
    st.session_state.focus = [d for d in st.session_state.get("focus", []) if d != doc_id]
    st.session_state.flash = f"Deleted {filename}"


def document_row(doc: dict[str, Any]) -> None:
    """One library entry with a menu: make notes, quiz, delete."""
    doc_id = str(doc["doc_id"])
    with st.container(key=f"docrow_{doc_id[:16]}"):
        _document_row(doc, doc_id)


def _document_row(doc: dict[str, Any], doc_id: str) -> None:
    info, menu = st.columns([6, 1], vertical_alignment="center")
    info.html(
        f'<div class="sna-doc"><div class="ic">PDF</div><div class="sna-doc-name">'
        f"{esc(doc['filename'])}<small>{plural(int(doc['num_pages']), 'page')} · added "
        f"{esc(short_date(str(doc.get('ingested_at', ''))))}</small></div></div>"
    )
    # A keyed, stateful menu so each action can close it (BUG-050: it stayed open over
    # the page after "Quiz me"). Closing only works from callbacks, which run first.
    menu_key = f"menu_{doc_id[:16]}"
    with menu.popover(
        "", icon=":material/more_vert:", help="Actions", key=menu_key, on_change="rerun"
    ):
        st.button(
            "Make notes",
            icon=":material/edit_note:",
            key=f"n_{doc_id}",
            use_container_width=True,
            on_click=_menu_notes,
            args=(doc_id, str(doc["filename"]), menu_key),
        )
        st.button(
            "Quiz me",
            icon=":material/quiz:",
            key=f"q_{doc_id}",
            use_container_width=True,
            on_click=_menu_quiz,
            args=(doc_id, menu_key),
        )
        st.button(
            "Delete",
            icon=":material/delete:",
            key=f"d_{doc_id}",
            use_container_width=True,
            on_click=_delete_now,
            args=(doc_id, str(doc["filename"])),
        )


def _close_menu(menu_key: str) -> None:
    st.session_state[menu_key] = False


def _menu_notes(doc_id: str, filename: str, menu_key: str) -> None:
    """Menu callback: make notes on this document in the chat."""
    _close_menu(menu_key)
    st.session_state.pending = {"doc_ids": [doc_id], "label": f"Make notes on {filename}"}
    st.session_state.view = "chat"


def _menu_quiz(doc_id: str, menu_key: str) -> None:
    """Menu callback: the quiz itself is written in the page run (it shows a spinner)."""
    _close_menu(menu_key)
    st.session_state.pending_quiz = doc_id


def sign_out() -> None:
    """End the session on the server (a guest's data goes with it) and locally."""
    token = current_token()
    if token:
        with contextlib.suppress(ApiError):  # the local sign-out still happens
            get_client().logout(token)
    end_session("You're signed out.")
    if google_enabled() and google_signed_in():
        st.logout()  # also clear the Google identity cookie
    st.rerun()


def google_signed_in() -> bool:
    """True while Streamlit holds a Google identity cookie for this browser."""
    try:
        return bool(st.user.get("is_logged_in", False))
    except Exception:  # no auth configured, or a test runner without st.user
        return False


def google_bridge() -> None:
    """After Google sends the user back: trade the ID token for an app session.

    The ID token is verified by the backend (signature, audience, expiry), never trusted here.
    A failure (usually an expired token after a page refresh) shows the sign-in screen with
    a message; "Continue with Google" then gets a fresh token in one click.
    """
    if current_token() or not google_enabled() or not google_signed_in():
        return
    if st.session_state.get("google_failed"):
        return
    id_token = st.user.tokens.get("id") if hasattr(st.user, "tokens") else None
    if not id_token:
        st.session_state.google_failed = True
        st.session_state.flash = (
            "Google sign-in is missing its ID token. Ask the site owner to set "
            'expose_tokens = "id" in the [auth] secrets.'
        )
        return
    try:
        payload = get_client().login_google(str(id_token), end_user_ip())
    except ApiError as err:
        st.session_state.google_failed = True
        st.session_state.flash = f"{err} Please continue with Google again."
        return
    name = payload["user"]["display_name"]
    hello = (
        f"Welcome, {name}! Your account is ready."
        if payload.get("created")
        else f"Welcome back, {name}!"
    )
    start_session(payload, hello)


def user_card(me: dict[str, Any] | None) -> None:
    """Avatar, name and account actions at the top of the sidebar."""
    if not me:
        return
    user = me["user"]
    if user["is_guest"]:
        sub = f"Guest · {plural(int(me.get('guest_prompts_left') or 0), 'prompt')} left"
    else:
        sub = f"@{user['username']}"
    st.html(
        f'<div class="sna-user"><div class="sna-avatar">{esc(initials(user["display_name"]))}'
        f"</div><div><b>{esc(user['display_name'])}</b><small>{esc(sub)}</small></div></div>"
    )
    pages = ["Chat", "Progress"] + ([] if user["is_guest"] else ["Profile"])
    current = {"chat": "Chat", "progress": "Progress", "profile": "Profile"}.get(
        st.session_state.get("view", "chat")
    )
    choice = st.segmented_control(
        "Go to",
        pages,
        default=current,
        key=f"nav_{current}",
        label_visibility="collapsed",
        width="stretch",
    )
    if choice and choice != current:
        st.session_state.view = choice.lower()
        st.rerun()
    if user["is_guest"] and st.button(
        "Sign up", icon=":material/person_add:", key="side_signup", width="stretch"
    ):
        st.session_state.view = "auth"
        st.session_state.auth_mode = "Create account"
        st.rerun()


def sidebar(
    docs: list[dict[str, Any]], usage: dict[str, Any] | None, me: dict[str, Any] | None
) -> None:
    """Account, new chat and the library (with per-document actions).

    The daily AI limits are still enforced (and explained when reached); they're just not
    shown as a counter any more.
    """
    with st.sidebar:
        user_card(me)
        on_chat = st.session_state.get("view", "chat") == "chat"
        if st.button(
            "New chat",
            icon=":material/add_comment:",
            use_container_width=True,
            # Usable whenever it changes something: a chat to clear, or another page open.
            disabled=on_chat and not st.session_state.get("messages"),
        ):
            st.session_state.messages = []
            st.session_state.focus = []
            st.session_state.view = "chat"
            st.rerun()

        token = current_token()
        if me and token and not me["user"]["is_guest"]:
            focus_panel(token)
            calendar_panel(token)
        elif me:
            st.caption("Create a free account to use the focus timer and calendar.")

        title = f"Library · {len(docs)}" if docs else "Library"
        st.html(f'<div class="sna-side-title" style="margin-top:.9rem">{title}</div>')
        if docs:
            for doc in docs:
                document_row(doc)
        else:
            st.caption("No documents yet. Attach PDFs with **+** in the message box.")

        st.html(
            '<div class="sna-foot">Answers use only your uploaded notes. Notes are processed '
            "by an AI service, so please don't upload confidential material.</div>"
        )
        if me:  # at the bottom, in red, away from everyday buttons
            with st.container(key="side_bottom"):
                if st.button(
                    "Sign out", icon=":material/logout:", key="side_signout", width="stretch"
                ):
                    sign_out()


# --------------------------------------------------------------------------- profile
def profile_page(me: dict[str, Any]) -> None:
    """Streak and stats, profile settings, password, and account deletion."""
    user, stats = me["user"], me.get("stats") or {}
    client = get_client()
    token = current_token() or ""
    if st.button("Back to chat", icon=":material/arrow_back:", key="profile_back"):
        st.session_state.view = "chat"
        st.rerun()
    since = short_date(str(user["created_at"]), "%B %Y")
    st.html(
        '<div class="sna-profile-head">'
        f'<div class="sna-avatar big">{esc(initials(user["display_name"]))}</div>'
        f"<div><h2>{esc(user['display_name'])}</h2>"
        f"<p>@{esc(user['username'])} · member since {esc(since)}"
        + (f" · Google: {esc(user['google_email'])}" if user.get("google_email") else "")
        + "</p></div></div>"
    )
    if stats:
        streak_card(stats)
        totals = stats["totals"]
        tiles = [
            (stats["longest_streak"], "longest streak (days)"),
            (stats["active_last_30"], "active days, last 30"),
            (totals["questions"], "questions asked"),
            (totals["notes"], "study notes made"),
            (stats["documents"], "PDFs in your library"),
            (stats["active_days"], "active days in total"),
        ]
        st.html(
            '<div class="sna-stats">'
            + "".join(
                f'<div class="sna-stat"><b>{esc(v)}</b><span>{esc(t)}</span></div>'
                for v, t in tiles
            )
            + "</div>"
        )

    details, plan, security, danger = st.tabs(
        ["Profile", "Study plan", "Password", "Delete account"]
    )
    with plan:
        study_plan_form(me.get("study") or {})
    with details, st.form("profile_form", border=False):
        zones = timezones()
        tz = user["timezone"] if user["timezone"] in zones else settings.display_timezone
        name = st.text_input("Display name", value=user["display_name"], max_chars=40)
        zone = st.selectbox(
            "Timezone",
            zones,
            index=zones.index(tz) if tz in zones else 0,
            help="Your study days (and streak) follow this timezone.",
        )
        goal = st.number_input(
            "Daily goal (questions + notes)",
            min_value=1,
            max_value=50,
            value=int(user["daily_goal"]),
        )
        if st.form_submit_button("Save changes", type="primary", icon=":material/save:"):
            try:
                client.update_profile(token, display_name=name, timezone=zone, daily_goal=int(goal))
            except ApiError as err:
                handle_api_error(err)
                st.error(str(err), icon=":material/error:")
            else:
                refresh_study_caches()
                st.session_state.flash = "Profile saved."
                st.rerun()
    has_password = bool(user.get("has_password", True))
    with security, st.form("password_form", border=False, clear_on_submit=True):
        if has_password:
            current = st.text_input(
                "Current password", type="password", autocomplete="current-password"
            )
        else:
            current = ""
            st.caption(
                "You sign in with Google. Set a password to also sign in with your username "
                f"(@{user['username']})."
            )
        new = st.text_input(
            "New password",
            type="password",
            autocomplete="new-password",
            help=PASSWORD_HELP,
        )
        again = st.text_input("Confirm new password", type="password", autocomplete="new-password")
        st.caption("Changing your password signs you out everywhere else.")
        label = "Change password" if has_password else "Set password"
        if st.form_submit_button(label, type="primary", icon=":material/key:"):
            if new != again:
                st.error("The new passwords don't match.", icon=":material/error:")
            else:
                try:
                    client.change_password(token, current, new)
                except ApiError as err:
                    handle_api_error(err)
                    st.error(str(err), icon=":material/error:")
                else:
                    st.success(
                        "Password changed. Other sessions were signed out.", icon=":material/check:"
                    )
    with danger:
        st.caption(
            "This deletes your account, your study streak and every PDF that only you have. "
            "It cannot be undone."
        )
        if has_password:
            confirm_pw = st.text_input("Password", type="password", key="del_pw")
        else:
            confirm_pw = st.text_input(
                f"Type your username ({user['username']}) to confirm", key="del_pw"
            )
        sure = st.checkbox("I understand that this cannot be undone", key="del_sure")
        if st.button(
            "Delete my account",
            type="primary",
            icon=":material/delete_forever:",
            disabled=not (sure and confirm_pw),
            key="del_go",
        ):
            try:
                client.delete_account(token, confirm_pw)
            except ApiError as err:
                handle_api_error(err)
                st.error(str(err), icon=":material/error:")
            else:
                end_session("Your account was deleted.")
                if google_enabled() and google_signed_in():
                    st.logout()
                st.rerun()


# --------------------------------------------------------------------------- quizzes
STATUS_COLORS = {"Weak": "red", "Improving": "orange", "Strong": "green", "Not enough data": "gray"}


def _open_quiz(title: str, mode: str, questions: list[dict[str, Any]], **extra: Any) -> None:
    st.session_state.quiz = {
        "title": title,
        "mode": mode,
        "questions": questions,
        "i": 0,
        "results": [],
        "checked": None,
        **extra,
    }
    st.session_state.view = "quiz"
    st.rerun()


def start_quiz(doc_id: str, topic: str | None = None) -> None:
    """Ask the AI for a quiz on one document (optionally one topic), then open it."""
    token = current_token() or ""
    with st.spinner("Writing your quiz from the PDF… this takes a few seconds."):
        try:
            quiz = get_client().quiz(token, doc_id, topic, end_user_ip())
        except ApiError as err:
            handle_api_error(err)
            st.session_state.flash = str(err)
            st.rerun()
    cached_usage.clear()
    refresh_study_caches()
    title = f"Practise: {topic}" if topic else f"Quiz: {quiz['file']}"
    _open_quiz(title, "quiz", quiz["questions"], doc_id=doc_id, requested=quiz["requested"])


def start_revision() -> None:
    """Open today's due questions (stored ones: no AI request)."""
    try:
        due = get_client().revision(current_token() or "")
    except ApiError as err:
        handle_api_error(err)
        st.session_state.flash = str(err)
        st.rerun()
    if not due["questions"]:
        st.session_state.flash = "Nothing is due today. Nice work!"
        st.rerun()
    _open_quiz("Today's revision", "revision", due["questions"])


def _when(day: str, in_days: int | None) -> str:
    """'tomorrow', 'in 3 days' or the date, counted from the user's own today (server side)."""
    if in_days == 1:
        return "tomorrow"
    if in_days is not None and 1 < in_days < 7:
        return f"in {in_days} days"
    return day


def revision_card(me: dict[str, Any]) -> None:
    """Exam countdown and today's due questions on the home screen."""
    study = me.get("study") or {}
    try:
        due = cached_revision(current_token() or "")
    except ApiError:
        return
    total, days = int(due.get("due_total", 0)), study.get("days_left")
    next_due, next_count = due.get("next_due"), int(due.get("next_count") or 0)
    if not total and days is None and not next_due:
        return
    with st.container(border=True, key="revision_card"):
        cols = st.columns([3, 2], vertical_alignment="center")
        lines = []
        if days is not None and days >= 0:
            exam = study.get("exam") or "your exam"
            lines.append(f"**{days} days** to {exam}" if days != 1 else f"**1 day** to {exam}")
        if total:
            shown = min(total, 10)
            lines.append(f"Today's revision: **{shown} question{'s' if shown != 1 else ''}** due")
        elif next_due:
            when = _when(next_due, due.get("next_in_days"))
            plural = "s" if next_count != 1 else ""
            lines.append(
                f"Today's revision: nothing due. Next: **{when}**, {next_count} question{plural}."
            )
        else:
            lines.append("Today's revision: nothing due. Take a quiz to add questions.")
        cols[0].markdown("  \n".join(lines))
        if total and cols[1].button(
            "Start revision", icon=":material/event_repeat:", type="primary", width="stretch"
        ):
            start_revision()


def _finish_quiz() -> None:
    st.session_state.pop("quiz", None)
    st.session_state.view = "chat"
    cached_revision.clear()
    refresh_study_caches()


@st.fragment
def quiz_page() -> None:
    """One question at a time; the answer and explanation after each attempt; a summary.

    A fragment: "Check answer" and "Next question" redraw only the quiz, not the whole page.
    """
    quiz = st.session_state.quiz
    questions, results = quiz["questions"], quiz["results"]
    top = st.columns([5, 1], vertical_alignment="center")
    top[0].markdown(f"### {esc(quiz['title'])}")
    if top[1].button("Exit", icon=":material/close:", key="quiz_exit", width="stretch"):
        _finish_quiz()  # answers given so far are already saved
        st.rerun()
    if quiz["i"] >= len(questions):
        quiz_summary(quiz)
        return
    q = questions[quiz["i"]]
    n = len(questions)
    st.progress(quiz["i"] / n, text=f"Question {quiz['i'] + 1} of {n} · {md(q['topic'])}")
    if quiz["mode"] == "quiz" and quiz["i"] == 0 and quiz.get("requested", n) > n:
        st.caption(f"This PDF supported {n} good questions, so the quiz is shorter.")
    with st.container(border=True, key=f"qbox_{q['question_id']}"):
        st.markdown(f"**{md(q['question'])}**")
        checked = quiz["checked"]
        choice = st.radio(
            "Your answer",
            range(4),
            format_func=lambda i: f"{'ABCD'[i]}. {md(q['options'][i])}",
            index=None if checked is None else checked["chosen"],
            key=f"pick_{q['question_id']}",
            disabled=checked is not None,
            label_visibility="collapsed",
        )
        if checked is None:
            if st.button(
                "Check answer",
                type="primary",
                icon=":material/check:",
                disabled=choice is None,
                key=f"check_{q['question_id']}",
            ):
                try:
                    result = get_client().answer(
                        current_token() or "", q["question_id"], int(choice)
                    )
                except ApiError as err:
                    handle_api_error(err)
                    st.error(str(err), icon=":material/error:")
                    return
                quiz["checked"] = {**result, "chosen": int(choice)}
                results.append({**result, "chosen": int(choice), "topic": q["topic"]})
                st.rerun(scope="fragment")
            return
        right = q["options"][checked["answer_index"]]
        why = md(strip_page_refs(str(checked["explanation"])))
        if checked["correct"]:
            st.success(f"Correct! {why}", icon=":material/check_circle:")
        else:
            st.error(
                f"Not quite. The answer is **{'ABCD'[checked['answer_index']]}. {md(right)}**  \n"
                f"{why}",
                icon=":material/cancel:",
            )
        last = quiz["i"] == n - 1
        if st.button(
            "See results" if last else "Next question",
            type="primary",
            icon=":material/flag:" if last else ":material/arrow_forward:",
            key=f"next_{q['question_id']}",
        ):
            quiz["i"] += 1
            quiz["checked"] = None
            st.rerun(scope="fragment")


def quiz_summary(quiz: dict[str, Any]) -> None:
    """Score, topics missed, and what to do next."""
    results = quiz["results"]
    right = sum(1 for r in results if r["correct"])
    total = len(results) or 1
    percent = round(100 * right / total)
    missed: list[str] = []
    for r in results:
        if not r["correct"] and r["topic"] not in missed:
            missed.append(r["topic"])
    st.html(
        '<div class="sna-stats">'
        f'<div class="sna-stat"><b>{right}/{len(results)}</b><span>correct</span></div>'
        f'<div class="sna-stat"><b>{percent}%</b><span>score</span></div>'
        f'<div class="sna-stat"><b>{len(missed)}</b><span>topics to revise</span></div></div>'
    )
    if missed:
        st.markdown("**Topics missed:** " + ", ".join(md(t) for t in missed))
        st.caption("Wrong answers come back in tomorrow's revision.")
    else:
        st.success("Every answer right. These come back in a few days to lock them in.")
    cols = st.columns(3)
    if (
        missed
        and quiz.get("doc_id")
        and cols[0].button(
            f"Practise {missed[0]}",
            icon=":material/fitness_center:",
            type="primary",
            width="stretch",
        )
    ):
        doc_id = quiz["doc_id"]
        _finish_quiz()
        start_quiz(doc_id, missed[0])
    if cols[1].button("See progress", icon=":material/insights:", width="stretch"):
        _finish_quiz()
        st.session_state.view = "progress"
        st.rerun()
    if cols[2].button("Back to chat", icon=":material/chat:", width="stretch"):
        _finish_quiz()
        st.rerun()


def study_plan_form(study: dict[str, Any]) -> None:
    """Exam, level and exam date: quizzes follow the exam's style; revision stops at the date."""
    from datetime import date as _date

    with st.form("study_form", border=False):
        exam = st.text_input(
            "Exam", value=study.get("exam", ""), max_chars=80, placeholder="e.g. Biology board exam"
        )
        level = st.text_input(
            "Level", value=study.get("level", ""), max_chars=60, placeholder="e.g. Class 12"
        )
        current = _date.fromisoformat(study["exam_date"]) if study.get("exam_date") else None
        exam_date = st.date_input(
            "Exam date", value=current, min_value=_date.today(), format="DD/MM/YYYY"
        )
        if st.form_submit_button("Save study plan", type="primary", icon=":material/save:"):
            try:
                get_client().update_study(
                    current_token() or "",
                    exam=exam,
                    level=level,
                    exam_date=exam_date.isoformat() if exam_date else "",
                )
            except ApiError as err:
                handle_api_error(err)
                st.error(str(err), icon=":material/error:")
            else:
                refresh_study_caches()
                cached_revision.clear()
                st.session_state.flash = "Study plan saved."
                st.rerun()


def progress_page(me: dict[str, Any] | None) -> None:
    """Topics from weakest to strongest, each with a Practise button."""
    st.markdown("### Your progress")
    try:
        data = get_client().progress(current_token() or "")
    except ApiError as err:
        handle_api_error(err)
        st.error(str(err), icon=":material/error:")
        return
    days = data.get("days_left")
    if days is not None and days >= 0:
        st.caption(f":material/event: {days} days to {data.get('exam') or 'your exam'}")
    if me:
        revision_card(me)
    topics = data["topics"]
    if not topics:
        st.html(
            '<div class="sna-empty"><b>No quiz answers yet</b>'
            "<p>Open a document's ⋮ menu (or notes) and choose <b>Quiz me</b>. Your topics "
            "show up here, weakest first.</p></div>"
        )
        return
    st.caption(
        "Weak: under 60% · Improving: 60-79% · Strong: 80% or more · at least 3 answers needed"
    )
    for t in topics:
        with st.container(border=True, key=f"topic_{t['doc_id'][:12]}_{t['topic']}"):
            cols = st.columns([4, 2], vertical_alignment="center")
            with cols[0]:
                st.markdown(f"**{md(t['topic'])}**")
                st.badge(t["status"], color=STATUS_COLORS.get(t["status"], "gray"))
                score = f"{t['correct']}/{t['total']} correct ({round(100 * t['accuracy'])}%)"
                st.caption(f"{score} · {t['file']}")
            if cols[1].button(
                "Practise",
                icon=":material/fitness_center:",
                key=f"practise_{t['doc_id'][:12]}_{t['topic']}",
                width="stretch",
            ):
                start_quiz(t["doc_id"], t["topic"])


# --------------------------------------------------------------------------- chat actions
def _prepend(first: str, rest: Iterator[str]) -> Iterator[str]:
    yield first
    yield from rest


def _stream_into_bubble(events: Iterator[dict[str, Any]], meta: dict[str, Any], wait: str) -> str:
    """Show a spinner until the first words arrive, then stream; collect metadata."""

    def texts() -> Iterator[str]:
        for event in events:
            kind = event.get("type")
            if kind == "delta":
                yield event["text"]
            elif kind == "sources":
                meta["sources"] = event["sources"]
            elif kind == "notes":
                meta["notes"] = event["notes"]
            elif kind == "done":
                meta.update(status=event["status"], sources=event["sources"] or meta["sources"])
            elif kind == "error":
                meta.update(error=event.get("message", "Something went wrong."), status="error")

    with st.spinner(wait):
        stream = texts()
        first = next(stream, None)
    if first is None:
        return ""
    text = st.write_stream(_prepend(first, stream))
    return strip_page_refs(text if isinstance(text, str) else "".join(map(str, text)))


def _error_message(text: str) -> None:
    st.warning(text, icon=":material/error:")
    st.session_state.messages.append({"role": "assistant", "content": text, "kind": "error"})


def _api_failure(err: ApiError) -> None:
    """Show a failed request in the chat: sign-in again, guest limit, or a warning."""
    handle_api_error(err)  # 401: back to sign-in
    if err.status == 403:
        st.info(str(err), icon=":material/lock:")
        st.session_state.messages.append(
            {"role": "assistant", "content": str(err), "kind": "limit"}
        )
        return
    _error_message(str(err))


def recent_history(limit: int = 6) -> list[dict[str, str]]:
    """The last few questions and answers before the current one (for "it", "this", ...).

    Upload receipts, errors and menus are left out; long answers are trimmed (the server
    trims again).
    """
    turns: list[dict[str, str]] = []
    for m in st.session_state.get("messages", [])[:-1]:  # the last one is the new question
        kind = m.get("kind")
        if m["role"] == "user" and m.get("content"):
            turns.append({"role": "user", "text": str(m["content"])[:1500]})
        elif m["role"] == "assistant" and kind in (None, "notes") and m.get("content"):
            turns.append({"role": "assistant", "text": str(m["content"])[:1500]})
    return turns[-limit:]


def ask(question: str) -> None:
    """Answer a question from the notes; the user message is already shown.

    The documents this chat is about (just attached, or cited in the last answer) and the
    last few messages go along, so follow-ups like "explain the second one" work.
    """
    meta: dict[str, Any] = {"sources": [], "status": "answered"}
    with st.chat_message("assistant", avatar=BOT_AVATAR):
        try:
            events = get_client().ask_stream(
                current_token() or "",
                question,
                end_user_ip(),
                focus=list(st.session_state.get("focus", [])),
                history=recent_history(),
            )
            text = _stream_into_bubble(events, meta, "Searching your notes…")
        except ApiError as err:
            _api_failure(err)
            return
        if meta.get("error"):
            _error_message(meta["error"])
            return
        status = str(meta.get("status", "answered"))
        sources = meta["sources"] if status == "answered" else []
        render_answer_footer(status, sources)
    st.session_state.messages.append(
        {"role": "assistant", "content": text, "sources": sources, "status": status}
    )
    cited = list(dict.fromkeys(str(s["doc_id"]) for s in sources if s.get("doc_id")))
    if cited:  # the conversation is now about what this answer used
        st.session_state.focus = cited


def make_notes(doc_ids: list[str]) -> None:
    """Study notes for each document, one after another (one AI request each, cached)."""
    for doc_id in doc_ids:
        meta: dict[str, Any] = {"sources": [], "status": "answered", "notes": {}}
        with st.chat_message("assistant", avatar=BOT_AVATAR):
            try:
                events = get_client().notes_stream(current_token() or "", doc_id, end_user_ip())
                text = _stream_into_bubble(events, meta, "Reading the document and writing notes…")
            except ApiError as err:
                _api_failure(err)
                return
            if meta.get("error"):
                _error_message(meta["error"])
                return
            message = {
                "role": "assistant",
                "kind": "notes",
                "content": text,
                "notes": meta.get("notes", {}),
            }
            render_notes_footer(message, f"live_{doc_id[:8]}")
        st.session_state.messages.append(message)
    st.session_state.focus = list(doc_ids)


def attach(files: list[Any]) -> list[str]:
    """Add attached PDFs to the library inside an assistant bubble; returns their ids."""
    added: list[str] = []
    lines: list[str] = []
    token = current_token() or ""
    with (
        st.chat_message("assistant", avatar=BOT_AVATAR),
        st.status(
            f"Adding {plural(len(files), 'PDF')} to your library… "
            "(pages that are pictures take a few seconds to read)"
        ) as box,
    ):
        for f in files:
            try:
                result = get_client().ingest(token, f.name, f.getvalue(), end_user_ip())
            except ApiError as err:
                handle_api_error(err)
                lines.append(f"✕ **{f.name}**: {err}")
                st.markdown(lines[-1])
                continue
            added.append(str(result["doc_id"]))
            note = (
                "already in your library"
                if result["status"] == "skipped"
                else f"{plural(int(result['num_pages']), 'page')}, ready"
            )
            if int(result.get("pages_read") or 0):
                note += f" · read {plural(int(result['pages_read']), 'picture page')} with AI"
            if int(result.get("pages_unread") or 0):
                note += (
                    f" · {plural(int(result['pages_unread']), 'picture page')} couldn't be "
                    "read right now"
                )
            lines.append(f"✓ **{result['filename']}**: {note}")
            st.markdown(lines[-1])
        failed = len(files) - len(added)
        box.update(
            label=(
                f"Added {plural(len(added), 'PDF')}"
                if not failed
                else f"Added {len(added)} of {len(files)}"
            ),
            state="complete" if not failed else "error",
            expanded=bool(failed),
        )
    cached_documents.clear()
    refresh_study_caches()
    content = "\n".join(f"- {line}" for line in lines)
    if added:
        content += "\n\nAsk a question about it, or make study notes:"
    st.session_state.messages.append(
        {"role": "assistant", "kind": "upload", "content": content, "doc_ids": added}
    )
    if added:
        st.session_state.focus = added
    return added


def local_reply(content: str) -> None:
    """An assistant message the app writes itself (no AI call)."""
    with st.chat_message("assistant", avatar=BOT_AVATAR):
        st.markdown(content)
    st.session_state.messages.append({"role": "assistant", "kind": "info", "content": content})


def handle_submit(text: str, files: list[Any], docs: list[dict[str, Any]]) -> None:
    """A message from the chat box: attachments first, then notes or a question."""
    user_msg = {"role": "user", "content": text, "files": [f.name for f in files]}
    st.session_state.messages.append(user_msg)
    render_message(user_msg, f"m{len(st.session_state.messages)}", latest=False)

    added = attach(files) if files else []
    if files and added:
        docs = docs + [
            {"doc_id": d, "filename": f.name} for d, f in zip(added, files, strict=False)
        ]
    if not text:
        if added:  # no question: offer notes for what was just added
            st.session_state.messages[-1]["actions"] = notes_actions(docs, added)
            st.rerun()
        return
    # Answer locally when there is nothing to answer from (BUG-049): no search, no AI
    # request, no guest prompt used, and no misleading "Not found in your notes".
    if files and not added:
        local_reply(
            "I couldn't add the attached file, so I didn't answer yet. Check that it is a "
            "PDF that opens normally and attach it again."
        )
        return
    if not docs:
        local_reply(
            "Your library is empty, so there is nothing to answer from yet. Click **+** in "
            "the message box to attach a PDF, then ask again."
        )
        return
    intent = resolve_notes(text, docs, st.session_state.get("focus", []))
    if intent is None:
        ask(text)
    elif intent.ambiguous:
        with st.chat_message("assistant", avatar=BOT_AVATAR):
            st.markdown("Which document should I make notes on?")
        st.session_state.messages.append(
            {
                "role": "assistant",
                "kind": "choose",
                "content": "Which document should I make notes on?",
                "actions": notes_actions(docs, intent.doc_ids),
            }
        )
        st.rerun()
    else:
        make_notes(intent.doc_ids)
    cached_usage.clear()
    refresh_study_caches()
    st.rerun()  # redraw so the header, streak and sidebar show the new counts


def run_pending(docs: list[dict[str, Any]]) -> None:
    """A button asked for notes (quick start, document menu, follow-up)."""
    pending = st.session_state.pop("pending", None)
    if not pending:
        return
    names = {str(d["doc_id"]): str(d["filename"]) for d in docs}
    doc_ids = [d for d in pending["doc_ids"] if d in names]
    if not doc_ids:
        return
    label = pending.get("label") or f"Make notes on {names[doc_ids[0]]}"
    if label.startswith("Notes: "):
        label = "Make notes on " + label.removeprefix("Notes: ")
    user_msg = {"role": "user", "content": label}
    st.session_state.messages.append(user_msg)
    render_message(user_msg, f"m{len(st.session_state.messages)}", latest=False)
    make_notes(doc_ids)
    cached_usage.clear()
    refresh_study_caches()
    st.rerun()  # redraw so the header, streak and sidebar show the new counts


# --------------------------------------------------------------------------- page
def main() -> None:
    """Page entry point."""
    password_gate()
    st.logo(str(LOGO), size="large")

    if settings.app_mode == "api" and not api_is_up():
        header(None, None)
        st.error(
            f"The API at {settings.api_base_url} is not reachable. "
            "Start it with `make api` (or see the README).",
            icon=":material/cloud_off:",
        )
        st.stop()

    google_bridge()
    token = current_token()
    if not token or st.session_state.get("view") == "auth":
        auth_screen(guest_token=token)
        return

    try:
        me: dict[str, Any] | None = cached_me(token, end_user_ip())
        docs = cached_documents(token)
    except ApiError as err:
        handle_api_error(err)
        st.warning(f"Could not load your library: {err}", icon=":material/error:")
        me, docs = None, []
    try:
        usage: dict[str, Any] | None = cached_usage()
    except ApiError:
        usage = None

    if flash := st.session_state.pop("flash", None):
        st.toast(flash, icon=":material/check_circle:")
    if failed := st.session_state.pop("delete_error", None):
        st.toast(failed, icon=":material/error:")
    sidebar(docs, usage, me)
    if quiz_doc := st.session_state.pop("pending_quiz", None):
        start_quiz(str(quiz_doc))
    view = st.session_state.get("view", "chat")
    if view == "profile" and me and not me["user"]["is_guest"]:
        profile_page(me)
        return
    if view == "quiz" and st.session_state.get("quiz"):
        quiz_page()
        return
    if view == "progress":
        progress_page(me)
        return

    st.session_state.setdefault("messages", [])
    header_slot = st.empty()  # drawn after the progress panel knows whether indexing runs
    indexing_panel(token)
    with header_slot.container():
        header(docs, me)

    messages = st.session_state.messages
    if not messages and "pending" not in st.session_state:
        welcome(docs, me)
    for i, message in enumerate(messages):
        render_message(message, f"m{i}", latest=i == len(messages) - 1)
    run_pending(docs)

    value = st.chat_input(
        "Ask a question, or attach PDFs with +",
        max_chars=settings.max_question_chars,
        accept_file="multiple",
        file_type=["pdf"],
        max_upload_size=settings.max_upload_mb,
    )
    if value:
        text = (getattr(value, "text", None) or "").strip()
        files = list(getattr(value, "files", None) or [])
        if text or files:
            handle_submit(text, files, docs)


main()
