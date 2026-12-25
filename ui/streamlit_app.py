"""Study Notes Assistant: Streamlit UI.

Run:  streamlit run ui/streamlit_app.py

- API mode: talks only to the FastAPI backend (X-API-Key added server-side, never sent to
  the browser). Embedded mode (APP_MODE=embedded, for Streamlit Community Cloud): runs the
  same pipeline in-process through ``ui.local_backend.LocalBackend``.
- Streams answers with citation chips and source cards (file + page), live indexing
  progress, usage in the sidebar.
- Responsive: works from small phones to wide desktop screens, light and dark themes.
- Optional password gate (UI_PASSWORD) for public deployments.
"""

from __future__ import annotations

import base64
import hmac
import html
import ipaddress
import os
import sys
import time
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from ui.api_client import ApiClient, ApiError  # noqa: E402
from ui.intents import resolve_notes  # noqa: E402

if TYPE_CHECKING:  # pragma: no cover
    from ui.local_backend import LocalBackend

LOGO = ROOT / "ui" / "assets" / "logo.svg"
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
    return copied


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
# Colours are translucent or inherited, so every rule reads well in light AND dark themes.
st.html(
    """
<style>
:root { --sna-accent: #6366F1; --sna-line: rgba(128,128,128,.22); }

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
  box-shadow: 0 6px 18px rgba(99,102,241,.28); }
.sna-hero h1 { font-size: 1.6rem; line-height: 1.2; margin: 0; padding: 0; }
.sna-hero p { margin: .15rem 0 0; opacity: .72; font-size: .95rem; }
.sna-chips { display: flex; flex-wrap: wrap; gap: .4rem; margin: .5rem 0 1.1rem; }
.sna-chip { display: inline-flex; align-items: center; gap: .35rem; font-size: .78rem;
  padding: .18rem .6rem; border: 1px solid var(--sna-line); border-radius: 999px;
  opacity: .9; white-space: nowrap; }
.sna-dot { width: 7px; height: 7px; border-radius: 50%; background: #22C55E; }
.sna-dot.busy { background: #F59E0B; }

/* Welcome cards */
.sna-steps { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
  gap: .75rem; margin: .4rem 0 1rem; }
.sna-step { border: 1px solid var(--sna-line); border-radius: 14px; padding: .95rem 1rem;
  background: rgba(99,102,241,.045); }
.sna-step .n { display: inline-grid; place-items: center; width: 24px; height: 24px;
  border-radius: 8px; font-size: .78rem; font-weight: 700; color: #fff;
  background: linear-gradient(135deg, #6366F1, #8B5CF6); margin-bottom: .5rem; }
.sna-step > b { display: block; font-size: .95rem; margin-bottom: .2rem; }
.sna-step span { font-size: .86rem; opacity: .75; line-height: 1.45; }
.sna-key { display: inline-grid; place-items: center; min-width: 1.35em; height: 1.35em;
  padding: 0 .3em; border: 1px solid var(--sna-line); border-radius: 6px; font-weight: 700;
  line-height: 1; vertical-align: .05em; }
/* Answers and notes: headings sized for a chat bubble, not a page. */
[data-testid="stChatMessage"] h1 { font-size: 1.35rem; margin: .4rem 0 .5rem; }
[data-testid="stChatMessage"] h2 { font-size: 1.15rem; margin: 1rem 0 .4rem; }
[data-testid="stChatMessage"] h3 { font-size: 1.02rem; margin: .8rem 0 .3rem; }
[data-testid="stChatMessage"] h4 { font-size: .95rem; }
.sna-empty { text-align: center; border: 1.5px dashed var(--sna-line); border-radius: 16px;
  padding: 1.6rem 1rem 1.1rem; margin: .5rem 0 .75rem; }
.sna-empty b { font-size: 1.05rem; } .sna-empty p { opacity: .72; margin: .3rem 0 0; }

/* Citations under an answer, and source cards */
.sna-cites { display: flex; flex-wrap: wrap; gap: .35rem; margin: .35rem 0 .15rem; }
.sna-cite { font-size: .76rem; padding: .12rem .55rem; border-radius: 999px;
  background: rgba(99,102,241,.12); border: 1px solid rgba(99,102,241,.25); }
.sna-src { border: 1px solid var(--sna-line); border-left: 3px solid var(--sna-accent);
  border-radius: 10px; padding: .6rem .8rem; margin-bottom: .55rem;
  background: rgba(99,102,241,.04); }
.sna-src-head { display: flex; flex-wrap: wrap; align-items: center; gap: .45rem;
  font-size: .86rem; font-weight: 600; margin-bottom: .3rem; }
.sna-num { display: inline-grid; place-items: center; min-width: 20px; height: 20px;
  border-radius: 6px; font-size: .72rem; color: #fff; background: var(--sna-accent); }
.sna-page { font-weight: 500; font-size: .74rem; padding: .05rem .45rem; border-radius: 6px;
  border: 1px solid var(--sna-line); opacity: .85; }
.sna-snip { font-size: .86rem; line-height: 1.5; opacity: .8; }

/* Sidebar */
.sna-side-title { font-size: .72rem; font-weight: 700; letter-spacing: .08em;
  text-transform: uppercase; opacity: .6; margin: .35rem 0 .1rem; }
.sna-doc { display: flex; gap: .55rem; align-items: flex-start; padding: .45rem 0;
  border-bottom: 1px solid var(--sna-line); font-size: .86rem; }
.sna-doc:last-child { border-bottom: 0; }
.sna-doc .ic { flex: none; width: 26px; height: 30px; border-radius: 5px; font-size: .55rem;
  font-weight: 700; display: grid; place-items: center; color: #fff; background: #EF4444; }
.sna-doc small { display: block; opacity: .65; font-size: .76rem; }
.sna-doc-name { font-size: .86rem; line-height: 1.3; }
.sna-doc-name small { display: block; opacity: .65; font-size: .74rem; }
.sna-files { display: flex; flex-wrap: wrap; gap: .35rem; margin-top: .4rem; }
.sna-file { display: inline-flex; align-items: center; gap: .35rem; font-size: .78rem;
  padding: .2rem .55rem .2rem .25rem; border: 1px solid var(--sna-line); border-radius: 8px; }
.sna-file b { font-size: .55rem; color: #fff; background: #EF4444; border-radius: 4px;
  padding: .15rem .3rem; }
.sna-foot { font-size: .74rem; opacity: .55; margin-top: .75rem; line-height: 1.45; }

/* Sign-in card */
.st-key-login { max-width: 420px; margin: 9vh auto 0; }
.sna-login-head { text-align: center; margin-bottom: .6rem; }
.sna-login-head img { width: 54px; height: 54px; border-radius: 14px;
  box-shadow: 0 8px 22px rgba(99,102,241,.3); }
.sna-login-head h2 { font-size: 1.35rem; margin: .7rem 0 .2rem; padding: 0; }
.sna-login-head p { opacity: .7; font-size: .9rem; margin: 0; }

/* Phones and small tablets. */
@media (max-width: 640px) {
  /* Keep the top padding: Streamlit's header is fixed and would cover the title (BUG-009). */
  [data-testid="stMainBlockContainer"] { padding: 4.25rem 0.75rem 1rem 0.75rem; }
  .sna-hero h1 { font-size: 1.3rem; } .sna-hero img { display: none; }  /* logo is in the top bar */
  .sna-hero p { font-size: .86rem; }
  [data-testid="stChatMessage"] { padding: 0.5rem 0.25rem; }
  [data-testid="stSidebar"] button { width: 100%; }
  .st-key-login { margin-top: 3vh; }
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
    """Usage changes after every question; a short TTL avoids an API call per rerun."""
    return get_client().usage()


@st.cache_data(ttl=60, show_spinner=False)
def cached_documents() -> list[dict[str, Any]]:
    """Document list; cleared explicitly after uploads."""
    return get_client().documents()


@st.cache_data(ttl=10, show_spinner=False)
def api_is_up() -> bool:
    """Health check, cached briefly so every rerun does not ping the API."""
    return get_client().health()


@st.cache_resource(show_spinner=False)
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
    """HTML-escape any value shown inside custom markup (file names, snippets)."""
    return html.escape(str(value), quote=True)


def short_date(iso: str) -> str:
    """``2026-12-25T18:00:00+00:00`` -> ``Dec 25`` in the display timezone."""
    try:
        when = datetime.fromisoformat(iso).astimezone(ZoneInfo(settings.display_timezone))
    except (ValueError, KeyError):
        return ""
    return when.strftime("%b %d").replace(" 0", " ")


# --------------------------------------------------------------------------- password gate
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
                "Sign in", type="primary", icon=":material/login:", use_container_width=True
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


# --------------------------------------------------------------------------- header
def header(docs: list[dict[str, Any]] | None, usage: dict[str, Any] | None) -> None:
    """Logo, title, tagline and status chips."""
    chips: list[str] = []
    if docs is not None:
        pages = sum(int(d.get("num_pages", 0)) for d in docs)
        chips.append(f"{len(docs)} document{'s' if len(docs) != 1 else ''}")
        if pages:
            chips.append(f"{pages:,} pages")
    if usage:
        chips.append(f"{usage['requests_remaining']} answers left today")
    busy = st.session_state.get("indexing_busy", False)
    status = (
        '<span class="sna-chip"><span class="sna-dot busy"></span>Building search…</span>'
        if busy
        else '<span class="sna-chip"><span class="sna-dot"></span>Ready</span>'
    )
    chip_html = "".join(f'<span class="sna-chip">{esc(c)}</span>' for c in chips)
    st.html(
        f'<div class="sna-hero"><img src="{logo_data_uri()}" alt="">'
        "<div><h1>Study Notes Assistant</h1>"
        "<p>Answers from your own course PDFs, with the file and page for every claim.</p>"
        f'</div></div><div class="sna-chips">{status}{chip_html}</div>'
    )


# --------------------------------------------------------------------------- rendering
def plural(n: int, word: str) -> str:
    """``1 file`` / ``3 files``."""
    return f"{n} {word}{'' if n == 1 else 's'}"


def file_chips(names: list[str]) -> None:
    """Attachment chips under a user message."""
    if names:
        chips = "".join(f'<span class="sna-file"><b>PDF</b>{esc(n)}</span>' for n in names)
        st.html(f'<div class="sna-files">{chips}</div>')


def render_citations(sources: list[dict[str, Any]]) -> None:
    """Compact chips (file · page) right under the answer, then expandable source cards."""
    if not sources:
        return
    seen: list[tuple[str, int]] = []
    for s in sources:
        pair = (str(s.get("file", "")), int(s.get("page", 0)))
        if pair not in seen:
            seen.append(pair)
    chips = "".join(f'<span class="sna-cite">{esc(f)} · p. {p}</span>' for f, p in seen[:6])
    st.html(f'<div class="sna-cites">{chips}</div>')
    with st.expander(f"Sources ({len(sources)})", icon=":material/menu_book:", expanded=False):
        cards = []
        for s in sources:
            cards.append(
                '<div class="sna-src"><div class="sna-src-head">'
                f'<span class="sna-num">{esc(s.get("n", ""))}</span>'
                f"<span>{esc(s.get('file', ''))}</span>"
                f'<span class="sna-page">page {esc(s.get("page", ""))}</span></div>'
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


def render_notes_footer(message: dict[str, Any], key: str) -> None:
    """Badge, coverage note and a download button under generated study notes."""
    info = message.get("notes", {})
    st.badge(f"Study notes · {info.get('file', '')}", icon=":material/edit_note:", color="violet")
    if info.get("truncated"):
        st.caption(
            f"This document is long: the notes cover pages {info.get('pages')} of "
            f"{info.get('total_pages')}."
        )
    stem = str(info.get("file", "notes")).rsplit(".", 1)[0] or "notes"
    st.download_button(
        "Download notes",
        data=message["content"],
        file_name=f"{stem} - notes.md",
        mime="text/markdown",
        icon=":material/download:",
        key=f"dl_{key}",
    )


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
        else:
            if message.get("content"):
                st.markdown(message["content"])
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


def welcome(docs: list[dict[str, Any]]) -> None:
    """First screen: how to start, and one-click notes for recent documents."""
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
        "<span>Every claim cites the file and page, so you can verify it.</span></div>"
        "</div>"
    )
    st.caption("Quick start: study notes for a recent document")
    cols = st.columns(min(len(docs), 3))
    for i, doc in enumerate(docs[:3]):
        if cols[i].button(
            str(doc["filename"]),
            icon=":material/edit_note:",
            key=f"quick_{doc['doc_id']}",
            use_container_width=True,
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


@st.fragment(run_every=2)
def _live_progress() -> None:
    """Re-runs every 2 s (only this fragment) while vectors are being built."""
    try:
        status = get_client().indexing()
    except ApiError:
        return
    for job in status["jobs"]:
        _job_line(job)
    running = [j for j in status["jobs"] if j["state"] in ("queued", "indexing")]
    if not running:
        st.session_state.indexing_busy = False
        st.rerun()  # finished (or paused): one full rerun stops the polling


def indexing_panel() -> None:
    """Progress of background indexing. Polls only while a job is actually running."""
    try:
        status = get_client().indexing()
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
            _live_progress()
    else:
        for job in status["jobs"]:
            if job["state"] in ("paused", "failed"):
                _job_line(job)


# --------------------------------------------------------------------------- sidebar
def _request_delete(doc_id: str) -> None:
    """Menu callback: ask for confirmation in the library row (no deletion yet)."""
    st.session_state.delete_request = doc_id


def _cancel_delete() -> None:
    st.session_state.pop("delete_request", None)


def confirm_delete(doc: dict[str, Any]) -> None:
    """Inline confirmation that replaces the row's menu (BUG-027).

    Deleting needs two deliberate actions, ticking the box and clicking the button,
    and the request must still be for this document. A menu left open cannot
    overlap it, because the menu is not drawn while the confirmation shows.
    """
    doc_id = str(doc["doc_id"])
    with st.container(border=True, key=f"confirm_box_{doc_id}"):
        st.markdown(f"**Delete {esc(str(doc['filename']))}?**")
        st.caption("The PDF and its search data are removed. You can upload it again later.")
        sure = st.checkbox("Yes, delete this file", key=f"sure_{doc_id}")
        col1, col2 = st.columns(2)
        col1.button(
            "Cancel", key=f"cancel_del_{doc_id}", use_container_width=True, on_click=_cancel_delete
        )
        confirmed = col2.button(
            "Delete",
            type="primary",
            icon=":material/delete:",
            key=f"confirm_del_{doc_id}",
            disabled=not sure,
            use_container_width=True,
        )
    if not (confirmed and sure and st.session_state.get("delete_request") == doc_id):
        return
    st.session_state.pop("delete_request", None)
    try:
        get_client().delete_document(doc_id, end_user_ip())
    except ApiError as err:
        st.error(str(err), icon=":material/error:")
        return
    cached_documents.clear()
    cached_usage.clear()
    st.session_state.focus = [d for d in st.session_state.get("focus", []) if d != doc_id]
    st.session_state.flash = f"Deleted {doc['filename']}"
    st.rerun()


def document_row(doc: dict[str, Any]) -> None:
    """One library entry with a menu (make notes, delete), or its delete confirmation."""
    doc_id = str(doc["doc_id"])
    info, menu = st.columns([6, 1], vertical_alignment="center")
    info.html(
        f'<div class="sna-doc"><div class="ic">PDF</div><div class="sna-doc-name">'
        f"{esc(doc['filename'])}<small>{plural(int(doc['num_pages']), 'page')} · added "
        f"{esc(short_date(str(doc.get('ingested_at', ''))))}</small></div></div>"
    )
    if st.session_state.get("delete_request") == doc_id:
        confirm_delete(doc)
        return
    with menu.popover("", icon=":material/more_vert:", help="Actions"):
        if st.button(
            "Make notes",
            icon=":material/edit_note:",
            key=f"n_{doc_id}",
            use_container_width=True,
        ):
            st.session_state.pending = {
                "doc_ids": [doc_id],
                "label": f"Make notes on {doc['filename']}",
            }
            st.rerun()
        st.button(
            "Delete",
            icon=":material/delete:",
            key=f"d_{doc_id}",
            use_container_width=True,
            on_click=_request_delete,
            args=(doc_id,),
        )


def sidebar(docs: list[dict[str, Any]], usage: dict[str, Any] | None) -> None:
    """New chat, the library (with per-document actions) and today's usage."""
    with st.sidebar:
        if st.button(
            "New chat",
            icon=":material/add_comment:",
            use_container_width=True,
            disabled=not st.session_state.get("messages"),
        ):
            st.session_state.messages = []
            st.session_state.focus = []
            st.rerun()

        title = f"Library · {len(docs)}" if docs else "Library"
        st.html(f'<div class="sna-side-title" style="margin-top:.9rem">{title}</div>')
        if docs:
            for doc in docs:
                document_row(doc)
        else:
            st.caption("No documents yet. Attach PDFs with **+** in the message box.")

        st.html('<div class="sna-side-title" style="margin-top:1rem">Today&rsquo;s usage</div>')
        if usage:
            used, limit = usage["requests_used"], max(1, usage["requests_limit"])
            st.metric("AI answers left today", usage["requests_remaining"])
            st.progress(min(1.0, used / limit), text=f"{used} of {limit} used")
            e_used, e_limit = usage["embed_requests_used"], max(1, usage["embed_requests_limit"])
            st.progress(
                min(1.0, e_used / e_limit), text=f"Uploads & search · {e_used} of {e_limit}"
            )
            st.caption(f":material/schedule: Resets {usage['reset_at_display']}")
        else:
            st.caption("Usage is unavailable right now.")
        st.html(
            '<div class="sna-foot">Answers use only your uploaded notes. Notes are processed '
            "by an AI service, so please don't upload confidential material.</div>"
        )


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
    return text if isinstance(text, str) else "".join(map(str, text))


def _error_message(text: str) -> None:
    st.warning(text, icon=":material/error:")
    st.session_state.messages.append({"role": "assistant", "content": text, "kind": "error"})


def ask(question: str) -> None:
    """Answer a question from the notes; the user message is already shown."""
    meta: dict[str, Any] = {"sources": [], "status": "answered"}
    with st.chat_message("assistant", avatar=BOT_AVATAR):
        try:
            text = _stream_into_bubble(
                get_client().ask_stream(question, end_user_ip()), meta, "Searching your notes…"
            )
        except ApiError as err:
            _error_message(str(err))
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


def make_notes(doc_ids: list[str]) -> None:
    """Study notes for each document, one after another (one AI request each, cached)."""
    for doc_id in doc_ids:
        meta: dict[str, Any] = {"sources": [], "status": "answered", "notes": {}}
        with st.chat_message("assistant", avatar=BOT_AVATAR):
            try:
                text = _stream_into_bubble(
                    get_client().notes_stream(doc_id, end_user_ip()),
                    meta,
                    "Reading the document and writing notes…",
                )
            except ApiError as err:
                _error_message(str(err))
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
    with (
        st.chat_message("assistant", avatar=BOT_AVATAR),
        st.status(f"Adding {plural(len(files), 'PDF')} to your library…") as box,
    ):
        for f in files:
            try:
                result = get_client().ingest(f.name, f.getvalue(), end_user_ip())
            except ApiError as err:
                lines.append(f"✕ **{f.name}**: {err}")
                st.markdown(lines[-1])
                continue
            added.append(str(result["doc_id"]))
            note = (
                "already in your library"
                if result["status"] == "skipped"
                else f"{plural(int(result['num_pages']), 'page')}, ready"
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
    content = "\n".join(f"- {line}" for line in lines)
    if added:
        content += "\n\nAsk a question about it, or make study notes:"
    st.session_state.messages.append(
        {"role": "assistant", "kind": "upload", "content": content, "doc_ids": added}
    )
    if added:
        st.session_state.focus = added
    return added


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
    st.rerun()  # redraw so the header and sidebar show the new usage counts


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
    st.rerun()  # redraw so the header and sidebar show the new usage counts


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

    try:
        docs = cached_documents()
    except ApiError as err:
        st.warning(f"Could not load your library: {err}", icon=":material/error:")
        docs = []
    try:
        usage: dict[str, Any] | None = cached_usage()
    except ApiError:
        usage = None

    st.session_state.setdefault("messages", [])
    header_slot = st.empty()  # drawn after the progress panel knows whether indexing runs
    indexing_panel()
    with header_slot.container():
        header(docs, usage)
    sidebar(docs, usage)
    if flash := st.session_state.pop("flash", None):
        st.toast(flash, icon=":material/check_circle:")

    messages = st.session_state.messages
    if not messages and "pending" not in st.session_state:
        welcome(docs)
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
