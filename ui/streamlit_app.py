"""Study Notes Assistant: Streamlit UI.

Run:  streamlit run ui/streamlit_app.py

- API mode: talks only to the FastAPI backend (X-API-Key added server-side, never sent to
  the browser). Embedded mode (APP_MODE=embedded, for Streamlit Community Cloud): runs the
  same pipeline in-process through ``ui.local_backend.LocalBackend``.
- Streams answers, shows expandable sources (file + page), usage in the sidebar.
- Responsive: works from small phones to wide desktop screens.
- Optional password gate (UI_PASSWORD) for public deployments.
"""

from __future__ import annotations

import hmac
import ipaddress
import os
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from ui.api_client import ApiClient, ApiError  # noqa: E402

if TYPE_CHECKING:  # pragma: no cover
    from ui.local_backend import LocalBackend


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
    page_icon="📚",
    layout="centered",
    initial_sidebar_state="auto",  # collapsed on phones, open on desktop
    menu_items={"About": "Ask questions about your own course PDFs, with cited answers."},
)

# --------------------------------------------------------------------------- responsive CSS
st.html(
    """
<style>
/* Readable line length on desktop, more room on very wide screens. */
[data-testid="stMainBlockContainer"] { max-width: 860px; padding-top: 2.5rem; }
@media (min-width: 1400px) { [data-testid="stMainBlockContainer"] { max-width: 980px; } }

/* Long file names, URLs and formulas must wrap instead of forcing horizontal scroll. */
[data-testid="stChatMessage"], [data-testid="stExpander"], [data-testid="stSidebar"] {
  overflow-wrap: anywhere; word-break: break-word;
}
[data-testid="stChatMessage"] pre, [data-testid="stChatMessage"] table {
  max-width: 100%; overflow-x: auto; display: block;
}
img, video, iframe { max-width: 100%; height: auto; }

.sna-source { font-size: 0.9rem; line-height: 1.45; margin-bottom: 0.6rem; }
.sna-source .sna-meta { font-weight: 600; }
.sna-source .sna-snippet { opacity: 0.8; }

/* Phones and small tablets. */
@media (max-width: 640px) {
  /* Keep the top padding: Streamlit's header is fixed and would cover the title (BUG-009). */
  [data-testid="stMainBlockContainer"] { padding: 3.75rem 0.75rem 6rem 0.75rem; }
  h1 { font-size: 1.55rem !important; }
  [data-testid="stChatMessage"] { padding: 0.5rem 0.25rem; }
  [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"],
  [data-testid="stSidebar"] button { width: 100%; }
  .sna-source { font-size: 0.85rem; }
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


# --------------------------------------------------------------------------- password gate
def password_gate() -> None:
    """Stop the script until the correct UI_PASSWORD is entered (if one is configured)."""
    if settings.ui_password is None or st.session_state.get("authenticated"):
        return
    expected = settings.ui_password.get_secret_value()
    st.title("📚 Study Notes Assistant")
    locked_until = st.session_state.get("locked_until", 0.0)
    if time.time() < locked_until:
        st.error(f"Too many attempts. Try again in {int(locked_until - time.time()) + 1} s.")
        st.stop()
    with st.form("login", border=True):
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in", type="primary", use_container_width=True)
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
        st.error("Wrong password.")
    st.stop()


# --------------------------------------------------------------------------- rendering
def render_sources(sources: list[dict[str, Any]]) -> None:
    """Expandable source list: file + page + snippet."""
    if not sources:
        return
    label = f"Sources ({len(sources)})"
    with st.expander(label, expanded=False):
        for s in sources:
            snippet = str(s.get("snippet", "")).replace("<", "&lt;").replace(">", "&gt;")
            file = str(s.get("file", "")).replace("<", "&lt;")
            st.html(
                f'<div class="sna-source"><span class="sna-meta">[{s["n"]}] {file}, '
                f'page {s["page"]}</span><br><span class="sna-snippet">{snippet}</span></div>'
            )


def render_message(message: dict[str, Any]) -> None:
    """Draw one chat message from history."""
    with st.chat_message(message["role"], avatar="🧑‍🎓" if message["role"] == "user" else "📚"):
        if message.get("kind") == "error":
            st.warning(message["content"])
            return
        st.markdown(message["content"])
        if message.get("cached"):
            st.badge("from cache · no quota used", icon="⚡", color="green")
        render_sources(message.get("sources", []))


def sidebar() -> None:
    """Upload, documents and usage."""
    client = get_client()
    with st.sidebar:
        st.subheader("Your notes")
        files = st.file_uploader(
            "Upload course PDFs",
            type=["pdf"],
            accept_multiple_files=True,
            help=f"PDF only, up to {settings.max_upload_mb} MB and {settings.max_pdf_pages} pages.",
        )
        if files and st.button("Add to my notes", type="primary", use_container_width=True):
            with st.status("Processing PDFs...", expanded=True) as status:
                ok = 0
                for f in files:
                    try:
                        result = client.ingest(f.name, f.getvalue(), end_user_ip())
                        if result["status"] == "skipped":
                            st.write(f"✅ {result['filename']}: already in your notes")
                        else:
                            st.write(
                                f"✅ {result['filename']}: {result['num_pages']} pages, "
                                "searchable now"
                            )
                        ok += 1
                    except ApiError as err:
                        st.write(f"❌ {f.name}: {err}")
                status.update(
                    label=f"Done: {ok}/{len(files)} file(s) added",
                    state="complete" if ok == len(files) else "error",
                )
            cached_documents.clear()

        indexing_panel()

        try:
            docs = cached_documents()
        except ApiError as err:
            st.caption(f"Could not load documents: {err}")
            docs = []
        if docs:
            with st.expander(f"📄 {len(docs)} document(s)", expanded=False):
                for d in docs:
                    st.caption(f"**{d['filename']}** · {d['num_pages']} pages")
        else:
            st.caption("No notes yet. Upload a PDF to get started.")

        st.divider()
        st.subheader("Gemini usage today")
        try:
            usage = cached_usage()
            used, limit = usage["requests_used"], max(1, usage["requests_limit"])
            st.progress(min(1.0, used / limit), text=f"{used} / {limit} requests")
            col1, col2 = st.columns(2)
            col1.metric("Remaining", usage["requests_remaining"])
            col2.metric("Cache hits", usage["cache_hits"])
            st.caption(
                f"Embeddings: {usage['embed_requests_used']} / {usage['embed_requests_limit']}"
                f" requests · `{usage['embedding_model']}`"
            )
            st.caption(f"Resets at **{usage['reset_at_display']}** · model `{usage['model']}`")
        except ApiError as err:
            st.caption(f"Usage unavailable: {err}")
        if st.button("Refresh", use_container_width=True):
            cached_usage.clear()
            cached_documents.clear()
            st.rerun()
        if st.session_state.get("messages") and st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()


def _job_line(job: dict[str, Any]) -> None:
    name = str(job["filename"])
    if job["state"] in ("queued", "indexing"):
        st.progress(
            int(job["percent"]) / 100,
            text=f"🔎 {name}: building full search… {job['percent']}%",
        )
    elif job["state"] == "paused":
        st.info(f"⏸️ {name}: {job['message']}", icon=None)
    elif job["state"] == "failed":
        st.warning(f"{name}: {job['message']}")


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
        st.rerun()  # finished (or paused): one full rerun stops the polling


def indexing_panel() -> None:
    """Progress of background indexing. Polls only while a job is actually running."""
    try:
        status = get_client().indexing()
    except ApiError:
        return
    if any(j["state"] in ("queued", "indexing") for j in status["jobs"]):
        st.caption("Keyword search already works; meaning-based search is being built.")
        _live_progress()
    else:
        for job in status["jobs"]:
            if job["state"] in ("paused", "failed"):
                _job_line(job)


def answer_stream(question: str, meta: dict[str, Any]) -> Iterator[str]:
    """Yield answer text for st.write_stream; collect sources/status into ``meta``."""
    for event in get_client().ask_stream(question, end_user_ip()):
        kind = event.get("type")
        if kind == "sources":
            meta["sources"] = event["sources"]
        elif kind == "delta":
            yield event["text"]
        elif kind == "done":
            meta.update(status=event["status"], cached=event["cached"], sources=event["sources"])
        elif kind == "error":
            meta.update(error=event.get("message", "Something went wrong."), status="error")


def ask(question: str) -> None:
    """Send a question, stream the answer, store it in history."""
    st.session_state.messages.append({"role": "user", "content": question})
    render_message(st.session_state.messages[-1])
    meta: dict[str, Any] = {"sources": [], "cached": False, "status": "answered"}
    with st.chat_message("assistant", avatar="📚"):
        try:
            with st.spinner("Searching your notes..."):
                stream = answer_stream(question, meta)
                first = next(stream, None)  # keep the spinner until the first token arrives
            text = st.write_stream(_prepend(first, stream)) if first is not None else ""
        except ApiError as err:
            st.warning(str(err))
            st.session_state.messages.append(
                {"role": "assistant", "content": str(err), "kind": "error"}
            )
            return
        if meta.get("error"):
            st.warning(meta["error"])
            st.session_state.messages.append(
                {"role": "assistant", "content": meta["error"], "kind": "error"}
            )
            return
        if meta.get("cached"):
            st.badge("from cache · no quota used", icon="⚡", color="green")
        sources = meta["sources"] if meta.get("status") == "answered" else []
        render_sources(sources)
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": text if isinstance(text, str) else "".join(map(str, text)),
            "sources": sources,
            "cached": meta.get("cached", False),
        }
    )
    cached_usage.clear()  # usage changed


def _prepend(first: str, rest: Iterator[str]) -> Iterator[str]:
    yield first
    yield from rest


# --------------------------------------------------------------------------- page
def main() -> None:
    """Page entry point."""
    password_gate()
    st.title("📚 Study Notes Assistant")
    st.caption("Ask about your uploaded course notes. Answers cite the file and page.")

    if settings.app_mode == "api" and not api_is_up():
        st.error(
            f"The API at {settings.api_base_url} is not reachable. "
            "Start it with `make api` (or see the README)."
        )
        st.stop()

    sidebar()
    st.session_state.setdefault("messages", [])
    for message in st.session_state.messages:
        render_message(message)

    question = st.chat_input(
        "Ask a question about your notes...", max_chars=settings.max_question_chars
    )
    if question:
        ask(question)


main()
