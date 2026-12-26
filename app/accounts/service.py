"""User accounts, guest sessions, per-user libraries and study activity.

Everything lives in the app's one database (SQLite locally, Postgres in the cloud), next
to the document registry:

- ``users``: accounts (username + Argon2id hash) and short-lived guests (no password).
- ``sessions``: only the SHA-256 of each session token is stored, so a database leak does
  not hand out usable sessions. Absolute and idle expiry; sign-out deletes the row.
- ``user_documents``: which documents each user has in their library. Documents are
  content-addressed (sha256), so two users uploading the same PDF share its chunks,
  vectors and cached notes, and the second upload costs no AI quota.
- ``activity``: per-user, per-day counts that the study streak is computed from.
- ``auth_events``: timestamps for throttling (failed sign-ins, sign-ups, guest prompts).
  IP addresses are stored only as a keyed hash.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import time
import unicodedata
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from typing import Any, Literal
from zoneinfo import ZoneInfo, available_timezones

from app.accounts.google import GoogleIdentity
from app.accounts.passwords import (
    DUMMY_HASH,
    hash_password,
    needs_rehash,
    normalize_username,
    password_problem,
    username_problem,
    verify_password,
)
from app.accounts.streak import compute_streak
from app.config import Settings
from app.db import Database
from app.logging_config import get_logger

log = get_logger(__name__)

ActivityKind = Literal["questions", "notes", "uploads"]
_DAY = 86_400.0
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\u200b-\u200f\u202a-\u202e\u2066-\u2069]")

_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS users (
        user_id       TEXT PRIMARY KEY,          -- random uuid4 hex
        username      TEXT UNIQUE,               -- lower case; NULL for guests
        display_name  TEXT NOT NULL,
        password_hash TEXT,                      -- Argon2id; NULL for guests
        kind          TEXT NOT NULL,             -- 'user' | 'guest'
        timezone      TEXT NOT NULL,
        daily_goal    INTEGER NOT NULL,
        created_at    TEXT NOT NULL              -- ISO-8601 UTC
    )""",
    "CREATE INDEX IF NOT EXISTS idx_users_kind ON users(kind, created_at)",
    """CREATE TABLE IF NOT EXISTS sessions (
        token_hash TEXT PRIMARY KEY,             -- sha256 of the token, never the token
        user_id    TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
        created_at {real} NOT NULL,
        last_seen  {real} NOT NULL,
        expires_at {real} NOT NULL
    )""",
    "CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id)",
    """CREATE TABLE IF NOT EXISTS user_documents (
        user_id  TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
        doc_id   TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
        filename TEXT NOT NULL,
        added_at TEXT NOT NULL,
        PRIMARY KEY (user_id, doc_id)
    )""",
    "CREATE INDEX IF NOT EXISTS idx_user_documents_doc ON user_documents(doc_id)",
    """CREATE TABLE IF NOT EXISTS activity (
        user_id   TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
        day       TEXT NOT NULL,                 -- YYYY-MM-DD in the user's timezone
        questions INTEGER NOT NULL DEFAULT 0,
        notes     INTEGER NOT NULL DEFAULT 0,
        uploads   INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (user_id, day)
    )""",
    """CREATE TABLE IF NOT EXISTS auth_events (
        kind TEXT NOT NULL,
        key  TEXT NOT NULL,
        at   {real} NOT NULL
    )""",
    "CREATE INDEX IF NOT EXISTS idx_auth_events ON auth_events(kind, key, at)",
    """CREATE TABLE IF NOT EXISTS identities (
        provider   TEXT NOT NULL,                -- 'google'
        subject    TEXT NOT NULL,                -- the provider's stable user id ("sub")
        user_id    TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
        email      TEXT NOT NULL,                -- shown on the profile; never used as a key
        created_at TEXT NOT NULL,
        PRIMARY KEY (provider, subject)
    )""",
    "CREATE INDEX IF NOT EXISTS idx_identities_user ON identities(user_id)",
)

# One fixed statement per activity column: no SQL text is ever built at runtime.
_ACTIVITY_SQL: dict[str, str] = {
    "questions": "INSERT INTO activity (user_id, day, questions) VALUES (?, ?, 1) "
    "ON CONFLICT (user_id, day) DO UPDATE SET questions = activity.questions + 1",
    "notes": "INSERT INTO activity (user_id, day, notes) VALUES (?, ?, 1) "
    "ON CONFLICT (user_id, day) DO UPDATE SET notes = activity.notes + 1",
    "uploads": "INSERT INTO activity (user_id, day, uploads) VALUES (?, ?, 1) "
    "ON CONFLICT (user_id, day) DO UPDATE SET uploads = activity.uploads + 1",
}
# A study day with no counted action (e.g. only focus time): the row's existence is the mark.
_MARK_ACTIVE_SQL = (
    "INSERT INTO activity (user_id, day) VALUES (?, ?) ON CONFLICT (user_id, day) DO NOTHING"
)
# Fully static SQL (no text is built at runtime); keep the two column lists in step.
_SELECT_USER = (
    "SELECT "
    "u.user_id, u.kind, u.username, u.display_name, u.timezone, u.daily_goal, u.created_at, "
    "CASE WHEN u.password_hash IS NULL THEN 0 ELSE 1 END AS has_password, "
    "(SELECT i.email FROM identities i WHERE i.user_id = u.user_id AND i.provider = 'google' "
    "ORDER BY i.created_at LIMIT 1) AS google_email "
    "FROM users u WHERE u.user_id = ?"
)
_SELECT_SESSION = (
    "SELECT s.last_seen, s.expires_at, "
    "u.user_id, u.kind, u.username, u.display_name, u.timezone, u.daily_goal, u.created_at, "
    "CASE WHEN u.password_hash IS NULL THEN 0 ELSE 1 END AS has_password, "
    "(SELECT i.email FROM identities i WHERE i.user_id = u.user_id AND i.provider = 'google' "
    "ORDER BY i.created_at LIMIT 1) AS google_email "
    "FROM sessions s JOIN users u ON u.user_id = s.user_id WHERE s.token_hash = ?"
)


class AccountError(Exception):
    """A user-facing account problem: safe message, HTTP-style status, optional retry."""

    def __init__(self, status: int, message: str, retry_after: int | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.retry_after = retry_after


@dataclass(frozen=True)
class Principal:
    """Who is making a request: a signed-in user or a guest."""

    user_id: str
    kind: str
    username: str | None
    display_name: str
    timezone: str
    daily_goal: int
    created_at: str
    has_password: bool = True
    google_email: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "has_password", bool(self.has_password))

    @property
    def is_guest(self) -> bool:
        """True for a guest session."""
        return self.kind == "guest"

    def public(self) -> dict[str, Any]:
        """Profile fields safe to show (there are no secrets in a Principal)."""
        return {**asdict(self), "is_guest": self.is_guest}


@lru_cache(maxsize=1)
def timezones() -> list[str]:
    """Every IANA timezone name, sorted (for the profile's picker)."""
    return sorted(z for z in available_timezones() if "/" in z and not z.startswith("Etc/"))


def clean_display_name(raw: str | None) -> str:
    """NFKC, no control characters, single spaces, at most 40 characters."""
    value = unicodedata.normalize("NFKC", raw or "")
    value = re.sub(r"\s+", " ", _CONTROL.sub("", value)).strip()
    return value[:40]


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class AccountService:
    """Accounts, sessions, guest limits, libraries and activity on one database."""

    def __init__(
        self, db: Database, settings: Settings, clock: Callable[[], float] = time.time
    ) -> None:
        self.db = db
        self.settings = settings
        self._clock = clock
        types = db.types()
        self.db.run_script([sql.format(**types) for sql in _SCHEMA])
        key = settings.app_api_key.get_secret_value() if settings.app_api_key else ""
        self._ip_secret = hashlib.sha256(b"ip-hash:" + key.encode("utf-8")).digest()

    # ------------------------------------------------------------------ helpers
    def _now_iso(self) -> str:
        return datetime.fromtimestamp(self._clock(), UTC).isoformat(timespec="seconds")

    def ip_key(self, ip: str | None) -> str | None:
        """A keyed hash of the visitor IP (None if unknown); the raw IP is never stored."""
        if not ip:
            return None
        digest = hmac.new(self._ip_secret, ip.encode("utf-8"), hashlib.sha256).hexdigest()
        return "ip:" + digest[:32]

    def _count(self, kind: str, key: str, window: float) -> tuple[int, float | None]:
        since = self._clock() - window
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*), MIN(at) FROM auth_events WHERE kind = ? AND key = ? AND at > ?",
                (kind, key, since),
            ).fetchone()
        return int(row[0]), (float(row[1]) if row[1] is not None else None)

    def _add_event(self, kind: str, *keys: str | None) -> None:
        rows = [(kind, key, self._clock()) for key in keys if key]
        if rows:
            with self.db.connect() as conn:
                conn.executemany("INSERT INTO auth_events (kind, key, at) VALUES (?, ?, ?)", rows)

    def _throttle(self, kind: str, key: str | None, limit: int, window: float, what: str) -> None:
        if not key:
            return
        count, oldest = self._count(kind, key, window)
        if count >= limit:
            retry = max(1, int((oldest or self._clock()) + window - self._clock()) + 1)
            minutes = max(1, (retry + 59) // 60)
            log.info("auth_throttled", kind=kind)
            raise AccountError(429, f"{what} Please try again in {minutes} min.", retry)

    def _new_session(self, user_id: str, ttl_hours: float) -> str:
        token = secrets.token_urlsafe(32)  # 256 bits from the OS CSPRNG
        now = self._clock()
        with self.db.connect() as conn:
            conn.execute(
                "INSERT INTO sessions (token_hash, user_id, created_at, last_seen, expires_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (_token_hash(token), user_id, now, now, now + ttl_hours * 3600),
            )
        return token

    def _principal(self, user_id: str) -> Principal:
        with self.db.connect() as conn:
            row = conn.execute(_SELECT_USER, (user_id,)).fetchone()
        if row is None:
            raise AccountError(401, "Please sign in again.")
        return Principal(**dict(row))

    def today(self, principal: Principal) -> date:
        """Today's date in the user's own timezone (study days follow it)."""
        return self._today(principal)

    def _today(self, principal: Principal) -> date:
        try:
            tz = ZoneInfo(principal.timezone)
        except Exception:  # a removed tz name must not break the app
            tz = ZoneInfo(self.settings.display_timezone)
        return datetime.fromtimestamp(self._clock(), tz).date()

    # ------------------------------------------------------------------ sign up / in / out
    def register(
        self, username: str, password: str, display_name: str | None = None, ip: str | None = None
    ) -> tuple[Principal, str]:
        """Create an account and sign it in. Returns the principal and a session token."""
        name = normalize_username(username)
        problem = username_problem(name) or password_problem(password, name)
        if problem:
            raise AccountError(400, problem)
        ip_key = self.ip_key(ip)
        self._throttle(
            "register",
            ip_key,
            self.settings.registrations_per_ip_day,
            _DAY,
            "Too many new accounts from this network today.",
        )
        user_id = uuid.uuid4().hex
        display = clean_display_name(display_name) or name
        try:
            with self.db.connect() as conn:
                conn.execute(
                    "INSERT INTO users (user_id, username, display_name, password_hash, kind, "
                    "timezone, daily_goal, created_at) VALUES (?, ?, ?, ?, 'user', ?, 5, ?)",
                    (
                        user_id,
                        name,
                        display,
                        hash_password(password),
                        self.settings.display_timezone,
                        self._now_iso(),
                    ),
                )
                self._adopt_legacy(conn, user_id)
        except self.db.integrity_errors as exc:
            raise AccountError(409, "That username is taken. Please pick another.") from exc
        self._add_event("register", ip_key)
        log.info("account_created")
        token = self._new_session(user_id, self.settings.session_ttl_hours)
        return self._principal(user_id), token

    def login(self, username: str, password: str, ip: str | None = None) -> tuple[Principal, str]:
        """Check a username and password; returns the principal and a new session token.

        Every failure gives the same message and takes the same time, whether or not the
        username exists. Repeated failures lock the username (and, more loosely, the IP).
        """
        name = normalize_username(username)
        user_key = "user:" + name
        ip_key = self.ip_key(ip)
        window = self.settings.login_lockout_minutes * 60.0
        limit = self.settings.login_max_failures
        what = "Too many sign-in attempts."
        self._throttle("login_fail", user_key, limit, window, what)
        self._throttle("login_fail", ip_key, limit * 4, window, what)
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT user_id, password_hash FROM users WHERE username = ? AND kind = 'user'",
                (name,),
            ).fetchone()
        stored = row["password_hash"] if row is not None else None
        if not verify_password(stored or DUMMY_HASH, password[:256]) or not stored:
            self._add_event("login_fail", user_key, ip_key)
            log.info("login_failed")
            raise AccountError(401, "Wrong username or password.")
        if needs_rehash(stored):
            with self.db.connect() as conn:
                conn.execute(
                    "UPDATE users SET password_hash = ? WHERE user_id = ?",
                    (hash_password(password), row["user_id"]),
                )
        with self.db.connect() as conn:  # a success clears this username's failures
            conn.execute(
                "DELETE FROM auth_events WHERE kind = 'login_fail' AND key = ?", (user_key,)
            )
        log.info("login_ok")
        token = self._new_session(row["user_id"], self.settings.session_ttl_hours)
        return self._principal(row["user_id"]), token

    def start_guest(self, ip: str | None = None) -> tuple[Principal, str]:
        """A temporary guest (no password); deleted with its data after ``guest_ttl_hours``."""
        ip_key = self.ip_key(ip)
        self._throttle("guest_start", ip_key, 20, _DAY, "Too many guest sessions today.")
        user_id = uuid.uuid4().hex
        with self.db.connect() as conn:
            conn.execute(
                "INSERT INTO users (user_id, username, display_name, password_hash, kind, "
                "timezone, daily_goal, created_at) "
                "VALUES (?, NULL, 'Guest', NULL, 'guest', ?, 5, ?)",
                (user_id, self.settings.display_timezone, self._now_iso()),
            )
        self._add_event("guest_start", ip_key)
        token = self._new_session(user_id, self.settings.guest_ttl_hours)
        return self._principal(user_id), token

    def _free_username(self, conn: Any, email: str) -> str:
        """A valid, unused username derived from the email's local part (``asha.rao7``)."""
        base = re.sub(r"[^a-z0-9._-]", "", normalize_username(email.split("@")[0]))
        base = base.strip("._-")[:24] or "student"
        if len(base) < 3:
            base = (base + "student")[:24]
        for n in range(1000):
            candidate = base if n == 0 else f"{base}{n + 1}"
            if username_problem(candidate):
                continue
            taken = conn.execute("SELECT 1 FROM users WHERE username = ?", (candidate,)).fetchone()
            if taken is None:
                return candidate
        return f"{base[:16]}{uuid.uuid4().hex[:8]}"

    def login_google(
        self, identity: GoogleIdentity, ip: str | None = None
    ) -> tuple[Principal, str, bool]:
        """Sign in with a VERIFIED Google identity; creates the account on first use.

        Returns ``(principal, session token, created)``. The account is found by Google's
        stable subject id, never by email, so a recycled email can't take over an account.
        New accounts have no password (they can set one later on the profile page).
        """
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT user_id FROM identities WHERE provider = 'google' AND subject = ?",
                (identity.subject,),
            ).fetchone()
        if row is not None:
            with self.db.connect() as conn:  # keep the shown email current
                conn.execute(
                    "UPDATE identities SET email = ? WHERE provider = 'google' AND subject = ?",
                    (identity.email, identity.subject),
                )
            log.info("login_ok", method="google")
            token = self._new_session(row["user_id"], self.settings.session_ttl_hours)
            return self._principal(row["user_id"]), token, False

        ip_key = self.ip_key(ip)
        self._throttle(
            "register",
            ip_key,
            self.settings.registrations_per_ip_day,
            _DAY,
            "Too many new accounts from this network today.",
        )
        user_id = uuid.uuid4().hex
        display = clean_display_name(identity.name) or identity.email.split("@")[0][:40]
        for _attempt in range(3):  # a concurrent sign-up may grab the same username
            try:
                with self.db.connect() as conn:
                    name = self._free_username(conn, identity.email)
                    conn.execute(
                        "INSERT INTO users (user_id, username, display_name, password_hash, "
                        "kind, timezone, daily_goal, created_at) "
                        "VALUES (?, ?, ?, NULL, 'user', ?, 5, ?)",
                        (user_id, name, display, self.settings.display_timezone, self._now_iso()),
                    )
                    conn.execute(
                        "INSERT INTO identities (provider, subject, user_id, email, created_at) "
                        "VALUES ('google', ?, ?, ?, ?)",
                        (identity.subject, user_id, identity.email, self._now_iso()),
                    )
                    self._adopt_legacy(conn, user_id)
                break
            except self.db.integrity_errors:
                with self.db.connect() as conn:  # the same Google account, signed up twice?
                    row = conn.execute(
                        "SELECT user_id FROM identities WHERE provider = 'google' AND subject = ?",
                        (identity.subject,),
                    ).fetchone()
                if row is not None:
                    token = self._new_session(row["user_id"], self.settings.session_ttl_hours)
                    return self._principal(row["user_id"]), token, False
        else:
            raise AccountError(409, "Could not create your account. Please try again.")
        self._add_event("register", ip_key)
        log.info("account_created", method="google")
        token = self._new_session(user_id, self.settings.session_ttl_hours)
        return self._principal(user_id), token, True

    def _adopt_legacy(self, conn: Any, user_id: str) -> None:
        """The library from before accounts existed belongs to the first account."""
        first = conn.execute("SELECT COUNT(*) FROM users WHERE kind = 'user'").fetchone()
        if int(first[0]) == 1:
            conn.execute(
                "INSERT INTO user_documents (user_id, doc_id, filename, added_at) "
                "SELECT ?, d.doc_id, d.filename, d.ingested_at FROM documents d "
                "WHERE NOT EXISTS "
                "(SELECT 1 FROM user_documents x WHERE x.doc_id = d.doc_id)",
                (user_id,),
            )

    def authenticate(self, token: str | None) -> Principal | None:
        """The principal for a session token, or None if it is unknown or expired."""
        if not token or len(token) > 256:
            return None
        token_hash = _token_hash(token)
        with self.db.connect() as conn:
            row = conn.execute(_SELECT_SESSION, (token_hash,)).fetchone()
        if row is None:
            return None
        now = self._clock()
        data = dict(row)
        last_seen, expires_at = float(data.pop("last_seen")), float(data.pop("expires_at"))
        if now >= expires_at or now - last_seen > self.settings.session_idle_hours * 3600:
            self.logout(token)
            return None
        if now - last_seen > 300:  # refresh "last seen" at most every 5 minutes
            with self.db.connect() as conn:
                conn.execute(
                    "UPDATE sessions SET last_seen = ? WHERE token_hash = ?", (now, token_hash)
                )
        return Principal(**data)

    def logout(self, token: str | None) -> None:
        """End one session."""
        if token:
            with self.db.connect() as conn:
                conn.execute("DELETE FROM sessions WHERE token_hash = ?", (_token_hash(token),))

    def logout_others(self, principal: Principal, keep_token: str | None) -> int:
        """End every other session of this user (e.g. after a password change)."""
        keep = _token_hash(keep_token) if keep_token else ""
        with self.db.connect() as conn:
            cur = conn.execute(
                "DELETE FROM sessions WHERE user_id = ? AND token_hash <> ?",
                (principal.user_id, keep),
            )
        return max(0, int(cur.rowcount or 0))

    def adopt_guest(self, user: Principal, guest_token: str | None) -> int:
        """Move a guest's library into ``user`` (they signed up or in mid-session).

        The guest is deleted afterwards. Returns how many documents moved.
        """
        guest = self.authenticate(guest_token)
        if guest is None or not guest.is_guest or user.is_guest:
            return 0
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT doc_id, filename, added_at FROM user_documents WHERE user_id = ?",
                (guest.user_id,),
            ).fetchall()
            conn.executemany(
                "INSERT INTO user_documents (user_id, doc_id, filename, added_at) "
                "VALUES (?, ?, ?, ?) ON CONFLICT (user_id, doc_id) DO NOTHING",
                [(user.user_id, r["doc_id"], r["filename"], r["added_at"]) for r in rows],
            )
            conn.execute("DELETE FROM users WHERE user_id = ?", (guest.user_id,))
        log.info("guest_adopted", documents=len(rows))
        return len(rows)

    # ------------------------------------------------------------------ profile
    def _check_password(self, principal: Principal, password: str) -> None:
        if principal.is_guest:
            raise AccountError(403, "Guests have no password. Create an account first.")
        user_key = "user:" + (principal.username or "")
        window = self.settings.login_lockout_minutes * 60.0
        self._throttle(
            "login_fail", user_key, self.settings.login_max_failures, window, "Too many attempts."
        )
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT password_hash FROM users WHERE user_id = ?", (principal.user_id,)
            ).fetchone()
        if row is None or not verify_password(row["password_hash"], password[:256]):
            self._add_event("login_fail", user_key)
            raise AccountError(400, "Your current password is not correct.")

    def change_password(
        self, principal: Principal, current: str, new: str, keep_token: str | None = None
    ) -> None:
        """Change (or, for a Google-only account, set) the password; signs out other sessions."""
        if principal.has_password:
            self._check_password(principal, current)
        elif principal.is_guest:
            raise AccountError(403, "Guests have no password. Create an account first.")
        problem = password_problem(new, principal.username or "")
        if problem:
            raise AccountError(400, problem)
        if principal.has_password and new == current:
            raise AccountError(400, "The new password must be different.")
        with self.db.connect() as conn:
            conn.execute(
                "UPDATE users SET password_hash = ? WHERE user_id = ?",
                (hash_password(new), principal.user_id),
            )
        self.logout_others(principal, keep_token)
        log.info("password_changed")

    def update_profile(
        self,
        principal: Principal,
        display_name: str | None = None,
        timezone: str | None = None,
        daily_goal: int | None = None,
    ) -> Principal:
        """Change the display name, timezone or daily goal."""
        if principal.is_guest:
            raise AccountError(403, "Create an account to save a profile.")
        name = principal.display_name
        if display_name is not None:
            name = clean_display_name(display_name)
            if not name:
                raise AccountError(400, "Please enter a name.")
        tz = principal.timezone
        if timezone is not None:
            if timezone not in timezones():
                raise AccountError(400, "Please pick a timezone from the list.")
            tz = timezone
        goal = principal.daily_goal
        if daily_goal is not None:
            if not 1 <= int(daily_goal) <= 50:
                raise AccountError(400, "The daily goal must be between 1 and 50.")
            goal = int(daily_goal)
        with self.db.connect() as conn:
            conn.execute(
                "UPDATE users SET display_name = ?, timezone = ?, daily_goal = ? WHERE user_id = ?",
                (name, tz, goal, principal.user_id),
            )
        return self._principal(principal.user_id)

    def delete_account(self, principal: Principal, password: str | None = None) -> list[str]:
        """Delete the user and everything linked to them.

        Returns the documents no one else has, which the caller deletes for good.
        Guests need no password; accounts confirm theirs, and accounts without a password
        (Google sign-in only) confirm by typing their username.
        """
        if principal.is_guest:
            pass
        elif principal.has_password:
            self._check_password(principal, password or "")
        elif normalize_username(password or "") != principal.username:
            raise AccountError(400, "Type your username exactly to confirm.")
        doc_ids = self.doc_ids(principal)
        with self.db.connect() as conn:
            conn.execute("DELETE FROM users WHERE user_id = ?", (principal.user_id,))
        log.info("account_deleted", guest=principal.is_guest)
        return [d for d in doc_ids if self.owner_count(d) == 0]

    # ------------------------------------------------------------------ library
    def documents(self, principal: Principal) -> list[dict[str, Any]]:
        """This user's documents, newest first (their own file names)."""
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT d.doc_id, ud.filename, d.num_pages, d.num_chunks, "
                "ud.added_at AS ingested_at FROM user_documents ud "
                "JOIN documents d ON d.doc_id = ud.doc_id WHERE ud.user_id = ? "
                "ORDER BY ud.added_at DESC",
                (principal.user_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def doc_ids(self, principal: Principal) -> list[str]:
        """Ids of this user's documents."""
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT doc_id FROM user_documents WHERE user_id = ?", (principal.user_id,)
            ).fetchall()
        return [r[0] for r in rows]

    def owns(self, principal: Principal, doc_id: str) -> bool:
        """True if the document is in this user's library."""
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM user_documents WHERE user_id = ? AND doc_id = ?",
                (principal.user_id, doc_id),
            ).fetchone()
        return row is not None

    def check_upload_allowed(self, principal: Principal) -> None:
        """Guests may add only ``guest_upload_limit`` PDFs."""
        if principal.is_guest and len(self.doc_ids(principal)) >= self.settings.guest_upload_limit:
            limit = self.settings.guest_upload_limit
            raise AccountError(
                403,
                f"Guests can add {limit} PDF{'s' if limit != 1 else ''}. "
                "Create a free account to build your own library.",
            )

    def link(self, principal: Principal, doc_id: str, filename: str) -> bool:
        """Add a document to this user's library. False if it was already there."""
        with self.db.connect() as conn:
            cur = conn.execute(
                "INSERT INTO user_documents (user_id, doc_id, filename, added_at) "
                "VALUES (?, ?, ?, ?) ON CONFLICT (user_id, doc_id) DO NOTHING",
                (principal.user_id, doc_id, filename, self._now_iso()),
            )
        return int(cur.rowcount or 0) == 1

    def unlink(self, principal: Principal, doc_id: str) -> bool:
        """Remove a document from this user's library. False if it was not there."""
        with self.db.connect() as conn:
            cur = conn.execute(
                "DELETE FROM user_documents WHERE user_id = ? AND doc_id = ?",
                (principal.user_id, doc_id),
            )
        return int(cur.rowcount or 0) == 1

    def owner_count(self, doc_id: str) -> int:
        """How many libraries contain the document."""
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM user_documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
        return int(row[0])

    # ------------------------------------------------------------------ guest limits
    def guest_prompts_left(self, principal: Principal, ip: str | None = None) -> int | None:
        """AI prompts this guest may still use (None for accounts: no per-user cap)."""
        if not principal.is_guest:
            return None
        s = self.settings
        used, _ = self._count("guest_prompt", "user:" + principal.user_id, s.guest_ttl_hours * 3600)
        left = s.guest_prompt_limit - used
        ip_key = self.ip_key(ip)
        if ip_key:
            used_ip, _ = self._count("guest_prompt", ip_key, _DAY)
            left = min(left, s.guest_prompts_per_ip_day - used_ip)
        return max(0, left)

    def consume_guest_prompt(self, principal: Principal, ip: str | None = None) -> None:
        """Spend one guest prompt, or refuse with a friendly sign-up message."""
        left = self.guest_prompts_left(principal, ip)
        if left is None:
            return
        if left <= 0:
            limit = self.settings.guest_prompt_limit
            raise AccountError(
                403,
                f"You've used your {limit} free guest prompts. "
                "Create a free account to keep asking and to keep a study streak.",
            )
        self._add_event("guest_prompt", "user:" + principal.user_id, self.ip_key(ip))

    # ------------------------------------------------------------------ activity / streak
    def record_activity(self, principal: Principal, kind: ActivityKind) -> None:
        """Count a question, notes or upload for today (accounts only)."""
        if principal.is_guest:
            return
        with self.db.connect() as conn:
            conn.execute(
                _ACTIVITY_SQL[kind], (principal.user_id, self._today(principal).isoformat())
            )

    def mark_active(self, principal: Principal) -> None:
        """Count today as a study day without adding an action (focus time; accounts only)."""
        if principal.is_guest:
            return
        with self.db.connect() as conn:
            conn.execute(_MARK_ACTIVE_SQL, (principal.user_id, self._today(principal).isoformat()))

    def now(self) -> float:
        """The service clock (epoch seconds); injectable in tests."""
        return self._clock()

    def stats(self, principal: Principal) -> dict[str, Any]:
        """Streak, this week's strip, today's goal progress and lifetime totals."""
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT day, questions, notes, uploads FROM activity WHERE user_id = ?",
                (principal.user_id,),
            ).fetchall()
        today = self._today(principal)
        by_day = {r["day"]: r for r in rows}
        streak = compute_streak((date.fromisoformat(d) for d in by_day), today)
        todays = by_day.get(today.isoformat())
        done = int(todays["questions"]) + int(todays["notes"]) if todays else 0
        last_30 = {(today - timedelta(days=i)).isoformat() for i in range(30)}
        return {
            "current_streak": streak.current,
            "longest_streak": streak.longest,
            "active_days": streak.active_days,
            "active_today": streak.active_today,
            "active_last_30": len(last_30 & set(by_day)),
            "week": streak.week,
            "today": {"done": done, "goal": principal.daily_goal},
            "totals": {
                "questions": sum(int(r["questions"]) for r in rows),
                "notes": sum(int(r["notes"]) for r in rows),
                "uploads": sum(int(r["uploads"]) for r in rows),
            },
            "documents": len(self.doc_ids(principal)),
        }

    # ------------------------------------------------------------------ housekeeping
    def purge(self) -> list[str]:
        """Delete expired guests, sessions and old throttle records.

        Returns documents that only expired guests had; the caller deletes them for good.
        """
        s = self.settings
        now = self._clock()
        cutoff = datetime.fromtimestamp(now - s.guest_ttl_hours * 3600, UTC)
        with self.db.connect() as conn:
            guests = [
                r[0]
                for r in conn.execute(
                    "SELECT user_id FROM users WHERE kind = 'guest' AND created_at < ?",
                    (cutoff.isoformat(timespec="seconds"),),
                ).fetchall()
            ]
        orphan_candidates: set[str] = set()
        for user_id in guests:
            with self.db.connect() as conn:
                orphan_candidates.update(
                    r[0]
                    for r in conn.execute(
                        "SELECT doc_id FROM user_documents WHERE user_id = ?", (user_id,)
                    ).fetchall()
                )
                conn.execute("DELETE FROM users WHERE user_id = ?", (user_id,))
        with self.db.connect() as conn:
            conn.execute("DELETE FROM sessions WHERE expires_at < ?", (now,))
            keep = max(2 * _DAY, s.guest_ttl_hours * 3600 + _DAY)
            conn.execute("DELETE FROM auth_events WHERE at < ?", (now - keep,))
        if guests:
            log.info("guests_purged", count=len(guests))
        return [d for d in orphan_candidates if self.owner_count(d) == 0]
