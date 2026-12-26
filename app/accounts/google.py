"""Sign in with Google: verify Google ID tokens on the server.

Streamlit's built-in OpenID Connect login (``st.login("google")``) does the browser side:
the redirect to Google, the authorization-code exchange and a signed identity cookie. The
UI then hands the backend Google's **ID token**, and the backend trusts nothing about the
user until it has checked that token itself:

- the signature, against Google's published keys (JWKS, cached; refetched once when an
  unknown key id appears, because Google rotates keys);
- ``iss`` is Google, ``aud`` is *our* OAuth client id (a token minted for another app is
  rejected), ``exp`` / ``iat`` are current (small clock leeway);
- the email address is verified by Google.

The stable account key is Google's ``sub`` claim, never the email (emails can change hands).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx
from joserfc import jwt
from joserfc.errors import InvalidKeyIdError, JoseError
from joserfc.jwk import KeySet

from app.logging_config import get_logger

log = get_logger(__name__)

GOOGLE_ISSUERS = ("https://accounts.google.com", "accounts.google.com")
GOOGLE_JWKS_URL = "https://www.googleapis.com/oauth2/v3/certs"
_JWKS_TTL = 3600.0
_LEEWAY = 60  # seconds of clock skew allowed


class GoogleTokenError(Exception):
    """The ID token is missing, forged, expired, for another app, or unverified."""


@dataclass(frozen=True)
class GoogleIdentity:
    """The verified facts about a Google user that the app uses."""

    subject: str  # Google's stable, unique account id ("sub")
    email: str
    name: str


def _fetch_google_jwks() -> dict[str, Any]:
    response = httpx.get(GOOGLE_JWKS_URL, timeout=10.0)
    response.raise_for_status()
    return response.json()


class GoogleVerifier:
    """Checks Google ID tokens for one OAuth client id (thread-safe, JWKS cached)."""

    def __init__(
        self,
        client_id: str,
        fetch_jwks: Callable[[], dict[str, Any]] = _fetch_google_jwks,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.client_id = client_id
        self._fetch = fetch_jwks
        self._clock = clock
        self._jwks: dict[str, Any] | None = None
        self._fetched_at = 0.0
        self._lock = threading.Lock()

    def _keys(self, refresh: bool = False) -> Any:
        with self._lock:
            stale = self._clock() - self._fetched_at > _JWKS_TTL
            if self._jwks is None or stale or refresh:
                try:
                    self._jwks = self._fetch()
                except (httpx.HTTPError, ValueError) as exc:
                    log.warning("google_jwks_unavailable", error=type(exc).__name__)
                    if self._jwks is None:
                        raise GoogleTokenError("Google sign-in is unavailable right now.") from exc
                self._fetched_at = self._clock()
            return KeySet.import_key_set(self._jwks)  # type: ignore[arg-type]

    def _decode(self, token: str, refresh: bool) -> dict[str, Any]:
        decoded = jwt.decode(token, self._keys(refresh), algorithms=["RS256"])
        registry = jwt.JWTClaimsRegistry(
            now=int(self._clock()),
            leeway=_LEEWAY,
            iss={"essential": True, "values": list(GOOGLE_ISSUERS)},
            aud={"essential": True, "value": self.client_id},
            sub={"essential": True},
            exp={"essential": True},
        )
        registry.validate(decoded.claims)
        return dict(decoded.claims)

    def verify(self, token: str | None) -> GoogleIdentity:
        """Verify ``token`` and return the identity, or raise :class:`GoogleTokenError`."""
        if not self.client_id:
            raise GoogleTokenError("Google sign-in is not configured.")
        if not token or len(token) > 8192 or token.count(".") != 2:
            raise GoogleTokenError("That Google sign-in is not valid.")
        try:
            try:
                claims = self._decode(token, refresh=False)
            except InvalidKeyIdError:  # unknown key id: Google rotated its keys
                claims = self._decode(token, refresh=True)
        except (JoseError, ValueError) as exc:
            log.info("google_token_rejected", reason=type(exc).__name__)
            raise GoogleTokenError("That Google sign-in has expired or is not valid.") from exc
        audience = claims.get("aud")
        if isinstance(audience, list) and claims.get("azp") not in (None, self.client_id):
            raise GoogleTokenError("That Google sign-in is not valid.")
        email = str(claims.get("email") or "")
        if not email or claims.get("email_verified") not in (True, "true"):
            raise GoogleTokenError("Your Google account's email address is not verified.")
        return GoogleIdentity(
            subject=str(claims["sub"]),
            email=email.lower(),
            name=str(claims.get("name") or claims.get("given_name") or ""),
        )
