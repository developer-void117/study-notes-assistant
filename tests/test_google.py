"""Sign in with Google: ID-token verification and Google accounts (no network: a fake JWKS)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from joserfc import jwt
from joserfc.jwk import RSAKey

from app.accounts import AccountError
from app.accounts.google import GoogleIdentity, GoogleTokenError, GoogleVerifier
from tests.test_accounts import make_service

CLIENT_ID = "1234-test.apps.googleusercontent.com"
NOW = 1_800_000_000


@pytest.fixture(scope="module")
def keys() -> dict[str, RSAKey]:
    return {
        "google": RSAKey.generate_key(2048, parameters={"kid": "g1"}),
        "rotated": RSAKey.generate_key(2048, parameters={"kid": "g2"}),
        "attacker": RSAKey.generate_key(2048, parameters={"kid": "g1"}),
    }


def jwks(*ks: RSAKey) -> dict[str, Any]:
    return {"keys": [k.as_dict(private=False) for k in ks]}


def token(key: RSAKey, **overrides: Any) -> str:
    claims = {
        "iss": "https://accounts.google.com",
        "aud": CLIENT_ID,
        "sub": "109876543210",
        "email": "Asha.Rao@gmail.com",
        "email_verified": True,
        "name": "Asha Rao",
        "iat": NOW - 10,
        "exp": NOW + 3600,
        **overrides,
    }
    claims = {k: v for k, v in claims.items() if v is not None}
    return jwt.encode({"alg": "RS256", "kid": key.kid}, claims, key)


def verifier(published: dict[str, Any], calls: list[int] | None = None) -> GoogleVerifier:
    def fetch() -> dict[str, Any]:
        if calls is not None:
            calls.append(1)
        return {"keys": list(published["keys"])}  # a fresh copy, like a real download

    return GoogleVerifier(CLIENT_ID, fetch_jwks=fetch, clock=lambda: NOW)


# --------------------------------------------------------------------------- verification
def test_valid_token_gives_the_identity(keys: dict[str, RSAKey]) -> None:
    identity = verifier(jwks(keys["google"])).verify(token(keys["google"]))
    assert identity == GoogleIdentity("109876543210", "asha.rao@gmail.com", "Asha Rao")


@pytest.mark.parametrize(
    "overrides",
    [
        {"aud": "someone-elses-app.apps.googleusercontent.com"},  # minted for another app
        {"iss": "https://evil.example.com"},
        {"exp": NOW - 3600, "iat": NOW - 7200},  # expired
        {"email_verified": False},
        {"email": None},
        {"sub": None},
    ],
)
def test_bad_claims_are_rejected(keys: dict[str, RSAKey], overrides: dict[str, Any]) -> None:
    with pytest.raises(GoogleTokenError):
        verifier(jwks(keys["google"])).verify(token(keys["google"], **overrides))


def test_forged_signature_is_rejected(keys: dict[str, RSAKey]) -> None:
    """Same key id, different key: a forged token must not pass."""
    with pytest.raises(GoogleTokenError):
        verifier(jwks(keys["google"])).verify(token(keys["attacker"]))


@pytest.mark.parametrize("bad", [None, "", "not-a-jwt", "a.b", "x" * 9000])
def test_garbage_is_rejected(keys: dict[str, RSAKey], bad: str | None) -> None:
    with pytest.raises(GoogleTokenError):
        verifier(jwks(keys["google"])).verify(bad)


def test_unconfigured_client_id_rejects_everything(keys: dict[str, RSAKey]) -> None:
    with pytest.raises(GoogleTokenError, match="not configured"):
        GoogleVerifier("", fetch_jwks=lambda: jwks(keys["google"])).verify(token(keys["google"]))


def test_rotated_key_triggers_one_refetch(keys: dict[str, RSAKey]) -> None:
    published = jwks(keys["google"])
    calls: list[int] = []
    v = verifier(published, calls)
    v.verify(token(keys["google"]))
    v.verify(token(keys["google"]))
    assert len(calls) == 1  # the key set is cached
    published["keys"] = jwks(keys["google"], keys["rotated"])["keys"]  # Google rotates
    assert v.verify(token(keys["rotated"])).subject == "109876543210"
    assert len(calls) == 2


# --------------------------------------------------------------------------- accounts
GOOGLE = GoogleIdentity("109876543210", "asha.rao@gmail.com", "Asha Rao")


def test_first_google_sign_in_creates_the_account_then_signs_in(tmp_path: Path) -> None:
    accounts, _ = make_service(tmp_path)
    user, token1, created = accounts.login_google(GOOGLE, "203.0.113.5")
    assert created and user.username == "asha.rao" and user.display_name == "Asha Rao"
    assert user.has_password is False and user.google_email == "asha.rao@gmail.com"
    again, token2, created2 = accounts.login_google(GOOGLE, "203.0.113.5")
    assert not created2 and again.user_id == user.user_id and token1 != token2
    assert accounts.authenticate(token2) == again


def test_google_usernames_never_collide(tmp_path: Path) -> None:
    accounts, _ = make_service(tmp_path)
    accounts.register("asha.rao", "a long enough passphrase")
    other = GoogleIdentity("222", "asha.rao@outlook.com", "Another Asha")
    user, _, _ = accounts.login_google(other)
    assert user.username == "asha.rao2"


def test_account_is_keyed_by_google_subject_not_email(tmp_path: Path) -> None:
    """A recycled email address on a different Google account gets a NEW account."""
    accounts, _ = make_service(tmp_path)
    first, _, _ = accounts.login_google(GOOGLE)
    recycled = GoogleIdentity("999", GOOGLE.email, "Someone Else")
    second, _, created = accounts.login_google(recycled)
    assert created and second.user_id != first.user_id


def test_google_only_account_has_no_password_login(tmp_path: Path) -> None:
    accounts, _ = make_service(tmp_path)
    user, _, _ = accounts.login_google(GOOGLE)
    with pytest.raises(AccountError):
        accounts.login(user.username or "", "")
    with pytest.raises(AccountError):
        accounts.login(user.username or "", "anything at all")


def test_google_account_can_set_a_password_then_use_it(tmp_path: Path) -> None:
    accounts, _ = make_service(tmp_path)
    user, _, _ = accounts.login_google(GOOGLE)
    accounts.change_password(user, "", "a brand new passphrase")
    signed_in, _ = accounts.login("asha.rao", "a brand new passphrase")
    assert signed_in.has_password and signed_in.google_email == GOOGLE.email


def test_deleting_a_google_account_needs_the_username(tmp_path: Path) -> None:
    accounts, _ = make_service(tmp_path)
    user, token1, _ = accounts.login_google(GOOGLE)
    with pytest.raises(AccountError, match="username"):
        accounts.delete_account(user, "")
    accounts.delete_account(user, "asha.rao")
    assert accounts.authenticate(token1) is None


def test_google_sign_up_is_throttled_like_registration(tmp_path: Path) -> None:
    accounts, _ = make_service(tmp_path, registrations_per_ip_day=1)
    accounts.login_google(GOOGLE, "203.0.113.5")
    with pytest.raises(AccountError) as err:
        accounts.login_google(GoogleIdentity("333", "b@gmail.com", "B"), "203.0.113.5")
    assert err.value.status == 429
    accounts.login_google(GOOGLE, "203.0.113.5")  # signing in again is never throttled


# --------------------------------------------------------------------------- API
def test_google_endpoint_verifies_the_token_and_adopts_a_guest(
    tmp_path: Path, keys: dict[str, RSAKey]
) -> None:
    from tests.test_accounts import pdf
    from tests.test_api import HEADERS, make_client

    client, container, _ = make_client(tmp_path)
    container.__dict__["google"] = verifier(jwks(keys["google"]))
    guest = client.post("/auth/guest", headers=HEADERS).json()["token"]
    as_guest = {**HEADERS, "Authorization": f"Bearer {guest}"}
    files = {"file": ("week1.pdf", pdf("Mitosis"), "application/pdf")}
    assert client.post("/ingest", files=files, headers=as_guest).status_code == 200

    forged = client.post(
        "/auth/google", json={"id_token": token(keys["attacker"])}, headers=HEADERS
    )
    assert forged.status_code == 401 and "token" not in forged.json()

    made = client.post("/auth/google", json={"id_token": token(keys["google"])}, headers=as_guest)
    assert made.status_code == 200 and made.json()["created"] is True
    auth = {**HEADERS, "Authorization": f"Bearer {made.json()['token']}"}
    me = client.get("/me", headers=auth).json()["user"]
    assert me["google_email"] == "asha.rao@gmail.com" and me["has_password"] is False
    assert [d["filename"] for d in client.get("/documents", headers=auth).json()] == ["week1.pdf"]

    again = client.post("/auth/google", json={"id_token": token(keys["google"])}, headers=HEADERS)
    assert again.json()["created"] is False


def test_google_endpoint_needs_the_app_key(tmp_path: Path, keys: dict[str, RSAKey]) -> None:
    from tests.test_api import make_client

    client, container, _ = make_client(tmp_path)
    container.__dict__["google"] = verifier(jwks(keys["google"]))
    body = {"id_token": token(keys["google"])}
    assert client.post("/auth/google", json=body, headers={"X-API-Key": "wrong"}).status_code == 401
