"""Password hashing (Argon2id) and the rules for usernames and passwords.

- Hashing: Argon2id with the RFC 9106 "low memory" profile (argon2-cffi's defaults:
  t=3, m=64 MiB, p=4), OWASP's first choice for password storage. Each hash has its own
  random salt; parameters live in the hash string, so they can be raised later and old
  hashes are upgraded on the next successful sign-in (:func:`needs_rehash`).
- Rules follow NIST SP 800-63B: a minimum length, no composition rules, and a block list
  of common and context-specific passwords (the username, the app name).
"""

from __future__ import annotations

import re
import unicodedata

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

MIN_PASSWORD = 8
MAX_PASSWORD = 128  # Argon2 accepts more, but bounding the work per request matters
_USERNAME = re.compile(r"^[a-z0-9][a-z0-9._-]{1,30}[a-z0-9]$")  # 3-32 characters
_RESERVED = {"admin", "administrator", "root", "guest", "support", "system", "null", "api"}

# Very common passwords of 8+ characters (shorter ones already fail the length rule).
_COMMON = frozenset(
    [
        "password",
        "password1",
        "password!",
        "passw0rd",
        "p@ssw0rd",
        "p@ssword",
        "12345678",
        "123456789",
        "87654321",
        "11111111",
        "00000000",
        "12341234",
        "11223344",
        "1q2w3e4r",
        "qwertyui",
        "qwerty12",
        "qwerty123",
        "asdfghjk",
        "abcd1234",
        "abc12345",
        "abcdefgh",
        "iloveyou",
        "iloveyou1",
        "letmein1",
        "welcome1",
        "sunshine",
        "princess",
        "football",
        "baseball",
        "superman",
        "trustno1",
        "starwars",
        "computer",
        "internet",
        "whatever",
        "changeme",
        "secret12",
        "dragon12",
        "monkey12",
        "admin123",
        "admin1234",
        "studynote",
        "1234567890",
        "0123456789",
        "0987654321",
        "1111111111",
        "0000000000",
        "1234512345",
        "1q2w3e4r5t",
        "1qaz2wsx3edc",
        "qwertyuiop",
        "asdfghjkl1",
        "zxcvbnm123",
        "qwerty1234",
        "qwerty12345",
        "qwerty123456",
        "password12",
        "password123",
        "password1234",
        "password12345",
        "passw0rd12",
        "passw0rd123",
        "p@ssw0rd12",
        "p@ssword123",
        "iloveyou12",
        "iloveyou123",
        "letmein123",
        "welcome123",
        "welcome1234",
        "admin12345",
        "administrator",
        "abc1234567",
        "abcdefghij",
        "abcd123456",
        "football12",
        "football123",
        "baseball12",
        "sunshine12",
        "princess12",
        "dragon1234",
        "monkey1234",
        "superman12",
        "trustno1234",
        "starwars12",
        "computer12",
        "internet12",
        "1234qwerty",
        "123456789a",
        "123456789q",
        "a123456789",
        "q123456789",
        "studynotes",
        "studynotes1",
        "studynotes123",
        "changeme123",
        "secret1234",
        "whatever12",
        "1234567891",
        "9876543210",
        "11223344556",
        "1122334455",
        "1029384756",
        "aa12345678",
        "password!1",
        "password@123",
    ]
)

_HASHER = PasswordHasher()
# Verified against when the username does not exist, so a failed sign-in takes the same
# time whether or not the account exists (no username enumeration by timing).
DUMMY_HASH = _HASHER.hash("not-a-real-password-just-for-timing")


def normalize_username(raw: str) -> str:
    """Canonical form: NFKC, trimmed, lower case (usernames are case-insensitive)."""
    return unicodedata.normalize("NFKC", raw or "").strip().lower()


def username_problem(username: str) -> str | None:
    """Why ``username`` (already normalised) is not allowed, or None if it is fine."""
    if not _USERNAME.fullmatch(username):
        return (
            "Usernames are 3-32 characters: letters, numbers, dots, dashes or underscores, "
            "starting and ending with a letter or number."
        )
    if username in _RESERVED:
        return "That username is reserved. Please pick another."
    return None


def password_problem(password: str, username: str = "") -> str | None:
    """Why ``password`` is too weak, or None if it is acceptable."""
    if len(password) < MIN_PASSWORD:
        return f"Use at least {MIN_PASSWORD} characters. A short phrase works well."
    if len(password) > MAX_PASSWORD:
        return f"Use at most {MAX_PASSWORD} characters."
    lowered = password.lower()
    if _is_sequence(lowered):
        return (
            "That is a simple sequence (like 12345678, abcdefgh or qwertyui) and is among "
            "the first things attackers try. Use words or characters that don't follow on."
        )
    if lowered in _COMMON:
        return (
            "That is one of the most-used passwords, so it would be guessed within seconds. "
            "Try a short phrase only you would think of, like a line about your day."
        )
    if len(set(lowered)) <= 2:
        return (
            "That uses only one or two different characters (like aaaaaaaa or 12121212). "
            "Mix in different letters, numbers or words."
        )
    if _is_repeated_chunk(lowered):
        return (
            "That repeats the same short chunk (like abcabcabc). Try a phrase or a mix that "
            "doesn't repeat."
        )
    if username and len(username) >= 3 and username in lowered:
        return "Your password must not contain your username, since that is the first guess."
    return None


_SEQUENCES = (
    "0123456789",
    "abcdefghijklmnopqrstuvwxyz",
    "qwertyuiopasdfghjklzxcvbnm",
    "1qaz2wsx3edc4rfv5tgb6yhn7ujm8ik9ol0p",
)


def _is_sequence(lowered: str) -> bool:
    """True for a straight run on the keyboard or alphabet, forwards or backwards."""
    for seq in _SEQUENCES:
        doubled = seq + seq  # lets runs wrap around, e.g. 7890123
        if lowered in doubled or lowered in doubled[::-1]:
            return True
    return False


def _is_repeated_chunk(lowered: str) -> bool:
    """True when the password is one chunk of 1-4 characters repeated (abcabcabc)."""
    for size in range(1, 5):
        if len(lowered) < size * 2:
            break
        chunk = lowered[:size]
        if (chunk * (len(lowered) // size + 1))[: len(lowered)] == lowered:
            return True
    return False


def hash_password(password: str) -> str:
    """An Argon2id hash string (salt and parameters included)."""
    return _HASHER.hash(password)


def verify_password(stored_hash: str | None, password: str) -> bool:
    """True if ``password`` matches; never raises for a bad, foreign or missing hash."""
    if not stored_hash:
        return False
    try:
        return _HASHER.verify(stored_hash, password)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def needs_rehash(stored_hash: str) -> bool:
    """True if the hash uses weaker parameters than the current ones."""
    try:
        return _HASHER.check_needs_rehash(stored_hash)
    except InvalidHashError:
        return True
