"""Farmer identity from an ID card number, without storing the number.

The farmer types the number printed on whatever ID they have. We normalise it,
then compute HMAC-SHA256(secret, id_type + number). The resulting hex string is
the farmer's key: the same card always gives the same key (so they can "log in"
again from any phone), but the key cannot be reversed into the ID number.
We keep only the last 4 characters for display ("PhilSys ••••1234").

This is deliberately low-friction (no password, no OTP) and therefore only
suitable for low-risk data like planting logs. See the design doc for the
upgrade path: PhilSys QR verification and SMS OTP.
"""
import hashlib
import hmac
import re

from core.config import ID_HASH_SECRET

# Light format checks: catch typos, not fraud.
ID_TYPES = {
    "philsys": ("PhilSys National ID (PCN, 16 digits)", r"^\d{16}$"),
    "rsbsa":   ("RSBSA reference number", r"^\d{2}\d{2}\d{2}\d{3}\d{6}$"),  # RR-PP-MM-BBB-NNNNNN
    "voters":  ("Voter's ID / certification number", r"^[A-Z0-9]{8,24}$"),
    "drivers": ("Driver's license number", r"^[A-Z]\d{10}$"),
    "postal":  ("Postal ID (PRN)", r"^[A-Z0-9]{10,16}$"),
    "brgy":    ("Barangay certificate / clearance number", r"^[A-Z0-9]{4,24}$"),
}


def normalise(id_number: str) -> str:
    """Uppercase and strip spaces, dashes, dots, slashes."""
    return re.sub(r"[\s\-./]", "", id_number or "").upper()


def validate(id_type: str, id_number: str) -> tuple[bool, str]:
    if id_type not in ID_TYPES:
        return False, "Unknown ID type"
    n = normalise(id_number)
    if not re.match(ID_TYPES[id_type][1], n):
        return False, f"That doesn't look like a valid {ID_TYPES[id_type][0]}. Please check the number."
    return True, n


def farmer_key(id_type: str, id_number: str, secret: str = ID_HASH_SECRET) -> str:
    msg = f"{id_type}:{normalise(id_number)}".encode()
    return hmac.new(secret.encode(), msg, hashlib.sha256).hexdigest()


def last4(id_number: str) -> str:
    return normalise(id_number)[-4:]
