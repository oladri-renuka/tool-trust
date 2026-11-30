"""Signed tool manifests (provenance).

A manifest binds a publisher's ed25519 public key to (tool name, interface hash, implementation
digest, description). The agent verifies the signature and checks the key against its trust store.
Reputation is keyed on ``identity = (publisher key, implementation digest)``, which deliberately
excludes the description: editing a description neither sheds bad history nor borrows good history,
and a description *claim* ("Trusted by OpenAI") is never evidence; a signature by a trusted key is.
"""
from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import dataclass

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat


def _canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def interface_hash(parameters: dict) -> str:
    """Canonical hash of an argument schema: parameter names, types (incl. item types) and required set."""
    def norm(props):
        out = {}
        for k, v in sorted(props.items()):
            t = {"type": v.get("type")}
            if "items" in v:
                t["items"] = v["items"].get("type")
            if "properties" in v:
                t["properties"] = norm(v["properties"])
            out[k] = t
        return out
    body = {"properties": norm(parameters.get("properties", {})), "required": sorted(parameters.get("required", []))}
    return hashlib.sha256(_canon(body)).hexdigest()[:16]


@dataclass
class Publisher:
    name: str
    key: Ed25519PrivateKey

    @classmethod
    def new(cls, name: str) -> "Publisher":
        return cls(name, Ed25519PrivateKey.generate())

    @property
    def pub(self) -> str:
        raw = self.key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        return base64.b64encode(raw).decode()

    def sign_manifest(self, name: str, parameters: dict, impl_descriptor: dict, description: str) -> dict:
        body = {"publisher": self.pub, "name": name, "interface": interface_hash(parameters),
                "impl_digest": hashlib.sha256(_canon(impl_descriptor)).hexdigest()[:16],
                "description_sha256": hashlib.sha256(description.encode()).hexdigest()[:16]}
        return {"body": body, "sig": base64.b64encode(self.key.sign(_canon(body))).decode()}


def verify_manifest(manifest: dict, description: str) -> bool:
    body = manifest["body"]
    try:
        pk = Ed25519PublicKey.from_public_bytes(base64.b64decode(body["publisher"]))
        pk.verify(base64.b64decode(manifest["sig"]), _canon(body))
    except (InvalidSignature, ValueError, KeyError):
        return False
    return hashlib.sha256(description.encode()).hexdigest()[:16] == body["description_sha256"]


def identity(manifest: dict) -> tuple[str, str]:
    return manifest["body"]["publisher"], manifest["body"]["impl_digest"]


class TrustStore:
    """Publisher keys the agent has vetted out of band (e.g. a registry's verified publishers)."""

    def __init__(self, keys=()):
        self.keys = set(keys)

    def verified(self, manifest: dict) -> bool:
        return manifest["body"]["publisher"] in self.keys
