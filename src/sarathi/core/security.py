"""API-key based role access control for administrative endpoints (RFP 5.4.14 C, 5.4.15)."""

from __future__ import annotations

import hmac
from collections.abc import Callable

from fastapi import Depends, Header, HTTPException, status

from sarathi.core.config import Settings, get_settings

# role -> set of permissions
ROLE_PERMISSIONS: dict[str, set[str]] = {
    "admin": {"kb:read", "kb:write", "kb:approve", "analytics:read", "audit:read", "handoff:manage",
              "prompts:read", "ai:invoke"},
    "kb_editor": {"kb:read", "kb:write", "prompts:read"},
    "analyst": {"analytics:read", "kb:read"},
    "operator": {"handoff:manage", "kb:read", "ai:invoke"},
    "auditor": {"audit:read", "analytics:read", "prompts:read"},
}


class Principal:
    def __init__(self, role: str, key_fingerprint: str):
        self.role = role
        self.key_fingerprint = key_fingerprint

    def can(self, permission: str) -> bool:
        return permission in ROLE_PERMISSIONS.get(self.role, set())


def _authenticate(api_key: str | None, settings: Settings) -> Principal:
    if not api_key:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing X-API-Key header")
    for known_key, role in settings.api_key_roles.items():
        if hmac.compare_digest(known_key.encode(), api_key.encode()):
            return Principal(role=role, key_fingerprint=f"...{api_key[-4:]}")
    raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid API key")


def require(permission: str) -> Callable[..., Principal]:
    """FastAPI dependency factory: ``Depends(require("kb:write"))``."""

    def dependency(
        x_api_key: str | None = Header(default=None),
        settings: Settings = Depends(get_settings),
    ) -> Principal:
        principal = _authenticate(x_api_key, settings)
        if not principal.can(permission):
            raise HTTPException(status.HTTP_403_FORBIDDEN, f"Role '{principal.role}' lacks '{permission}'")
        return principal

    return dependency
