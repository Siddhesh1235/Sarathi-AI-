"""PCMC backend connectors.

Endpoint paths below are the *proposed* contract; they are finalised with each system owner
during SRS sign-off. Only this module changes if a system's API differs - the AI layer
depends on the ``PCMCServices`` interface alone.
"""

from __future__ import annotations

import hashlib
import secrets
from abc import ABC, abstractmethod
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache

import httpx

from sarathi.core.config import IntegrationSettings, get_settings
from sarathi.core.exceptions import IntegrationError
from sarathi.core.logging import get_logger

log = get_logger(__name__)


class PCMCServices(ABC):
    @abstractmethod
    async def application_status(self, number: str) -> dict | None: ...

    @abstractmethod
    async def property_dues(self, property_id: str) -> dict | None: ...

    @abstractmethod
    async def water_dues(self, connection_number: str) -> dict | None: ...

    @abstractmethod
    async def create_payment_link(self, bill_type: str, reference: str, amount: float) -> dict: ...

    @abstractmethod
    async def payment_status(self, transaction_id: str) -> dict | None: ...

    @abstractmethod
    async def push_grievance(self, grievance: dict) -> str: ...


class HttpPCMCServices(PCMCServices):
    def __init__(self, s: IntegrationSettings, timeout: float = 15.0):
        self.s = s
        self.client = httpx.AsyncClient(timeout=timeout,
                                        headers={"X-API-Key": s.integration_api_key} if s.integration_api_key else {})

    async def _get(self, base: str, path: str) -> dict | None:
        if not base:
            raise IntegrationError(f"integration base URL not configured for {path}")
        try:
            resp = await self.client.get(f"{base.rstrip('/')}/{path.lstrip('/')}")
        except httpx.HTTPError as exc:
            raise IntegrationError(f"GET {path} failed: {exc}") from exc
        if resp.status_code == 404:
            return None
        if resp.status_code >= 400:
            raise IntegrationError(f"GET {path} -> HTTP {resp.status_code}")
        return resp.json()

    async def _post(self, base: str, path: str, payload: dict) -> dict:
        if not base:
            raise IntegrationError(f"integration base URL not configured for {path}")
        try:
            resp = await self.client.post(f"{base.rstrip('/')}/{path.lstrip('/')}", json=payload)
        except httpx.HTTPError as exc:
            raise IntegrationError(f"POST {path} failed: {exc}") from exc
        if resp.status_code >= 400:
            raise IntegrationError(f"POST {path} -> HTTP {resp.status_code}")
        return resp.json()

    async def application_status(self, number):
        return await self._get(self.s.rts_api_base, f"applications/{number}")

    async def property_dues(self, property_id):
        return await self._get(self.s.property_tax_api_base, f"properties/{property_id}/dues")

    async def water_dues(self, connection_number):
        return await self._get(self.s.water_billing_api_base, f"connections/{connection_number}/dues")

    async def create_payment_link(self, bill_type, reference, amount):
        return await self._post(self.s.payment_gateway_base, "payment-links",
                                {"bill_type": bill_type, "reference": reference, "amount": amount,
                                 "channel": "whatsapp"})

    async def payment_status(self, transaction_id):
        return await self._get(self.s.payment_gateway_base, f"transactions/{transaction_id}")

    async def push_grievance(self, grievance):
        data = await self._post(self.s.grievance_api_base, "grievances", grievance)
        return str(data.get("external_id") or data.get("id"))


class SandboxPCMCServices(PCMCServices):
    """Deterministic fake backends for development and UAT demos. Every response carries
    ``sandbox: True`` so it can never be mistaken for real citizen data."""

    _APP_STATUSES = ["Submitted", "Under scrutiny", "Document verification", "Approved", "Certificate issued"]
    _SERVICES = {"BRN": "Birth certificate", "BIR": "Birth certificate", "DTH": "Death certificate",
                 "MRG": "Marriage certificate", "MAR": "Marriage certificate", "TL": "Trade licence",
                 "TRD": "Trade licence", "HRD": "Hoarding permission", "HWK": "Hawker licence",
                 "PRP": "Property application", "BP": "Building permission", "RTS": "RTS service",
                 "APP": "Application"}

    @staticmethod
    def _seed(value: str) -> int:
        return int(hashlib.sha256(value.encode()).hexdigest()[:8], 16)

    async def application_status(self, number):
        if number.upper().endswith("0000"):
            return None
        seed = self._seed(number)
        prefix = next((p for p in sorted(self._SERVICES, key=len, reverse=True) if number.upper().startswith(p)), "APP")
        updated = date.today() - timedelta(days=seed % 9)
        return {"number": number, "service": self._SERVICES[prefix],
                "status": self._APP_STATUSES[seed % len(self._APP_STATUSES)],
                "updated": updated.isoformat(), "remarks": "", "sandbox": True}

    async def property_dues(self, property_id):
        if property_id.endswith("0000"):
            return None
        seed = self._seed(property_id)
        return {"property_id": property_id, "owner": "S*** P***", "amount": float((seed % 40) * 250),
                "due_date": (date.today() + timedelta(days=30)).isoformat(), "sandbox": True}

    async def water_dues(self, connection_number):
        if connection_number.endswith("0000"):
            return None
        seed = self._seed(connection_number)
        return {"connection_number": connection_number, "amount": float((seed % 20) * 120),
                "period": "Apr-Sep", "due_date": (date.today() + timedelta(days=21)).isoformat(), "sandbox": True}

    async def create_payment_link(self, bill_type, reference, amount):
        token = secrets.token_urlsafe(12)
        return {"url": f"https://pay.sandbox.pcmc.local/{bill_type}/{token}", "expires_minutes": 30,
                "reference": reference, "amount": amount, "sandbox": True}

    async def payment_status(self, transaction_id):
        seed = self._seed(transaction_id)
        status = ["SUCCESS", "SUCCESS", "PENDING", "FAILED"][seed % 4]
        return {"transaction_id": transaction_id, "status": status, "amount": float((seed % 30) * 100),
                "date": datetime.now(timezone.utc).date().isoformat(),
                "receipt_url": f"https://receipts.sandbox.pcmc.local/{transaction_id}" if status == "SUCCESS" else None,
                "sandbox": True}

    async def push_grievance(self, grievance):
        return f"SANDBOX-{grievance['id']}"


@lru_cache
def get_pcmc_services() -> PCMCServices:
    s = get_settings().integrations
    configured = any([s.rts_api_base, s.property_tax_api_base, s.water_billing_api_base, s.grievance_api_base])
    if configured:
        return HttpPCMCServices(s)
    if get_settings().is_production:
        raise IntegrationError("PCMC integrations must be configured in production (sandbox is disabled)")
    log.warning("PCMC integrations not configured - using SANDBOX adapters (dev/UAT only)")
    return SandboxPCMCServices()
