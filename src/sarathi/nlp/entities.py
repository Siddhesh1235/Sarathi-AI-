"""Entity extraction (RFP 5.4.2 B).

Deterministic extractors handle identifiers precisely (IDs must be copied exactly, never
"generated"); the optional LLM pass adds free-form entities such as locality/landmark.
Identifier formats are configurable placeholders until PCMC confirms official formats in SRS.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_GRIEVANCE_ID = re.compile(r"\b(PCMC[-/ ]?GRV[-/ ]?\d{4}[-/ ]?\d{3,8}|GRV[-/ ]?\d{4,10})\b", re.IGNORECASE)
_APPLICATION_NO = re.compile(
    r"\b((?:APP|RTS|BRN|BIR|DTH|MRG|MAR|TL|TRD|HRD|HWK|PRP|BP)[-/ ]?\d{4}[-/ ]?\d{3,8})\b", re.IGNORECASE)
_PROPERTY_ID = re.compile(
    r"(?:property|malmatta|मालमत्ता|prop)\s*(?:id|no\.?|number|क्रमांक|kramank)?\s*[:#-]?\s*([A-Z0-9][A-Z0-9/-]{4,24})",
    re.IGNORECASE)
_WATER_CONN = re.compile(
    r"(?:connection|consumer|conn|ग्राहक|नळ\s*जोडणी)\s*(?:id|no\.?|number|क्रमांक)?\s*[:#-]?\s*([A-Z0-9][A-Z0-9/-]{3,20})",
    re.IGNORECASE)
_PINCODE = re.compile(r"(?<!\d)(41[12]\d{3})(?!\d)")
_AMOUNT = re.compile(r"(?:₹|rs\.?|inr|रु\.?)\s*([\d,]+(?:\.\d{1,2})?)", re.IGNORECASE)
_DATE = re.compile(r"\b(\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4})\b")

SERVICE_TYPES: dict[str, list[str]] = {
    "birth_certificate": ["birth", "जन्म", "janma", "janm"],
    "death_certificate": ["death", "मृत्यू", "mrutyu", "mrityu"],
    "marriage_certificate": ["marriage", "विवाह", "vivah", "lagna", "लग्न"],
    "trade_license": ["trade licen", "व्यवसाय परवाना", "vyavsay parvana", "shop act", "gumasta"],
    "hoarding_permission": ["hoarding", "होर्डिंग", "jahirat", "जाहिरात फलक"],
    "hawker_license": ["hawker", "फेरीवाला", "pheriwala", "feriwala", "vendor licen"],
    "property_application": ["property transfer", "mutation", "हस्तांतरण", "नामांतर", "property assessment"],
    "building_permission": ["building permission", "बांधकाम परवानगी", "plan sanction", "occupancy"],
    "water_connection": ["new water connection", "नवीन नळ जोडणी", "nal jodani"],
}

FACILITY_TYPES: dict[str, list[str]] = {
    "garden": ["garden", "park", "उद्यान", "बाग", "udyan", "baag"],
    "hospital": ["hospital", "रुग्णालय", "दवाखाना", "clinic", "davakhana", "rugnalay"],
    "school": ["school", "शाळा", "shala"],
    "brt": ["brt", "bus stop", "बस थांबा"],
    "swimming_pool": ["swimming", "जलतरण", "pool"],
    "crematorium": ["crematorium", "स्मशानभूमी", "smashan"],
    "library": ["library", "वाचनालय", "granthalay"],
    "sports_complex": ["stadium", "sports complex", "क्रीडा संकुल"],
}


@dataclass
class Entities:
    values: dict[str, str] = field(default_factory=dict)

    def get(self, key: str, default: str | None = None) -> str | None:
        return self.values.get(key, default)

    def merge(self, other: dict[str, str]) -> None:
        for k, v in other.items():
            if v and k not in self.values:  # deterministic values win over LLM values
                self.values[k] = str(v)


def _first_match(lexicon: dict[str, list[str]], text: str) -> str | None:
    lowered = text.lower()
    for key, cues in lexicon.items():
        if any(cue in lowered for cue in cues):
            return key
    return None


def _clean_id(value: str) -> str:
    return re.sub(r"\s+", "-", value.strip()).upper()


def extract_entities(text: str, known_wards: list[str] | None = None) -> Entities:
    ents = Entities()
    if not text:
        return ents
    if m := _GRIEVANCE_ID.search(text):
        ents.values["grievance_id"] = _clean_id(m.group(1))
    if m := _APPLICATION_NO.search(text):
        ents.values["application_number"] = _clean_id(m.group(1))
    if m := _PROPERTY_ID.search(text):
        ents.values["property_id"] = m.group(1).upper()
    if m := _WATER_CONN.search(text):
        ents.values["water_connection_number"] = m.group(1).upper()
    if m := _PINCODE.search(text):
        ents.values["pincode"] = m.group(1)
    if m := _AMOUNT.search(text):
        ents.values["amount"] = m.group(1).replace(",", "")
    if m := _DATE.search(text):
        ents.values["date"] = m.group(1)
    if service := _first_match(SERVICE_TYPES, text):
        ents.values["service_type"] = service
    if facility := _first_match(FACILITY_TYPES, text):
        ents.values["facility_type"] = facility
    for ward in known_wards or []:
        if ward.lower() in text.lower():
            ents.values["ward"] = ward
            break
    return ents
