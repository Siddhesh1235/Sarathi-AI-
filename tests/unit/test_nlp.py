import pytest

from sarathi.nlp.entities import extract_entities
from sarathi.nlp.language import detect_language
from sarathi.nlp.sentiment import analyze_sentiment


@pytest.mark.parametrize("text,lang,script", [
    ("माझ्या भागात कचरा उचलला नाही", "mr", "Deva"),
    ("मेरे इलाके में कचरा नहीं उठाया गया है", "hi", "Deva"),
    ("Garbage is not collected in my area", "en", "Latn"),
    ("majhi takrar kuthe paryant ali ahe", "mr", "Latn"),
    ("meri shikayat ka kya hua hai", "hi", "Latn"),
])
def test_language_detection(text, lang, script):
    result = detect_language(text)
    assert (result.language, result.script) == (lang, script)


def test_entities_identifiers():
    e = extract_entities("status of PCMC-GRV-2026-000123 and BRN/2026/001234, property id PCMC12345, pin 411018")
    assert e.get("grievance_id") == "PCMC-GRV-2026-000123"
    assert e.get("application_number") == "BRN/2026/001234"
    assert e.get("property_id") == "PCMC12345"
    assert e.get("pincode") == "411018"


def test_entities_service_facility_ward():
    e = extract_entities("जन्म दाखला कसा मिळेल? nearest hospital in Akurdi", known_wards=["Akurdi", "Nigdi"])
    assert e.get("service_type") == "birth_certificate"
    assert e.get("facility_type") == "hospital"
    assert e.get("ward") == "Akurdi"


@pytest.mark.parametrize("text,label", [
    ("Thank you, very helpful and quick service", "positive"),
    ("खूप छान सेवा, धन्यवाद", "positive"),
    ("Worst service, road is dangerous and nobody cares!!", "negative"),
    ("सेवा चांगली नाही, खूप त्रास होत आहे", "negative"),
    ("What are the office timings?", "neutral"),
])
def test_sentiment(text, label):
    assert analyze_sentiment(text).label == label
