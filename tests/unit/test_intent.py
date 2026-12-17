import pytest

from sarathi.llm.embeddings import LocalHashEmbedder
from sarathi.nlp.entities import extract_entities
from sarathi.nlp.intent import IntentClassifier


@pytest.fixture(scope="module")
def classifier():
    return IntentClassifier(LocalHashEmbedder())


@pytest.mark.parametrize("text,intent", [
    ("namaskar", "greeting"),
    ("I want to register a complaint about garbage", "grievance_register"),
    ("आमच्या भागात कचरा उचलला नाही", "grievance_register"),
    ("road var khadda ahe", "grievance_register"),
    ("status of complaint PCMC-GRV-2026-000123", "grievance_status"),
    ("BRN/2026/001234", "application_status"),
    ("माझ्या अर्जाची स्थिती काय आहे", "application_status"),
    ("what is my property tax due", "property_tax"),
    ("पाणीपट्टी भरायची आहे", "water_bill"),
    ("what documents are needed for birth certificate", "service_info"),
    ("nearest garden", "facility_locator"),
    ("मला अधिकाऱ्याशी बोलायचे आहे", "human_agent"),
    ("change language", "language_change"),
    ("thank you", "goodbye"),
])
async def test_intents(classifier, text, intent):
    result = await classifier.classify(text, extract_entities(text))
    assert result.intent == intent, result
