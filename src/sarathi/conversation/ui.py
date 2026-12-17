"""Builders for WhatsApp-friendly replies (menus, buttons) in the citizen's language."""

from __future__ import annotations

from sarathi.conversation.models import Button, ListRow, OutboundMessage
from sarathi.translation.service import MessageCatalog

MENU_INTENTS = ["grievance_register", "grievance_status", "application_status", "property_tax", "water_bill",
                "service_info", "facility_locator", "office_info", "survey_feedback", "human_agent"]


class UI:
    def __init__(self, catalog: MessageCatalog):
        self.cat = catalog

    def t(self, key: str, lang: str, **values) -> str:
        return self.cat.get(key, lang, **values)

    def text(self, key: str, lang: str, **values) -> OutboundMessage:
        return OutboundMessage(type="text", text=self.t(key, lang, **values))

    def raw(self, text: str) -> OutboundMessage:
        return OutboundMessage(type="text", text=text)

    def menu_label(self, intent: str, lang: str) -> str:
        try:
            return self.t(f"menu.{intent}", lang).split("|")[0]
        except KeyError:
            return intent

    def main_menu(self, lang: str, with_welcome: bool = False) -> list[OutboundMessage]:
        rows = []
        for intent in MENU_INTENTS:
            title, _, desc = self.t(f"menu.{intent}", lang).partition("|")
            rows.append(ListRow(id=f"menu:{intent}", title=title[:24], description=desc[:72]))
        out = [self.text("welcome", lang)] if with_welcome else []
        out.append(OutboundMessage(type="list", text=self.t("menu_body", lang), rows=rows,
                                   list_button=self.t("menu_button", lang)[:20]))
        return out

    def buttons(self, text: str, lang: str, keys: list[str]) -> OutboundMessage:
        return OutboundMessage(type="buttons", text=text,
                               buttons=[Button(id=f"btn:{k}", title=self.t(f"btn.{k}", lang)[:20]) for k in keys[:3]])

    def language_picker(self) -> OutboundMessage:
        return OutboundMessage(type="buttons", text=self.t("language_prompt", "en"),
                               buttons=[Button("lang:mr", "मराठी"), Button("lang:en", "English"),
                                        Button("lang:hi", "हिंदी")])

    def location_request(self, key: str, lang: str) -> OutboundMessage:
        return OutboundMessage(type="location_request", text=self.t(key, lang))

    def sla_text(self, hours: int, lang: str) -> str:
        if hours >= 48 and hours % 24 == 0:
            return self.t("sla_days", lang, days=hours // 24)
        return self.t("sla_hours", lang, hours=hours)
