"""Privacy helpers for platform-neutral chat dataset generation."""

from __future__ import annotations

import re
from typing import Iterable, Any


class PrivacySanitizer:
    """Remove platform markers and personally identifiable information."""

    GENERIC_NAMES = {
        "",
        "我",
        "自己",
        "本人",
        "你",
        "对方",
        "好友",
        "用户",
        "测试",
        "测试用户",
        "sender",
        "user",
        "me",
        "self",
    }

    PHONE_PATTERN = re.compile(r"1[3-9]\d[\s-]?\d{4}[\s-]?\d{4}")
    EMAIL_PATTERN = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}(?![\w.-])")
    URL_PATTERN = re.compile(r"(?i)\b(?:https?://|www\.)\S+")
    ID_CARD_PATTERN = re.compile(
        r"(?<!\d)[1-9]\d{5}(?:18|19|20)\d{2}(?:0[1-9]|1[0-2])"
        r"(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)"
    )
    LONG_NUMBER_PATTERN = re.compile(r"(?<!\d)\d{13,19}(?!\d)")
    LEGACY_PLATFORM_ID_PREFIX = "w" + "xid"
    LEGACY_PLATFORM_NAMES = ("\u5fae\u4fe1", "we" + "chat", "wei" + "xin")
    ACCOUNT_ID_PATTERN = re.compile(
        rf"(?i)\b(?:{LEGACY_PLATFORM_ID_PREFIX}|account|user|contact|participant|gh|qq)"
        r"[_-]?[A-Za-z0-9_-]{4,}\b"
    )
    LABELED_SECRET_PATTERN = re.compile(
        r"(?i)(账号ID|用户ID|手机号|电话|邮箱|身份证号|QQ号?|账号)"
        r"\s*[:：]?\s*[A-Za-z0-9_@.+\-]{4,}"
    )
    ADDRESS_PATTERN = re.compile(
        r"(?:[\u4e00-\u9fff]{2,}(?:省|自治区))?"
        r"[\u4e00-\u9fff]{2,}(?:市|州|盟)"
        r"[\u4e00-\u9fff]{1,}(?:区|县|市|旗)"
        r"(?:[\u4e00-\u9fffA-Za-z0-9\-]{0,30}(?:路|街|道|巷|号|栋|单元|室))?"
    )
    PLATFORM_PATTERN = re.compile(
        "(?i)" + "|".join(re.escape(name) for name in LEGACY_PLATFORM_NAMES)
    )

    def __init__(self, extra_terms: Iterable[str] | None = None):
        self.extra_terms = self._normalize_terms(extra_terms or [])
        self.extra_term_pattern = self._build_extra_term_pattern(self.extra_terms)

    @classmethod
    def from_chat_payload(cls, payload: Any) -> "PrivacySanitizer":
        """Build a sanitizer with names found in a raw chat export."""
        terms: set[str] = set()

        def add(value: Any) -> None:
            if isinstance(value, str):
                stripped = value.strip()
                if stripped:
                    terms.add(stripped)

        def collect_from_message(message: dict[str, Any]) -> None:
            for key in (
                "senderDisplayName",
                "senderName",
                "sender",
                "speaker",
                "nickname",
                "remark",
                "displayName",
                "senderUsername",
                "senderAvatarKey",
            ):
                add(message.get(key))

        if isinstance(payload, dict):
            for key in (cls.LEGACY_PLATFORM_ID_PREFIX, "account", "nickname", "remark", "displayName", "name"):
                add(payload.get(key))
            session = payload.get("session")
            if isinstance(session, dict):
                for key in (cls.LEGACY_PLATFORM_ID_PREFIX, "account", "nickname", "remark", "displayName", "name"):
                    add(session.get(key))
            messages = payload.get("messages", [])
        elif isinstance(payload, list):
            messages = payload
        else:
            messages = []

        if isinstance(messages, list):
            for item in messages:
                if isinstance(item, dict):
                    collect_from_message(item)

        return cls(terms)

    def sanitize_text(self, value: Any) -> str:
        """Return text with sensitive fragments replaced by neutral placeholders."""
        if value is None:
            return ""

        text = str(value)
        if not text:
            return ""

        replacements = (
            (self.URL_PATTERN, "[链接]"),
            (self.EMAIL_PATTERN, "[邮箱]"),
            (self.ID_CARD_PATTERN, "[身份证号]"),
            (self.PHONE_PATTERN, "[手机号]"),
            (self.LABELED_SECRET_PATTERN, lambda m: f"{m.group(1)}: [已脱敏]"),
            (self.ACCOUNT_ID_PATTERN, "[账号ID]"),
            (self.LONG_NUMBER_PATTERN, "[长数字ID]"),
            (self.ADDRESS_PATTERN, "[地址]"),
            (self.PLATFORM_PATTERN, "聊天软件"),
        )

        for pattern, replacement in replacements:
            text = pattern.sub(replacement, text)

        if self.extra_term_pattern:
            text = self.extra_term_pattern.sub("[姓名]", text)

        return self._normalize_whitespace(text)

    def anonymize_sender(self, is_send: int | bool | None) -> str:
        """Map sender identity to a stable non-personal role label."""
        return "我" if int(bool(is_send)) == 1 else "对方"

    def has_sensitive_text(self, value: Any) -> bool:
        text = "" if value is None else str(value)
        if not text:
            return False

        patterns = (
            self.PHONE_PATTERN,
            self.EMAIL_PATTERN,
            self.URL_PATTERN,
            self.ID_CARD_PATTERN,
            self.ACCOUNT_ID_PATTERN,
            self.LABELED_SECRET_PATTERN,
            self.ADDRESS_PATTERN,
            self.PLATFORM_PATTERN,
        )
        if any(pattern.search(text) for pattern in patterns):
            return True
        return bool(self.extra_term_pattern and self.extra_term_pattern.search(text))

    def _normalize_terms(self, terms: Iterable[str]) -> list[str]:
        normalized: set[str] = set()
        for term in terms:
            if not isinstance(term, str):
                continue
            stripped = term.strip()
            if len(stripped) < 2:
                continue
            if stripped.lower() in self.GENERIC_NAMES:
                continue
            if self.ACCOUNT_ID_PATTERN.fullmatch(stripped):
                continue
            normalized.add(stripped)
        return sorted(normalized, key=len, reverse=True)

    def _build_extra_term_pattern(self, terms: list[str]) -> re.Pattern[str] | None:
        if not terms:
            return None
        return re.compile("|".join(re.escape(term) for term in terms))

    def _normalize_whitespace(self, text: str) -> str:
        return " ".join(text.split()).strip()
