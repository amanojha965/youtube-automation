"""Secret redaction and logging sanitization utilities for public CI safety."""

from __future__ import annotations

import logging
import os
import re

SECRET_ENV_VARS = (
    "GEMINI_API_KEY",
    "HF_TOKEN",
    "POLLINATIONS_API_KEY",
    "AI_HORDE_API_KEY",
    "CLOUDFLARE_API_TOKEN",
    "CLOUDFLARE_ACCOUNT_ID",
    "YOUTUBE_CLIENT_ID",
    "YOUTUBE_CLIENT_SECRET",
    "YOUTUBE_REFRESH_TOKEN",
)

_PATTERN_SCRUBBERS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"AIza[0-9A-Za-z_-]{16,}"), "[REDACTED_GOOGLE_API_KEY]"),
    (re.compile(r"GOCSPX-[0-9A-Za-z_-]{10,}"), "[REDACTED_OAUTH_SECRET]"),
    (re.compile(r"1//[0-9A-Za-z_-]{20,}"), "[REDACTED_REFRESH_TOKEN]"),
    (re.compile(r"hf_[0-9A-Za-z]{16,}"), "[REDACTED_HF_TOKEN]"),
    (
        re.compile(r"[0-9]+-[0-9A-Za-z_]+\.apps\.googleusercontent\.com"),
        "[REDACTED_OAUTH_CLIENT_ID]",
    ),
    (re.compile(r"(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE), r"\1[REDACTED]"),
    (
        re.compile(
            r"([?&](?:key|token|apikey|api_key|access_token|refresh_token|client_secret)=)"
            r"[^&\s'\"`]+",
            re.IGNORECASE,
        ),
        r"\1[REDACTED]",
    ),
)


def redact_secrets(text: object) -> str:
    """Mask any known env secret values and common credential patterns in text."""
    result = str(text)
    if not result:
        return result

    for var_name in SECRET_ENV_VARS:
        val = os.getenv(var_name, "").strip()
        if val and len(val) >= 8 and not val.startswith("your_") and val != "0000000000":
            result = result.replace(val, f"[REDACTED_{var_name}]")

    for pattern, replacement in _PATTERN_SCRUBBERS:
        result = pattern.sub(replacement, result)

    return result


class SecretMaskingFilter(logging.Filter):
    """Logging filter that scrubs credentials from messages, args, and tracebacks."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
            masked = redact_secrets(rendered)
            if masked != rendered:
                record.msg = masked
                record.args = None
        except Exception:
            record.msg = redact_secrets(record.msg)
            record.args = None

        if record.exc_text:
            record.exc_text = redact_secrets(record.exc_text)
        return True
