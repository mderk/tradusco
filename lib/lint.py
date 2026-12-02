"""Deterministic cell checks shared by audit and guarded export."""
from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path

from lib.glossary import SPACED_WORD, glossary_rules, lint_glossary
from lib.utils import LENGTH_DEFAULTS, length_within_limit, measurable_text, placeholders_match, validate_translation_text


def load_keys(path: Path | None) -> set[str] | None:
    if path is None:
        return None
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list) or any(not isinstance(key, str) or not key for key in value):
        raise ValueError("--only-keys-file must contain a JSON array of non-empty strings")
    return set(value)


def select_rows(rows: list[dict], base: str, keys: set[str] | None) -> list[dict]:
    if keys is None:
        return rows
    missing = keys - {row.get(base, "") for row in rows}
    if missing:
        raise ValueError(f"unknown source keys: {sorted(missing)!r}")
    return [row for row in rows if row.get(base, "") in keys]


def length_options(config: dict, lang: str) -> dict | None:
    section = config.get("lengthCheck", {})
    if not isinstance(section, dict) or section.get("enabled") is False:
        return None
    per_lang = section.get("perLang") or {}
    override = per_lang.get(lang, {}) if isinstance(per_lang, dict) else {}
    if isinstance(override, dict) and override.get("enabled") is False:
        return None
    return {**{k: v for k, v in section.items() if k in LENGTH_DEFAULTS},
            **{k: v for k, v in (override.items() if isinstance(override, dict) else []) if k in LENGTH_DEFAULTS}}


_URL = re.compile(r"https?://[^\s<>\"\[\]]+")
_NUMBER = re.compile(rf"(?<!{SPACED_WORD})[+-]?\d+(?:[.,\u066b\u066c\s\u00a0\u202f]\d+)*(?:\s*[%\u066a])?(?!{SPACED_WORD})")


def urls(text: str) -> Counter:
    return Counter(match.group().rstrip(".,;:!?)") for match in _URL.finditer(text))


def number_values(text: str, language: str) -> Counter:
    # ponytail: formatting is heuristic; warnings only, add locale parsers if false positives grow.
    text = unicodedata.normalize("NFKC", text)
    text = _URL.sub("", measurable_text(text))
    text = "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in text)
    decimal_comma = language.split("-")[0] in {"fr", "de", "es", "it", "ru", "uk", "bg", "pl", "pt", "tr", "cs", "hu", "ro", "nl", "el", "da", "fi", "no", "sv", "id", "vi"}
    values = Counter()
    for match in _NUMBER.finditer(text):
        raw = match.group().replace("\u066b", ".").replace("\u066c", "").replace("\u066a", "%")
        percent = "%" if raw.endswith("%") else ""
        raw = re.sub(r"\s", "", raw.rstrip("%"))
        if decimal_comma:
            raw = raw.replace(".", "").replace(",", ".")
        else:
            raw = raw.replace(",", "")
        try:
            values[str(Decimal(raw).normalize()) + percent] += 1
        except InvalidOperation:
            values[raw + percent] += 1
    return values


def issue(source: str, language: str, translation: str, code: str, reason: str,
          *, severity: str = "error", expected=None, key: str | None = None) -> dict:
    return {"key": source if key is None else key, "source": source, "language": language,
            "severity": severity, "code": code, "reason": reason,
            "translation": translation, "expected": expected}


def lint_rows(rows: list[dict], base: str, languages: list[str], config: dict, glossary: dict,
              *, only_cells: set[tuple[str, str]] | None = None) -> list[dict]:
    findings = []
    rules = glossary_rules(glossary)
    exceptions = config.get("lint", {}).get("unchangedSources", [])
    for row in rows:
        source = row.get(base, "")
        if not source:
            continue
        key = row.get(config.get("keyColumn") or base, source)
        for language in languages:
            if only_cells is not None and (source, language) not in only_cells:
                continue
            value = row.get(language, "") or ""
            def add(code, reason, *, severity="error", expected=None):
                findings.append(issue(source, language, value, code, reason, severity=severity, expected=expected, key=key))
            ok, why = validate_translation_text(value)
            if not ok:
                add("missing_translation" if not value.strip() else "invalid_translation", why)
                continue
            ok, why = placeholders_match(source, value)
            if not ok:
                add("placeholder_mismatch", why, expected=source)
            opts = length_options(config, language)
            if opts is not None:
                ok, why = length_within_limit(source, value, opts)
                if not ok:
                    add("length", why, severity="warning")
            source_numbers, target_numbers = number_values(source, base), number_values(value, language)
            if source_numbers != target_numbers:
                add("numbers", "numbers or percentages differ (review locale formatting)", severity="warning", expected=dict(source_numbers))
            if urls(source) != urls(value):
                add("links", "links differ", severity="warning", expected=dict(urls(source)))
            if source.strip() == value.strip() and len(measurable_text(source).split()) >= 4 and source not in exceptions:
                # Remove applicable approved keep/unchanged forms before warning on prose.
                remaining = source
                for rule in rules:
                    forms = rule.data.get("t", {}).get(language, [])
                    forms = [forms] if isinstance(forms, str) else forms
                    if rule.data.get("mode") == "keep" or source in forms or rule.term in forms:
                        spans = rule.spans(remaining)
                        for start, end in reversed(spans):
                            remaining = remaining[:start] + remaining[end:]
                if re.search(r"[^\W\d_]", remaining):
                    add("unchanged_source", "long phrase is identical to the source", severity="warning")
    glossary_sources = None if only_cells is None else {source for source, _ in only_cells}
    glossary_rows = rows if glossary_sources is None else (row for row in rows if row.get(base, "") in glossary_sources)
    for finding in lint_glossary(glossary, glossary_rows, base, languages):
        if only_cells is not None and (finding["source"], finding["language"]) not in only_cells:
            continue
        findings.append(issue(finding["source"], finding["language"], finding["translation"], "glossary",
                              f"approved form of {finding['term']!r} is missing", severity=finding["severity"], expected=finding["allowed_forms"]))
    return findings


def issue_report(findings: list[dict], *, keys: list[str], languages: list[str]) -> dict:
    return {"scope": {"keys": keys, "languages": languages},
            "errors": sum(item["severity"] == "error" for item in findings),
            "warnings": sum(item["severity"] == "warning" for item in findings), "issues": findings}
