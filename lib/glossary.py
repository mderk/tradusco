from __future__ import annotations

import re
import unicodedata
import hashlib
import json
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Iterable


# Word boundaries allow CJK/Thai neighbours and Korean particles after Latin brands.
SPACED_WORD = r"[^\W\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\u0e00-\u0e7f]"


def _unspaced(char: str) -> bool:
    return bool(char) and ("\u3040" <= char <= "\u30ff" or "\u3400" <= char <= "\u9fff"
                           or "\uac00" <= char <= "\ud7af" or "\u0e00" <= char <= "\u0e7f")


def literal_pattern(text: str, *, suffix: bool = False) -> str:
    left = rf"(?<!{SPACED_WORD})" if text and (text[0].isalnum() or text[0] == "_") and not _unspaced(text[0]) else ""
    right = rf"(?!{SPACED_WORD})" if text and (text[-1].isalnum() or text[-1] == "_") and not _unspaced(text[-1]) else ""
    return left + r"\s+".join(re.escape(part) for part in text.split()) + (r"\w*" if suffix else "") + right


@dataclass(frozen=True, eq=False)
class GlossaryRule:
    term: str
    data: dict[str, Any]
    order: int

    @cached_property
    def pattern(self) -> re.Pattern[str]:
        flags = 0 if self.data.get("cs") else re.IGNORECASE
        return re.compile(literal_pattern(self.term, suffix=self.data.get("mode") == "stem"), flags)

    def spans(self, phrase: str) -> list[tuple[int, int]]:
        mode = self.data.get("mode", "exact")
        if mode == "skip":
            return []
        if mode == "exact":
            matches = (
                phrase == self.term
                if self.data.get("cs")
                else phrase.casefold() == self.term.casefold()
            )
            spans = [(0, len(phrase))] if matches else []
        else:
            spans = [match.span() for match in self.pattern.finditer(phrase)]
        near = self.data.get("near")
        if spans and isinstance(near, str) and near:
            try:
                if re.search(near, phrase) is None:
                    return []
            except re.error:
                return []
        return spans


def glossary_rules(glossary: dict[str, Any]) -> list[GlossaryRule]:
    merged: dict[str, dict[str, Any]] = {}
    for section in ("terms", "manual"):
        value = glossary.get(section)
        if isinstance(value, dict):
            merged.update(
                (str(term), data)
                for term, data in value.items()
                if term and isinstance(data, dict)
            )
    return [
        GlossaryRule(term, data, order)
        for order, (term, data) in enumerate(merged.items())
    ]


def translation_matches(value: str, form: str, *, stem: bool) -> bool:
    # Listed forms are authoritative; do not invent stems by truncating their spelling.
    # Legacy stem rules allow suffixes, but their misses remain review warnings.
    value, form = (unicodedata.normalize("NFC", text).casefold() for text in (value, form))
    return bool(form.strip()) and re.search(literal_pattern(form, suffix=stem), value) is not None


def lint_glossary(
    glossary: dict[str, Any],
    rows: Iterable[dict[str, str]],
    base_language: str,
    languages: Iterable[str],
) -> list[dict[str, Any]]:
    rules = glossary_rules(glossary)
    own_terms = {rule.term.casefold() for rule in rules}
    findings: list[dict[str, Any]] = []
    for row in rows:
        source = str(row.get(base_language, ""))
        for rule in rules:
            mode = str(rule.data.get("mode", "exact"))
            if mode == "skip" or not rule.spans(source):
                continue
            if mode == "stem" and source.strip().casefold() in own_terms and source.strip().casefold() != rule.term.casefold():
                continue
            values = rule.data.get("t", {})
            if not isinstance(values, dict):
                continue
            for language in languages:
                translation = row.get(language, "")
                forms = [rule.term] if mode == "keep" else values.get(language)
                forms = [forms] if isinstance(forms, str) else forms
                if not translation or not isinstance(forms, list) or not forms:
                    continue
                valid_forms = [form for form in forms if isinstance(form, str) and form]
                if valid_forms and not any(
                    translation_matches(translation, form, stem=mode == "stem")
                    for form in valid_forms
                ):
                    findings.append(
                        {
                            "language": language,
                            "term": rule.term,
                            "source": source,
                            "translation": translation,
                            "expected": valid_forms[0],
                            "severity": "warning" if mode == "stem" else "error",
                            "allowed_forms": valid_forms,
                        }
                    )
    return findings


def glossary_fingerprints(glossary: dict, language: str) -> dict[str, str]:
    return {rule.term: hashlib.sha256(json.dumps({
        "mode": rule.data.get("mode", "exact"), "cs": rule.data.get("cs"),
        "near": rule.data.get("near"), "t": rule.data.get("t", {}).get(language),
    }, ensure_ascii=False, sort_keys=True).encode()).hexdigest() for rule in glossary_rules(glossary)}


def glossary_coverage(
    glossary: dict[str, Any], sources: Iterable[str]
) -> list[dict[str, int | str]]:
    phrases = list(sources)
    return [
        {
            "term": rule.term,
            "matched_rows": sum(bool(rule.spans(phrase)) for phrase in phrases),
            "whole_phrase_rows": sum(
                bool(rule.spans(phrase)) and phrase.casefold() == rule.term.casefold()
                for phrase in phrases
            ),
        }
        for rule in glossary_rules(glossary)
    ]
