from lib.envelope import EnvelopeBuilder
from lib.glossary import glossary_coverage, lint_glossary


def test_glossary_modes_override_near_case_and_language_filtering():
    glossary = {
        "terms": {
            "Exact": {"mode": "exact", "t": {"es": "Exacto", "fr": "Exact"}},
            "Chest": {
                "mode": "stem",
                "note": "Use the container sense.",
                "except": ["abilities.po"],
                "t": {"es": ["Cofre", "Cofres"], "fr": "Coffre"},
            },
            "Chaos": {
                "mode": "stem",
                "cs": True,
                "near": r"\bFaction\b",
                "t": {"es": "Caos"},
            },
            "Ignored": {"mode": "skip", "t": {"es": "Ignorado"}},
            "Brand": {"mode": "keep"},
            "Hero": {"mode": "exact", "t": {"es": "Viejo"}},
        },
        "manual": {"Hero": {"mode": "stem", "t": {"es": "Héroe", "fr": "Héros"}}},
    }
    phrases = [
        "Exact",
        "Exact value",
        "Open Chests",
        "Chaos Faction",
        "chaos Faction",
        "Chaos everywhere",
        "Ignored",
        "Brand name",
        "Heroic",
    ]
    rows = [{"en": phrase, "es": ""} for phrase in phrases]
    builder = EnvelopeBuilder(glossary, rows, "en", ["es"], ["fr"])
    batch = builder.build(
        [(phrase, None) for phrase in phrases],
        {phrase: index for index, phrase in enumerate(phrases)},
    ).model_dump(exclude_none=True)

    assert batch["glossary"] == [
        {
            "term": "Exact",
            "mode": "exact",
            "t": {"es": "Exacto", "fr": "Exact"},
        },
        {
            "term": "Chest",
            "mode": "stem",
            "note": "Use the container sense.",
            "except": ["abilities.po"],
            "t": {"es": ["Cofre", "Cofres"], "fr": "Coffre"},
        },
        {
            "term": "Chaos",
            "mode": "stem",
            "cs": True,
            "near": r"\bFaction\b",
            "t": {"es": "Caos"},
        },
        {"term": "Brand", "mode": "keep"},
        {
            "term": "Hero",
            "mode": "stem",
            "t": {"es": "Héroe", "fr": "Héros"},
        },
    ]
    assert all(set(entry.get("t", {})) <= {"es", "fr"} for entry in batch["glossary"])


def test_prompt_selection_and_lint_share_glossary_matching():
    glossary = {
        "terms": {
            "Chaos": {
                "mode": "stem",
                "cs": True,
                "near": r"\bFaction\b",
                "t": {"es": "Caos"},
            }
        }
    }
    rows = [
        {"en": "Chaos Faction", "es": "Facción del desorden"},
        {"en": "chaos Faction", "es": "Facción del desorden"},
        {"en": "Chaos everywhere", "es": "Desorden"},
    ]

    builder = EnvelopeBuilder(glossary, rows, "en", ["es"], [])
    selected = builder.build(
        [(row["en"], None) for row in rows],
        {row["en"]: index for index, row in enumerate(rows)},
    ).model_dump(exclude_none=True)

    assert [entry["term"] for entry in selected["glossary"]] == ["Chaos"]
    assert lint_glossary(glossary, rows, "en", ["es"]) == [
        {
            "language": "es",
            "term": "Chaos",
            "source": "Chaos Faction",
            "translation": "Facción del desorden",
            "expected": "Caos",
            "severity": "warning",
            "allowed_forms": ["Caos"],
        }
    ]
    assert glossary_coverage(glossary, (row["en"] for row in rows)) == [
        {"term": "Chaos", "matched_rows": 1, "whole_phrase_rows": 0}
    ]


def test_references_and_neighbor_examples_are_optional():
    glossary = {
        "terms": {
            "Tina": {"mode": "stem", "t": {"pl": "Tina"}},
            "Rayne": {"mode": "stem", "t": {"pl": "Rayne"}},
        }
    }
    rows = [
        {"en": "Tina Pack", "ru": "Набор Тины", "pl": ""},
        {"en": "Rayne Pack", "ru": "", "pl": "Pakiet Rayne"},
        {"en": "Standalone", "ru": "", "pl": "Samodzielny"},
    ]
    builder = EnvelopeBuilder(glossary, rows, "en", ["pl"], ["ru"])

    batch = builder.build(
        [("Tina Pack", "Shop item"), ("Standalone", None)],
        {"Tina Pack": 0, "Standalone": 2},
    ).model_dump(exclude_none=True)

    assert batch["phrases"][0] == {
        "phrase": "Tina Pack",
        "context": "Shop item",
        "reference": {"ru": "Набор Тины"},
        "examples": [{"phrase": "Rayne Pack", "t": {"pl": "Pakiet Rayne"}}],
    }
    assert batch["phrases"][1] == {"phrase": "Standalone"}


def test_glossary_is_limited_by_phrase_frequency_and_may_be_absent():
    terms = {
        f"Token{index:02}": {"mode": "stem", "t": {"es": str(index)}}
        for index in range(21)
    }
    all_terms = " ".join(terms)
    rows = [{"en": all_terms}, {"en": "Token20 again"}]
    builder = EnvelopeBuilder({"terms": terms}, rows, "en", ["es"], [])

    batch = builder.build(
        [(all_terms, None), ("Token20 again", None)],
        {all_terms: 0, "Token20 again": 1},
    ).model_dump(exclude_none=True)

    assert len(batch["glossary"]) == 20
    assert batch["glossary"][0]["term"] == "Token20"
    assert "Token19" not in {entry["term"] for entry in batch["glossary"]}
    assert builder.last_omitted_glossary == [("Token19", 1)]

    no_glossary = EnvelopeBuilder({}, [{"en": "Hello"}], "en", ["es"], [])
    assert no_glossary.build([("Hello", None)], {"Hello": 0}).model_dump(
        exclude_none=True
    ) == {"phrases": [{"phrase": "Hello"}]}
