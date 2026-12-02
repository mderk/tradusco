import csv
import json
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from audit_translations import audit_project
from lib.envelope import EnvelopeBuilder
from lib.glossary import glossary_fingerprints, lint_glossary
from lib.lint import lint_rows, number_values
from lib.TranslationProject import TranslationProject


ROOT = Path(__file__).parents[1]
GLOSSARY = {"manual": {
    "Kinky Pass": {"mode": "word", "t": {"ru": ["Kinky Pass"], "ja": ["キンキーパス"], "zh-tw": ["情趣通行證"], "ko": ["Kinky Pass"]}},
    "Zara": {"mode": "word", "t": {"ru": ["Зара", "Зару", "Зарой"], "zh-tw": ["薩拉"]}},
}}


def project(tmp_path, rows, glossary=GLOSSARY):
    engine = tmp_path / "project"
    engine.mkdir()
    config = {"baseLanguage": "en", "languages": ["en", "ru", "ja", "zh-tw"], "sourceFile": "translations.csv"}
    (engine / "config.json").write_text(json.dumps(config))
    (engine / "glossary.json").write_text(json.dumps(glossary))
    with (engine / "translations.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=config["languages"])
        writer.writeheader()
        writer.writerows(rows)
    return engine


def test_embedded_names_are_shared_by_prompt_and_lint_with_explicit_inflections():
    rows = [
        {"en": "Get dates with Zara!", "ru": "Открой свидания с Зарой!"},
        {"en": "Gather 50 to summon Zara", "ru": "Собери 50, чтобы призвать Зару"},
        {"en": "Get dates with Zara!", "ru": "Открой свидания с Заразой!"},
        {"en": "Get dates with Zaragoza!", "ru": "Открой свидания с Сарагосой!"},
    ]
    findings = lint_glossary(GLOSSARY, rows, "en", ["ru"])
    assert [f["translation"] for f in findings] == ["Открой свидания с Заразой!"]
    assert findings[0]["severity"] == "error"
    builder = EnvelopeBuilder(GLOSSARY, rows[:1], "en", ["ru"], [])
    prompt = builder.build([(rows[0]["en"], None)], {rows[0]["en"]: 0}).model_dump()
    assert prompt["glossary"][0]["term"] == "Zara"
    assert prompt["glossary"][0]["t"]["ru"] == ["Зара", "Зару", "Зарой"]


def test_brand_is_contiguous_and_works_in_unspaced_text_and_as_standalone():
    rows = [
        {"en": "Use Kinky Pass now!", "ja": "今すぐキンキーパスを利用！", "zh-tw": "立即使用性趣通行證！"},
        {"en": "Kinky Pass", "ja": "Kinky Pass", "zh-tw": "情趣通行證"},
        {"en": "Use Kinky Passage!", "ja": "別の名称", "zh-tw": "別的名稱"},
    ]
    findings = lint_glossary(GLOSSARY, rows, "en", ["ja", "zh-tw"])
    assert {(f["source"], f["language"]) for f in findings} == {("Use Kinky Pass now!", "zh-tw"), ("Kinky Pass", "ja")}
    assert lint_glossary({"manual": {"Kinky Pass": {"mode": "word", "t": {"ru": "Kinky Pass"}}}},
                        [{"en": "Kinky Pass", "ru": "Pass x Kinky"}], "en", ["ru"])
    assert not lint_glossary(GLOSSARY, [{"en": "Use Kinky Pass", "ko": "Kinky Pass로 보상을 받아!"}], "en", ["ko"])


def test_exact_scope_and_legacy_stem_warnings_are_preserved():
    glossary = {"manual": {"Title": {"mode": "exact", "t": {"ru": "Название"}},
                            "Zara": {"mode": "stem", "t": {"ru": "Зара"}}}}
    findings = lint_glossary(glossary, [{"en": "Title screen", "ru": "Экран"}, {"en": "Summon Zara", "ru": "Призови Зару"}], "en", ["ru"])
    assert len(findings) == 1 and findings[0]["severity"] == "warning"


@pytest.mark.parametrize("source,translation,lang", [
    ("Get 1,250.5 gems and 25%", "Obtiens 1\u202f250,5 gemmes et 25 %", "fr"),
    ("Get 1,250 gems", "Erhalte 1.250 Edelsteine", "de"),
    ("Get 12.5%", "احصل على ١٢٫٥٪", "ar"),
    ("Gather 50 to summon Zara", "50個集めてザラを召喚", "ja"),
    ("Gather 50 to summon Zara", "收集50个以召唤扎拉", "zh-cn"),
    ("Gather 50 to summon Zara", "50개를 모아 자라 소환", "ko"),
])
def test_local_number_formats(source, translation, lang):
    assert number_values(source, "en") == number_values(translation, lang)


def test_exact_errors_and_advisory_warnings_are_separate():
    rows = [{"en": "Get 50 and {n}: https://example.com/reward", "ru": "Получи 55"},
            {"en": "This is a long untranslated phrase", "ru": "This is a long untranslated phrase"}]
    findings = lint_rows(rows, "en", ["ru"], {}, {})
    assert {(f["code"], f["severity"]) for f in findings} == {("placeholder_mismatch", "error"), ("numbers", "warning"), ("links", "warning"), ("unchanged_source", "warning")}
    assert not lint_rows(rows[1:], "en", ["ru"], {"lint": {"unchangedSources": [rows[1]["en"]]}}, {})
    keep = {"manual": {rows[1]["en"]: {"mode": "keep"}}}
    assert not lint_rows(rows[1:], "en", ["ru"], {}, keep)


def test_scoped_lint_only_scans_selected_glossary_rows(monkeypatch):
    rows = [{"en": "Selected", "ru": "Выбрано"}, {"en": "Unrelated", "ru": "Другое"}]
    scanned = []

    def scan(_glossary, selected_rows, _base, _languages):
        scanned.extend(selected_rows)
        return []

    monkeypatch.setattr("lib.lint.lint_glossary", scan)
    lint_rows(rows, "en", ["ru"], {}, {}, only_cells={("Selected", "ru")})
    assert scanned == rows[:1]
    scanned.clear()
    lint_rows(rows, "en", ["ru"], {}, {})
    assert scanned == rows


def test_audit_is_scoped_and_csv_without_progress_is_only_a_warning(tmp_path):
    engine = project(tmp_path, [{"en": "Get dates with Zara!", "ru": "Открой свидания с Зарой!"},
                                {"en": "Old {n}", "ru": "Старое"}])
    (engine / "ru").mkdir()
    (engine / "ru/progress.json").write_text(json.dumps({"Old {n}": "Битое старое"}))
    report = audit_project(project_dir=engine, langs=["ru"], max_samples=10, only_keys={"Get dates with Zara!"})
    assert len(report.per_language) == 1
    assert [(f["code"], f["severity"]) for f in report.issues] == [("csv_without_progress", "warning")]
    assert report.per_language[0].progress_entries == 0
    with pytest.raises(ValueError, match="unknown source"):
        audit_project(project_dir=engine, langs=["ru"], max_samples=10, only_keys={"Absent"})


def test_changed_glossary_checks_affected_old_rows_but_not_unrelated_history(tmp_path):
    engine = project(tmp_path, [{"en": "Current", "ru": "Текущее"},
                                {"en": "Get dates with Zara!", "ru": "Открой свидания с Тией!"},
                                {"en": "Old {n}", "ru": "Битое старое"}])
    old = {"manual": {"Zara": {"mode": "exact", "t": {"ru": "Зара"}}}}
    (engine / "lint-glossary.json").write_text(json.dumps({"ru": glossary_fingerprints(old, "ru")}))
    report = audit_project(project_dir=engine, langs=["ru"], max_samples=10, only_keys={"Current"})
    assert [(f["source"], f["code"]) for f in report.issues] == [("Get dates with Zara!", "glossary")]
    assert set(report.checked_keys) == {"Current", "Get dates with Zara!"}


def test_export_cannot_bypass_lint_and_does_not_export_other_keys(tmp_path):
    engine = project(tmp_path, [{"en": "Get dates with Zara!", "ru": "Открой свидания с Тией!"},
                                {"en": "Old {n}", "ru": "Старое"}])
    catalog = tmp_path / "catalog.csv"
    catalog.write_bytes((engine / "translations.csv").read_bytes())
    catalog.write_text(catalog.read_text().replace("Открой свидания с Тией!", "Старый перевод"))
    original = catalog.read_bytes()
    config = tmp_path / "integration.json"
    config.write_text(json.dumps({"projectDir": "project", "sourceCsv": "catalog.csv"}))
    keys = tmp_path / "keys.json"
    keys.write_text(json.dumps(["Get dates with Zara!"]))
    command = [str(ROOT / ".venv/bin/python"), str(ROOT / "review_translations.py"), "export", "--config", str(config), "--langs", "ru", "--only-keys-file", str(keys)]
    preview = json.loads(subprocess.run(command, check=True, capture_output=True, text=True).stdout)
    assert preview["lint"]["errors"] == 1
    result = subprocess.run([*command, "--write", "--expect", preview["revision"]], capture_output=True, text=True)
    assert result.returncode != 0 and "export blocked" in result.stderr
    assert catalog.read_bytes() == original
    # Repair the selected value; unrelated malformed translation remains untouched.
    source = engine / "translations.csv"
    source.write_text(source.read_text().replace("Открой свидания с Тией!", "Открой свидания с Зарой!"))
    preview = json.loads(subprocess.run(command, check=True, capture_output=True, text=True).stdout)
    assert preview["lint"]["errors"] == 0
    subprocess.run([*command, "--write", "--expect", preview["revision"]], check=True, capture_output=True)
    assert "Открой свидания с Зарой!" in catalog.read_text()
    assert "Old {n},Старое" in catalog.read_text()


def test_exact_source_whitespace_is_preserved_in_progress_lookup(tmp_path):
    engine = project(tmp_path, [{"en": "Buy Kinky Pass ", "ru": "Купи Kinky Pass "}])
    (engine / "ru").mkdir()
    (engine / "ru/progress.json").write_text(json.dumps({"Buy Kinky Pass ": "Купи Kinky Pass "}))
    report = audit_project(project_dir=engine, langs=["ru"], max_samples=10, only_keys={"Buy Kinky Pass "})
    assert not report.issues


async def test_direct_translation_rejects_unknown_keys_before_model_work():
    translator = object.__new__(TranslationProject)
    translator.storage = AsyncMock()
    translator.storage.load_translations.return_value = [{"en": "Known"}]
    translator.project_id = "test"
    translator.base_language = "en"
    with pytest.raises(ValueError, match="unknown source"):
        await translator._translate_pass(model="unused", method="auto", delay_seconds=0,
                                         max_retries=0, batch_size=1, batch_max_input_tokens=100,
                                         regenerate=False, only_keys={"Unknown"}, fallback_model=None, driver=None)
    translator.storage.load_glossary.assert_not_called()
