"""Per-manga glossary: learned from replies and sent with every request."""
import base64
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image

from core.config import TranslationConfig
from core.glossary import PROMPT_NAME_LIMIT, MangaGlossary, attach, empty, format_for_prompt, merge, prompt_names
from core.services import translation
from core.services.overlay_translation import translate_overlay_page
from native_app.library_store import LibraryStore


def name(source, target, **fields):
    return dict(dict(source=source, target=target, aliases=[], kind="character", seen=1), **fields)


def speech(speaker, listener, level, address=""):
    return dict(speaker=speaker, listener=listener, level=level, address=address)


class GlossaryMergeTests(unittest.TestCase):
    def test_new_names_are_added_and_repeats_only_counted(self):
        data = empty()
        merge(data, dict(names=[dict(source="陽翔", target="하루토", aliases=["はると"], kind="character"),
                                dict(source="<BN>結衣</BN>", target="유이", kind="unknown")]))
        self.assertEqual([(e["source"], e["target"], e["aliases"], e["kind"]) for e in data["names"]],
                         [("陽翔", "하루토", ["はると"], "character"), ("結衣", "유이", [], "other")])
        # The katakana spelling matches the stored hiragana alias.
        merge(data, dict(names=[dict(source="ハルト", target="하루토")]))
        self.assertEqual((len(data["names"]), data["names"][0]["seen"]), (2, 2))

    def test_a_name_correction_needs_two_reports_in_a_row(self):
        data = dict(empty(), names=[name("陽翔", "하루또", pending={})])
        self.assertEqual(merge(data, dict(names=[dict(source="陽翔", target="하루토", aliases=["ハルト"])])), 1)
        entry = data["names"][0]
        self.assertEqual((entry["target"], entry["aliases"], entry["pending"]), ("하루또", ["ハルト"], dict(target="하루토")))
        merge(data, dict(names=[dict(source="ハルト", target="하루또")]))  # Confirms the stored one.
        self.assertEqual(entry["pending"], {})
        merge(data, dict(names=[dict(source="陽翔", target="하루토")]))
        self.assertEqual(merge(data, dict(names=[dict(source="ハルト", target="하루토")])), 1)
        self.assertEqual((entry["target"], entry["pending"]), ("하루토", {}))

    def test_a_corrected_name_renames_its_speech_rows(self):
        data = dict(empty(), names=[name("陽翔", "하루또", pending=dict(target="하루토"))],
                    speech=[dict(speech("하루또", "", "반말"), pending={}, seen=1),
                            dict(speech("유이", "하루또", "해요체", "하루또 군"), pending={}, seen=1),
                            dict(speech("유이", "하루토", "반말"), pending={}, seen=1),
                            dict(speech("유이", "", "해요체", "하루또 군"), pending={}, seen=1)])
        merge(data, dict(names=[dict(source="陽翔", target="하루토")]))
        # 유이 -> 하루토 was already recorded under the corrected name, so that row wins.
        self.assertEqual([(e["speaker"], e["listener"], e["level"], e["address"]) for e in data["speech"]],
                         [("하루토", "", "반말", ""), ("유이", "하루토", "반말", ""), ("유이", "", "해요체", "하루토 군")])
        self.assertEqual(format_for_prompt(data).count("하루또"), 0)

    def test_a_new_speech_level_needs_two_reports_in_a_row(self):
        data = empty()
        merge(data, dict(speech=[speech("유이", "하루토", "해요체", "하루토 군"), speech("하루토", "", "반말")]))
        self.assertEqual([(e["level"], e["address"]) for e in data["speech"]],
                         [("해요체", "하루토 군"), ("반말", "")])  # New pairs apply at once.
        self.assertEqual(merge(data, dict(speech=[speech("유이", "하루토", "반말")])), 0)
        self.assertEqual((data["speech"][0]["level"], data["speech"][0]["pending"]), ("해요체", dict(level="반말")))
        self.assertEqual(merge(data, dict(speech=[speech("유이", "하루토", "반말", "하루토")])), 1)
        self.assertEqual((data["speech"][0]["level"], data["speech"][0]["address"], data["speech"][0]["pending"]),
                         ("반말", "하루토 군", dict(address="하루토")))

    def test_a_report_of_the_stored_level_cancels_a_pending_change(self):
        data = empty()
        merge(data, dict(speech=[speech("유이", "하루토", "해요체")]))
        for level in ("반말", "해요체", "반말"):  # One stray report, then a confirmation of the old level.
            merge(data, dict(speech=[speech("유이", "하루토", level)]))
        self.assertEqual((data["speech"][0]["level"], data["speech"][0]["pending"]), ("해요체", dict(level="반말")))

    def test_a_row_without_a_listener_keeps_no_form_of_address(self):
        data = empty()
        merge(data, dict(speech=[speech("이타도리 유지", "", "해요체", "선배"), speech("사사키", "", "", "선배")]))
        merge(data, dict(speech=[speech("이타도리 유지", "", "해요체", "할아버지")]))
        self.assertEqual([(e["speaker"], e["level"], e["address"], e["pending"]) for e in data["speech"]],
                         [("이타도리 유지", "해요체", "", {})])
        # Rows saved before this rule lose the address when loaded.
        raw = dict(speech=[dict(speech("이타도리 유지", "", "해요체", "선배"), pending=dict(address="할아버지"))])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "1.json"
            path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
            stored = MangaGlossary(path).load()["speech"][0]
        self.assertEqual((stored["address"], stored["pending"]), ("", {}))

    def test_malformed_and_ordinary_suggestions_are_ignored(self):
        data = empty()
        self.assertEqual(merge(data, dict(names=[dict(source="x" * 41, target="긴 이름"), "陽翔",
                                                 dict(source="Tokyo", target="tokyo"), dict(source="", target="a")],
                                          speech=[dict(speaker="유이", listener="하루토")])), 0)
        self.assertEqual(data, empty())
        self.assertEqual(merge(data, ["not", "a", "dict"]), 0)

    def test_prompt_lists_names_and_speech_levels(self):
        data = dict(empty(), names=[name("陽翔", "하루토", aliases=["はると"])],
                    speech=[dict(speech("유이", "", "해요체"), pending=dict(level="반말"), seen=1),
                            dict(speech("유이", "하루토", "반말", "하루토"), pending={}, seen=1)])
        text = format_for_prompt(data)
        self.assertIn("- 陽翔 / はると => 하루토 (character)", text)
        self.assertIn("- 유이 -> no particular listener: 해요체", text)
        self.assertIn('- 유이 -> 하루토: 반말; calls them "하루토"', text)

    def test_above_the_limit_recent_and_frequent_names_are_kept_in_stored_order(self):
        names = [name(f"名前{index}", f"이름{index}") for index in range(PROMPT_NAME_LIMIT + 3)]
        names[5]["seen"] = 9
        recent = names[-1]
        chosen = prompt_names(names, [["遅いぞ、" + recent["source"] + "！"]])
        self.assertEqual(len(chosen), PROMPT_NAME_LIMIT)
        self.assertIn(recent, chosen)
        self.assertIn(names[5], chosen)
        self.assertEqual(chosen, sorted(chosen, key=names.index))
        self.assertEqual(prompt_names(names[:10]), names[:10])


class GlossaryRequestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "glossaries" / "30013.json"

    def test_file_is_updated_from_reply_and_sent_with_the_next_request(self):
        config = TranslationConfig(provider="OpenAI", output_language="Korean")
        self.assertEqual(translation._format_glossary_section(config), "")
        attach(config, self.path)
        first = translation._format_glossary_section(config)
        self.assertNotIn("SERIES GLOSSARY", first)  # Nothing learned yet,
        self.assertIn('add a top-level "glossary" key', first)  # but new entries are requested.
        reply = '```json\n' + json.dumps({"1": "陽翔くん || 하루토 군", "glossary": {
            "names": [{"source": "陽翔", "target": "하루토", "kind": "character"}],
            "speech": [{"speaker": "유이", "listener": "하루토", "level": "반말", "address": "하루토"}]}},
            ensure_ascii=False) + '\n```'
        translation._update_batch_glossary(config, reply)
        stored = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(stored["names"][0]["target"], "하루토")
        second = translation._format_glossary_section(config)
        # The fixed instruction comes first, so only the glossary's end changes between pages.
        self.assertTrue(second.startswith(first))
        self.assertIn("- 陽翔 => 하루토 (character)", second)
        self.assertIn('- 유이 -> 하루토: 반말; calls them "하루토"', second)
        self.assertNotIn("GLOSSARY UPDATES", translation._format_glossary_section(config, learn=False))
        # Replies without suggestions, and non-JSON replies, change nothing.
        for response in ('{"1": "a || b"}', "1: a || b", None):
            translation._update_batch_glossary(config, response)
        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8")), stored)

    def test_pending_corrections_survive_between_batches(self):
        glossary = MangaGlossary(self.path)
        glossary.save(dict(empty(), names=[name("陽翔", "하루또")],
                           speech=[dict(speech("유이", "하루또", "해요체"), seen=1)]))
        glossary.merge(dict(names=[dict(source="陽翔", target="하루토")], speech=[speech("유이", "하루또", "반말")]))
        stored = MangaGlossary(self.path).load()
        self.assertEqual((stored["names"][0]["pending"], stored["speech"][0]["pending"]),
                         (dict(target="하루토"), dict(level="반말")))
        self.assertEqual(MangaGlossary(self.path).merge(dict(names=[dict(source="陽翔", target="하루토")])), 1)
        self.assertEqual(MangaGlossary(self.path).load()["speech"][0]["listener"], "하루토")

    def test_overlay_request_sends_the_glossary_and_learns_from_its_reply(self):
        def image(size):
            buffer = BytesIO()
            Image.new("RGB", size, "white").save(buffer, format="PNG")
            return base64.b64encode(buffer.getvalue()).decode()

        MangaGlossary(self.path).save(dict(empty(), names=[name("結衣", "유이")]))
        config = TranslationConfig(provider="OpenAI", output_language="Korean", overlay_original=True,
                                   previous_context_text_count=3)
        attach(config, self.path)
        reply = json.dumps({"items": {"1": "陽翔くん || 하루토 군"}, "locations": {}, "outside": [],
                            "glossary": {"names": [{"source": "陽翔", "target": "하루토"}], "speech": []}},
                           ensure_ascii=False)
        with patch.object(translation, "_call_llm_endpoint", return_value=reply) as call:
            for _page in range(2):
                result = translate_overlay_page(config, [image((40, 40))], ["image/png"], image((200, 300)),
                    "image/png", [dict(bbox=[10, 10, 50, 50])], previous_context_texts=[["結衣 || 유이"]])
        self.assertEqual(result, ["하루토 군"])
        first_prompt, first = call.call_args_list[0].args[2], call.call_args_list[0].kwargs
        second = call.call_args_list[1].kwargs
        # The glossary ends the system prompt, where the next page's request repeats it.
        self.assertTrue(first["system_prompt"].endswith("- 結衣 => 유이 (character)\n"))
        self.assertIn('add a top-level "glossary" key', first["system_prompt"])
        self.assertNotIn("SERIES GLOSSARY", first_prompt)
        self.assertTrue(second["system_prompt"].startswith(first["system_prompt"]))
        self.assertTrue(second["system_prompt"].endswith("- 陽翔 => 하루토 (other)\n"))
        self.assertEqual([e["source"] for e in MangaGlossary(self.path).load()["names"]], ["結衣", "陽翔"])


class GlossaryAppTests(unittest.TestCase):
    def test_each_catalog_manga_has_its_own_file_and_fixtures_have_none(self):
        store = LibraryStore(Path("library"))
        self.assertEqual(store.glossary_path("30013"), Path("library/glossaries/30013.json"))
        for invalid in ("dev:after-the-rain", "../30013", "0", None):
            with self.assertRaises(ValueError):
                store.glossary_path(invalid)

    def test_batch_specification_carries_the_glossary(self):
        from native_app.engine import BatchWorker
        worker = BatchWorker([], dict(api_key="local-test-only", model="local-test-only"))
        self.assertIsNone(worker.specification()["glossary"])
        worker.glossary_path = "library/glossaries/30013.json"
        self.assertEqual(worker.specification()["glossary"], "library/glossaries/30013.json")


if __name__ == "__main__":
    unittest.main()
