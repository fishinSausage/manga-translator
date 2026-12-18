"""Overlay mode: refined text locations and the orientation of side captions."""
import base64
from io import BytesIO
import json
import unittest
from unittest.mock import patch

from PIL import Image

from core.config import TranslationConfig
from core.osb_overlay import overlay_is_vertical
from core.services import translation
from core.services.overlay_translation import translate_overlay_page


def image(size):
    buffer = BytesIO()
    Image.new("RGB", size, "white").save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def run(locations, box=(100, 0, 140, 1000)):
    """One outside-text crop on a 1000×1000 page, with the given model reply locations."""
    config = TranslationConfig(provider="OpenAI", output_language="Korean", overlay_original=True)
    item = dict(bbox=list(box), original_bbox=list(box), is_outside_text=True)
    reply = json.dumps(dict(items={"1": "未来へホップ || 미래로 홉"}, locations=locations, outside=[]), ensure_ascii=False)
    with patch.object(translation, "_call_llm_endpoint", return_value=reply):
        result = translate_overlay_page(config, [image((40, 400))], ["image/png"], image((1000, 1000)),
                                        "image/png", [item])
    return result, item


class OverlayLocationTests(unittest.TestCase):
    def test_a_box_around_part_of_a_side_column_keeps_the_detected_box(self):
        # The model boxed only the top fifth of the column and called it horizontal.
        _result, item = run({"1": dict(bbox=[100, 0, 140, 200], orientation="horizontal")})
        self.assertEqual((item["bbox"], item.get("overlay_orientation")), ([100, 0, 140, 1000], None))

    def test_a_tighter_box_around_the_same_text_is_used(self):
        _result, item = run({"1": dict(bbox=[105, 20, 138, 980], orientation="vertical")})
        self.assertEqual((item["bbox"], item["overlay_orientation"]), ((105, 20, 138, 980), "vertical"))

    def test_empty_locations_in_any_form_are_accepted(self):
        for empty in ([], {}, None):
            result, item = run(empty)
            self.assertEqual((result, item["bbox"]), (["미래로 홉"], [100, 0, 140, 1000]))


def run_with_replies(replies, outside_text=False):
    """A speech bubble (or outside text) and a second bubble; the model gives the replies in order."""
    config = TranslationConfig(provider="OpenAI", output_language="Korean", overlay_original=True)
    items = [dict(bbox=[100, 100, 300, 400], is_outside_text=outside_text), dict(bbox=[500, 100, 700, 400])]
    responses = [json.dumps(dict(items=reply, locations={}, outside=[]), ensure_ascii=False) for reply in replies]
    with patch.object(translation, "_call_llm_endpoint", side_effect=responses) as call:
        result = translate_overlay_page(config, [image((200, 300))] * 2, ["image/png"] * 2, image((1000, 1000)),
                                        "image/png", items)
    return result, call


FAILED = "[OCR FAILED] || [OCR FAILED]"


class FailedBubbleRetryTests(unittest.TestCase):
    def test_a_bubble_marked_unreadable_is_asked_for_again_on_its_own(self):
        result, call = run_with_replies([{"1": FAILED, "2": "なんだ || 뭐야"}, {"1": "その通り || 맞아요"}])
        self.assertEqual(result, ["맞아요", "뭐야"])
        self.assertEqual(call.call_count, 2)
        retry_parts, retry_prompt = call.call_args_list[1].args[1:3]
        self.assertTrue(retry_prompt.startswith("Translate 1 numbered crops"))
        self.assertEqual(sum("NUMBERED INPUT ITEM" in part.get("text", "") for part in retry_parts), 1)
        self.assertIn('"1": {"kind": "bubble text", "bbox": [100, 100, 300, 400]}', retry_prompt)

    def test_a_second_failure_or_bad_reply_keeps_the_first_result(self):
        for retry in ({"1": FAILED}, {"1": "x || y", "2": "extra || reply"}):
            result, _call = run_with_replies([{"1": FAILED, "2": "なんだ || 뭐야"}, retry])
            self.assertEqual(result, ["[OCR FAILED]", "뭐야"])

    def test_outside_text_and_readable_pages_make_one_request(self):
        for outside_text, first in ((True, {"1": FAILED, "2": "なんだ || 뭐야"}),
                                    (False, {"1": "その通り || 맞아요", "2": "なんだ || 뭐야"})):
            _result, call = run_with_replies([first], outside_text=outside_text)
            self.assertEqual(call.call_count, 1)


class OverlayOrientationTests(unittest.TestCase):
    def test_tall_columns_stay_vertical_whatever_the_model_reported(self):
        self.assertTrue(overlay_is_vertical("horizontal", (0, 0, 40, 120)))
        self.assertTrue(overlay_is_vertical(None, (0, 0, 40, 120)))

    def test_other_boxes_follow_the_model_then_their_shape(self):
        self.assertFalse(overlay_is_vertical("horizontal", (0, 0, 40, 100)))
        self.assertTrue(overlay_is_vertical("vertical", (0, 0, 100, 40)))
        self.assertTrue(overlay_is_vertical(None, (0, 0, 40, 60)))
        self.assertFalse(overlay_is_vertical(None, (0, 0, 40, 50)))


if __name__ == "__main__":
    unittest.main()
