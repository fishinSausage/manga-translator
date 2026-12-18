"""Later pages see earlier pages' translations, so names and speech levels stay consistent."""
from pathlib import Path
from types import SimpleNamespace
import unittest

from core.pipeline import _build_previous_context_texts, _context_pairs
from core.services.translation import _build_system_prompt_translation, _format_previous_context_texts


class PreviousTranslationContextTests(unittest.TestCase):
    def test_each_source_line_is_paired_with_its_translation(self):
        sources = ['陽翔くん、待って！', '遅いぞ、結衣', 'ドン', '……']
        translations = ['하루토, 기다려!', '늦었잖아, 유이', '[Google: Translation failed]', '[OCR FAILED]']
        self.assertEqual(_context_pairs(sources, translations), [
            '陽翔くん、待って！ || 하루토, 기다려!', '遅いぞ、結衣 || 늦었잖아, 유이', 'ドン', '……'])
        # A missing translation keeps the source line; bracketed text that is not a failure is kept.
        self.assertEqual(_context_pairs(['看板', '名前'], ['[시스템 메시지]']),
                         ['看板 || [시스템 메시지]', '名前'])

    def test_pairs_from_finished_pages_reach_the_next_page(self):
        pages = [Path(f'{index:03}.png') for index in range(4)]
        history = {pages[0]: _context_pairs(['陽翔くん'], ['하루토']),
                   pages[2]: _context_pairs(['結衣'], ['유이'])}
        config = SimpleNamespace(translation=SimpleNamespace(previous_context_text_count=3))
        self.assertEqual(_build_previous_context_texts(pages, 3, config, history),
                         [['陽翔くん || 하루토'], ['結衣 || 유이']])

    def test_prompt_explains_and_lists_the_translations_already_used(self):
        section = _format_previous_context_texts([['陽翔くん || 하루토', 'ドン']])
        self.assertIn('1: 陽翔くん || 하루토\n2: ドン', section)
        self.assertIn('then ` || ` and the translation already used', section)
        for images in (0, 1):
            prompt = _build_system_prompt_translation('Korean', 'one-step', 'rtl',
                previous_context_image_count=images, previous_context_text_count=1)
            self.assertIn('reuse its exact spellings', prompt)
            self.assertIn('speech level', prompt)

    def test_every_page_decides_each_line_s_speaker_including_off_panel_voices(self):
        # A phone call's other end must not take the visible character's speech level.
        for mode in ('one-step', 'two-step'):
            prompt = _build_system_prompt_translation('Korean', mode, 'rtl')
            self.assertIn('decide who says each line and to whom', prompt)
            self.assertIn('the other end of a phone call', prompt)
            self.assertIn('never takes the speech level of a neighbouring line by another speaker', prompt)


if __name__ == '__main__':
    unittest.main()
