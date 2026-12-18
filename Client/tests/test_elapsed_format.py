"""Total elapsed time ticks in whole seconds instead of jittering tenths."""
import unittest

from native_app.window import whole_seconds_text


class WholeSecondsTests(unittest.TestCase):
    def test_rounds_down_and_formats_minutes_and_hours(self):
        cases = {None: "—", 0: "0s", 14.7: "14s", 59.99: "59s", 60: "1m 00s",
                 125.4: "2m 05s", 3600: "1h 00m 00s", 3725.9: "1h 02m 05s"}
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(whole_seconds_text(value), expected)

    def test_250ms_refreshes_change_the_label_once_per_second(self):
        labels = [whole_seconds_text(tick * 0.25) for tick in range(12)]
        self.assertEqual(labels, ["0s"] * 4 + ["1s"] * 4 + ["2s"] * 4)


if __name__ == "__main__":
    unittest.main()
