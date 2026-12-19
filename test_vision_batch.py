"""Run with python -B test_vision_batch.py. No model files or GPU required."""
import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import vision


def frame(value):
    return np.full((32, 96, 3), value, dtype=np.uint8)


def row(text, y=0):
    return [[[10, y], [70, y], [70, y + 18], [10, y + 18]], str(text), "0.95"]


def recognize(image):
    return [row(int(image.flat[0]))], None


class VisionBatchTests(unittest.TestCase):
    def setUp(self):
        self.engine = Mock(side_effect=recognize)
        engine_patch = patch.object(vision, "get_ocr_engine", return_value=self.engine)
        self.get_engine = engine_patch.start()
        self.get_engine._parallel = False
        self.addCleanup(engine_patch.stop)
        self.addCleanup(vision.clear_ocr_cache)

    def test_order_exact_duplicates_and_independent_boxes(self):
        crop = frame(7)[:, 3:90]
        a, blank, b, duplicate = vision.run_ocr_batch([crop, None, frame(2), crop.copy()])
        self.assertEqual(blank, [])
        self.assertEqual(a, duplicate)
        self.assertEqual((a[0]["text"], b[0]["text"]), ("7", "2"))
        self.assertEqual((a[0]["score"], a[0]["x2"], a[0]["y2"]), (0.95, 70, 18))
        a[0]["box"][0][0] = -1
        a[0]["text"] = "changed"
        self.assertEqual(duplicate[0]["box"][0][0], 10)
        self.assertEqual(vision.run_ocr(crop), duplicate)
        self.assertEqual(self.engine.call_count, 2)

    def test_pixel_shape_dtype_and_engine_changes_miss_cache(self):
        f = frame(4)
        vision.run_ocr(f)
        f[-1, -1, -1] += 1
        vision.run_ocr(f)
        vision.run_ocr(f.reshape(96, 32, 3))
        vision.run_ocr(f.view(np.int8))
        self.assertEqual(self.engine.call_count, 4)
        self.get_engine.return_value = lambda image: ([row("new")], None)
        self.assertEqual(vision.run_ocr(f)[0]["text"], "new")

    def test_lru_eviction_and_explicit_clear(self):
        with patch.object(vision, "_OCR_CACHE_LIMIT", 2):
            for value in [1, 2, 1, 3, 1, 2]:
                vision.run_ocr(frame(value))
            self.assertEqual(self.engine.call_count, 4)
        vision.clear_ocr_cache()
        vision.run_ocr(frame(2))
        self.assertEqual(self.engine.call_count, 5)

    def test_empty_inputs_and_missing_engine(self):
        self.assertEqual(vision.run_ocr_batch([]), [])
        self.get_engine.assert_not_called()
        self.assertEqual(vision.run_ocr_batch([None, frame(1)[:0]]), [[], []])
        self.engine.assert_not_called()
        for missing in (None, False):
            self.get_engine.return_value = missing
            self.assertEqual(vision.run_ocr_batch([frame(1), frame(2)]), [[], []])

    def test_failure_isolated_and_retryable_but_no_text_cached(self):
        self.engine.side_effect = [RuntimeError(), (None, None), recognize(frame(3)), recognize(frame(1))]
        a, b, c = vision.run_ocr_batch(map(frame, [1, 2, 3]))
        self.assertEqual((a, b, c[0]["text"]), ([], [], "3"))
        self.assertEqual(vision.run_ocr(frame(2)), [])
        self.assertEqual(vision.run_ocr(frame(1))[0]["text"], "1")
        self.assertEqual(self.engine.call_count, 4)

    def test_parallel_error_retries_only_failure_then_stays_serial(self):
        owner = threading.current_thread()
        calls = []

        def infer(image):
            worker = threading.current_thread() is not owner
            value = int(image.flat[0])
            calls.append((value, worker))
            if worker and value == 2:
                raise RuntimeError("concurrent inference failed")
            return recognize(image)

        self.get_engine._parallel = True
        self.engine.side_effect = infer
        rows = vision.run_ocr_batch([frame(2), frame(1), frame(2)])
        self.assertEqual([r[0]["text"] for r in rows], ["2", "1", "2"])
        self.assertCountEqual(calls, [(1, True), (2, True), (2, False)])
        vision.run_ocr_batch([frame(3), frame(4)])
        self.assertEqual(calls[-2:], [(3, False), (4, False)])

    def test_symbol_axis_matches_single_and_reuses_right_crop(self):
        self.engine.return_value = ([row(65764 - i * 100, 100 * i) for i in range(4)], None)
        self.engine.side_effect = None
        first = np.zeros((400, 500, 3), np.uint8)
        second = first.copy()
        second[:, :390] = 255
        fits = vision.fit_symbol_price_axis_from_right_ocr_batch([first, None, second], "BTCUSD")
        self.assertIsNone(fits[1])
        self.assertAlmostEqual(fits[0]["scale"], -1.0)
        self.assertEqual(fits[0], fits[2])
        self.assertEqual(fits[0], vision.fit_symbol_price_axis_from_right_ocr(first, "BTCUSD"))
        self.assertEqual(self.engine.call_count, 1)
        self.assertEqual(self.engine.call_args.args[0].shape, (400, 110, 3))

    def test_chart_symbol_keeps_all_three_scales(self):
        self.engine.side_effect = [(None, None), ([row("BTCUSD")], None), (None, None)]
        self.assertEqual(vision.recognize_chart_symbol(frame(1))["symbol"], "BTCUSD")
        self.assertEqual([call.args[0].shape[0] for call in self.engine.call_args_list], [32, 64, 96])

    def test_last_accepted_green_template_skips_ocr(self):
        image = np.full((240, 320, 3), 255, np.uint8)
        image[50:110, 200:315] = (145, 165, 47)
        image[130:175, 200:315] = (145, 165, 47)
        with patch.object(vision, "recognize_price_from_green_tag_crop", side_effect=[4321.5, 4321.6]):
            self.assertEqual(vision.recognize_current_price_tag(image), 4321.6)
        self.get_engine.assert_not_called()


if __name__ == "__main__":
    unittest.main()
