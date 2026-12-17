import csv
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np
from scipy.io import wavfile

import edge_audio


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def encode_wav(rate, samples):
    buffer = BytesIO()
    wavfile.write(buffer, rate, samples)
    return buffer.getvalue()


class AudioTests(unittest.TestCase):
    def test_stereo_resampling_and_features(self):
        time = np.arange(24_000, dtype=np.float32) / 48_000
        mono = (np.sin(2 * np.pi * 440 * time) * 12_000).astype(np.int16)
        audio = edge_audio.read_wav(encode_wav(48_000, np.column_stack([mono, mono])))
        self.assertEqual(len(audio), 4000)
        features = edge_audio.extract_features(audio)
        self.assertTrue(np.isfinite(features).all())
        self.assertGreater(len(features), 0)

    def test_silence_and_invalid_audio(self):
        with self.assertRaisesRegex(ValueError, "audible"):
            edge_audio.extract_features(np.zeros(1600, dtype=np.float32))
        with self.assertRaises((ValueError, EOFError)):
            edge_audio.read_wav(b"bad")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            edge_audio.read_wav(encode_wav(8000, np.array([0, np.nan], dtype=np.float32)))

    def test_integer_dot_does_not_wrap_at_int8(self):
        weights = np.full((1, 2), 127.0, dtype=np.float32).T
        q, scale = edge_audio.quantize_columns(weights)
        values = np.array([127, 127], dtype=np.float32)
        result = edge_audio.integer_layer(values, q.astype(np.int32), scale, np.zeros(1))
        np.testing.assert_allclose(result, values @ weights)

    def test_cli_reports_bad_wav(self):
        run = subprocess.run([sys.executable, str(ROOT / "edge_audio.py"), "predict",
                              str(ROOT / "requirements.txt"), "--model", str(RESULTS / "int8.npz")],
                             capture_output=True, text=True)
        self.assertEqual(run.returncode, 2)
        self.assertIn("Error:", run.stderr)


class DeliveredResultsTests(unittest.TestCase):
    def test_report_has_all_folds_and_models(self):
        report = json.loads((RESULTS / "benchmark.json").read_text())
        with (RESULTS / "speaker_scores.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 45)
        self.assertEqual(len({(r["speaker"], r["condition"], r["model"]) for r in rows}), 45)
        self.assertEqual({int(r["n"]) for r in rows}, {500})
        self.assertEqual(np.sum(report["clean_int8_confusion_matrix"]), 2500)
        self.assertLess(report["model_bytes"]["int8"], report["model_bytes"]["fp32"])

    def test_delivered_models_predict_example(self):
        sample = RESULTS / "samples" / "0_yweweler_0.wav"
        features = edge_audio.extract_features(edge_audio.read_wav(sample.read_bytes()))
        for name in ("fp32", "int8"):
            model = edge_audio.Model.load(RESULTS / f"{name}.npz")
            self.assertEqual(int(model.predict(features)), 0)
        run = subprocess.run([sys.executable, str(ROOT / "edge_audio.py"), "predict", str(sample)],
                             cwd=ROOT, check=True, capture_output=True, text=True)
        self.assertEqual(json.loads(run.stdout)["digit"], 0)


if __name__ == "__main__":
    unittest.main()
