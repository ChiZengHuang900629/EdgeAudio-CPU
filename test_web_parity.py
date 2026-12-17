"""Verify the browser inference code against the checked-in Python models."""
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess
import unittest

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from build_demo import demo_models
from edge_audio import FILTERS, WINDOW, Model, extract_features, read_wav


ROOT = Path(__file__).resolve().parent
KERNEL = {"filters": FILTERS.tolist(), "window": WINDOW.tolist()}


@unittest.skipUnless(shutil.which("node"), "Node.js is required for browser parity tests")
class BrowserParityTests(unittest.TestCase):
    def test_wavs_match_python(self):
        paths = sorted((ROOT / "results" / "samples").glob("*.wav"))
        clips = [path.read_bytes() for path in paths]
        for rate in (16000, 44100, 48000):
            mono = resample_poly(read_wav(clips[0]), rate, 8000)
            pcm = np.clip(mono * 32768, -32768, 32767).astype(np.int16)
            wav = BytesIO()
            wavfile.write(wav, rate, np.column_stack([pcm, pcm]))
            clips.append(wav.getvalue())
        rows = [[list(clip) for clip in clips], demo_models(), KERNEL]
        code = """
const {readFileSync} = require('node:fs');
const {predictWav} = require('./web/inference.js');
const [clips, models, kernel] = JSON.parse(readFileSync(0, 'utf8'));
const checks = Object.values(models).map(model => clips.map(clip =>
  predictWav(Uint8Array.from(clip).buffer, model, kernel)));
let errors = 0;
for (const bad of [new ArrayBuffer(2), new ArrayBuffer(4*1024*1024+1)]) {
  try { predictWav(bad, models.fp32, kernel); } catch { errors++; }
}
console.log(JSON.stringify({checks, errors}));
"""
        run = subprocess.run(["node", "-e", code], input=json.dumps(rows), text=True,
                             capture_output=True, check=True, cwd=ROOT)
        result = json.loads(run.stdout)
        self.assertEqual(result["errors"], 2)
        for mode, checks in zip(("fp32", "int8"), result["checks"]):
            model = Model.load(ROOT / "results" / f"{mode}.npz")
            for clip, prediction in zip(clips, checks):
                expected = model.logits(extract_features(read_wav(clip)))
                self.assertEqual(prediction["digit"], int(np.argmax(expected)))
                np.testing.assert_allclose(prediction["scores"], expected, atol=0.12)


if __name__ == "__main__":
    unittest.main()
