"""Build the offline demo and GitHub Pages entry point from the checked-in models."""
from base64 import b64encode
from hashlib import sha256
from html import escape
import json
from pathlib import Path

import numpy as np

from edge_audio import FILTERS, WINDOW


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
WORDS = "zero one two three four five six seven eight nine".split()


def demo_models():
    models = {}
    for name in ("fp32", "int8"):
        with np.load(RESULTS / f"{name}.npz", allow_pickle=False) as model:
            models[name] = {key: (model[key].T if key in {"w1", "w2", "q1", "q2"}
                                  else model[key]).tolist() for key in model.files}
    return models


def results_rows():
    report = json.loads((RESULTS / "benchmark.json").read_text())
    accuracy = {(row["condition"], row["model"]): row["accuracy"] for row in report["aggregate"]}
    sizes = report["model_bytes"]
    latency = report["warm_benchmark_ms"]
    return [
        ("乾淨語音準確率 · FP32 → INT8", f"{accuracy['clean', 'fp32']:.2%}", f"{accuracy['clean', 'int8']:.2%}"),
        ("5 dB 白噪音準確率 · FP32 噪音增強前 → 後", f"{accuracy['awgn_5db', 'clean_only_fp32']:.2%}", f"{accuracy['awgn_5db', 'fp32']:.2%}"),
        ("模型檔大小 · FP32 → INT8", f"{sizes['fp32']/1024:.1f} KiB", f"{sizes['int8']/1024:.1f} KiB"),
        ("Linux CPU p95 · FP32 → INT8", f"{latency['fp32']['wav']['p95_ms']:.3f} ms", f"{latency['int8']['wav']['p95_ms']:.3f} ms"),
    ]


def main():
    sample_data = {}
    for i, word in enumerate(WORDS):
        path = RESULTS / "samples" / f"{i}_yweweler_0.wav"
        sample_data[str(i)] = {"word": word, "bytes": b64encode(path.read_bytes()).decode("ascii")}
    data = dict(models=demo_models(), kernel=dict(filters=FILTERS.tolist(), window=WINDOW.tolist()),
                samples=sample_data)
    table = "\n".join(
        f'<tr><th scope="row">{escape(label)}</th><td>{escape(base)}</td><td>{escape(value)}</td></tr>'
        for label, base, value in results_rows()
    )
    src = ROOT / "web"
    html = (src / "index.html").read_text(encoding="utf-8")
    style = (src / "style.css").read_text(encoding="utf-8")
    script = "\n".join((src / file).read_text(encoding="utf-8") for file in ("inference.js", "app.js"))
    style_hash, script_hash = (b64encode(sha256(f"\n{source}\n".encode()).digest()).decode("ascii")
                               for source in (style, script))
    policy = ("default-src 'none'; connect-src 'none'; form-action 'none'; base-uri 'none'; "
              f"media-src blob: data:; style-src 'sha256-{style_hash}'; script-src 'sha256-{script_hash}'")
    html = html.replace("<!-- CSP -->", policy)
    html = html.replace("<!-- STYLE -->", style)
    html = html.replace("<!-- RESULTS -->", table)
    html = html.replace("<!-- DATA -->", json.dumps(data, separators=(",", ":")).replace("<", "\\u003c"))
    html = html.replace("/* SCRIPT */", script)
    output = ROOT / "docs"
    output.mkdir(exist_ok=True)
    (output / "index.html").write_text(html, encoding="utf-8")
    (output / ".nojekyll").touch()


if __name__ == "__main__":
    main()
