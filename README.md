# EdgeAudio CPU

**Offline spoken-digit classification and CPU inference benchmarking.** This project compares noise augmentation and FP32 versus INT8 quantization on short WAV files containing a single digit from zero through nine. It trains and runs on CPU. The supplied model files can be used without downloading the full dataset or retraining.

## Demo 與成果摘要

- [GitHub Pages 互動 Demo](https://chizenghuang900629.github.io/EdgeAudio-CPU/) · [獨立 HTML](docs/index.html)。選擇範例錄音，或選擇一段最長 3 秒、只念一個英語數字的 WAV。頁面會顯示預測數字、所用模型、音訊長度與本次瀏覽器推論時間。
- **驗證陌生講者。** 以 2,500 段真人錄音進行五折留一講者驗證。FP32 和 INT8 在乾淨語音的整體準確率皆為 **76.24%**。
- **量出噪音增強效果。** 在 5 dB 合成白噪音下，FP32 的辨識準確率從 **34.20% 提升至 64.80%**，增加 **30.60 個百分點**。
- **量化模型並實測取捨。** 模型檔縮小 **69.6%**。此次 Linux CPU 量到的 p95 為 FP32 **0.471 ms**、INT8 **0.504 ms**，所以預設採 FP32。
- **瀏覽器端部署。** Demo 使用同一組訓練權重，在本機 CPU 執行。自動測試對照 JavaScript 與 Python 的預測和分數。音訊留在裝置上。

主要貢獻包括 MFCC 特徵與 MLP 訓練管線、未見講者切分與白噪音評估、自製 INT8 量化推論，以及瀏覽器端 WAV 處理。以 scikit-learn 訓練 MLP，音檔使用公開 FSDD 資料。

## Quick start on Windows PowerShell

Unzip the project and enter the directory that contains this README. The commands below assume Python 3.10–3.13 is available through the Windows launcher.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe edge_audio.py predict results/samples/0_yweweler_0.wav
.\.venv\Scripts\python.exe edge_audio.py predict results/samples/0_yweweler_0.wav --model results/int8.npz
.\.venv\Scripts\python.exe -m unittest discover -v
```

The example reads an English recording of “zero” and prints `{"digit": 0}`. To try your own recording, export a mono or stereo WAV and pass its path to `predict`. Record a single English digit in a clip up to three seconds. The CLI resamples WAV input at 8–96 kHz and rejects silence, invalid inputs and unsupported channel counts.

## Browser demo development

After retraining into `results/`, run `.\.venv\Scripts\python.exe build_demo.py` in PowerShell to refresh `docs/index.html`. Open that file in a browser for an offline preview. The editable source is in `web/`. Install Node.js to include the JavaScript–Python parity test in the test suite.

GitHub Pages uses `main` and `/docs` as the publishing source. The demo is static and needs no inference server.

## 隱私與執行環境

Demo 是 GitHub Pages 靜態頁面。選擇的 WAV 以瀏覽器記憶體中的資料處理；推論無須上傳音訊，也無須登入。發布的 HTML 用 Content Security Policy 封鎖對外連線，只允許內容雜湊符合的程式與樣式，以及本機音訊來源。頁面沒有追蹤器、付費 API 或後端。開啟頁面時仍會向 GitHub Pages 請求網頁。

## Reproduce the experiment

```powershell
.\.venv\Scripts\python.exe edge_audio.py fetch
.\.venv\Scripts\python.exe edge_audio.py train
```

The dataset download is approximately 13 MiB. The download command verifies the pinned archive SHA-256. If you already have that archive, pass its path with `train --dataset <path>`. The experiment writes the two model files, ten demonstration WAVs, per-speaker CSV scores and a JSON report under `results/`. Use `train --output <directory>` to preserve the supplied results. On Linux or macOS, use the corresponding Python from your virtual environment.

## Experiment design

- **Dataset and split.** The pinned FSDD v1.0.9 release has 2,500 recordings from five speakers. In each of five folds, one full speaker is held out. Fit the scaler and MLP using only the other four speakers. The supplied model files were trained without speaker `yweweler`, whose recordings are included for the command-line demo. The headline accuracy aggregates 2,500 out-of-fold predictions and describes the pipeline across five held-out speakers.
- **Feature and modeling pipeline.** Resample the WAV to 8 kHz, trim quiet endpoints, compute MFCCs, interpolate the cepstral trajectory to 12 points and add pooled statistics. Fit a single-hidden-layer MLP. Compare FP32 trained on clean clips, FP32 trained with clean and noise-augmented clips, and the INT8 version of the augmented model. Evaluation adds independent synthetic white noise at 15 dB and 5 dB SNR.
- **Quantization.** Apply symmetric per-output-channel weight quantization and dynamic per-clip activation quantization. The NumPy path uses INT32 accumulation and dequantizes between layers. It provides a reference implementation for measuring storage and prediction changes. The loaded quantized matrices are converted to INT32 to support accumulation, so smaller files do not imply lower working memory or a native INT8 kernel.
- **Latency.** Both demo models use the same 500 held-out WAVs with three repeats, after 30 warm-up calls per model. The WAV measurement starts with bytes already loaded and includes decoding, feature extraction and prediction. The head-only measurement starts with features already computed. Both use a single-thread limit for numerical libraries. Process startup and storage I/O are outside the latency numbers.

## Results

| Held-out speaker test | FP32 clean training | FP32 augmented | INT8 augmented |
| --- | ---: | ---: | ---: |
| Clean | 75.80% | 76.24% | 76.24% |
| 15 dB AWGN | 61.28% | 72.52% | 72.56% |
| 5 dB AWGN | 34.20% | 64.80% | 64.80% |

| CPU inference | FP32 augmented | INT8 augmented |
| --- | ---: | ---: |
| Model file | 61.2 KiB | 18.6 KiB |
| WAV → label p95 | 0.471 ms | 0.504 ms |
| Classifier p95 | 15.0 μs | 109.6 μs |

Measured on AMD EPYC 9V74 80-Core Processor under Linux. The model file became 69.6% smaller after quantization. Clean held-out accuracy remained the same to the reported precision. FP32 had the lower p95 time, so it is the default CLI model. The complete training and benchmark run took about 20 seconds in this workspace.

![Accuracy and model size from the CPU benchmark](results/benchmark.png)

See `results/benchmark.json` for CPU, OS, library versions, metrics, timings and the confusion matrix. The included plot summarizes this run. CPU model, system load and library versions can change the timings. These are development-set experiments on five speakers. The synthetic noise evaluation does not cover actual environmental noise, accents beyond the dataset, arbitrary speech or open-vocabulary recognition.

## Portfolio summary

> Built an offline CPU-only spoken-digit classifier, evaluated FP32 and INT8 inference on five held-out speakers, and measured the trade-offs among model size, noise robustness, and latency. Delivered a reproducible training CLI, numerical regression tests, and benchmark artifacts.

## Dataset attribution

Demonstration WAVs are unmodified clips from **Free Spoken Digit Dataset v1.0.9** by the project's contributors, with the demonstration recordings attributed to contributor `yweweler`. The source dataset is licensed under Creative Commons Attribution-ShareAlike 4.0. The full dataset is fetched separately.

[Source release](https://github.com/Jakobovski/free-spoken-digit-dataset/tree/v1.0.9) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
