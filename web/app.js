const data = JSON.parse(document.getElementById("demo-data").textContent);
const sample = document.getElementById("sample");
const wav = document.getElementById("wav");
const audio = document.getElementById("audio");
const model = document.getElementById("model");
const run = document.getElementById("run");
const status = document.getElementById("status");
const digit = document.getElementById("digit");
const expected = document.getElementById("expected");
const details = document.getElementById("details");
let objectUrl;

for (const [id, entry] of Object.entries(data.samples)) {
  sample.add(new Option(`範例 ${id} · ${entry.word}`, id));
}

function clearResult() {
  status.classList.remove("error");
  status.textContent = "按「開始辨識」查看預測。";
  expected.textContent = "";
  details.hidden = true;
  digit.textContent = "—";
}

function updateAudio() {
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  const file = wav.files[0];
  objectUrl = file ? URL.createObjectURL(file) : null;
  audio.src = objectUrl || `data:audio/wav;base64,${data.samples[sample.value].bytes}`;
  clearResult();
}

sample.addEventListener("change", () => {
  wav.value = "";
  updateAudio();
});
wav.addEventListener("change", updateAudio);
model.addEventListener("change", clearResult);
updateAudio();

run.addEventListener("click", async () => {
  clearResult();
  for (const control of [run, sample, wav, model]) control.disabled = true;
  status.textContent = "處理音訊中…";
  const file = wav.files[0];
  try {
    if (file && file.size > MAX_WAV_BYTES) throw new Error("檔案大小上限為 4 MiB。");
    const buffer = file ? await file.arrayBuffer() :
      Uint8Array.from(atob(data.samples[sample.value].bytes), c => c.charCodeAt(0)).buffer;
    const start = performance.now();
    const result = predictWav(buffer, data.models[model.value], data.kernel);
    const elapsed = performance.now() - start;
    digit.textContent = String(result.digit);
    status.textContent = `預測為 ${data.samples[result.digit].word}`;
    if (!file) {
      const matches = result.digit === Number(sample.value);
      expected.textContent = `範例答案為 ${sample.value}，${matches ? "辨識正確" : "本次辨識有誤"}。`;
    }
    document.getElementById("used-model").textContent = model.value.toUpperCase();
    document.getElementById("length").textContent = `${result.seconds.toFixed(2)} 秒`;
    document.getElementById("elapsed").textContent = `${elapsed.toFixed(1)} ms`;
    details.hidden = false;
  } catch (error) {
    status.classList.add("error");
    status.textContent = error.message;
  } finally {
    for (const control of [run, sample, wav, model]) control.disabled = false;
  }
});
