const SAMPLE_RATE = 8000;
const MAX_WAV_BYTES = 4 * 1024 * 1024;
const FRAME = 200;
const HOP = 80;
const FFT_SIZE = 256;

function readWav(buffer) {
  const view = new DataView(buffer);
  const chunkName = offset => String.fromCharCode(...new Uint8Array(buffer, offset, 4));
  if (view.byteLength > MAX_WAV_BYTES) throw new Error("檔案大小上限為 4 MiB。");
  if (view.byteLength < 12 || chunkName(0) !== "RIFF" || chunkName(8) !== "WAVE") {
    throw new Error("請選擇有效的 PCM 或浮點 WAV 檔。");
  }
  const end = view.getUint32(4, true) + 8;
  if (end > view.byteLength) throw new Error("WAV 檔案不完整。");
  let format;
  let data;
  for (let offset = 12; offset + 8 <= end;) {
    const name = chunkName(offset);
    const size = view.getUint32(offset + 4, true);
    const start = offset + 8;
    if (start + size > end) throw new Error("WAV 檔案不完整。");
    if (name === "fmt " && size >= 16) {
      format = {
        encoding: view.getUint16(start, true), channels: view.getUint16(start + 2, true),
        rate: view.getUint32(start + 4, true), stride: view.getUint16(start + 12, true),
        bits: view.getUint16(start + 14, true),
      };
      if (format.encoding === 65534 && size >= 40) {
        format.encoding = view.getUint16(start + 24, true);
      }
    }
    if (name === "data" && !data) data = { start, size };
    offset = start + size + size % 2;
  }
  if (!format || !data) throw new Error("找不到 WAV 音訊資料。");
  const {encoding, channels, rate, stride, bits} = format;
  const bytes = bits / 8;
  if (![1, 2].includes(channels)|| rate < 8000 || rate > 96000) {
    throw new Error("請使用 8–96 kHz 的單聲道或雙聲道 WAV。");
  }
  const pcm = encoding === 1 && [8, 16, 24, 32].includes(bits);
  const float = encoding === 3 && [32, 64].includes(bits);
  if ((!pcm && !float) || stride !== channels * bytes || data.size % stride) {
    throw new Error("請使用未壓縮的 PCM 或浮點 WAV。");
  }
  const count = data.size / stride;
  if (!count || count > 3 * rate) throw new Error("錄音需介於 0 到 3 秒之間，且應包含一個英語數字。");
  const samples = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    let total = 0;
    for (let j = 0; j < channels; j++) {
      const offset = data.start + i * stride + j * bytes;
      if (float) {
        total += bits === 32 ? view.getFloat32(offset, true) : view.getFloat64(offset, true);
      } else if (bits === 8) {
        total += (view.getUint8(offset) - 128) / 128;
      } else if (bits === 16) {
        total += view.getInt16(offset, true) / 32768;
      } else if (bits === 24) {
        total += (view.getInt16(offset + 1, true) * 256 + view.getUint8(offset)) / 8388608;
      } else {
        total += view.getInt32(offset, true) / 2147483648;
      }
    }
    samples[i] = total / channels;
    if (!Number.isFinite(samples[i])) throw new Error("WAV 含有無效音訊值。");
  }
  return {samples, rate};
}

function gcd(a, b) {
  while (b) [a, b] = [b, a % b];
  return a;
}

function besselI0(x) {
  let sum = 1;
  let term = 1;
  for (let k = 1; k <= 16; k++) {
    term *= (x / (2 * k)) ** 2;
    sum += term;
  }
  return sum;
}

const resamplingFilters = new Map();
function resample(samples, rate) {
  if (rate === SAMPLE_RATE) return samples;
  const divisor = gcd(rate, SAMPLE_RATE);
  const up = SAMPLE_RATE / divisor;
  const down = rate / divisor;
  const scale = Math.max(up, down);
  const half = 10 * scale;
  let filter = resamplingFilters.get(rate);
  if (!filter) {
    filter = new Float64Array(2 * half + 1);
    const normal = besselI0(5);
    let sum = 0;
    for (let i = -half; i <= half; i++) {
      const angle = Math.PI * i / scale;
      const sinc = i ? Math.sin(angle) / angle : 1;
      filter[i + half] = sinc * besselI0(5 * Math.sqrt(1 - (i / half) ** 2)) / normal;
      sum += filter[i + half];
    }
    for (let i = 0; i < filter.length; i++) filter[i] *= up / sum;
    if (resamplingFilters.size >= 4) resamplingFilters.clear();
    resamplingFilters.set(rate, filter);
  }
  const output = new Float32Array(Math.ceil(samples.length * up / down));
  for (let i = 0; i < output.length; i++) {
    const offset = i * down;
    const begin = Math.max(0, Math.ceil((offset - half) / up));
    const end = Math.min(samples.length - 1, Math.floor((offset + half) / up));
    let sum = 0;
    for (let j = begin; j <= end; j++) sum += samples[j] * filter[half + offset - j * up];
    output[i] = sum;
  }
  return output;
}

const cosine = Array.from({length: FFT_SIZE / 2 + 1}, (_, k) =>
  Float64Array.from({length: FRAME}, (_, n) => Math.cos(2 * Math.PI * k * n / FFT_SIZE)));
const sine = Array.from({length: FFT_SIZE / 2 + 1}, (_, k) =>
  Float64Array.from({length: FRAME}, (_, n) => Math.sin(2 * Math.PI * k * n / FFT_SIZE)));
const dct = Array.from({length: 13}, (_, k) =>
  Float64Array.from({length: 26}, (_, n) => Math.sqrt(2 / 26) *
    Math.cos(Math.PI * (n + 0.5) * (k + 1) / 26)));

function features(input, kernel) {
  let mean = 0;
  for (const x of input) mean += x / input.length;
  const centered = Float32Array.from(input, x => x - mean);
  let peak = 0;
  for (const x of centered) peak = Math.max(peak, Math.abs(x));
  if (peak < 1e-5) throw new Error("錄音幾乎無聲，請換一段清楚的錄音。");
  let start = centered.findIndex(x => Math.abs(x) > peak * 0.055);
  let end = centered.length - 1;
  while (Math.abs(centered[end]) <= peak * 0.055) end--;
  const segment = centered.slice(Math.max(0, start - HOP), end + HOP + 1);
  const emphasis = new Float32Array(Math.max(segment.length, FRAME + 3 * HOP));
  emphasis[0] = segment[0] / peak;
  for (let i = 1; i < segment.length; i++) emphasis[i] = (segment[i] - 0.97 * segment[i - 1]) / peak;

  const frames = [];
  const wave = new Float64Array(FRAME);
  const power = new Float64Array(cosine.length);
  for (start = 0; start + FRAME <= emphasis.length; start += HOP) {
    for (let n = 0; n < FRAME; n++) wave[n] = emphasis[start + n] * kernel.window[n];
    for (let k = 0; k < power.length; k++) {
      let real = 0;
      let imaginary = 0;
      for (let n = 0; n < FRAME; n++) {
        real += wave[n] * cosine[k][n];
        imaginary += wave[n] * sine[k][n];
      }
      power[k] = real ** 2 + imaginary ** 2;
    }
    const logMel = kernel.filters.map(filter => Math.log(Math.max(dot(filter, power), 1e-7)));
    frames.push(dct.map(row => dot(row, logMel)));
  }

  const vector = [];
  for (let bin = 0; bin < 12; bin++) {
    const position = bin * (frames.length - 1) / 11;
    const left = Math.floor(position);
    const right = Math.min(left + 1, frames.length - 1);
    const part = position - left;
    vector.push(...frames[left].map((x, j) => x * (1 - part) + frames[right][j] * part));
  }
  let first = 0;
  for (let part = 0; part < 4; part++) {
    const size = Math.floor(frames.length / 4) + (part < frames.length % 4 ? 1 : 0);
    vector.push(...frames[first].map((_, j) => frames.slice(first, first + size)
      .reduce((sum, frame) => sum + frame[j], 0) / size));
    first += size;
  }
  vector.push(...frames[0].map((_, j) => {
    const mean = frames.reduce((sum, frame) => sum + frame[j], 0) / frames.length;
    return Math.sqrt(frames.reduce((sum, frame) => sum + (frame[j] - mean) ** 2, 0) / frames.length);
  }));
  return vector;
}

function dot(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
  return sum;
}

function layer(values, weights, biases, weightsScale) {
  if (!weightsScale) return biases.map((bias, j) => bias + dot(weights[j], values));
  const activationScale = Math.max(...values.map(Math.abs), 1.27e-10) / 127;
  const intValues = values.map(x => {
    const q = x / activationScale;
    const whole = Math.floor(q);
    return q - whole === 0.5 && whole % 2 === 0 ? whole : Math.round(q);
  });
  return biases.map((bias, j) => bias + dot(weights[j], intValues) * activationScale * weightsScale[j]);
}

function predictWav(buffer, model, kernel) {
  const audio = readWav(buffer);
  const vector = features(resample(audio.samples, audio.rate), kernel);
  const normalized = vector.map((value, i) => (value - model.mean[i]) / model.std[i]);
  const mode = Boolean(model.q1);
  const hidden = layer(normalized, model.w1 || model.q1, model.b1, mode ? model.s1 : null)
    .map(value => Math.max(0, value));
  const scores = layer(hidden, model.w2 || model.q2, model.b2, mode ? model.s2 : null);
  const ranked = scores.map((_, digit) => digit).sort((a, b) => scores[b] - scores[a]);
  return {digit: ranked[0], ranked, scores, seconds: audio.samples.length / audio.rate};
}

if (typeof module !== "undefined" && module.exports) module.exports = {predictWav, readWav, resample};
