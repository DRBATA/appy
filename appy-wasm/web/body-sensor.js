// ═══════════════════════════════════════════════════════════════════════════
//  body-sensor.js — Appy's on-device physiology + expression sensor
// ═══════════════════════════════════════════════════════════════════════════
//
//  What it does:
//    - Opens the webcam (getUserMedia) into a hidden <video>
//    - Runs MediaPipe Face Landmarker (52 blendshapes + 4×4 head-pose matrix)
//    - Runs CHROM rPPG (de Haan & Jeanne, 2013) on the forehead ROI for HR
//    - Derives appy_energy / appy_focus / appy_stress / appy_fatigue axes
//    - Maintains a 7-day rolling HR / HRV baseline in localStorage
//    - Emits CustomEvent('appy-body-state') with the full signal bundle every 2 s
//
//  Zero external models are downloaded by us — MediaPipe's task file comes
//  from Google's CDN automatically; CHROM is pure math in this file.
//
//  On-device and stateless: no video, no frames, no features leave the tab.
//  The only persisted artefact is { hr_baseline, hrv_baseline, last_updated }
//  in localStorage under 'APPY_BODY_BASELINE'.
// ═══════════════════════════════════════════════════════════════════════════

import { FaceLandmarker, GestureRecognizer, FilesetResolver }
  from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs';

const TARGET_FPS = 15;                 // face landmarker + rPPG frame rate
const GESTURE_EVERY_N_FRAMES = 2;      // gesture recognizer runs at TARGET_FPS / this
                                       // (face tracks continuously; hand classification
                                       //  doesn't need 15 fps — 7.5 is plenty)
const EMIT_INTERVAL_MS = 2000;         // how often we push a UserBodyState event
const PPG_WINDOW_SEC = 10;             // rolling CHROM buffer
const HRV_WINDOW_SEC = 30;             // min duration before HRV is emitted
const BASELINE_KEY = 'APPY_BODY_BASELINE';
const BASELINE_HALF_LIFE_DAYS = 7;

// ─── MediaPipe task bundles (Google-hosted, cached by the browser) ───
const FACE_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';
const GESTURE_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task';
const WASM_ROOT =
  'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm';

// ═══════════════════════════════════════════════════════════════════════════
//  Public API — call start() to boot, stop() to shut down
// ═══════════════════════════════════════════════════════════════════════════

let _state = {
  running: false,
  videoEl: null,
  stream: null,
  landmarker: null,
  gestureRecognizer: null,
  lastEmitTs: 0,
  lastFrameTs: 0,
  frameCounter: 0,
};

export async function startBodySensor(videoEl, statusCb) {
  if (_state.running) return;
  _state.videoEl = videoEl;
  _state.running = true;

  statusCb?.('requesting camera…');
  try {
    _state.stream = await navigator.mediaDevices.getUserMedia({
      video: {
        width: 640,
        height: 480,
        frameRate: TARGET_FPS,
        facingMode: 'user',
      },
      audio: false,
    });
  } catch (err) {
    _state.running = false;
    statusCb?.(`camera blocked: ${err.message}`);
    console.warn('[body-sensor] getUserMedia failed', err);
    throw err;
  }
  videoEl.srcObject = _state.stream;
  await videoEl.play();

  statusCb?.('loading face + gesture models…');
  try {
    const fileset = await FilesetResolver.forVisionTasks(WASM_ROOT);
    // Load both in parallel — both come from the same CDN, browser caches them.
    [_state.landmarker, _state.gestureRecognizer] = await Promise.all([
      FaceLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: FACE_MODEL_URL, delegate: 'GPU' },
        outputFaceBlendshapes: true,
        outputFacialTransformationMatrixes: true,
        runningMode: 'VIDEO',
        numFaces: 1,
      }),
      GestureRecognizer.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: GESTURE_MODEL_URL, delegate: 'GPU' },
        runningMode: 'VIDEO',
        numHands: 1,
      }),
    ]);
  } catch (err) {
    statusCb?.(`vision models failed: ${err.message}`);
    stopBodySensor();
    throw err;
  }

  _ppg.reset();
  _blink.reset();
  _gesture.reset();
  _emitBaselineReady();
  statusCb?.('body: reading');
  requestAnimationFrame(_tick);
}

export function stopBodySensor() {
  _state.running = false;
  if (_state.stream) {
    for (const t of _state.stream.getTracks()) t.stop();
    _state.stream = null;
  }
  if (_state.landmarker) {
    try { _state.landmarker.close(); } catch (_) { /* noop */ }
    _state.landmarker = null;
  }
  if (_state.gestureRecognizer) {
    try { _state.gestureRecognizer.close(); } catch (_) { /* noop */ }
    _state.gestureRecognizer = null;
  }
  if (_state.videoEl) _state.videoEl.srcObject = null;
  _emitOff();
}

export function bodySensorRunning() { return _state.running; }

// ═══════════════════════════════════════════════════════════════════════════
//  Main loop — runs each animation frame but throttled to TARGET_FPS
// ═══════════════════════════════════════════════════════════════════════════

function _tick(now) {
  if (!_state.running) return;

  const minDelta = 1000 / TARGET_FPS;
  if (now - _state.lastFrameTs >= minDelta) {
    _state.lastFrameTs = now;
    try { _processFrame(now); }
    catch (err) { console.warn('[body-sensor] frame error', err); }
  }

  if (now - _state.lastEmitTs >= EMIT_INTERVAL_MS) {
    _state.lastEmitTs = now;
    try { _emit(now); }
    catch (err) { console.warn('[body-sensor] emit error', err); }
  }

  requestAnimationFrame(_tick);
}

// ─── Per-frame processing: FaceLandmarker + rPPG sample ───
function _processFrame(now) {
  const video = _state.videoEl;
  if (!video || video.readyState < 2) return;
  const result = _state.landmarker.detectForVideo(video, now);

  if (!result || !result.faceBlendshapes?.length) {
    _recent.confidence = Math.max(0, _recent.confidence - 0.05);
    return;
  }

  const bs = _blendshapeMap(result.faceBlendshapes[0].categories);
  _recent.blendshapes = bs;

  // head pose from the 4×4 transformation matrix (column-major)
  if (result.facialTransformationMatrixes?.length) {
    const m = result.facialTransformationMatrixes[0].data;
    _recent.headPose = _eulerFromMatrix(m);
  }

  // confidence rises gently when we get faces
  _recent.confidence = Math.min(1, _recent.confidence + 0.1);

  // blink bookkeeping
  _blink.sample(now, bs.eyeBlinkLeft, bs.eyeBlinkRight);

  // rPPG sample from the forehead ROI
  const landmarks = result.faceLandmarks?.[0];
  if (landmarks) {
    const roi = _foreheadRoi(landmarks, video.videoWidth, video.videoHeight);
    const rgb = _sampleMeanRgb(video, roi);
    if (rgb) _ppg.ingest(now / 1000, rgb);
  }

  // Gesture recognition (hand) — separate MediaPipe task. Numhands=1 keeps
  // CPU cost low. We run it every Nth face-frame (≈7.5 fps) so face tracking
  // + rPPG keep their full resolution while the hand classifier doesn't
  // monopolise the main thread.
  _state.frameCounter = (_state.frameCounter + 1) % GESTURE_EVERY_N_FRAMES;
  if (_state.frameCounter === 0) {
    try {
      const gResult = _state.gestureRecognizer.recognizeForVideo(video, now);
      if (gResult && gResult.gestures?.length && gResult.gestures[0].length) {
        const top = gResult.gestures[0][0];
        const hand = gResult.landmarks?.[0];
        const wrist = hand?.[0]; // landmark 0 = wrist
        _gesture.sample(now / 1000, top.categoryName, top.score, wrist);
      } else {
        _gesture.sample(now / 1000, 'None', 0, null);
      }
    } catch (err) {
      // Rare — gesture recognition occasionally throws mid-load. Ignore.
    }
  }
}

// ═══════════════════════════════════════════════════════════════════════════
//  Recent-sample scratchpad (overwritten each frame)
// ═══════════════════════════════════════════════════════════════════════════

const _recent = {
  blendshapes: null,
  headPose: { yaw: 0, pitch: 0, roll: 0 },
  confidence: 0,
};

// ═══════════════════════════════════════════════════════════════════════════
//  CHROM rPPG — de Haan & Jeanne 2013
//    Xs = 3R − 2G
//    Ys = 1.5R + G − 1.5B
//    α  = std(Xs) / std(Ys)
//    BVP = Xs − α·Ys
//  Then bandpass 0.7–4 Hz, peak-detect → beat intervals → HR + HRV.
// ═══════════════════════════════════════════════════════════════════════════

const _ppg = {
  samples: [],  // {t, r, g, b}
  peaks: [],    // {t}

  reset() { this.samples = []; this.peaks = []; },

  ingest(t, rgb) {
    this.samples.push({ t, r: rgb.r, g: rgb.g, b: rgb.b });
    const cutoff = t - PPG_WINDOW_SEC;
    while (this.samples.length && this.samples[0].t < cutoff) this.samples.shift();
    const pcutoff = t - HRV_WINDOW_SEC - PPG_WINDOW_SEC;
    while (this.peaks.length && this.peaks[0].t < pcutoff) this.peaks.shift();
  },

  // Return {hr, hrv, rr, confidence} or nulls when insufficient data.
  estimate() {
    if (this.samples.length < TARGET_FPS * 4) {
      return { hr: null, hrv: null, rr: null, confidence: 0 };
    }

    // Build BVP using CHROM, then normalise.
    const n = this.samples.length;
    const R = new Float32Array(n), G = new Float32Array(n), B = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      R[i] = this.samples[i].r;
      G[i] = this.samples[i].g;
      B[i] = this.samples[i].b;
    }
    // per-channel normalise by mean (AC/DC)
    const mean = arr => { let s = 0; for (const v of arr) s += v; return s / arr.length; };
    const mR = mean(R), mG = mean(G), mB = mean(B);
    if (mR < 5 || mG < 5 || mB < 5) return { hr: null, hrv: null, rr: null, confidence: 0 };
    for (let i = 0; i < n; i++) {
      R[i] /= mR; G[i] /= mG; B[i] /= mB;
    }
    const Xs = new Float32Array(n), Ys = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      Xs[i] = 3 * R[i] - 2 * G[i];
      Ys[i] = 1.5 * R[i] + G[i] - 1.5 * B[i];
    }
    const std = arr => {
      const m = mean(arr); let s = 0;
      for (const v of arr) s += (v - m) * (v - m);
      return Math.sqrt(s / arr.length);
    };
    const sX = std(Xs), sY = std(Ys);
    const alpha = sY > 1e-6 ? sX / sY : 1;
    const bvp = new Float32Array(n);
    for (let i = 0; i < n; i++) bvp[i] = Xs[i] - alpha * Ys[i];

    // Derive actual sample rate from timestamps (robust against stutter).
    const tStart = this.samples[0].t, tEnd = this.samples[n - 1].t;
    const duration = tEnd - tStart;
    if (duration < 3) return { hr: null, hrv: null, rr: null, confidence: 0 };
    const fs = (n - 1) / duration;

    // Simple Butterworth-ish bandpass via cascaded single-poles (0.7–4 Hz).
    const filtered = _bandpass(bvp, fs, 0.7, 4.0);

    // Peak detection — positive-going zero-crossings separated by >0.35 s.
    const peaks = [];
    const minGap = 0.35;
    let lastPeakT = -1;
    for (let i = 2; i < n - 2; i++) {
      const ti = tStart + i / fs;
      if (filtered[i] > filtered[i - 1] &&
          filtered[i] > filtered[i + 1] &&
          filtered[i] > 0 &&
          (lastPeakT < 0 || ti - lastPeakT >= minGap)) {
        peaks.push(ti);
        lastPeakT = ti;
      }
    }

    // Merge into long-running peak list (avoid duplicates by timestamp)
    for (const pt of peaks) {
      if (!this.peaks.length || pt > this.peaks[this.peaks.length - 1].t + 0.2) {
        this.peaks.push({ t: pt });
      }
    }

    if (peaks.length < 4) return { hr: null, hrv: null, rr: null, confidence: 0.2 };

    // HR from current-window peaks
    const hr = (peaks.length - 1) / ((peaks[peaks.length - 1] - peaks[0]) / 60);

    // HRV (RMSSD) — requires >= HRV_WINDOW_SEC of long-run peaks
    let hrv = null;
    if (this.peaks.length > 10) {
      const ibis = [];
      for (let i = 1; i < this.peaks.length; i++) {
        const d = this.peaks[i].t - this.peaks[i - 1].t;
        if (d > 0.3 && d < 1.6) ibis.push(d * 1000);  // ms
      }
      if (ibis.length >= 5 && (this.peaks[this.peaks.length - 1].t - this.peaks[0].t) >= HRV_WINDOW_SEC) {
        let ss = 0, k = 0;
        for (let i = 1; i < ibis.length; i++) {
          const d = ibis[i] - ibis[i - 1];
          ss += d * d; k++;
        }
        hrv = k > 0 ? Math.sqrt(ss / k) : null;
      }
    }

    // Respiratory rate — very rough, from low-frequency envelope (0.15–0.5 Hz)
    const rrBand = _bandpass(bvp, fs, 0.15, 0.5);
    let rrPeaks = 0;
    for (let i = 2; i < rrBand.length - 2; i++) {
      if (rrBand[i] > rrBand[i - 1] && rrBand[i] > rrBand[i + 1] && rrBand[i] > 0) rrPeaks++;
    }
    const rr = (rrPeaks / duration) * 60;

    const confidence = Math.min(1,
      (peaks.length / 8) * 0.5 +
      (duration / PPG_WINDOW_SEC) * 0.5
    );

    return { hr, hrv, rr: isFinite(rr) && rr > 6 && rr < 30 ? rr : null, confidence };
  },
};

// ═══════════════════════════════════════════════════════════════════════════
//  Cascaded single-pole bandpass (good enough for 0.7–4 Hz HR extraction)
// ═══════════════════════════════════════════════════════════════════════════

function _bandpass(x, fs, lo, hi) {
  const dt = 1 / fs;
  const alphaLo = dt / (dt + 1 / (2 * Math.PI * lo));
  const alphaHi = dt / (dt + 1 / (2 * Math.PI * hi));
  const n = x.length;
  const lowPass = new Float32Array(n);
  let yLp = x[0] || 0;
  for (let i = 0; i < n; i++) {
    yLp += alphaHi * (x[i] - yLp);
    lowPass[i] = yLp;
  }
  const highPass = new Float32Array(n);
  let prevX = lowPass[0], yHp = 0;
  for (let i = 0; i < n; i++) {
    yHp = (1 - alphaLo) * (yHp + lowPass[i] - prevX);
    prevX = lowPass[i];
    highPass[i] = yHp;
  }
  return highPass;
}

// ═══════════════════════════════════════════════════════════════════════════
//  Gesture detector — wraps MediaPipe's 7-category recognizer and adds a
//  temporal Wave detector on top (open-palm + side-to-side wrist motion).
//
//  MediaPipe native categories:
//    None, Closed_Fist, Open_Palm, Pointing_Up, Thumb_Down, Thumb_Up,
//    Victory, ILoveYou
//
//  We synthesise one extra: "Wave" = Open_Palm whose wrist X-coordinate
//  has crossed its moving mean ≥ 3 times in the last 1.5 seconds.
// ═══════════════════════════════════════════════════════════════════════════

const _gesture = {
  // ── Temporal voting ──────────────────────────────────────────────────
  // MediaPipe fires one classification per frame. Any single frame can be
  // wrong (hand mid-transition, odd angle, partial occlusion, lighting
  // dip). So we keep a rolling window of the last N raw classifications
  // and require a supermajority before we trust a gesture.
  //
  //   window = 5 samples × ~133ms @ 7.5 fps  ≈  667ms of hand data
  //   required = 4 of 5 must agree  ( = 80% confidence over the window )
  //
  // Effect: fleeting single-frame misclassifications are ignored. A real
  // gesture that's held stably for >500 ms fires cleanly exactly once.
  STABILITY_WINDOW: 5,
  STABILITY_REQUIRED: 4,
  MIN_CONF: 0.55,             // raw sample must clear this to count as a vote

  history: [],                // [{ t, category, confidence }]
  stableCategory: 'None',
  stableConfidence: 0,
  stableChangeT: 0,

  // Wave is handled OUT of the voting system because it's a dynamic
  // gesture (motion-derived), not a static pose MediaPipe labels.
  wristHistory: [],           // [{ t, x }]
  wavedAt: 0,
  WAVE_STICK_SEC: 2.0,

  reset() {
    this.history = [];
    this.stableCategory = 'None';
    this.stableConfidence = 0;
    this.stableChangeT = 0;
    this.wristHistory = [];
    this.wavedAt = 0;
  },

  sample(tSec, category, confidence, wrist) {
    // ─── Wave detection (unchanged — dynamic gesture) ──────────────
    if (wrist && typeof wrist.x === 'number') {
      this.wristHistory.push({ t: tSec, x: wrist.x });
      const cutoff = tSec - 1.5;
      while (this.wristHistory.length && this.wristHistory[0].t < cutoff) {
        this.wristHistory.shift();
      }
    } else if (category === 'None') {
      this.wristHistory = [];
    }
    if (category === 'Open_Palm' && confidence > 0.5 && this.wristHistory.length >= 8) {
      const xs = this.wristHistory.map(h => h.x);
      const mean = xs.reduce((a, b) => a + b, 0) / xs.length;
      let crossings = 0;
      let prev = xs[0] - mean;
      for (let i = 1; i < xs.length; i++) {
        const cur = xs[i] - mean;
        if (prev * cur < 0 && Math.abs(cur - prev) > 0.02) crossings++;
        prev = cur;
      }
      if (crossings >= 3) this.wavedAt = tSec;
    }

    // ─── Push raw sample into rolling window ───────────────────────
    this.history.push({ t: tSec, category, confidence });
    while (this.history.length > this.STABILITY_WINDOW) {
      this.history.shift();
    }

    // ─── Recompute stable gesture: majority vote ───────────────────
    //
    // Only samples with confidence >= MIN_CONF get a vote. The class
    // with the most votes wins, provided it clears STABILITY_REQUIRED.
    // Otherwise the stable gesture falls back to 'None'.
    const votes = {};
    const confSum = {};
    for (const h of this.history) {
      if (h.confidence < this.MIN_CONF) continue;
      votes[h.category] = (votes[h.category] || 0) + 1;
      confSum[h.category] = (confSum[h.category] || 0) + h.confidence;
    }
    let winner = 'None';
    let winnerVotes = 0;
    for (const [cat, n] of Object.entries(votes)) {
      if (n > winnerVotes) { winner = cat; winnerVotes = n; }
    }
    const newStable = (winnerVotes >= this.STABILITY_REQUIRED) ? winner : 'None';
    const newConf = (winnerVotes > 0 && newStable !== 'None')
      ? confSum[newStable] / winnerVotes
      : 0;

    if (newStable !== this.stableCategory) {
      this.stableChangeT = tSec;
    }
    this.stableCategory = newStable;
    this.stableConfidence = newConf;
  },

  // Returns { name, confidence, age_ms } reflecting the current smoothed
  // gesture. Wave overrides everything during its stick window.
  current(tSec) {
    if (this.wavedAt && tSec - this.wavedAt < this.WAVE_STICK_SEC) {
      return {
        name: 'Wave',
        confidence: 1.0,
        age_ms: (tSec - this.wavedAt) * 1000,
      };
    }
    return {
      name: this.stableCategory,
      confidence: this.stableConfidence,
      age_ms: (tSec - this.stableChangeT) * 1000,
    };
  },
};

// ═══════════════════════════════════════════════════════════════════════════
//  Blink-rate tracker — measures blink spikes per minute via a 1-min window
// ═══════════════════════════════════════════════════════════════════════════

const _blink = {
  events: [],  // ms timestamps of blinks
  lastBlinkT: 0,
  inBlink: false,

  reset() { this.events = []; this.lastBlinkT = 0; this.inBlink = false; },

  sample(nowMs, left, right) {
    const avg = (left + right) / 2;
    // enter/exit a blink (hysteresis on the blendshape)
    if (!this.inBlink && avg > 0.5) {
      this.inBlink = true;
      if (nowMs - this.lastBlinkT > 150) {
        this.events.push(nowMs);
        this.lastBlinkT = nowMs;
      }
    } else if (this.inBlink && avg < 0.25) {
      this.inBlink = false;
    }
    const cutoff = nowMs - 60_000;
    while (this.events.length && this.events[0] < cutoff) this.events.shift();
  },

  rate() { return this.events.length; },
};

// ═══════════════════════════════════════════════════════════════════════════
//  Face ROI + RGB mean
//    MediaPipe Face Landmarker returns 478 3D landmarks. Forehead is roughly
//    landmarks 10, 67, 69, 104, 108, 151, 337, 338, 297, 299. We use the
//    triangle (10, 67, 297) which lies on the clean forehead skin.
// ═══════════════════════════════════════════════════════════════════════════

function _foreheadRoi(landmarks, vw, vh) {
  const ids = [10, 67, 297];
  let xMin = Infinity, yMin = Infinity, xMax = -Infinity, yMax = -Infinity;
  for (const id of ids) {
    const p = landmarks[id];
    const x = p.x * vw, y = p.y * vh;
    if (x < xMin) xMin = x;
    if (y < yMin) yMin = y;
    if (x > xMax) xMax = x;
    if (y > yMax) yMax = y;
  }
  // Expand vertically upward a bit to include more forehead skin
  const h = Math.max(10, yMax - yMin);
  yMin = Math.max(0, yMin - h * 0.3);
  yMax = Math.min(vh - 1, yMax + h * 0.1);
  xMin = Math.max(0, xMin - 5);
  xMax = Math.min(vw - 1, xMax + 5);
  return {
    x: Math.floor(xMin),
    y: Math.floor(yMin),
    w: Math.max(4, Math.floor(xMax - xMin)),
    h: Math.max(4, Math.floor(yMax - yMin)),
  };
}

// Cheap offscreen canvas for pixel reads (reused across frames)
const _roiCanvas = document.createElement('canvas');
const _roiCtx = _roiCanvas.getContext('2d', { willReadFrequently: true });

function _sampleMeanRgb(video, roi) {
  if (roi.w < 2 || roi.h < 2) return null;
  _roiCanvas.width = roi.w;
  _roiCanvas.height = roi.h;
  try {
    _roiCtx.drawImage(video, roi.x, roi.y, roi.w, roi.h, 0, 0, roi.w, roi.h);
    const data = _roiCtx.getImageData(0, 0, roi.w, roi.h).data;
    let r = 0, g = 0, b = 0;
    const n = data.length / 4;
    for (let i = 0; i < data.length; i += 4) {
      r += data[i]; g += data[i + 1]; b += data[i + 2];
    }
    return { r: r / n, g: g / n, b: b / n };
  } catch (err) {
    return null;
  }
}

// ═══════════════════════════════════════════════════════════════════════════
//  Head-pose Euler angles from 4×4 transformation matrix (column-major)
// ═══════════════════════════════════════════════════════════════════════════

function _eulerFromMatrix(m) {
  // m is row-major from MediaPipe (Float32Array length 16)
  // m[0] m[1] m[2]  rotation row 0
  // m[4] m[5] m[6]  rotation row 1
  // m[8] m[9] m[10] rotation row 2
  const pitch = Math.asin(-clamp(m[9], -1, 1));   // x-axis tilt
  const yaw = Math.atan2(m[8], m[10]);            // y-axis turn
  const roll = Math.atan2(m[1], m[5]);            // z-axis tilt
  return { pitch, yaw, roll };
}

function clamp(v, lo, hi) { return v < lo ? lo : v > hi ? hi : v; }

// ═══════════════════════════════════════════════════════════════════════════
//  Blendshape helper — flatten MediaPipe category list into a simple map
// ═══════════════════════════════════════════════════════════════════════════

function _blendshapeMap(categories) {
  const m = {};
  for (const c of categories) m[c.categoryName] = c.score;
  // Safe accessors — blendshapes always present but may be zero
  return {
    browDownLeft:       m.browDownLeft || 0,
    browDownRight:      m.browDownRight || 0,
    browInnerUp:        m.browInnerUp || 0,
    browOuterUpLeft:    m.browOuterUpLeft || 0,
    browOuterUpRight:   m.browOuterUpRight || 0,
    eyeBlinkLeft:       m.eyeBlinkLeft || 0,
    eyeBlinkRight:      m.eyeBlinkRight || 0,
    eyeLookDownLeft:    m.eyeLookDownLeft || 0,
    eyeLookDownRight:   m.eyeLookDownRight || 0,
    eyeLookInLeft:      m.eyeLookInLeft || 0,
    eyeLookInRight:     m.eyeLookInRight || 0,
    eyeLookOutLeft:     m.eyeLookOutLeft || 0,
    eyeLookOutRight:    m.eyeLookOutRight || 0,
    eyeLookUpLeft:      m.eyeLookUpLeft || 0,
    eyeLookUpRight:     m.eyeLookUpRight || 0,
    jawOpen:            m.jawOpen || 0,
    mouthPressLeft:     m.mouthPressLeft || 0,
    mouthPressRight:    m.mouthPressRight || 0,
    mouthSmileLeft:     m.mouthSmileLeft || 0,
    mouthSmileRight:    m.mouthSmileRight || 0,
    mouthFrownLeft:     m.mouthFrownLeft || 0,
    mouthFrownRight:    m.mouthFrownRight || 0,
    cheekSquintLeft:    m.cheekSquintLeft || 0,
    cheekSquintRight:   m.cheekSquintRight || 0,
  };
}

// ═══════════════════════════════════════════════════════════════════════════
//  Derived axes — the 4 numbers Appy actually cares about
// ═══════════════════════════════════════════════════════════════════════════

function _deriveAxes(bs, hr, hrv, blinkPerMin, baseline) {
  const browFurrow = clamp((bs.browDownLeft + bs.browDownRight) / 2, 0, 1);
  const browRaise = clamp(bs.browInnerUp, 0, 1);
  const smile = clamp((bs.mouthSmileLeft + bs.mouthSmileRight) / 2, 0, 1);
  const jawTension = clamp(
    (bs.mouthPressLeft + bs.mouthPressRight) / 2 + (1 - bs.jawOpen) * 0.1,
    0, 1);
  const gazeAway = clamp(
    (bs.eyeLookDownLeft + bs.eyeLookDownRight) / 2 * 0.6 +
    (bs.eyeLookOutLeft + bs.eyeLookOutRight) / 2 * 0.2 +
    (bs.eyeLookInLeft + bs.eyeLookInRight) / 2 * 0.2,
    0, 1);
  const eyeEngagement = clamp(1 - gazeAway, 0, 1);

  // HR vs baseline drives energy up/down; smile nudges it up
  let energy = 0.5 + 0.25 * smile;
  if (hr && baseline?.hr) {
    const delta = (hr - baseline.hr) / baseline.hr;
    energy = clamp(energy + delta * 0.7, 0, 1);
  }
  // Focus: eye engagement + brow furrow (concentrated look) + HRV elevated
  let focus = 0.5 * eyeEngagement + 0.3 * browFurrow;
  if (hrv && baseline?.hrv && hrv > baseline.hrv * 0.9) focus += 0.2;
  focus = clamp(focus, 0, 1);

  // Stress: HRV drop relative to baseline + brow furrow + jaw tension
  let stress = 0.3 * browFurrow + 0.3 * jawTension;
  if (hrv && baseline?.hrv && baseline.hrv > 0) {
    const drop = 1 - clamp(hrv / baseline.hrv, 0, 2);
    stress = clamp(stress + Math.max(0, drop) * 0.6, 0, 1);
  }
  // Fatigue: blink rate up + gaze away + HRV mild drop + low energy
  let fatigue = 0;
  if (blinkPerMin > 22) fatigue += (Math.min(blinkPerMin, 40) - 22) / 18 * 0.5;
  fatigue += gazeAway * 0.3;
  fatigue += (1 - energy) * 0.2;
  fatigue = clamp(fatigue, 0, 1);

  return {
    brow_furrow: browFurrow,
    brow_raise: browRaise,
    smile,
    jaw_tension: jawTension,
    eye_engagement: eyeEngagement,
    appy_energy: energy,
    appy_focus: focus,
    appy_stress: stress,
    appy_fatigue: fatigue,
  };
}

// ═══════════════════════════════════════════════════════════════════════════
//  7-day rolling baseline — simple exponentially-weighted mean
// ═══════════════════════════════════════════════════════════════════════════

function _loadBaseline() {
  try {
    const raw = localStorage.getItem(BASELINE_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch { return null; }
}

function _saveBaseline(b) {
  try { localStorage.setItem(BASELINE_KEY, JSON.stringify(b)); } catch { /* noop */ }
}

function _updateBaseline(hr, hrv) {
  const now = Date.now();
  const prev = _loadBaseline() || { hr: null, hrv: null, t: now, samples: 0 };
  const dtDays = (now - prev.t) / (86_400_000);
  // EWMA with half-life = BASELINE_HALF_LIFE_DAYS
  const decay = Math.pow(0.5, dtDays / BASELINE_HALF_LIFE_DAYS);
  const next = { ...prev, t: now, samples: prev.samples + 1 };
  if (hr && isFinite(hr)) {
    next.hr = next.hr != null ? next.hr * decay + hr * (1 - decay) : hr;
  }
  if (hrv && isFinite(hrv)) {
    next.hrv = next.hrv != null ? next.hrv * decay + hrv * (1 - decay) : hrv;
  }
  _saveBaseline(next);
  return next;
}

function _emitBaselineReady() {
  const b = _loadBaseline();
  if (b) console.info('[body-sensor] baseline loaded', b);
  else console.info('[body-sensor] no baseline yet — calibrating');
}

// ═══════════════════════════════════════════════════════════════════════════
//  Event emit
// ═══════════════════════════════════════════════════════════════════════════

function _emit(_nowMs) {
  const ppg = _ppg.estimate();
  const bs = _recent.blendshapes;
  const conf = Math.min(_recent.confidence, ppg.confidence || 0.3);
  const baseline = _loadBaseline();

  if (!bs) {
    _dispatchOff('no face');
    return;
  }

  // Only update baseline when we have confident HR readings
  if (ppg.hr && ppg.confidence > 0.6) _updateBaseline(ppg.hr, ppg.hrv);

  const blinkPerMin = _blink.rate();
  const axes = _deriveAxes(bs, ppg.hr, ppg.hrv, blinkPerMin, baseline);
  const pose = _recent.headPose;
  const gest = _gesture.current(performance.now() / 1000);

  const detail = {
    hr_bpm: ppg.hr,
    hrv_rmssd: ppg.hrv,
    hr_baseline_7d: baseline?.hr ?? null,
    rr_per_min: ppg.rr,
    physio_confidence: conf,
    blink_rate_1min: blinkPerMin,
    head_lean_forward: clamp(-pose.pitch / (Math.PI / 6), -1, 1),
    head_yaw_abs: Math.min(1, Math.abs(pose.yaw) / (Math.PI / 3)),
    gesture: gest.name,
    gesture_confidence: gest.confidence,
    gesture_age_ms: gest.age_ms,
    camera_on: true,
    ...axes,
  };

  window.dispatchEvent(new CustomEvent('appy-body-state', { detail }));
}

function _dispatchOff(reason) {
  window.dispatchEvent(new CustomEvent('appy-body-state', { detail: {
    camera_on: _state.running,
    physio_confidence: 0,
    hr_bpm: null,
    hrv_rmssd: null,
    hr_baseline_7d: _loadBaseline()?.hr ?? null,
    rr_per_min: null,
    blink_rate_1min: 0,
    head_lean_forward: 0,
    head_yaw_abs: 0,
    brow_furrow: 0, brow_raise: 0, smile: 0, jaw_tension: 0, eye_engagement: 0,
    gesture: 'None', gesture_confidence: 0, gesture_age_ms: 0,
    appy_energy: 0.5, appy_focus: 0.5, appy_stress: 0, appy_fatigue: 0,
    reason,
  }}));
}

function _emitOff() { _dispatchOff('camera off'); }
