// ═══════════════════════════════════════════════════════════════════════════
//  stt.js — Appy's ambient speech-to-text via Deepgram
// ═══════════════════════════════════════════════════════════════════════════
//
//  What it does:
//    - Opens the microphone (getUserMedia audio) with echo cancellation
//    - Streams 16 kHz 16-bit PCM over a WebSocket to Deepgram's streaming STT
//    - Fires onUtterance(text) when Deepgram marks a segment `speech_final`
//      (end-of-turn) — so the caller gets one clean "user said this" event
//      per pause, not a stream of partials
//    - Nothing is persisted. Audio is streamed, never stored
//
//  Model:
//    Default is `nova-3`. Override to `flux-general-en` (conversational,
//    end-of-turn model) by setting `localStorage.APPY_STT_MODEL` to that name.
//
//  API key:
//    Read from `localStorage.APPY_DEEPGRAM_KEY` by the caller and passed in.
//
//  Integration shape:
//    Single callback `onUtterance(text)` — the rest of the app treats it as
//    if the user had typed `text` into the chat box. Zero LLM changes needed.
// ═══════════════════════════════════════════════════════════════════════════

const DEFAULT_MODEL = 'nova-3';

/// Build the Deepgram streaming URL. `endpointing=400` = 400 ms of silence
/// before Deepgram declares an utterance done; `utterance_end_ms=1200` =
/// extra grace for `speech_final` to fire when the speaker trails off.
function buildDeepgramUrl(model) {
  const params = new URLSearchParams({
    model,
    encoding: 'linear16',
    sample_rate: '16000',
    channels: '1',
    interim_results: 'false',
    smart_format: 'true',
    punctuate: 'true',
    endpointing: '400',
    utterance_end_ms: '1200',
    vad_events: 'true',
  });
  return `wss://api.deepgram.com/v1/listen?${params.toString()}`;
}

// ─── PCM downsampler AudioWorklet (inlined as a blob URL) ────────────────
//
// The browser mic is typically 44.1 / 48 kHz float. Deepgram wants 16 kHz
// linear16. This worklet runs on the audio thread, downsamples using
// nearest-sample decimation (good enough for speech), and posts Int16Array
// buffers to the main thread, which forwards them to the WebSocket.
const WORKLET_SRC = `
class PCMDownsampler extends AudioWorkletProcessor {
  constructor() {
    super();
    this.targetRate = 16000;
    this.sourceRate = sampleRate;
    this.ratio = this.sourceRate / this.targetRate;
    this.tail = [];
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;

    // Append new frame onto leftover from last process() call
    const buf = new Float32Array(this.tail.length + ch.length);
    buf.set(this.tail, 0);
    buf.set(ch, this.tail.length);

    const outLen = Math.floor(buf.length / this.ratio);
    const out = new Int16Array(outLen);
    for (let j = 0; j < outLen; j++) {
      const src = buf[Math.floor(j * this.ratio)] || 0;
      const clipped = src < -1 ? -1 : src > 1 ? 1 : src;
      out[j] = clipped * 0x7fff;
    }

    // Keep unconsumed tail for next call to avoid boundary glitches
    const consumed = Math.floor(outLen * this.ratio);
    this.tail = Array.from(buf.subarray(consumed));

    if (outLen > 0) {
      this.port.postMessage(out.buffer, [out.buffer]);
    }
    return true;
  }
}
registerProcessor('pcm-downsampler', PCMDownsampler);
`;

// ═══════════════════════════════════════════════════════════════════════════
//  Public API
// ═══════════════════════════════════════════════════════════════════════════

// Cap reconnect attempts so a bad key / scope-less key doesn't burn
// through the user's quota with an infinite loop. After MAX_RETRIES we
// give up and require an explicit user click on the mic pill.
const MAX_RETRIES = 4;

let _state = {
  running: false,
  stream: null,
  ctx: null,
  src: null,
  worklet: null,
  ws: null,
  keepAliveId: null,
  lastAudioTs: 0,
  onUtterance: null,
  statusCb: null,
  retryCount: 0,
  retryTimer: null,
};

/// Start ambient STT.
///   apiKey       — Deepgram API key
///   onUtterance  — callback fired once per finalized segment with (text)
///   statusCb     — optional status string callback for the UI pill
export async function startSTT(apiKey, onUtterance, statusCb) {
  if (_state.running) return;
  if (!apiKey) throw new Error('missing APPY_DEEPGRAM_KEY');
  _state.running = true;
  _state.onUtterance = onUtterance;
  _state.statusCb = statusCb || (() => {});

  _state.statusCb('mic: requesting…');
  try {
    _state.stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
        channelCount: 1,
      },
      video: false,
    });
  } catch (err) {
    _state.running = false;
    _state.statusCb(`mic blocked: ${err.message}`);
    console.warn('[stt] getUserMedia failed', err);
    throw err;
  }

  _state.statusCb('mic: connecting deepgram…');

  // ─── Set up audio graph ───────────────────────────────────────────────
  _state.ctx = new (window.AudioContext || window.webkitAudioContext)();
  const blob = new Blob([WORKLET_SRC], { type: 'application/javascript' });
  const url = URL.createObjectURL(blob);
  try {
    await _state.ctx.audioWorklet.addModule(url);
  } finally {
    URL.revokeObjectURL(url);
  }
  _state.src = _state.ctx.createMediaStreamSource(_state.stream);
  _state.worklet = new AudioWorkletNode(_state.ctx, 'pcm-downsampler');

  // ─── Open Deepgram WebSocket ─────────────────────────────────────────
  const mdl = localStorage.getItem('APPY_STT_MODEL') || DEFAULT_MODEL;
  _state.retryCount = 0;
  _openWs(apiKey, mdl);
}

// ─── Internal: open (or reopen) just the WS layer ───────────────────────
function _openWs(apiKey, model) {
  const wsUrl = buildDeepgramUrl(model);
  // Browser-only auth: Deepgram reads the API key from the
  // `Sec-WebSocket-Protocol` header, which we set via the second arg.
  _state.ws = new WebSocket(wsUrl, ['token', apiKey]);
  _state.ws.binaryType = 'arraybuffer';

  _state.ws.onopen = () => {
    _state.retryCount = 0; // healthy connection — reset backoff
    _state.statusCb('mic: listening');
    _state.worklet.port.onmessage = (e) => {
      if (_state.ws && _state.ws.readyState === WebSocket.OPEN) {
        _state.ws.send(e.data);
        _state.lastAudioTs = performance.now();
      }
    };
    if (!_state.src) return;
    try { _state.src.disconnect(_state.worklet); } catch {}
    _state.src.connect(_state.worklet);

    _state.keepAliveId = setInterval(() => {
      if (!_state.ws || _state.ws.readyState !== WebSocket.OPEN) return;
      if (performance.now() - _state.lastAudioTs > 8000) {
        _state.ws.send(JSON.stringify({ type: 'KeepAlive' }));
      }
    }, 5000);
  };

  _state.ws.onmessage = (ev) => {
    let msg;
    try { msg = JSON.parse(ev.data); } catch { return; }
    if (msg.type === 'Results' || msg.channel) {
      const alt = msg.channel?.alternatives?.[0];
      if (!alt) return;
      const text = (alt.transcript || '').trim();
      if (!text) return;
      if (msg.speech_final) _state.onUtterance(text);
    }
  };

  _state.ws.onerror = (e) => {
    console.warn('[stt] ws error', e);
    _state.statusCb('mic: ws error');
  };

  _state.ws.onclose = (ev) => {
    if (!_state.running) return;
    const isAuthErr = ev.code === 1011 || ev.code === 1008 || ev.code === 1003;
    // Code 1006 with zero successful opens almost always means the
    // upgrade handshake was rejected (bad key, missing scope, network
    // block) — treat it as fatal after a couple of tries.
    const looksLikeAuth = ev.code === 1006 && _state.retryCount >= 1;
    console.info('[stt] ws closed', ev.code, ev.reason, isAuthErr ? '(auth)' : '(net)');
    clearInterval(_state.keepAliveId);
    _state.keepAliveId = null;
    _state.ws = null;

    if (isAuthErr || looksLikeAuth) {
      _state.statusCb('mic: auth failed — rotate APPY_DEEPGRAM_KEY');
      stopSTT();
      return;
    }
    if (_state.retryCount >= MAX_RETRIES) {
      _state.statusCb('mic: gave up — click to retry');
      stopSTT();
      return;
    }
    _state.retryCount++;
    const delay = Math.min(15000, 1000 * 2 ** _state.retryCount); // 2s,4s,8s,15s
    _state.statusCb(`mic: reconnecting in ${Math.round(delay/1000)}s…`);
    _state.retryTimer = setTimeout(() => {
      if (!_state.running) return;
      const k = localStorage.getItem('APPY_DEEPGRAM_KEY');
      if (!k) { stopSTT(); return; }
      _openWs(k, localStorage.getItem('APPY_STT_MODEL') || DEFAULT_MODEL);
    }, delay);
  };
}

export function stopSTT() {
  _state.running = false;
  if (_state.keepAliveId) {
    clearInterval(_state.keepAliveId);
    _state.keepAliveId = null;
  }
  if (_state.retryTimer) {
    clearTimeout(_state.retryTimer);
    _state.retryTimer = null;
  }
  try { _state.worklet?.disconnect(); } catch {}
  try { _state.src?.disconnect(); } catch {}
  try {
    if (_state.ws && _state.ws.readyState === WebSocket.OPEN) {
      // Polite close-frame tells Deepgram to flush.
      _state.ws.send(JSON.stringify({ type: 'CloseStream' }));
    }
  } catch {}
  try { _state.ws?.close(1000, 'user stopped'); } catch {}
  try { _state.ctx?.close(); } catch {}
  _state.stream?.getTracks().forEach((t) => t.stop());
  _state.stream = null;
  _state.ctx = null;
  _state.src = null;
  _state.worklet = null;
  _state.ws = null;
}

export function sttRunning() {
  return _state.running;
}
