# Appy — The Cheeky Life Debugger

A Bevy-in-browser robot companion. Lives on a virtual desk with a cat, a computer monitor, a folder, and a plant. Powered by GLM-5-turbo + Deepgram voice.

## Prerequisites

- Rust (stable) with `wasm32-unknown-unknown` target
- Python 3 (for the dev server)
- `wasm-bindgen-cli` v0.2.100 (the build script installs this automatically)

## Build & Run

```powershell
# First time / after code changes:
.\build.ps1 -Serve
```

Then open http://localhost:8080 in your browser.

## Configuration

API keys are read from browser `localStorage`. Set them once in the DevTools console:

```js
localStorage.setItem('APPY_GLM_KEY', 'sk-...your-z.ai-key...');
localStorage.setItem('APPY_DEEPGRAM_KEY', 'dg-...your-deepgram-key...');
```

Then reload the page. Keys persist across sessions.

## Layout

```
appy-wasm/
├── Cargo.toml           # Bevy 0.18 + wasm-bindgen
├── index.html           # canvas + chat UI + body-sensor pill
├── build.ps1            # one-command build + serve
├── assets/
│   └── models/
│       └── RO_Kis.glb   # robot + cat (copied from ../source/)
├── web/
│   ├── body-sensor.js   # MediaPipe Face Landmarker + CHROM rPPG → UserBodyState
│   └── stt.js           # Deepgram streaming STT → appy-user-msg events
├── src/
│   ├── lib.rs           # wasm entry point
│   ├── scene.rs         # desk + monitor + plant + folder
│   ├── appy.rs          # robot + cat components + animation
│   ├── personality.rs   # tag parser + SYSTEM_PROMPT
│   ├── body.rs          # JS → Rust bridge for UserBodyState
│   ├── bridge.rs        # JS → Rust bridge for chat input
│   └── llm.rs           # GLM chat, injects body prelude into system prompt
└── pkg/                 # wasm-bindgen output (gitignored)
```

## What's in v0.1

- [x] Bevy running in browser via WebGL2
- [x] Desk scene (procedural: cuboid desk, monitor, plant, folder)
- [x] Robot + cat loaded from GLB with gentle idle animation
- [x] Text chat with GLM-5-turbo via fetch
- [x] Tag parser (`<tracing>`, `<crashed>`, `<shipped-it>`) drives animation mood
- [x] **Body sensor — rPPG heart rate + HRV + 52 face blendshapes + head pose, all on-device, grounds GLM's mood pick**
- [x] **Ambient STT — Deepgram streaming, pill toggle, each pause auto-sends as a chat message**
- [ ] Deepgram Aura TTS with full stereo (next)

## Body Sensor — How It Works

Click the **pill in the top-right** of the scene to toggle the camera. First time you enable it, a consent modal explains what happens; after that one click toggles on/off and your preference persists.

**What's captured (all in the same browser tab, nothing leaves your machine)**:
- Heart rate + HRV via CHROM rPPG on your forehead ROI (~15 fps, starts reading after ~10 s of steady face)
- Respiration rate (derived from the same BVP signal)
- 52 face blendshapes via MediaPipe Face Landmarker (brow furrow/raise, jaw tension, smile, eye gaze, blink rate)
- Head pose (lean forward/back, yaw turned-away)
- 4 derived axes: `energy`, `focus`, `stress`, `fatigue`
- 7-day rolling HR/HRV baseline stored in `localStorage['APPY_BODY_BASELINE']`

**How it changes Appy**: before each GLM call, `src/llm.rs` prepends a `USER BODY STATE` prelude to the system prompt. GLM is instructed to treat the body reading as authoritative for the mood pick — if your HRV is down 40% and you type "finished the thing", Appy picks `<crashed>` or `<gc>`, not `<shipped-it>`.

**Privacy**:
- Camera stream lives entirely in the browser tab — no network traffic for video
- Only the `UserBodyState` struct (numbers, not frames) is passed into WASM
- Baseline is 7-day EWMA of HR/HRV only; fully wipeable via `localStorage.removeItem('APPY_BODY_BASELINE')`
- The hidden `<video>` element is 1×1px, opacity 0.001 — it exists only because MediaPipe needs a `HTMLVideoElement`

**What you'll notice**: Appy will pick moods that match how you actually are. Same typed input can produce `<tracing>` vs `<fixing-bug>` vs `<crashed>` depending on your HRV + brow tension. Appy references the signal in sysadmin register (`"your focus tensor is fragmented"`, `"RAM's hot"`) — never raw numbers.

**Models**: MediaPipe Face Landmarker task file loads from Google's CDN (`storage.googleapis.com/mediapipe-models/...`) on first enable, ~3 MB, cached by the browser after that. No model files ship with Appy.

## Ambient STT — How It Works

Click the **mic pill in the top-right** (left of the body pill) to toggle ambient listening. First time you turn it on, a consent modal explains the flow; after that it's one click on / off and your preference persists.

**What happens when mic is on**:
- Microphone captured at 16 kHz mono (echo-cancelled, noise-suppressed) via an `AudioWorklet`
- Raw PCM streamed over WebSocket to Deepgram's `/v1/listen` streaming endpoint
- Every time Deepgram sees a natural pause (`speech_final: true`), the transcript is dispatched as a regular `appy-user-msg` event — identical to you typing and hitting send
- The chat panel shows your spoken text as a user bubble, and Appy replies via the same GLM path (with body-sensor grounding if the camera is also on)

**Why ambient instead of push-to-talk**:
- No button state to manage — just say things
- Flux-style endpointing handles "I'm done talking" for you
- Easy to turn off: one click, and the WebSocket + mic both close

**Model selection**:
- Default: `nova-3`
- Switch to Flux (conversational end-of-turn model) by setting `localStorage.APPY_STT_MODEL = 'flux-general-en'` and reloading

**Privacy**:
- Audio is streamed to Deepgram for transcription only — never stored on our side
- Only the finalized transcript text comes back, and only that text enters the chat log
- Mic stops immediately when you toggle the pill off (WebSocket gets a `CloseStream` frame, `MediaStreamTrack`s are stopped)

**Cost sanity check**: Deepgram streaming is ~$0.0077 per minute. A busy 4-hour coding session where the mic is always on is about **$1.85** in STT.

## Design Principles

1. **Full stereo always** — no spatial audio, no distance attenuation, no filter ducking. Voice sounds like a teammate in the same room.
2. **Minimal animation** — no infinite world streaming, no chunked terrain loading. Scene fits in one frame. Animation is pure Transform tweening, never blocks the render pipeline.
3. **Mobile-first** — canvas fits parent, chat input sticks to bottom, touch-friendly.
4. **Zero cloud lock-in** — GLM + Deepgram today, swappable to any streaming LLM / STT tomorrow.
