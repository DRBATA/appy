//! GLM-5 chat client for Appy.
//!
//! Ported pattern from h5rustbevy/src/llm.rs::call_zai_turbo:
//!   - OpenAI-compatible POST to api.z.ai/api/paas/v4/chat/completions
//!   - System prompt injected, user turns appended
//!
//! WASM differences:
//!   - gloo-net fetch instead of reqwest
//!   - wasm_bindgen_futures::spawn_local instead of threads
//!   - API key from localStorage.APPY_GLM_KEY
//!   - Thread-local queues (not Bevy Resources — Rc is !Send)

use std::cell::RefCell;
use std::collections::VecDeque;

use bevy::prelude::*;
use serde::{Deserialize, Serialize};
use wasm_bindgen::JsValue;
use wasm_bindgen_futures::spawn_local;

use crate::appy::AppyState;
use crate::body::{current_body_state, UserBodyState};
use crate::bridge::{pop_user_message, send_reply, send_status};
use crate::personality::{parse_tags, AppyCommand, DebugMood, SYSTEM_PROMPT};

// GLM Coding Plan endpoint — separate from the general API.
// See: https://docs.z.ai/devpack/tool/others
const GLM_ENDPOINT: &str = "https://api.z.ai/api/coding/paas/v4/chat/completions";

// GLM-5-Turbo via Coding Plan — fastest reasoning tier.
// Override to glm-4.5-air / glm-4.6 from localStorage if you want depth.
const GLM_MODEL: &str = "glm-5-turbo";

/// Circuit-breaker cooldown (ms) after a 429. During cooldown we fail fast
/// without touching the network, so we don't hammer a rate-limited API.
const COOLDOWN_MS: f64 = 60_000.0;

pub struct LlmPlugin;

impl Plugin for LlmPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Update, (dispatch_user_messages, drain_replies));
    }
}

#[derive(Clone, Serialize, Deserialize)]
struct ChatTurn {
    role: String,
    content: String,
}

struct ReplyEvent {
    text: String,
    mood: Option<DebugMood>,
    command: Option<AppyCommand>,
}

thread_local! {
    static HISTORY: RefCell<Vec<ChatTurn>> = RefCell::new(Vec::new());
    static REPLIES: RefCell<VecDeque<ReplyEvent>> = RefCell::new(VecDeque::new());
    /// Simple mutex-free "in flight" flag so we don't stack parallel GLM calls.
    static IN_FLIGHT: RefCell<bool> = const { RefCell::new(false) };
    /// Timestamp (ms since epoch) until which we refuse to call z.ai because
    /// they 429'd us. 0 means no cooldown active.
    static COOLDOWN_UNTIL_MS: RefCell<f64> = const { RefCell::new(0.0) };
}

/// Current time in ms since epoch (browser-side).
fn now_ms() -> f64 {
    js_sys::Date::now()
}

/// Seconds remaining on the cooldown, or 0 if none active.
fn cooldown_remaining_secs() -> u32 {
    let until = COOLDOWN_UNTIL_MS.with(|c| *c.borrow());
    let remaining = until - now_ms();
    if remaining > 0.0 {
        (remaining / 1000.0).ceil() as u32
    } else {
        0
    }
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    messages: &'a [ChatTurn],
    temperature: f32,
    max_tokens: u32,
    stream: bool,
}

#[derive(Deserialize)]
struct ChatResponse {
    choices: Vec<Choice>,
}
#[derive(Deserialize)]
struct Choice {
    message: Message,
}
#[derive(Deserialize)]
struct Message {
    content: String,
}

fn get_api_key() -> Option<String> {
    let window = web_sys::window()?;
    let storage = window.local_storage().ok()??;
    storage.get_item("APPY_GLM_KEY").ok()?
}

/// Each frame: pull any chat input, push to history, fire GLM call.
fn dispatch_user_messages() {
    while let Some(text) = pop_user_message() {
        HISTORY.with(|h| {
            h.borrow_mut().push(ChatTurn {
                role: "user".into(),
                content: text.clone(),
            })
        });

        let Some(api_key) = get_api_key() else {
            send_status("missing APPY_GLM_KEY in localStorage");
            continue;
        };

        // Circuit breaker: if z.ai recently 429'd us, fail fast without
        // touching the network — respect their backpressure signal.
        let cooldown = cooldown_remaining_secs();
        if cooldown > 0 {
            REPLIES.with(|r| {
                r.borrow_mut().push_back(ReplyEvent {
                    text: format!(
                        "[z.ai still overloaded — waiting {cooldown}s before trying again]"
                    ),
                    mood: Some(DebugMood::Crashed),
                    command: Some(AppyCommand::Glitch),
                });
            });
            send_status(&format!("cooldown: {cooldown}s"));
            continue;
        }

        // Skip if there's already a pending call — don't stack them.
        let already_flying = IN_FLIGHT.with(|f| *f.borrow());
        if already_flying {
            continue;
        }
        IN_FLIGHT.with(|f| *f.borrow_mut() = true);

        let convo = HISTORY.with(|h| h.borrow().clone());

        spawn_local(async move {
            send_status("thinking…");
            match call_glm_once(&api_key, &convo).await {
                Ok(raw) => {
                    let (mood, command, clean) = parse_tags(&raw);
                    // Fallback: if the model forgot to include a command tag,
                    // default to LookAtUser so Appy always physically reacts.
                    // (Without this, every tag-less reply keeps Appy static.)
                    let command = command.or(Some(AppyCommand::LookAtUser));
                    REPLIES.with(|r| {
                        r.borrow_mut().push_back(ReplyEvent {
                            text: clean,
                            mood,
                            command,
                        });
                    });
                    send_status("appy online");
                }
                Err(err) => {
                    web_sys::console::error_1(&JsValue::from_str(&format!("GLM error: {err}")));
                    // User-friendly message for common errors.
                    let is_overload =
                        err.contains("429") || err.contains("1305") || err.contains("503");
                    let friendly = if is_overload {
                        // Arm the circuit breaker — we will not call z.ai
                        // again for COOLDOWN_MS, so every extra message from
                        // the user fails fast locally instead of pummeling
                        // a rate-limited API.
                        COOLDOWN_UNTIL_MS
                            .with(|c| *c.borrow_mut() = now_ms() + COOLDOWN_MS);
                        format!(
                            "z.ai is overloaded — pausing requests for {}s so we don't pummel them.",
                            (COOLDOWN_MS / 1000.0) as u32
                        )
                    } else if err.contains("401") || err.contains("403") {
                        "auth failed — check your APPY_GLM_KEY in localStorage.".to_string()
                    } else {
                        format!("network error: {err}")
                    };
                    REPLIES.with(|r| {
                        r.borrow_mut().push_back(ReplyEvent {
                            text: format!("[{friendly}]"),
                            mood: Some(DebugMood::Crashed),
                            command: Some(AppyCommand::Glitch),
                        });
                    });
                    send_status("glm error — see console");
                }
            }
            IN_FLIGHT.with(|f| *f.borrow_mut() = false);
        });
    }
}

/// Each frame: push any completed GLM replies to the UI and update Appy.
fn drain_replies(mut appy: ResMut<AppyState>) {
    loop {
        let next = REPLIES.with(|r| r.borrow_mut().pop_front());
        let Some(rep) = next else { break };

        let mood_label: String = rep
            .mood
            .map(|m: DebugMood| m.label().to_string())
            .unwrap_or_default();

        if let Some(m) = rep.mood {
            appy.set_mood(m);
        }
        if let Some(c) = rep.command {
            appy.trigger(c);
        }

        HISTORY.with(|h| {
            h.borrow_mut().push(ChatTurn {
                role: "assistant".into(),
                content: rep.text.clone(),
            });
        });

        send_reply(&rep.text, &mood_label);
    }
}

/// Single GLM call — no retries, no endpoint fallback. If z.ai 429s, the
/// caller arms the circuit breaker and we stop talking to them for a minute.
async fn call_glm_once(api_key: &str, history: &[ChatTurn]) -> Result<String, String> {
    let mut messages = Vec::with_capacity(history.len() + 1);
    // Dynamic body-state prelude is prepended to the static SYSTEM_PROMPT so
    // GLM has the user's physiology + expression as grounding each turn.
    let system_content = match current_body_state() {
        Some(s) if s.camera_on => format!("{}\n\n{}", body_state_prelude(&s), SYSTEM_PROMPT),
        _ => SYSTEM_PROMPT.into(),
    };
    messages.push(ChatTurn {
        role: "system".into(),
        content: system_content,
    });
    messages.extend_from_slice(history);

    let body = ChatRequest {
        model: GLM_MODEL,
        messages: &messages,
        temperature: 0.65,
        max_tokens: 256,
        stream: false,
    };
    let body_json = serde_json::to_string(&body).map_err(|e| e.to_string())?;

    let resp = gloo_net::http::Request::post(GLM_ENDPOINT)
        .header("Authorization", &format!("Bearer {api_key}"))
        .header("Content-Type", "application/json")
        .body(body_json)
        .map_err(|e| e.to_string())?
        .send()
        .await
        .map_err(|e| e.to_string())?;

    if !resp.ok() {
        let status = resp.status();
        let txt = resp.text().await.unwrap_or_default();
        return Err(format!("HTTP {status}: {txt}"));
    }

    let parsed: ChatResponse = resp.json().await.map_err(|e| e.to_string())?;
    parsed
        .choices
        .into_iter()
        .next()
        .map(|c| c.message.content)
        .ok_or_else(|| "GLM returned no choices".to_string())
}

/// Build the dynamic "USER BODY STATE" prelude that sits above SYSTEM_PROMPT.
///
/// Reads from the latest `UserBodyState` cached by `body.rs`. When
/// `physio_confidence` is low we tell GLM to ignore the body numbers
/// (low-light, off-camera, too little time to estimate) — this avoids
/// feeding fabricated readings into the persona.
fn body_state_prelude(s: &UserBodyState) -> String {
    if s.physio_confidence < 0.4 {
        return "USER BODY STATE: unavailable this turn (low confidence — user \
                probably off-camera or low light). Read mood from text only."
            .to_string();
    }

    let hr_line = match (s.hr_bpm, s.hr_baseline_7d) {
        (Some(hr), Some(base)) if base > 0.0 => {
            let pct = ((hr - base) / base * 100.0) as i32;
            format!("heart rate: {:.0} bpm (baseline {:.0}, {:+}%)", hr, base, pct)
        }
        (Some(hr), _) => format!("heart rate: {:.0} bpm (still calibrating baseline)", hr),
        _ => "heart rate: unavailable".into(),
    };
    let hrv_line = s.hrv_rmssd
        .map(|h| format!("hrv rmssd: {:.0} ms", h))
        .unwrap_or_else(|| "hrv: calibrating".into());
    let rr_line = s.rr_per_min
        .map(|r| format!("respiration: {:.0}/min", r))
        .unwrap_or_else(|| "respiration: —".into());

    // Narrative read — give GLM a one-line interpretation it can use verbatim
    // or override. Order matters: stress/fatigue dominate energy/focus.
    let read = narrative_read(s);
    let gesture_line = gesture_phrase(s);

    format!(
        "USER BODY STATE (your ground truth for the energy/focus axes — use it, don't fight it)\n\
         - {hr}\n\
         - {hrv}\n\
         - {rr}\n\
         - face: brow-furrow {bf:.2} (concern/focus), brow-raise {br_up:.2} (curiosity/surprise), jaw-tension {jt:.2}, smile {sm:.2}, eye-engagement {ee:.2}\n\
         - blink rate: {br:.0}/min\n\
         - head: {lean:+.2} lean (−1=back, +1=in), {yaw:.2} turned-away\n\
         - hand: {gl}\n\
         - derived axes: energy={e:.2} focus={f:.2} stress={st:.2} fatigue={ft:.2}\n\
         - confidence: {c:.2}\n\
         \n\
         READ: {read}\n\
         \n\
         If body says crashed/stressed/fatigued, DO NOT pick `<shipped-it>` \
         no matter what the user's words claim. Pick the mood that matches \
         the body. Reference the signal lightly in your reply (e.g. \
         \"your focus tensor is fragmented\", \"HRV's down — RAM contention\") \
         — never announce raw numbers. If the user just waved or gave a \
         thumbs-up, acknowledge it briefly in natural speech — do not \
         announce the gesture name.",
        hr = hr_line,
        hrv = hrv_line,
        rr = rr_line,
        bf = s.brow_furrow,
        br_up = s.brow_raise,
        jt = s.jaw_tension,
        sm = s.smile,
        ee = s.eye_engagement,
        br = s.blink_rate_1min,
        lean = s.head_lean_forward,
        yaw = s.head_yaw_abs,
        gl = gesture_line,
        e = s.appy_energy,
        f = s.appy_focus,
        st = s.appy_stress,
        ft = s.appy_fatigue,
        c = s.physio_confidence,
        read = read,
    )
}

/// Natural-language description of the current hand gesture, shown to GLM.
/// Only mentions gestures detected in the last ~3 seconds; anything older
/// becomes "no hand visible" because it's stale for conversational context.
fn gesture_phrase(s: &UserBodyState) -> String {
    if s.gesture == "None" || s.gesture_confidence < 0.55 {
        return "no hand visible".into();
    }
    if s.gesture_age_ms > 3000.0 {
        return "no hand visible".into();
    }
    let age_s = (s.gesture_age_ms / 1000.0).max(0.1);
    let phrase = match s.gesture.as_str() {
        "Wave" => "user just waved at you",
        "Thumb_Up" => "user gave a thumbs-up",
        "Thumb_Down" => "user gave a thumbs-down",
        "Victory" => "user flashed a peace/victory sign",
        "Pointing_Up" => "user is pointing up/forward",
        "Open_Palm" => "user is holding up an open palm (pause/attention)",
        "Closed_Fist" => "user is showing a fist (locked-in)",
        "ILoveYou" => "user is signing 'I love you'",
        other => return format!("{other} ({:.1}s ago)", age_s),
    };
    format!("{phrase} ({:.1}s ago)", age_s)
}

/// One-line interpretive summary of the body state for GLM to anchor on.
fn narrative_read(s: &UserBodyState) -> &'static str {
    if s.appy_stress > 0.6 && s.appy_energy < 0.4 {
        "user is crashed — HRV collapsed, low energy. Suggest gc or a pause."
    } else if s.appy_stress > 0.55 && s.appy_focus > 0.6 {
        "user is in sustained focus with rising stress. Fixing-bug territory. \
         If they've been at it a while, consider gc."
    } else if s.appy_focus > 0.7 && s.appy_stress < 0.4 {
        "user is in flow — engaged, calm focus. Tracing or profiling."
    } else if s.appy_fatigue > 0.55 {
        "user is fatigued — blinks up, gaze drifting. Not a shipping moment."
    } else if s.appy_energy > 0.7 && s.smile > 0.3 {
        "user is genuinely elevated — body agrees with positive text. \
         Shipped-it is fair game here."
    } else if s.head_yaw_abs > 0.5 || s.eye_engagement < 0.3 {
        "user is mentally off-screen (turned away or gaze drifted). \
         Short reply, don't demand attention."
    } else {
        "user is in a calm baseline — listening or tracing depending on text."
    }
}

