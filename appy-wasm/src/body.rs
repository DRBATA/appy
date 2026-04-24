//! JS ⇄ Rust bridge for the camera-based body sensor.
//!
//! Mirrors the `bridge.rs` pattern: attaches a `CustomEvent` listener on the
//! `window` for `'appy-body-state'`, parses the `detail` object into a
//! `UserBodyState`, and caches the most recent value in a thread-local.
//!
//! `llm.rs` reads the cached state via `current_body_state()` each turn and
//! prepends a dynamic prelude to the system prompt so GLM has the user's
//! physiological signal as grounding for its `<mood>` pick.
//!
//! Nothing from this module persists — the only on-disk state is the baseline
//! that `body-sensor.js` writes to `localStorage['APPY_BODY_BASELINE']`.

use std::cell::RefCell;

use bevy::prelude::*;
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use web_sys::CustomEvent;

use crate::appy::AppyState;
use crate::personality::AppyCommand;

thread_local! {
    static LATEST: RefCell<Option<UserBodyState>> = const { RefCell::new(None) };
    /// Per-gesture last-fire time (ms since page load) so a single sustained
    /// gesture doesn't re-trigger the same physical response every frame.
    static LAST_GESTURE_FIRE: RefCell<Option<(String, f64)>> =
        const { RefCell::new(None) };
}

/// Everything the sensor layer can tell the agent about the user right now.
///
/// Any field may be `None` when the signal is unreliable (low light,
/// off-camera, too little time to estimate). `physio_confidence` gates the
/// whole bundle; when it's low, `llm.rs` tells GLM to ignore body state for
/// this turn.
#[derive(Clone, Debug, Default)]
pub struct UserBodyState {
    // — Physiology (rPPG, CHROM algorithm on forehead ROI) —
    pub hr_bpm: Option<f32>,
    pub hrv_rmssd: Option<f32>,
    pub hr_baseline_7d: Option<f32>,
    pub rr_per_min: Option<f32>,
    pub physio_confidence: f32,

    // — Face (MediaPipe Face Landmarker blendshapes) —
    pub brow_furrow: f32,
    pub brow_raise: f32,
    pub jaw_tension: f32,
    pub smile: f32,
    pub eye_engagement: f32,
    pub blink_rate_1min: f32,

    // — Head pose (derived from 4×4 facial transformation matrix) —
    pub head_lean_forward: f32, // -1 = leaning back, +1 = leaning in
    pub head_yaw_abs: f32,      // 0 = looking at screen, 1 = fully turned

    // — Derived Appy-axis readings —
    pub appy_energy: f32,
    pub appy_focus: f32,
    pub appy_stress: f32,
    pub appy_fatigue: f32,

    // — Hand gesture (MediaPipe Gesture Recognizer + custom Wave detector) —
    //   Possible names: "None" | "Closed_Fist" | "Open_Palm" | "Pointing_Up"
    //                   "Thumb_Down" | "Thumb_Up" | "Victory" | "ILoveYou" | "Wave"
    pub gesture: String,
    pub gesture_confidence: f32,
    pub gesture_age_ms: f32,

    pub camera_on: bool,
}

/// Public accessor used by `llm.rs` to read the latest body state.
pub fn current_body_state() -> Option<UserBodyState> {
    LATEST.with(|l| l.borrow().clone())
}

pub struct BodySensorPlugin;

impl Plugin for BodySensorPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, attach_listener)
            .add_systems(Update, react_to_gestures);
    }
}

/// Map a newly-detected high-confidence gesture straight onto a physical
/// Appy command. Runs each frame, but the per-gesture cooldown means the
/// same sustained pose fires at most once every 3 s.
fn react_to_gestures(mut appy: ResMut<AppyState>) {
    let Some(state) = current_body_state() else { return };
    if !state.camera_on || state.gesture == "None" {
        return;
    }
    // Need a recent, confident detection to fire.
    if state.gesture_age_ms > 900.0 || state.gesture_confidence < 0.55 {
        return;
    }
    let now = js_sys::Date::now();
    let should_fire = LAST_GESTURE_FIRE.with(|slot| {
        let mut slot = slot.borrow_mut();
        if let Some((name, t)) = slot.as_ref() {
            if *name == state.gesture && now - *t < 3000.0 {
                return false;
            }
        }
        *slot = Some((state.gesture.clone(), now));
        true
    });
    if !should_fire {
        return;
    }
    let cmd = match state.gesture.as_str() {
        "Wave" => Some(AppyCommand::Greet),
        "Thumb_Up" => Some(AppyCommand::Celebrate),
        "Victory" => Some(AppyCommand::Celebrate),
        "Thumb_Down" => Some(AppyCommand::Glitch),
        "Pointing_Up" => Some(AppyCommand::OpenFolder),
        "Open_Palm" => Some(AppyCommand::LookAtUser),
        "Closed_Fist" => Some(AppyCommand::FileIt),
        _ => None,
    };
    if let Some(c) = cmd {
        appy.trigger(c);
    }
}

fn attach_listener() {
    let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |ev: web_sys::Event| {
        if let Ok(ce) = ev.dyn_into::<CustomEvent>() {
            let detail = ce.detail();
            let state = parse_state(&detail);
            LATEST.with(|l| *l.borrow_mut() = Some(state));
        }
    });

    if let Some(window) = web_sys::window() {
        let _ = window.add_event_listener_with_callback(
            "appy-body-state",
            closure.as_ref().unchecked_ref(),
        );
    }
    closure.forget();
}

fn parse_state(detail: &JsValue) -> UserBodyState {
    UserBodyState {
        hr_bpm:           get_opt_f32(detail, "hr_bpm"),
        hrv_rmssd:        get_opt_f32(detail, "hrv_rmssd"),
        hr_baseline_7d:   get_opt_f32(detail, "hr_baseline_7d"),
        rr_per_min:       get_opt_f32(detail, "rr_per_min"),
        physio_confidence: get_f32(detail, "physio_confidence"),

        brow_furrow:      get_f32(detail, "brow_furrow"),
        brow_raise:       get_f32(detail, "brow_raise"),
        jaw_tension:      get_f32(detail, "jaw_tension"),
        smile:            get_f32(detail, "smile"),
        eye_engagement:   get_f32(detail, "eye_engagement"),
        blink_rate_1min:  get_f32(detail, "blink_rate_1min"),

        head_lean_forward: get_f32(detail, "head_lean_forward"),
        head_yaw_abs:      get_f32(detail, "head_yaw_abs"),

        appy_energy:      get_f32_or(detail, "appy_energy", 0.5),
        appy_focus:       get_f32_or(detail, "appy_focus", 0.5),
        appy_stress:      get_f32(detail, "appy_stress"),
        appy_fatigue:     get_f32(detail, "appy_fatigue"),

        gesture:            get_string_or(detail, "gesture", "None"),
        gesture_confidence: get_f32(detail, "gesture_confidence"),
        gesture_age_ms:     get_f32(detail, "gesture_age_ms"),

        camera_on:        get_bool(detail, "camera_on"),
    }
}

fn get_string_or(detail: &JsValue, key: &str, fallback: &str) -> String {
    js_sys::Reflect::get(detail, &JsValue::from_str(key))
        .ok()
        .and_then(|v| v.as_string())
        .unwrap_or_else(|| fallback.to_string())
}

fn get_f32(detail: &JsValue, key: &str) -> f32 {
    js_sys::Reflect::get(detail, &JsValue::from_str(key))
        .ok()
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(0.0)
}

fn get_f32_or(detail: &JsValue, key: &str, fallback: f32) -> f32 {
    js_sys::Reflect::get(detail, &JsValue::from_str(key))
        .ok()
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(fallback)
}

fn get_opt_f32(detail: &JsValue, key: &str) -> Option<f32> {
    let v = js_sys::Reflect::get(detail, &JsValue::from_str(key)).ok()?;
    if v.is_null() || v.is_undefined() {
        return None;
    }
    v.as_f64().map(|v| v as f32)
}

fn get_bool(detail: &JsValue, key: &str) -> bool {
    js_sys::Reflect::get(detail, &JsValue::from_str(key))
        .ok()
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
}
