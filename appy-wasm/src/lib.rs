//! Appy — a cheeky life-debugger robot that lives in your browser.
//!
//! Pipeline:
//!   index.html chat input  -> CustomEvent('appy-user-msg')
//!   -> llm::call_glm() streams GLM-5-turbo
//!   -> personality::parse_tags() extracts <mood> + <command>
//!   -> appy::AppyState updated
//!   -> CustomEvent('appy-msg') pushed back to chat UI

use bevy::prelude::*;
use wasm_bindgen::prelude::*;

mod appy;
mod body;
mod bridge;
mod llm;
mod personality;
mod scene;

// ── Tensor layer (pure-math, no Bevy dep) ─────────────────────────────
// Vocab → phrase → argument → fierz + couple. Lives alongside Bevy but
// is independent — JS can call the tensor_* bindings directly without
// touching the Bevy app. See tensors/mod.rs for the full port summary.
pub mod tensors;
mod tensor_bindings;

#[wasm_bindgen(start)]
pub fn run() {
    // Nice panic messages in browser console
    console_error_panic_hook::set_once();
    console_log::init_with_level(log::Level::Info).ok();

    App::new()
        .add_plugins(
            DefaultPlugins
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        canvas: Some("#appy-canvas".into()),
                        fit_canvas_to_parent: true,
                        prevent_default_event_handling: false,
                        title: "Appy".into(),
                        ..default()
                    }),
                    ..default()
                })
                .set(AssetPlugin {
                    // Assets served from same origin, under /assets/
                    file_path: "assets".to_string(),
                    ..default()
                }),
        )
        .insert_resource(ClearColor(Color::srgb(0.09, 0.12, 0.18)))
        // NOTE: AmbientLight in Bevy 0.18 is a Component spawned alongside the camera,
        // not a Resource. scene.rs adds a dedicated ambient via DirectionalLight instead.
        .add_plugins((
            scene::ScenePlugin,
            appy::AppyPlugin,
            bridge::BridgePlugin,
            body::BodySensorPlugin,
            llm::LlmPlugin,
        ))
        .run();
}
