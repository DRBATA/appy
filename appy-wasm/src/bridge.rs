//! JS <-> Bevy bridge via CustomEvent + thread_local queues.
//!
//! WASM is single-threaded, so `thread_local!` is the right fit (and avoids
//! Bevy's `Send` requirement on Resources). Bevy systems just pop from the
//! queue each frame via a plain free function.

use std::cell::RefCell;
use std::collections::VecDeque;

use bevy::prelude::*;
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use web_sys::{CustomEvent, CustomEventInit};

thread_local! {
    /// Messages from the JS chat input, waiting to be processed by llm.rs.
    static INBOUND: RefCell<VecDeque<String>> = RefCell::new(VecDeque::new());
}

pub struct BridgePlugin;

impl Plugin for BridgePlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, attach_listener);
    }
}

/// Pop the next pending user message (consumed by llm.rs each frame).
pub fn pop_user_message() -> Option<String> {
    INBOUND.with(|q| q.borrow_mut().pop_front())
}

/// Attach a JS event listener once; the closure lives for app lifetime.
fn attach_listener() {
    let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |ev: web_sys::Event| {
        if let Ok(ce) = ev.dyn_into::<CustomEvent>() {
            let detail = ce.detail();
            if let Some(text) = js_sys::Reflect::get(&detail, &JsValue::from_str("text"))
                .ok()
                .and_then(|v| v.as_string())
            {
                INBOUND.with(|q| q.borrow_mut().push_back(text));
            }
        }
    });

    if let Some(window) = web_sys::window() {
        let _ = window.add_event_listener_with_callback(
            "appy-user-msg",
            closure.as_ref().unchecked_ref(),
        );
    }
    closure.forget();
}

/// Push an Appy reply to the chat UI.
pub fn send_reply(text: &str, mood: &str) {
    let Some(window) = web_sys::window() else { return };
    let detail = js_sys::Object::new();
    let _ = js_sys::Reflect::set(&detail, &JsValue::from_str("text"), &JsValue::from_str(text));
    let _ = js_sys::Reflect::set(&detail, &JsValue::from_str("mood"), &JsValue::from_str(mood));
    let init = CustomEventInit::new();
    init.set_detail(&detail);
    if let Ok(ev) = CustomEvent::new_with_event_init_dict("appy-msg", &init) {
        let _ = window.dispatch_event(&ev);
    }
}

/// Push a status update (top-left overlay).
pub fn send_status(text: &str) {
    let Some(window) = web_sys::window() else { return };
    let detail = js_sys::Object::new();
    let _ = js_sys::Reflect::set(&detail, &JsValue::from_str("text"), &JsValue::from_str(text));
    let init = CustomEventInit::new();
    init.set_detail(&detail);
    if let Ok(ev) = CustomEvent::new_with_event_init_dict("appy-status", &init) {
        let _ = window.dispatch_event(&ev);
    }
}
