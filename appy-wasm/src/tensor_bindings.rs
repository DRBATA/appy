// ═══════════════════════════════════════════════════════════════════════════
// tensor_bindings.rs — wasm-bindgen surface for the tensor layer
//
// Exposes a thread-local Store singleton to JS, plus the four verbs:
//
//   tensor_reset()                               — nuclear reset
//   tensor_clear_thread(tid)                     — clear one thread's pool
//   tensor_encode_turn(tid, text)   → u32        — per-turn paragraph → spinor
//   tensor_encode_deep(is, not)     → u32        — IS+NOT → FierzEntry id
//   tensor_couple_query(text)       → JSON       — probe library, return lit entries
//   tensor_unpeal_entry(id)         → JSON       — reverse one entry to words
//   tensor_list_entries()           → JSON       — summary of all entries
//   tensor_stats()                  → JSON       — counts for devtools
//
// The Store lives in a thread_local RefCell (WASM is single-threaded, so
// RefCell is safe). Every public function:
//   1. Borrows the Store mutably / immutably exactly once
//   2. Does its work against scalar arguments only (no callback re-entry)
//   3. Returns a JSON string or a simple number
//
// This pattern deliberately avoids the RefCell reentrancy bug APPY flagged
// in thread 39 — no function takes a closure, no function calls another
// bindings function while its own borrow is live.
// ═══════════════════════════════════════════════════════════════════════════

use std::cell::RefCell;

use serde::Serialize;
use wasm_bindgen::prelude::*;

use crate::tensors::argument_tensor::{SPAR_AXES, SPAR_PHRASES, SPINOR_DIM};
use crate::tensors::fierz_tensor::{couple, CoupleEvent};
use crate::tensors::store::{Store, ThreadId};

thread_local! {
    static STORE: RefCell<Store> = RefCell::new(Store::new());
}

// ─────────────────────────────────────────────────────────────────────────
// Text → 8-group splitter.
//
// For the smoke test + v0 UI, we use a simple sentence splitter: split on
// `. ! ?` then lowercase-word-tokenize each. Up to 8 sentences are used
// directly as the 8 proposition groups. If the paragraph has fewer, the
// remaining groups stay empty (identity quaternion). If more than 8 are
// supplied, the 9th+ are concatenated into group 8 so nothing is lost.
//
// Tokenization: strip punctuation, lowercase, drop empty tokens.
// Good enough for the smoke test. The real app may later replace this
// with the LLM explicitly returning the 8 sentences it's maintaining.
// ─────────────────────────────────────────────────────────────────────────

fn tokenize(sentence: &str) -> Vec<String> {
    sentence
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric() && c != '\'')
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .collect()
}

fn split_into_groups(paragraph: &str) -> Vec<Vec<String>> {
    let sentences: Vec<&str> = paragraph
        .split(|c: char| c == '.' || c == '!' || c == '?')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();

    let mut groups: Vec<Vec<String>> = Vec::new();
    if sentences.is_empty() {
        // Whole-paragraph fallback: treat all words as one big group.
        groups.push(tokenize(paragraph));
        return groups;
    }

    for (i, s) in sentences.iter().enumerate() {
        if i < SPAR_PHRASES - 1 {
            groups.push(tokenize(s));
        } else if i == SPAR_PHRASES - 1 {
            // Last allowed group — start it.
            groups.push(tokenize(s));
        } else {
            // Overflow — append tokens to the last group.
            let extra = tokenize(s);
            if let Some(last) = groups.last_mut() {
                last.extend(extra);
            }
        }
    }
    groups
}

fn as_refs<'a>(groups: &'a [Vec<String>]) -> Vec<Vec<&'a str>> {
    groups.iter().map(|g| g.iter().map(|s| s.as_str()).collect()).collect()
}

// ─────────────────────────────────────────────────────────────────────────
// Public surface
// ─────────────────────────────────────────────────────────────────────────

/// Nuke all state back to initial. Vocab, phrases, threads, Fierz library —
/// everything cleared. Useful during development and between smoke tests.
#[wasm_bindgen]
pub fn tensor_reset() {
    STORE.with(|s| s.borrow_mut().reset());
}

/// Clear one thread's argument pool. Leaves the Fierz library, vocab, and
/// other threads intact.
#[wasm_bindgen]
pub fn tensor_clear_thread(thread_id: u32) {
    STORE.with(|s| s.borrow_mut().clear_thread(thread_id as ThreadId));
}

/// Encode a turn's paragraph into the thread's argument pool. Returns the
/// argument index within that thread.
#[wasm_bindgen]
pub fn tensor_encode_turn(thread_id: u32, paragraph: &str) -> u32 {
    let groups = split_into_groups(paragraph);
    let refs = as_refs(&groups);

    STORE.with(|s| {
        let mut store = s.borrow_mut();
        // Destructure the Store to get disjoint mutable borrows of
        // vocab, phrases, and thread_arguments. Without this the
        // borrow checker rejects the simultaneous `store.x` accesses
        // inside `encode_propositions` (it sees three separate
        // `&mut store` borrows, not three disjoint fields).
        let Store {
            ref mut vocab,
            ref mut phrases,
            ref mut thread_arguments,
            ..
        } = *store;

        // We use `encode_propositions` shape for consistency with deep
        // encode — the 8-sentence mission statement pattern runs through
        // the same code path for both per-turn and deep encode.
        let arg = thread_arguments
            .entry(thread_id as ThreadId)
            .or_insert_with(crate::tensors::argument_tensor::ArgumentTensor::new);

        let idx = arg.encode_propositions(&refs, vocab, phrases, None);
        idx as u32
    })
}

/// Deep encode: IS paragraph + NOT paragraph → one FierzEntry appended to
/// the library. Returns the new entry id. Both paragraphs are split into
/// up to 8 sentences; fewer is fine (empty groups become identity).
#[wasm_bindgen]
pub fn tensor_encode_deep(is_paragraph: &str, not_paragraph: &str) -> u32 {
    let is_groups = split_into_groups(is_paragraph);
    let not_groups = split_into_groups(not_paragraph);
    let is_refs = as_refs(&is_groups);
    let not_refs = as_refs(&not_groups);

    STORE.with(|s| s.borrow_mut().encode_deep(&is_refs, &not_refs) as u32)
}

/// Wire shape for one coupling probe result — one stored FierzEntry and
/// the 80 events it produced against the query spinor.
#[derive(Serialize)]
struct ProbeHit {
    entry_id: usize,
    /// Short preview of the IS paragraph (first sentence unpealed).
    /// Convenience for devtools — the UI can pull full detail via unpeal_entry.
    is_preview: String,
    /// Short preview of the NOT paragraph.
    not_preview: String,
    /// The 80 CoupleEvents, serialized in axis/harmonic/vertex order.
    events: Vec<CoupleEvent>,
    /// Summary stats from the events — helpful in devtools so you don't
    /// have to crunch 80 numbers by hand to see "is this entry lit?".
    summary: ProbeSummary,
}

#[derive(Serialize)]
struct ProbeSummary {
    /// Mean |amplitude| across all 80 events.
    mean_abs_amp: f64,
    /// Max |amplitude| across all 80 events.
    max_abs_amp: f64,
    /// Per-vertex mean |amplitude|, length 5. Index 0 = IS, 1 = NOT,
    /// 2/3/4 = refractions. A quintifringent hit has all 5 non-flat.
    per_vertex_mean: [f64; 5],
    /// Per-vertex max |amplitude|, length 5.
    per_vertex_max: [f64; 5],
}

#[derive(Serialize)]
struct ProbeResponse {
    query_words_encoded: usize,
    entry_count: usize,
    hits: Vec<ProbeHit>,
}

fn summarize_events(events: &[CoupleEvent]) -> ProbeSummary {
    let mut sum_abs = 0.0;
    let mut max_abs = 0.0f64;
    let mut per_vertex_sum = [0.0f64; 5];
    let mut per_vertex_count = [0usize; 5];
    let mut per_vertex_max = [0.0f64; 5];
    for e in events {
        let a = e.amplitude.abs();
        sum_abs += a;
        if a > max_abs { max_abs = a; }
        per_vertex_sum[e.vertex_b] += a;
        per_vertex_count[e.vertex_b] += 1;
        if a > per_vertex_max[e.vertex_b] { per_vertex_max[e.vertex_b] = a; }
    }
    let mut per_vertex_mean = [0.0f64; 5];
    for v in 0..5 {
        if per_vertex_count[v] > 0 {
            per_vertex_mean[v] = per_vertex_sum[v] / per_vertex_count[v] as f64;
        }
    }
    ProbeSummary {
        mean_abs_amp: if !events.is_empty() { sum_abs / events.len() as f64 } else { 0.0 },
        max_abs_amp: max_abs,
        per_vertex_mean,
        per_vertex_max,
    }
}

/// Probe the Fierz library with a query paragraph. Returns JSON with all
/// entries + their 80-event patterns. The CALLER decides which entries
/// "lit up" by reading the patterns — couple() does not filter.
///
/// For v0 we return all entries, because the whole point is to look at
/// the pattern. Later: add thresholds / top-k / structural filters in the
/// UI layer, never in couple().
#[wasm_bindgen]
pub fn tensor_couple_query(query_paragraph: &str) -> String {
    let groups = split_into_groups(query_paragraph);
    let refs = as_refs(&groups);
    let total_words: usize = refs.iter().map(|g| g.len()).sum();

    STORE.with(|s| {
        let mut store = s.borrow_mut();

        // Encode the query spinor transiently — the probe never pollutes
        // a thread's pool. If the caller wants to persist the turn, they
        // call tensor_encode_turn separately.
        let query_spinor = crate::tensors::argument_tensor::ArgumentTensor
            ::encode_propositions_transient(&refs, &mut store.vocab, None);

        // Drop the mutable borrow before looping over the library (we only
        // need immutable access for the couple loop).
        let algebra = store.algebra.clone();
        let library_len = store.fierz_library.len();

        let mut hits = Vec::with_capacity(library_len);
        for i in 0..library_len {
            let entry = &store.fierz_library[i];
            let events = couple(&query_spinor, entry, &algebra);
            let summary = summarize_events(&events);

            // First-sentence preview via unpeal of the first non-empty group.
            let preview = |groups: &[Vec<i32>]| -> String {
                for group in groups {
                    if group.is_empty() { continue; }
                    let words: Vec<String> = group.iter().filter_map(|&id| {
                        if id < 0 { None } else { store.vocab.decode_word(id as usize) }
                    }).collect();
                    if !words.is_empty() { return words.join(" "); }
                }
                String::new()
            };

            hits.push(ProbeHit {
                entry_id: entry.id,
                is_preview: preview(&entry.is_word_ids),
                not_preview: preview(&entry.not_word_ids),
                events,
                summary,
            });
        }

        let response = ProbeResponse {
            query_words_encoded: total_words,
            entry_count: library_len,
            hits,
        };

        serde_json::to_string(&response).unwrap_or_else(|_| "{}".to_string())
    })
}

/// Reverse one FierzEntry back to its IS and NOT sentences as strings.
/// Returns JSON: `{ is: [sentence, ...], not: [sentence, ...] }`.
/// Returns empty object if the entry id isn't found.
#[wasm_bindgen]
pub fn tensor_unpeal_entry(entry_id: u32) -> String {
    STORE.with(|s| {
        let store = s.borrow();
        match store.unpeal_entry(entry_id as usize) {
            Some((is_sentences, not_sentences)) => {
                let payload = serde_json::json!({
                    "id": entry_id,
                    "is": is_sentences,
                    "not": not_sentences,
                });
                payload.to_string()
            }
            None => "{}".to_string(),
        }
    })
}

/// Summary of all entries in the library — id + first-sentence previews of
/// IS and NOT. Used by devtools + the UI swipe-right panel. Fits in JSON
/// without blowing context up with full content.
#[wasm_bindgen]
pub fn tensor_list_entries() -> String {
    STORE.with(|s| {
        let store = s.borrow();
        let entries: Vec<serde_json::Value> = store.fierz_library.iter().map(|e| {
            let first_non_empty = |groups: &[Vec<i32>]| -> String {
                for group in groups {
                    if group.is_empty() { continue; }
                    let words: Vec<String> = group.iter().filter_map(|&id| {
                        if id < 0 { None } else { store.vocab.decode_word(id as usize) }
                    }).collect();
                    if !words.is_empty() { return words.join(" "); }
                }
                String::new()
            };
            serde_json::json!({
                "id": e.id,
                "is_preview": first_non_empty(&e.is_word_ids),
                "not_preview": first_non_empty(&e.not_word_ids),
            })
        }).collect();
        serde_json::to_string(&entries).unwrap_or_else(|_| "[]".to_string())
    })
}

/// Devtools summary — counts across the runtime state.
#[wasm_bindgen]
pub fn tensor_stats() -> String {
    STORE.with(|s| {
        let store = s.borrow();
        let per_thread: Vec<serde_json::Value> = store.thread_arguments.iter()
            .map(|(tid, arg)| serde_json::json!({
                "thread_id": *tid,
                "arguments": arg.count(),
            }))
            .collect();
        serde_json::json!({
            "vocab_words":     store.vocab.word_count(),
            "vocab_blocks":    store.vocab.total_blocks(),
            "phrases":         store.phrases.phrase_count(),
            "threads":         per_thread,
            "fierz_entries":   store.fierz_library.len(),
            "next_entry_id":   store.next_entry_id,
            "spar_axes":       SPAR_AXES,
            "spinor_dim":      SPINOR_DIM,
        }).to_string()
    })
}
