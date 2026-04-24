// ═══════════════════════════════════════════════════════════════════════════
// store.rs — The runtime Store
//
// Holds all live state: vocab, per-thread argument pools, global Fierz
// library, Clifford algebra singleton. One Store per WASM instance.
//
// LAYOUT:
//   vocab                     — Global. Seeded by first word seen, grows
//                                monotonically. Survives reset().
//   phrases                   — Global (shared between all arguments).
//                                Cleared by reset().
//   thread_arguments: {tid → ArgumentTensor}  — Per-thread. Clears by
//                                reset() and can be cleared per-thread.
//   fierz_library             — Global Vec<FierzEntry>. Every deep encode
//                                appends one. Cleared by reset().
//   algebra                   — Cl(4,2) singleton. Built once at construct.
//
// THREAD ID is a numeric handle; we use u32 for JS-interop friendliness.
// Each note/conversation gets its own thread id (assigned by the UI).
// ═══════════════════════════════════════════════════════════════════════════

use std::collections::HashMap;

use super::argument_tensor::{ArgumentTensor, SPAR_AXES, SPAR_PHRASES, SPINOR_DIM};
use super::fierz_tensor::{build_fierz_entry, CliffordAlgebra, FierzEntry};
use super::phrase_tensor::PhraseTensor;
use super::spectral_vocabulary::SpectralVocabulary;

/// Numeric thread handle — assigned by the UI, opaque to the tensor layer.
pub type ThreadId = u32;

pub struct Store {
    pub vocab: SpectralVocabulary,
    pub phrases: PhraseTensor,
    pub thread_arguments: HashMap<ThreadId, ArgumentTensor>,
    pub fierz_library: Vec<FierzEntry>,
    pub algebra: CliffordAlgebra,
    /// Monotonic id for new FierzEntries. Resets to 0 with reset().
    pub next_entry_id: usize,
}

impl Store {
    pub fn new() -> Self {
        Store {
            vocab: SpectralVocabulary::new(),
            phrases: PhraseTensor::new(),
            thread_arguments: HashMap::new(),
            fierz_library: Vec::new(),
            algebra: CliffordAlgebra::new(),
            next_entry_id: 0,
        }
    }

    /// Full reset: clears vocab, phrases, all thread argument pools, Fierz
    /// library, and the entry id counter. The Clifford algebra is rebuilt
    /// (cheap one-time cost; makes the reset a true clean slate).
    ///
    /// This is the "nuclear" reset — the UI calls it when the user wants
    /// everything wiped. For a softer per-thread clear, see
    /// `clear_thread(tid)`.
    pub fn reset(&mut self) {
        self.vocab.clear();
        self.phrases.clear();
        self.thread_arguments.clear();
        self.fierz_library.clear();
        self.next_entry_id = 0;
        // algebra is immutable; no need to rebuild, but we do for consistency
        // and so downstream snapshots treat reset as a full state flush.
        self.algebra = CliffordAlgebra::new();
    }

    /// Clear one thread's argument pool. Leaves vocab, phrases, Fierz library,
    /// and other threads alone. Used when a note is deleted or cleared while
    /// the app continues running.
    pub fn clear_thread(&mut self, tid: ThreadId) {
        if let Some(arg) = self.thread_arguments.get_mut(&tid) {
            arg.clear();
        }
    }

    /// Get or create the per-thread ArgumentTensor for `tid`.
    pub fn thread_mut(&mut self, tid: ThreadId) -> &mut ArgumentTensor {
        self.thread_arguments.entry(tid).or_insert_with(ArgumentTensor::new)
    }

    /// Read-only access to a per-thread ArgumentTensor, if present.
    pub fn thread(&self, tid: ThreadId) -> Option<&ArgumentTensor> {
        self.thread_arguments.get(&tid)
    }

    // ─────────────────────────────────────────────────────────────────
    // Per-turn flow: paragraph → spinor. Stores in the thread's pool.
    // ─────────────────────────────────────────────────────────────────

    /// Encode one turn's paragraph into a spinor + append to the thread's pool.
    /// Returns the argument index within that thread's ArgumentTensor.
    pub fn encode_turn(&mut self, tid: ThreadId, words: &[&str]) -> usize {
        let arg = self.thread_arguments.entry(tid).or_insert_with(ArgumentTensor::new);
        arg.encode(words, &mut self.vocab, &mut self.phrases, None)
    }

    /// Encode one turn's paragraph into a spinor WITHOUT storing anywhere.
    /// Used for "probe the Fierz library with this turn's mission statement"
    /// when you don't want the query to pollute the thread pool.
    pub fn encode_turn_transient(&mut self, words: &[&str]) -> [[f64; SPINOR_DIM]; SPAR_AXES] {
        ArgumentTensor::encode_transient(words, &mut self.vocab, None)
    }

    // ─────────────────────────────────────────────────────────────────
    // Deep encode: IS paragraph + NOT paragraph → one FierzEntry.
    // Library grows by 1. Nothing lands in any thread's argument pool.
    // ─────────────────────────────────────────────────────────────────

    /// Deep encode: two paragraphs (IS + NOT) → one `FierzEntry` appended
    /// to `fierz_library`. The word-id arrays for both paragraphs are
    /// captured so the entry can be unpealed back to text for display.
    ///
    /// `is_groups` and `not_groups` are pre-chunked 8-sentence paragraphs —
    /// each inner Vec<&str> is one sentence's worth of words. If fewer than
    /// 8 sentences are supplied, missing groups fall back to identity
    /// quaternion (same as `encode_propositions`).
    ///
    /// Returns the assigned entry id.
    pub fn encode_deep(
        &mut self,
        is_groups: &[Vec<&str>],
        not_groups: &[Vec<&str>],
    ) -> usize {
        // Capture word ids up front (the vocab is mutated by encoding, but
        // each word only ever gets one id).
        let is_word_ids: Vec<Vec<i32>> = (0..SPAR_PHRASES).map(|g| {
            if g < is_groups.len() {
                is_groups[g].iter().map(|w| self.vocab.encode_word(w) as i32).collect()
            } else {
                Vec::new()
            }
        }).collect();

        let not_word_ids: Vec<Vec<i32>> = (0..SPAR_PHRASES).map(|g| {
            if g < not_groups.len() {
                not_groups[g].iter().map(|w| self.vocab.encode_word(w) as i32).collect()
            } else {
                Vec::new()
            }
        }).collect();

        // Build spinors transiently — neither IS nor NOT paragraphs go into
        // any thread's argument pool. They live only inside the FierzEntry.
        let is_spinor = ArgumentTensor::encode_propositions_transient(
            is_groups, &mut self.vocab, None,
        );
        let not_spinor = ArgumentTensor::encode_propositions_transient(
            not_groups, &mut self.vocab, None,
        );

        let id = self.next_entry_id;
        self.next_entry_id += 1;

        let entry = build_fierz_entry(
            id,
            &is_spinor, is_word_ids,
            &not_spinor, not_word_ids,
            &self.algebra,
        );
        self.fierz_library.push(entry);
        id
    }

    /// Read-only access to the full Fierz library.
    pub fn fierz_library(&self) -> &[FierzEntry] { &self.fierz_library }

    /// Reverse a FierzEntry back to its IS and NOT words via the vocab.
    /// Returns `(is_sentences, not_sentences)` where each is a Vec of
    /// sentence strings (one per group).
    pub fn unpeal_entry(&self, entry_id: usize) -> Option<(Vec<String>, Vec<String>)> {
        let entry = self.fierz_library.iter().find(|e| e.id == entry_id)?;

        let unpeal = |groups: &[Vec<i32>]| -> Vec<String> {
            groups.iter().map(|group| {
                group.iter().filter_map(|&id| {
                    if id < 0 { None } else { self.vocab.decode_word(id as usize) }
                }).collect::<Vec<_>>().join(" ")
            }).collect()
        };

        Some((unpeal(&entry.is_word_ids), unpeal(&entry.not_word_ids)))
    }
}

impl Default for Store {
    fn default() -> Self { Self::new() }
}
