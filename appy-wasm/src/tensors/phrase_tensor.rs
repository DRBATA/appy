// ═══════════════════════════════════════════════════════════════════════════
// phrase_tensor.rs — The Phrase Tensor (L1)
//
// Phrases are ordered compositions of L0 word spectra via quaternion algebra.
// Non-commutative: "dog bites man" ≠ "man bites dog".
//
// CAYLEY-DICKSON LIFT:  ℂ⁸ → ℍ⁴
//   Pair adjacent DFT bins into quaternion bands:
//     band j: q_j = Quat(z_{2j}.re, z_{2j}.im, z_{2j+1}.re, z_{2j+1}.im)
//   Norm-preserving algebra homomorphism.
//
// HAMILTON CHAIN:
//   For N words in a phrase, chain per band:
//     q_phrase[j] = q_word1[j] × q_word2[j] × ... × q_wordN[j]
//   Hamilton product is non-commutative → word order encoded.
//
// PORTED from ibc/tensor-wasm/src/tensors/phrase_tensor.rs, dropping:
//   - phrase_distance / phrase_similarity (cosine — the noise we're leaving)
//   - HDF5 save/load (browser localStorage is the new persistence path)
// ═══════════════════════════════════════════════════════════════════════════

use num_complex::Complex64;

use super::spectral_vocabulary::{SpectralVocabulary, BINS};

pub const BANDS: usize = 4;

// ─────────────────────────────────────────────────────────────────────────
// Quaternion algebra — inlined from tensor-core/quaternion.rs
// ─────────────────────────────────────────────────────────────────────────

/// Quaternion: q = w + xi + yj + zk
#[derive(Clone, Copy, Debug)]
pub struct Quat {
    pub w: f64,
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Quat {
    pub fn new(w: f64, x: f64, y: f64, z: f64) -> Self {
        Quat { w, x, y, z }
    }

    /// Quaternion multiplication (Hamilton product)
    /// This IS concept binding — q1 * q2 encodes "q1 in context of q2"
    pub fn mul(self, rhs: Quat) -> Quat {
        Quat {
            w: self.w * rhs.w - self.x * rhs.x - self.y * rhs.y - self.z * rhs.z,
            x: self.w * rhs.x + self.x * rhs.w + self.y * rhs.z - self.z * rhs.y,
            y: self.w * rhs.y - self.x * rhs.z + self.y * rhs.w + self.z * rhs.x,
            z: self.w * rhs.z + self.x * rhs.y - self.y * rhs.x + self.z * rhs.w,
        }
    }

    pub fn conjugate(self) -> Quat {
        Quat { w: self.w, x: -self.x, y: -self.y, z: -self.z }
    }

    pub fn norm(self) -> f64 {
        (self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z).sqrt()
    }

    pub fn norm_sqr(self) -> f64 {
        self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z
    }

    pub fn add(self, rhs: Quat) -> Quat {
        Quat {
            w: self.w + rhs.w, x: self.x + rhs.x,
            y: self.y + rhs.y, z: self.z + rhs.z,
        }
    }

    pub fn sub(self, rhs: Quat) -> Quat {
        Quat {
            w: self.w - rhs.w, x: self.x - rhs.x,
            y: self.y - rhs.y, z: self.z - rhs.z,
        }
    }

    pub fn scale(self, s: f64) -> Quat {
        Quat { w: self.w * s, x: self.x * s, y: self.y * s, z: self.z * s }
    }
}

// ── Cayley-Dickson lift: ℂ⁸ → ℍ⁴ ──────────────────────────────────────

/// Pair adjacent complex DFT bins into 4 quaternion bands.
/// band j = Quat(z_{2j}.re, z_{2j}.im, z_{2j+1}.re, z_{2j+1}.im)
pub fn cayley_dickson(spectrum: &[Complex64; BINS]) -> [Quat; BANDS] {
    [
        Quat::new(spectrum[0].re, spectrum[0].im, spectrum[1].re, spectrum[1].im),
        Quat::new(spectrum[2].re, spectrum[2].im, spectrum[3].re, spectrum[3].im),
        Quat::new(spectrum[4].re, spectrum[4].im, spectrum[5].re, spectrum[5].im),
        Quat::new(spectrum[6].re, spectrum[6].im, spectrum[7].re, spectrum[7].im),
    ]
}

/// Compose a phrase from word spectra via per-band Hamilton chain.
/// Returns identity [1,0,0,0] per band if empty.
pub fn compose_phrase(word_spectra: &[[Complex64; BINS]]) -> [Quat; BANDS] {
    if word_spectra.is_empty() {
        return [Quat::new(1.0, 0.0, 0.0, 0.0); BANDS];
    }
    let mut chain = cayley_dickson(&word_spectra[0]);
    for spectrum in &word_spectra[1..] {
        let q = cayley_dickson(spectrum);
        for band in 0..BANDS {
            chain[band] = chain[band].mul(q[band]);
        }
    }
    chain
}

// ── PhraseTensor ───────────────────────────────────────────────────────

#[derive(Clone)]
pub struct PhraseTensor {
    pub phrases: Vec<[Quat; BANDS]>,
    /// L0 vocab indices per phrase (-1 padding). The unpeal path at L1:
    /// phrase index → word_ids[phrase] → [vocab.decode_word(id) for id in ids].
    pub word_ids: Vec<Vec<i32>>,
}

impl PhraseTensor {
    pub fn new() -> Self {
        PhraseTensor {
            phrases: Vec::new(),
            word_ids: Vec::new(),
        }
    }

    pub fn phrase_count(&self) -> usize { self.phrases.len() }

    /// Encode a phrase from L0 word indices. Pulls spectra from SpectralVocabulary.
    /// Returns the phrase index.
    pub fn encode_from_indices(
        &mut self,
        indices: &[usize],
        vocab: &SpectralVocabulary,
    ) -> Option<usize> {
        let mut spectra = Vec::with_capacity(indices.len());
        for &idx in indices {
            // For block-chained words (>8 letters), use only the first block
            // (DC representative). Multi-block composition lives in argument_tensor.
            let blocks = vocab.get_blocks(idx)?;
            spectra.push(blocks[0]);
        }
        let chain = compose_phrase(&spectra);
        let ids: Vec<i32> = indices.iter().map(|&i| i as i32).collect();
        let phrase_idx = self.phrases.len();
        self.phrases.push(chain);
        self.word_ids.push(ids);
        Some(phrase_idx)
    }

    /// Encode a phrase from raw text words. Encodes missing words into vocab first.
    /// Returns the phrase index, or `None` if the word list is empty or any word
    /// fails to encode.
    ///
    /// RETURNS `Option` (not panic) — the original implementation `.unwrap()`ed
    /// on the empty-word case. On wasm32-unknown-unknown, that compiles to an
    /// `unreachable` trap that aborts the call *without* dropping any outer
    /// RefMut, permanently poisoning the RefCell borrow counter for any
    /// singleton holding this tensor. Every subsequent call then throws
    /// `recursive use of an object detected`. This was the exact bug APPY
    /// flagged in thread 39. Returning Option keeps the drop path clean.
    pub fn encode_from_text(
        &mut self,
        words: &[&str],
        vocab: &mut SpectralVocabulary,
    ) -> Option<usize> {
        if words.is_empty() {
            return None;
        }
        let indices: Vec<usize> = words.iter().map(|w| vocab.encode_word(w)).collect();
        self.encode_from_indices(&indices, vocab)
    }

    /// Push a pre-composed phrase directly with its word IDs.
    pub fn push_phrase(&mut self, phrase: [Quat; BANDS], word_ids: Vec<i32>) -> usize {
        let idx = self.phrases.len();
        self.phrases.push(phrase);
        self.word_ids.push(word_ids);
        idx
    }

    /// Get the quaternion chain for a phrase.
    pub fn get_phrase(&self, idx: usize) -> Option<&[Quat; BANDS]> {
        self.phrases.get(idx)
    }

    /// Get the L0 word indices that composed this phrase.
    pub fn get_word_ids(&self, idx: usize) -> Option<&[i32]> {
        self.word_ids.get(idx).map(|v| v.as_slice())
    }

    /// Quaternion chain as flat f64 array [[w,x,y,z]; 4] for JSON serialisation.
    pub fn quaternions_as_f64(&self, idx: usize) -> Option<[[f64; 4]; BANDS]> {
        let q = self.phrases.get(idx)?;
        Some([
            [q[0].w, q[0].x, q[0].y, q[0].z],
            [q[1].w, q[1].x, q[1].y, q[1].z],
            [q[2].w, q[2].x, q[2].y, q[2].z],
            [q[3].w, q[3].x, q[3].y, q[3].z],
        ])
    }

    /// List all phrases with their word index counts.
    pub fn list_all(&self) -> Vec<(usize, usize)> {
        (0..self.phrases.len())
            .map(|i| (i, self.word_ids[i].len()))
            .collect()
    }

    /// Clear the phrase tensor back to empty. Used by reset().
    pub fn clear(&mut self) {
        self.phrases.clear();
        self.word_ids.clear();
    }
}

impl Default for PhraseTensor {
    fn default() -> Self { Self::new() }
}
