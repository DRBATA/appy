// ═══════════════════════════════════════════════════════════════════════════
// spectral_vocabulary.rs — The Vocabulary Tensor (L0)
//
// Immutable spectral dictionary. Every word encoded once, never changed.
// The periodic table of the vault's alphabet.
//
// ENCODING:
//   letter byte b → angle θ = 2π·b/256 → complex point e^{iθ} on S¹
//   pad/chunk to 8 letters per block
//   8-point DFT on complex input → [Complex64; 8]
//   All 8 output bins independent (complex input breaks Hermitian symmetry)
//
// DECODING:
//   [Complex64; 8] → IDFT → 8 complex points near S¹
//   → atan2(im, re) → θ → byte = round(θ·256/(2π)) → UTF-8
//   Exact round-trip for all ASCII text.
//
// BLOCK-CHAIN:
//   Words > 8 letters → split into 8-byte blocks → DFT each
//   Stored as consecutive rows in the tensor.
//   "philosophy" (10 letters) → 2 blocks → 2 rows.
//
// THIS PORT: copied from ibc/tensor-wasm/src/tensors/spectral_vocabulary.rs,
// stripping the cosine search methods (search / search_blocks / search_word)
// and the HDF5 save/load — the new app stores only numbers (positions into
// this table), and persistence is browser-side localStorage when it lands.
// ═══════════════════════════════════════════════════════════════════════════

use num_complex::Complex64;
use std::collections::HashMap;
use std::f64::consts::PI;

pub const BINS: usize = 8;

// ─────────────────────────────────────────────────────────────────────────
// S¹ mapping: byte ↔ complex point on the unit circle
// ─────────────────────────────────────────────────────────────────────────

#[inline]
fn byte_to_s1(b: u8) -> Complex64 {
    let theta = 2.0 * PI * (b as f64) / 256.0;
    Complex64::new(theta.cos(), theta.sin())
}

#[inline]
fn s1_to_byte(z: Complex64) -> u8 {
    if z.norm() < 0.01 {
        return 0;
    }
    let theta = z.im.atan2(z.re);
    let theta_pos = if theta < 0.0 { theta + 2.0 * PI } else { theta };
    let val = theta_pos * 256.0 / (2.0 * PI);
    (val.round() as u16 % 256) as u8
}

// ─────────────────────────────────────────────────────────────────────────
// 8-point DFT via Coppersmith gate factorisation.
// F₈ = P₀ · Q₀₁ · Q₀₂ · P₁ · Q₁₂ · P₂  (applied right to left)
// 12 complex multiplies + 12 additions vs 64 in the brute-force loop.
// Same output, but the D₄ irrep structure (8v, 8s, 8c) is preserved
// through the intermediate gate states.
// ─────────────────────────────────────────────────────────────────────────

/// √2/2 — the only irrational value in the 8th roots of unity.
const S: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// The 8th roots of unity: ω^k = e^{2πi·k/8} for k = 0..7.
const ROOTS_8: [Complex64; BINS] = [
    Complex64::new( 1.0,  0.0),  // ω⁰ = 1
    Complex64::new(  S,    S ),  // ω¹ = e^{iπ/4}
    Complex64::new( 0.0,  1.0),  // ω² = i
    Complex64::new( -S,    S ),  // ω³ = e^{i3π/4}
    Complex64::new(-1.0,  0.0),  // ω⁴ = -1
    Complex64::new( -S,   -S ),  // ω⁵ = e^{i5π/4}
    Complex64::new( 0.0, -1.0),  // ω⁶ = -i
    Complex64::new(  S,   -S ),  // ω⁷ = e^{i7π/4}
];

/// P_J: Hadamard gate on bit J. Mixes amplitudes differing in bit J.
fn gate_p(state: &mut [Complex64; BINS], bit: usize) {
    let stride = 1 << bit;
    let block = stride << 1;
    let s = Complex64::new(S, 0.0);
    let mut base = 0;
    while base < BINS {
        let mut i = 0;
        while i < stride {
            let (a, b) = (base + i, base + i + stride);
            let (x, y) = (state[a], state[b]);
            state[a] = s * (x + y);
            state[b] = s * (x - y);
            i += 1;
        }
        base += block;
    }
}

/// Q_{J,K}: Controlled phase gate. Multiplies by ω^{2^{L-1-K+J}}
/// when bits J AND K are both 1.
fn gate_q(state: &mut [Complex64; BINS], j: usize, k: usize) {
    let exp = 2 - k + j;
    let tw = ROOTS_8[(BINS - (1 << exp)) % BINS];
    let (mj, mk) = (1usize << j, 1usize << k);
    let mut idx = 0;
    while idx < BINS {
        if idx & mj != 0 && idx & mk != 0 {
            state[idx] = state[idx] * tw;
        }
        idx += 1;
    }
}

/// Q⁻¹_{J,K}: Inverse controlled phase gate. Conjugate twiddle factor.
fn gate_q_inv(state: &mut [Complex64; BINS], j: usize, k: usize) {
    let exp = 2 - k + j;
    let tw = ROOTS_8[(1 << exp) % BINS];
    let (mj, mk) = (1usize << j, 1usize << k);
    let mut idx = 0;
    while idx < BINS {
        if idx & mj != 0 && idx & mk != 0 {
            state[idx] = state[idx] * tw;
        }
        idx += 1;
    }
}

/// Bit-reverse permutation for standard DFT output ordering.
fn bit_rev8(state: &mut [Complex64; BINS]) {
    const L: usize = 3;
    let mut i = 0;
    while i < BINS {
        let mut j = 0;
        let mut b = 0;
        while b < L {
            j |= ((i >> b) & 1) << (L - 1 - b);
            b += 1;
        }
        if j > i {
            let tmp = state[i];
            state[i] = state[j];
            state[j] = tmp;
        }
        i += 1;
    }
}

/// 8-point IDFT via Coppersmith inverse gate factorisation.
fn idft8_coppersmith(coeffs: &[Complex64; BINS]) -> [Complex64; BINS] {
    let mut s = *coeffs;
    let scale = Complex64::new((BINS as f64).sqrt(), 0.0);
    for v in s.iter_mut() { *v *= scale; }
    bit_rev8(&mut s);
    gate_p(&mut s, 0);
    gate_q_inv(&mut s, 0, 1);
    gate_q_inv(&mut s, 0, 2);
    gate_p(&mut s, 1);
    gate_q_inv(&mut s, 1, 2);
    gate_p(&mut s, 2);
    s
}

fn dft8_s1(block: &[u8]) -> [Complex64; BINS] {
    let mut s = [Complex64::new(0.0, 0.0); BINS];
    for (i, &b) in block.iter().take(BINS).enumerate() {
        s[i] = byte_to_s1(b);
    }
    // Coppersmith gate decomposition (right to left)
    gate_p(&mut s, 2);      // P₂
    gate_q(&mut s, 1, 2);   // Q₁₂
    gate_p(&mut s, 1);       // P₁
    gate_q(&mut s, 0, 2);   // Q₀₂
    gate_q(&mut s, 0, 1);   // Q₀₁
    gate_p(&mut s, 0);       // P₀
    bit_rev8(&mut s);
    // P gates contribute (1/√2)³ = 1/√8. Convention is 1/N = 1/8.
    // Extra factor: (1/8) / (1/√8) = 1/√8.
    let scale = Complex64::new(std::f64::consts::FRAC_1_SQRT_2, 0.0);
    for v in s.iter_mut() {
        *v *= scale;
    }
    s
}

fn idft8_s1(coeffs: &[Complex64; BINS]) -> [u8; BINS] {
    let time = idft8_coppersmith(coeffs);
    let mut out = [0u8; BINS];
    for j in 0..BINS {
        out[j] = s1_to_byte(time[j]);
    }
    out
}

// ─────────────────────────────────────────────────────────────────────────
// The Vocabulary Tensor
// ─────────────────────────────────────────────────────────────────────────

#[derive(Clone)]
pub struct SpectralVocabulary {
    blocks: Vec<[Complex64; BINS]>,
    offsets: Vec<(usize, usize)>,
    // Runtime memoization: word → offsets index. NOT part of the authoritative
    // store; rebuildable via decode_word on load. Keeps encode_word O(1).
    known: HashMap<String, usize>,
}

impl SpectralVocabulary {
    pub fn new() -> Self {
        SpectralVocabulary {
            blocks: Vec::new(),
            offsets: Vec::new(),
            known: HashMap::new(),
        }
    }

    pub fn word_count(&self) -> usize { self.offsets.len() }
    pub fn total_blocks(&self) -> usize { self.blocks.len() }

    pub fn encode_word(&mut self, word: &str) -> usize {
        let key = word.to_lowercase();
        if let Some(&idx) = self.known.get(&key) {
            return idx;
        }
        let bytes = key.as_bytes();
        let start = self.blocks.len();

        if bytes.is_empty() {
            self.blocks.push([Complex64::new(0.0, 0.0); BINS]);
        } else {
            let mut i = 0;
            while i < bytes.len() {
                let end = (i + BINS).min(bytes.len());
                self.blocks.push(dft8_s1(&bytes[i..end]));
                i += BINS;
            }
        }

        let num_blocks = self.blocks.len() - start;
        let word_idx = self.offsets.len();
        self.offsets.push((start, num_blocks));
        self.known.insert(key, word_idx);
        word_idx
    }

    pub fn encode_words(&mut self, words: &[&str]) -> Vec<usize> {
        words.iter().map(|w| self.encode_word(w)).collect()
    }

    pub fn get_blocks(&self, word_idx: usize) -> Option<&[[Complex64; BINS]]> {
        let &(start, count) = self.offsets.get(word_idx)?;
        Some(&self.blocks[start..start + count])
    }

    pub fn get_spectrum(&self, word_idx: usize) -> Option<&[Complex64; BINS]> {
        let &(start, count) = self.offsets.get(word_idx)?;
        if count != 1 { return None; }
        Some(&self.blocks[start])
    }

    /// Reverse a vocab index back to its word via IDFT of its stored block(s).
    /// This is the "unpeal" at L0 — numbers → letters.
    pub fn decode_word(&self, word_idx: usize) -> Option<String> {
        let &(start, count) = self.offsets.get(word_idx)?;
        let mut bytes = Vec::with_capacity(count * BINS);
        for i in 0..count {
            let block_bytes = idft8_s1(&self.blocks[start + i]);
            bytes.extend_from_slice(&block_bytes);
        }
        while bytes.last() == Some(&0) {
            bytes.pop();
        }
        String::from_utf8(bytes).ok()
    }

    pub fn contains(&self, word: &str) -> bool {
        self.known.contains_key(&word.to_lowercase())
    }

    pub fn word_index(&self, word: &str) -> Option<usize> {
        self.known.get(&word.to_lowercase()).copied()
    }

    pub fn list_all(&self) -> Vec<(usize, String)> {
        (0..self.offsets.len())
            .filter_map(|i| self.decode_word(i).map(|w| (i, w)))
            .collect()
    }

    /// Clear the vocabulary back to empty. Used by reset().
    pub fn clear(&mut self) {
        self.blocks.clear();
        self.offsets.clear();
        self.known.clear();
    }
}

impl Default for SpectralVocabulary {
    fn default() -> Self { Self::new() }
}
