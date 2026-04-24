// ═══════════════════════════════════════════════════════════════════════════
// argument_tensor.rs — The Argument Tensor (L2)
//
// An "argument" is a 4-axis SPAR spinor in (ℝ³²)⁴, produced by applying
// Coppersmith DFT to quaternion component trajectories (w, x, y, z) and
// extracting all harmonics (k=1, k=2, k=3, DC/Nyquist packed).
//
// PIPELINE:
//   Document (any number of words)
//     ↓  chunk_8_boundaries: split into exactly 8 groups
//   8 × words per group
//     ↓  compose_phrase per group (Hamilton chain → [Quat; 4])
//     ↓  push independent phrase + word_ids to PhraseTensor
//   8 × [Quat; 4]
//     ↓  cumulative quaternion product (running Hamilton chain)
//     ↓  spar_from_quats (harmonic slicing)
//   [[f64; 32]; 4] ∈ (ℝ³²)⁴  (4 spinors, one per quaternion axis w,x,y,z)
//
// The output [[f64;32];4] IS the spinor — no separate wrapper. One
// paragraph → one spinor. Per-turn pool: each thread accumulates these
// as conversation progresses. Deep encode: we call encode_propositions
// twice (IS + NOT paragraphs), pass the two resulting spinors into
// fierz_simplex → one 5-vertex FierzEntry.
//
// PORTED from ibc/tensor-wasm/src/tensors/argument_tensor.rs, dropping:
//   - distance() / similarity() (Euclidean / cosine — the noise)
//   - HDF5 save/load
//   - ω₅ operator rotation (the "5ths operators" ceremony — not used by
//     coupling. Kept as optional parameter for signature parity but None
//     is the expected call.)
// ═══════════════════════════════════════════════════════════════════════════

use num_complex::Complex64;
use std::f64::consts::PI;

use super::spectral_vocabulary::{SpectralVocabulary, BINS};
use super::phrase_tensor::{Quat, BANDS, compose_phrase, PhraseTensor};

// ─────────────────────────────────────────────────────────────────────────
// SPAR constants
// ─────────────────────────────────────────────────────────────────────────

pub const SPAR_PHRASES: usize = 8;

/// Number of quaternion component axes: w, x, y, z.
pub const SPAR_AXES: usize = 4;

/// Number of harmonic slices extracted from the 8-point DFT per axis.
/// Slice 0: k=1 — dominant gradient.
/// Slice 1: k=2 — alternating structure (even vs odd groups).
/// Slice 2: k=3 — fine oscillation (triplet-scale variation).
/// Slice 3: DC (k=0) + Nyquist (k=4) packed — scale and grain.
pub const HARMONIC_SLICES: usize = 4;

/// Dimension of the full spinor per axis: 4 harmonic slices × 8 floats each.
pub const SPINOR_DIM: usize = HARMONIC_SLICES * BANDS * 2; // = 32

// ─────────────────────────────────────────────────────────────────────────
// 8-point DFT on f64 input via Coppersmith gates — inlined here to avoid
// cross-module dependency. Used by spar_from_quats to DFT the quaternion
// component trajectories.
// ─────────────────────────────────────────────────────────────────────────

const DFT_S: f64 = std::f64::consts::FRAC_1_SQRT_2;

const ROOTS_8: [Complex64; BINS] = [
    Complex64::new( 1.0,  0.0),
    Complex64::new( DFT_S,  DFT_S),
    Complex64::new( 0.0,  1.0),
    Complex64::new(-DFT_S,  DFT_S),
    Complex64::new(-1.0,  0.0),
    Complex64::new(-DFT_S, -DFT_S),
    Complex64::new( 0.0, -1.0),
    Complex64::new( DFT_S, -DFT_S),
];

fn gate_p(state: &mut [Complex64; BINS], bit: usize) {
    let stride = 1 << bit;
    let block = stride << 1;
    let s = Complex64::new(DFT_S, 0.0);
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

/// 8-point DFT via Coppersmith gates on real-valued input (f64).
fn dft8_coppersmith_f64(input: &[f64; BINS]) -> [Complex64; BINS] {
    let mut s: [Complex64; BINS] =
        std::array::from_fn(|i| Complex64::new(input[i], 0.0));
    gate_p(&mut s, 2);
    gate_q(&mut s, 1, 2);
    gate_p(&mut s, 1);
    gate_q(&mut s, 0, 2);
    gate_q(&mut s, 0, 1);
    gate_p(&mut s, 0);
    bit_rev8(&mut s);
    let extra = Complex64::new(1.0 / (BINS as f64).sqrt(), 0.0);
    for c in &mut s { *c = *c * extra; }
    s
}

// ─────────────────────────────────────────────────────────────────────────
// SPAR chunking + spinor construction
// ─────────────────────────────────────────────────────────────────────────

/// Split a word list into exactly 8 groups for SPAR.
pub fn chunk_8_boundaries(n_words: usize) -> [(usize, usize); SPAR_PHRASES] {
    let base = n_words / SPAR_PHRASES;
    let extra = n_words % SPAR_PHRASES;
    let mut bounds = [(0usize, 0usize); SPAR_PHRASES];
    let mut offset = 0;
    for i in 0..SPAR_PHRASES {
        let len = base + if i < extra { 1 } else { 0 };
        bounds[i] = (offset, offset + len);
        offset += len;
    }
    bounds
}

/// Quaternion-native SPAR: 8 cumulative phrase tensors → 4 × ℝ³² spinors.
///
/// Per quaternion component c ∈ {w, x, y, z}:
///   Per band b (0..4):
///     1. Extract component trajectory: traj[i] = phrases[i][b].component(c)
///     2. Apply dft8_coppersmith_f64 to the 8 values
///     3. Pack ALL harmonics into the spinor:
///
/// Slot layout per axis (32 floats):
///   [0..8]   = k=1 slice: [b0_re, b0_im, b1_re, b1_im, b2_re, b2_im, b3_re, b3_im]
///   [8..16]  = k=2 slice: same layout
///   [16..24] = k=3 slice: same layout
///   [24..32] = DC/Nyq slice: [DC_b0, DC_b1, DC_b2, DC_b3, Nyq_b0, Nyq_b1, Nyq_b2, Nyq_b3]
pub fn spar_from_quats(phrases: &[[Quat; BANDS]; SPAR_PHRASES]) -> [[f64; SPINOR_DIM]; SPAR_AXES] {
    let mut axes = [[0.0f64; SPINOR_DIM]; SPAR_AXES];

    for comp in 0..SPAR_AXES {
        for band in 0..BANDS {
            let traj: [f64; SPAR_PHRASES] = std::array::from_fn(|i| {
                match comp {
                    0 => phrases[i][band].w,
                    1 => phrases[i][band].x,
                    2 => phrases[i][band].y,
                    _ => phrases[i][band].z,
                }
            });
            let spectrum = dft8_coppersmith_f64(&traj);

            // Slice 0 (k=1): dominant gradient
            axes[comp][band * 2]      = spectrum[1].re;
            axes[comp][band * 2 + 1]  = spectrum[1].im;
            // Slice 1 (k=2): alternation
            axes[comp][8  + band * 2]     = spectrum[2].re;
            axes[comp][8  + band * 2 + 1] = spectrum[2].im;
            // Slice 2 (k=3): fine oscillation
            axes[comp][16 + band * 2]     = spectrum[3].re;
            axes[comp][16 + band * 2 + 1] = spectrum[3].im;
            // Slice 3 (DC/Nyquist): grouped
            axes[comp][24 + band]     = spectrum[0].re; // DC
            axes[comp][28 + band]     = spectrum[4].re; // Nyquist
        }
    }

    axes
}

// ── ArgumentTensor ───────────────────────────────────────────────────

#[derive(Clone)]
pub struct ArgumentTensor {
    pub spinors: Vec<[[f64; SPINOR_DIM]; SPAR_AXES]>,
    /// (phrase_start, count) into a shared PhraseTensor. The "count" is
    /// always SPAR_PHRASES in the current pipeline, kept as a field so
    /// downstream can enumerate group-phrases without assuming the stride.
    pub phrase_ranges: Vec<(usize, usize)>,
}

impl ArgumentTensor {
    pub fn new() -> Self {
        ArgumentTensor {
            spinors: Vec::new(),
            phrase_ranges: Vec::new(),
        }
    }

    pub fn count(&self) -> usize { self.spinors.len() }

    /// Encode a document (list of words) into a 4-axis ℝ³² SPAR spinor.
    ///
    /// 1. Chunk words into 8 groups via chunk_8_boundaries
    /// 2. Compose each group into an independent phrase [Quat; 4]
    /// 3. Push each independent phrase + vocab word_ids to PhraseTensor
    /// 4. Compute cumulative phrases (running quaternion product)
    /// 5. Apply spar_from_quats → [[f64; 32]; 4] (harmonic slicing)
    ///
    /// `operators` is retained for signature compatibility with the legacy
    /// ω₅ rotation; pass None for the new app (coupling does not need it —
    /// the 5-simplex handles the signal/noise split on read, not encode).
    ///
    /// Returns the argument index.
    pub fn encode(
        &mut self,
        words: &[&str],
        vocab: &mut SpectralVocabulary,
        phrases: &mut PhraseTensor,
        operators: Option<&[u8; SPAR_PHRASES]>,
    ) -> usize {
        let bounds = chunk_8_boundaries(words.len());
        let phrase_start = phrases.phrase_count();

        let mut independent = [[Quat::new(1.0, 0.0, 0.0, 0.0); BANDS]; SPAR_PHRASES];
        for (g, &(start, end)) in bounds.iter().enumerate() {
            let mut group_ids: Vec<i32> = Vec::new();
            if start < end {
                let group_words = &words[start..end];
                let mut spectra: Vec<_> = group_words.iter()
                    .flat_map(|w| {
                        let idx = vocab.encode_word(w);
                        group_ids.push(idx as i32);
                        vocab.get_blocks(idx).unwrap().to_vec()
                    })
                    .collect();
                if let Some(ops) = operators {
                    let k = (ops[g] % 5) as f64;
                    let omega = Complex64::from_polar(1.0, 2.0 * PI * k / 5.0);
                    for s in spectra.iter_mut() {
                        for bin in 0..8 {
                            s[bin] *= omega;
                        }
                    }
                }
                independent[g] = compose_phrase(&spectra);
            }
            phrases.push_phrase(independent[g], group_ids);
        }

        let mut cumulative = independent;
        for g in 1..SPAR_PHRASES {
            for band in 0..BANDS {
                cumulative[g][band] = cumulative[g - 1][band].mul(independent[g][band]);
            }
        }

        let spinor = spar_from_quats(&cumulative);
        let idx = self.spinors.len();
        self.spinors.push(spinor);
        self.phrase_ranges.push((phrase_start, SPAR_PHRASES));
        idx
    }

    /// Encode 8 pre-chunked proposition groups into a 4-axis ℝ³² SPAR spinor.
    ///
    /// Each group is one proposition's words — bypasses chunk_8_boundaries.
    /// Primary entry point for deep encode: the LLM (GLM-5.1) returns 8
    /// sentences of IS (or NOT) as 8 groups of words, each group becomes
    /// one independent phrase, Hamilton-chain then DFT-slice as usual.
    ///
    /// `groups`: up to 8 word groups (fewer is fine — missing groups
    ///           fall back to identity quaternion).
    /// `operators`: legacy ω₅ rotation, pass None for the new app.
    pub fn encode_propositions(
        &mut self,
        groups: &[Vec<&str>],
        vocab: &mut SpectralVocabulary,
        phrases: &mut PhraseTensor,
        operators: Option<&[u8; SPAR_PHRASES]>,
    ) -> usize {
        let phrase_start = phrases.phrase_count();

        let mut independent = [[Quat::new(1.0, 0.0, 0.0, 0.0); BANDS]; SPAR_PHRASES];
        for g in 0..SPAR_PHRASES {
            let mut group_ids: Vec<i32> = Vec::new();
            if g < groups.len() && !groups[g].is_empty() {
                let group_words = &groups[g];
                let mut spectra: Vec<_> = group_words.iter()
                    .flat_map(|w| {
                        let idx = vocab.encode_word(w);
                        group_ids.push(idx as i32);
                        vocab.get_blocks(idx).unwrap().to_vec()
                    })
                    .collect();
                if let Some(ops) = operators {
                    let k = (ops[g] % 5) as f64;
                    let omega = Complex64::from_polar(1.0, 2.0 * PI * k / 5.0);
                    for s in spectra.iter_mut() {
                        for bin in 0..8 {
                            s[bin] *= omega;
                        }
                    }
                }
                independent[g] = compose_phrase(&spectra);
            }
            phrases.push_phrase(independent[g], group_ids);
        }

        let mut cumulative = independent;
        for g in 1..SPAR_PHRASES {
            for band in 0..BANDS {
                cumulative[g][band] = cumulative[g - 1][band].mul(independent[g][band]);
            }
        }

        let spinor = spar_from_quats(&cumulative);
        let idx = self.spinors.len();
        self.spinors.push(spinor);
        self.phrase_ranges.push((phrase_start, SPAR_PHRASES));
        idx
    }

    /// Get the full 4-axis ℝ³² spinor for an argument.
    pub fn get_spinor_all(&self, idx: usize) -> Option<&[[f64; SPINOR_DIM]; SPAR_AXES]> {
        self.spinors.get(idx)
    }

    /// Encode a word list into a 4-axis ℝ³² SPAR spinor WITHOUT persisting
    /// anywhere. Same math as encode() but nothing gets pushed. Used for the
    /// one-shot "query the Fierz library on every turn" path — the query
    /// spinor shouldn't pollute the thread's argument pool unless we
    /// deliberately call encode() to stamp it in.
    ///
    /// Returns the spinor only. The phrase chain is discarded — we don't
    /// need it downstream for coupling (couple() reads the spinor, not
    /// the L1 cumulative).
    ///
    /// Note: vocab is still mutated (unknown words become encoded — that's
    /// a bounded, semantically correct growth).
    pub fn encode_transient(
        words: &[&str],
        vocab: &mut SpectralVocabulary,
        operators: Option<&[u8; SPAR_PHRASES]>,
    ) -> [[f64; SPINOR_DIM]; SPAR_AXES] {
        let bounds = chunk_8_boundaries(words.len());
        let mut independent = [[Quat::new(1.0, 0.0, 0.0, 0.0); BANDS]; SPAR_PHRASES];

        for (g, &(start, end)) in bounds.iter().enumerate() {
            if start < end {
                let group_words = &words[start..end];
                let mut spectra: Vec<_> = group_words.iter()
                    .flat_map(|w| {
                        let idx = vocab.encode_word(w);
                        vocab.get_blocks(idx).unwrap().to_vec()
                    })
                    .collect();
                if let Some(ops) = operators {
                    let k = (ops[g] % 5) as f64;
                    let omega = Complex64::from_polar(1.0, 2.0 * PI * k / 5.0);
                    for s in spectra.iter_mut() {
                        for bin in 0..8 {
                            s[bin] *= omega;
                        }
                    }
                }
                independent[g] = compose_phrase(&spectra);
            }
        }

        let mut cumulative = independent;
        for g in 1..SPAR_PHRASES {
            for band in 0..BANDS {
                cumulative[g][band] = cumulative[g - 1][band].mul(independent[g][band]);
            }
        }

        spar_from_quats(&cumulative)
    }

    /// Same as `encode_transient` but also consumes pre-chunked groups —
    /// used by deep encode for IS and NOT paragraphs without needing to
    /// invent a sentence splitter for text paragraphs.
    pub fn encode_propositions_transient(
        groups: &[Vec<&str>],
        vocab: &mut SpectralVocabulary,
        operators: Option<&[u8; SPAR_PHRASES]>,
    ) -> [[f64; SPINOR_DIM]; SPAR_AXES] {
        let mut independent = [[Quat::new(1.0, 0.0, 0.0, 0.0); BANDS]; SPAR_PHRASES];
        for g in 0..SPAR_PHRASES {
            if g < groups.len() && !groups[g].is_empty() {
                let group_words = &groups[g];
                let mut spectra: Vec<_> = group_words.iter()
                    .flat_map(|w| {
                        let idx = vocab.encode_word(w);
                        vocab.get_blocks(idx).unwrap().to_vec()
                    })
                    .collect();
                if let Some(ops) = operators {
                    let k = (ops[g] % 5) as f64;
                    let omega = Complex64::from_polar(1.0, 2.0 * PI * k / 5.0);
                    for s in spectra.iter_mut() {
                        for bin in 0..8 {
                            s[bin] *= omega;
                        }
                    }
                }
                independent[g] = compose_phrase(&spectra);
            }
        }

        let mut cumulative = independent;
        for g in 1..SPAR_PHRASES {
            for band in 0..BANDS {
                cumulative[g][band] = cumulative[g - 1][band].mul(independent[g][band]);
            }
        }

        spar_from_quats(&cumulative)
    }

    /// All spinors as a flat slice for bulk operations.
    pub fn all_spinors(&self) -> &[[[f64; SPINOR_DIM]; SPAR_AXES]] {
        &self.spinors
    }

    /// Clear the argument tensor back to empty. Used by reset() and when
    /// a thread gets cleared individually.
    pub fn clear(&mut self) {
        self.spinors.clear();
        self.phrase_ranges.clear();
    }
}

impl Default for ArgumentTensor {
    fn default() -> Self { Self::new() }
}
