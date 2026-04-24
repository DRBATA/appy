// ═══════════════════════════════════════════════════════════════════════════
// fierz_tensor.rs — The Coupling Tensor (L3)
//
// This is the ONLY primitive that distinguishes this app from every other
// retrieval system. Everything else is vocab + algebra setup.
//
// WHAT'S KEPT (from ibc/tensor-wasm/src/tensors/fierz_tensor.rs):
//   Mat8 / Vec8                  — 8×8 real matrices + 8-vectors
//   build_gammas                 — Cl(4,2) generators (Pauli ⊗ Pauli ⊗ Pauli)
//   CliffordAlgebra              — gammas + pseudoscalar (the 64-blade set
//                                  is built but 95% unused; kept for signature
//                                  parity with fierz() and any downstream
//                                  debugging — it's cheap one-time cost)
//   fierz()                      — the trilinear bilinear v × s → c
//   fierz_simplex()              — IS + NOT → 5 vertices on S⁷ via 3 flips
//   FierzEntry                   — a single deep-encode entry (LEAN — only
//                                  what couple() reads + what's needed to
//                                  unpeal back to words)
//   couple()                     — the 80-event Stage 1 crystal
//
// WHAT'S DROPPED from the original ~178KB file:
//   - mirror_q / yukawa / cy_simplex_vol / cy_vertex_vol / pf_degree / pf_beta
//     → all the ringing-path scalar infrastructure. The scalar-collapse
//       graveyard starts here — these only make sense if you're going to
//       squeeze everything through a base = signed_sum / w_sum. The
//       5-simplex does the filtering via interference; we don't need any
//       of this. See thread-state-back "scalar collapse confirmed".
//   - simplex_to_moduli / kahler_from_spinor / volume_form / cy3_volume
//     → Kähler-moduli / Calabi-Yau volume ceremony. Same reason — these
//       fed mirror_q / yukawa which fed ringing.
//   - Picard-Fuchs ODE solver (build_a_ext / gaussian_null_space /
//     picard_fuchs / mirror_map / yukawa_coupling) → entire PF pathway.
//   - gso_project / GsoResult      → ghost projection, same category.
//   - FierzTensor + pair() + pair_transient() + compute_entry()
//     → the large storage/triangulation layer. The new app has a simple
//       Vec<FierzEntry> in Store; no Delaunay lattice, no PF-degree
//       pre-filter, no knn. couple() reads them all — 50ms on 1000 entries
//       is fine for a notes app.
//   - rebuild_triangulation / knn / delaunay_tetrahedra   → broken anyway.
//   - operators_is / operators_not / ω₅ Gepner snap       → not wired to coupling.
//   - phrase_accumulator + L1 ringing fallback            → ringing is out.
//
// Net: ~900 lines removed. The math left is exactly the crystal:
//      Cl(4,2) gammas → fierz bilinear → 5-vertex simplex → couple().
// ═══════════════════════════════════════════════════════════════════════════

use std::f64::consts::PI;

use super::argument_tensor::{HARMONIC_SLICES, SPAR_AXES, SPINOR_DIM};

// ═══════════════════════════════════════════════════════════════════════════
// §1  Mat8 — 8×8 Real Matrix (representation space of Cl(4,2))
// ═══════════════════════════════════════════════════════════════════════════

#[derive(Clone, Debug)]
pub struct Mat8 {
    pub data: [f64; 64],
}

impl Mat8 {
    pub fn zero() -> Self { Mat8 { data: [0.0; 64] } }

    pub fn identity() -> Self {
        let mut m = Self::zero();
        for i in 0..8 { m.data[i * 8 + i] = 1.0; }
        m
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f64 { self.data[r * 8 + c] }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, v: f64) { self.data[r * 8 + c] = v; }

    pub fn mul(&self, other: &Mat8) -> Mat8 {
        let mut result = Mat8::zero();
        for i in 0..8 {
            for j in 0..8 {
                let mut sum = 0.0;
                for k in 0..8 { sum += self.get(i, k) * other.get(k, j); }
                result.set(i, j, sum);
            }
        }
        result
    }

    pub fn add(&self, other: &Mat8) -> Mat8 {
        let mut r = Mat8::zero();
        for i in 0..64 { r.data[i] = self.data[i] + other.data[i]; }
        r
    }

    pub fn scale(&self, s: f64) -> Mat8 {
        let mut r = Mat8::zero();
        for i in 0..64 { r.data[i] = self.data[i] * s; }
        r
    }

    pub fn mat_vec(&self, v: &Vec8) -> Vec8 {
        let mut result = Vec8::zero();
        for i in 0..8 {
            let mut sum = 0.0;
            for j in 0..8 { sum += self.get(i, j) * v.data[j]; }
            result.data[i] = sum;
        }
        result
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// §2  Vec8 — 8-Vector (Spinor Space)
// ═══════════════════════════════════════════════════════════════════════════

#[derive(Clone, Debug)]
pub struct Vec8 {
    pub data: [f64; 8],
}

impl Vec8 {
    pub fn zero() -> Self { Vec8 { data: [0.0; 8] } }

    pub fn from_slice(s: &[f64]) -> Self {
        let mut v = Self::zero();
        let n = s.len().min(8);
        v.data[..n].copy_from_slice(&s[..n]);
        v
    }

    pub fn dot(&self, other: &Vec8) -> f64 {
        self.data.iter().zip(other.data.iter()).map(|(a, b)| a * b).sum()
    }

    pub fn norm(&self) -> f64 { self.dot(self).sqrt() }

    pub fn scale(&self, s: f64) -> Vec8 {
        let mut r = Vec8::zero();
        for i in 0..8 { r.data[i] = self.data[i] * s; }
        r
    }

    pub fn add(&self, other: &Vec8) -> Vec8 {
        let mut r = Vec8::zero();
        for i in 0..8 { r.data[i] = self.data[i] + other.data[i]; }
        r
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// §3  Gamma Construction — Pauli ⊗ Pauli ⊗ Pauli → Cl(4,2)
// ═══════════════════════════════════════════════════════════════════════════
//
// Signature: γ₁²=γ₂²=γ₃²=γ₄²=+I (positive), γ₅²=γ₆²=-I (negative)
//
//   γ₁ = X⊗X⊗X    γ₂ = X⊗X⊗Z    γ₃ = X⊗Z⊗I
//   γ₄ = Z⊗I⊗I    γ₅ = X⊗X⊗Y    γ₆ = X⊗Y⊗I
// ═══════════════════════════════════════════════════════════════════════════

type Mat2 = [f64; 4];

const I2: Mat2 = [1.0, 0.0, 0.0, 1.0];
const X2: Mat2 = [0.0, 1.0, 1.0, 0.0];
const Y2: Mat2 = [0.0, -1.0, 1.0, 0.0];
const Z2: Mat2 = [1.0, 0.0, 0.0, -1.0];

fn kron2(a: &Mat2, b: &Mat2) -> [f64; 16] {
    let mut result = [0.0; 16];
    for i in 0..2 {
        for j in 0..2 {
            let a_ij = a[i * 2 + j];
            for k in 0..2 {
                for l in 0..2 {
                    result[(i * 2 + k) * 4 + (j * 2 + l)] = a_ij * b[k * 2 + l];
                }
            }
        }
    }
    result
}

fn kron42(a: &[f64; 16], b: &Mat2) -> Mat8 {
    let mut result = Mat8::zero();
    for i in 0..4 {
        for j in 0..4 {
            let a_ij = a[i * 4 + j];
            for k in 0..2 {
                for l in 0..2 {
                    result.set(i * 2 + k, j * 2 + l, a_ij * b[k * 2 + l]);
                }
            }
        }
    }
    result
}

fn kronecker3(a: &Mat2, b: &Mat2, c: &Mat2) -> Mat8 {
    kron42(&kron2(a, b), c)
}

fn build_gammas() -> [Mat8; 6] {
    [
        kronecker3(&X2, &X2, &X2), // γ₁ — positive
        kronecker3(&X2, &X2, &Z2), // γ₂ — positive
        kronecker3(&X2, &Z2, &I2), // γ₃ — positive
        kronecker3(&Z2, &I2, &I2), // γ₄ — positive
        kronecker3(&X2, &X2, &Y2), // γ₅ — NEGATIVE (γ₅²=-I)
        kronecker3(&X2, &Y2, &I2), // γ₆ — NEGATIVE (γ₆²=-I)
    ]
}

// ═══════════════════════════════════════════════════════════════════════════
// §4  CliffordAlgebra — gammas + pseudoscalar
// ═══════════════════════════════════════════════════════════════════════════
//
// LEAN: we only need gammas[0..6] and pseudoscalar for fierz() — the other
// fields (triality, p_main, p_inf, blades[64], grades) were used by
// gso_project and moduli ceremony, both dropped. Kept the builder doing
// full blade enumeration because it's a one-time ~microsecond cost and
// guarantees the pseudoscalar comes from the canonical γ₁γ₂γ₃γ₄γ₅γ₆
// product (not a hand-expanded version that could drift).

#[derive(Clone)]
pub struct CliffordAlgebra {
    pub gammas: [Mat8; 6],
    pub pseudoscalar: Mat8,
}

impl CliffordAlgebra {
    /// Build the Cl(4,2) gammas + pseudoscalar. Call once at startup.
    pub fn new() -> Self {
        let gammas = build_gammas();

        // Pseudoscalar = γ₁·γ₂·γ₃·γ₄·γ₅·γ₆ = blade for mask 0b111111.
        let mut pseudoscalar = Mat8::identity();
        for bit in 0..6 {
            pseudoscalar = pseudoscalar.mul(&gammas[bit]);
        }

        CliffordAlgebra { gammas, pseudoscalar }
    }
}

impl Default for CliffordAlgebra {
    fn default() -> Self { Self::new() }
}

// ═══════════════════════════════════════════════════════════════════════════
// §5  Fierz Trilinear Map + FierzSimplex
// ═══════════════════════════════════════════════════════════════════════════
//
// Fierz: ℝ⁸ × ℝ⁸ → ℝ⁸ (vector × spinor → conjugate spinor)
//   c = Σᵢ₌₀⁵ v[i]·(γᵢ·s) + v[6]·s + v[7]·(Γ·s)
//
// 3 flips around triality cycle → 5 vertices on S⁷ → one 4-simplex.
// ═══════════════════════════════════════════════════════════════════════════

/// Fierz trilinear map: v × s → c using gammas + pseudoscalar.
pub fn fierz(v: &Vec8, s: &Vec8, alg: &CliffordAlgebra) -> Vec8 {
    let mut c = Vec8::zero();
    for i in 0..6 {
        let gamma_s = alg.gammas[i].mat_vec(s);
        c = c.add(&gamma_s.scale(v.data[i]));
    }
    c = c.add(&s.scale(v.data[6]));
    let ps_s = alg.pseudoscalar.mat_vec(s);
    c = c.add(&ps_s.scale(v.data[7]));
    c
}

pub fn normalize_vec8(v: &Vec8) -> Vec8 {
    let norm = v.dot(v).sqrt();
    if norm < 1e-15 { return Vec8::zero(); }
    v.scale(1.0 / norm)
}

pub fn geodesic_dist(a: &Vec8, b: &Vec8) -> f64 {
    let dot = a.dot(b).max(-1.0).min(1.0);
    dot.acos()
}

fn spherical_excess(d01: f64, d12: f64, d02: f64) -> f64 {
    let angle_at = |opp: f64, adj1: f64, adj2: f64| -> f64 {
        let s1 = adj1.sin();
        let s2 = adj2.sin();
        if s1.abs() < 1e-15 || s2.abs() < 1e-15 { return 0.0; }
        let cos_a = (opp.cos() - adj1.cos() * adj2.cos()) / (s1 * s2);
        cos_a.max(-1.0).min(1.0).acos()
    };
    let a0 = angle_at(d12, d01, d02);
    let a1 = angle_at(d02, d01, d12);
    let a2 = angle_at(d01, d02, d12);
    (a0 + a1 + a2 - PI).max(0.0)
}

/// Result of the 3-flip Fierz simplex construction.
#[derive(Clone, Debug)]
pub struct FierzSimplex {
    /// The 5 normalized vertices on S⁷: [IS, NOT, refract_1, refract_2, refract_3]
    pub vertices: [Vec8; 5],
    /// Geodesic edge lengths for the 10 edges of the 4-simplex.
    /// Kept as an integrity diagnostic — if any edge is ~0 the simplex
    /// has degenerated (IS and NOT too similar).
    pub edge_lengths: [f64; 10],
    /// Total edge length — rough "how much signal does this crystal carry?"
    pub total_charge: f64,
    /// Spherical excess of the primary triangle (IS, NOT, refract_1).
    /// Used only for degeneracy detection.
    pub primary_area: f64,
}

/// Build a Fierz simplex from IS and NOT spinors via 3 triality flips.
///
/// The 5 vertices:
///   v0 = IS (normalized)
///   v1 = NOT (normalized)
///   v2 = fierz(IS, NOT)       — first Fierz refraction
///   v3 = fierz(NOT, v2)       — second (pivot off NOT × refraction_1)
///   v4 = fierz(v2, IS)        — third (pivot off refraction_1 × IS)
///
/// These 5 points on S⁷ form the crystal the query spinor probes against.
/// Vertex 0 alignment = signal hit. Vertex 1 = anti-signal (NOT match).
/// Vertices 2/3/4 = oblique / refracted resonance.
pub fn fierz_simplex(is_spinor: &Vec8, not_spinor: &Vec8, alg: &CliffordAlgebra) -> FierzSimplex {
    let v0 = normalize_vec8(is_spinor);
    let v1 = normalize_vec8(not_spinor);
    let v2 = normalize_vec8(&fierz(&v0, &v1, alg));
    let v3 = normalize_vec8(&fierz(&v1, &v2, alg));
    let v4 = normalize_vec8(&fierz(&v2, &v0, alg));

    let vertices = [v0.clone(), v1.clone(), v2.clone(), v3.clone(), v4.clone()];

    let pairs: [(usize, usize); 10] = [
        (0,1),(0,2),(0,3),(0,4),(1,2),(1,3),(1,4),(2,3),(2,4),(3,4),
    ];
    let mut edge_lengths = [0.0f64; 10];
    let mut total_charge = 0.0;
    for (i, &(a, b)) in pairs.iter().enumerate() {
        let d = geodesic_dist(&vertices[a], &vertices[b]);
        edge_lengths[i] = d;
        total_charge += d;
    }
    let primary_area = spherical_excess(edge_lengths[0], edge_lengths[4], edge_lengths[1]);

    FierzSimplex { vertices, edge_lengths, total_charge, primary_area }
}

// ═══════════════════════════════════════════════════════════════════════════
// §6  CoupleEvent + couple() — the crystal
// ═══════════════════════════════════════════════════════════════════════════
//
// One query spinor probes one stored FierzEntry:
//   4 axes × 4 harmonic slices × 5 stored vertices = 80 events.
//
// Each event = one interference point. Dense + high-amplitude on multiple
// vertices → quintifringent match. High on vertex 1 (NOT) → anti-signal.
// Flat → entry doesn't couple to this query — stays silent.

/// A single coupling event between a query spinor slice and a stored
/// FierzEntry vertex.
///
/// Fields are populated incrementally across build stages:
/// - Stage 1: `amplitude` = Euclidean dot product of query_slice · stored_vertex
/// - Stage 2 (future): amplitude becomes Clifford bilinear magnitude,
///                     phase extracted from complex re/im projection
/// - Stage 3 (future): cross-harmonic mixing populates `harmonic_out`
/// - Stage 4 (future): `phase_match` (sinc²) populated
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct CoupleEvent {
    /// Quaternion-component axis (0..SPAR_AXES). Query and stored are on
    /// the same axis — coupling does not cross axes.
    pub axis: usize,
    /// Input harmonic indices: (query_slice, stored_slice), each
    /// 0..HARMONIC_SLICES. In Stage 1 these are always equal `(k, k)`.
    pub harmonic_in: (usize, usize),
    /// Output harmonic = (harmonic_in.0 + harmonic_in.1) mod HARMONIC_SLICES.
    /// Populated in Stage 3 (cross-harmonic mixing). Stays 0 at Stage 1.
    pub harmonic_out: usize,
    /// Query-side vertex index (0..5). In Stage 1 always 0 — the raw query
    /// is not decomposed into simplex modes. Stage 2+ may probe the 5-simplex
    /// of its own via a transient fierz_simplex(query, query).
    pub vertex_a: usize,
    /// Stored-side vertex index (0..5). Directly indexes
    /// `entry.vertices[axis][harmonic_in.1][vertex_b]`.
    pub vertex_b: usize,
    /// Coupling amplitude. Stage 1: raw Euclidean dot product.
    pub amplitude: f64,
    /// Coupling phase. Stage 1: 0.0 (magnitude-only).
    pub phase: f64,
    /// Sinc² phase-match weighting. Stage 1: 1.0 (no attenuation).
    pub phase_match: f64,
    /// Downstream operator label — metadata only, does NOT participate
    /// in coupling math. Populated by callers, skipped when None.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub operator_out: Option<String>,
}

/// Stage 1 coupling — Euclidean dot product of each query harmonic slice
/// against each stored vertex. Emits exactly
///   SPAR_AXES × HARMONIC_SLICES × 5 = 80 events per (query, entry).
///
/// Amplitude variation across the 80 events IS the interference pattern.
/// Caller reads the pattern (not a scalar) to decide whether this entry
/// lights up for this query.
///
/// `alg` is unused at Stage 1 — accepted for signature parity with Stage 2
/// (which will call `fierz(query_slice, stored_vertex, alg)` instead of dot).
#[allow(unused_variables)]
pub fn couple(
    query: &[[f64; SPINOR_DIM]; SPAR_AXES],
    entry: &FierzEntry,
    alg: &CliffordAlgebra,
) -> Vec<CoupleEvent> {
    let mut events = Vec::with_capacity(SPAR_AXES * HARMONIC_SLICES * 5);

    for axis in 0..SPAR_AXES {
        for k in 0..HARMONIC_SLICES {
            // Query slice for this axis + harmonic: 8 consecutive f64 from
            // the 32-dim per-axis spinor.
            let query_slice = Vec8::from_slice(&query[axis][k * 8 .. (k + 1) * 8]);

            for v in 0..5 {
                let stored = Vec8 { data: entry.vertices[axis][k][v] };
                let amplitude = query_slice.dot(&stored);
                events.push(CoupleEvent {
                    axis,
                    harmonic_in: (k, k),
                    harmonic_out: 0,
                    vertex_a: 0,
                    vertex_b: v,
                    amplitude,
                    phase: 0.0,
                    phase_match: 1.0,
                    operator_out: None,
                });
            }
        }
    }

    events
}

// ═══════════════════════════════════════════════════════════════════════════
// §7  FierzEntry (LEAN) + builder
// ═══════════════════════════════════════════════════════════════════════════
//
// STORAGE — only numbers, words unpeeled via vocab.decode_word on the
// `is_word_ids` / `not_word_ids` arrays. No is_text / not_text strings.

#[derive(Clone, Debug)]
pub struct FierzEntry {
    /// Monotonic id assigned when this entry was built. Used only for
    /// devtools / UI references.
    pub id: usize,

    /// Vocab indices of the IS paragraph's 8 phrases. Outer Vec is always
    /// length SPAR_PHRASES (8) — missing phrases are empty Vecs. Inner Vec
    /// is the word indices for that phrase. Unpeal: for each word id,
    /// `vocab.decode_word(id)` gives the word.
    pub is_word_ids: Vec<Vec<i32>>,

    /// Vocab indices of the NOT paragraph's 8 phrases.
    pub not_word_ids: Vec<Vec<i32>>,

    /// The 5-vertex simplex per (axis, harmonic) cell — this is what
    /// `couple()` reads. 4 × 4 × 5 × 8 = 640 floats per entry.
    /// Layout: `vertices[axis][harmonic][vertex_idx]` → `[f64; 8]`.
    ///   vertex 0 = IS
    ///   vertex 1 = NOT
    ///   vertex 2..4 = 3 Fierz refractions
    pub vertices: [[[[f64; 8]; 5]; HARMONIC_SLICES]; SPAR_AXES],
}

/// Build a FierzEntry from the two pre-computed spinors (IS + NOT) plus
/// their phrase word-id arrays. The spinors come from
/// `ArgumentTensor::encode_propositions_transient` applied to each of the
/// IS and NOT paragraphs during deep encode.
///
/// Per (axis, harmonic) cell:
///   1. Slice the 8-float harmonic chunk out of IS and NOT spinors.
///   2. Normalize each to S⁷ (required by fierz_simplex).
///   3. Run fierz_simplex(is_vec, not_vec, alg) → 5 vertices.
///   4. Store vertex.data arrays into `vertices[axis][harmonic]`.
///
/// 4 × 4 = 16 simplex constructions per entry. Each fierz_simplex does
/// 3 calls to fierz(), each ~6 mat_vec + 1 pseudoscalar. Still O(microsecond).
pub fn build_fierz_entry(
    id: usize,
    is_all: &[[f64; SPINOR_DIM]; SPAR_AXES],
    is_word_ids: Vec<Vec<i32>>,
    not_all: &[[f64; SPINOR_DIM]; SPAR_AXES],
    not_word_ids: Vec<Vec<i32>>,
    alg: &CliffordAlgebra,
) -> FierzEntry {
    let mut vertices = [[[[0.0f64; 8]; 5]; HARMONIC_SLICES]; SPAR_AXES];

    for axis in 0..SPAR_AXES {
        for h in 0..HARMONIC_SLICES {
            let offset = h * 8;
            let is_raw = Vec8::from_slice(&is_all[axis][offset..offset + 8]);
            let not_raw = Vec8::from_slice(&not_all[axis][offset..offset + 8]);
            let is_norm = is_raw.norm();
            let not_norm = not_raw.norm();
            let is_vec = if is_norm > 1e-30 { is_raw.scale(1.0 / is_norm) } else { is_raw };
            let not_vec = if not_norm > 1e-30 { not_raw.scale(1.0 / not_norm) } else { not_raw };

            let simplex = fierz_simplex(&is_vec, &not_vec, alg);
            for (i, vertex) in simplex.vertices.iter().enumerate() {
                vertices[axis][h][i] = vertex.data;
            }
        }
    }

    FierzEntry { id, is_word_ids, not_word_ids, vertices }
}

// ═══════════════════════════════════════════════════════════════════════════
// Tests — Stage 1 contract (ported from ibc/tensor-wasm tests)
//
//  Stage 1 contract under test (couple at §6):
//     couple(query, entry, alg) → Vec<CoupleEvent>, length == 80
//     event.amplitude == query_slice[axis][harmonic] · entry.vertices[axis][harmonic][vertex]
//     event.harmonic_in == (harmonic, harmonic)
//     event.harmonic_out == 0
//     event.phase == 0.0, event.phase_match == 1.0
// ═══════════════════════════════════════════════════════════════════════════
#[cfg(test)]
mod couple_smoke_tests {
    use super::*;

    fn zero_entry() -> FierzEntry {
        FierzEntry {
            id: 0,
            is_word_ids: vec![Vec::new(); 8],
            not_word_ids: vec![Vec::new(); 8],
            vertices: [[[[0.0; 8]; 5]; HARMONIC_SLICES]; SPAR_AXES],
        }
    }

    /// A query spinor where every 8-slot slice is the unit vector along the
    /// first component: [1,0,0,0,0,0,0,0]. Per-axis that's 32 floats with
    /// four 1.0s.
    fn unit_query() -> [[f64; SPINOR_DIM]; SPAR_AXES] {
        let mut q = [[0.0f64; SPINOR_DIM]; SPAR_AXES];
        for axis in 0..SPAR_AXES {
            for h in 0..HARMONIC_SLICES {
                q[axis][h * 8] = 1.0;
            }
        }
        q
    }

    #[test]
    fn couple_emits_exactly_80_events() {
        let alg = CliffordAlgebra::new();
        let entry = zero_entry();
        let query = unit_query();
        let events = couple(&query, &entry, &alg);
        assert_eq!(events.len(), SPAR_AXES * HARMONIC_SLICES * 5);
        assert_eq!(events.len(), 80);
    }

    #[test]
    fn couple_amplitudes_are_zero_when_entry_is_zero() {
        let alg = CliffordAlgebra::new();
        let entry = zero_entry();
        let query = unit_query();
        let events = couple(&query, &entry, &alg);
        for e in &events {
            assert_eq!(e.amplitude, 0.0);
        }
    }

    #[test]
    fn couple_amplitudes_match_dot_product() {
        let alg = CliffordAlgebra::new();
        let mut entry = zero_entry();

        // Stamp vertex 2 of axis 1, harmonic 3 with a known 8-vector.
        let stored = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        entry.vertices[1][3][2] = stored;

        // Query axis 1, harmonic 3 is (0.1, 0, 0, 0, 0, 0, 0, 0.1) → dot = 0.9
        let mut query = [[0.0f64; SPINOR_DIM]; SPAR_AXES];
        let hoff = 3 * 8;
        query[1][hoff] = 0.1;
        query[1][hoff + 7] = 0.1;

        let events = couple(&query, &entry, &alg);
        let found = events.iter().find(|e| {
            e.axis == 1 && e.harmonic_in == (3, 3) && e.vertex_b == 2
        });
        let ev = found.expect("event for (axis=1, h=3, vertex=2) not found");
        assert!((ev.amplitude - 0.9).abs() < 1e-12, "expected 0.9, got {}", ev.amplitude);
    }

    #[test]
    fn couple_stage1_does_not_populate_phase_or_cross_harmonic() {
        let alg = CliffordAlgebra::new();
        let entry = zero_entry();
        let query = unit_query();
        let events = couple(&query, &entry, &alg);
        for e in &events {
            assert_eq!(e.phase, 0.0);
            assert_eq!(e.phase_match, 1.0);
            assert_eq!(e.harmonic_out, 0);
            assert_eq!(e.vertex_a, 0);
            assert!(e.operator_out.is_none());
            let (h_in, h_out_pair) = e.harmonic_in;
            assert_eq!(h_in, h_out_pair);
        }
    }

    #[test]
    fn couple_event_indices_cover_full_product() {
        let alg = CliffordAlgebra::new();
        let entry = zero_entry();
        let query = unit_query();
        let events = couple(&query, &entry, &alg);
        let mut seen = std::collections::HashSet::new();
        for e in &events {
            let (h, _) = e.harmonic_in;
            assert!(seen.insert((e.axis, h, e.vertex_b)));
        }
        for axis in 0..SPAR_AXES {
            for h in 0..HARMONIC_SLICES {
                for v in 0..5 {
                    assert!(seen.contains(&(axis, h, v)));
                }
            }
        }
    }
}
