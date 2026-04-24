// ═══════════════════════════════════════════════════════════════════════════
// tensors — The Coupling Tensor (porting summary — Apr 2026)
//
// Ported from ibc/tensor-wasm/src/tensors/, triaged hard against the thread
// "chat functionality" (thread 39) + "coupling" (April 2026) agreements:
//
//   KEEP:  vocab (DFT round-trip, word⇄indices⇄blocks)
//          phrase (Cayley-Dickson → Hamilton chain → [Quat; 4])
//          argument (paragraph → 8-chunk → spar_from_quats → [[f64;32];4] spinor)
//          fierz  (Cl(4,2) gammas, fierz() bilinear, fierz_simplex(is,not)
//                  5-vertex simplex, couple() 80-event crystal)
//
//   DROP:  ringing (scalar collapse at ringing.rs:374 — graveyard)
//          diag_collide (sorts by total_energy scalar — dev diagnostic)
//          spinor.rs L1 wrapper (ceremony — argument_tensor emits the spinor)
//          auto-surface, queryByDeepRinging (scalar ranking paths in chat.ts)
//          rebuild_triangulation + knn (broken — 0 simplices from 62 entries)
//          Yukawa × CY × PF-gate Fierz extras (only matter if you're
//            going to collapse to a scalar ranking; the 5-simplex does
//            the filtering via interference instead)
//          hdf5-pure persistence (browser uses localStorage if needed)
//          all cosine / Euclidean similarity helpers (phrase/argument)
//
// The coupling is the product. Everything else is either ceremony or
// noise from earlier architectures. See the thread-state-back doc for
// the 1:5 fringe model (birefringent → quintifringent = how deep the
// match resonates across IS / NOT / refraction vertices).
// ═══════════════════════════════════════════════════════════════════════════

pub mod spectral_vocabulary;
pub mod phrase_tensor;
pub mod argument_tensor;
pub mod fierz_tensor;
pub mod store;
