//! Two load-bearing proofs, both **pure Rust** over the committed fixture (no
//! Blender in the build):
//!
//! 1. **Reprojection.** The rendered planar depth back-projects, through the
//!    camera intrinsics + extrinsics, onto the exact rendered surface (the
//!    Position pass — the heightfield as the renderer hit it). The
//!    depth-convention (along optical axis) residual closes to `f32`
//!    precision; the full-vector residual is reported with its cause.
//!
//! Plus an honest twin-fidelity check of the rendered surface against the
//! **analytic** DEM.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "tests may panic on violated preconditions"
)]

use auga_bench::capture::sha256::hex;
use auga_bench::synthetic::{SessionFixture, SyntheticSource, hash_stream};

/// The run-identity seed the determinism golden derives from.
const SEED: [u8; 32] = [0xA8; 32];

/// GOLDEN VALUE — the synthetic session's canonical observation-stream hash
/// (hex). DO NOT EDIT to make a changed source/fixture pass; a legitimate
/// change re-pins with a change log entry.
const PINNED_STREAM_HASH: &str = "6db69be32633ab82d6a3848f9f5ccfd5c52ed88f0927220375d062f39b71d2dd";

/// Reproject `frame`'s depth at every valid pixel and return
/// `(max_depth_axis_residual_m, max_full_vector_residual_m,
/// max_pixel_offset)` against the exact Position pass.
fn reprojection_residuals(frame: &auga_bench::synthetic::FrameData) -> (f64, f64, f64) {
    let mut max_axis = 0.0_f64;
    let mut max_full = 0.0_f64;
    let mut max_px = 0.0_f64;
    let inv = frame.view.inverse();
    for v in 0..frame.height {
        for u in 0..frame.width {
            let idx = (v as usize) * (frame.width as usize) + u as usize;
            if !frame.valid[idx] {
                continue;
            }
            let p_true = frame.position_at(u, v);
            let p_reproj = frame.reproject(u, v);
            // Full 3-D residual (metres).
            let full = dist(p_true, p_reproj);
            // Along-optical-axis (planar depth) residual: the stored depth vs
            // the camera-frame z of the exact surface point (linear, so it is
            // independent of any sub-pixel sampling — this is the f32-precise
            // depth-convention proof).
            let cam_z = inv.transform_point(p_true)[2];
            let depth = f64::from(frame.depth[idx]);
            let axis = (depth - cam_z).abs();
            // Equivalent lateral pixel offset of the full residual.
            let px = full / depth * frame.intrinsics.fx();
            max_axis = max_axis.max(axis);
            max_full = max_full.max(full);
            max_px = max_px.max(px);
        }
    }
    (max_axis, max_full, max_px)
}

fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

/// THE reprojection proof: rendered depth reprojects to
/// the known heightfield within `f32` precision.
#[test]
fn rendered_depth_reprojects_to_heightfield_within_float_precision() {
    let fx = SessionFixture::load_committed().expect("committed fixture loads");

    // f32 quantisation bound at this scene's depth range (~12.6 m): one f32
    // ulp is 12.6 · 2⁻²³ ≈ 1.5e-6 m; a few ulp is the honest precision floor.
    const F32_DEPTH_BOUND_M: f64 = 5.0e-6;
    // The full-vector residual carries, in addition, a fixed sub-pixel term:
    // Cycles' data-pass primary-sample sits a constant ≈ 1.5e-3 px off the
    // ideal pixel centre (verified identical for 1 vs 64 spp and identical
    // whether reconstructed from our pinhole or Blender's own `view_frame`
    // corners — a renderer sampling convention, not a model error). The
    // measured session max is ≈ 1.38e-4 m; the bound keeps a small margin.
    const FULL_VECTOR_BOUND_M: f64 = 2.0e-4;

    let mut worst_axis = 0.0_f64;
    let mut worst_full = 0.0_f64;
    let mut worst_px = 0.0_f64;
    for frame in &fx.frames {
        let (axis, full, px) = reprojection_residuals(frame);
        println!(
            "frame {}: depth-axis residual max = {:.3e} m, full-vector max = {:.3e} m \
             (= {:.2e} px lateral)",
            frame.index, axis, full, px
        );
        worst_axis = worst_axis.max(axis);
        worst_full = worst_full.max(full);
        worst_px = worst_px.max(px);
    }
    println!(
        "WORST over session: depth-axis {:.3e} m (bound {:.1e}), full-vector {:.3e} m \
         (= {:.2e} px, bound {:.1e})",
        worst_axis, F32_DEPTH_BOUND_M, worst_full, worst_px, FULL_VECTOR_BOUND_M
    );

    // The load-bearing claim: the depth convention + extrinsics reproject the
    // surface to f32 precision (sub-pixel-independent, no free parameter).
    assert!(
        worst_axis <= F32_DEPTH_BOUND_M,
        "depth-axis reprojection residual {worst_axis:.3e} m exceeds the f32 bound \
         {F32_DEPTH_BOUND_M:.1e} m — a real convention/geometry bug, do not loosen"
    );
    // The full 3-D residual, dominated by the documented sub-milli-pixel
    // Cycles data-pass offset.
    assert!(
        worst_full <= FULL_VECTOR_BOUND_M,
        "full-vector reprojection residual {worst_full:.3e} m exceeds {FULL_VECTOR_BOUND_M:.1e} m"
    );
}

/// One fully hand-worked pixel: every number in the
/// back-projection is printed and checked against the Position pass.
#[test]
fn hand_worked_pixel_reprojection() {
    let fx = SessionFixture::load_committed().expect("load");
    let frame = &fx.frames[0];
    let (u, v) = (64u32, 36u32); // near the principal point / image centre
    let idx = (v as usize) * (frame.width as usize) + u as usize;
    let depth = f64::from(frame.depth[idx]);
    assert!(frame.valid[idx], "the hand-worked pixel must be a real hit");

    let (fxp, fyp) = (frame.intrinsics.fx(), frame.intrinsics.fy());
    let (cx, cy) = (frame.intrinsics.cx(), frame.intrinsics.cy());
    let dir_sensor = [
        (f64::from(u) + 0.5 - cx) / fxp,
        (f64::from(v) + 0.5 - cy) / fyp,
        1.0,
    ];
    let origin = frame.view.transform_point([0.0, 0.0, 0.0]);
    let dir_world = frame.view.transform_vector(dir_sensor);
    let p = frame.reproject(u, v);
    let p_true = frame.position_at(u, v);

    println!("HAND-WORKED PIXEL (frame 0, u=64, v=36):");
    println!("  intrinsics fx={fxp} fy={fyp} cx={cx} cy={cy}");
    println!(
        "  extrinsics t={:?} q(wxyz)={:?}",
        origin,
        frame.view.rotation().quaternion()
    );
    println!("  depth (planar z, m) = {depth}");
    println!("  dir_sensor = {dir_sensor:?}");
    println!("  dir_world  = {dir_world:?}");
    println!("  P_reproj   = {p:?}");
    println!("  P_position = {p_true:?}  (exact rendered surface)");
    println!("  residual   = {:.3e} m", dist(p, p_true));

    assert!(
        dist(p, p_true) <= 1.5e-4,
        "hand-worked pixel reprojects onto the surface"
    );
}

/// The determinism golden: the observation stream hashes to the pinned value,
/// and two independent replays are byte-identical.
#[test]
fn synthetic_observation_stream_is_deterministic_given_a_seed() {
    let fx = SessionFixture::load_committed().expect("load");
    let mut a = SyntheticSource::from_seed(fx.clone(), &SEED);
    let mut b = SyntheticSource::from_seed(fx.clone(), &SEED);
    let ha = hash_stream(&mut a);
    let hb = hash_stream(&mut b);
    println!("stream hash = {}", hex(&ha));
    assert_eq!(ha, hb, "same seed ⇒ byte-identical stream");
    assert_eq!(
        hex(&ha),
        PINNED_STREAM_HASH,
        "GOLDEN FAILURE (do not re-pin without a change log entry)"
    );

    // A different seed changes the derived source id / base stamp, hence the
    // stream — determinism is a *function* of the seed, not a constant.
    let mut c = SyntheticSource::from_seed(fx, &[0x11; 32]);
    let hc = hash_stream(&mut c);
    assert_ne!(ha, hc, "a different seed yields a different stream");
}

/// Honest twin-fidelity: the rendered surface agrees with the analytic DEM over
/// bed-hitting pixels to mesh-discretization level.
#[test]
fn rendered_surface_matches_analytic_dem_to_discretization() {
    let fx = SessionFixture::load_committed().expect("load");
    let frame = &fx.frames[0];
    let mut errs: Vec<f64> = Vec::new();
    for v in 0..frame.height {
        for u in 0..frame.width {
            let idx = (v as usize) * (frame.width as usize) + u as usize;
            if !frame.valid[idx] {
                continue;
            }
            let p = frame.position_at(u, v);
            // Only the bed footprint carries a DEM; walls/floor/rover do not.
            // Restrict to the interior so wall pixels are excluded, and keep
            // near-horizontal surface (bed) by requiring the DEM sample to
            // exist and the point to sit near bed elevation.
            if p[0].abs() > 5.0 || p[1].abs() > 3.0 {
                continue;
            }
            if let Some(dem) = fx.dem.height_at(p[0], p[1])
                && (p[2] - dem).abs() < 0.25
            {
                errs.push((p[2] - dem).abs());
            }
        }
    }
    assert!(
        errs.len() > 500,
        "the bed is well covered ({} samples)",
        errs.len()
    );
    errs.sort_by(f64::total_cmp);
    let median = errs[errs.len() / 2];
    let p95 = errs[errs.len() * 95 / 100];
    let max = errs[errs.len() - 1];
    println!(
        "rendered-vs-analytic DEM over {} bed pixels: median {:.4} mm, p95 {:.4} mm, max {:.4} mm \
         (discretization + f32; synthetic accuracy does not establish real-world accuracy)",
        errs.len(),
        median * 1e3,
        p95 * 1e3,
        max * 1e3
    );
    // A generous, honest bound: the rendered mesh (piecewise-linear displaced
    // grid) vs the analytic heightfield differ by mesh discretization, not by
    // a geometry bug. A convention flip would blow this by metres.
    assert!(
        median <= 0.02,
        "median bed residual {median:.4} m too large — convention bug?"
    );
}
