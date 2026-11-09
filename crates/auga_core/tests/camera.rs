#![allow(clippy::unwrap_used)]

use auga_core::camera::{CameraError, CameraModel, Direction, Lens, Normalisation};
use auga_core::{
    Intrinsics, InvalidValue, Pose, PositiveFinite, Rotation, Sensor, SourceId, World,
};

fn camera(lens: Lens, decimation: u32) -> CameraModel {
    CameraModel::new(640, 480, decimation, 700.0, 650.0, 319.5, 239.5, lens).unwrap()
}

fn radial(direction: Direction, normalisation: Normalisation, k1: f64, k2: f64, k3: f64) -> Lens {
    Lens::Radial {
        direction,
        normalisation,
        k1,
        k2,
        k3,
    }
}

fn brown(k1: f64, k2: f64, k3: f64, p1: f64, p2: f64, valid_radius_px: f64) -> Lens {
    Lens::BrownConrady {
        k1,
        k2,
        k3,
        p1,
        p2,
        valid_radius_px,
    }
}

fn close<const N: usize>(actual: [f64; N], expected: [f64; N], tolerance: f64) {
    for (a, e) in actual.into_iter().zip(expected) {
        assert!((a - e).abs() <= tolerance, "{actual:?} != {expected:?}");
    }
}

fn lenses() -> [Lens; 6] {
    [
        Lens::Pinhole,
        brown(-0.12, 0.025, 0.003, 0.002, -0.003, 1000.0),
        radial(
            Direction::Forward,
            Normalisation::Focal,
            -0.12,
            0.025,
            0.003,
        ),
        radial(
            Direction::Inverse,
            Normalisation::Focal,
            -0.12,
            0.025,
            0.003,
        ),
        radial(
            Direction::Forward,
            Normalisation::ImagerWidth,
            -0.12,
            0.025,
            0.003,
        ),
        radial(
            Direction::Inverse,
            Normalisation::ImagerWidth,
            -0.12,
            0.025,
            0.003,
        ),
    ]
}

#[test]
fn synthetic_round_trips_all_lenses_and_decimations() {
    for lens in lenses() {
        for decimation in [1, 2] {
            let camera = camera(lens, decimation);
            for ix in -5..=5 {
                for iy in -4..=4 {
                    let x = f64::from(ix) * 0.08;
                    let y = f64::from(iy) * 0.08;
                    let p = [x, y, 1.0];
                    let uv = camera.project(p).unwrap();
                    let ray = camera.ray(uv).unwrap();
                    let norm = x.hypot(y).hypot(1.0);
                    close(ray, [x / norm, y / norm, 1.0 / norm], 1e-11);
                    close(camera.project(ray).unwrap(), uv, 1e-8);
                }
            }
            for uv in [[0.0, 0.0], [150.25, 103.75], [319.5, 239.5], [450.0, 340.0]] {
                let ray = camera.ray(uv).unwrap();
                close(camera.project(ray).unwrap(), uv, 1e-8);
                let [x, y, z] = ray;
                assert!((x.hypot(y).hypot(z) - 1.0).abs() < 1e-14);
                assert!(z > 0.0);
            }
        }
    }
}

#[test]
fn pinhole_matches_existing_intrinsics_arithmetic() {
    let intrinsics = Intrinsics::new(
        640,
        480,
        PositiveFinite::new(700.0).unwrap(),
        PositiveFinite::new(650.0).unwrap(),
        319.5,
        239.5,
    )
    .unwrap();
    let camera = camera(Lens::Pinhole, 1);
    for [x, y, z] in [[0.2, -0.3, 2.0], [-10.0, 20.0, 0.5], [0.0, 0.0, 1.0]] {
        close(
            camera.project([x, y, z]).unwrap(),
            [
                intrinsics.fx() * (x / z) + intrinsics.cx(),
                intrinsics.fy() * (y / z) + intrinsics.cy(),
            ],
            0.0,
        );
    }
    assert_eq!(camera.width(), 640);
    assert_eq!(camera.height(), 480);
    assert_eq!(camera.decimation(), 1);
    assert_eq!(camera.intrinsics(), [700.0, 650.0, 319.5, 239.5]);
    assert_eq!(camera.lens(), Lens::Pinhole);
}

#[test]
fn decimation_obeys_pixel_centres_in_both_directions() {
    for lens in lenses() {
        let full = camera(lens, 1);
        let half = camera(lens, 2);
        let point = [0.1, -0.2, 1.0];
        let [u, v] = full.project(point).unwrap();
        let expected = [(u + 0.5) / 2.0 - 0.5, (v + 0.5) / 2.0 - 0.5];
        // ImagerWidth changes normalisation when imager width changes; use
        // equal physical imagers for that convention below.
        if !matches!(
            lens,
            Lens::Radial {
                normalisation: Normalisation::ImagerWidth,
                ..
            }
        ) {
            close(half.project(point).unwrap(), expected, 1e-12);
            close(
                half.ray(expected).unwrap(),
                full.ray([u, v]).unwrap(),
                1e-12,
            );
        }
        let decimated = CameraModel::new(320, 240, 2, 700.0, 650.0, 319.5, 239.5, lens).unwrap();
        close(decimated.project(point).unwrap(), expected, 1e-12);
        close(
            decimated.ray(expected).unwrap(),
            full.ray([u, v]).unwrap(),
            1e-12,
        );
    }
}

#[test]
fn radial_conventions_match_independent_polynomial_values() {
    for normalisation in [Normalisation::Focal, Normalisation::ImagerWidth] {
        for decimation in [1, 2] {
            let sigma = match normalisation {
                Normalisation::Focal => 1.0,
                Normalisation::ImagerWidth => 700.0 / (640.0 * f64::from(decimation)),
            };
            let a = 0.4;
            let t: f64 = a * sigma * a * sigma;
            let b = a * (1.0 + 0.2 * t - 0.03 * t.powi(2) + 0.004 * t.powi(3));
            let convert = |r| {
                [
                    (700.0 * 0.6 * r + 320.0) / f64::from(decimation) - 0.5,
                    (650.0 * 0.8 * r + 240.0) / f64::from(decimation) - 0.5,
                ]
            };
            let forward = camera(
                radial(Direction::Forward, normalisation, 0.2, -0.03, 0.004),
                decimation,
            );
            let inverse = camera(
                radial(Direction::Inverse, normalisation, 0.2, -0.03, 0.004),
                decimation,
            );
            close(
                forward.project([0.6 * a, 0.8 * a, 1.0]).unwrap(),
                convert(b),
                1e-12,
            );
            close(
                inverse.project([0.6 * b, 0.8 * b, 1.0]).unwrap(),
                convert(a),
                1e-12,
            );
        }
    }
}

#[test]
fn brown_matches_independent_opencv_equation() {
    let camera = camera(brown(0.1, -0.02, 0.003, 0.01, -0.02, 1000.0), 1);
    let x: f64 = 0.3;
    let y: f64 = -0.2;
    let t = x * x + y * y;
    let radial = 1.0 + 0.1 * t - 0.02 * t.powi(2) + 0.003 * t.powi(3);
    let xd = x * radial + 0.02 * x * y - 0.02 * (t + 2.0 * x * x);
    let yd = y * radial + 0.01 * (t + 2.0 * y * y) - 0.04 * x * y;
    close(
        camera.project([x, y, 1.0]).unwrap(),
        [700.0 * xd + 319.5, 650.0 * yd + 239.5],
        1e-12,
    );
}

#[test]
fn radial_first_stationary_point_restricts_both_directions() {
    for normalisation in [Normalisation::Focal, Normalisation::ImagerWidth] {
        let sigma = 1.0; // fx == imager width.
        for direction in [Direction::Forward, Direction::Inverse] {
            let camera = CameraModel::new(
                100,
                100,
                1,
                100.0,
                100.0,
                50.0,
                50.0,
                radial(direction, normalisation, -1.0 / 3.0, 0.0, 0.0),
            )
            .unwrap();
            let inside = 1.0 - 1e-5;
            let mapped = inside * (1.0 - inside * inside / 3.0);
            let (ru, rd) = match direction {
                Direction::Forward => (inside / sigma, mapped / sigma),
                Direction::Inverse => (mapped / sigma, inside / sigma),
            };
            let uv = camera.project([ru, 0.0, 1.0]).unwrap();
            close(uv, [100.0 * rd + 50.0, 50.0], 1e-7);
            assert!(camera.ray(uv).is_some());
            match direction {
                Direction::Forward => {
                    assert!(camera.project([1.001, 0.0, 1.0]).is_none());
                    assert!(camera.project([1.0, 0.0, 1.0]).is_none());
                    assert!(camera.ray([117.0, 50.0]).is_none());
                }
                Direction::Inverse => {
                    assert!(camera.project([0.667, 0.0, 1.0]).is_none());
                    assert!(camera.ray([150.1, 50.0]).is_none());
                    assert!(camera.ray([150.0, 50.0]).is_none());
                }
            }
        }
    }
}

#[test]
fn first_fold_is_not_missed_when_derivative_recovers() {
    // q(t) = (1 - 4t)(1 - t)(1 - t/4); first stationary r = 0.5.
    for lens in [
        brown(-1.75, 1.05, -1.0 / 7.0, 0.0, 0.0, 1000.0),
        radial(
            Direction::Forward,
            Normalisation::Focal,
            -1.75,
            1.05,
            -1.0 / 7.0,
        ),
    ] {
        let camera = camera(lens, 1);
        assert!(camera.project([0.499, 0.0, 1.0]).is_some());
        assert!(camera.project([0.501, 0.0, 1.0]).is_none());
        assert!(camera.project([1.2, 0.0, 1.0]).is_none());
    }
}

#[test]
fn stationary_point_without_sign_change_still_cuts_domain() {
    // q(t) = (1 - t)^2: derivative touches zero at r = 1.
    let camera = camera(brown(-2.0 / 3.0, 0.2, 0.0, 0.0, 0.0, 10000.0), 1);
    assert!(camera.project([0.99, 0.0, 1.0]).is_some());
    assert!(camera.project([1.01, 0.0, 1.0]).is_none());
}

#[test]
fn brown_fold_and_closed_valid_radius_are_independent() {
    let fold = camera(brown(-1.0 / 3.0, 0.0, 0.0, 0.0, 0.0, 1000.0), 1);
    assert!(fold.project([0.999, 0.0, 1.0]).is_some());
    assert!(fold.project([1.0, 0.0, 1.0]).is_none());
    assert!(fold.project([1.1, 0.0, 1.0]).is_none());
    assert!(fold.ray([319.5 + 700.0 * 0.667, 239.5]).is_none());
    for decimation in [1, 2] {
        let bounded = CameraModel::new(
            100,
            100,
            decimation,
            100.0,
            200.0,
            0.0,
            0.0,
            brown(0.0, 0.0, 0.0, 0.0, 0.0, 50.0),
        )
        .unwrap();
        assert!(bounded.project([0.5, 0.0, 1.0]).is_some());
        assert!(bounded.project([0.0, 0.25, 1.0]).is_some());
        assert!(bounded.project([0.50001, 0.0, 1.0]).is_none());
        assert!(bounded.project([0.0, 0.25001, 1.0]).is_none());
        let endpoint = (50.0 + 0.5) / f64::from(decimation) - 0.5;
        let centre = 0.5 / f64::from(decimation) - 0.5;
        assert!(bounded.ray([endpoint, centre]).is_some());
        assert!(bounded.ray([endpoint + 0.01, centre]).is_none());
    }
}

#[test]
fn radial_image_cap_is_closed_and_uses_imager_dimensions() {
    for direction in [Direction::Forward, Direction::Inverse] {
        let camera = CameraModel::new(
            3,
            4,
            2,
            2.0,
            7.0,
            0.0,
            0.0,
            radial(direction, Normalisation::Focal, 0.0, 0.0, 0.0),
        )
        .unwrap();
        // Imager 6x8: r_img=10/2=5; cap=20, independent of fy.
        assert!(camera.project([20.0, 0.0, 1.0]).is_some());
        assert!(camera.project([20.001, 0.0, 1.0]).is_none());
        assert!(camera.ray([19.75, -0.25]).is_some());
        assert!(camera.ray([19.751, -0.25]).is_none());
    }
}

#[test]
fn invalid_points_and_pixels_are_refused_for_each_lens() {
    for lens in lenses() {
        let camera = camera(lens, 1);
        for point in [[0.0, 0.0, 0.0], [1.0, 1.0, -1.0], [0.0, 0.0, -0.0]] {
            assert!(camera.project(point).is_none());
        }
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for point in [[bad, 0.0, 1.0], [0.0, bad, 1.0], [0.0, 0.0, bad]] {
                assert!(camera.project(point).is_none());
            }
            for pixel in [[bad, 0.0], [0.0, bad]] {
                assert!(camera.ray(pixel).is_none());
            }
        }
        assert!(camera.project([f64::MAX, 0.0, f64::MIN_POSITIVE]).is_none());
        if let Some([x, y, z]) = camera.ray([f64::MAX, f64::MAX]) {
            assert!(x.is_finite() && y.is_finite() && z.is_finite());
            assert!(z > 0.0);
            assert!((x.hypot(y).hypot(z) - 1.0).abs() < 1e-14);
        }
    }
}

#[test]
fn constructors_refuse_each_invalid_scalar() {
    for (parameter, dimensions) in [
        ("width", [0, 480, 1]),
        ("height", [640, 0, 1]),
        ("decimation", [640, 480, 0]),
    ] {
        let [w, h, s] = dimensions;
        assert_eq!(
            CameraModel::new(w, h, s, 700.0, 650.0, 319.5, 239.5, Lens::Pinhole),
            Err(CameraError::InvalidParameter {
                parameter,
                source: InvalidValue::ZeroDimension
            })
        );
    }
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for (parameter, [fx, fy]) in [("fx", [bad, 650.0]), ("fy", [700.0, bad])] {
            let source = if bad.is_finite() {
                InvalidValue::NonPositive
            } else {
                InvalidValue::NonFinite
            };
            assert_eq!(
                CameraModel::new(640, 480, 1, fx, fy, 0.0, 0.0, Lens::Pinhole),
                Err(CameraError::InvalidParameter { parameter, source })
            );
        }
        assert!(
            CameraModel::new(
                640,
                480,
                1,
                700.0,
                650.0,
                0.0,
                0.0,
                brown(0.0, 0.0, 0.0, 0.0, 0.0, bad)
            )
            .is_err()
        );
    }
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for [cx, cy] in [[bad, 0.0], [0.0, bad]] {
            assert!(CameraModel::new(640, 480, 1, 700.0, 650.0, cx, cy, Lens::Pinhole).is_err());
        }
        for lens in [
            brown(bad, 0.0, 0.0, 0.0, 0.0, 100.0),
            brown(0.0, bad, 0.0, 0.0, 0.0, 100.0),
            brown(0.0, 0.0, bad, 0.0, 0.0, 100.0),
            brown(0.0, 0.0, 0.0, bad, 0.0, 100.0),
            brown(0.0, 0.0, 0.0, 0.0, bad, 100.0),
            radial(Direction::Forward, Normalisation::Focal, bad, 0.0, 0.0),
            radial(
                Direction::Inverse,
                Normalisation::ImagerWidth,
                0.0,
                bad,
                0.0,
            ),
            radial(Direction::Forward, Normalisation::Focal, 0.0, 0.0, bad),
        ] {
            assert!(CameraModel::new(640, 480, 1, 700.0, 650.0, 0.0, 0.0, lens).is_err());
        }
    }
}

#[test]
fn unrepresentable_radial_domain_is_refused_without_integer_overflow() {
    assert!(
        CameraModel::new(
            u32::MAX,
            u32::MAX,
            u32::MAX,
            700.0,
            650.0,
            0.0,
            0.0,
            Lens::Pinhole
        )
        .is_ok()
    );
    assert_eq!(
        CameraModel::new(
            640,
            480,
            1,
            f64::MIN_POSITIVE,
            650.0,
            0.0,
            0.0,
            radial(Direction::Forward, Normalisation::Focal, 0.0, 0.0, 0.0)
        ),
        Err(CameraError::UnrepresentableDomain)
    );
}

#[test]
fn world_helper_uses_current_typed_pose_and_returns_optical_depth() {
    let camera = camera(Lens::Pinhole, 1);
    let rotation =
        Rotation::from_axis_angle([0.0, 1.0, 0.0], core::f64::consts::FRAC_PI_2).unwrap();
    let pose = Pose::<Sensor, World>::from_parts(SourceId::new(17), (), [2.0, 3.0, 4.0], rotation)
        .unwrap();
    let point = pose.transform_point([0.2, -0.4, 2.0]);
    let (pixel, z) = camera.project_world(&pose, point).unwrap();
    close(pixel, camera.project([0.2, -0.4, 2.0]).unwrap(), 1e-11);
    assert!((z - 2.0).abs() < 1e-14);
    let moved = Pose::<Sensor, World>::from_parts(SourceId::new(17), (), [2.2, 3.0, 4.0], rotation)
        .unwrap();
    assert_ne!(
        camera.project_world(&moved, point),
        camera.project_world(&pose, point)
    );
    assert!(
        camera
            .project_world(&pose, pose.transform_point([0.0, 0.0, -1.0]))
            .is_none()
    );
    assert!(camera.project_world(&pose, [f64::NAN, 0.0, 0.0]).is_none());
}

#[test]
fn world_helper_subtracts_large_common_offsets_before_rotation() {
    let camera = camera(Lens::Pinhole, 1);
    let pose = Pose::<Sensor, World>::from_parts(
        SourceId::new(1),
        (),
        [f64::MAX, f64::MAX, 0.0],
        Rotation::from_axis_angle([0.0, 0.0, 1.0], -core::f64::consts::FRAC_PI_4).unwrap(),
    )
    .unwrap();
    assert_eq!(
        camera.project_world(&pose, [f64::MAX, f64::MAX, 2.0]),
        Some(([319.5, 239.5], 2.0))
    );
}

#[test]
fn repeated_calls_are_bit_identical() {
    for lens in lenses() {
        let camera = camera(lens, 1);
        let uv = camera.project([0.23, -0.17, 1.2]).unwrap();
        let ray = camera.ray(uv).unwrap();
        for _ in 0..8 {
            assert_eq!(camera.project([0.23, -0.17, 1.2]), Some(uv));
            assert_eq!(camera.ray(uv), Some(ray));
        }
    }
}
