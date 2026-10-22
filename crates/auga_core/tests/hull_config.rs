#![cfg(feature = "config")]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "tests may panic on violated preconditions"
)]

use auga_core::config::hull::{HullSetConfig, SYNTHETIC_EXAMPLE_TOML, ShapeConfig};
use auga_core::config::{ConfigError, ConfigHash, ConfigSchema, from_toml_str, to_canonical_toml};
use auga_core::hull::{GeometryProvenance, HullError, Primitive};

/// A minimal, valid one-hull document the malformed cases are edits of.
const MINIMAL: &str = r#"
[[hulls]]
body = 3
label = "probe"

  [hulls.inflation]
  margin_m = 0.02
  hull_error_m = 0.05
  k_sigma = 3.0

  [[hulls.parts]]
  label = "body"
  provenance = "assumed"

    [hulls.parts.offset]
    x = 0.0
    y = 0.0
    z = 0.1
    roll_rad = 0.0
    pitch_rad = 0.0
    yaw_rad = 0.0

    [hulls.parts.geometry]
    shape = "cylinder"
    radius = 0.1
    half_height = 0.2
"#;

fn parse(toml: &str) -> Result<HullSetConfig, ConfigError> {
    from_toml_str::<HullSetConfig>(toml)
}

// --- Configuration is schema-validated -------------------------------------

#[test]
fn the_minimal_document_parses_validates_and_builds() {
    let config = parse(MINIMAL).expect("minimal document is valid");
    let hulls = config.build().expect("minimal document builds");
    assert_eq!(hulls.len(), 1);
    assert_eq!(hulls[0].body().get(), 3);
    assert_eq!(hulls[0].parts().len(), 1);
    assert_eq!(
        hulls[0].parts()[0].provenance(),
        GeometryProvenance::Assumed
    );
    assert!(matches!(
        hulls[0].parts()[0].primitive(),
        Primitive::Cylinder(_)
    ));
}

#[test]
fn repeated_body_ids_build_in_declaration_order() {
    let second = MINIMAL.replace("label = \"probe\"", "label = \"second\"");
    let document = format!("{MINIMAL}\n{second}");

    let hulls = parse(&document).unwrap().build().unwrap();
    assert_eq!(hulls.len(), 2);
    assert_eq!(hulls[0].body().get(), 3);
    assert_eq!(hulls[1].body().get(), 3);
    assert_eq!(
        hulls.iter().map(|hull| hull.label()).collect::<Vec<_>>(),
        vec!["probe", "second"]
    );
}

/// Every rejection below names the exact field path — nothing is defaulted,
/// nothing is clamped, and the message points at the offending value.
#[test]
fn malformed_hull_configs_are_rejected_with_their_path() {
    // A negative radius.
    let err = parse(&MINIMAL.replace("radius = 0.1", "radius = -0.1")).unwrap_err();
    match &err {
        ConfigError::OutOfRange {
            path, constraint, ..
        } => {
            assert_eq!(path, "hulls[0].parts[0].geometry.cylinder.radius");
            assert_eq!(constraint, "min 0.0");
        }
        other => panic!("expected OutOfRange, got {other:?}"),
    }

    // A NaN dimension: `NaN >= min` is false, so it fails rather than passing
    // every comparison.
    let err = parse(&MINIMAL.replace("radius = 0.1", "radius = nan")).unwrap_err();
    assert!(
        matches!(&err, ConfigError::OutOfRange { path, .. } if path == "hulls[0].parts[0].geometry.cylinder.radius"),
        "{err}"
    );

    // A coverage factor that would drop the reported pose error out of the
    // hull.
    let err = parse(&MINIMAL.replace("k_sigma = 3.0", "k_sigma = 0.0")).unwrap_err();
    assert!(
        matches!(&err, ConfigError::OutOfRange { path, constraint, .. }
            if path == "hulls[0].inflation.k_sigma" && constraint == "min 1.0"),
        "{err}"
    );

    // An offset far outside any tracking volume.
    let err = parse(&MINIMAL.replace("z = 0.1", "z = 250.0")).unwrap_err();
    assert!(
        matches!(&err, ConfigError::OutOfRange { path, .. } if path == "hulls[0].parts[0].offset.z"),
        "{err}"
    );

    // An unknown primitive: not a default shape.
    let err = parse(&MINIMAL.replace(r#"shape = "cylinder""#, r#"shape = "torus""#)).unwrap_err();
    assert!(matches!(&err, ConfigError::Parse(_)), "{err}");

    // A cylinder missing its half-height: not zero, not defaulted.
    let err = parse(&MINIMAL.replace("half_height = 0.2", "")).unwrap_err();
    assert!(matches!(&err, ConfigError::Parse(_)), "{err}");

    // A hull with no parts at all.
    let empty = r#"
[[hulls]]
body = 3
label = "probe"
parts = []

  [hulls.inflation]
  margin_m = 0.02
  hull_error_m = 0.05
  k_sigma = 3.0
"#;
    let err = parse(empty).unwrap_err();
    assert!(
        matches!(&err, ConfigError::OutOfRange { path, constraint, .. }
            if path == "hulls[0].parts" && constraint == "min 1 part"),
        "{err}"
    );

    // An unknown provenance token: rejected at build, never guessed.
    let config = parse(&MINIMAL.replace(r#"provenance = "assumed""#, r#"provenance = "vibes""#))
        .expect("the token is a free-form string to the schema");
    match config.build() {
        Err(HullError::UnknownProvenance { value }) => assert_eq!(value, "vibes"),
        other => panic!("expected UnknownProvenance, got {other:?}"),
    }
}

/// The validation is not vacuous at depth: a value edited *after* parsing —
/// so no parser can be credited with catching it — is still refused, and by
/// `build` as well as by `validate`.
#[test]
fn validation_is_not_vacuous_after_the_parse() {
    let mut config = parse(MINIMAL).unwrap();
    assert!(config.validate().is_ok());

    config.hulls.0[0].inflation.hull_error_m = -1.0;
    let err = config.validate().unwrap_err();
    assert!(
        matches!(&err, ConfigError::OutOfRange { path, .. } if path == "hulls[0].inflation.hull_error_m"),
        "{err}"
    );
    assert!(matches!(config.build(), Err(HullError::Config(_))));

    // And a shape edited to an impossible dimension, three levels deep.
    let mut config = parse(MINIMAL).unwrap();
    if let ShapeConfig::Cylinder(c) = &mut config.hulls.0[0].parts.0[0].geometry {
        c.half_height = f64::NEG_INFINITY;
    } else {
        panic!("the minimal document declares a cylinder");
    }
    let err = config.validate().unwrap_err();
    assert!(
        matches!(&err, ConfigError::OutOfRange { path, .. }
            if path == "hulls[0].parts[0].geometry.cylinder.half_height"),
        "{err}"
    );
}

#[test]
fn the_schema_listing_documents_every_parameter() {
    let listing = HullSetConfig::schema().to_string();
    for expected in [
        "hulls.[i].body",
        "hulls.[i].inflation.k_sigma",
        "hulls.[i].parts.[i].provenance",
        "hulls.[i].parts.[i].offset.roll_rad",
        "hulls.[i].parts.[i].geometry.cylinder",
        "hulls.[i].parts.[i].geometry.capsule",
        "hulls.[i].parts.[i].geometry.sphere",
        "hulls.[i].parts.[i].geometry.box",
        "min 1.0",
    ] {
        assert!(
            listing.contains(expected),
            "missing `{expected}`:\n{listing}"
        );
    }
}

/// **A declared part rotation is real, and it is ZYX.**
///
/// The schema exposes `roll_rad`/`pitch_rad`/`yaw_rad` precisely so a part can
/// be rotated inside its body — but every offset in `SYNTHETIC_EXAMPLE_TOML`
/// (and in the fixtures above) is zero, which leaves the whole path from the
/// three declared angles to a `Rotation` unexercised. It is exercised here
/// against arithmetic: the documented order is `Rz(yaw)·Ry(pitch)·Rx(roll)`,
/// roll applied first.
#[test]
fn a_declared_euler_offset_builds_the_zyx_rotation_it_documents() {
    use auga_core::Rotation;

    // Roll alone, +90° about the part's X: local +Z goes to body −Y.
    let rolled = MINIMAL.replace("roll_rad = 0.0", "roll_rad = 1.5707963267948966");
    let hulls = parse(&rolled).unwrap().build().unwrap();
    let axis = hulls[0].parts()[0]
        .offset_rotation()
        .rotate_vector([0.0, 0.0, 1.0]);
    assert!(
        (axis[0]).abs() < 1e-12 && (axis[1] + 1.0).abs() < 1e-12 && (axis[2]).abs() < 1e-12,
        "roll +90 deg must send local +Z to body -Y, got {axis:?}"
    );

    // All three angles at once, against the explicit product.
    let (roll, pitch, yaw) = (0.37, -0.81, 2.10);
    let document = MINIMAL
        .replace("roll_rad = 0.0", &format!("roll_rad = {roll}"))
        .replace("pitch_rad = 0.0", &format!("pitch_rad = {pitch}"))
        .replace("yaw_rad = 0.0", &format!("yaw_rad = {yaw}"));
    let hulls = parse(&document).unwrap().build().unwrap();
    let built = hulls[0].parts()[0].offset_rotation();
    let expected = Rotation::from_axis_angle([1.0, 0.0, 0.0], roll)
        .unwrap()
        .then(&Rotation::from_axis_angle([0.0, 1.0, 0.0], pitch).unwrap())
        .then(&Rotation::from_axis_angle([0.0, 0.0, 1.0], yaw).unwrap());
    for v in [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.3, -0.5, 0.81],
    ] {
        let a = built.rotate_vector(v);
        let b = expected.rotate_vector(v);
        assert!(
            (a[0] - b[0]).abs() < 1e-12
                && (a[1] - b[1]).abs() < 1e-12
                && (a[2] - b[2]).abs() < 1e-12,
            "declared ZYX offset rotates {v:?} to {a:?}, arithmetic says {b:?}"
        );
    }

    // The provisional document deliberately declares no rotated part — every
    // offset in it is axis-aligned.

    let provisional = HullSetConfig::synthetic_example().unwrap().build().unwrap();
    for hull in &provisional {
        for part in hull.parts() {
            assert!(
                part.offset_rotation().angle().abs() < 1e-15,
                "{}/{} declares a rotated offset",
                hull.label(),
                part.label()
            );
        }
    }
}

// --- Canonical form, hash, determinism --------------------------------------

#[test]
fn canonical_toml_round_trips() {
    let config = HullSetConfig::synthetic_example().unwrap();
    let canonical = to_canonical_toml(&config).unwrap();
    let back: HullSetConfig = from_toml_str(&canonical).unwrap();
    assert_eq!(back, config);
    // The canonical form is a fixed point.
    assert_eq!(to_canonical_toml(&back).unwrap(), canonical);
}

/// The pinned config hash: the replay key of the provisional hull document.
///
/// It depends on the config **values** only — never on map ordering, a
/// pointer or a clock — so it is identical across processes and machines.
/// Changing any dimension in `SYNTHETIC_EXAMPLE_TOML` changes it, which is the
/// point: a hull geometry cannot be swapped without the identity moving.
#[test]
fn synthetic_example_hash_is_deterministic_and_geometry_sensitive() {
    let config = HullSetConfig::synthetic_example().unwrap();
    let hash = ConfigHash::of(&config).unwrap();
    assert_eq!(
        hash,
        ConfigHash::of(&HullSetConfig::synthetic_example().unwrap()).unwrap()
    );
    let changed = SYNTHETIC_EXAMPLE_TOML.replace("half_x = 0.10", "half_x = 0.11");
    let changed = from_toml_str::<HullSetConfig>(&changed).unwrap();
    assert_ne!(hash, ConfigHash::of(&changed).unwrap());
    let stripped: String = SYNTHETIC_EXAMPLE_TOML
        .lines()
        .filter(|line| !line.trim_start().starts_with('#'))
        .collect::<Vec<_>>()
        .join("\n");
    let without_comments = from_toml_str::<HullSetConfig>(&stripped).unwrap();
    assert_eq!(ConfigHash::of(&without_comments).unwrap(), hash);
}

#[test]
fn synthetic_example_is_assumed_and_builds_in_declaration_order() {
    let hulls = HullSetConfig::synthetic_example().unwrap().build().unwrap();
    assert_eq!(hulls.len(), 1);
    let hull = &hulls[0];
    assert_eq!(hull.label(), "synthetic_example");
    assert_eq!(hull.body().get(), 7);
    assert_eq!(hull.parts().len(), 1);
    assert_eq!(hull.parts()[0].label(), "synthetic_box");
    assert!(hull.has_provisional_geometry());
    assert_eq!(hull.parts()[0].provenance(), GeometryProvenance::Assumed);
    assert!(!hull.parts()[0].provenance().is_measured());
    assert!(hull.parts()[0].provenance().is_provisional());
    assert!(matches!(hull.parts()[0].primitive(), Primitive::Box(_)));
    assert!(hull.parts()[0].reach().is_finite());
    assert!(hull.parts()[0].reach() > 0.0);
    assert!(hull.inflation().margin_m().is_finite());
}

#[test]
fn synthetic_example_geometry_matches_its_document() {
    let config = HullSetConfig::synthetic_example().unwrap();
    let hulls = config.build().unwrap();
    let part = &hulls[0].parts()[0];
    let Primitive::Box(shape) = part.primitive() else {
        panic!("synthetic example declares a box");
    };
    assert_eq!(shape.half_extents(), [0.10, 0.10, 0.10]);
    assert_eq!(part.offset_translation(), [0.0, 0.0, 0.0]);
    assert_eq!(part.provenance(), GeometryProvenance::Assumed);
    assert!(hulls[0].inflation().margin_m().is_finite());
    assert!(hulls[0].inflation().hull_error_m().is_finite());
    assert!(hulls[0].inflation().k_sigma().is_finite());
}

#[test]
fn synthetic_example_places_through_the_config_path() {
    use auga_core::{Body, Pose, PoseSample, PositiveFinite, World};

    // Separate synthetic composite input keeps config-path union coverage
    // without turning the simple public example into a device model.
    const COMPOSITE: &str = r#"
[[hulls]]
body = 7
label = "synthetic_pair"

  [hulls.inflation]
  margin_m = 0.01
  hull_error_m = 0.01
  k_sigma = 2.0

  [[hulls.parts]]
  label = "left_box"
  provenance = "assumed"

    [hulls.parts.offset]
    x = -0.25
    y = 0.0
    z = 0.0
    roll_rad = 0.0
    pitch_rad = 0.0
    yaw_rad = 0.0

    [hulls.parts.geometry]
    shape = "box"
    half_x = 0.10
    half_y = 0.10
    half_z = 0.10

  [[hulls.parts]]
  label = "right_box"
  provenance = "assumed"

    [hulls.parts.offset]
    x = 0.25
    y = 0.0
    z = 0.0
    roll_rad = 0.0
    pitch_rad = 0.0
    yaw_rad = 0.0

    [hulls.parts.geometry]
    shape = "box"
    half_x = 0.10
    half_y = 0.10
    half_z = 0.10
"#;
    let hulls = from_toml_str::<HullSetConfig>(COMPOSITE)
        .unwrap()
        .build()
        .unwrap();
    let hull = &hulls[0];
    let placed = hull
        .place_with(&PoseSample {
            pose: Pose::<Body, World>::identity(hull.body(), ()),
            sigma_t: PositiveFinite::new(1.0e-12).unwrap(),
            sigma_r: PositiveFinite::new(1.0e-12).unwrap(),
            interpolated: true,
        })
        .unwrap();
    assert_eq!(placed.parts().len(), 2);
    assert_eq!(placed.parts()[0].label(), "left_box");
    assert_eq!(placed.parts()[1].label(), "right_box");
    assert!(placed.contains([-0.25, 0.0, 0.0]));
    assert!(placed.contains([0.25, 0.0, 0.0]));
    assert!(!placed.contains([100.0, 100.0, 100.0]));
    assert!(placed.parts()[0].contains([-0.25, 0.0, 0.0]));
    assert!(placed.parts()[1].contains([0.25, 0.0, 0.0]));
    let (minimum, maximum) = placed.bounds_f64();
    let (part_minimum, part_maximum) = placed.parts()[0].bounds_f64();
    for axis in 0..3 {
        assert!(minimum[axis] <= part_minimum[axis]);
        assert!(maximum[axis] >= part_maximum[axis]);
    }
}

#[test]
fn declaration_order_and_the_largest_inflation_survive_the_config_path() {
    use auga_core::hull::PlacedPart;
    use auga_core::{Body, Pose, PoseSample, PositiveFinite, Rotation, World};

    // Declared `["mast", "chassis", "wheel"]`: not alphabetical
    // (`chassis` < `mast` < `wheel`), not its reverse, and the longest reach —
    // the chassis' `0.15 + √0.14` — is at index 1, neither first nor last.
    const UNSORTED: &str = r#"
[[hulls]]
body = 9
label = "unsorted"

  [hulls.inflation]
  margin_m = 0.02
  hull_error_m = 0.05
  k_sigma = 3.0

  [[hulls.parts]]
  label = "mast"
  provenance = "assumed"

    [hulls.parts.offset]
    x = 0.0
    y = 0.0
    z = 0.25
    roll_rad = 0.0
    pitch_rad = 0.0
    yaw_rad = 0.0

    [hulls.parts.geometry]
    shape = "capsule"
    radius = 0.03
    half_height = 0.10

  [[hulls.parts]]
  label = "chassis"
  provenance = "assumed"

    [hulls.parts.offset]
    x = 0.0
    y = 0.0
    z = 0.15
    roll_rad = 0.0
    pitch_rad = 0.0
    yaw_rad = 0.0

    [hulls.parts.geometry]
    shape = "box"
    half_x = 0.30
    half_y = 0.20
    half_z = 0.10

  [[hulls.parts]]
  label = "wheel"
  provenance = "published-spec"

    [hulls.parts.offset]
    x = 0.25
    y = 0.0
    z = 0.0
    roll_rad = 0.0
    pitch_rad = 0.0
    yaw_rad = 0.0

    [hulls.parts.geometry]
    shape = "cylinder"
    radius = 0.08
    half_height = 0.05
"#;
    const DECLARED: [&str; 3] = ["mast", "chassis", "wheel"];

    let hulls = parse(UNSORTED).expect("valid").build().expect("builds");
    let hull = &hulls[0];

    // Non-vacuity: the declared order must be neither the sorted order nor its
    // reverse, and the longest reach must be neither first nor last, or
    // everything below passes while testing nothing.
    let mut sorted = DECLARED;
    sorted.sort_unstable();
    assert_ne!(sorted, DECLARED, "the declared order must not be sorted");
    let mut reverse_sorted = sorted;
    reverse_sorted.reverse();
    assert_ne!(reverse_sorted, DECLARED, "…nor reverse-sorted");
    let reaches: Vec<f64> = hull.parts().iter().map(|p| p.reach()).collect();
    let largest = (0..reaches.len())
        .max_by(|i, j| reaches[*i].total_cmp(&reaches[*j]))
        .expect("three parts");
    assert_eq!(
        largest, 1,
        "the longest reach must be neither first nor last: {reaches:?}"
    );

    let placed = hull
        .place_with(&PoseSample {
            pose: Pose::<Body, World>::from_parts(hull.body(), (), [0.0; 3], Rotation::identity())
                .expect("finite pose"),
            sigma_t: PositiveFinite::new(2.0e-3).unwrap(),
            sigma_r: PositiveFinite::new(2.2e-2).unwrap(),
            interpolated: true,
        })
        .unwrap();

    assert_eq!(
        placed
            .parts()
            .iter()
            .map(PlacedPart::label)
            .collect::<Vec<_>>(),
        DECLARED.to_vec(),
        "the config path re-ordered the declared parts"
    );
    let inflations: Vec<f64> = placed.parts().iter().map(PlacedPart::inflation).collect();
    println!("unsorted document: reaches {reaches:?} -> inflations {inflations:?}");
    assert_eq!(placed.max_inflation(), inflations[largest]);
    assert!(
        placed.max_inflation() > inflations[0],
        "answering for the first part is not answering for the largest"
    );
    assert!(
        placed.max_inflation() > inflations[2],
        "answering for the last part is not answering for the largest"
    );
}

#[test]
fn measured_geometry_replaces_assumed_geometry_by_config_alone() {
    let measured = SYNTHETIC_EXAMPLE_TOML
        .replace("half_x = 0.10", "half_x = 0.11")
        .replace(r#"provenance = "assumed""#, r#"provenance = "measured""#);
    let hulls = from_toml_str::<HullSetConfig>(&measured)
        .unwrap()
        .build()
        .unwrap();
    let hull = &hulls[0];
    assert_eq!(hull.label(), "synthetic_example");
    assert!(!hull.has_provisional_geometry());
    assert!(hull.parts()[0].provenance().is_measured());
    let Primitive::Box(shape) = hull.parts()[0].primitive() else {
        panic!("synthetic example remains a box");
    };
    assert_eq!(shape.half_extents()[0], 0.11);
}
