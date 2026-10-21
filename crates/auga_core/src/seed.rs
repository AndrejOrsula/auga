//! Deterministic seed derivation from a 32-byte BLAKE3 hash and stream name.
//! Each input is folded with FNV-1a, then combined with the SplitMix64
//! finalizer. Identical inputs always produce the same seed.
//!
//! ```
//! use auga_core::seed::seed_for;
//!
//! let hash = [7_u8; 32];
//! // Same inputs, same seed — always, everywhere.
//! assert_eq!(seed_for(&hash, "integrator"), seed_for(&hash, "integrator"));
//! // These example stream names derive different seeds for this hash.
//! assert_ne!(seed_for(&hash, "integrator"), seed_for(&hash, "dynamics"));
//! ```
//!
//! # Stability
//!
//! The exact output of [`seed_for`] is stable: changing the algorithm changes
//! the random draws produced by recorded runs.
//!
//! [`ConfigHash`]: crate::config::ConfigHash
//! [`MapStateHash`]: crate::map::MapStateHash

/// The odd 64-bit fractional part of the golden ratio, `2^64 / φ`.
///
/// Additive constant so that "all-zero" inputs still produce
/// well-distributed output.
const GOLDEN_GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;

/// The `SplitMix64` finalizer (Steele, Lea & Flood 2014).
///
/// A bijection on `u64` with good avalanche behaviour: flipping one input
/// bit flips roughly half the output bits.
const fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// The 64-bit FNV-1a offset basis (Fowler–Noll–Vo, 1991).
const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;

/// The 64-bit FNV-1a prime.
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// FNV-1a over raw bytes.
///
/// Chosen for being tiny and dependency-free, with a precisely specified
/// result on every platform and compiler. It is not a cryptographic hash.
const fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = FNV_OFFSET_BASIS;
    let mut i = 0;
    while i < bytes.len() {
        hash ^= bytes[i] as u64;
        hash = hash.wrapping_mul(FNV_PRIME);
        i += 1;
    }
    hash
}

/// Derives the seed of one named random stream of one run.
///
/// The algorithm absorbs both inputs through the `SplitMix64` finalizer in
/// a fixed order. Each byte string is folded by FNV-1a first:
///
/// ```text
/// h = mix(fnv1a(hash) ^ GOLDEN_GAMMA)
/// seed = mix(h ^ (fnv1a(stream) + GOLDEN_GAMMA))
/// ```
///
/// (the addition wraps). A stream's seed depends on the hash and the stream
/// name and on nothing else — not on the order streams are derived in, nor
/// on which other streams exist — so adding a consumer never silently
/// reseeds another.
/// The result is 64 bits, so distinct names are not guaranteed collision-free
/// seeds; callers must not treat a different name as proof of a different
/// output value.
///
/// `hash` is normally
/// [`ConfigHash::as_bytes`](crate::config::ConfigHash::as_bytes); [`MapStateHash::as_bytes`](crate::map::MapStateHash::as_bytes)
/// composes identically. `stream` hashes over its UTF-8 bytes.
///
/// # Stability
///
/// The output values are frozen and golden-tested by value; see the
/// [module documentation](self).
#[must_use]
pub const fn seed_for(hash: &[u8; 32], stream: &str) -> u64 {
    let h = mix(fnv1a(hash) ^ GOLDEN_GAMMA);
    mix(h ^ fnv1a(stream.as_bytes()).wrapping_add(GOLDEN_GAMMA))
}

#[cfg(test)]
mod tests {
    use super::seed_for;

    /// GOLDEN VALUES — DO NOT EDIT TO MAKE A CHANGED IMPLEMENTATION PASS.
    ///
    /// These bits are a public stability commitment. If a change makes
    /// this fail, it is a breaking change: every replay would draw
    /// different randomness. Update these constants only when intentionally
    /// changing the seed algorithm.
    #[test]
    fn seed_for_golden_values() {
        let zero = [0_u8; 32];
        let mut counting = [0_u8; 32];
        for (i, b) in counting.iter_mut().enumerate() {
            *b = i as u8;
        }
        let mut tail = zero;
        tail[31] = 1;
        // (hash, stream, expected)
        let cases: &[(&[u8; 32], &str, u64)] = &[
            (&zero, "", 0x6a6e_98cd_8cf7_052f),
            (&zero, "integrator", 0xd4d0_5e8b_d10c_0961),
            (&zero, "dynamics", 0x437b_0165_d3b4_b763),
            (&counting, "integrator", 0x55a8_f809_0570_b1d9),
            (&tail, "integrator", 0x1bf0_2fdf_3e4d_63f5),
            (&counting, "λ", 0x56f4_e8ca_fdb0_c671),
        ];
        for &(hash, stream, expected) in cases {
            assert_eq!(
                seed_for(hash, stream),
                expected,
                "seed_for(…, {stream:?}) drifted"
            );
        }
    }

    /// Pure in both arguments, separating in both — and every hash byte
    /// matters (a hash differing only in its last byte reseeds).
    #[test]
    fn deterministic_and_separating() {
        let a = [1_u8; 32];
        let b = [2_u8; 32];
        assert_eq!(seed_for(&a, "s"), seed_for(&a, "s"));
        assert_ne!(seed_for(&a, "s"), seed_for(&b, "s"));
        assert_ne!(seed_for(&a, "s"), seed_for(&a, "t"));
        let mut c = a;
        c[31] ^= 1;
        assert_ne!(
            seed_for(&a, "s"),
            seed_for(&c, "s"),
            "tail bytes must count"
        );
    }

    /// A named stream seed depends on (hash, name) only — not on derivation order or on which
    /// other streams exist.
    #[test]
    fn streams_are_order_and_context_free() {
        let hash = [9_u8; 32];
        let names = ["integrator", "dynamics", "view", "bench"];
        let forward: Vec<u64> = names.iter().map(|n| seed_for(&hash, n)).collect();
        let backward: Vec<u64> = names
            .iter()
            .rev()
            .map(|n| seed_for(&hash, n))
            .rev()
            .collect();
        assert_eq!(forward, backward, "derivation order must not matter");
        assert_eq!(seed_for(&hash, "view"), forward[2]);
    }

    #[test]
    fn distinct_streams_give_distinct_seeds() {
        let mut seen = std::collections::HashSet::new();
        for base in 0..4_u8 {
            let hash = [base; 32];
            for index in 0..256_u32 {
                assert!(
                    seen.insert(seed_for(&hash, &format!("stream_{index}"))),
                    "collision at ({base}, stream_{index})"
                );
            }
        }
        // Names that differ in one byte, prefixes of one another, UTF-8.
        let distinct: std::collections::HashSet<u64> = ["a", "b", "ab", "ba", "aa", "", " ", "λ"]
            .into_iter()
            .map(|name| seed_for(&[7; 32], name))
            .collect();
        assert_eq!(distinct.len(), 8);
    }
}
