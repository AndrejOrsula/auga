//! FNV-1a 64-bit, the workspace's dependency-free determinism pin hasher.
//!
//! Shared by [`clock::ClockRegistry::digest`](crate::clock::ClockRegistry::digest) and
//! [`mocap::health::MocapHealthRegistry::digest`](crate::mocap::health::MocapHealthRegistry::digest). It matches the pin hasher `auga_bench`'s harness already uses, so a
//! pinned digest in one module means the same thing as a pinned digest in
//! another.
//!
//! It is **not** a checksum and never appears in a byte image: the session
//! container hashes with BLAKE3 (see [`session`](crate::session)). This one
//! exists only to collapse a report table into a single number a test can pin.

/// FNV-1a 64-bit state.
///
/// Every `write_*` method is a pure function of the bytes fed so far — no
/// clock, no RNG, no iteration order of its own.
pub(crate) struct Fnv(u64);

impl Fnv {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    pub(crate) const fn new() -> Self {
        Self(Self::OFFSET)
    }

    pub(crate) const fn write_u8(&mut self, b: u8) {
        self.0 ^= b as u64;
        self.0 = self.0.wrapping_mul(Self::PRIME);
    }

    pub(crate) fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u8(b);
        }
    }

    pub(crate) fn write_bool(&mut self, v: bool) {
        self.write_u8(u8::from(v));
    }

    pub(crate) fn write_u32(&mut self, v: u32) {
        self.write_bytes(&v.to_le_bytes());
    }

    pub(crate) fn write_u64(&mut self, v: u64) {
        self.write_bytes(&v.to_le_bytes());
    }

    pub(crate) fn write_i64(&mut self, v: i64) {
        self.write_bytes(&v.to_le_bytes());
    }

    /// Feeds a `usize` as a `u64`. `usize` is never fed directly: a 32-bit and
    /// a 64-bit host must produce the same digest.
    pub(crate) fn write_usize(&mut self, v: usize) {
        self.write_u64(v as u64);
    }

    pub(crate) fn write_f64(&mut self, v: f64) {
        let v = if v == 0.0 { 0.0 } else { v }; // canonicalise −0.0
        self.write_bytes(&v.to_bits().to_le_bytes());
    }

    pub(crate) const fn finish(&self) -> u64 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The published FNV-1a 64 test vector: `"a"` hashes to
    /// `0xaf63dc4c8601ec8c`. Pins the constants, so a typo in `OFFSET` or
    /// `PRIME` cannot silently move every digest in the crate at once.
    #[test]
    fn matches_the_published_fnv1a_vector() {
        let mut h = Fnv::new();
        h.write_bytes(b"a");
        assert_eq!(h.finish(), 0xaf63_dc4c_8601_ec8c);
    }

    #[test]
    fn negative_zero_hashes_as_positive_zero() {
        let mut a = Fnv::new();
        a.write_f64(-0.0);
        let mut b = Fnv::new();
        b.write_f64(0.0);
        assert_eq!(a.finish(), b.finish());
    }

    #[test]
    fn usize_is_fed_as_a_fixed_width_u64() {
        let mut a = Fnv::new();
        a.write_usize(7);
        let mut b = Fnv::new();
        b.write_u64(7);
        assert_eq!(a.finish(), b.finish());
    }
}
