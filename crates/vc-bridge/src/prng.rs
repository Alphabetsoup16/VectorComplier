//! Shared deterministic PRNG (`SplitMix64`) used across pure-Rust latent flow, SMC, and CEM search.

#![forbid(unsafe_code)]

/// Deterministic 64-bit `SplitMix64` PRNG.
#[derive(Clone, Copy, Debug)]
pub struct SplitMix64(pub u64);

impl SplitMix64 {
    /// Initialize from a seed mixed with a fixed Weyl constant.
    #[must_use]
    pub const fn from_seed(seed: u64, salt: u64) -> Self {
        Self(seed ^ salt)
    }

    /// Advance state and return the next uniformly distributed `u64`.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform `f32` in `[0.0, 1.0)`.
    pub fn next_unit_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    /// Standard normal pair `N(0, 1)^2` via Box-Muller transform.
    pub fn next_norm_pair(&mut self) -> (f32, f32) {
        let u1 = (((self.next_u64() >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)).max(1e-12);
        let u2 = ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        ((r * theta.cos()) as f32, (r * theta.sin()) as f32)
    }
}
