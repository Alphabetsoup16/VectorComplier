//! Property-based fuzz safety tests for untrusted `.safetensors` binary headers.

use proptest::prelude::*;
use vc_bridge::SafeTensors;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn arbitrary_bytes_never_panic_safetensors_parser(bytes in prop::collection::vec(any::<u8>(), 0..2048)) {
        // Untrusted payloads must fail closed via Result rather than panicking or OOMing.
        let _ = SafeTensors::from_bytes(&bytes);
    }

    #[test]
    fn mutated_header_length_never_panics(header_len in any::<u64>(), tail in prop::collection::vec(any::<u8>(), 0..256)) {
        let mut buf = Vec::with_capacity(8 + tail.len());
        buf.extend_from_slice(&header_len.to_le_bytes());
        buf.extend_from_slice(&tail);
        let res = SafeTensors::from_bytes(&buf);
        if header_len == 0 || header_len > 16 * 1024 * 1024 {
            prop_assert!(res.is_err());
        }
    }
}
