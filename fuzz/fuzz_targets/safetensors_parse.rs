#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let _ = vc_bridge::SafeTensors::from_bytes(data);
});
