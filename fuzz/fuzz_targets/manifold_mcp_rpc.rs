#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(text) = std::str::from_utf8(data) {
        let srv = vc_manifold::McpServer::new(vc_manifold::ManifoldConfig::default());
        for line in text.lines().take(8) {
            let _ = srv.handle_line(line);
        }
    }
});
