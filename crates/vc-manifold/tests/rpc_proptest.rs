//! Property-based tests verifying `McpServer::handle_line` never panics on malformed inputs.

use proptest::prelude::*;
use serde_json::{json, Value};
use vc_manifold::ops::common::{decode_hex_bytes, encode_hex_bytes};
use vc_manifold::{ManifoldConfig, McpServer};

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    #[test]
    fn memory_hex_roundtrips(bytes in prop::collection::vec(any::<u8>(), 1..128)) {
        let compact = encode_hex_bytes(&bytes);
        let spaced = bytes.iter().map(|b| format!("{b:02X}")).collect::<Vec<_>>().join(" ");
        for raw in [compact, format!("0x{spaced}")] {
            prop_assert_eq!(decode_hex_bytes(&raw).ok(), Some(bytes.clone()));
            prop_assert!(decode_hex_bytes(&(raw + "f")).is_err());
        }
    }

    #[test]
    fn arbitrary_lines_never_panic_mcp_server(line in ".*") {
        let srv = McpServer::new(ManifoldConfig::default());
        if let Some(resp_str) = srv.handle_line(&line) {
            let parsed: Value = serde_json::from_str(&resp_str)
                .unwrap_or_else(|e| panic!("MCP reply was not valid JSON ({e}): {resp_str}"));
            prop_assert_eq!(&parsed["jsonrpc"], "2.0");
        }
    }

    #[test]
    fn unknown_methods_return_jsonrpc_method_not_found(
        id in 1i64..10_000,
        method in "[a-z_/]{1,24}".prop_filter("not built-in method", |m| !matches!(
            m.as_str(),
            "initialize" | "ping" | "tools/list" | "tools/call" | "resources/list" | "resources/read" | "prompts/list" | "prompts/get"
        ))
    ) {
        let srv = McpServer::new(ManifoldConfig::default());
        let req = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": {}
        })
        .to_string();
        let resp_str = srv.handle_line(&req).expect("response expected for id");
        let parsed: Value = serde_json::from_str(&resp_str).expect("valid json");
        prop_assert_eq!(parsed["id"].as_i64(), Some(id));
        prop_assert_eq!(parsed["error"]["code"].as_i64(), Some(-32601));
    }
}

#[test]
fn empty_memory_is_distinct_from_missing_hex_digits() {
    assert_eq!(decode_hex_bytes("").ok(), Some(Vec::new()));
    for bad in ["0x", "  ", "0x0xab", "xy", "0x1"] {
        assert!(decode_hex_bytes(bad).is_err(), "{bad:?}");
    }
}
