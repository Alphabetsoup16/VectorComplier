"""3-column interactive Gradio Space demo for VectorCompiler."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import gradio as gr

EXAMPLES: dict[str, dict[str, object]] = {
    "Multiply + Add (317 * 241 + 19)": {
        "prompt": "Compute i32 317 * 241 + 19.",
        "baseline": "317 * 241 = 76357, then 7… ❌ (wrong mental math)",
        "vc_answer": "76416 ✅",
        "wasm_ms": 1.304,
        "code_tokens": 0,
        "route": "compute → Wasmtime",
        "wasm_hex": "0061736d0100000001080160037f7f7f017f030201000707010372756e00000a0d010b00200020016c20026a0f0b",
        "rust": "pub fn run(a: i32, b: i32, c: i32) -> i32 {\n    a.wrapping_mul(b).wrapping_add(c)\n}",
        "cmd": "wasmtime --invoke run kernel.wasm 317 241 19",
        "z3": "equivalent=True (QF_BV, Z3 verified)",
    },
    "Hex XOR (65280 ^ 3855)": {
        "prompt": "Compute XOR of 65280 and 3855 in hex.",
        "baseline": "0x______. ❌ (gives up)",
        "vc_answer": "0xf00f ✅",
        "wasm_ms": 0.711,
        "code_tokens": 0,
        "route": "compute → Wasmtime",
        "wasm_hex": "0061736d0100000001070160027f7f017f030201000707010372756e00000a0a01080020002001730f0b",
        "rust": "pub fn run(a: i32, b: i32) -> i32 {\n    a ^ b\n}",
        "cmd": "wasmtime --invoke run kernel.wasm 65280 3855",
        "z3": "equivalent=True (QF_BV, Z3 verified)",
    },
    "JSON Payload (137 * 29, even?)": {
        "prompt": "Return JSON object for 137 * 29 with even flag.",
        "baseline": "137 * 29 = 4, 000 - 13… ❌ (wrong)",
        "vc_answer": '{"value":3973,"even":false} ✅',
        "wasm_ms": 0.712,
        "code_tokens": 0,
        "route": "compute → Wasmtime",
        "wasm_hex": "0061736d0100000001070160027f7f017f030201000707010372756e00000a0a010800200020016c0f0b",
        "rust": "pub fn run(a: i32, b: i32) -> i32 {\n    a.wrapping_mul(b)\n}",
        "cmd": "wasmtime --invoke run kernel.wasm 137 29",
        "z3": "equivalent=True (QF_BV, Z3 verified)",
    },
    "Normal Chat (Bypass Check)": {
        "prompt": "Why does freshly cut basil turn dark quickly?",
        "baseline": "Normal fluent explanation of polyphenol oxidase.",
        "vc_answer": "Exact same output (0.0 logit diff — router bypassed Wasmtime completely).",
        "wasm_ms": 0.0,
        "code_tokens": 0,
        "route": "chat_prose → bypass (0.09 ms router)",
        "wasm_hex": "",
        "rust": "// No WebAssembly invoked on normal chat prompts.",
        "cmd": "# Bypassed — 0.0 logit difference vs. unmodified Qwen3-14B",
        "z3": "bypass=exact_zero_diff",
    },
}


def run_demo(choice: str) -> tuple[str, str, str, str, str | None]:
    ex = EXAMPLES[choice]
    wasm_hex = str(ex["wasm_hex"])
    wasm_path: str | None = None
    inspector = {
        "route": ex["route"],
        "wasm_latency_ms": ex["wasm_ms"],
        "code_tokens_emitted": ex["code_tokens"],
        "verification": ex["z3"],
        "wasmtime_cli": ex["cmd"],
    }
    if wasm_hex:
        raw = bytes.fromhex(wasm_hex)
        inspector["wasm_bytes"] = len(raw)
        inspector["sha256"] = hashlib.sha256(raw).hexdigest()
        dest = Path(tempfile.gettempdir()) / "vc_space_kernel.wasm"
        dest.write_bytes(raw)
        wasm_path = str(dest)
    return (
        str(ex["baseline"]),
        str(ex["vc_answer"]),
        json.dumps(inspector, indent=2),
        str(ex["rust"]),
        wasm_path,
    )


with gr.Blocks(title="VectorCompiler — Native Verified CPU for LLMs") as demo:
    gr.Markdown(
        "# VectorCompiler — Native Verified CPU for Open-Weight LLMs\n"
        "Replay verified Wasmtime executions from the unified `Qwen3-14B` `H_20` stack "
        "(`96/100` answer / `94/100` strict on `pilot_120`, `218/296` on `ExecutableBench-296`, "
        "`0` traps across `3,000` unseen evaluations, `0` code tokens emitted, "
        "`0.0` logit diff on normal chat).\n\n"
        "[GitHub](https://github.com/Alphabetsoup16/VectorComplier) · "
        "[PyPI (`pip install vectorcompiler`)](https://pypi.org/project/vectorcompiler/) · "
        "[Model Checkpoints](https://huggingface.co/swolf616/vectorcompiler) · "
        "[ExecutableBench-296](https://huggingface.co/datasets/swolf616/executable-bench-296)"
    )
    picker = gr.Dropdown(
        choices=list(EXAMPLES.keys()),
        value="Multiply + Add (317 * 241 + 19)",
        label="Select Verified Prompt",
    )
    btn = gr.Button("Inspect Execution", variant="primary")
    with gr.Row():
        with gr.Column():
            gr.Markdown("### 1. Unmodified `Qwen3-14B`")
            out_base = gr.Textbox(label="Observed Baseline Output", lines=4)
        with gr.Column():
            gr.Markdown("### 2. `Qwen3-14B` + VectorCompiler")
            out_vc = gr.Textbox(label="Verified Interleaved Output (0 code tok)", lines=4)
        with gr.Column():
            gr.Markdown("### 3. Live Wasmtime Inspector")
            out_insp = gr.Code(label="Receipt & stock `wasmtime` CLI", language="json")
            out_rust = gr.Code(label="Lazy Decompilation (Rust)", language=None)
            out_file = gr.File(label="Download standalone kernel.wasm")
    btn.click(run_demo, inputs=[picker], outputs=[out_base, out_vc, out_insp, out_rust, out_file])
    picker.change(
        run_demo, inputs=[picker], outputs=[out_base, out_vc, out_insp, out_rust, out_file]
    )
    demo.load(run_demo, inputs=[picker], outputs=[out_base, out_vc, out_insp, out_rust, out_file])

if __name__ == "__main__":
    demo.launch()
