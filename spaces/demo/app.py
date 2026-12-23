"""Inspect prepared VectorCompiler examples without running inference."""

import hashlib
import tempfile
from pathlib import Path

EXAMPLES = {
    "Financial Fee Cap (250k @ 35 bps, cap 1k)": {
        "prompt": "Compute basis-point trading fee (amount * bps / 10000) capped at max_fee for 250000, 35, 1000.",
        "wasm_hex": "0061736d0100000001080160037f7f7f017f030201000707010372756e00000a1d011b01017f200020016c4190ce006d21032003200220032002481b0f0b",
        "rust": "pub fn run(amount: i32, bps: i32, cap: i32) -> i32 {\n    (amount.wrapping_mul(bps) / 10000).min(cap)\n}",
        "cmd": "wasmtime --invoke run kernel.wasm 250000 35 1000",
        "answer": "875. Double the amount to 500000 and the fee hits the 1000 cap.",
    },
    "Multiply + Add (317 * 241 + 19)": {
        "prompt": "Compute i32 317 * 241 + 19.",
        "wasm_hex": "0061736d0100000001080160037f7f7f017f030201000707010372756e00000a0d010b00200020016c20026a0f0b",
        "rust": "pub fn run(a: i32, b: i32, c: i32) -> i32 {\n    a.wrapping_mul(b).wrapping_add(c)\n}",
        "cmd": "wasmtime --invoke run kernel.wasm 317 241 19",
        "answer": "76416",
    },
    "Hex XOR (65280 ^ 3855)": {
        "prompt": "Compute XOR of 65280 and 3855 in hex.",
        "wasm_hex": "0061736d0100000001070160027f7f017f030201000707010372756e00000a0a01080020002001730f0b",
        "rust": "pub fn run(a: i32, b: i32) -> i32 {\n    a ^ b\n}",
        "cmd": "wasmtime --invoke run kernel.wasm 65280 3855",
        "answer": "0xf00f (the command prints 61455 in decimal)",
    },
    "JSON Payload (137 * 29, even?)": {
        "prompt": "Return JSON object for 137 * 29 with even flag.",
        "wasm_hex": "0061736d0100000001070160027f7f017f030201000707010372756e00000a0a010800200020016c0f0b",
        "rust": "pub fn run(a: i32, b: i32) -> i32 {\n    a.wrapping_mul(b)\n}",
        "cmd": "wasmtime --invoke run kernel.wasm 137 29",
        "answer": '{"value":3973,"even":false} — Wasm returns 3973. The host formats JSON and checks parity.',
    },
    "Normal Chat (Bypass Check)": {
        "prompt": "Why does freshly cut basil turn dark quickly?",
        "wasm_hex": "",
        "rust": "",
        "cmd": "",
        "answer": "Ordinary conversation would stay with the language model. This example has no Wasm file.",
    },
}

_storage = tempfile.TemporaryDirectory(prefix="vectorcompiler-")
_files = {}
for name, example in EXAMPLES.items():
    if example["wasm_hex"]:
        data = bytes.fromhex(example["wasm_hex"])
        digest = hashlib.sha256(data).hexdigest()
        path = Path(_storage.name) / digest / "kernel.wasm"
        path.parent.mkdir()
        path.write_bytes(data)
        _files[name] = (str(path), f"{len(data)} bytes · SHA-256 {digest}")


def run_demo(choice):
    ex = EXAMPLES[choice]
    file, details = _files.get(choice, (None, "No module"))
    return ex["prompt"], ex["answer"], ex["cmd"], file, details, ex["rust"]


def build_demo():
    import gradio as gr

    with gr.Blocks(
        title="VectorCompiler | Execution examples", analytics_enabled=False
    ) as demo:
        gr.Markdown(
            "# VectorCompiler · Inside an execution model\n"
            "An execution model can select program instructions directly, using **zero generated "
            "source-code tokens**. Running the program still takes compute.\n\n"
            "Explore prepared examples here. No model, runtime or proof checker runs in this page."
        )
        picker = gr.Dropdown(
            choices=list(EXAMPLES),
            value=next(iter(EXAMPLES)),
            label="Choose an example",
        )
        with gr.Row():
            prompt = gr.Textbox(label="Request", interactive=False)
            answer = gr.Textbox(label="Expected result", interactive=False)
        gr.Markdown(
            "### Check it yourself\nFor a computation, download the module and run the command in its folder with [Wasmtime](https://wasmtime.dev/) installed."
        )
        command = gr.Code(label="Local command", interactive=False)
        file = gr.File(label="Download kernel.wasm", interactive=False)
        details = gr.Textbox(label="File identity", interactive=False)
        rust = gr.Code(
            label="Illustrative Rust for the same operation", interactive=False
        )
        gr.Markdown(
            "[GitHub](https://github.com/Alphabetsoup16/VectorComplier) · [Models](https://huggingface.co/swolf616/vectorcompiler) · [Benchmark](https://huggingface.co/datasets/swolf616/executable-bench-296)"
        )
        outputs = [prompt, answer, command, file, details, rust]
        picker.change(run_demo, inputs=picker, outputs=outputs)
        demo.load(run_demo, inputs=picker, outputs=outputs)
    return demo


if __name__ == "__main__":
    build_demo().launch()
