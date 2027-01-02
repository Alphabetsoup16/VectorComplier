// Selected offline runs. See SITE.md for capture and proof scope.
const recording = {
  "prompt": "Sell x tickets at y dollars each. Subtract z dollars in costs. Return the profit.",
  "model": "exec-4b",
  "head": {
    "revision": "aadbdf10579a312a60a1bcbc8b201fce824a6ad4",
    "sha256": "717f19a4c391b23b2ca15672ba163385a579d36babd4a544b2d007ba55e898d7"
  },
  "backbone": "4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25",
  "code_tokens": 0,
  "ir": {
    "export_name": "run",
    "func": {
      "body": [
        {
          "index": 1,
          "op": "local_get"
        },
        {
          "index": 0,
          "op": "local_get"
        },
        {
          "op": "i32_mul"
        },
        {
          "index": 2,
          "op": "local_get"
        },
        {
          "op": "i32_sub"
        },
        {
          "op": "return"
        }
      ],
      "locals": [],
      "sig": {
        "params": [
          "i32",
          "i32",
          "i32"
        ],
        "results": [
          "i32"
        ]
      }
    },
    "program_ir_version": 2
  },
  "wasm_sha256": "38b56461b7e5205131c6701e5542307d62f8595c2190890c2234b852918e03ed",
  "wasm": "0061736d0100000001080160037f7f7f017f030201000707010372756e00000a0d010b00200120006c20026b0f0b",
  "expression": " x * y - z",
  "tokenIds": [
    856,
    353,
    379,
    481,
    1147
  ]
};
if (typeof module !== "undefined") module.exports = recording;
