// Local Qwen3-4B recordings. Capture and proof protocol in SITE.md.
const recordings = {
  "model": "exec-4b",
  "backend": "mlx",
  "head": {
    "revision": "aadbdf10579a312a60a1bcbc8b201fce824a6ad4",
    "sha256": "717f19a4c391b23b2ca15672ba163385a579d36babd4a544b2d007ba55e898d7"
  },
  "backbone": "4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25",
  "code_tokens": 0,
  "examples": {
    "pay": {
      "prompt": "Multiply x by y and add z.",
      "args": [
        40,
        2500,
        7500
      ],
      "answer": 107500,
      "expression": " x * y + z",
      "tokenIds": [
        856,
        353,
        379,
        488,
        1147
      ],
      "body": [
        {
          "index": 0,
          "op": "local_get"
        },
        {
          "index": 1,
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
          "op": "i32_add"
        },
        {
          "op": "return"
        }
      ],
      "wasm": "0061736d0100000001080160037f7f7f017f030201000707010372756e00000a0d010b00200020016c20026a0f0b",
      "sha256": "306515ae5c0102040b075b62261cb1714b1743a52f40a35c33cd3e149231ed33"
    },
    "subtract": {
      "prompt": "Subtract y from x.",
      "args": [
        125000,
        32000
      ],
      "answer": 93000,
      "expression": " x - y",
      "tokenIds": [
        856,
        481,
        379
      ],
      "body": [
        {
          "index": 0,
          "op": "local_get"
        },
        {
          "index": 1,
          "op": "local_get"
        },
        {
          "op": "i32_sub"
        },
        {
          "op": "return"
        }
      ],
      "wasm": "0061736d0100000001070160027f7f017f030201000707010372756e00000a0a010800200020016b0f0b",
      "sha256": "56fcbcb64a6a78badf3362db25b6593fba5424c6ef70b5099870b0b56a917a6e"
    },
    "cap": {
      "prompt": "Return the smaller of x and y.",
      "args": [
        45,
        40
      ],
      "answer": 40,
      "expression": " x if x < y else y",
      "tokenIds": [
        856,
        421,
        856,
        366,
        379,
        770,
        379
      ],
      "body": [
        {
          "index": 0,
          "op": "local_get"
        },
        {
          "index": 1,
          "op": "local_get"
        },
        {
          "index": 0,
          "op": "local_get"
        },
        {
          "index": 1,
          "op": "local_get"
        },
        {
          "op": "i32_lt_s"
        },
        {
          "op": "select"
        },
        {
          "op": "return"
        }
      ],
      "wasm": "0061736d0100000001070160027f7f017f030201000707010372756e00000a0f010d002000200120002001481b0f0b",
      "sha256": "7615f698a36d51aebc8f444910e110810fb063eef1ab03a2d29925fc6776e1cd"
    },
    "add": {
      "prompt": "Add x and y.",
      "args": [
        80,
        40
      ],
      "answer": 120,
      "expression": " x + y",
      "tokenIds": [
        856,
        488,
        379
      ],
      "body": [
        {
          "index": 0,
          "op": "local_get"
        },
        {
          "index": 1,
          "op": "local_get"
        },
        {
          "op": "i32_add"
        },
        {
          "op": "return"
        }
      ],
      "wasm": "0061736d0100000001070160027f7f017f030201000707010372756e00000a0a010800200020016a0f0b",
      "sha256": "faa3c021db29a4aef0561333b63c802f186ae5d2763a6740ad4a07f5a8274db7"
    },
    "floor": {
      "prompt": "Return the maximum of x and y.",
      "args": [
        10,
        35
      ],
      "answer": 35,
      "expression": " x if x > y else y",
      "tokenIds": [
        856,
        421,
        856,
        861,
        379,
        770,
        379
      ],
      "body": [
        {
          "index": 0,
          "op": "local_get"
        },
        {
          "index": 1,
          "op": "local_get"
        },
        {
          "index": 0,
          "op": "local_get"
        },
        {
          "index": 1,
          "op": "local_get"
        },
        {
          "op": "i32_gt_s"
        },
        {
          "op": "select"
        },
        {
          "op": "return"
        }
      ],
      "wasm": "0061736d0100000001070160027f7f017f030201000707010372756e00000a0f010d0020002001200020014a1b0f0b",
      "sha256": "fedc8a95f509c8430b22793361d6a34c932275169c5a54722b39e996560f4808"
    }
  }
};
// Generated batch from scripts/build_payroll.mjs
recordings.batch = "0061736d0100000001150360037f7f7f017f60027f7f017f60037f7f7f017e0307060001010101020505010101b801071002066d656d6f727902000373756d00050aae01060b00200020016c20026a0f0b0800200020016b0f0b0d002000200120002001481b0f0b0800200020016a0f0b0d0020002001200020014a1b0f0b7202047f017e200045044042000f0b0340200328020021042003280204210520042001100220052003280208100041002004200110011004200541036c41016a410176410010001003210620072006200620026c41326a41e4006e1001ad7c21072003410c6a210320032000490d000b20070b";
if (typeof module !== "undefined") module.exports = recordings;
