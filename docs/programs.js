// Recorded paired 136-task baseline checked by scripts/check_site.mjs.
const results = [
  ["Execution model", "native_wasm_head_rloo", 83, 79, 0],
  ["Python", "raw_python", 72, 699, 27.99],
  ["Constrained Wasm text", "lora_wasm_text_constrained", 34, 1079, 91.3]
];

if (typeof module !== "undefined") module.exports = { results };
