---
name: vectorcompiler
description: Use VectorCompiler’s manifold CLI or MCP for signed i32 calculations, batched bit operations, execution-model predictions, Wasm synthesis and verification. Use for running computations and inspecting tool contracts.
license: Apache-2.0
---

# VectorCompiler

## Choose the shortest reliable path

- For known integer operations, use `manifold solve` or `manifold_solve`. Use one formula like `(x+y)*z` or a postfix program. Bind signed i32 operands in order as `x y z w`. Use every supplied operand.
- For repeated inputs, send up to 64 equal-width rows at once. Pipe JSON with `--input -`. If the host offers attached rows, send only `prompt`. Reuse an existing MCP connection for successive batches. Avoid one shell process per row. For a literal expression, `manifold bits` also works.
- For typed arrays, use `manifold execute --model exec-14b` or `manifold_execute_array` when offered. State the element type, pass one array, and use distinct checks with `input` and `expect`. Respect abstentions. Never pull weights implicitly.
- For scalar model prediction, use `manifold execute` or `manifold_execute`. Check availability with `manifold doctor --json` when needed. Supply independent examples with distinct inputs excluding the requested input. Exact prompts `x XOR y` and `popcount(x)` generate checks when omitted. Switch methods on rejection without weakening checks.
- For an existing program use `run`. For synthesis from examples use `synth`. For equivalence use `verify`. Use `superopt` for optimization and inspect the proof or counterexample. Use `launch` only when the requested agent workflow needs it.

## Common calls

```sh
manifold solve 'x y xor popcnt' --input '[[215,107],[7,7]]' --json
manifold solve 'x y mul z add' --input '[[8,6,2],[12,6,2]]' --json
manifold tools --compact --exec-4b --exec-14b --brief --json
manifold tools --compact --name solve --json
```

Expect `[5,0]` and `[50,74]` in the first two result fields. Inspect the returned program. Postfix supports decimal i32 literals and `and or xor not shl shr popcnt add sub mul`. Arithmetic wraps at 32 bits. The right shift is logical. Shift counts use five low bits. Use another method for arbitrary precision, floating point or unspecified rounding.

For MCP clients, `manifold mcp --compact` exposes the solver. Add `--exec-4b` for scalars or `--exec-14b` for arrays. Check `manifold --json models status exec-14b` before using the array worker. The default specialist catalog is separate. Inspect one schema with the same profile flags as the server. On CLI failure read the JSON error on stderr. For MCP tool errors inspect `_meta["vectorcompiler/error"]`. Correct invalid inputs before retrying.

## Preserve the verification contract

- Identify the path that produced the program. Count any generated source or structured text, including retries. Only claim zero source-code tokens for a measured direct-head run.
- A passing property can be weaker than the request. Keep original requirements and independent checks fixed when comparing revisions.
- For component workflows, check instantiation separately from core Wasm validity. Review the host boundary in `docs/THREAT_MODEL.md` when working in the source repository.
- Keep the requested cases, guards, component checks and memory expectations. Include relevant edge cases such as zero, negatives, overflow and short slices. For linear memory check mutations with `read_memory_len` and `expect_memory_hex`.
- Inspect `verdict_assumptions`, especially host import axioms. Report Wasm validity, bounded examples and formal proof separately. State proof assumptions and bounds. Treat unknown, timeout and fallback outcomes explicitly.
- Never infer neural success from a deterministic solve, a fallback or a structurally valid module. Distinguish execution-head code tokens from the agent's reasoning and tool-call tokens.
