"""Apple Silicon Metal GPU runner for `manifold_link(action="emit_gpu")` artifacts (`v27`)."""

from __future__ import annotations

from typing import Any


def run_metal_shader_mlx(
    artifact: dict[str, Any],
    inputs: list[Any],
    *,
    length: int | None = None,
) -> Any:
    """Compile and run an emitted Metal shader artifact live via `mx.fast.metal_kernel`."""
    import mlx.core as mx

    body = artifact.get("mlx_kernel_body")
    if not isinstance(body, str) or not body.strip():
        raise ValueError(
            "GPU artifact does not include `mlx_kernel_body` (emit with target='metal')"
        )

    pattern = str(artifact.get("pattern") or "")
    elem_type = str(artifact.get("elem_type") or "f32")
    out_dtype = mx.float32 if elem_type == "f32" else mx.int32
    input_names = [str(n) for n in (artifact.get("input_names") or [])]
    output_names = [str(n) for n in (artifact.get("output_names") or ["out"])]
    kernel_name = str(artifact.get("kernel_name") or "vc_kernel")

    if len(inputs) != len(input_names):
        raise ValueError(
            f"kernel `{kernel_name}` expects {len(input_names)} inputs {input_names}, got {len(inputs)}"
        )

    is_reduction = pattern.endswith("_sum") or pattern.endswith("_dot_product")
    mx_inputs = [
        x if hasattr(x, "dtype") and hasattr(x, "shape") else mx.array(x, dtype=out_dtype)
        for x in inputs
    ]
    n = int(length) if length is not None else int(mx_inputs[0].shape[0])

    kernel: Any = mx.fast.metal_kernel(
        name=f"vc_live_{kernel_name}",
        input_names=input_names,
        output_names=output_names,
        source=body,
    )
    if is_reduction:
        out = kernel(
            inputs=mx_inputs,
            template=[],
            grid=(256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1,)],
            output_dtypes=[out_dtype],
        )[0]
    else:
        tg = min(256, max(1, n))
        grid_n = max(1, ((n + tg - 1) // tg) * tg)
        # Bounds guard only when rounded up past `n`.
        if grid_n != n:
            kernel = mx.fast.metal_kernel(
                name=f"vc_live_{kernel_name}_g",
                input_names=input_names,
                output_names=output_names,
                source=body,
            )
            grid_n = n
            tg = 1
            for cand in (256, 128, 64, 32, 16, 8, 4, 2):
                if n % cand == 0:
                    tg = cand
                    break
        out = kernel(
            inputs=mx_inputs,
            template=[],
            grid=(grid_n, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(n,)],
            output_dtypes=[out_dtype],
        )[0]
    mx.eval(out)
    return out
