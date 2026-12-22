"""Phase 2A/2B/2C Input Meaning, Loop Decomposition Matrix & Typed Templates (Issue #23).

Pure-stdlib module defining:
  - 2A: ``ArgRoleSpec``, ``TaskRoleContract``, ``assess_contract_ambiguity``,
        and ``render_role_variants`` (preserving exact ordered role binding).
  - 2B: ``build_phase2_loop_matrix()`` crossing
        ``length_bucket in ("short", "long")`` × ``loop_structure in ("single_loop", "multi_loop")``
        (explicitly separating ``"sequential_2pass"`` from ``"nested_2d"``), with real
        typed Program IR v2 modules, reference token counts, hold-out ``structure_group``,
        edge cases, and cap checks.
  - 2C: Three typed, composable Program IR v2 loop templates with slot validation:
        ``build_conditional_accumulation_ir``, ``build_two_pass_reduction_ir``,
        and ``build_bounded_nested_loop_ir``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

DECODE_CAP_TOKENS = 160
MAX_LOCAL_COUNT = 16
DEFAULT_FUEL_BUDGET = 200_000
SHORT_LONG_TOKEN_THRESHOLD = 64

AmbiguityAction = Literal["proceed", "clarify_or_abstain"]
LengthBucket = Literal["short", "long"]
LoopStructure = Literal["single_loop", "multi_loop"]
MultiLoopKind = Literal["none", "sequential_2pass", "nested_2d"]

_PREDICATE_OPS: dict[str, str] = {
    "gt": "i32_gt_s",
    "ge": "i32_ge_s",
    "lt": "i32_lt_s",
    "le": "i32_le_s",
    "eq": "i32_eq",
    "ne": "i32_ne",
    "gt_u": "i32_gt_u",
    "ge_u": "i32_ge_u",
    "lt_u": "i32_lt_u",
    "le_u": "i32_le_u",
}

_VALID_UPDATE_KINDS = frozenset({"sum", "count", "sum_plus_one", "weighted_sum"})
_VALID_RETURN_KINDS = frozenset({"acc", "acc_or_zero", "count_scaled"})
_VALID_PASS1_KINDS = frozenset({"sum", "max", "min"})
_VALID_PASS2_KINDS = frozenset({"count_gt_pass1", "count_ge_pass1", "sum_gt_pass1", "sum_gt_avg"})


# ---------------------------------------------------------------------------
# Phase 2A — Input Meaning & Contract Ambiguity
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ArgRoleSpec:
    """Typed parameter role annotation for Phase 2A input-meaning tracking."""

    name: str
    type: str
    role: str
    unit: str = "unknown"
    signedness: str = "unknown"
    scale: int = 1
    memory_layout: str = "none"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "type": self.type,
            "role": self.role,
            "unit": self.unit,
            "signedness": self.signedness,
            "scale": self.scale,
            "memory_layout": self.memory_layout,
        }


@dataclass(frozen=True, slots=True)
class TaskRoleContract:
    """Structured task contract binding argument roles, numeric rules, and effects."""

    task_id: str
    params: tuple[ArgRoleSpec, ...]
    result_type: str
    rounding: str = "unknown"
    overflow: str = "unknown"
    effect_class: str = "pure"
    notes: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.params, tuple):
            object.__setattr__(self, "params", tuple(self.params))

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "params": [p.to_dict() for p in self.params],
            "result_type": self.result_type,
            "rounding": self.rounding,
            "overflow": self.overflow,
            "effect_class": self.effect_class,
            "notes": self.notes,
        }


@dataclass(frozen=True, slots=True)
class AmbiguityReport:
    """Decision record flagging unspecified contract fields and output divergence."""

    task_id: str
    action: AmbiguityAction
    missing_fields: tuple[str, ...]
    divergent_fields: tuple[str, ...]
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "action": self.action,
            "missing_fields": list(self.missing_fields),
            "divergent_fields": list(self.divergent_fields),
            "reasons": list(self.reasons),
        }


def _is_unknown(value: str) -> bool:
    return not value or value.strip().lower() == "unknown"


def _outputs_diverge(variants: Mapping[str, Any]) -> bool:
    seen: list[Any] = []
    for val in variants.values():
        if not seen:
            seen.append(val)
        elif val != seen[0]:
            return True
    return False


def assess_contract_ambiguity(
    contract: TaskRoleContract,
    *,
    candidate_semantics: Mapping[str, Mapping[str, Any]] | None = None,
) -> AmbiguityReport:
    """Flag missing/unknown contract fields and decide ``proceed`` vs ``clarify_or_abstain``.

    ``candidate_semantics`` (optional) maps an unspecified dimension name such as
    ``"overflow"``, ``"rounding"``, ``"signedness"``, or ``"unit"`` to a mapping of
    ``alternative_label -> observed_output_or_tuple``. If any unspecified dimension
    produces differing outputs across alternatives, returns ``action="clarify_or_abstain"``.
    When ``candidate_semantics`` is omitted, unknown ``overflow`` or ``rounding``
    conservatively triggers ``clarify_or_abstain``.
    """
    missing: list[str] = []
    divergent: list[str] = []
    reasons: list[str] = []

    if _is_unknown(contract.overflow):
        missing.append("overflow")
    if _is_unknown(contract.rounding):
        missing.append("rounding")

    has_unknown_unit = False
    has_unknown_signedness = False
    for p in contract.params:
        if _is_unknown(p.unit):
            missing.append(f"param.{p.name}.unit")
            has_unknown_unit = True
        if _is_unknown(p.signedness):
            missing.append(f"param.{p.name}.signedness")
            has_unknown_signedness = True
        if ("ptr" in p.role or "addr" in p.role or "slice" in p.role) and (
            not p.memory_layout or p.memory_layout.lower() in {"none", "unknown"}
        ):
            missing.append(f"param.{p.name}.memory_layout")

    if candidate_semantics is not None:
        for dim, alts in candidate_semantics.items():
            if len(alts) < 2:
                continue
            dim_key = dim.strip().lower()
            is_unspecified = (
                (dim_key == "overflow" and _is_unknown(contract.overflow))
                or (dim_key == "rounding" and _is_unknown(contract.rounding))
                or (dim_key == "unit" and has_unknown_unit)
                or (dim_key == "signedness" and has_unknown_signedness)
            )
            if is_unspecified and _outputs_diverge(alts):
                divergent.append(dim_key)
                reasons.append(
                    f"Unspecified {dim_key} changes outputs across alternatives: "
                    f"{sorted(alts.keys())}"
                )
        action: AmbiguityAction = "clarify_or_abstain" if divergent else "proceed"
    else:
        for critical in ("overflow", "rounding"):
            if critical in missing:
                reasons.append(f"Critical numeric policy '{critical}' is unknown")
        action = (
            "clarify_or_abstain" if ("overflow" in missing or "rounding" in missing) else "proceed"
        )

    if action == "proceed" and not reasons:
        reasons.append("No output-changing ambiguity detected")

    return AmbiguityReport(
        task_id=contract.task_id,
        action=action,
        missing_fields=tuple(missing),
        divergent_fields=tuple(divergent),
        reasons=tuple(reasons),
    )


def _format_param_clause(params: Sequence[ArgRoleSpec]) -> str:
    return ", ".join(
        f"{p.name}: {p.type} [role={p.role}, unit={p.unit}, signed={p.signedness}, "
        f"scale={p.scale}, mem={p.memory_layout}]"
        for p in params
    )


def render_role_variants(
    base_prompt: str,
    contract: TaskRoleContract,
) -> dict[str, dict[str, Any]]:
    """Render neutral, extracted-role, paraphrased, and declaration-reordered variants.

    Every variant records ``ordered_params``, ``role_to_param_index``,
    ``param_name_to_index``, and ``original_index_map`` (mapping variant arg slot ->
    original ``contract.params`` index).
    """
    n = len(contract.params)
    identity_order = list(range(n))
    reordered = list(reversed(range(n))) if n >= 2 else identity_order

    def _build_binding(order: list[int], prompt: str, variant_name: str) -> dict[str, Any]:
        ordered_params = [contract.params[orig_i] for orig_i in order]
        return {
            "variant": variant_name,
            "task_id": contract.task_id,
            "prompt": prompt,
            "ordered_params": [p.to_dict() for p in ordered_params],
            "role_to_param_index": {p.role: idx for idx, p in enumerate(ordered_params)},
            "param_name_to_index": {p.name: idx for idx, p in enumerate(ordered_params)},
            "original_index_map": list(order),
            "result_type": contract.result_type,
        }

    neutral_prompt = base_prompt.strip()
    extracted_prompt = (
        f"{base_prompt.strip()} "
        f"Signature({_format_param_clause(contract.params)}) -> {contract.result_type}; "
        f"rounding={contract.rounding}; overflow={contract.overflow}; effects={contract.effect_class}."
    )
    role_names = ", ".join(f"{p.role} ({p.name})" for p in contract.params)
    paraphrased_prompt = (
        f"Implement task '{contract.task_id}' returning {contract.result_type} "
        f"from inputs {role_names}. Behavior: {base_prompt.strip()} "
        f"[overflow={contract.overflow}, rounding={contract.rounding}]"
    )
    reordered_params = [contract.params[i] for i in reordered]
    reordered_prompt = (
        f"{base_prompt.strip()} "
        f"ReorderedSignature({_format_param_clause(reordered_params)}) -> {contract.result_type}; "
        f"rounding={contract.rounding}; overflow={contract.overflow}; effects={contract.effect_class}."
    )

    return {
        "neutral": _build_binding(identity_order, neutral_prompt, "neutral"),
        "extracted_role": _build_binding(identity_order, extracted_prompt, "extracted_role"),
        "paraphrased": _build_binding(identity_order, paraphrased_prompt, "paraphrased"),
        "declaration_reordered": _build_binding(
            reordered, reordered_prompt, "declaration_reordered"
        ),
    }


# ---------------------------------------------------------------------------
# Low-level Program IR v2 Helpers
# ---------------------------------------------------------------------------


def _lg(index: int) -> dict[str, Any]:
    return {"op": "local_get", "index": int(index)}


def _ls(index: int) -> dict[str, Any]:
    return {"op": "local_set", "index": int(index)}


def _c(value: int) -> dict[str, Any]:
    return {"op": "i32_const", "value": int(value)}


def _op(name: str) -> dict[str, Any]:
    return {"op": name}


def _load8_u(offset: int = 0) -> dict[str, Any]:
    return {"op": "i32_load8_u", "offset": int(offset)}


def _store8(offset: int = 0) -> dict[str, Any]:
    return {"op": "i32_store8", "offset": int(offset)}


def _if_else(
    then_body: list[dict[str, Any]],
    else_body: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "op": "if_else",
        "then_body": then_body,
        "else_body": list(else_body) if else_body is not None else [],
    }


def _loop(body: list[dict[str, Any]]) -> dict[str, Any]:
    return {"op": "loop", "body": body}


def _br_if(depth: int) -> dict[str, Any]:
    return {"op": "br_if", "depth": int(depth)}


def _make_module_v2(
    *,
    params: Sequence[str],
    locals_: Sequence[str],
    result_type: str,
    body: list[dict[str, Any]],
    memory_pages: int | None = None,
    export_name: str = "run",
) -> dict[str, Any]:
    mod: dict[str, Any] = {
        "program_ir_version": 2,
        "export_name": export_name,
        "func": {
            "sig": {"params": list(params), "results": [result_type]},
            "locals": list(locals_),
            "body": body,
        },
    }
    if memory_pages is not None:
        mod["memory_pages"] = int(memory_pages)
    return mod


def count_ir_tokens(module: Mapping[str, Any]) -> int:
    """Count structural IR instructions/blocks in a Program IR v2 module."""

    def _walk(nodes: Sequence[Mapping[str, Any]]) -> int:
        total = 0
        for node in nodes:
            op = node.get("op")
            if op == "loop":
                total += 2 + _walk(node.get("body", ()))
            elif op == "if_else":
                else_body = node.get("else_body", ())
                total += 2 + _walk(node.get("then_body", ()))
                if else_body:
                    total += 1 + _walk(else_body)
            else:
                total += 1
        return total

    func = module.get("func", {})
    return _walk(func.get("body", ()))


def _guarded_bound_emit(
    *,
    bound_local: int,
    max_bound: int,
    target_local: int,
) -> list[dict[str, Any]]:
    """Clamp ``target_local = min(max(bound_local, 0), max_bound)`` safely in i32."""
    # If bound <= 0 -> 0; elif bound < max_bound -> bound; else max_bound
    return [
        _lg(bound_local),
        _c(0),
        _lg(bound_local),
        _c(0),
        _op("i32_gt_s"),
        _op("select"),
        _ls(target_local),
        _lg(target_local),
        _c(max_bound),
        _lg(target_local),
        _c(max_bound),
        _op("i32_lt_s"),
        _op("select"),
        _ls(target_local),
    ]


# ---------------------------------------------------------------------------
# Phase 2C — Three Typed Loop Templates + Slot Validator
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LoopTemplateSlots:
    """Validated typed slot specification shared across Phase 2C loop templates."""

    init: int = 0
    bound: int = 1024
    step: int = 1
    predicate: str = "gt"
    update: str = "sum"
    return_slot: str = "acc"
    weight: int = 2
    max_locals: int = MAX_LOCAL_COUNT
    use_memory: bool = False
    memory_pages: int | None = None
    max_body_tokens: int = DECODE_CAP_TOKENS


def validate_loop_template_slots(
    slots: LoopTemplateSlots,
    *,
    param_count: int,
    local_count: int,
) -> None:
    """Validate stack/local bounds, bounded progress, and memory safety for loop templates."""
    if param_count < 1:
        raise ValueError(f"param_count must be >= 1, got {param_count}")
    if local_count < 0:
        raise ValueError(f"local_count must be >= 0, got {local_count}")
    if param_count + local_count > slots.max_locals:
        raise ValueError(
            f"Total locals ({param_count + local_count}) exceeds max_locals={slots.max_locals}"
        )
    if slots.step < 1:
        raise ValueError(f"step must be >= 1 to guarantee bounded loop progress, got {slots.step}")
    if slots.bound < 0:
        raise ValueError(f"bound cap must be >= 0, got {slots.bound}")
    if slots.predicate != "always" and slots.predicate not in _PREDICATE_OPS:
        raise ValueError(f"Unsupported predicate slot {slots.predicate!r}")
    if slots.update not in _VALID_UPDATE_KINDS and slots.update not in _VALID_PASS2_KINDS:
        raise ValueError(f"Unsupported update slot {slots.update!r}")
    if slots.return_slot not in _VALID_RETURN_KINDS:
        raise ValueError(f"Unsupported return_slot {slots.return_slot!r}")
    if slots.use_memory and (slots.memory_pages is None or slots.memory_pages < 1):
        raise ValueError("use_memory=True requires memory_pages >= 1")


def _emit_return_slot(acc_local: int, return_slot: str, weight: int) -> list[dict[str, Any]]:
    if return_slot == "acc":
        return [_lg(acc_local), _op("return")]
    if return_slot == "acc_or_zero":
        return [
            _lg(acc_local),
            _c(0),
            _lg(acc_local),
            _c(0),
            _op("i32_gt_s"),
            _op("select"),
            _op("return"),
        ]
    if return_slot == "count_scaled":
        return [_lg(acc_local), _c(weight), _op("i32_mul"), _op("return")]
    raise ValueError(f"Unsupported return_slot {return_slot!r}")


def build_conditional_accumulation_ir(
    *,
    init: int = 0,
    bound: int = 1024,
    step: int = 1,
    predicate: str = "gt",
    update: str = "sum",
    return_slot: str = "acc",
    weight: int = 2,
    use_memory: bool = False,
    memory_pages: int | None = None,
    inplace_clamp_max: int | None = None,
) -> dict[str, Any]:
    """Template 1: single-loop conditional accumulation (pure or byte-slice memory).

    Pure signature: ``(n, threshold) -> i32``
    Memory signature: ``(ptr, len, threshold) -> i32`` (with optional in-place byte clamp).
    """
    eff_mem_pages = (memory_pages if memory_pages is not None else 1) if use_memory else None
    slots = LoopTemplateSlots(
        init=init,
        bound=bound,
        step=step,
        predicate=predicate,
        update=update,
        return_slot=return_slot,
        weight=weight,
        use_memory=use_memory,
        memory_pages=eff_mem_pages,
    )
    if use_memory:
        params = ["i32", "i32", "i32"]  # 0: ptr, 1: len, 2: threshold
        locals_ = ["i32", "i32", "i32", "i32"]  # 3: acc, 4: i, 5: lim, 6: val
        acc_l, i_l, lim_l, val_l = 3, 4, 5, 6
        thresh_l = 2
        bound_src = 1
    else:
        params = ["i32", "i32"]  # 0: n, 1: threshold
        locals_ = ["i32", "i32", "i32"]  # 2: acc, 3: i, 4: lim
        acc_l, i_l, lim_l = 2, 3, 4
        val_l = i_l
        thresh_l = 1
        bound_src = 0
    validate_loop_template_slots(slots, param_count=len(params), local_count=len(locals_))

    body: list[dict[str, Any]] = [
        _c(init),
        _ls(acc_l),
        _c(0),
        _ls(i_l),
        *_guarded_bound_emit(bound_local=bound_src, max_bound=bound, target_local=lim_l),
    ]

    val_expr = [_lg(0), _lg(i_l), _op("i32_add"), _load8_u(0), _ls(val_l)] if use_memory else []
    if use_memory and inplace_clamp_max is not None:
        val_expr.extend(
            [
                _lg(val_l),
                _c(inplace_clamp_max),
                _lg(val_l),
                _c(inplace_clamp_max),
                _op("i32_lt_u"),
                _op("select"),
                _ls(val_l),
                _lg(0),
                _lg(i_l),
                _op("i32_add"),
                _lg(val_l),
                _store8(0),
            ]
        )

    if update == "sum":
        upd_body = [_lg(acc_l), _lg(val_l), _op("i32_add"), _ls(acc_l)]
    elif update == "count":
        upd_body = [_lg(acc_l), _c(1), _op("i32_add"), _ls(acc_l)]
    elif update == "sum_plus_one":
        upd_body = [_lg(acc_l), _lg(val_l), _op("i32_add"), _c(1), _op("i32_add"), _ls(acc_l)]
    elif update == "weighted_sum":
        upd_body = [_lg(acc_l), _lg(val_l), _c(weight), _op("i32_mul"), _op("i32_add"), _ls(acc_l)]
    else:
        raise ValueError(f"Unsupported update kind {update!r}")

    if predicate == "always":
        cond_block = upd_body
    else:
        cond_block = [
            _lg(val_l),
            _lg(thresh_l),
            _op(_PREDICATE_OPS[predicate]),
            _if_else(upd_body, []),
        ]

    step_tail = [
        _lg(i_l),
        _c(step),
        _op("i32_add"),
        _ls(i_l),
        _c(1),
        _br_if(1),
    ]
    body.append(
        _loop(
            [
                _lg(i_l),
                _lg(lim_l),
                _op("i32_lt_s"),
                _if_else([*val_expr, *cond_block, *step_tail], []),
            ]
        )
    )
    body.extend(_emit_return_slot(acc_l, return_slot, weight))

    mod = _make_module_v2(
        params=params,
        locals_=locals_,
        result_type="i32",
        body=body,
        memory_pages=eff_mem_pages,
    )
    toks = count_ir_tokens(mod)
    if toks > slots.max_body_tokens:
        raise ValueError(f"Template token count {toks} exceeds decode cap {slots.max_body_tokens}")
    return mod


def build_two_pass_reduction_ir(
    *,
    init: int = 0,
    bound: int = 1024,
    step: int = 1,
    pass1: str = "sum",
    pass2: str = "count_gt_avg",
    return_slot: str = "acc",
    weight: int = 2,
    use_memory: bool = True,
    memory_pages: int | None = 1,
) -> dict[str, Any]:
    """Template 2: sequential 2-pass reduction loop (scan/aggregate then second pass).

    Memory signature: ``(ptr, len) -> i32``
    Pure signature: ``(n, bias) -> i32``
    """
    if pass1 not in _VALID_PASS1_KINDS:
        raise ValueError(
            f"Unsupported pass1 kind {pass1!r}; expected one of {sorted(_VALID_PASS1_KINDS)}"
        )
    if pass2 not in _VALID_PASS2_KINDS:
        raise ValueError(
            f"Unsupported pass2 kind {pass2!r}; expected one of {sorted(_VALID_PASS2_KINDS)}"
        )
    eff_mem_pages = (memory_pages if memory_pages is not None else 1) if use_memory else None
    slots = LoopTemplateSlots(
        init=init,
        bound=bound,
        step=step,
        predicate="always",
        update=pass2,
        return_slot=return_slot,
        weight=weight,
        use_memory=use_memory,
        memory_pages=eff_mem_pages,
    )
    params = ["i32", "i32"]
    # 0: ptr/n, 1: len/bias, 2: acc1, 3: acc2, 4: i, 5: lim, 6: val, 7: ref
    locals_ = ["i32", "i32", "i32", "i32", "i32", "i32"]
    acc1_l, acc2_l, i_l, lim_l, val_l, ref_l = 2, 3, 4, 5, 6, 7
    bound_src = 1 if use_memory else 0
    validate_loop_template_slots(slots, param_count=len(params), local_count=len(locals_))

    body: list[dict[str, Any]] = [
        _c(init),
        _ls(acc1_l),
        _c(0),
        _ls(acc2_l),
        _c(0),
        _ls(i_l),
        *_guarded_bound_emit(bound_local=bound_src, max_bound=bound, target_local=lim_l),
    ]

    # Pass 1 load/compute value
    load_val = (
        [_lg(0), _lg(i_l), _op("i32_add"), _load8_u(0), _ls(val_l)]
        if use_memory
        else [_lg(i_l), _lg(1), _op("i32_add"), _ls(val_l)]
    )
    if pass1 == "sum":
        p1_upd = [_lg(acc1_l), _lg(val_l), _op("i32_add"), _ls(acc1_l)]
    elif pass1 == "max":
        p1_upd = [
            _lg(val_l),
            _lg(acc1_l),
            _lg(i_l),
            _op("i32_eqz"),
            _lg(val_l),
            _lg(acc1_l),
            _op("i32_gt_s"),
            _op("i32_or"),
            _op("select"),
            _ls(acc1_l),
        ]
    else:  # min
        p1_upd = [
            _lg(val_l),
            _lg(acc1_l),
            _lg(i_l),
            _op("i32_eqz"),
            _lg(val_l),
            _lg(acc1_l),
            _op("i32_lt_s"),
            _op("i32_or"),
            _op("select"),
            _ls(acc1_l),
        ]

    step_tail = [_lg(i_l), _c(step), _op("i32_add"), _ls(i_l), _c(1), _br_if(1)]
    body.append(
        _loop(
            [_lg(i_l), _lg(lim_l), _op("i32_lt_s"), _if_else([*load_val, *p1_upd, *step_tail], [])]
        )
    )

    # Reference scalar computed between Pass 1 and Pass 2 (safe div for lim == 0).
    if pass2 == "sum_gt_avg":
        body.extend(
            [
                _lg(lim_l),
                _c(0),
                _op("i32_gt_s"),
                _if_else(
                    [_lg(acc1_l), _lg(lim_l), _op("i32_div_s"), _ls(ref_l)],
                    [_c(0), _ls(ref_l)],
                ),
            ]
        )
    else:
        body.extend([_lg(acc1_l), _ls(ref_l)])

    # Reset index for Pass 2
    body.extend([_c(0), _ls(i_l)])
    if pass2 == "count_gt_pass1":
        cmp_op, p2_upd = "i32_gt_s", [_lg(acc2_l), _c(1), _op("i32_add"), _ls(acc2_l)]
    elif pass2 == "count_ge_pass1":
        cmp_op, p2_upd = "i32_ge_s", [_lg(acc2_l), _c(1), _op("i32_add"), _ls(acc2_l)]
    elif pass2 in {"sum_gt_pass1", "sum_gt_avg"}:
        cmp_op, p2_upd = "i32_gt_s", [_lg(acc2_l), _lg(val_l), _op("i32_add"), _ls(acc2_l)]
    else:
        raise ValueError(f"Unsupported pass2 kind {pass2!r}")

    body.append(
        _loop(
            [
                _lg(i_l),
                _lg(lim_l),
                _op("i32_lt_s"),
                _if_else(
                    [
                        *load_val,
                        _lg(val_l),
                        _lg(ref_l),
                        _op(cmp_op),
                        _if_else(p2_upd, []),
                        *step_tail,
                    ],
                    [],
                ),
            ]
        )
    )
    body.extend(_emit_return_slot(acc2_l, return_slot, weight))

    mod = _make_module_v2(
        params=params,
        locals_=locals_,
        result_type="i32",
        body=body,
        memory_pages=eff_mem_pages,
    )
    toks = count_ir_tokens(mod)
    if toks > slots.max_body_tokens:
        raise ValueError(f"Template token count {toks} exceeds decode cap {slots.max_body_tokens}")
    return mod


def build_bounded_nested_loop_ir(
    *,
    init: int = 0,
    bound: int = 64,
    step: int = 1,
    predicate: str = "gt",
    update: str = "count",
    return_slot: str = "acc",
    weight: int = 2,
    use_memory: bool = False,
    memory_pages: int | None = None,
) -> dict[str, Any]:
    """Template 3: bounded nested ``(i, j)`` loop with explicit progress guard.

    Pure signature: ``(rows, cols, threshold) -> i32`` (counts/sums ``i + j`` vs ``threshold``).
    Memory signature: ``(ptr, rows, cols, threshold) -> i32`` (byte matrix ``ptr + i*cols + j``).
    """
    eff_mem_pages = (memory_pages if memory_pages is not None else 1) if use_memory else None
    slots = LoopTemplateSlots(
        init=init,
        bound=bound,
        step=step,
        predicate=predicate,
        update=update,
        return_slot=return_slot,
        weight=weight,
        use_memory=use_memory,
        memory_pages=eff_mem_pages,
    )
    if use_memory:
        params = ["i32", "i32", "i32", "i32"]  # 0: ptr, 1: rows, 2: cols, 3: threshold
        locals_ = [
            "i32",
            "i32",
            "i32",
            "i32",
            "i32",
            "i32",
        ]  # 4:acc, 5:i, 6:j, 7:rmax, 8:cmax, 9:val
        acc_l, i_l, j_l, rmax_l, cmax_l, val_l = 4, 5, 6, 7, 8, 9
        rows_src, cols_src, thresh_l = 1, 2, 3
    else:
        params = ["i32", "i32", "i32"]  # 0: rows, 1: cols, 2: threshold
        locals_ = [
            "i32",
            "i32",
            "i32",
            "i32",
            "i32",
            "i32",
        ]  # 3:acc, 4:i, 5:j, 6:rmax, 7:cmax, 8:val
        acc_l, i_l, j_l, rmax_l, cmax_l, val_l = 3, 4, 5, 6, 7, 8
        rows_src, cols_src, thresh_l = 0, 1, 2
    validate_loop_template_slots(slots, param_count=len(params), local_count=len(locals_))

    body: list[dict[str, Any]] = [
        _c(init),
        _ls(acc_l),
        _c(0),
        _ls(i_l),
        *_guarded_bound_emit(bound_local=rows_src, max_bound=bound, target_local=rmax_l),
        *_guarded_bound_emit(bound_local=cols_src, max_bound=bound, target_local=cmax_l),
    ]

    val_expr = (
        [
            _lg(0),
            _lg(i_l),
            _lg(cmax_l),
            _op("i32_mul"),
            _lg(j_l),
            _op("i32_add"),
            _op("i32_add"),
            _load8_u(0),
            _ls(val_l),
        ]
        if use_memory
        else [_lg(i_l), _lg(j_l), _op("i32_add"), _ls(val_l)]
    )

    if update == "sum":
        upd_body = [_lg(acc_l), _lg(val_l), _op("i32_add"), _ls(acc_l)]
    elif update == "count":
        upd_body = [_lg(acc_l), _c(1), _op("i32_add"), _ls(acc_l)]
    elif update == "sum_plus_one":
        upd_body = [_lg(acc_l), _lg(val_l), _op("i32_add"), _c(1), _op("i32_add"), _ls(acc_l)]
    elif update == "weighted_sum":
        upd_body = [_lg(acc_l), _lg(val_l), _c(weight), _op("i32_mul"), _op("i32_add"), _ls(acc_l)]
    else:
        raise ValueError(f"Unsupported update kind {update!r}")

    cond_block = (
        upd_body
        if predicate == "always"
        else [_lg(val_l), _lg(thresh_l), _op(_PREDICATE_OPS[predicate]), _if_else(upd_body, [])]
    )

    inner_loop = _loop(
        [
            _lg(j_l),
            _lg(cmax_l),
            _op("i32_lt_s"),
            _if_else(
                [
                    *val_expr,
                    *cond_block,
                    _lg(j_l),
                    _c(step),
                    _op("i32_add"),
                    _ls(j_l),
                    _c(1),
                    _br_if(1),
                ],
                [],
            ),
        ]
    )
    outer_loop = _loop(
        [
            _lg(i_l),
            _lg(rmax_l),
            _op("i32_lt_s"),
            _if_else(
                [
                    _c(0),
                    _ls(j_l),
                    inner_loop,
                    _lg(i_l),
                    _c(step),
                    _op("i32_add"),
                    _ls(i_l),
                    _c(1),
                    _br_if(1),
                ],
                [],
            ),
        ]
    )
    body.append(outer_loop)
    body.extend(_emit_return_slot(acc_l, return_slot, weight))

    mod = _make_module_v2(
        params=params,
        locals_=locals_,
        result_type="i32",
        body=body,
        memory_pages=eff_mem_pages,
    )
    toks = count_ir_tokens(mod)
    if toks > slots.max_body_tokens:
        raise ValueError(f"Template token count {toks} exceeds decode cap {slots.max_body_tokens}")
    return mod


# ---------------------------------------------------------------------------
# Phase 2B — 2×2 CPU Loop Matrix
# ---------------------------------------------------------------------------


def _make_cap_check(
    module: Mapping[str, Any], *, fuel_budget: int = DEFAULT_FUEL_BUDGET
) -> dict[str, Any]:
    toks = count_ir_tokens(module)
    func = module["func"]
    local_count = len(func["sig"]["params"]) + len(func["locals"])
    return {
        "decode_cap": DECODE_CAP_TOKENS,
        "actual_ir_len": toks,
        "decode_cap_ok": toks <= DECODE_CAP_TOKENS,
        "local_count": local_count,
        "local_cap": MAX_LOCAL_COUNT,
        "local_cap_ok": local_count <= MAX_LOCAL_COUNT,
        "fuel_budget": fuel_budget,
        "fuel_ok": fuel_budget > 0,
    }


def _build_short_single_count_gt() -> dict[str, Any]:
    # Compact single loop: count integers i in [0, n) with i > threshold (no clamp boilerplate).
    return _make_module_v2(
        params=["i32", "i32"],
        locals_=["i32", "i32"],  # 2: acc, 3: i
        result_type="i32",
        body=[
            _c(0),
            _ls(2),
            _c(0),
            _ls(3),
            _loop(
                [
                    _lg(3),
                    _lg(0),
                    _op("i32_lt_s"),
                    _if_else(
                        [
                            _lg(3),
                            _lg(1),
                            _op("i32_gt_s"),
                            _if_else([_lg(2), _c(1), _op("i32_add"), _ls(2)], []),
                            _lg(3),
                            _c(1),
                            _op("i32_add"),
                            _ls(3),
                            _c(1),
                            _br_if(1),
                        ],
                        [],
                    ),
                ]
            ),
            _lg(2),
            _op("return"),
        ],
    )


def _build_short_two_pass_max_count() -> dict[str, Any]:
    # Compact sequential 2-pass loop over i in [0, n): pass 1 computes sum, pass 2 counts i*2 > sum?
    # Compact: pass 1 sums [0..n), pass 2 counts i in [0..n) with i + bias > sum/2 (or just i >= limit).
    # Keep <= 64 tokens so it genuinely sits in the "short" length bucket!
    return _make_module_v2(
        params=["i32", "i32"],  # 0: n, 1: step_bias
        locals_=["i32", "i32", "i32"],  # 2: pass1_acc, 3: pass2_acc, 4: i
        result_type="i32",
        body=[
            _c(0),
            _ls(2),
            _c(0),
            _ls(3),
            _c(0),
            _ls(4),
            _loop(
                [
                    _lg(4),
                    _lg(0),
                    _op("i32_lt_s"),
                    _if_else(
                        [
                            _lg(2),
                            _lg(4),
                            _op("i32_add"),
                            _ls(2),
                            _lg(4),
                            _c(1),
                            _op("i32_add"),
                            _ls(4),
                            _c(1),
                            _br_if(1),
                        ],
                        [],
                    ),
                ]
            ),
            _c(0),
            _ls(4),
            _loop(
                [
                    _lg(4),
                    _lg(0),
                    _op("i32_lt_s"),
                    _if_else(
                        [
                            _lg(4),
                            _lg(1),
                            _op("i32_add"),
                            _lg(2),
                            _op("i32_ge_s"),
                            _if_else([_lg(3), _c(1), _op("i32_add"), _ls(3)], []),
                            _lg(4),
                            _c(1),
                            _op("i32_add"),
                            _ls(4),
                            _c(1),
                            _br_if(1),
                        ],
                        [],
                    ),
                ]
            ),
            _lg(3),
            _op("return"),
        ],
    )


def _build_short_nested_2d_count() -> dict[str, Any]:
    # Compact bounded nested (i, j) loop counting pairs with i + j >= threshold.
    return _make_module_v2(
        params=["i32", "i32", "i32"],  # 0: rows, 1: cols, 2: threshold
        locals_=["i32", "i32", "i32"],  # 3: acc, 4: i, 5: j
        result_type="i32",
        body=[
            _c(0),
            _ls(3),
            _c(0),
            _ls(4),
            _loop(
                [
                    _lg(4),
                    _lg(0),
                    _op("i32_lt_s"),
                    _if_else(
                        [
                            _c(0),
                            _ls(5),
                            _loop(
                                [
                                    _lg(5),
                                    _lg(1),
                                    _op("i32_lt_s"),
                                    _if_else(
                                        [
                                            _lg(4),
                                            _lg(5),
                                            _op("i32_add"),
                                            _lg(2),
                                            _op("i32_ge_s"),
                                            _if_else([_lg(3), _c(1), _op("i32_add"), _ls(3)], []),
                                            _lg(5),
                                            _c(1),
                                            _op("i32_add"),
                                            _ls(5),
                                            _c(1),
                                            _br_if(1),
                                        ],
                                        [],
                                    ),
                                ]
                            ),
                            _lg(4),
                            _c(1),
                            _op("i32_add"),
                            _ls(4),
                            _c(1),
                            _br_if(1),
                        ],
                        [],
                    ),
                ]
            ),
            _lg(3),
            _op("return"),
        ],
    )


def build_phase2_loop_matrix() -> list[dict[str, Any]]:
    """Build the 2×2 Phase 2B CPU loop matrix.

    Crosses ``length_bucket in ("short", "long")`` × ``loop_structure in ("single_loop", "multi_loop")``
    while explicitly separating ``"sequential_2pass"`` from ``"nested_2d"`` inside ``multi_loop``.
    """
    short_single_mod = _build_short_single_count_gt()
    short_mem_mod = build_conditional_accumulation_ir(
        bound=512,
        predicate="gt",
        update="sum",
        return_slot="acc",
        use_memory=True,
        memory_pages=1,
    )
    long_single_mod = build_conditional_accumulation_ir(
        bound=512,
        predicate="ge",
        update="weighted_sum",
        weight=3,
        return_slot="acc_or_zero",
        use_memory=True,
        memory_pages=1,
        inplace_clamp_max=100,
    )
    # Single-loop long pure kernel: bounded banded accumulation with two branches
    # For i in [0, min(max(n, 0), 512)): if i >= hi -> acc += i * 2 + 1; elif i >= lo -> acc += i;
    # returns max(acc, 0). Single loop, genuinely >= 64 tokens and <= 160 tokens.
    long_single_pure_mod = _make_module_v2(
        params=["i32", "i32", "i32"],  # 0: n, 1: lo, 2: hi
        locals_=["i32", "i32", "i32"],  # 3: acc, 4: i, 5: lim
        result_type="i32",
        body=[
            _c(0),
            _ls(3),
            _c(0),
            _ls(4),
            *_guarded_bound_emit(bound_local=0, max_bound=512, target_local=5),
            _loop(
                [
                    _lg(4),
                    _lg(5),
                    _op("i32_lt_s"),
                    _if_else(
                        [
                            _lg(4),
                            _lg(2),
                            _op("i32_ge_s"),
                            _if_else(
                                [
                                    _lg(3),
                                    _lg(4),
                                    _c(2),
                                    _op("i32_mul"),
                                    _c(1),
                                    _op("i32_add"),
                                    _op("i32_add"),
                                    _ls(3),
                                ],
                                [
                                    _lg(4),
                                    _lg(1),
                                    _op("i32_ge_s"),
                                    _if_else(
                                        [_lg(3), _lg(4), _op("i32_add"), _ls(3)],
                                        [_lg(3), _c(1), _op("i32_add"), _ls(3)],
                                    ),
                                ],
                            ),
                            _lg(4),
                            _c(1),
                            _op("i32_add"),
                            _ls(4),
                            _c(1),
                            _br_if(1),
                        ],
                        [],
                    ),
                ]
            ),
            *_emit_return_slot(3, "acc_or_zero", 1),
        ],
    )
    short_two_pass_mod = _build_short_two_pass_max_count()
    long_two_pass_mod = build_two_pass_reduction_ir(
        bound=256,
        pass1="sum",
        pass2="sum_gt_avg",
        return_slot="acc",
        use_memory=True,
        memory_pages=1,
    )
    short_nested_mod = _build_short_nested_2d_count()
    long_nested_mod = build_bounded_nested_loop_ir(
        bound=64,
        predicate="gt",
        update="sum",
        return_slot="acc_or_zero",
        use_memory=True,
        memory_pages=1,
    )

    items: list[dict[str, Any]] = [
        {
            "task_id": "p2b_short_single_count_gt",
            "structure_group": "grp_single_threshold_count",
            "length_bucket": "short",
            "loop_structure": "single_loop",
            "multi_loop_kind": "none",
            "prompt": "Count integers i in [0, n) strictly greater than threshold.",
            "module": short_single_mod,
            "param_types": ["i32", "i32"],
            "result_type": "i32",
            "has_memory": False,
            "contract": TaskRoleContract(
                task_id="p2b_short_single_count_gt",
                params=(
                    ArgRoleSpec("n", "i32", "count", unit="elements", signedness="signed"),
                    ArgRoleSpec("threshold", "i32", "threshold", unit="index", signedness="signed"),
                ),
                result_type="i32",
                rounding="none",
                overflow="wrap_i32",
                effect_class="pure",
            ),
            "cases": [
                {"args": [0, 0], "expect": 0},
                {"args": [-5, -10], "expect": 0},
                {"args": [1, 0], "expect": 0},
                {"args": [1, -1], "expect": 1},
                {"args": [10, 3], "expect": 6},
                {"args": [5, 2147483647], "expect": 0},
                {"args": [5, -2147483648], "expect": 5},
            ],
        },
        {
            "task_id": "p2b_short_single_mem_sum_gt",
            "structure_group": "grp_single_mem_slice_sum",
            "length_bucket": "short",
            "loop_structure": "single_loop",
            "multi_loop_kind": "none",
            "prompt": "Sum unsigned bytes in memory[ptr..ptr+len] strictly greater than threshold.",
            "module": short_mem_mod,
            "param_types": ["i32", "i32", "i32"],
            "result_type": "i32",
            "has_memory": True,
            "contract": TaskRoleContract(
                task_id="p2b_short_single_mem_sum_gt",
                params=(
                    ArgRoleSpec(
                        "ptr",
                        "i32",
                        "slice_ptr",
                        unit="bytes",
                        signedness="unsigned",
                        memory_layout="u8_contiguous",
                    ),
                    ArgRoleSpec("len", "i32", "slice_len", unit="bytes", signedness="signed"),
                    ArgRoleSpec(
                        "threshold", "i32", "threshold", unit="byte_value", signedness="signed"
                    ),
                ),
                result_type="i32",
                rounding="none",
                overflow="wrap_i32",
                effect_class="memory_read",
            ),
            "cases": [
                {"args": [0, 0, 10], "memory_hex": "ff010203", "expect": 0},
                {"args": [2, 1, 5], "memory_hex": "aaaa0aff", "expect": 10},
                {"args": [2, 4, 10], "memory_hex": "dead050c1402beef", "expect": 32},
                {"args": [0, -3, 0], "memory_hex": "010203", "expect": 0},
                {"args": [0, 3, -2147483648], "memory_hex": "010203", "expect": 6},
                {"args": [0, 3, 2147483647], "memory_hex": "ffffff", "expect": 0},
            ],
        },
        {
            "task_id": "p2b_long_single_mem_clamp_weighted",
            "structure_group": "grp_single_mem_clamp_weighted",
            "length_bucket": "long",
            "loop_structure": "single_loop",
            "multi_loop_kind": "none",
            "prompt": "Clamp bytes in memory[ptr..ptr+len] in-place to 100 and return 3x sum of bytes >= threshold (floored at 0).",
            "module": long_single_mod,
            "param_types": ["i32", "i32", "i32"],
            "result_type": "i32",
            "has_memory": True,
            "contract": TaskRoleContract(
                task_id="p2b_long_single_mem_clamp_weighted",
                params=(
                    ArgRoleSpec(
                        "ptr",
                        "i32",
                        "slice_ptr",
                        unit="bytes",
                        signedness="unsigned",
                        memory_layout="u8_contiguous",
                    ),
                    ArgRoleSpec("len", "i32", "slice_len", unit="bytes", signedness="signed"),
                    ArgRoleSpec(
                        "threshold", "i32", "threshold", unit="byte_value", signedness="signed"
                    ),
                ),
                result_type="i32",
                rounding="none",
                overflow="wrap_i32",
                effect_class="memory_read_write",
            ),
            "cases": [
                {
                    "args": [2, 0, 50],
                    "memory_hex": "aabbccddeeff",
                    "read_memory_offset": 0,
                    "read_memory_len": 6,
                    "expect_memory_hex": "aabbccddeeff",
                    "expect": 0,
                },
                {
                    "args": [2, 1, 50],
                    "memory_hex": "aa55c8ff",
                    "read_memory_offset": 0,
                    "read_memory_len": 4,
                    "expect_memory_hex": "aa5564ff",
                    "expect": 300,
                },
                {
                    "args": [2, 4, 50],
                    "memory_hex": "dead32785afa0abeef",
                    "read_memory_offset": 0,
                    "read_memory_len": 9,
                    "expect_memory_hex": "dead32645a640abeef",
                    "expect": 1020,
                },
            ],
        },
        {
            "task_id": "p2b_long_single_pure_banded",
            "structure_group": "grp_single_pure_banded",
            "length_bucket": "long",
            "loop_structure": "single_loop",
            "multi_loop_kind": "none",
            "prompt": "For i in [0, min(max(n,0),512)): add 2*i+1 if i>=hi, else i if i>=lo, else 1; return max(acc, 0).",
            "module": long_single_pure_mod,
            "param_types": ["i32", "i32", "i32"],
            "result_type": "i32",
            "has_memory": False,
            "contract": TaskRoleContract(
                task_id="p2b_long_single_pure_banded",
                params=(
                    ArgRoleSpec("n", "i32", "count", unit="elements", signedness="signed"),
                    ArgRoleSpec("lo", "i32", "lower_threshold", unit="index", signedness="signed"),
                    ArgRoleSpec("hi", "i32", "upper_threshold", unit="index", signedness="signed"),
                ),
                result_type="i32",
                rounding="none",
                overflow="wrap_i32",
                effect_class="pure",
            ),
            "cases": [
                {"args": [0, 2, 4], "expect": 0},
                {"args": [1, 0, 1], "expect": 0},
                {"args": [1, 0, 0], "expect": 1},
                {"args": [6, 2, 4], "expect": 27},
                {"args": [-10, 0, 0], "expect": 0},
                {"args": [2147483647, 511, 512], "expect": 1022},
            ],
        },
        {
            "task_id": "p2b_short_multi_seq2pass_count",
            "structure_group": "grp_multi_seq2pass_threshold",
            "length_bucket": "short",
            "loop_structure": "multi_loop",
            "multi_loop_kind": "sequential_2pass",
            "prompt": "First sum i in [0, n); then count i in [0, n) where i + bias >= sum.",
            "module": short_two_pass_mod,
            "param_types": ["i32", "i32"],
            "result_type": "i32",
            "has_memory": False,
            "contract": TaskRoleContract(
                task_id="p2b_short_multi_seq2pass_count",
                params=(
                    ArgRoleSpec("n", "i32", "count", unit="elements", signedness="signed"),
                    ArgRoleSpec("bias", "i32", "offset", unit="index", signedness="signed"),
                ),
                result_type="i32",
                rounding="none",
                overflow="wrap_i32",
                effect_class="pure",
            ),
            "cases": [
                {"args": [0, 10], "expect": 0},
                {"args": [1, 0], "expect": 1},
                {"args": [5, 8], "expect": 3},
                {"args": [5, 100], "expect": 5},
                {"args": [5, -2147483648], "expect": 0},
            ],
        },
        {
            "task_id": "p2b_long_multi_seq2pass_above_avg",
            "structure_group": "grp_multi_seq2pass_above_avg",
            "length_bucket": "long",
            "loop_structure": "multi_loop",
            "multi_loop_kind": "sequential_2pass",
            "prompt": "Two-pass scan over memory[ptr..ptr+len]: compute truncating integer average, then sum bytes strictly greater than average.",
            "module": long_two_pass_mod,
            "param_types": ["i32", "i32"],
            "result_type": "i32",
            "has_memory": True,
            "contract": TaskRoleContract(
                task_id="p2b_long_multi_seq2pass_above_avg",
                params=(
                    ArgRoleSpec(
                        "ptr",
                        "i32",
                        "slice_ptr",
                        unit="bytes",
                        signedness="unsigned",
                        memory_layout="u8_contiguous",
                    ),
                    ArgRoleSpec("len", "i32", "slice_len", unit="bytes", signedness="signed"),
                ),
                result_type="i32",
                rounding="trunc_zero",
                overflow="wrap_i32",
                effect_class="memory_read",
            ),
            "cases": [
                {"args": [0, 0], "memory_hex": "0a141e", "expect": 0},
                {"args": [1, 1], "memory_hex": "ff0aff", "expect": 0},
                {"args": [2, 4], "memory_hex": "dead0a141e28beef", "expect": 70},
                {"args": [0, -1], "memory_hex": "010203", "expect": 0},
                {"args": [0, 3], "memory_hex": "050505", "expect": 0},
            ],
        },
        {
            "task_id": "p2b_short_multi_nested2d_count",
            "structure_group": "grp_multi_nested2d_count",
            "length_bucket": "short",
            "loop_structure": "multi_loop",
            "multi_loop_kind": "nested_2d",
            "prompt": "Count pairs (i, j) with 0 <= i < rows, 0 <= j < cols such that i + j >= threshold.",
            "module": short_nested_mod,
            "param_types": ["i32", "i32", "i32"],
            "result_type": "i32",
            "has_memory": False,
            "contract": TaskRoleContract(
                task_id="p2b_short_multi_nested2d_count",
                params=(
                    ArgRoleSpec("rows", "i32", "outer_bound", unit="rows", signedness="signed"),
                    ArgRoleSpec("cols", "i32", "inner_bound", unit="cols", signedness="signed"),
                    ArgRoleSpec(
                        "threshold", "i32", "threshold", unit="index_sum", signedness="signed"
                    ),
                ),
                result_type="i32",
                rounding="none",
                overflow="wrap_i32",
                effect_class="pure",
            ),
            "cases": [
                {"args": [0, 5, 0], "expect": 0},
                {"args": [5, 0, 0], "expect": 0},
                {"args": [1, 1, 0], "expect": 1},
                {"args": [1, 1, 1], "expect": 0},
                {"args": [3, 4, 3], "expect": 6},
                {"args": [3, 4, -2147483648], "expect": 12},
            ],
        },
        {
            "task_id": "p2b_long_multi_nested2d_mem_sum",
            "structure_group": "grp_multi_nested2d_mem_sum",
            "length_bucket": "long",
            "loop_structure": "multi_loop",
            "multi_loop_kind": "nested_2d",
            "prompt": "Over bounded byte matrix memory[ptr + i*cols + j] (rows x cols <= 64x64), sum entries strictly greater than threshold.",
            "module": long_nested_mod,
            "param_types": ["i32", "i32", "i32", "i32"],
            "result_type": "i32",
            "has_memory": True,
            "contract": TaskRoleContract(
                task_id="p2b_long_multi_nested2d_mem_sum",
                params=(
                    ArgRoleSpec(
                        "ptr",
                        "i32",
                        "matrix_ptr",
                        unit="bytes",
                        signedness="unsigned",
                        memory_layout="u8_row_major",
                    ),
                    ArgRoleSpec("rows", "i32", "outer_bound", unit="rows", signedness="signed"),
                    ArgRoleSpec("cols", "i32", "inner_bound", unit="cols", signedness="signed"),
                    ArgRoleSpec(
                        "threshold", "i32", "threshold", unit="byte_value", signedness="signed"
                    ),
                ),
                result_type="i32",
                rounding="none",
                overflow="wrap_i32",
                effect_class="memory_read",
            ),
            "cases": [
                {"args": [0, 0, 3, 0], "memory_hex": "010203", "expect": 0},
                {"args": [1, 1, 1, 4], "memory_hex": "ff0aff", "expect": 10},
                {"args": [2, 2, 3, 5], "memory_hex": "dead010602080a03beef", "expect": 24},
                {"args": [0, -2, 3, 0], "memory_hex": "010203040506", "expect": 0},
                {"args": [0, 2, 2, 2147483647], "memory_hex": "ffffffff", "expect": 0},
            ],
        },
    ]

    for item in items:
        cap = _make_cap_check(item["module"])
        item["actual_ir_len"] = cap["actual_ir_len"]
        item["cap_check"] = cap
        expected_bucket = "short" if cap["actual_ir_len"] < SHORT_LONG_TOKEN_THRESHOLD else "long"
        if item["length_bucket"] != expected_bucket:
            raise AssertionError(
                f"Matrix item {item['task_id']} declared length_bucket={item['length_bucket']!r} "
                f"but actual_ir_len={cap['actual_ir_len']} maps to {expected_bucket!r} "
                f"(threshold={SHORT_LONG_TOKEN_THRESHOLD})"
            )

    return items
