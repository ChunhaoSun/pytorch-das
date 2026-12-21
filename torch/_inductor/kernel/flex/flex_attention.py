# mypy: allow-untyped-defs
"""Triton Implementation of the flex_attention Kernel"""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any, cast, TYPE_CHECKING

import sympy

import torch
from torch._inductor.virtualized import V
from torch.nn.attention.flex_attention import _Backend
from torch.utils._sympy.functions import FloorDiv, Mod

from ... import config, ir
from ...ir import ComputedBuffer, ExpandView, ExternKernel, FixedLayout, TensorBox
from ...lowering import empty, empty_strided, lowerings, register_lowering, to_dtype
from ...select_algorithm import (
    autotune_select_algorithm,
    SymbolicGridFn,
    TritonTemplate,
)
from ...utils import can_use_tma
from .common import (
    build_subgraph_buffer,
    create_indices_fake,
    create_num_blocks_fake_generator,
    create_placeholder,
    freeze_irnodes,
    get_fwd_subgraph_outputs,
    infer_dense_strides,
    load_flex_template,
    maybe_realize,
    realize_captures_for_cutedsl,
    set_head_dim_values,
    SubgraphResults,
)
from .flex_cpu import lower_cpu
from .flex_decoding import _use_flex_decoding, create_flex_decoding_kernel
from .flex_flash_attention import (
    _use_flex_flash_attention,
    _use_flex_flash_attention_backward,
    create_flex_flash_attention_backward_kernel,
    create_flex_flash_attention_kernel,
    has_unsupported_captured_scalars,
    is_trivial_mask_graph,
    is_trivial_score_graph,
)


if TYPE_CHECKING:
    from ...template_heuristics.triton import FlexBwDConfig, FlexConfig


log = logging.getLogger(__name__)
aten = torch.ops.aten
prims = torch.ops.prims
Expr = sympy.Expr


def _sanitize_kernel_options_for_triton(
    kernel_options: dict[str, Any],
) -> tuple[dict[str, Any], _Backend]:
    """We always strip quotes around str values, we only need this in lowering, so we pop it here
    to avoid passing to triton constexpr dict
    """
    sanitized = dict(kernel_options)
    backend = cast(_Backend, sanitized.pop("BACKEND", "AUTO"))
    return sanitized, backend


@SymbolicGridFn
def flex_attention_grid(batch_size, q_heads, num_queries, d_model, meta, *, cdiv):
    """How is this kernel parallelized?
    We create a grid of (ceil_div(n_queries, query_block_size), batch_size, num_heads)
    Each block is responsible for iterating over blocks of keys and values calculating
    the final attention output.
    """
    return (cdiv(num_queries, meta["BLOCK_M"]), batch_size, q_heads)


def get_float32_precision():
    if (
        (
            torch.backends.cuda.matmul.fp32_precision == "ieee"
            if torch.backends.cuda.matmul.fp32_precision != "none"
            else torch.get_float32_matmul_precision() == "highest"
        )
        or torch.version.hip
        or torch.mtia.is_available()
    ):
        return "'ieee'"
    else:
        return "'tf32'"


flex_attention_template = TritonTemplate(
    name="flex_attention",
    grid=flex_attention_grid,
    source=load_flex_template("flex_attention")
    + load_flex_template("utilities")
    + load_flex_template("common"),
    always_freeze_layout=True,
)


@register_lowering(torch.ops.higher_order.flex_attention, type_promotion_kind=None)
def flex_attention(
    query,
    key,
    value,
    subgraph,
    block_mask,
    scale,
    kernel_options: dict[str, Any],
    score_mod_other_buffers,
    mask_mod_other_buffers,
):
    """The main lowering for the flex_attention hop
    This can currently lower to one of 4 templates:
    1. Base Triton Template
    2. Flex Decode Triton Template
    3. Cpu specific CPP template
    4. MPS specific Metal template
    """
    if query.get_device().type == "cpu":
        return lower_cpu(
            query,
            key,
            value,
            subgraph,
            block_mask,
            scale,
            kernel_options,
            score_mod_other_buffers,
            mask_mod_other_buffers,
        )
    if query.get_device().type == "mps":
        from .flex_mps import lower_mps

        return lower_mps(
            query,
            key,
            value,
            subgraph,
            block_mask,
            scale,
            kernel_options,
            score_mod_other_buffers,
            mask_mod_other_buffers,
        )
    # below is cuda path if device is not cpu or mps
    # tl.dot does not support embedding size less than 16
    small_dqk = V.graph.sizevars.evaluate_expr(sympy.Lt(query.get_size()[-1], 16))
    small_dv = V.graph.sizevars.evaluate_expr(sympy.Lt(value.get_size()[-1], 16))
    if small_dqk or small_dv:
        raise NotImplementedError(
            f"NYI: embedding dimension of the query, key, and value must be "
            f"at least 16 but got E={query.get_size()[-1]} and Ev={value.get_size()[-1]}"
        )

    (
        _,  # q_length
        _,  # kv_length
        kv_num_blocks,
        kv_indices,
        full_kv_num_blocks,
        full_kv_indices,
        q_num_blocks,
        q_indices,
        full_q_num_blocks,
        full_q_indices,
        _,  # dq_write_order (backward-only)
        _,  # dq_write_order_full (backward-only)
        _,  # dq_kv_order (backward-only)
        _,  # dq_kv_order_spt (backward-only)
        SPARSE_Q_BLOCK_SIZE,
        SPARSE_KV_BLOCK_SIZE,
        mask_graph,
    ) = block_mask

    kernel_options, backend = _sanitize_kernel_options_for_triton(kernel_options)
    use_hip_optimization, qsa_inputs = _select_hip_optimization(
        query,
        key,
        value,
        block_mask,
        scale,
        backend,
        kernel_options,
        subgraph,
        score_mod_other_buffers,
        mask_mod_other_buffers,
    )
    if qsa_inputs is not None:
        out, lse = _call_qsa_gluon(
            "gluon_forward",
            query,
            key,
            value,
            *qsa_inputs[:_QSA_FORWARD_INPUT_COUNT],
            float(scale),
        )
        max_scores = empty_strided(
            query.get_size()[:-1], None, dtype=torch.float32, device=query.get_device()
        )
        return out, lse, max_scores

    # Early check for FLASH backend: detect unsupported captured scalars before
    # building subgraph buffers (which can trigger unbacked_bindings errors)
    if backend == "FLASH":
        if has_unsupported_captured_scalars(
            score_mod_other_buffers, mask_mod_other_buffers
        ):
            raise RuntimeError(
                "BACKEND='FLASH' but flash attention cannot be used: "
                "NYI: score_mod or mask_mod captures a dynamic scalar (SymInt/SymFloat). "
                "The FLASH backend cannot inline symbolic values into the CuteDSL template. "
                "Workarounds: use BACKEND='TRITON', compile with dynamic=False, or pass the "
                "value as a tensor on device instead of capturing a Python scalar."
            )

    if backend == "FLASH":
        score_mod_other_buffers = realize_captures_for_cutedsl(score_mod_other_buffers)
        mask_mod_other_buffers = realize_captures_for_cutedsl(mask_mod_other_buffers)

    placeholder_inps = [
        create_placeholder(name, dtype, query.get_device())
        for name, dtype in [
            ("score", query.get_dtype()),
            ("b", torch.int32),
            ("h", torch.int32),
            ("m", torch.int32),
            ("n", torch.int32),
        ]
    ]
    subgraph_buffer = build_subgraph_buffer(
        placeholder_inps + list(score_mod_other_buffers), subgraph
    )
    freeze_irnodes(subgraph_buffer)

    mask_graph_placeholder_inps = [
        create_placeholder(name, dtype, query.get_device())
        for name, dtype in [
            ("b", torch.int32),
            ("h", torch.int32),
            ("m", torch.int32),
            ("n", torch.int32),
        ]
    ]
    mask_graph_buffer = build_subgraph_buffer(
        mask_graph_placeholder_inps + list(mask_mod_other_buffers), mask_graph
    )
    freeze_irnodes(mask_graph_buffer)
    # Mark symbols in custom kernel options as static shapes and add guards.
    kernel_options = {
        k: V.graph.sizevars.guard_int(v) if isinstance(v, sympy.Symbol) else v
        for k, v in kernel_options.items()
    }
    kernel_options.setdefault("FLOAT32_PRECISION", get_float32_precision())
    enable_gqa = V.graph.sizevars.evaluate_expr(
        sympy.Ne(query.get_size()[1], key.get_size()[1]),
    )

    can_use_decode = _use_flex_decoding(
        query, kv_indices, value, kernel_options, enable_gqa
    )
    use_decode = (backend == "TRITON_DECODE") or (backend == "AUTO" and can_use_decode)

    if backend == "TRITON_DECODE" and not can_use_decode:
        raise RuntimeError(
            "BACKEND='TRITON_DECODE' was specified but flex_decoding cannot be used for this input. "
            "flex_decoding is only available for short sequence lengths with specific configurations."
        )

    if use_decode:
        return create_flex_decoding_kernel(
            query,
            key,
            value,
            block_mask,
            scale,
            kernel_options,
            subgraph_buffer,
            mask_graph_buffer,
            score_mod_other_buffers,
            mask_mod_other_buffers,
        )

    (
        query,
        key,
        value,
        kv_num_blocks,
        kv_indices,
        full_kv_num_blocks,
        full_kv_indices,
        q_num_blocks,
        q_indices,
        full_q_num_blocks,
        full_q_indices,
    ) = maybe_realize(
        [
            query,
            key,
            value,
            kv_num_blocks,
            kv_indices,
            full_kv_num_blocks,
            full_kv_indices,
            q_num_blocks,
            q_indices,
            full_q_num_blocks,
            full_q_indices,
        ]
    )

    if _use_flex_flash_attention(
        subgraph,
        mask_graph,
        kernel_options,
        num_score_mod_placeholders=len(placeholder_inps),
        backend=backend,
    ):
        return create_flex_flash_attention_kernel(
            query,
            key,
            value,
            block_mask,
            scale,
            kernel_options,
            subgraph_buffer,
            mask_graph_buffer,
            score_mod_other_buffers,
            mask_mod_other_buffers,
            kv_num_blocks,
            kv_indices,
            full_kv_num_blocks,
            full_kv_indices,
            SPARSE_Q_BLOCK_SIZE,
            SPARSE_KV_BLOCK_SIZE,
            mask_graph=mask_graph,
            subgraph=subgraph,
        )

    score_mod_other_buffers = maybe_realize(score_mod_other_buffers)
    mask_mod_other_buffers = maybe_realize(mask_mod_other_buffers)

    freeze_irnodes(score_mod_other_buffers)
    freeze_irnodes(mask_mod_other_buffers)

    Bq, Hq, seq_len_q, qk_head_dim = query.get_size()
    Bkv, Hkv, seq_len_kv, v_head_dim = value.get_size()
    assert V.graph.sizevars.evaluate_expr(sympy.Eq(Bq, Bkv) | sympy.Eq(Bkv, 1)), (
        f"Bq and Bkv must broadcastable. Got Bq={Bq} and Bkv={Bkv}"
    )
    assert V.graph.sizevars.evaluate_expr(sympy.Gt(seq_len_q, 0)), (
        "Query length must be greater than 0"
    )
    assert V.graph.sizevars.evaluate_expr(sympy.Gt(seq_len_kv, 0)), (
        "Key length must be greater than 0"
    )

    B = Bq

    kernel_options.setdefault(
        "IS_DIVISIBLE",
        _are_seq_lens_aligned(seq_len_q, seq_len_kv, use_hip_optimization),
    )

    # NB it is okay that the v_head_dim is different
    # We are using these to match fill order of the output.
    q_strides = query.get_stride()
    # Construct output layout with strides matching the query.
    out_size = [B, Hq, seq_len_q, v_head_dim]
    out_strides = infer_dense_strides(out_size, q_strides)

    layout = FixedLayout(
        query.get_device(),
        query.get_dtype(),
        [B, Hq, seq_len_q, v_head_dim],
        stride=[sympy.sympify(s) for s in out_strides],
    )
    # see NOTE:[TritonTemplates with multiple outputs]
    logsumexp_shape = [B, Hq, seq_len_q]
    logsumexp = empty_strided(
        logsumexp_shape,
        None,
        dtype=torch.float32,  # The logsumexp is always stored in fp32 regardless of the input dtype
        device=query.get_device(),
    )
    max_scores = empty_strided(
        logsumexp_shape,  # Same shape as logsumexp
        None,
        dtype=torch.float32,  # The max scores are always stored in fp32 regardless of the input dtype
        device=query.get_device(),
    )
    kernel_options.setdefault("SM_SCALE", scale)

    # Determine GQA broadcast factor.
    gqa_shared_heads = FloorDiv(Hq, Hkv)
    kernel_options.setdefault("GQA_SHARED_HEADS", gqa_shared_heads)

    # Inside of Triton kernel, only apply partial masking if partial blocks are computed.
    # full_kv_num_blocks is None if partial blocks are not computed
    has_full_blocks = full_kv_num_blocks is not None
    kernel_options.setdefault("HAS_FULL_BLOCKS", has_full_blocks)
    if not has_full_blocks:
        full_kv_num_blocks, full_kv_indices = (
            empty(0, device=query.get_device()) for _ in range(2)
        )

    set_head_dim_values(kernel_options, qk_head_dim, v_head_dim, V.graph.sizevars)

    choices: list[Any] = []

    dtype = query.get_dtype()
    head_dim = V.graph.sizevars.guard_int(query.get_size()[-1])
    if use_hip_optimization:
        from ...template_heuristics import triton

        kernel_options["FLEX_HIP_BF16"] = True
        kernel_options["FLEX_ALIGNED_FWD"] = kernel_options["IS_DIVISIBLE"]
        props = torch.cuda.get_device_properties(query.get_device())
        # Reduce each tile immediately to lower register pressure on gfx936.
        if (
            head_dim == 128
            and kernel_options.get("BLOCK_M", 64) == 64
            and kernel_options.get("BLOCK_N", 64) == 64
            and V.graph.sizevars.statically_known_equals(seq_len_q, seq_len_kv)
            and props.gcnArchName.split(":")[0] == "gfx936"
        ):
            kernel_options["FLEX_DEFER_SUM"] = False
        configs = [
            triton.FlexConfig(
                block_m=64,
                block_n=32 if head_dim > 128 else 64,
                num_stages=1,
                num_warps=4,
            )
        ]
    else:
        configs: list[FlexConfig] = V.choices.get_flex_attention_fwd_configs(
            head_dim, dtype, query.get_device().type
        )

    # Mark SPARSE_KV_BLOCK_SIZE & SPARSE_Q_BLOCK_SIZE as static shapes and add guards.
    SPARSE_KV_BLOCK_SIZE = V.graph.sizevars.guard_int(SPARSE_KV_BLOCK_SIZE)
    SPARSE_Q_BLOCK_SIZE = V.graph.sizevars.guard_int(SPARSE_Q_BLOCK_SIZE)

    # Note, we don't need to pass in the captured buffers explicitly
    # because they're implicitly added by the score_mod function
    # We do need to explicitly pass it in for autotuning though.
    original_kernel_options = kernel_options.copy()
    # Default config for warp specialization
    num_consumer_groups, num_buffers_warp_spec = 0, 0

    for conf in configs:
        cur_kernel_options = original_kernel_options.copy()
        # Performance tuning
        # Triton parameters
        # Remove prefix for forward kernels options and delete backward kernel options.
        for k in list(cur_kernel_options.keys()):
            if k.startswith("fwd_"):
                v = cur_kernel_options.pop(k)
                cur_kernel_options[k[4:]] = v
            if k.startswith("bwd_"):
                cur_kernel_options.pop(k)
        cur_kernel_options.setdefault("num_stages", conf.num_stages)
        cur_kernel_options.setdefault("num_warps", conf.num_warps)
        if cur_kernel_options.get("num_consumer_groups", False):
            cur_kernel_options.setdefault("num_consumer_groups", num_consumer_groups)
            cur_kernel_options.setdefault(
                "num_buffers_warp_spec", num_buffers_warp_spec
            )

        # Intel GPU enables TMA by default
        cur_kernel_options.setdefault("USE_TMA", bool(torch.xpu.is_available()))

        if cur_kernel_options["USE_TMA"] and not can_use_tma(query, key, value):
            cur_kernel_options["USE_TMA"] = False

        cur_kernel_options.setdefault("BLOCK_M", conf.block_m)
        cur_kernel_options.setdefault("BLOCK_N", conf.block_n)
        # Blocksparse options
        cur_kernel_options.setdefault("SPARSE_Q_BLOCK_SIZE", SPARSE_Q_BLOCK_SIZE)
        cur_kernel_options.setdefault("SPARSE_KV_BLOCK_SIZE", SPARSE_KV_BLOCK_SIZE)

        if (
            cur_kernel_options["SPARSE_KV_BLOCK_SIZE"] % cur_kernel_options["BLOCK_N"]
            != 0
            or cur_kernel_options["SPARSE_Q_BLOCK_SIZE"] % cur_kernel_options["BLOCK_M"]
            != 0
        ):
            if len(configs) == 1:
                raise ValueError(
                    f"Q and KV block size must be divisible by BLOCK_M and BLOCK_N. We "
                    f"got Q_BLOCK_SIZE={cur_kernel_options['SPARSE_Q_BLOCK_SIZE']} and "
                    f"KV_BLOCK_SIZE={cur_kernel_options['SPARSE_KV_BLOCK_SIZE']}."
                )
            continue

        # ROCm specific kernargs
        for attrib in ["kpack", "matrix_instr_nonkdim", "waves_per_eu"]:
            if hasattr(conf, attrib):
                cur_kernel_options[attrib] = getattr(conf, attrib)

        error = flex_attention_template.maybe_append_choice(
            choices=choices,
            input_nodes=[
                query,
                key,
                value,
                logsumexp,
                max_scores,
                kv_num_blocks,
                kv_indices,
                full_kv_num_blocks,
                full_kv_indices,
            ],
            layout=layout,
            subgraphs=[
                subgraph_buffer,
                mask_graph_buffer,
            ],
            mutated_inputs=[
                logsumexp,
                max_scores,
            ],
            call_sizes=query.get_size(),
            **cur_kernel_options,
        )
        if error is not None and len(configs) == 1:
            raise error
    inputs_for_autotuning = (
        [
            query,
            key,
            value,
            logsumexp,
            max_scores,
            kv_num_blocks,
            kv_indices,
            full_kv_num_blocks,
            full_kv_indices,
        ]
        + list(score_mod_other_buffers)
        + list(mask_mod_other_buffers)
    )
    input_gen_fns = {
        5: create_num_blocks_fake_generator(kv_indices),
        6: create_indices_fake,
        7: create_num_blocks_fake_generator(full_kv_indices),
        8: create_indices_fake,
    }

    out, _ = autotune_select_algorithm(
        "flex_attention",
        choices,
        # Need to filter out symbols since there is an invariant
        # that all input_nodes are of type IRNode
        [x for x in inputs_for_autotuning if isinstance(x, torch._inductor.ir.IRNode)],
        layout,
        input_gen_fns=input_gen_fns,
    )

    # need subgraph inputs and outputs to analyze all symints used in flex attention
    out.data.data.subgraph_inps = list(score_mod_other_buffers) + list(
        mask_mod_other_buffers
    )
    out.data.data.subgraph_outs = get_fwd_subgraph_outputs(
        subgraph_buffer, mask_graph_buffer
    )

    return (out, logsumexp, max_scores)


# ---------------------------- Backward HOP Implementation ----------------------------


@SymbolicGridFn
def flex_attention_backward_grid(
    batch_size, q_heads, num_queries, d_model, kv_heads, num_key_value, meta, *, cdiv
):
    """How is this kernel parallelized?
    We create a grid of (ceil_div(n_queries, query_block_size) * heads_ratio + ceil_div(n_kv, kv_block_size), batch_size, kv_heads)
    Currently this is only parallelizing over batch* kv_heads, but we can, and want to
    parallelize over ceil_div(q_heads//kv_heads * num_key_value, key_value_block_size).
    To do this will either require atomic updates to some grad values or to have a two pass kernel design.
    """
    return (
        cdiv(num_queries, meta["BLOCK_M2"]) * (q_heads // kv_heads)
        + cdiv(num_key_value, meta["BLOCK_N1"]),
        batch_size,
        kv_heads,
    )


flex_attention_backward_template = TritonTemplate(
    name="flex_attention_backward",
    grid=flex_attention_backward_grid,
    source=load_flex_template("flex_backwards") + load_flex_template("utilities"),
    always_freeze_layout=True,
)


def validate_joint_graph(joint_graph: torch.fx.Graph):
    """We do some pre lowering graph checks in order to raise nicer error messages"""
    for node in joint_graph.nodes:
        if (
            node.op == "call_function"
            and node.target is torch.ops.flex_lib.zeros_and_scatter.default
        ):
            for user in node.users:
                if user.op != "output":
                    raise NotImplementedError(
                        "Using multiple indexing operations on the same tensor that requires gradients "
                        "in a score_mod function is not currently supported. "
                        "This typically happens when indexing the same tensor multiple times, like:\n\n"
                        "    def score_mod(score, b, h, q_idx, kv_idx):\n"
                        "        return score + bias[q_idx] + bias[kv_idx]  # bias used twice!\n\n"
                        "A valid workaround is to clone() the tensors that will be indexed multiple times. For example:\n\n"
                        "    bias1 = bias.clone()\n"
                        "    def score_mod(score, b, h, q_idx, kv_idx):\n"
                        "        return score + bias[q_idx] + bias1[kv_idx]\n\n"
                        "Note that this solution will use additional memory."
                    )
    return


@dataclass(frozen=True)
class JointOutputResult:
    """Results from processing joint outputs."""

    grad_input: ComputedBuffer
    captured_grads_compute: list[ComputedBuffer]
    captured_grads: list[TensorBox | None]
    mutated_grads: list[TensorBox]


def process_joint_outputs(
    all_joint_outputs: SubgraphResults, num_placeholders: int
) -> JointOutputResult:
    """Process joint outputs and extract various buffers needed for lowering

    Args:
        all_joint_outputs: List of all the outputs from build_subgraphs
        num_placeholders: The number of placeholder inputs, used to skip over unused backward compute buffers

    Returns:
        JointOutputResult containing processed buffers and gradients
    """
    assert isinstance(all_joint_outputs, list)
    assert all_joint_outputs[0] is not None, (
        "joint_subgraph_buffer is None - this is a bug!"
    )

    joint_buffer = all_joint_outputs[0]
    other_grads = all_joint_outputs[num_placeholders - 1 :]

    # outer_grads has the structure: Len(other_buffer_grads) if buffer doesn't require grad than it will be None
    # We only grab the buffers that require grad for inlining into kernel
    grads_compute = [buf for buf in other_grads if buf is not None]

    def get_out(buf):
        if buf is None:
            return None
        assert isinstance(buf, ComputedBuffer)
        assert buf.name is not None
        return TensorBox.create(V.graph.get_buffer(buf.name))

    grads_out = [get_out(x) for x in other_grads]
    mutated_grads = [buf for buf in grads_out if buf is not None]

    return JointOutputResult(
        grad_input=joint_buffer,
        captured_grads_compute=grads_compute,
        captured_grads=grads_out,
        mutated_grads=mutated_grads,
    )


# TODO: We probably also need a layout constraint?
@register_lowering(
    torch.ops.higher_order.flex_attention_backward, type_promotion_kind=None
)
def flex_attention_backward(*args, **kwargs):
    """Lowering for the flex_attention_backward op in triton"""
    (
        query,
        key,
        value,
        out,
        logsumexp,
        grad_out,
        grad_logsumexp,
        fw_graph,
        joint_graph,
        block_mask,
        scale,
        kernel_options,
        score_mod_other_buffers,
        mask_mod_other_buffers,
    ) = args
    if query.get_device().type == "mps":
        raise NotImplementedError(
            "flex_attention backward is not yet supported on MPS. "
            "Use torch.no_grad() for inference."
        )
    (
        _,  # q_length
        _,  # kv_length
        kv_num_blocks,
        kv_indices,
        full_kv_num_blocks,
        full_kv_indices,
        q_num_blocks,
        q_indices,
        full_q_num_blocks,
        full_q_indices,
        dq_write_order,
        dq_write_order_full,
        dq_kv_order,
        dq_kv_order_spt,
        SPARSE_Q_BLOCK_SIZE,
        SPARSE_KV_BLOCK_SIZE,
        mask_graph,
    ) = block_mask

    (
        query,
        key,
        value,
        logsumexp,
        grad_out,
        kv_num_blocks,
        kv_indices,
        full_kv_num_blocks,
        full_kv_indices,
        q_num_blocks,
        q_indices,
        full_q_num_blocks,
        full_q_indices,
        dq_write_order,
        dq_write_order_full,
        dq_kv_order,
    ) = maybe_realize(
        [
            query,
            key,
            value,
            logsumexp,
            grad_out,
            kv_num_blocks,
            kv_indices,
            full_kv_num_blocks,
            full_kv_indices,
            q_num_blocks,
            q_indices,
            full_q_num_blocks,
            full_q_indices,
            dq_write_order,
            dq_write_order_full,
            dq_kv_order,
        ]
    )

    device = query.get_device()
    dtype = query.get_dtype()
    Bq, Hq, seq_len_q, qk_head_dim = query.get_size()
    Bkv, Hkv, seq_len_kv, v_head_dim = value.get_size()

    assert V.graph.sizevars.evaluate_expr(sympy.Eq(Bq, Bkv) | sympy.Eq(Bkv, 1)), (
        f"Bq and Bkv must broadcastable. Got Bq={Bq} and Bkv={Bkv}"
    )

    kernel_options, backend = _sanitize_kernel_options_for_triton(kernel_options)
    use_hip_optimization, qsa_inputs = _select_hip_optimization(
        query,
        key,
        value,
        block_mask,
        scale,
        backend,
        kernel_options,
        fw_graph,
        score_mod_other_buffers,
        mask_mod_other_buffers,
        grad_logsumexp,
    )
    if qsa_inputs is not None:
        dq, dk, dv = _call_qsa_gluon(
            "gluon_backward",
            query,
            key,
            value,
            out,
            logsumexp,
            grad_out,
            *qsa_inputs,
            float(scale),
        )
        return dq, dk, dv, ()

    if backend == "FLASH":
        score_mod_other_buffers = realize_captures_for_cutedsl(score_mod_other_buffers)
        mask_mod_other_buffers = realize_captures_for_cutedsl(mask_mod_other_buffers)

    # Add check for mixed dtypes
    if query.dtype != key.dtype or query.dtype != value.dtype:
        raise ValueError(
            f"Backward pass with mixed query, key, and value dtype is not supported, "
            f"got query.dtype={query.dtype}, key.dtype={key.dtype}, "
            f"and value.dtype={value.dtype}"
        )
    # Mark symbols in custom kernel options as static shapes and add guards.
    kernel_options = {
        k: V.graph.sizevars.guard_int(v) if isinstance(v, sympy.Symbol) else v
        for k, v in kernel_options.items()
    }
    kernel_options.setdefault("FLOAT32_PRECISION", get_float32_precision())
    kernel_options.setdefault("PRESCALE_QK", False)
    kernel_options.setdefault("ROWS_GUARANTEED_SAFE", False)
    kernel_options.setdefault("BLOCKS_ARE_CONTIGUOUS", False)
    kernel_options.setdefault("WRITE_DQ", True)
    kernel_options.setdefault(
        "IS_DIVISIBLE",
        _are_seq_lens_aligned(seq_len_q, seq_len_kv, use_hip_optimization),
    )

    fwd_placeholder_inps = [
        create_placeholder(name, dtype, device)
        for name, dtype in [
            ("score", dtype),
            ("b", torch.int32),
            ("h", torch.int32),
            ("m", torch.int32),
            ("n", torch.int32),
        ]
    ]
    fw_subgraph_buffer = build_subgraph_buffer(
        fwd_placeholder_inps + list(score_mod_other_buffers), fw_graph
    )
    freeze_irnodes(fw_subgraph_buffer)

    joint_placeholder_inps = fwd_placeholder_inps + [
        create_placeholder("grad_score_mod", dtype, device)
    ]
    # Sometimes we have weird unused nodes here
    joint_graph.graph_module.graph.eliminate_dead_code()

    # It is hard to raise nice errors for some joint graphs during subgraph lowering
    # This lets us do some checks before attempting to lower
    validate_joint_graph(joint_graph.graph_module.graph)

    all_joint_outputs = build_subgraph_buffer(
        joint_placeholder_inps + list(score_mod_other_buffers),
        joint_graph,
    )

    freeze_irnodes(all_joint_outputs)

    joint_outputs = process_joint_outputs(
        all_joint_outputs, len(joint_placeholder_inps)
    )

    mask_graph_placeholder_inps = [
        create_placeholder(name, dtype, query.get_device())
        for name, dtype in [
            ("b", torch.int32),
            ("h", torch.int32),
            ("m", torch.int32),
            ("n", torch.int32),
        ]
    ]
    mask_graph_buffer = build_subgraph_buffer(
        mask_graph_placeholder_inps + list(mask_mod_other_buffers), mask_graph
    )
    freeze_irnodes(mask_graph_buffer)

    if _use_flex_flash_attention_backward(
        fw_graph,
        mask_graph,
        backend=backend,
        joint_outputs=joint_outputs,
        score_mod_other_buffers=score_mod_other_buffers,
    ):
        needs_block_mask = not is_trivial_mask_graph(mask_graph.graph_module)

        # TODO: Implement dLSE support in flash-attention backward by folding
        # grad_logsumexp into the dPsum preprocess step.
        if grad_logsumexp is not None:
            raise NotImplementedError(
                "FLASH backend backward does not support differentiating through "
                "logsumexp (dLSE). This happens when the loss depends on the LSE "
                "output of flex_attention. "
                "Use BACKEND='TRITON' or avoid differentiating through logsumexp."
            )
        score_is_trivial = is_trivial_score_graph(fw_graph.graph_module)
        return create_flex_flash_attention_backward_kernel(
            query,
            key,
            value,
            out,
            logsumexp,
            grad_out,
            scale,
            kernel_options,
            SPARSE_Q_BLOCK_SIZE,
            SPARSE_KV_BLOCK_SIZE,
            fw_subgraph_buffer=None if score_is_trivial else fw_subgraph_buffer,
            joint_subgraph_buffer=None
            if score_is_trivial
            else joint_outputs.grad_input,
            score_mod_other_buffers=list(score_mod_other_buffers),
            mask_graph_buffer=mask_graph_buffer if needs_block_mask else None,
            q_num_blocks=q_num_blocks if needs_block_mask else None,
            q_indices=q_indices if needs_block_mask else None,
            full_q_num_blocks=full_q_num_blocks if needs_block_mask else None,
            full_q_indices=full_q_indices if needs_block_mask else None,
            dq_write_order=dq_write_order if needs_block_mask else None,
            dq_write_order_full=dq_write_order_full if needs_block_mask else None,
            dq_kv_order=dq_kv_order if needs_block_mask else None,
            dq_kv_order_spt=dq_kv_order_spt,
        )

    split_mqa_backward = (
        use_hip_optimization
        and not score_mod_other_buffers
        and V.graph.sizevars.guard_or_false(
            sympy.And(
                sympy.Eq(Hkv, 1),
                Hq > 1,
                sympy.Eq(Bq, Bkv),
                Bq * Hq * seq_len_kv * v_head_dim <= _MAX_MQA_SPLIT_ELEMENTS,
            )
        )
    )
    if split_mqa_backward:
        # Split work across Q heads without copying K/V.
        key, value = maybe_realize(
            [
                ExpandView.create(key, (Bkv, Hq, seq_len_kv, qk_head_dim)),
                ExpandView.create(value, (Bkv, Hq, seq_len_kv, v_head_dim)),
            ]
        )
        Hkv = Hq

    # Construct layout with stride order matching K
    key_size = [Bq, Hkv, seq_len_kv, qk_head_dim]
    key_strides = infer_dense_strides(key_size, key.get_stride())

    layout_broadcasted_k = FixedLayout(
        key.get_device(),
        key.get_dtype(),
        key_size,
        stride=[sympy.sympify(s) for s in key_strides],
    )

    # Create delta which will is needed for the bwd's kernel
    mul_delta = lowerings[aten.mul](out, grad_out)
    delta = lowerings[aten.sum](mul_delta, axis=-1)
    delta = lowerings[prims.convert_element_type](delta, torch.float32)
    if grad_logsumexp is not None:
        grad_lse_exp2 = lowerings[aten.mul](grad_logsumexp, 1 / math.log(2))
        grad_lse_exp2 = ExternKernel.require_contiguous(grad_lse_exp2)
        delta = lowerings[aten.sub](delta, grad_lse_exp2)
        delta = ExternKernel.require_contiguous(delta)
        delta, grad_lse_exp2 = maybe_realize([delta, grad_lse_exp2])
    else:
        delta = ExternKernel.require_contiguous(delta)
        (delta,) = maybe_realize([delta])

    # # see NOTE:[TritonTemplates with multiple outputs]
    query_size = [Bq, Hq, seq_len_q, qk_head_dim]
    grad_query_strides = infer_dense_strides(query_size, query.get_stride())
    grad_query = empty_strided(
        query_size,
        stride=[sympy.sympify(s) for s in grad_query_strides],
        dtype=query.get_dtype(),
        device=query.get_device(),
    )

    # Construct output layout with stride order matching value
    value_size = [Bq, Hkv, seq_len_kv, v_head_dim]
    value_strides = infer_dense_strides(value_size, value.get_stride())

    broadcasted_grad_value = empty_strided(
        value_size,
        stride=[sympy.sympify(s) for s in value_strides],
        dtype=value.get_dtype(),
        device=value.get_device(),
    )

    kernel_options.setdefault("SM_SCALE", scale)

    # Determine GQA factor
    gqa_shared_heads = FloorDiv(Hq, Hkv)
    kernel_options.setdefault("GQA_SHARED_HEADS", gqa_shared_heads)

    # Inside of Triton kernel, only apply partial masking if partial blocks are computed.
    # full_kv_num_blocks is torch.zeros([1, 1, 1]) if partial blocks are not computed.
    has_full_blocks = full_kv_num_blocks is not None
    kernel_options.setdefault("HAS_FULL_BLOCKS", has_full_blocks)
    if not has_full_blocks:
        full_kv_num_blocks, full_kv_indices, full_q_num_blocks, full_q_indices = (
            empty(0, device=query.get_device()) for _ in range(4)
        )

    set_head_dim_values(kernel_options, qk_head_dim, v_head_dim, V.graph.sizevars)

    SPARSE_Q_BLOCK_SIZE = V.graph.sizevars.guard_int(SPARSE_Q_BLOCK_SIZE)
    SPARSE_KV_BLOCK_SIZE = V.graph.sizevars.guard_int(SPARSE_KV_BLOCK_SIZE)

    choices: list[Any] = []

    dtype = query.get_dtype()
    head_dim = V.graph.sizevars.guard_int(query.get_size()[-1])
    if use_hip_optimization:
        from ...template_heuristics import triton

        kernel_options.update(FLEX_HIP_BF16=True, waves_per_eu=4, kpack=2)
        tile = 32 if head_dim > 128 else 64
        configs = [
            triton.FlexBwDConfig(
                block_m1=16,
                block_n1=tile,
                block_m2=tile,
                block_n2=tile // 2,
                num_stages=1,
                num_warps=4,
            )
        ]
    else:
        configs: list[FlexBwDConfig] = V.choices.get_flex_attention_bwd_configs(
            head_dim, dtype, query.get_device().type
        )

    # Default config for warp specialization
    num_consumer_groups, num_buffers_warp_spec = 0, 0

    original_kernel_options = kernel_options.copy()

    for conf in configs:
        if (
            SPARSE_KV_BLOCK_SIZE % conf.block_n1 != 0
            or SPARSE_Q_BLOCK_SIZE % conf.block_m1 != 0
            or SPARSE_KV_BLOCK_SIZE % conf.block_n2 != 0
            or SPARSE_Q_BLOCK_SIZE % conf.block_m2 != 0
        ):
            continue

        # Performance tuning
        # Triton heuristics
        cur_kernel_options = original_kernel_options.copy()
        # Remove prefix for backward kernels options and delete forward kernel options.
        for k in list(cur_kernel_options.keys()):
            if k.startswith("bwd_"):
                v = cur_kernel_options.pop(k)
                cur_kernel_options[k[4:]] = v
            if k.startswith("fwd_"):
                cur_kernel_options.pop(k)
        cur_kernel_options.setdefault("num_warps", conf.num_warps)
        cur_kernel_options.setdefault("num_stages", conf.num_stages)

        if cur_kernel_options.get("num_consumer_groups", False):
            cur_kernel_options.setdefault("num_consumer_groups", num_consumer_groups)
            cur_kernel_options.setdefault(
                "num_buffers_warp_spec", num_buffers_warp_spec
            )

        # Intel GPU enables TMA by default
        cur_kernel_options.setdefault("USE_TMA", bool(torch.xpu.is_available()))

        if cur_kernel_options["USE_TMA"] and not can_use_tma(query, key, value):
            cur_kernel_options["USE_TMA"] = False

        cur_kernel_options.setdefault("BLOCK_M1", conf.block_m1)
        cur_kernel_options.setdefault("BLOCK_N1", conf.block_n1)
        cur_kernel_options.setdefault("BLOCK_M2", conf.block_m2)
        cur_kernel_options.setdefault("BLOCK_N2", conf.block_n2)

        # Blocksparse options
        cur_kernel_options.setdefault("SPARSE_Q_BLOCK_SIZE", SPARSE_Q_BLOCK_SIZE)
        cur_kernel_options.setdefault("SPARSE_KV_BLOCK_SIZE", SPARSE_KV_BLOCK_SIZE)

        # ROCm specific kernargs
        for attrib in ["kpack", "matrix_instr_nonkdim", "waves_per_eu"]:
            if hasattr(conf, attrib):
                cur_kernel_options[attrib] = getattr(conf, attrib)

        if (
            use_hip_optimization
            and head_dim * cur_kernel_options["BLOCK_N1"] >= _WIDE_KV_TILE_ELEMENTS
        ):
            # Reduce wave occupancy to limit register spills on wide K/V tiles.
            cur_kernel_options["waves_per_eu"] = 3

        flex_attention_backward_template.maybe_append_choice(
            choices=choices,
            input_nodes=[
                query,
                key,
                value,
                logsumexp,
                delta,
                grad_out,
                grad_query,
                broadcasted_grad_value,
                kv_num_blocks,
                kv_indices,
                q_num_blocks,
                q_indices,
                full_kv_num_blocks,
                full_kv_indices,
                full_q_num_blocks,
                full_q_indices,
            ],
            layout=layout_broadcasted_k,  # We use store_output only for grad_key
            subgraphs=[
                fw_subgraph_buffer,
                joint_outputs.grad_input,
                mask_graph_buffer,
                joint_outputs.captured_grads_compute,
            ],
            mutated_inputs=[
                grad_query,
                broadcasted_grad_value,
                *joint_outputs.mutated_grads,
            ],
            call_sizes=query.get_size() + key.get_size()[1:3],
            **cur_kernel_options,
        )
    inputs_for_autotuning = (
        [
            query,
            key,
            value,
            logsumexp,
            delta,
            grad_out,
            grad_query,
            broadcasted_grad_value,
            kv_num_blocks,
            kv_indices,
            q_num_blocks,
            q_indices,
            full_kv_num_blocks,
            full_kv_indices,
            full_q_num_blocks,
            full_q_indices,
        ]
        + list(score_mod_other_buffers)
        + list(mask_mod_other_buffers)
        + joint_outputs.mutated_grads
    )
    input_gen_fns = {
        8: create_num_blocks_fake_generator(kv_indices),  # kv_num_blocks
        9: create_indices_fake,
        10: create_num_blocks_fake_generator(q_indices),  # q_num_blocks
        11: create_indices_fake,
        12: create_num_blocks_fake_generator(full_kv_indices),  # full_kv_num_blocks
        13: create_indices_fake,
        14: create_num_blocks_fake_generator(full_q_indices),  # full_q_num_blocks
        15: create_indices_fake,
    }

    broadcasted_grad_key, _ = autotune_select_algorithm(
        "flex_attention_backward",
        choices,
        [x for x in inputs_for_autotuning if isinstance(x, torch._inductor.ir.IRNode)],
        layout_broadcasted_k,
        input_gen_fns=input_gen_fns,
    )  # [Bq, Hkv, seq_len_kv, k_head_dim]

    # need subgraph inputs and outputs to analyze all symints used in flex attention
    broadcasted_grad_key.data.data.subgraph_inps = list(score_mod_other_buffers) + list(
        mask_mod_other_buffers
    )
    broadcasted_grad_key.data.data.subgraph_outs = get_bwd_subgraph_outputs(
        fw_subgraph_buffer, mask_graph_buffer, joint_outputs
    )

    if V.graph.sizevars.evaluate_expr(sympy.Eq(Bq, Bkv)):
        grad_key = broadcasted_grad_key
        grad_value = broadcasted_grad_value
    else:
        assert V.graph.sizevars.evaluate_expr(sympy.Gt(Bq, 1) & sympy.Eq(Bkv, 1)), (
            f"Bq and Bkv must broadcastable. "
            f"Got Bq={V.graph.sizevars.evaluate_expr(Bq)} "
            f"and Bkv={V.graph.sizevars.evaluate_expr(Bkv)}"
        )
        grad_key = lowerings[aten.sum](broadcasted_grad_key, axis=0, keepdims=True)
        grad_value = lowerings[aten.sum](broadcasted_grad_value, axis=0, keepdims=True)

    if split_mqa_backward:
        grad_key = lowerings[aten.sum](grad_key, axis=1, keepdims=True)
        grad_value = lowerings[aten.sum](grad_value, axis=1, keepdims=True)

    # Cast captured grads to match original buffer dtypes. Gradients are accumulated
    # in fp32 for precision, then cast to the original dtype (e.g., bf16) here.
    captured_grads = tuple(
        to_dtype(g, orig.get_dtype())
        if g is not None and g.get_dtype() != orig.get_dtype()
        else g
        for g, orig in zip(joint_outputs.captured_grads, score_mod_other_buffers)
    )

    return (grad_query, grad_key, grad_value, captured_grads)


def get_bwd_subgraph_outputs(
    subgraph_buffer: SubgraphResults,
    mask_graph_buffer: SubgraphResults,
    joint_outputs: JointOutputResult,
) -> list[ComputedBuffer | TensorBox | None]:
    subgraph_buffer = (
        subgraph_buffer if isinstance(subgraph_buffer, Sequence) else [subgraph_buffer]
    )
    mask_graph_buffer = (
        mask_graph_buffer
        if isinstance(mask_graph_buffer, Sequence)
        else [mask_graph_buffer]
    )
    joint_output_buffers = [
        joint_outputs.grad_input,
        *joint_outputs.captured_grads_compute,
        *joint_outputs.captured_grads,
        *joint_outputs.mutated_grads,
    ]

    return [*subgraph_buffer, *mask_graph_buffer, *joint_output_buffers]


_MAX_MQA_SPLIT_ELEMENTS = 2**25  # At most 64 MiB per BF16 gradient buffer.
_WIDE_KV_TILE_ELEMENTS = 8192
_LOG2_E = math.log2(math.e)
_QSA_FORWARD_INPUT_COUNT = 8  # Four mask captures and four KV table tensors.
_QSA_DEFAULT_OPTIONS = {
    "PRESCALE_QK": False,
    "ROWS_GUARANTEED_SAFE": False,
    "BLOCKS_ARE_CONTIGUOUS": False,
    "WRITE_DQ": True,
    "OUTPUT_MAX": False,
}


def _are_seq_lens_aligned(q_len, kv_len, use_hip_optimization):
    sizes = V.graph.sizevars
    q = sympy.Eq(Mod(q_len, 128), 0)
    kv = sympy.Eq(Mod(kv_len, 128), 0)
    aligned = sizes.statically_known_true(q) and sizes.statically_known_true(kv)
    return aligned or (use_hip_optimization and sizes.guard_or_false(sympy.And(q, kv)))


def _select_hip_optimization(
    query,
    key,
    value,
    block_mask,
    scale,
    backend,
    options,
    score_graph,
    score_buffers,
    mask_buffers,
    grad_lse=None,
):
    if (
        not torch.version.hip
        or query.get_device().type != "cuda"
        or backend not in ("AUTO", "TRITON")
        or config.deterministic
        or torch.are_deterministic_algorithms_enabled()
        or config.max_autotune
        or config.max_autotune_gemm
        or any(t.get_dtype() != torch.bfloat16 for t in (query, key, value))
        or not options.keys().isdisjoint(
            ("num_warps", "num_stages", "GQA_SHARED_HEADS", "kpack", "waves_per_eu")
        )
        or any(name.startswith(("fwd_", "bwd_")) for name in options)
    ):
        return False, None

    # Explicit tiles must divide the 128-token sparse block.
    for name, size in options.items():
        if not name.startswith(("BLOCK_M", "BLOCK_N")):
            continue
        if isinstance(size, (sympy.Symbol, sympy.Integer)):
            size = V.graph.sizevars.guard_int(size)
        if type(size) is not int or size < 16 or 128 % size:
            return False, None
    dim = query.get_size()[-1]
    sparse_q_block, sparse_kv_block = block_mask[-3:-1]
    use_hip_optimization = V.graph.sizevars.guard_or_false(
        sympy.And(
            sympy.Eq(sparse_q_block, 128),
            sympy.Eq(sparse_kv_block, 128),
            sympy.Or(*(sympy.Eq(dim, d) for d in (64, 128, 256))),
            sympy.Eq(key.get_size()[-1], dim),
            sympy.Eq(value.get_size()[-1], dim),
        )
    )
    if not use_hip_optimization or grad_lse is not None or score_buffers:
        return use_hip_optimization, None
    if not is_trivial_score_graph(score_graph.graph_module):
        return True, None
    return True, _qsa_gluon_inputs(
        query, key, value, block_mask, scale, options, mask_buffers
    )


def _flattened_qsa_mask(
    batch, head, query, key, positions, docs, length, row_bytes, bits
):
    # Match the traced ATen graph without evaluating the mask.
    q_pos = torch.ops.prims.convert_element_type.default(
        aten.index.Tensor(positions, [batch, query]), torch.int64
    )
    k_pos = torch.ops.prims.convert_element_type.default(
        aten.index.Tensor(positions, [batch, key]), torch.int64
    )
    same_doc = aten.eq.Tensor(
        aten.index.Tensor(docs, [batch, query]), aten.index.Tensor(docs, [batch, key])
    )
    tail = aten.ge.Tensor(
        k_pos,
        aten.mul.Tensor(
            aten.div.Tensor_mode(aten.add.Tensor(q_pos, 1), 4, rounding_mode="floor"), 4
        ),
    )
    group = aten.div.Tensor_mode(k_pos, 4, rounding_mode="floor")
    row = aten.add.Tensor(aten.mul.Tensor(batch, length), query)
    offset = aten.add.Tensor(
        aten.mul.Tensor(row, row_bytes), aten.__rshift__.Scalar(group, 3)
    )
    byte = torch.ops.prims.convert_element_type.default(
        aten.index.Tensor(bits, [offset]), torch.int64
    )
    selected = aten.eq.Scalar(
        aten.bitwise_and.Scalar(
            aten.__rshift__.Tensor(byte, aten.bitwise_and.Scalar(group, 7)), 1
        ),
        1,
    )
    return aten.bitwise_and.Tensor(
        aten.bitwise_and.Tensor(same_doc, aten.le.Tensor(k_pos, q_pos)),
        aten.bitwise_or.Tensor(tail, selected),
    )


def _get_mask_graph_signature(graph):
    placeholders = [node for node in graph.nodes if node.op == "placeholder"]
    remaining = [node for node in placeholders[4:] if node.users]
    # Reuse signatures to avoid expanding shared FX nodes repeatedly.
    signatures: dict[torch.fx.Node, tuple[Any, ...]] = {
        node: ("arg", index) for index, node in enumerate(placeholders[:4] + remaining)
    }

    def visit(value):
        if isinstance(value, torch.fx.Node):
            return signatures[value]
        if isinstance(value, (list, tuple)):
            return tuple(visit(item) for item in value)
        if type(value) is int or isinstance(value, (str, torch.dtype)):
            return (type(value), value)
        raise ValueError(type(value))

    try:
        for node in graph.nodes:
            if node.op == "placeholder":
                continue
            if node.op == "output":
                signature = visit(node.args[0])
                break
            if node.op != "call_function" or not node.users:
                return None, ()
            signatures[node] = (
                node.target,
                visit(node.args),
                tuple((key, visit(arg)) for key, arg in node.kwargs.items()),
            )
        else:
            return None, ()
    except (KeyError, ValueError):
        return None, ()
    return signature, [placeholders.index(node) - 4 for node in remaining]


@cache
def _expected_qsa_mask_signature():
    return _get_mask_graph_signature(
        torch.fx.symbolic_trace(_flattened_qsa_mask).graph
    )[0]


def _matches_layout(tensor, device, dtype, shape):
    if (
        not isinstance(tensor, ir.IRNode)
        or tensor.get_device() != device
        or tensor.get_dtype() != dtype
    ):
        return False
    sizes = tensor.get_size()
    strides = tensor.maybe_get_stride()
    return (
        strides is not None
        and len(sizes) == len(shape)
        and V.graph.sizevars.guard_or_false(
            sympy.And(
                *(sympy.Eq(actual, expected) for actual, expected in zip(sizes, shape))
            )
        )
        and ir.is_contiguous_strides_for_shape(strides, sizes)
    )


def _qsa_gluon_inputs(query, key, value, block_mask, scale, options, mask_buffers):
    if (
        type(scale) not in (float, int)
        or not math.isfinite(scale)
        or V.graph.cpp_wrapper
        or V.graph.aot_mode
        or any(
            name != "OUTPUT_LOGSUMEXP"
            and (
                name not in _QSA_DEFAULT_OPTIONS
                or option_value != _QSA_DEFAULT_OPTIONS[name]
            )
            for name, option_value in options.items()
        )
    ):
        return None

    batch, heads, size, dim = query.get_size()
    kv_heads = key.get_size()[1]
    if not V.graph.sizevars.guard_or_false(kv_heads >= 1):
        return None
    # Keep each head pair in one KV group.
    heads_per_kv = FloorDiv(heads, kv_heads)
    if not V.graph.sizevars.guard_or_false(
        sympy.And(
            sympy.Eq(batch, 1),
            sympy.Or(sympy.Eq(dim, 128), sympy.Eq(dim, 256)),
            heads <= 32,
            heads_per_kv >= 2,
            heads_per_kv <= 16,
            sympy.Eq(Mod(heads, 2 * kv_heads), 0),
            size >= 128,
            size <= 8192,
            sympy.Eq(Mod(size, 128), 0),
        )
    ):
        return None
    blocks = FloorDiv(size, 128)
    device = query.get_device()
    kv_shape = (1, kv_heads, size, dim)
    for t, shape in ((query, query.get_size()), (key, kv_shape), (value, kv_shape)):
        if not _matches_layout(t, device, torch.bfloat16, shape):
            return None

    mask_signature, captures = _get_mask_graph_signature(
        block_mask[-1].graph_module.graph
    )
    if mask_signature is None or mask_signature != _expected_qsa_mask_signature():
        return None
    positions, docs, length, row_bytes, bits = (mask_buffers[i] for i in captures)
    for tensor, dtype, shape in (
        (positions, torch.int32, (1, size)),
        (docs, torch.int32, (1, size)),
        (length, torch.int64, ()),
        (row_bytes, torch.int64, ()),
        (bits, torch.int32, (size * (FloorDiv(size, 32) + 1),)),
    ):
        if not _matches_layout(tensor, device, dtype, shape):
            return None
    # Kernels assume an index row stride of L // 128.
    tables = block_mask[2:10]
    for table, shape in zip(tables, [(1, 1, blocks), (1, 1, blocks, blocks)] * 4):
        if not _matches_layout(table, device, torch.int32, shape):
            return None
    if _qsa_mmac_layouts(device) is None:
        return None
    return positions, docs, bits, row_bytes, *tables


def _qsa_mmac_layouts(device: torch.device) -> tuple[int, int] | None:
    """Choose layouts for the main GEMMs and the probability/dS kernel."""
    try:
        from triton.experimental import gluon
        from triton.experimental.gluon import language as gl
        from triton.experimental.gluon.language.amd import AMDMFMALayout, MmacLayout
        from triton.experimental.gluon.language.amd.cdna3 import (
            buffer_load,
            buffer_store,
            mfma,
        )
    except (ImportError, OSError):
        return None
    if not (
        callable(getattr(gluon, "jit", None))
        and all(callable(op) for op in (AMDMFMALayout, buffer_load, buffer_store, mfma))
        and all(
            callable(getattr(gl, name, None))
            for name in (
                "BlockedLayout",
                "DotOperandLayout",
                "SliceLayout",
                "SwizzledSharedLayout",
                "allocate_shared_memory",
                "convert_layout",
            )
        )
    ):
        return None

    # The enum is present even on targets where Triton rejects LIT/LTS.
    arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
    if arch == "gfx936":
        modes = ("LEGACY", "LEGACY")
    elif arch in ("gfx938", "gfx946", "gfx948"):
        modes = ("LIT", "LIT_LTS")
    else:
        return None
    if not all(hasattr(MmacLayout, mode) for mode in modes):
        return None
    return int(MmacLayout[modes[0]]), int(MmacLayout[modes[1]])


class _GluonCall(ir.FallbackKernel):
    def codegen(self, wrapper):
        # Cached wrappers may skip lowering and need to register the op.
        wrapper.imports.writeline(
            "from torch._inductor.kernel.flex.flex_attention import _ensure_qsa_gluon"
        )
        wrapper.imports.writeline("_ensure_qsa_gluon()")
        super().codegen(wrapper)


def _call_qsa_gluon(phase, *args):
    _ensure_qsa_gluon()
    operator = getattr(torch.ops._inductor_qsa, phase).default
    # Both QSA ops return tuples of MultiOutput nodes.
    outputs = cast(tuple[ir.MultiOutput, ...], _GluonCall.create(operator, *args))
    return tuple(node.wrap_for_lowering() for node in outputs)


_qsa_lock = threading.Lock()
_qsa_library = None


def _ensure_qsa_gluon():
    """Register once per process, even if cached wrappers skip lowering."""
    global _qsa_library
    with _qsa_lock:
        if _qsa_library is None:
            _qsa_library = _register_qsa_gluon()


def _register_qsa_gluon():
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon.language import (
        BlockedLayout,
        DotOperandLayout,
        SliceLayout,
    )
    from triton.experimental.gluon.language.amd import AMDMFMALayout
    from triton.experimental.gluon.language.amd.cdna3 import (
        buffer_load,
        buffer_store,
        mfma,
    )

    @gluon.jit
    def _compute_delta(out, grad_out, delta, D: gl.constexpr, ROWS: gl.constexpr):
        layout: gl.constexpr = BlockedLayout([1, 8], [2, 32], [4, 1], [1, 0])
        rows = gl.program_id(0) * ROWS + gl.arange(
            0, ROWS, layout=gl.constexpr(SliceLayout(1, layout))
        )
        dim = gl.arange(0, D, layout=gl.constexpr(SliceLayout(0, layout)))
        offsets = rows[:, None] * D + dim[None, :]
        products = buffer_load(out, offsets).to(gl.float32) * buffer_load(
            grad_out, offsets
        ).to(gl.float32)
        buffer_store(gl.sum(products, 1), delta, rows)

    @gluon.jit
    def _compute_qsa_visibility(
        bits, row_bytes, query, q_pos, q_doc, kv_pos, kv_doc, BITS_LENGTH: gl.constexpr
    ):
        # Batch zero drops the sequence stride. Wrap the final index.
        query = query[:, None]
        q_pos = q_pos[:, None].to(gl.int64)
        q_doc = q_doc[:, None]
        kv_pos = kv_pos[None, :].to(gl.int64)
        kv_doc = kv_doc[None, :]
        group = kv_pos >> 2
        index = query.to(gl.int64) * gl.load(row_bytes) + (group >> 3)
        index = gl.where(index < 0, index + BITS_LENGTH, index)
        word = buffer_load(
            bits, index.to(gl.int32), mask=(index >= 0) & (index < BITS_LENGTH), other=0
        )
        selected = ((word >> (group & 7)) & 1) != 0
        tail = kv_pos >= (((q_pos + 1) >> 2) << 2)
        return (q_doc == kv_doc) & (kv_pos <= q_pos) & (tail | selected)

    @gluon.jit
    def _scan_grouped(
        q,
        k,
        v,
        positions,
        docs,
        bits,
        row_bytes,
        counts,
        indices,
        first_query,
        acc,
        m,
        den,
        kv_rows,
        dim,
        q_sparse_id,
        BITS_LENGTH: gl.constexpr,
        SPARSE_N: gl.constexpr,
        INDEX_STRIDE: gl.constexpr,
        M: gl.constexpr,
        N: gl.constexpr,
        D: gl.constexpr,
        MATRIX: gl.constexpr,
        A: gl.constexpr,
        B: gl.constexpr,
        SCALE: gl.constexpr,
        FULL_BLOCKS: gl.constexpr,
        GROUP: gl.constexpr,
    ):
        # All heads in the group share one BlockMask.
        pred: gl.constexpr = BlockedLayout([1, 1], [4, 16], [4, 1], [1, 0])
        score_rows = first_query + gl.arange(
            0, M // GROUP, layout=gl.constexpr(SliceLayout(1, pred))
        )
        score_cols = gl.arange(0, N, layout=gl.constexpr(SliceLayout(0, pred)))
        if not FULL_BLOCKS:
            q_pos = buffer_load(positions, score_rows)
            q_doc = buffer_load(docs, score_rows)
        else:
            q_pos = None
            q_doc = None
        count = gl.load(counts + q_sparse_id)
        total = count * (SPARSE_N // N)
        table = indices + q_sparse_id * INDEX_STRIDE
        prefetched_start = gl.load(table, mask=count > 0, other=0) * SPARSE_N
        if not FULL_BLOCKS:
            next_pos = buffer_load(positions, prefetched_start + score_cols)
            next_doc = buffer_load(docs, prefetched_start + score_cols)
        else:
            next_pos = None
            next_doc = None
        for step in range(total):
            key_start = prefetched_start
            # Use row zero for the unused final prefetch.
            next_step = step + 1
            block = gl.load(
                table + next_step // (SPARSE_N // N), mask=next_step < total, other=0
            )
            prefetched_start = block * SPARSE_N + next_step % (SPARSE_N // N) * N
            offsets = kv_rows[:, None] * D + dim[None, :]
            k_smem: gl.constexpr = gl.SwizzledSharedLayout(4, 1, 16, [1, 0])
            key_tile = gl.allocate_shared_memory(
                gl.bfloat16, [N, D], k_smem, buffer_load(k + key_start * D, offsets)
            )
            if not FULL_BLOCKS:
                visible = _compute_qsa_visibility(
                    bits,
                    row_bytes,
                    score_rows,
                    q_pos,
                    q_doc,
                    next_pos,
                    next_doc,
                    BITS_LENGTH,
                )
            else:
                visible = None
            key = key_tile.permute((1, 0)).load(B)
            scores = mfma(q, key, gl.full((M, N), 0, gl.float32, layout=MATRIX)) * SCALE
            # Transpose before the LDS exchange.
            v_mem: gl.constexpr = BlockedLayout([4, 8], [2, 32], [4, 1], [1, 0])
            vr = gl.arange(0, N, layout=gl.constexpr(SliceLayout(1, v_mem)))
            vc = gl.arange(0, D, layout=gl.constexpr(SliceLayout(0, v_mem)))
            if not FULL_BLOCKS:
                next_pos = buffer_load(positions, prefetched_start + score_cols)
                next_doc = buffer_load(docs, prefetched_start + score_cols)
            vt = buffer_load(v + key_start * D, vr[:, None] * D + vc[None, :])
            if not FULL_BLOCKS:
                pair = gl.join(visible, visible)
                if GROUP == 4:
                    repeated = gl.permute(
                        gl.reshape(gl.join(pair, pair), (M // GROUP, N, GROUP)),
                        (2, 0, 1),
                    )
                else:
                    repeated = gl.permute(pair, (2, 0, 1))
                cond = (
                    gl.convert_layout(gl.reshape(repeated, (M, N)).to(gl.int8), MATRIX)
                    != 0
                )
                scores = gl.where(cond, scores, -float("inf"))
            next_m = gl.maximum(m, gl.max(scores, 1))
            safe_m = gl.where(next_m == -float("inf"), 0, next_m)
            alpha = gl.exp2(m - safe_m)
            weights = gl.exp2(scores - safe_m[:, None])
            # Defer row reduction until both sparse lists are complete.
            den = den * alpha[:, None] + weights
            value = gl.convert_layout(vt, B)
            probabilities = gl.convert_layout(weights.to(gl.bfloat16), A)
            acc = mfma(probabilities, value, acc * alpha[:, None])
            m = next_m
        return acc, m, den

    @gluon.jit
    def _qsa_forward(
        q,
        k,
        v,
        positions,
        docs,
        bits,
        row_bytes,
        partial_counts,
        partial_idx,
        full_counts,
        full_idx,
        out,
        lse,
        Q_LEN: gl.constexpr,
        BITS_LENGTH: gl.constexpr,
        SPARSE: gl.constexpr,
        M: gl.constexpr,
        N: gl.constexpr,
        D: gl.constexpr,
        SCALE: gl.constexpr,
        GROUP: gl.constexpr,
        HEADS_PER_KV: gl.constexpr,
        MMAC_LAYOUT: gl.constexpr,
    ):
        memory_layout: gl.constexpr = BlockedLayout([1, 8], [8, 8], [4, 1], [1, 0])
        matrix: gl.constexpr = AMDMFMALayout(3, [16, 16, 32], MMAC_LAYOUT, [4, 1])
        a: gl.constexpr = DotOperandLayout(0, matrix, 4)
        b: gl.constexpr = DotOperandLayout(1, matrix, 4)
        matrix_rows: gl.constexpr = SliceLayout(1, matrix)
        tile: gl.constexpr = M // GROUP
        gl.static_assert(GROUP == 2 or GROUP == 4)
        gl.static_assert(SPARSE % tile == 0 and Q_LEN % tile == 0)
        head = gl.program_id(0) * GROUP
        kv_offset = (head // HEADS_PER_KV) * Q_LEN * D
        k = k + kv_offset
        v = v + kv_offset
        first_query = (Q_LEN // tile - 1 - gl.program_id(1)) * tile
        q_sparse_id = first_query // SPARSE
        local_rows = gl.arange(0, M, layout=gl.constexpr(SliceLayout(1, memory_layout)))
        cols = gl.arange(0, D, layout=gl.constexpr(SliceLayout(0, memory_layout)))
        local_scores = gl.arange(0, M, layout=matrix_rows)
        rows = first_query + local_rows % tile + local_rows // tile * Q_LEN
        score_rows = first_query + local_scores % tile + local_scores // tile * Q_LEN
        query = gl.convert_layout(
            buffer_load(q + head * Q_LEN * D, rows[:, None] * D + cols[None, :]), a
        )
        acc = gl.full((M, D), 0, gl.float32, layout=matrix)
        m = gl.full((M,), -float("inf"), gl.float32, layout=matrix_rows)
        kv_rows = gl.arange(0, N, layout=gl.constexpr(SliceLayout(1, memory_layout)))
        den = gl.full((M, N), 0, gl.float32, layout=matrix)
        acc, m, den = _scan_grouped(
            query,
            k,
            v,
            positions,
            docs,
            bits,
            row_bytes,
            partial_counts,
            partial_idx,
            first_query,
            acc,
            m,
            den,
            kv_rows,
            cols,
            q_sparse_id,
            BITS_LENGTH,
            SPARSE,
            Q_LEN // SPARSE,
            M,
            N,
            D,
            matrix,
            a,
            b,
            SCALE,
            False,
            GROUP,
        )
        acc, m, den = _scan_grouped(
            query,
            k,
            v,
            positions,
            docs,
            bits,
            row_bytes,
            full_counts,
            full_idx,
            first_query,
            acc,
            m,
            den,
            kv_rows,
            cols,
            q_sparse_id,
            BITS_LENGTH,
            SPARSE,
            Q_LEN // SPARSE,
            M,
            N,
            D,
            matrix,
            a,
            b,
            SCALE,
            True,
            GROUP,
        )
        den = gl.sum(den, 1)
        den = gl.where(den == 0, 1, den)
        output = gl.convert_layout(
            (acc * (1.0 / den)[:, None]).to(gl.bfloat16), memory_layout
        )
        buffer_store(output, out + head * Q_LEN * D, rows[:, None] * D + cols[None, :])
        buffer_store(m + gl.log2(den), lse + head * Q_LEN, score_rows)

    def _launch_config(q, k):
        layouts = _qsa_mmac_layouts(q.device)
        assert layouts is not None
        heads_per_kv = q.size(1) // k.size(1)
        assert 2 <= heads_per_kv <= 16 and q.size(1) % (2 * k.size(1)) == 0
        return layouts, heads_per_kv

    def launch_forward(
        q,
        k,
        v,
        positions,
        docs,
        bits,
        row_bytes,
        partial_counts,
        partial_indices,
        full_counts,
        full_indices,
        scale,
    ):
        layouts, heads_per_kv = _launch_config(q, k)
        q_len, dim = q.shape[-2:]
        m, n, warps, sparse_block = 64, 32, 4, 128
        out, lse = _allocate_forward(q)
        group = 4 if heads_per_kv % 4 == 0 else 2
        _qsa_forward[(q.size(1) // group, q_len // (m // group))](
            q,
            k,
            v,
            positions,
            docs,
            bits,
            row_bytes,
            partial_counts,
            partial_indices,
            full_counts,
            full_indices,
            out,
            lse,
            q_len,
            bits.numel(),
            sparse_block,
            M=m,
            N=n,
            D=dim,
            GROUP=group,
            HEADS_PER_KV=heads_per_kv,
            SCALE=_LOG2_E * scale,
            MMAC_LAYOUT=layouts[0],
            num_warps=warps,
            num_stages=1,
        )
        return out, lse

    def _allocate_forward(q, *args):
        return torch.empty_like(q), torch.empty(
            q.shape[:-1], device=q.device, dtype=torch.float32
        )

    @gluon.jit
    def _reduce_kv_gradients(
        partial_k, partial_v, dk, dv, STRIDE: gl.constexpr, HEADS: gl.constexpr
    ):
        layout: gl.constexpr = BlockedLayout([1, 4], [1, 64], [1, 4], [1, 0])
        heads = gl.arange(0, 16, layout=gl.constexpr(SliceLayout(1, layout)))
        cols = gl.program_id(0) * 1024 + gl.arange(
            0, 1024, layout=gl.constexpr(SliceLayout(0, layout))
        )
        kv_head = gl.program_id(1)
        offsets = (kv_head * HEADS + heads[:, None]) * STRIDE + cols[None, :]
        cols = cols + kv_head * STRIDE
        k = buffer_load(partial_k, offsets, mask=heads[:, None] < HEADS, other=0).to(
            gl.float32
        )
        v = buffer_load(partial_v, offsets, mask=heads[:, None] < HEADS, other=0).to(
            gl.float32
        )
        buffer_store(gl.sum(k, 0).to(dk.dtype.element_ty), dk, cols)
        buffer_store(gl.sum(v, 0).to(dv.dtype.element_ty), dv, cols)

    @gluon.jit
    def _compute_qsa_prob_and_ds(
        q,
        k,
        v,
        grad_out,
        lse,
        delta,
        positions,
        docs,
        bits,
        row_bytes,
        counts,
        indices,
        full_counts,
        full_indices,
        p_out,
        ds_out,
        window,
        Q_ROWS: gl.constexpr,
        KV_ROWS: gl.constexpr,
        L: gl.constexpr,
        D: gl.constexpr,
        BITS_LENGTH: gl.constexpr,
        M: gl.constexpr,
        N: gl.constexpr,
        K: gl.constexpr,
        GROUP: gl.constexpr,
        SCALE: gl.constexpr,
        LOG2_E: gl.constexpr,
        MMAC_LAYOUT: gl.constexpr,
    ):
        # N spans a sparse block. K tiles the head dimension.
        matrix_layout: gl.constexpr = AMDMFMALayout(
            3, [16, 16, 32], MMAC_LAYOUT, [2, 2]
        )
        a: gl.constexpr = DotOperandLayout(0, matrix_layout, 4)
        b: gl.constexpr = DotOperandLayout(1, matrix_layout, 4)
        memory_layout: gl.constexpr = BlockedLayout([1, 8], [4, 16], [4, 1], [1, 0])
        sub: gl.constexpr = M // GROUP
        gl.static_assert(GROUP == 2 and N % sub == 0 and D % K == 0)
        tile = gl.program_id(2) * gl.num_programs(0) + gl.program_id(0)
        first = Q_ROWS - sub - tile * sub
        if Q_ROWS < L:
            first += window
        sparse_block_id = first // N
        block = gl.program_id(1)
        partial = gl.load(counts + sparse_block_id)
        full = gl.load(full_counts + sparse_block_id)
        if block >= partial + full:
            return
        if block < partial:
            start = gl.load(indices + sparse_block_id * (L // N) + block) * N
        else:
            start = (
                gl.load(full_indices + sparse_block_id * (L // N) + block - partial) * N
            )

        if KV_ROWS < L:
            if start != window:
                return

        rm = gl.arange(0, M, layout=gl.constexpr(SliceLayout(1, memory_layout)))
        rn = gl.arange(0, N, layout=gl.constexpr(SliceLayout(1, memory_layout)))
        ck = gl.arange(0, K, layout=gl.constexpr(SliceLayout(0, memory_layout)))
        qoff = ((rm // sub) * L + first + rm % sub)[:, None] * D + ck[None, :]
        koff = (start + rn)[:, None] * D + ck[None, :]
        r = gl.arange(0, M, layout=gl.constexpr(SliceLayout(1, matrix_layout)))
        c = gl.arange(0, N, layout=gl.constexpr(SliceLayout(0, matrix_layout)))
        qr = first + r % sub
        rr = (r // sub) * L + qr
        row_lse = buffer_load(lse, rr)
        row_delta = buffer_load(delta, rr)
        valid = row_lse[:, None] != -float("inf")
        score = gl.full((M, N), 0, gl.float32, matrix_layout)
        dp = gl.full((M, N), 0, gl.float32, matrix_layout)
        for i in gl.static_range(D // K):
            x = buffer_load(q + i * K, qoff)
            y = buffer_load(k + i * K, koff)
            score = mfma(
                gl.convert_layout(x, a),
                gl.convert_layout(gl.permute(y, (1, 0)), b),
                score,
            )
        for j in gl.static_range(D // K):
            u = buffer_load(grad_out + j * K, qoff)
            w = buffer_load(v + j * K, koff)
            dp = mfma(
                gl.convert_layout(u, a), gl.convert_layout(gl.permute(w, (1, 0)), b), dp
            )

        # Keep probabilities zero for fully masked rows.
        log_p = (
            score * (LOG2_E * SCALE)
            - gl.where(row_lse == -float("inf"), 0, row_lse)[:, None]
        )
        if block < partial:
            pred: gl.constexpr = BlockedLayout([1, 1], [4, 16], [4, 1], [1, 0])
            rq = first + gl.arange(0, sub, layout=gl.constexpr(SliceLayout(1, pred)))
            rk = start + gl.arange(0, N, layout=gl.constexpr(SliceLayout(0, pred)))
            q_pos = buffer_load(positions, rq)
            q_doc = buffer_load(docs, rq)
            k_pos = buffer_load(positions, rk)
            k_doc = buffer_load(docs, rk)
            vis = _compute_qsa_visibility(
                bits, row_bytes, rq, q_pos, q_doc, k_pos, k_doc, BITS_LENGTH
            )
            rep = gl.permute(gl.join(vis, vis), (2, 0, 1))
            visible = (
                gl.convert_layout(gl.reshape(rep, (M, N)).to(gl.int8), matrix_layout)
                != 0
            )
            prob = gl.exp2(gl.where(visible & valid, log_p, -float("inf")))
        else:
            prob = gl.exp2(gl.where(valid, log_p, -float("inf")))

        # Store BF16 tiles as [head, key block, query row, key in block].
        ds = prob * (dp - row_delta[:, None]) * SCALE
        base = (r // sub) * Q_ROWS * KV_ROWS
        q_local = qr if Q_ROWS == L else qr - window
        k_local = start if KV_ROWS == L else 0
        dest = base[:, None] + k_local * Q_ROWS + q_local[:, None] * N + c[None, :]
        buffer_store(prob.to(gl.bfloat16), p_out, dest)
        buffer_store(ds.to(gl.bfloat16), ds_out, dest)

    @gluon.jit
    def _gradient_scan(
        x,
        y,
        counts,
        indices,
        row,
        local_row,
        col,
        acc,
        STRIDE: gl.constexpr,
        Q_ROWS: gl.constexpr,
        D: gl.constexpr,
        M: gl.constexpr,
        N: gl.constexpr,
        K: gl.constexpr,
        A: gl.constexpr,
        B: gl.constexpr,
        X: gl.constexpr,
        Y: gl.constexpr,
        DQ: gl.constexpr,
    ):
        # M spans one sparse block.
        ii = gl.arange(0, M, layout=gl.constexpr(SliceLayout(1, X)))
        kk = gl.arange(0, K, layout=gl.constexpr(SliceLayout(0, X)))
        rr = gl.arange(0, K, layout=gl.constexpr(SliceLayout(1, Y)))
        cc = gl.arange(0, N, layout=gl.constexpr(SliceLayout(0, Y)))
        count = gl.load(counts + row // M)
        table = indices + row // M * STRIDE
        for step in range(count * (M // K)):
            start = gl.load(table + step // (M // K)) * M + step % (M // K) * K
            if DQ:
                off = (
                    start // M * Q_ROWS * M
                    + (local_row + ii[:, None]) * M
                    + start % M
                    + kk[None, :]
                )
            else:
                off = local_row * Q_ROWS + (start + kk[None, :]) * M + ii[:, None]
            vx = buffer_load(x, off)
            vy = buffer_load(y + start * D + col, rr[:, None] * D + cc[None, :])
            acc = mfma(gl.convert_layout(vx, A), gl.convert_layout(vy, B), acc)
        return acc

    @gluon.jit
    def _qsa_gradients(
        ds,
        p,
        q,
        grad_out,
        k,
        dq,
        dk,
        dv,
        kv_counts,
        kv_idx,
        full_kv_counts,
        full_kv_idx,
        q_counts,
        q_idx,
        full_q_counts,
        full_q_idx,
        window,
        Q_ROWS: gl.constexpr,
        KV_ROWS: gl.constexpr,
        L: gl.constexpr,
        D: gl.constexpr,
        M: gl.constexpr,
        N: gl.constexpr,
        K: gl.constexpr,
        HEADS: gl.constexpr,
        MMAC_LAYOUT: gl.constexpr,
    ):
        # One grid computes dK, dV and dQ.
        matrix_layout: gl.constexpr = AMDMFMALayout(
            3, [16, 16, 32], MMAC_LAYOUT, [2, 2]
        )
        a: gl.constexpr = DotOperandLayout(0, matrix_layout, 4)
        b: gl.constexpr = DotOperandLayout(1, matrix_layout, 4)
        xt: gl.constexpr = BlockedLayout([8, 1], [8, 8], [1, 4], [0, 1])
        xq: gl.constexpr = BlockedLayout([1, 8], [16, 4], [4, 1], [1, 0])
        ymem: gl.constexpr = BlockedLayout([4, 8], [2, 32], [4, 1], [1, 0])
        out: gl.constexpr = BlockedLayout([1, 8], [8, 8], [4, 1], [1, 0])
        pid = gl.program_id(0)
        col = pid % (D // N) * N
        head = pid // (D // N) % HEADS
        phase = pid // (D // N) // HEADS
        if Q_ROWS < L:
            phase += 2  # Only dQ for this query block.
        local_row = gl.program_id(1) * M
        is_v = phase == 1
        is_q = phase == 2
        x = gl.where(is_v, p, ds) + head * Q_ROWS * KV_ROWS
        z = gl.where(is_v, dv, gl.where(is_q, dq, dk)) + head * L * D
        acc = gl.full((M, N), 0, gl.float32, matrix_layout)
        if is_q:
            # Reverse dQ tiles without reordering sparse blocks.
            local_row = Q_ROWS - M - local_row
            row = window + local_row
            acc = _gradient_scan(
                x,
                k,
                kv_counts,
                kv_idx,
                row,
                local_row,
                col,
                acc,
                L // M,
                Q_ROWS,
                D,
                M,
                N,
                K,
                a,
                b,
                xq,
                ymem,
                True,
            )
            acc = _gradient_scan(
                x,
                k,
                full_kv_counts,
                full_kv_idx,
                row,
                local_row,
                col,
                acc,
                L // M,
                Q_ROWS,
                D,
                M,
                N,
                K,
                a,
                b,
                xq,
                ymem,
                True,
            )
        else:
            # Inverse lists cover the same partial and full blocks as the producer.
            row = window + local_row
            y = gl.where(is_v, grad_out, q) + head * L * D
            acc = _gradient_scan(
                x,
                y,
                q_counts,
                q_idx,
                row,
                local_row,
                col,
                acc,
                L // M,
                Q_ROWS,
                D,
                M,
                N,
                K,
                a,
                b,
                xt,
                ymem,
                False,
            )
            acc = _gradient_scan(
                x,
                y,
                full_q_counts,
                full_q_idx,
                row,
                local_row,
                col,
                acc,
                L // M,
                Q_ROWS,
                D,
                M,
                N,
                K,
                a,
                b,
                xt,
                ymem,
                False,
            )
        r = row + gl.arange(0, M, layout=gl.constexpr(SliceLayout(1, out)))
        c = col + gl.arange(0, N, layout=gl.constexpr(SliceLayout(0, out)))
        buffer_store(
            gl.convert_layout(acc.to(gl.bfloat16), out), z, r[:, None] * D + c[None, :]
        )

    def launch_backward(
        q,
        k,
        v,
        out,
        lse,
        grad_out,
        positions,
        docs,
        bits,
        row_bytes,
        kv_counts,
        kv_idx,
        full_kv_counts,
        full_kv_idx,
        q_counts,
        q_idx,
        full_q_counts,
        full_q_idx,
        scale,
    ):
        layouts, heads_per_kv = _launch_config(q, k)
        _, heads, length, dim = q.shape
        grad_out = grad_out.contiguous()
        delta = torch.empty_like(lse)
        dq, dk, dv = _allocate_backward(q, k, v)
        partial_k = torch.empty_like(q)
        partial_v = torch.empty_like(q)
        _compute_delta[(heads * length // 16,)](
            out, grad_out, delta, dim, 16, num_warps=4
        )

        group, block, query_rows, output_cols = 2, 128, 32, 128
        try:
            workspace = q.new_empty((2, group, length, length))
        except torch.OutOfMemoryError:
            # Reuse dk and dv as scratch space until the final reduction.
            if group * block <= dim * k.size(1):
                prob, ds = dk, dv
            else:
                prob, ds = q.new_empty((2, group, block, length)).unbind(0)
            windows = [(i, block, length) for i in range(0, length, block)]
            windows += [(i, length, block) for i in range(0, length, block)]
        else:
            prob, ds = workspace.unbind(0)
            windows = [(0, length, length)]

        for first in range(0, heads, group):
            kv_head = first // heads_per_kv
            k_group, v_group = (
                (k, v) if k.size(1) == 1 else (k[:, kv_head], v[:, kv_head])
            )
            head_slice = slice(first, first + group)
            q_group, do_group = q[:, head_slice], grad_out[:, head_slice]
            for window, rows, cols in windows:
                tiles = rows // query_rows
                stripe = math.gcd(32, tiles)
                phases = 3 if rows == cols else (1 if rows < length else 2)
                _compute_qsa_prob_and_ds[(stripe, length // block, tiles // stripe)](
                    q_group,
                    k_group,
                    v_group,
                    do_group,
                    lse[:, head_slice],
                    delta[:, head_slice],
                    positions,
                    docs,
                    bits,
                    row_bytes,
                    kv_counts,
                    kv_idx,
                    full_kv_counts,
                    full_kv_idx,
                    prob,
                    ds,
                    window,
                    rows,
                    cols,
                    length,
                    dim,
                    bits.numel(),
                    query_rows * group,
                    block,
                    128,
                    group,
                    scale,
                    _LOG2_E,
                    MMAC_LAYOUT=layouts[1],
                    num_warps=4,
                    num_stages=1,
                )
                _qsa_gradients[
                    (phases * group * (dim // output_cols), min(rows, cols) // block)
                ](
                    ds,
                    prob,
                    q_group,
                    do_group,
                    k_group,
                    dq[:, head_slice],
                    partial_k[:, head_slice],
                    partial_v[:, head_slice],
                    kv_counts,
                    kv_idx,
                    full_kv_counts,
                    full_kv_idx,
                    q_counts,
                    q_idx,
                    full_q_counts,
                    full_q_idx,
                    window,
                    rows,
                    cols,
                    length,
                    dim,
                    block,
                    output_cols,
                    64,
                    group,
                    MMAC_LAYOUT=layouts[0],
                    num_warps=4,
                    num_stages=1,
                )
        _reduce_kv_gradients[(length * dim // 1024, k.size(1))](
            partial_k,
            partial_v,
            dk,
            dv,
            length * dim,
            heads_per_kv,
            num_warps=4,
        )
        return dq, dk, dv

    def _allocate_backward(q, k, v, *args):
        return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)

    # The FlexAttention higher-order op handles autograd.
    lib = torch.library.Library("_inductor_qsa", "DEF")
    lib.define(
        "gluon_forward(Tensor q, Tensor k, Tensor v, Tensor positions, Tensor docs, "
        "Tensor bits, Tensor row_bytes, Tensor kv_counts, Tensor kv_indices, "
        "Tensor full_kv_counts, Tensor full_kv_indices, float scale) -> (Tensor, Tensor)"
    )
    lib.define(
        "gluon_backward(Tensor q, Tensor k, Tensor v, Tensor out, Tensor lse, Tensor grad_out, "
        "Tensor positions, Tensor docs, Tensor bits, Tensor row_bytes, Tensor kv_counts, "
        "Tensor kv_indices, Tensor full_kv_counts, Tensor full_kv_indices, Tensor q_counts, "
        "Tensor q_indices, Tensor full_q_counts, Tensor full_q_indices, float scale) -> (Tensor, Tensor, Tensor)"
    )
    lib.impl("gluon_forward", launch_forward, "CUDA")
    lib.impl("gluon_backward", launch_backward, "CUDA")
    torch.library.register_fake(
        "_inductor_qsa::gluon_forward", _allocate_forward, lib=lib
    )
    torch.library.register_fake(
        "_inductor_qsa::gluon_backward", _allocate_backward, lib=lib
    )
    return lib
