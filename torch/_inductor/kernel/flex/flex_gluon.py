# mypy: allow-untyped-defs
"""Gluon implementation of FlexAttention for shared QSA masks on HIP."""

from __future__ import annotations

import math
import threading
from functools import cache
from typing import Any, cast

import sympy

import torch
from torch._inductor.virtualized import V
from torch.utils._sympy.functions import FloorDiv, Mod

from ... import ir


aten = torch.ops.aten
_LOG2_E = math.log2(math.e)
_QSA_FORWARD_INPUT_COUNT = 8  # Four mask captures and four KV table tensors.
_QSA_DEFAULT_OPTIONS = {
    "PRESCALE_QK": False,
    "ROWS_GUARANTEED_SAFE": False,
    "BLOCKS_ARE_CONTIGUOUS": False,
    "WRITE_DQ": True,
    "OUTPUT_MAX": False,
}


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


class _QSAGluonCall(ir.FallbackKernel):
    def codegen(self, wrapper):
        # Cached wrappers may skip lowering and need to register the op.
        wrapper.imports.writeline(
            "from torch._inductor.kernel.flex.flex_gluon import _ensure_qsa_gluon"
        )
        wrapper.imports.writeline("_ensure_qsa_gluon()")
        super().codegen(wrapper)


def _call_qsa_gluon(phase, *args):
    _ensure_qsa_gluon()
    operator = getattr(torch.ops._inductor_qsa, phase).default
    # Both QSA ops return tuples of MultiOutput nodes.
    outputs = cast(tuple[ir.MultiOutput, ...], _QSAGluonCall.create(operator, *args))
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

    def launch_qsa_forward(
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
        out, lse = _allocate_qsa_forward(q)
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

    def _allocate_qsa_forward(q, *args):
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

    def launch_qsa_backward(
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
        dq, dk, dv = _allocate_qsa_backward(q, k, v)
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

    def _allocate_qsa_backward(q, k, v, *args):
        return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)

    # The FlexAttention higher-order op handles autograd.
    lib = torch.library.Library("_inductor_qsa", "DEF")
    lib.define(
        "flex_attention_gluon_forward(Tensor q, Tensor k, Tensor v, "
        "Tensor positions, Tensor docs, Tensor bits, Tensor row_bytes, "
        "Tensor kv_counts, Tensor kv_indices, Tensor full_kv_counts, "
        "Tensor full_kv_indices, float scale) -> (Tensor, Tensor)"
    )
    lib.define(
        "flex_attention_gluon_backward(Tensor q, Tensor k, Tensor v, "
        "Tensor out, Tensor lse, Tensor grad_out, Tensor positions, Tensor docs, "
        "Tensor bits, Tensor row_bytes, Tensor kv_counts, Tensor kv_indices, "
        "Tensor full_kv_counts, Tensor full_kv_indices, Tensor q_counts, "
        "Tensor q_indices, Tensor full_q_counts, Tensor full_q_indices, "
        "float scale) -> (Tensor, Tensor, Tensor)"
    )
    lib.impl("flex_attention_gluon_forward", launch_qsa_forward, "CUDA")
    lib.impl("flex_attention_gluon_backward", launch_qsa_backward, "CUDA")
    torch.library.register_fake(
        "_inductor_qsa::flex_attention_gluon_forward", _allocate_qsa_forward, lib=lib
    )
    torch.library.register_fake(
        "_inductor_qsa::flex_attention_gluon_backward", _allocate_qsa_backward, lib=lib
    )
    return lib
