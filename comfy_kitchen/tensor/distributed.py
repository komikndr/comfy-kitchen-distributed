"""Row sharding of quantized weights for DTensor and FSDP2."""
from __future__ import annotations

from dataclasses import fields as param_fields
from dataclasses import replace
from functools import partial

import torch

from ..backends.eager.svdquant import (
    _tile_packed_lora_up_to_natural,
    _tile_packed_scales_to_natural,
    _tile_packed_weight_to_row_major,
)
from ..float_utils import from_blocked, to_blocked
from .awq_w4a16 import TensorCoreAWQW4A16Layout as Awq
from .base import QuantizedTensor, register_layout_op
from .convrot_w4a4 import TensorCoreConvRotW4A4Layout as ConvRot
from .fp8 import TensorCoreFP8Layout as Fp8
from .int8 import TensorWiseINT8Layout as Int8
from .int8 import _row_major
from .mxfp8 import TensorCoreMXFP8Layout as MxFp8
from .nvfp4 import TensorCoreNVFP4Layout as NvFp4
from .svdquant_w4a4 import TensorCoreSVDQuantW4A4Layout as SVDQuant
from .w4a8_int8 import AsymW4A8Int8Layout as GroupedINT8
from .w4a8_packed import resolve_mma_codebook, unpack_w4a8_mma_weight

_LAYOUTS = (Fp8, NvFp4, MxFp8, Int8, ConvRot, GroupedINT8, Awq, SVDQuant)
_BLOCK_SCALES = {NvFp4: ("block_scale", 16), MxFp8: ("scale", 32)}
_GROUP_MAJOR = {Awq: ("scale", "zeros"), SVDQuant: ("scale",), GroupedINT8: ("correction",)}
aten = torch.ops.aten


def _layout(qt):
    # ComfyUI registers subclasses with its own quantizers.
    for cls in qt.layout_cls.__mro__:
        if cls in _LAYOUTS:
            return cls
    raise NotImplementedError(f"No row sharding for {qt._layout_cls}")


def _is_matrix(qt):
    return qt.ndim == 2 and not getattr(qt.params, "transposed", False)


def _canonical(qt):
    """Undo resident kernel packing without converting the codes to floating point."""
    layout, p, data = _layout(qt), qt.params, qt._qdata
    if layout is Int8 and p.tiled:
        data = _row_major(data, p)
        p = replace(p, tiled=False)
    elif layout is GroupedINT8 and p.mma_packed:
        data, scale = unpack_w4a8_mma_weight(data, *p.orig_shape)
        codebook = resolve_mma_codebook(data, p.orig_shape[1], p.codebook)
        p = replace(p, scale=scale, codebook=codebook, decode_lut=None, mma_packed=False)
    elif layout is SVDQuant and data.ndim == 4:
        # A shard boundary can split a 128-row tile.
        data = _tile_packed_weight_to_row_major(data)
        p = replace(p, scale=_tile_packed_scales_to_natural(p.scale),
                    proj_up=_tile_packed_lora_up_to_natural(p.proj_up))
    else:
        return qt
    return qt._copy_with(qdata=data, params=p)


def _rows(qt, *, include_padding=False):
    """Expose one row per output feature. Omitted parameters are replicated."""
    layout, p = _layout(qt), qt.params
    data = qt._qdata
    fields = {"qdata": data}
    if layout in _BLOCK_SCALES:
        name, block = _BLOCK_SCALES[layout]
        cols = qt.padded_shape[1] // block
        scales = from_blocked(getattr(p, name).view(torch.uint8), data.shape[0], cols)
        count = data.shape[0] if include_padding else qt.shape[0]
        fields = {"qdata": data[:count], name: scales[:count]}
    elif layout is Int8:
        if p.scale.ndim and p.scale.shape[0] == qt.shape[0]:
            fields["scale"] = p.scale
    elif layout is ConvRot:
        fields["scale"] = p.scale
    elif layout is GroupedINT8:
        fields.update(scale=p.scale, s_channel=p.s_channel)
    elif layout is SVDQuant:
        fields["proj_up"] = p.proj_up
    for name in _GROUP_MAJOR.get(layout, ()):
        value = getattr(p, name)
        if value is not None:
            fields[name] = value.t()
    return fields


def _pad(t, rows):
    if t.shape[0] == rows:
        return t
    result = t.new_zeros((rows, *t.shape[1:]))
    result[:t.shape[0]].copy_(t)
    return result


def _rebuild(qt, fields, shape, *, dtype=None, params=None, pad_storage=True, alias=False):
    layout = _layout(qt)
    data = fields.pop("qdata")
    if layout in _BLOCK_SCALES:
        name, _ = _BLOCK_SCALES[layout]
        if pad_storage:
            data = _pad(data, layout.get_storage_shape(shape)[0])
        scale = to_blocked(fields[name], flatten=False)
        fields[name] = scale.view(getattr(qt.params, name).dtype)
    for name in _GROUP_MAJOR.get(layout, ()):
        if name in fields:
            fields[name] = fields[name].t()
            if not alias:
                fields[name] = fields[name].contiguous()
    params = replace(params or qt.params, orig_shape=tuple(shape), orig_dtype=dtype or qt.dtype, **fields)
    return QuantizedTensor(data, qt._layout_cls, params)


def pre_all_gather(qt, mesh):
    if not _is_matrix(qt):
        raise NotImplementedError("FSDP requires an untransposed quantized weight matrix")
    qt = _canonical(qt)
    shape = qt._shard_shape if mesh is not None else None
    fields = _rows(qt, include_padding=mesh is None)
    inputs = []
    for t in fields.values():
        # Gloo does not support FP8 collectives, including FP8-only FSDP groups.
        if t.element_size() == 1:
            t = t.view(torch.uint8)
        if shape is not None:
            world = mesh.size()
            t = _pad(t, (shape[0] + world - 1) // world)
        inputs.append(t.contiguous())
    metadata = (shape, {k: t.dtype for k, t in fields.items()}, qt.params)
    return tuple(inputs), metadata


def post_all_gather(qt, outputs, metadata, param_dtype, *, out=None):
    shape, dtypes, params = metadata
    physical = shape is None
    if physical:
        shape = (outputs[0].shape[0], qt.shape[1])
        if _layout(qt) in _BLOCK_SCALES and outputs[0].shape[0] == qt._qdata.shape[0]:
            shape = qt.shape
    rows = outputs[0].shape[0] if physical else shape[0]
    fields = {name: t[:rows].view(dtype) for (name, dtype), t in zip(dtypes.items(), outputs, strict=True)}
    gathered = _rebuild(qt, fields, shape, dtype=param_dtype, params=params, pad_storage=not physical)
    # Only the copies made for CPU offload belong to this gather. Never free
    # replicated metadata (e.g. the SVD down projection) on a resident shard.
    owned = fields.keys() if qt.device == gathered.device else params._tensor_fields()
    if out is not None:
        # Reuse the buffers FSDP reallocated on this unshard. Replacing them
        # would leave the new blocked scales resident after the next reshard.
        out._qdata.copy_(gathered._qdata)
        for name in owned:
            getattr(out.params, name).copy_(getattr(gathered.params, name))
        return None
    storage = [outputs[0] if gathered._qdata.shape == outputs[0].shape else gathered._qdata]
    storage.extend(getattr(gathered.params, name) for name in owned)
    return gathered, tuple(storage)


def _slice_rows(qt, start, end):
    shape = (end - start, qt.shape[1])
    if start == 0 and end == qt.shape[0]:
        return qt._copy_with(clone_params=False)
    layout = _layout(qt)
    if start == 0 and layout in _BLOCK_SCALES:
        # FSDP copies into a prefix of its preallocated buffer. The prefix must
        # alias both data and scale storage, including on an uneven last rank.
        name, _ = _BLOCK_SCALES[layout]
        storage_rows = qt.layout_cls.get_storage_shape(shape)[0]
        scale = getattr(qt.params, name)[:((storage_rows + 127) // 128) * 128]
        params = replace(qt.params, orig_shape=shape, **{name: scale})
        return qt._copy_with(qdata=qt._qdata[:storage_rows], params=params)
    fields = {name: t[start:end] for name, t in _rows(qt).items()}
    result = _rebuild(qt, fields, shape, alias=True)
    if start == 0:
        result._shard_shape = qt._shard_shape
    return result


def _slice(qt, args, kwargs):
    dim = args[1] if len(args) > 1 else 0
    if _is_matrix(qt) and dim in (0, -2) and (len(args) < 5 or args[4] == 1):
        start = args[2] if len(args) > 2 else None
        end = args[3] if len(args) > 3 else None
        start, end, _ = slice(start, end).indices(qt.shape[0])
        return _slice_rows(_canonical(qt), start, max(start, end))
    return qt._dequant_and_fallback(aten.slice.Tensor, args, kwargs)


def _split(op, qt, args, kwargs):
    if not _is_matrix(qt) or (args[2] if len(args) > 2 else 0) not in (0, -2):
        return qt._dequant_and_fallback(op, args, kwargs)
    qt = _canonical(qt)
    # Let ATen validate sizes and handle empty and uneven splits.
    chunks = op(qt._qdata[:qt.shape[0]], *args[1:], **kwargs)
    start = 0
    result = []
    for chunk in chunks:
        end = start + chunk.shape[0]
        result.append(_slice_rows(qt, start, end))
        start = end
    return result


def _new_zeros(qt, args, kwargs):
    shape = tuple(args[1])
    if not _is_matrix(qt) or len(shape) != 2 or shape[1] != qt.shape[1] or kwargs.get("dtype", qt.dtype) != qt.dtype:
        return qt._dequant_and_fallback(aten.new_zeros.default, args, kwargs)
    qt = _canonical(qt)
    fields = {name: t.new_zeros((shape[0], *t.shape[1:]), device=kwargs.get("device"))
              for name, t in _rows(qt).items()}
    for name in qt.params._tensor_fields():
        if name not in fields:
            fields[name] = getattr(qt.params, name).to(device=kwargs.get("device"), copy=True)
    result = _rebuild(qt, fields, shape)
    result._shard_shape = qt._shard_shape or tuple(qt.shape)
    return result


def _pad_rows(qt, args, kwargs):
    pad = args[1]
    if (_is_matrix(qt) and len(pad) == 4 and not any(pad[:3]) and pad[3] >= 0
            and (len(args) < 3 or args[2] == 0)):
        qt = _canonical(qt)
        shape = (qt.shape[0] + pad[3], qt.shape[1])
        return _rebuild(qt, {k: _pad(t, shape[0]) for k, t in _rows(qt).items()}, shape)
    return qt._dequant_and_fallback(aten.constant_pad_nd.default, args, kwargs)


def _compatible(first, other, rows, part):
    if rows.keys() != part.keys():
        return False
    if any(rows[k].dtype != part[k].dtype or rows[k].shape[1:] != part[k].shape[1:] for k in rows):
        return False
    for field in param_fields(first):
        if field.name == "orig_shape" or field.name in rows:
            continue
        a, b = getattr(first, field.name), getattr(other, field.name)
        if isinstance(a, torch.Tensor):
            if not isinstance(b, torch.Tensor) or a.dtype != b.dtype or not torch.equal(a, b):
                return False
        elif a != b:
            return False
    return True


def _cat(qt, args, kwargs):
    tensors = args[0]
    first = tensors[0]
    if ((len(args) == 1 or args[1] in (0, -2)) and isinstance(first, QuantizedTensor)
            and all(isinstance(t, QuantizedTensor) and t._layout_cls == first._layout_cls
                    and t.shape[1:] == first.shape[1:] and _is_matrix(t) for t in tensors)):
        tensors = [_canonical(t) for t in tensors]
        first = tensors[0]
        parts = [_rows(t) for t in tensors]
        if all(_compatible(first.params, t.params, parts[0], part)
               for t, part in zip(tensors[1:], parts[1:], strict=True)):
            fields = {k: torch.cat([part[k] for part in parts]) for k in parts[0]}
            return _rebuild(first, fields, (sum(t.shape[0] for t in tensors), first.shape[1]))
    return QuantizedTensor._dequant_and_fallback(aten.cat.default, args, kwargs)


class _FlatWeight(QuantizedTensor):
    """FSDP's flat storage alias must not flatten the layout's matrix metadata."""

    def __new__(cls, qt):
        return torch.Tensor._make_wrapper_subclass(cls, (qt.numel(),), dtype=qt.dtype, device=qt.device)

    def __init__(self, qt):
        super().__init__(qt._qdata, qt._layout_cls, qt.params)

    def dequantize(self):
        return super().dequantize().view(-1)


def _view(op, qt, args, kwargs):
    size = tuple(args[1])
    if size == qt.shape or size == qt.params.orig_shape:
        return qt._copy_with(clone_params=False)
    if _is_matrix(qt) and size in ((-1,), (qt.numel(),)):
        return _FlatWeight(qt)
    return qt._dequant_and_fallback(op, args, kwargs)


def _as_strided(qt, args, kwargs):
    if tuple(args[1]) == qt.shape and tuple(args[2]) == qt.stride() and (len(args) < 4 or args[3] == 0):
        return qt._copy_with(clone_params=False)
    return qt._dequant_and_fallback(aten.as_strided.default, args, kwargs)


def _all_gather(qt, args, kwargs):
    if not _is_matrix(qt):
        raise NotImplementedError("DTensor requires an untransposed quantized weight matrix")
    qt = _canonical(qt)
    ops = torch.ops._c10d_functional
    fields = {}
    for name, t in _rows(qt).items():
        data = t.contiguous().view(torch.uint8)
        gathered = ops.all_gather_into_tensor.default(data, *args[1:], **kwargs)
        fields[name] = ops.wait_tensor.default(gathered).view(t.dtype)
    return _rebuild(qt, fields, (fields["qdata"].shape[0], qt.shape[1]))


def _field(t, name):
    if name is None:
        return t
    return t._qdata if name == "_qdata" else getattr(t.params, name)


def _collective(op, qt, args, kwargs):
    # c10d must return a real Work, not a Python composite. Complete the
    # auxiliary fields first and leave the final data transfer asynchronous.
    outputs = args[0]
    scatter = op == torch.ops.c10d.scatter_.default
    rest = args[2:] if scatter else args[1:]
    for i, dst in enumerate(outputs):
        names = [*dst.params._tensor_fields(), "_qdata"] if isinstance(dst, QuantizedTensor) else [None]
        for name in names:
            target = _field(dst, name)
            buffer = target.contiguous().reshape(-1).view(torch.uint8)
            inputs = ()
            if scatter:
                sources = [[_field(t, name).contiguous().reshape(-1).view(torch.uint8)
                            for t in args[1][i]]] if args[1] else []
                inputs = (sources,)
            _, work = op([buffer], *inputs, *rest, **kwargs)
            if not target.is_contiguous() or i < len(outputs) - 1 or name != names[-1]:
                work.wait()
                if not target.is_contiguous():
                    target.copy_(buffer.view(target.dtype).view(target.shape))
    return outputs, work


def register_distributed_ops():
    ops = {
        aten.alias.default: lambda qt, args, kwargs: qt._copy_with(clone_params=False),
        aten.as_strided.default: _as_strided,
        aten.slice.Tensor: _slice,
        aten.split.Tensor: partial(_split, aten.split.Tensor),
        aten.split_with_sizes.default: partial(_split, aten.split_with_sizes.default),
        aten.cat.default: _cat,
        aten.new_zeros.default: _new_zeros,
        aten.constant_pad_nd.default: _pad_rows,
    }
    if torch.distributed.is_available():
        ops[torch.ops._c10d_functional.all_gather_into_tensor.default] = _all_gather
        # _all_gather waits before repacking the scale tiles.
        ops[torch.ops._c10d_functional.wait_tensor.default] = lambda qt, args, kwargs: qt
        for op in (torch.ops.c10d.broadcast_.default, torch.ops.c10d.scatter_.default):
            ops[op] = partial(_collective, op)
    for layout in _LAYOUTS:
        for op, handler in ops.items():
            register_layout_op(op, layout)(handler)
        if layout is not Fp8:
            for op in (aten.view.default, aten.reshape.default):
                register_layout_op(op, layout)(partial(_view, op))
