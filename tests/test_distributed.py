"""Packed weights must survive real row splits, gathers and repeated reshards."""
from dataclasses import replace

import pytest
import torch
import torch.distributed as dist

from comfy_kitchen.tensor import QuantizedTensor, TensorCoreAWQW4A16Layout, TensorCoreSVDQuantW4A4Layout


def _weights(x):
    n, k = x.shape
    for dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        yield QuantizedTensor.from_float(x, "TensorCoreFP8Layout", dtype=dtype)
    for layout in ("TensorCoreNVFP4Layout", "TensorCoreMXFP8Layout", "TensorCoreConvRotW4A4Layout"):
        yield QuantizedTensor.from_float(x, layout)
    yield QuantizedTensor.from_float(x, "TensorWiseINT8Layout")
    yield QuantizedTensor.from_float(x, "TensorWiseINT8Layout", per_channel=True, convrot=True)
    for bits in (3, 4, 5, 6):
        weight = QuantizedTensor.from_float(x, "AsymW4A8Int8Layout", bits=bits)
        if bits == 4:
            correction = torch.randn(k // weight.params.group_size, n, dtype=x.dtype)
            weight = weight._copy_with(params=replace(weight.params, correction=correction))
        yield weight

    data = torch.randint(-128, 128, (n, k // 2), dtype=torch.int8)
    scales = torch.rand(k // 64, n, dtype=x.dtype)
    awq = TensorCoreAWQW4A16Layout.Params(scales, x.dtype, (n, k), zeros=torch.rand_like(scales))
    yield QuantizedTensor(data, "TensorCoreAWQW4A16Layout", awq)
    svd = TensorCoreSVDQuantW4A4Layout.Params(
        scales, x.dtype, (n, k), proj_down=torch.randn(k, 16, dtype=x.dtype),
        proj_up=torch.randn(n, 16, dtype=x.dtype), smooth_factor=torch.rand(k, dtype=x.dtype) + 1,
    )
    yield QuantizedTensor(data, "TensorCoreSVDQuantW4A4Layout", svd)


def _run_distributed(rank, init_method):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.tensor import Shard, distribute_tensor

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=2)
    try:
        mesh = init_device_mesh("cpu", (2,))
        torch.manual_seed(47)
        x = torch.randn(7, 256, dtype=torch.bfloat16)
        for weight in _weights(torch.randn(131, 256, dtype=x.dtype)):
            # Only the source rank has valid codes and scale metadata.
            local = weight.clone()
            if rank:
                local._qdata.zero_()
                for name in local.params._tensor_fields():
                    getattr(local.params, name).zero_()
            dt = distribute_tensor(local, mesh, [Shard(0)])
            assert isinstance(dt.to_local(), QuantizedTensor)
            assert dt.to_local().shape == (66 - rank, 256)
            full = dt.full_tensor()
            assert isinstance(full, QuantizedTensor)
            for name in weight.params._tensor_fields():
                expected_field = getattr(weight.params, name)
                actual_field = getattr(full.params, name)
                assert actual_field.dtype == expected_field.dtype
                torch.testing.assert_close(actual_field.float(), expected_field.float(), rtol=0, atol=0)
            torch.testing.assert_close(full.dequantize(), weight.dequantize(), rtol=0, atol=0)

            model = torch.nn.Linear(256, 131, bias=False)
            model.weight = torch.nn.Parameter(weight, requires_grad=False)
            expected = model(x)
            fully_shard(model, mesh=mesh, reshard_after_forward=True)
            for _ in range(2):
                torch.testing.assert_close(model(x), expected, rtol=0, atol=0)
                assert isinstance(model.weight.to_local(), QuantizedTensor)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="requires Gloo")
def test_uneven_row_sharding(tmp_path):
    torch.multiprocessing.spawn(_run_distributed, args=((tmp_path / "init").as_uri(),), nprocs=2)
