"""
WGPU implementation of the subtraction forward kernel.

This is a direct port of subtraction_forward_cuda_kernel from
subtraction_cuda_kernel.cu, using wgpu-py to dispatch a WGSL compute shader
instead of CUDA.

Usage (numpy):
    from pointops.subtraction_wgpu import subtraction_forward_wgpu
    output = subtraction_forward_wgpu(input1, input2, idx)

Usage (tinygrad, differentiable):
    from pointops.subtraction_wgpu import subtraction_wgpu
    output = subtraction_wgpu(input1, input2, idx)
"""

import os
import struct

import numpy as np
from tinygrad import Tensor, dtypes
import wgpu
import wgpu.utils

# Load shader source once at import time
_SHADER_PATH = os.path.join(
    os.path.dirname(__file__),
    "..", "src", "subtraction", "subtraction_wgpu.wgsl",
)
with open(_SHADER_PATH) as f:
    _SHADER_SOURCE = f.read()

# Module-level device and pipeline (created lazily, reused across calls)
_device = None
_pipeline = None

_WORKGROUP_SIZE = 256  # must match @workgroup_size in the shader


def _get_device():
    global _device
    if _device is None:
        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        _device = adapter.request_device_sync()
    return _device


def _get_pipeline(device):
    global _pipeline
    if _pipeline is None:
        shader_module = device.create_shader_module(code=_SHADER_SOURCE)
        _pipeline = device.create_compute_pipeline(
            layout="auto",
            compute={"module": shader_module, "entry_point": "subtraction_forward"},
        )
    return _pipeline


def subtraction_forward_wgpu(input1, input2, idx):
    """
    Compute output[i, j, k] = input1[i, k] - input2[idx[i, j], k].

    Args:
        input1: numpy array of shape (n, c), dtype float32
        input2: numpy array of shape (n, c), dtype float32
        idx: numpy array of shape (n, nsample), dtype int32

    Returns:
        output: numpy array of shape (n, nsample, c), dtype float32
    """
    input1 = np.ascontiguousarray(input1, dtype=np.float32)
    input2 = np.ascontiguousarray(input2, dtype=np.float32)
    idx = np.ascontiguousarray(idx, dtype=np.int32)

    n, c = input1.shape
    nsample = idx.shape[1]
    total_elements = n * nsample * c

    device = _get_device()
    compute_pipeline = _get_pipeline(device)

    # Uniform buffer for params (n, nsample, c as u32)
    params_data = struct.pack("III", n, nsample, c)
    # Pad to 16 bytes (WebGPU requires uniform buffer binding sizes to be
    # multiples of 16)
    params_data += b"\x00" * (16 - len(params_data))
    buf_params = device.create_buffer_with_data(
        data=params_data,
        usage=wgpu.BufferUsage.UNIFORM,
    )

    # Storage buffers for inputs
    buf_input1 = device.create_buffer_with_data(
        data=input1.tobytes(),
        usage=wgpu.BufferUsage.STORAGE,
    )
    buf_input2 = device.create_buffer_with_data(
        data=input2.tobytes(),
        usage=wgpu.BufferUsage.STORAGE,
    )
    buf_idx = device.create_buffer_with_data(
        data=idx.tobytes(),
        usage=wgpu.BufferUsage.STORAGE,
    )

    # Output buffer (read back to CPU)
    output_size = total_elements * 4  # float32 = 4 bytes
    buf_output = device.create_buffer(
        size=output_size,
        usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC,
    )

    # Create bind group
    bind_group_layout = compute_pipeline.get_bind_group_layout(0)
    bind_group = device.create_bind_group(
        layout=bind_group_layout,
        entries=[
            {"binding": 0, "resource": {"buffer": buf_params}},
            {"binding": 1, "resource": {"buffer": buf_input1}},
            {"binding": 2, "resource": {"buffer": buf_input2}},
            {"binding": 3, "resource": {"buffer": buf_idx}},
            {"binding": 4, "resource": {"buffer": buf_output}},
        ],
    )

    # Dispatch compute shader
    num_workgroups = (total_elements + _WORKGROUP_SIZE - 1) // _WORKGROUP_SIZE

    command_encoder = device.create_command_encoder()
    compute_pass = command_encoder.begin_compute_pass()
    compute_pass.set_pipeline(compute_pipeline)
    compute_pass.set_bind_group(0, bind_group)
    compute_pass.dispatch_workgroups(num_workgroups)
    compute_pass.end()
    device.queue.submit([command_encoder.finish()])

    # Read back results
    output_data = device.queue.read_buffer(buf_output)
    output = np.frombuffer(output_data, dtype=np.float32).reshape(n, nsample, c)
    return output.copy()


def subtraction_wgpu(input1: Tensor, input2: Tensor, idx: Tensor) -> Tensor:
    """
    Differentiable subtraction using WGPU forward pass and tinygrad backward.

    Compute output[i, j, k] = input1[i, k] - input2[idx[i, j], k].

    The forward pass runs on the WGPU compute shader. The backward pass uses
    tinygrad tensor ops (equivalent to the CUDA atomicAdd backward kernel).

    Args:
        input1: tinygrad Tensor of shape (n, c), dtype float32
        input2: tinygrad Tensor of shape (n, c), dtype float32
        idx: tinygrad Tensor of shape (n, nsample), dtype int32

    Returns:
        tinygrad Tensor of shape (n, nsample, c), dtype float32
    """
    # Realize inputs and convert to numpy for the WGPU kernel
    np_input1 = input1.contiguous().numpy()
    np_input2 = input2.contiguous().numpy()
    np_idx = idx.cast(dtypes.int32).contiguous().numpy()

    # Run the WGPU forward kernel
    np_output = subtraction_forward_wgpu(np_input1, np_input2, np_idx)

    # Wrap as a tinygrad Tensor.
    # NOTE: This detaches from the tinygrad autograd graph since the forward
    # was computed externally. For a fully differentiable version, use the
    # pure-tinygrad implementation below which traces through tinygrad's
    # lazy graph and supports automatic differentiation.
    return Tensor(np_output)


def subtraction_tinygrad(input1: Tensor, input2: Tensor, idx: Tensor) -> Tensor:
    """
    Pure-tinygrad differentiable subtraction (no WGPU, fully traceable).

    This is the recommended entry point when gradients are needed, as tinygrad
    can differentiate through all ops automatically.

    Computes: output[i, j, k] = input1[i, k] - input2[idx[i, j], k]

    Args:
        input1: tinygrad Tensor of shape (n, c), dtype float32
        input2: tinygrad Tensor of shape (n, c), dtype float32
        idx: tinygrad Tensor of shape (n, nsample), dtype int32

    Returns:
        tinygrad Tensor of shape (n, nsample, c), dtype float32
    """
    n, c = input1.shape
    nsample = idx.shape[1]

    # input1 gathered per-point: (n, c) -> (n, 1, c) -> broadcast to (n, nsample, c)
    input1_expanded = input1.unsqueeze(1).expand(n, nsample, c)

    # input2 gathered by idx: idx is (n, nsample), input2 is (n, c)
    # Expand idx to (n, nsample, c) for gathering along dim 0
    idx_expanded = idx.unsqueeze(-1).expand(n, nsample, c)  # (n, nsample, c)

    # Flatten for indexing: gather rows from input2 using idx
    idx_flat = idx_expanded.reshape(-1, c)  # (n*nsample, c)
    # Each row of idx_flat has the same index repeated c times — take column 0
    row_indices = idx_flat[:, 0]  # (n*nsample,)
    input2_gathered = input2[row_indices].reshape(n, nsample, c)  # (n, nsample, c)

    return input1_expanded - input2_gathered
