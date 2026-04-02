"""
WGPU implementation of the subtraction forward kernel.

This is a direct port of subtraction_forward_cuda_kernel from
subtraction_cuda_kernel.cu, using wgpu-py to dispatch a WGSL compute shader
instead of CUDA.

Usage (numpy):
    from pointops.subtraction_wgpu import subtraction_forward_wgpu
    output = subtraction_forward_wgpu(input1, input2, idx)

Usage (PyTorch autograd, drop-in replacement for the CUDA version):
    from pointops.subtraction_wgpu import subtraction_wgpu
    output = subtraction_wgpu(input1, input2, idx)
"""

import os
import struct

import numpy as np
import torch
from torch.autograd import Function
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


class SubtractionWgpu(Function):
    """PyTorch autograd wrapper around the WGPU subtraction forward kernel.

    The backward pass falls back to a pure-PyTorch implementation since WGSL
    lacks native f32 atomicAdd (required by the CUDA backward kernel).
    """

    @staticmethod
    def forward(ctx, input1, input2, idx):
        """
        input: input1: (n, c), input2: (n, c), idx: (n, nsample)
        output: (n, nsample, c)
        """
        assert input1.is_contiguous() and input2.is_contiguous()
        ctx.save_for_backward(idx, input1, input2)

        # Move tensors to CPU numpy for the WGPU kernel
        np_input1 = input1.detach().cpu().numpy()
        np_input2 = input2.detach().cpu().numpy()
        np_idx = idx.detach().cpu().to(torch.int32).numpy()

        np_output = subtraction_forward_wgpu(np_input1, np_input2, np_idx)
        return torch.from_numpy(np_output).to(device=input1.device)

    @staticmethod
    def backward(ctx, grad_output):
        """
        input: grad_out: (n, nsample, c)
        output: grad_input1: (n, c), grad_input2: (n, c)

        Pure-PyTorch fallback: WGSL has no native f32 atomicAdd, so we use
        scatter_add_ which achieves the same result as the CUDA atomicAdd
        backward kernel.
        """
        idx, input1, input2 = ctx.saved_tensors
        n, nsample, c = grad_output.shape

        # grad_input1[n_idx, c_idx] += sum over nsample of grad_output[n_idx, s, c_idx]
        grad_input1 = grad_output.sum(dim=1)

        # grad_input2[idx[n_idx, s], c_idx] -= grad_output[n_idx, s, c_idx]
        grad_input2 = torch.zeros_like(input2)
        idx_expanded = idx.unsqueeze(-1).expand(-1, -1, c)  # (n, nsample, c)
        grad_input2.scatter_add_(0, idx_expanded, -grad_output)

        return grad_input1, grad_input2, None


subtraction_wgpu = SubtractionWgpu.apply
