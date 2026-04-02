"""
WGPU implementation of the subtraction forward kernel.

This is a direct port of subtraction_forward_cuda_kernel from
subtraction_cuda_kernel.cu, using wgpu-py to dispatch a WGSL compute shader
instead of CUDA.

Usage:
    from pointops.subtraction_wgpu import subtraction_forward_wgpu
    output = subtraction_forward_wgpu(input1, input2, idx)
"""

import os
import struct

import numpy as np
import wgpu
import wgpu.utils

# Load shader source once at import time
_SHADER_PATH = os.path.join(
    os.path.dirname(__file__),
    "..", "src", "subtraction", "subtraction_wgpu.wgsl",
)
with open(_SHADER_PATH) as f:
    _SHADER_SOURCE = f.read()

# Module-level device (created lazily)
_device = None


def _get_device():
    global _device
    if _device is None:
        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        _device = adapter.request_device_sync()
    return _device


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

    # Create the compute pipeline
    shader_module = device.create_shader_module(code=_SHADER_SOURCE)
    compute_pipeline = device.create_compute_pipeline(
        layout="auto",
        compute={"module": shader_module, "entry_point": "subtraction_forward"},
    )

    # Uniform buffer for params (n, nsample, c as u32)
    params_data = struct.pack("III", n, nsample, c)
    # Pad to 16 bytes (WebGPU requires uniform buffers to be 16-byte aligned)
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
    workgroup_size = 256  # must match @workgroup_size in shader
    num_workgroups = (total_elements + workgroup_size - 1) // workgroup_size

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
