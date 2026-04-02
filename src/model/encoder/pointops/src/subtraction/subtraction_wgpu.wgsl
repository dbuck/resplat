// WGPU compute shader equivalent of subtraction_forward_cuda_kernel
//
// CUDA original:
//   __global__ void subtraction_forward_cuda_kernel(
//       int n, int nsample, int c,
//       const float *input1, const float *input2, const int *idx, float *output)
//
// Computes: output[n_idx, nsample_idx, c_idx] = input1[n_idx, c_idx] - input2[idx[n_idx, nsample_idx], c_idx]

struct Params {
    n: u32,
    nsample: u32,
    c: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> input1: array<f32>;
@group(0) @binding(2) var<storage, read> input2: array<f32>;
@group(0) @binding(3) var<storage, read> idx: array<i32>;
@group(0) @binding(4) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(256)
fn subtraction_forward(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let index = global_id.x;
    let total = params.n * params.nsample * params.c;
    if (index >= total) {
        return;
    }

    let c_idx = index % params.c;
    let nsample_idx = (index / params.c) % params.nsample;
    let n_idx = index / (params.nsample * params.c);

    let idx_idx = n_idx * params.nsample + nsample_idx;
    let input1_idx = n_idx * params.c + c_idx;
    let input2_idx = u32(idx[idx_idx]) * params.c + c_idx;

    output[index] = input1[input1_idx] - input2[input2_idx];
}
