// Ecto Legacy-Safe Fused Kernel (2016+ GPUs: GTX 10-series, Tesla P100, AMD RX 480/580)
// Fits strictly within 16KB workgroup shared memory and uses pure FP32 + packed INT8 weights.

struct Params {
    dim: u32,
    scale: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x_in: array<f32>;
@group(0) @binding(2) var<storage, read> w_packed_i8: array<u32>;
@group(0) @binding(3) var<storage, read_write> y_out: array<f32>;

var<workgroup> tile_x: array<f32, 64>;

@compute @workgroup_size(8, 8, 1)
fn fused_linear_rmsnorm_gelu(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = gid.y;
    let col = gid.x;
    let dim = params.dim;
    if (row >= dim || col >= dim) { return; }

    var acc: f32 = 0.0;
    let chunks = dim / 4u;
    for (var k: u32 = 0u; k < chunks; k = k + 1u) {
        let packed = w_packed_i8[(k * dim + col)];
        let w0 = f32(extractBits(i32(packed), 0u, 8u)) * params.scale;
        let w1 = f32(extractBits(i32(packed), 8u, 8u)) * params.scale;
        let w2 = f32(extractBits(i32(packed), 16u, 8u)) * params.scale;
        let w3 = f32(extractBits(i32(packed), 24u, 8u)) * params.scale;
        let base = row * dim + k * 4u;
        acc += x_in[base] * w0 + x_in[base + 1u] * w1 + x_in[base + 2u] * w2 + x_in[base + 3u] * w3;
    }

    let norm = acc * inverseSqrt(acc * acc + 1e-5);
    let gelu = 0.5 * norm * (1.0 + tanh(clamp(0.79788456 * (norm + 0.044715 * norm * norm * norm), -10.0, 10.0)));
    y_out[row * dim + col] = gelu;
}
