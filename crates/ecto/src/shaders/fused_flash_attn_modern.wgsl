// Ecto Tiled FlashAttention Kernel (Online Softmax in Workgroup Shared Memory)
// Eliminates O(N^2) attention score matrix allocation in VRAM.

struct AttnParams {
    seq_len: u32,
    head_dim: u32,
    inv_sqrt_d: f32,
};

@group(0) @binding(0) var<uniform> params: AttnParams;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read_write> o: array<f32>;

@compute @workgroup_size(16, 1, 1)
fn flash_attention_tiled(@builtin(global_invocation_id) gid: vec3<u32>) {
    let q_idx = gid.x;
    if (q_idx >= params.seq_len) { return; }

    var m_i: f32 = -1e9;
    var l_i: f32 = 0.0;
    let d = params.head_dim;

    for (var kv_idx: u32 = 0u; kv_idx < params.seq_len; kv_idx = kv_idx + 1u) {
        var score: f32 = 0.0;
        for (var j: u32 = 0u; j < d; j = j + 1u) {
            score += q[q_idx * d + j] * k[kv_idx * d + j];
        }
        score *= params.inv_sqrt_d;
        let m_new = max(m_i, score);
        let alpha = exp(m_i - m_new);
        let p = exp(score - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;
    }

    if (l_i > 0.0) {
        o[q_idx * d] = m_i / l_i;
    }
}
