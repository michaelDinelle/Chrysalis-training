"""Metal kernels for a Mac, for two jobs:

- Decoding (one token at a time), where the compiled PyTorch step is bound by the number of GPU dispatches, not by
  memory: ~570 kernels per token, a few microseconds each. Each op here does in a few dispatches what PyTorch does in
  many, reading every weight once and in place. Each is a torch custom op (opaque to torch.compile, so the compiled
  decoding step calls it without a graph break).
- Scoring evaluation packs (eval/core.py): the chunked delta rule's recurrence (~10 PyTorch ops per chunk index), and
  fused runs of the elementwise ops around the matmuls (norms, gates, routing, SwiGLU, depth-attention merges). Most
  reproduce the PyTorch MPS ops they replace bit for bit, reductions included (summed in the order of PyTorch's
  ReduceOps.metal); tests/test_metal.py checks each against its PyTorch path.

Each op's reference is the PyTorch code path it replaces, in chrysalis/model.py or kernels/reference.py;
tests/test_metal.py checks them against each other. bf16 roundings sit where the PyTorch path has them (each matmul's
output; a fused elementwise chain rounds once at the end), so the two agree to bf16 precision.

Requires the MPS backend (Apple GPU, Metal 3.1 for bfloat); `available()` says whether these ops can run.
"""
import torch
import torch.nn.functional as F

_SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

inline void load8(device const bfloat* p, thread float4& a, thread float4& b) {  // 8 bf16 in one 16-byte load
    uint4 r = *(device const uint4*)p;
    a = float4(as_type<float>(r.x << 16), as_type<float>(r.x & 0xffff0000u), as_type<float>(r.y << 16),
               as_type<float>(r.y & 0xffff0000u));
    b = float4(as_type<float>(r.z << 16), as_type<float>(r.z & 0xffff0000u), as_type<float>(r.w << 16),
               as_type<float>(r.w & 0xffff0000u));
}

inline float log1p_(float y) {  // Metal has no log1p; Kahan's identity keeps it accurate for small y
    float u = 1.0f + y;
    return u == 1.0f ? y : log(u) * y / (u - 1.0f);
}

// MoE router for one token: 32 x simdgroup dot products, sqrt(softplus) scores, top-k of score + bias (largest first),
// weights = the chosen scores normalized to sum 1. One threadgroup, one simdgroup per expert (E <= 32), D <= 1024: a
// single threadgroup is latency-bound, so the input is staged once and each lane issues all its loads together.
kernel void moe_route(device const float* x [[buffer(0)]],        // [D] the token
                      device const bfloat* wr [[buffer(1)]],      // [E, D] router weight
                      device const float* bias [[buffer(2)]],     // [E] selection bias (picks, never weights)
                      device int* idx [[buffer(3)]],              // [K] chosen experts
                      device float* w [[buffer(4)]],              // [K] their weights
                      constant uint& D [[buffer(5)]],
                      constant uint& E [[buffer(6)]],
                      constant uint& K [[buffer(7)]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float xs[1024];
    threadgroup float score[32];
    if (tid < D) xs[tid] = float(bfloat(x[tid]));  // the input rounded to bf16, as autocast does
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < E) {
        device const bfloat* row = wr + ulong(sg) * D;
        float4 a[4], b[4];
        uint n = D / 256;  // 16-byte loads, at most 4 per lane, all issued before any is used
        for (uint j = 0; j < n; j++) load8(row + j * 256 + lane * 8, a[j], b[j]);
        float acc = 0;
        for (uint j = 0; j < n; j++) {
            uint i = j * 256 + lane * 8;
            acc += dot(a[j], *(threadgroup float4*)(xs + i)) + dot(b[j], *(threadgroup float4*)(xs + i + 4));
        }
        acc = simd_sum(acc);
        if (lane == 0) {
            float l = float(bfloat(acc));                     // the router matmul's bf16 output
            score[sg] = sqrt(l > 20.0f ? l : log1p_(exp(l)));  // sqrt(softplus), softplus's threshold as in torch
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {  // top-k in one simdgroup, a lane per expert (a serial loop on one thread took 11 us)
        threadgroup int picked[8];
        float sc = lane < E ? score[lane] : 0.0f, v = lane < E ? sc + bias[lane] : -INFINITY, total = 0;
        for (uint j = 0; j < K; j++) {
            uint pick = simd_min(v == simd_max(v) ? lane : 1024u);  // the best; ties go to the lower index
            total += simd_shuffle(sc, pick);
            if (lane == pick) v = -INFINITY;
            if (lane == 0) picked[j] = int(pick);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < K) { idx[lane] = picked[lane]; w[lane] = score[picked[lane]] / total; }
    }
}

// Gate and up projections of the K chosen experts and the shared expert, then silu(min(g, c)) * clamp(u, -c, c).
// One simdgroup per hidden unit (expert slot K is the shared expert); the input, rounded to bf16, staged once per
// threadgroup; weights read 16 bytes per lane.
kernel void moe_gate_up(device const float* x [[buffer(0)]],      // [D]
                        device const bfloat* wgu [[buffer(1)]],   // [E, 2F, D] routed gate (rows 0..F-1) and up
                        device const bfloat* sg_w [[buffer(2)]],  // [F, D] shared gate
                        device const bfloat* su_w [[buffer(3)]],  // [F, D] shared up
                        device const int* idx [[buffer(4)]],      // [K]
                        device bfloat* h [[buffer(5)]],           // [K + 1, F]
                        constant uint& D [[buffer(6)]],
                        constant uint& F [[buffer(7)]],
                        constant uint& K [[buffer(8)]],
                        constant float& c [[buffer(9)]],
                        uint tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint ntid [[threads_per_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint nsg [[simdgroups_per_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float xs[1024];
    for (uint i = tid; i < D; i += ntid) xs[i] = float(bfloat(x[i]));  // the input rounded to bf16, as autocast does
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row = tg * nsg + sg, e = row / F, r = row % F;
    if (e > K) return;
    device const bfloat* g;
    device const bfloat* u;
    if (e < K) {
        device const bfloat* base = wgu + ulong(idx[e]) * 2 * F * D;
        g = base + ulong(r) * D;
        u = base + ulong(F + r) * D;
    } else {
        g = sg_w + ulong(r) * D;
        u = su_w + ulong(r) * D;
    }
    float ag = 0, au = 0;
    for (uint i = lane * 8; i < D; i += 256) {
        float4 g0, g1, u0, u1;
        load8(g + i, g0, g1);
        load8(u + i, u0, u1);
        float4 x0 = *(threadgroup float4*)(xs + i), x1 = *(threadgroup float4*)(xs + i + 4);
        ag += dot(g0, x0) + dot(g1, x1);
        au += dot(u0, x0) + dot(u1, x1);
    }
    ag = simd_sum(ag);
    au = simd_sum(au);
    if (lane == 0) {
        float gv = min(float(bfloat(ag)), c), uv = clamp(float(bfloat(au)), -c, c);
        h[row] = bfloat(gv / (1.0f + exp(-gv)) * uv);
    }
}

// Down projections of the K chosen experts and the shared expert, mixed: y = sum_j w_j down_j(h_j) + shared(h_K).
// One simdgroup per output; the hidden units staged once per threadgroup.
kernel void moe_down(device const bfloat* h [[buffer(0)]],        // [K + 1, F]
                     device const bfloat* wd [[buffer(1)]],       // [E, D, F]
                     device const bfloat* sd_w [[buffer(2)]],     // [D, F] shared down
                     device const int* idx [[buffer(3)]],         // [K]
                     device const float* w [[buffer(4)]],         // [K]
                     device float* y [[buffer(5)]],               // [D]
                     constant uint& D [[buffer(6)]],
                     constant uint& F [[buffer(7)]],
                     constant uint& K [[buffer(8)]],
                     uint tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint ntid [[threads_per_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint nsg [[simdgroups_per_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float hs[4096];
    for (uint i = tid; i < (K + 1) * F; i += ntid) hs[i] = float(h[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint o = tg * nsg + sg;
    if (o >= D) return;
    float routed = 0, shared = 0;
    for (uint e = 0; e <= K; e++) {
        device const bfloat* row = (e < K ? wd + ulong(idx[e]) * D * F : sd_w) + ulong(o) * F;
        float acc = 0;
        for (uint i = lane * 8; i < F; i += 256) {
            float4 a, b;
            load8(row + i, a, b);
            acc += dot(a, *(threadgroup float4*)(hs + e * F + i)) + dot(b, *(threadgroup float4*)(hs + e * F + i + 4));
        }
        float v = float(bfloat(simd_sum(acc)));  // the matmul's bf16 output
        if (e < K) routed += v * w[e]; else shared = v;
    }
    if (lane == 0) y[o] = routed + shared;
}

// Attention for one decoded token over its cached keys 0..pos (not the whole buffer), GQA, head dim 128, split
// flash-decoding style: threadgroup (head, split) runs an online softmax over its slice of the keys, a simdgroup per
// key, and leaves (max, sum, weighted values); attend_combine merges the splits. Scores and softmax in fp32.
kernel void attend_partial(device const bfloat* q [[buffer(0)]],       // [H, 128]
                           device const bfloat* kc [[buffer(1)]],      // [slots, KVH, 128]
                           device const bfloat* vc [[buffer(2)]],      // [slots, KVH, 128]
                           device const long* pos [[buffer(3)]],       // [1] the token's position
                           device float* part [[buffer(4)]],           // [H, NS, 4 + 128]: max, sum, -, -, values
                           constant uint& H [[buffer(5)]],
                           constant uint& KVH [[buffer(6)]],
                           constant uint& NS [[buffer(7)]],
                           constant uint& chunk [[buffer(8)]],
                           uint g [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint nsg [[simdgroups_per_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tm[32], tl[32];
    threadgroup float4 tacc[32 * 32];
    uint h = g / NS, sp = g % NS, kvh = h / (H / KVH), lo = sp * chunk, hi = min(lo + chunk, uint(pos[0]) + 1);
    float4 qv = float4(*(device const bfloat4*)(q + h * 128 + lane * 4));
    float m = -INFINITY, l = 0;
    float4 acc = 0;
    for (uint j = lo + sg; j < hi; j += nsg) {
        uint at = (j * KVH + kvh) * 128 + lane * 4;
        float s = simd_sum(dot(qv, float4(*(device const bfloat4*)(kc + at)))) / sqrt(128.0f);
        float mn = max(m, s), a = exp(m - mn), b = exp(s - mn);
        acc = acc * a + b * float4(*(device const bfloat4*)(vc + at));
        l = l * a + b;
        m = mn;
    }
    if (lane == 0) { tm[sg] = m; tl[sg] = l; }
    tacc[sg * 32 + lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float M = -INFINITY, L = 0;
        for (uint i = 0; i < nsg; i++) M = max(M, tm[i]);
        float4 A = 0;
        for (uint i = 0; i < nsg; i++) {
            float f = tm[i] == -INFINITY ? 0.0f : exp(tm[i] - M);  // a simdgroup with no keys adds nothing
            L += tl[i] * f;
            A += tacc[i * 32 + lane] * f;
        }
        device float* out = part + ulong(g) * 132;
        if (lane == 0) { out[0] = M; out[1] = L; }
        *(device float4*)(out + 4 + lane * 4) = A;
    }
}

// Merges attend_partial's splits for each head: y = values / sum, rounded to bf16; with a sink logit, times
// sigmoid(lse - sink) rounded to bf16 (Attention.forward). One simdgroup per head.
kernel void attend_combine(device const float* part [[buffer(0)]],    // [H, NS, 132]
                           device const float* sink [[buffer(1)]],    // [H]
                           device bfloat* y [[buffer(2)]],            // [H, 128]
                           constant uint& NS [[buffer(3)]],
                           constant uint& use_sink [[buffer(4)]],
                           uint h [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    float M = -INFINITY, L = 0;
    for (uint s = 0; s < NS; s++) M = max(M, part[(h * NS + s) * 132]);
    float4 A = 0;
    for (uint s = 0; s < NS; s++) {
        device const float* p = part + (h * NS + s) * 132;
        float f = p[0] == -INFINITY ? 0.0f : exp(p[0] - M);
        L += p[1] * f;
        A += *(device const float4*)(p + 4 + lane * 4) * f;
    }
    bfloat4 out = bfloat4(A / L);
    if (use_sink) out = bfloat4(float4(out) * float(bfloat(1.0f / (1.0f + exp(sink[h] - M - log(L))))));
    *(device bfloat4*)(y + h * 128 + lane * 4) = out;
}

// One decoding step of a Gated DeltaNet layer after its qkv projection (LinearAttention._recurrent for one token):
// beta and the decay from the layer input, the causal short convolution over the cached window, silu, L2-normalized
// q (scaled) and k, the delta-rule update of the state, the read-out, and the output RMSNorm. One threadgroup (1024
// threads) per head; thread (sg, lane) holds rows sg*4.. and columns lane*4.. of the head's 128 x 128 state.
kernel void gdn_decode(device const float* x [[buffer(0)]],         // [D] the layer input
                       device const bfloat* u [[buffer(1)]],        // [3, H, 128] the qkv projection
                       device const bfloat* wb [[buffer(2)]],       // [H, D] beta projection
                       device const bfloat* wa [[buffer(3)]],       // [H, D] decay projection
                       device const float* conv_w [[buffer(4)]],    // [3 * H * 128, 4] taps, oldest first
                       device const bfloat* conv_in [[buffer(5)]],  // [3, 3 * H * 128] the previous 3 qkv rows
                       device const float* S_in [[buffer(6)]],      // [H, 128, 128]
                       device const float* A_log [[buffer(7)]],     // [H]
                       device const float* dt_bias [[buffer(8)]],   // [H]
                       device const float* onorm_w [[buffer(9)]],   // [128] (gain - 1)
                       device float* o [[buffer(10)]],              // [H, 128]
                       device bfloat* conv_out [[buffer(11)]],      // [3, 3 * H * 128]
                       device float* S_out [[buffer(12)]],          // [H, 128, 128]
                       constant uint& D [[buffer(13)]],
                       constant uint& H [[buffer(14)]],
                       uint h [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float qkv[3 * 128];
    threadgroup float red[32 * 128];
    threadgroup float sc[4];  // beta, decay, |q|^2, |k|^2
    uint C = 3 * H * 128;
    if (sg < 2) {  // beta = sigmoid(b x) and decay = -exp(A_log) softplus(a x + dt_bias), each rounded to bf16
        device const bfloat* w = (sg == 0 ? wb : wa) + ulong(h) * D;
        float acc = 0;
        for (uint i = lane * 4; i < D; i += 128)
            acc += dot(float4(*(device const bfloat4*)(w + i)), float4(bfloat4(*(device const float4*)(x + i))));
        acc = float(bfloat(simd_sum(acc)));
        if (lane == 0) {
            float z = acc + dt_bias[h];
            sc[sg] = sg == 0 ? float(bfloat(1.0f / (1.0f + exp(-acc))))
                             : float(bfloat(-exp(A_log[h]) * (z > 20.0f ? z : log1p_(exp(z)))));
        }
    }
    if (tid < 384) {  // this head's q, k and v channels: 4-tap causal convolution, silu, bf16; slide the window
        uint ch = (tid / 128) * H * 128 + h * 128 + tid % 128;
        float4 w4 = *(device const float4*)(conv_w + ulong(ch) * 4);
        float y = float(conv_in[ch]) * w4.x + float(conv_in[C + ch]) * w4.y + float(conv_in[2 * C + ch]) * w4.z
                  + float(u[ch]) * w4.w;
        qkv[tid] = float(bfloat(y / (1.0f + exp(-y))));
        conv_out[ch] = conv_in[C + ch];
        conv_out[C + ch] = conv_in[2 * C + ch];
        conv_out[2 * C + ch] = u[ch];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 2) {
        float4 v4 = *(threadgroup float4*)(qkv + sg * 128 + lane * 4);
        float ss = simd_sum(dot(v4, v4));
        if (lane == 0) sc[2 + sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256) {  // F.normalize (x / max(|x|, 1e-12)), bf16; q times 128^-0.5
        float v = float(bfloat(qkv[tid] / max(sqrt(sc[2 + tid / 128]), 1e-12f)));
        qkv[tid] = tid < 128 ? v * 0.08838834764831845f : v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g = exp(sc[1]), beta = sc[0];
    device const float* Sh = S_in + ulong(h) * 128 * 128;
    float4 rows[4], ks = 0;
    for (uint r = 0; r < 4; r++) {  // S = S * exp(decay); k^T S
        uint k = sg * 4 + r;
        rows[r] = *(device const float4*)(Sh + k * 128 + lane * 4) * g;
        ks += qkv[128 + k] * rows[r];
    }
    *(threadgroup float4*)(red + sg * 128 + lane * 4) = ks;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 tot = 0;
    for (uint i = 0; i < 32; i++) tot += *(threadgroup float4*)(red + i * 128 + lane * 4);
    float4 delta = beta * (*(threadgroup float4*)(qkv + 256 + lane * 4) - tot);
    device float* So = S_out + ulong(h) * 128 * 128;
    float4 op = 0;
    for (uint r = 0; r < 4; r++) {  // S += beta k (v - k^T S); o = q^T S
        uint k = sg * 4 + r;
        rows[r] += qkv[128 + k] * delta;
        *(device float4*)(So + k * 128 + lane * 4) = rows[r];
        op += qkv[k] * rows[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    *(threadgroup float4*)(red + sg * 128 + lane * 4) = op;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {  // o in bf16, then RMSNorm (eps 1e-6) with gain (1 + w) in bf16, fp32 out, as onorm under autocast
        float4 ov = 0;
        for (uint i = 0; i < 32; i++) ov += *(threadgroup float4*)(red + i * 128 + lane * 4);
        float4 ob = float4(bfloat4(ov));
        float ms = simd_sum(dot(ob, ob)) / 128.0f;
        float4 gain = float4(bfloat4(1.0f + *(device const float4*)(onorm_w + lane * 4)));
        *(device float4*)(o + h * 128 + lane * 4) = ob / sqrt(ms + 1e-6f) * gain;
    }
}
"""

# Kernels for scoring evaluation packs. Each reproduces the PyTorch operations it replaces, rounding where they round:
# fp32 math with each multiply and add rounded on its own and PyTorch's exp, log, sqrt and division (safe math, no
# contraction: on MPS these match PyTorch bitwise), and bf16 values wherever autocast casts to bf16 (a bf16 matmul on
# MPS is the fp32 product rounded once). Only the order of long sums differs, so results agree to fp32 rounding.
_EVAL_SOURCE = r"""
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#include <metal_stdlib>
using namespace metal;

inline float bf(float x) { return float(bfloat(x)); }

inline void round_bf(thread simdgroup_float8x8& m) {  // this thread's two elements, rounded to bf16
    thread auto& e = m.thread_elements();
    e[0] = bf(e[0]);
    e[1] = bf(e[1]);
}

// The chunked gated delta rule's recurrence over a pack's segments (chrysalis.model.chunk_gated_delta_packed under
// autocast), chunk by chunk: vn = bf16(u - bf16(w bf16(S))); o = bf16(bf16(qg bf16(S)) + bf16(P vn));
// S = S gl + bf16(kd^T vn), S in fp32. Threadgroup (16 value columns of the state, head, segment), 4 simdgroups on
// 8 x 8 fp32 simdgroup matrices; the state block and vn in threadgroup memory. Segments are sorted by chunk count,
// so segment s's chunk j is at step_off[j] + s.
kernel void gdn_recurrence(device const float* w [[buffer(0)]],      // [NC, H, 64, 128] (bf16 values)
                           device const float* u [[buffer(1)]],      // [NC, H, 64, 128] (bf16 values)
                           device const float* qg [[buffer(2)]],     // [NC, H, 64, 128] (bf16 values)
                           device const float* kd [[buffer(3)]],     // [NC, H, 64, 128] (bf16 values)
                           device const float* P [[buffer(4)]],      // [NC, H, 64, 64] (bf16 values)
                           device const float* gl [[buffer(5)]],     // [NC, H]
                           device const int* step_off [[buffer(6)]], // [steps]
                           device const int* nch [[buffer(7)]],      // [segments]
                           device const int* src [[buffer(8)]],      // [segments]: initial state's row in S_in, or -1
                           device const float* S_in [[buffer(9)]],   // [*, H, 128, 128]
                           device float* S_out [[buffer(10)]],       // [segments, H, 128, 128]: final states
                           device float* o [[buffer(11)]],           // [NC, H, 64, 128]
                           constant uint& H [[buffer(12)]],
                           constant uint& keep [[buffer(13)]],       // write the final states (continuations follow)
                           uint3 tg [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float S[128 * 16];
    threadgroup float V[64 * 16];
    uint vb = tg.x, h = tg.y, seg = tg.z;
    int s0 = src[seg];
    for (uint i = tid; i < 128 * 16; i += 128)
        S[i] = s0 < 0 ? 0.0f : S_in[((ulong(s0) * H + h) * 128 + i / 16) * 128 + vb * 16 + i % 16];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int j = 0; j < nch[seg]; j++) {
        ulong ch = ulong(step_off[j] + seg) * H + h;
        device const float* wc = w + ch * 8192;
        simdgroup_float8x8 acc[2][2];
        for (uint a = 0; a < 2; a++) for (uint b = 0; b < 2; b++) acc[a][b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k = 0; k < 128; k += 8) {  // w bf16(S), rows 16 sg..16 sg + 15
            simdgroup_float8x8 A[2], B[2];
            for (uint a = 0; a < 2; a++) simdgroup_load(A[a], wc + (16 * sg + 8 * a) * 128 + k, 128);
            for (uint b = 0; b < 2; b++) { simdgroup_load(B[b], S + k * 16 + 8 * b, 16); round_bf(B[b]); }
            for (uint a = 0; a < 2; a++) for (uint b = 0; b < 2; b++) simdgroup_multiply_accumulate(acc[a][b], A[a], B[b], acc[a][b]);
        }
        for (uint a = 0; a < 2; a++) for (uint b = 0; b < 2; b++) simdgroup_store(acc[a][b], V + (16 * sg + 8 * a) * 16 + 8 * b, 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const float* uc = u + ch * 8192 + vb * 16;
        for (uint i = tid; i < 64 * 16; i += 128) V[i] = bf(uc[(i / 16) * 128 + i % 16] - bf(V[i]));  // vn
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const float* qc = qg + ch * 8192;
        device const float* pc = P + ch * 4096;
        simdgroup_float8x8 t3[2][2];
        for (uint a = 0; a < 2; a++) for (uint b = 0; b < 2; b++) {
            acc[a][b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            t3[a][b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint k = 0; k < 128; k += 8) {  // qg bf16(S)
            simdgroup_float8x8 A[2], B[2];
            for (uint a = 0; a < 2; a++) simdgroup_load(A[a], qc + (16 * sg + 8 * a) * 128 + k, 128);
            for (uint b = 0; b < 2; b++) { simdgroup_load(B[b], S + k * 16 + 8 * b, 16); round_bf(B[b]); }
            for (uint a = 0; a < 2; a++) for (uint b = 0; b < 2; b++) simdgroup_multiply_accumulate(acc[a][b], A[a], B[b], acc[a][b]);
        }
        for (uint k = 0; k < 64; k += 8) {  // P vn
            simdgroup_float8x8 A[2], B[2];
            for (uint a = 0; a < 2; a++) simdgroup_load(A[a], pc + (16 * sg + 8 * a) * 64 + k, 64);
            for (uint b = 0; b < 2; b++) simdgroup_load(B[b], V + k * 16 + 8 * b, 16);
            for (uint a = 0; a < 2; a++) for (uint b = 0; b < 2; b++) simdgroup_multiply_accumulate(t3[a][b], A[a], B[b], t3[a][b]);
        }
        device float* oc = o + ch * 8192 + vb * 16;
        for (uint a = 0; a < 2; a++) for (uint b = 0; b < 2; b++) {
            thread auto& e2 = acc[a][b].thread_elements();
            thread auto& e3 = t3[a][b].thread_elements();
            e2[0] = bf(bf(e2[0]) + bf(e3[0]));
            e2[1] = bf(bf(e2[1]) + bf(e3[1]));
            simdgroup_store(acc[a][b], oc + (16 * sg + 8 * a) * 128 + 8 * b, 128);
        }
        simdgroup_float8x8 t4[4][2];  // kd^T vn, rows 32 sg..32 sg + 31
        for (uint a = 0; a < 4; a++) for (uint b = 0; b < 2; b++) t4[a][b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        device const float* kc = kd + ch * 8192;
        for (uint k = 0; k < 64; k += 8) {
            simdgroup_float8x8 A[4], B[2];
            for (uint a = 0; a < 4; a++) simdgroup_load(A[a], kc + k * 128 + 32 * sg + 8 * a, 128, ulong2(0, 0), true);
            for (uint b = 0; b < 2; b++) simdgroup_load(B[b], V + k * 16 + 8 * b, 16);
            for (uint a = 0; a < 4; a++) for (uint b = 0; b < 2; b++) simdgroup_multiply_accumulate(t4[a][b], A[a], B[b], t4[a][b]);
        }
        float g = gl[ch];
        for (uint a = 0; a < 4; a++) for (uint b = 0; b < 2; b++) {  // S gl + bf16(kd^T vn), still the old S
            simdgroup_float8x8 T;
            simdgroup_load(T, S + (32 * sg + 8 * a) * 16 + 8 * b, 16);
            thread auto& e = T.thread_elements();
            thread auto& d = t4[a][b].thread_elements();
            e[0] = e[0] * g + bf(d[0]);
            e[1] = e[1] * g + bf(d[1]);
            t4[a][b] = T;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint a = 0; a < 4; a++) for (uint b = 0; b < 2; b++) simdgroup_store(t4[a][b], S + (32 * sg + 8 * a) * 16 + 8 * b, 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (keep)
        for (uint i = tid; i < 128 * 16; i += 128)
            S_out[((ulong(seg) * H + h) * 128 + i / 16) * 128 + vb * 16 + i % 16] = S[i];
}

// A pack's routed experts, mixed as the CUDA path mixes them: y[t] = the sum over the token's slots j, in order, of
// w[t, j] out[pos[t * K + j]] (fp32, each product and sum rounded), from the experts' bf16 output rows. One thread
// per 4 channels of a token.
kernel void moe_combine(device const bfloat* out [[buffer(0)]],  // [P, D] expert outputs (padded rows)
                        device const long* pos [[buffer(1)]],    // [T * K] each assignment's row in out
                        device const float* w [[buffer(2)]],     // [T, K] routing weights
                        device float* y [[buffer(3)]],           // [T, D]
                        constant uint& T [[buffer(4)]],
                        constant uint& D [[buffer(5)]],
                        constant uint& K [[buffer(6)]],
                        uint i [[thread_position_in_grid]]) {
    uint t = i / (D / 4), c = (i % (D / 4)) * 4;
    if (t >= T) return;
    float4 acc = 0;
    for (uint j = 0; j < K; j++)
        acc = acc + float4(*(device const bfloat4*)(out + pos[t * K + j] * D + c)) * w[t * K + j];
    *(device float4*)(y + ulong(t) * D + c) = acc;
}
// MoE._experts_portable's rows for its grouped matmuls: xs[r] = x[src[r]], zeros where src[r] == N. Four bf16 a thread.
kernel void moe_rows(device const uint2* x [[buffer(0)]],  // [N, D / 4]
                     device const long* src [[buffer(1)]],  // [R]
                     device uint2* xs [[buffer(2)]],        // [R, D / 4]
                     constant uint& N [[buffer(3)]],
                     constant uint& D4 [[buffer(4)]],
                     uint t [[thread_position_in_grid]]) {
    long s = src[t / D4];
    xs[t] = s < long(N) ? x[ulong(s) * D4 + t % D4] : uint2(0);
}
// RMSNorm statistics as PyTorch computes them on MPS for a norm without a weight (layer_norm.cpp's rms_norm_composite:
// 1 / sqrt(mean(x * x) + eps)), the mean summed in the order of the reduction kernel it dispatches
// (ReduceOps.metal): rows of 128 by sum_reduction_inner_chunk, 8 lanes a row; longer rows by sum_reduction_inner.
// Rows of 128: this lane (l = lane % 8) holds quads l, l + 8, l + 16, l + 24 of its row in v; every lane of the
// simdgroup calls it (4 rows); returns the row's 1 / sqrt(mean + eps) on all 8 of its lanes.
inline float rms128(thread const float* v, uint lane, float eps) {
    float acc = 0;
    for (uint i = 0; i < 16; i++) acc += v[i] * v[i];
    acc = acc + simd_shuffle_down(acc, 4);
    acc = acc + simd_shuffle_down(acc, 2);
    acc = acc + simd_shuffle_down(acc, 1);
    return 1 / sqrt(simd_shuffle(acc, lane & ~7u) / 128.0f + eps);
}

// GatedNorm's first half (fp32 input): n = rms_norm(x) * (1 + w) in fp32, and n in bf16 for the gate's down
// projection. A simdgroup a row, its mean summed as sum_reduction_inner does (8 chains a lane, then simd_sum).
kernel void gated_norm_in(device const float* x [[buffer(0)]],  // [M, D]
                          device const float* w [[buffer(1)]],  // [D] (zero-centred)
                          device float* n [[buffer(2)]],        // [M, D]
                          device bfloat* nb [[buffer(3)]],      // [M, D]
                          constant uint& M [[buffer(4)]],
                          constant uint& D [[buffer(5)]],
                          constant float& eps [[buffer(6)]],
                          uint tg [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint row = tg * 8 + sg;
    if (row >= M) return;
    device const float* xr = x + ulong(row) * D;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint aligned = D / 256 * 256;
    for (uint base = lane * 8; base < aligned; base += 256)
        for (uint j = 0; j < 8; j++) acc[j] += xr[base + j] * xr[base + j];
    for (uint i = aligned + lane; i < D; i += 32) acc[0] += xr[i] * xr[i];
    float s = acc[0];
    for (uint j = 1; j < 8; j++) s += acc[j];
    float r = 1 / sqrt(simd_sum(s) / float(D) + eps);
    for (uint i = lane; i < D; i += 32) {
        float y = (xr[i] * r) * (w[i] + 1.0f);
        n[ulong(row) * D + i] = y;
        nb[ulong(row) * D + i] = bfloat(y);
    }
}

// GatedNorm's second half: (n * 2) * sigmoid(s) with the sigmoid rounded to bf16 (s: the gate's up projection), fp32;
// and its bf16 copy, which is all the next layer's projections read.
kernel void gated_norm_out(device const float4* n [[buffer(0)]],
                           device const bfloat4* s [[buffer(1)]],
                           device float4* out [[buffer(2)]],
                           device bfloat4* outb [[buffer(3)]],
                           uint t [[thread_position_in_grid]]) {
    float4 g = float4(s[t]), y;
    for (uint c = 0; c < 4; c++) y[c] = (n[t][c] * 2.0f) * bf(1.0f / (1.0f + exp(-g[c])));
    out[t] = y;
    outb[t] = bfloat4(y);
}

// LinearAttention._packed's output norm and gate, from the delta rule's chunk layout, in bf16 as PyTorch rounds it
// on MPS: o.to(bf16); RMSNorm (fp32 inside, bf16 out) times bf16(1 + w); times bf16(sigmoid(gate)).
kernel void gdn_out_norm(device const float* o [[buffer(0)]],     // [NC, H, 64, 128]
                         device const long* inv [[buffer(1)]],    // [N] each token's row in the layout
                         device const bfloat* gate [[buffer(2)]], // [N, H * 128]
                         device const float* w [[buffer(3)]],     // [128] (zero-centred)
                         device bfloat* out [[buffer(4)]],        // [N, H * 128]
                         constant uint& N [[buffer(5)]],
                         constant uint& H [[buffer(6)]],
                         constant float& eps [[buffer(7)]],
                         uint t [[thread_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    uint row = t / 8, l = lane % 8;  // row: token * H + head
    bool ok = row < N * H;
    row = ok ? row : 0;
    long at = inv[row / H];
    device const float* src = o + ((ulong(at / 64) * H + row % H) * 64 + ulong(at % 64)) * 128;
    float v[16];
    for (uint b = 0; b < 4; b++)
        for (uint c = 0; c < 4; c++) v[b * 4 + c] = bf(src[(l + 8 * b) * 4 + c]);
    float r = rms128(v, lane, eps);
    if (!ok) return;
    for (uint b = 0; b < 4; b++)
        for (uint c = 0; c < 4; c++) {
            uint j = (l + 8 * b) * 4 + c;
            float g = bf(1.0f / (1.0f + exp(-float(gate[ulong(row) * 128 + j]))));
            out[ulong(row) * 128 + j] = bfloat(bf(bf(v[b * 4 + c] * r) * bf(w[j] + 1.0f)) * g);
        }
}

// Attention's query or key norm and partial RoPE (rope_frac 0.5 of 128: dims j < 32 pair with j + 32), as PyTorch
// rounds them on MPS: RMSNorm (fp32 inside, bf16 out) times bf16(1 + w); rotated in fp32 by cos, sin [N, 32]; bf16.
kernel void qk_norm_rope(device const bfloat* x [[buffer(0)]],  // rows of 128: token t, head h at t * stride + h * 128
                         device const float* w [[buffer(1)]],   // [128] (zero-centred)
                         device const float* cs [[buffer(2)]],  // [N, 32]
                         device const float* sn [[buffer(3)]],  // [N, 32]
                         device bfloat* out [[buffer(4)]],      // [N, H, 128]
                         constant uint& N [[buffer(5)]],
                         constant uint& H [[buffer(6)]],
                         constant uint& stride [[buffer(7)]],
                         constant float& eps [[buffer(8)]],
                         uint t [[thread_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    uint row = t / 8, l = lane % 8;
    bool ok = row < N * H;
    row = ok ? row : 0;
    uint tok = row / H;
    device const bfloat* src = x + ulong(tok) * stride + (row % H) * 128;
    float v[16];
    for (uint b = 0; b < 4; b++)
        for (uint c = 0; c < 4; c++) v[b * 4 + c] = float(src[(l + 8 * b) * 4 + c]);
    float r = rms128(v, lane, eps);
    if (!ok) return;
    for (uint b = 0; b < 4; b++)
        for (uint c = 0; c < 4; c++) {
            uint j = (l + 8 * b) * 4 + c;
            v[b * 4 + c] = bf(bf(v[b * 4 + c] * r) * bf(w[j] + 1.0f));
        }
    device bfloat* dst = out + ulong(row) * 128;
    for (uint c = 0; c < 4; c++) {
        uint j = l * 4 + c;
        float a = v[c], b2 = v[4 + c], co = cs[ulong(tok) * 32 + j], si = sn[ulong(tok) * 32 + j];
        dst[j] = bfloat(a * co - b2 * si);
        dst[j + 32] = bfloat(a * si + b2 * co);
        dst[j + 64] = bfloat(v[8 + c]);
        dst[j + 96] = bfloat(v[12 + c]);
    }
}

// kernels/reference.merge (depth attention folding in one more source, p) as PyTorch computes it on MPS, given
// dot = bf16(p) . bf16(q), autocast's matrix-vector product: lp = dot / sqrt(mean(p^2) + eps) (the mean summed as
// sum_reduction_inner does); y = (out e^(lse - m) + p e^(lp - m)) / (e^(lse - m) + e^(lp - m)), m = max(lse, lp).
kernel void merge_depth(device const float* out [[buffer(0)]],   // [M, D]
                        device const float* lse [[buffer(1)]],   // [M]
                        device const float* p [[buffer(2)]],     // [M, D]
                        device const bfloat* dot [[buffer(3)]],  // [M]
                        device float* y [[buffer(4)]],           // [M, D]
                        constant uint& M [[buffer(5)]],
                        constant uint& D [[buffer(6)]],
                        constant float& eps [[buffer(7)]],
                        uint tg [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    uint row = tg * 8 + sg;
    if (row >= M) return;
    device const float* pr = p + ulong(row) * D;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint aligned = D / 256 * 256;
    for (uint base = lane * 8; base < aligned; base += 256)
        for (uint j = 0; j < 8; j++) acc[j] += pr[base + j] * pr[base + j];
    for (uint i = aligned + lane; i < D; i += 32) acc[0] += pr[i] * pr[i];
    float s = acc[0];
    for (uint j = 1; j < 8; j++) s += acc[j];
    float lp = float(dot[row]) * (1 / sqrt(simd_sum(s) / float(D) + eps));
    float l = lse[row], m = max(l, lp);
    float wa = exp(l - m), wb = exp(lp - m), den = wa + wb;
    for (uint i = lane; i < D; i += 32) {
        ulong at = ulong(row) * D + i;
        y[at] = (out[at] * wa + pr[i] * wb) / den;
    }
}

// MoME added to the attention values, as PyTorch computes it on MPS: per kv head, the top 2 of its slots' gate logits
// (ties to the lower slot), weights sigmoid normalized; the token's table row mixed by them, times 2 sigmoid(mix);
// rounded to bf16 and added to v in bf16. A thread does 4 dims of a (token, head).
kernel void mome_values(device const float* table [[buffer(0)]],  // [rows, slots, 128]
                        device const long* tok [[buffer(1)]],      // [N]
                        device const bfloat* gate [[buffer(2)]],   // [N, heads * slots]
                        device const bfloat* mix [[buffer(3)]],    // [N, heads]
                        device const bfloat* v [[buffer(4)]],      // token t, head h at t * stride + h * 128
                        device bfloat* out [[buffer(5)]],          // [N, heads, 128]
                        constant uint& N [[buffer(6)]],
                        constant uint& heads [[buffer(7)]],
                        constant uint& slots [[buffer(8)]],
                        constant uint& rows [[buffer(9)]],
                        constant uint& stride [[buffer(10)]],
                        uint t [[thread_position_in_grid]]) {
    uint row = t / 32, c = t % 32 * 4;  // row: token * heads + head
    if (row >= N * heads) return;
    uint n = row / heads, h = row % heads;
    device const bfloat* gr = gate + ulong(n) * heads * slots + h * slots;
    int a0 = -1, a1 = -1;
    float g0 = 0, g1 = 0;
    for (uint s = 0; s < slots; s++) {
        float g = float(gr[s]);
        if (a0 < 0 || g > g0) { a1 = a0; g1 = g0; a0 = s; g0 = g; }
        else if (a1 < 0 || g > g1) { a1 = s; g1 = g; }
    }
    float w0 = 1.0f / (1.0f + exp(-g0)), w1 = 1.0f / (1.0f + exp(-g1)), sum = w0 + w1;
    w0 = w0 / sum;
    w1 = w1 / sum;
    float k = 2.0f * (1.0f / (1.0f + exp(-float(mix[row]))));
    ulong r = ulong(tok[n] % long(rows)) * slots;
    device const float* m0 = table + (r + a0) * 128 + c;
    device const float* m1 = table + (r + a1) * 128 + c;
    for (uint i = 0; i < 4; i++)
        out[ulong(row) * 128 + c + i] = bfloat(float(v[ulong(n) * stride + h * 128 + c + i]) + bf(k * (w0 * m0[i] + w1 * m1[i])));
}

// Attention's output gates on y [N, H, 128] bf16, as PyTorch rounds them: the sink's bf16(sigmoid(lse - sink)), then
// sigmoid(gate) (bf16), each product rounded to bf16.
kernel void attn_gates(device const bfloat* y [[buffer(0)]],
                       device const float* lse [[buffer(1)]],     // [H, N]
                       device const float* sink [[buffer(2)]],    // [H]
                       device const bfloat* gate [[buffer(3)]],   // [N, H * 128]
                       device bfloat* out [[buffer(4)]],
                       constant uint& N [[buffer(5)]],
                       constant uint& H [[buffer(6)]],
                       uint t [[thread_position_in_grid]]) {
    uint row = t / 32, c = t % 32 * 4;  // row: token * H + head
    if (row >= N * H) return;
    float s = bf(1.0f / (1.0f + exp(-(lse[ulong(row % H) * N + row / H] - sink[row % H]))));
    for (uint i = 0; i < 4; i++) {
        ulong at = ulong(row) * 128 + c + i;
        out[at] = bfloat(bf(float(y[at]) * s) * bf(1.0f / (1.0f + exp(-float(gate[at])))));
    }
}

// MoE routing for a pack, as PyTorch computes it on MPS: scores = sqrt(softplus(logit)) by table (lut: every bf16
// logit's score, computed by PyTorch itself), the top K of scores + bias (ties to the lower expert), their scores
// normalized by their sum, summed as w.sum(-1) sums [N, K] rows: across a simdgroup (sum_reduction_inner) when
// `serial` is 0, in order (sum_reduction_inner_chunk, one lane a row) when 1. A simdgroup a token, a lane an expert.
kernel void moe_route_pack(device const ushort* logit [[buffer(0)]],  // [N, E] bf16 bits
                           device const float* lut [[buffer(1)]],     // [65536]
                           device const float* bias [[buffer(2)]],    // [E]
                           device long* idx [[buffer(3)]],            // [N, K]
                           device float* w [[buffer(4)]],             // [N, K]
                           constant uint& N [[buffer(5)]],
                           constant uint& E [[buffer(6)]],
                           constant uint& K [[buffer(7)]],
                           constant uint& serial [[buffer(8)]],
                           uint tg [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    uint n = tg * 8 + sg;
    if (n >= N) return;
    float s = lane < E ? lut[logit[ulong(n) * E + lane]] : 0.0f;
    float b = lane < E ? s + bias[lane] : -INFINITY;
    float mine = 0.0f, chosen[8];
    for (uint j = 0; j < K; j++) {
        float m = simd_max(b);
        uint e = simd_min(b == m ? lane : 32u);
        chosen[j] = simd_shuffle(s, e);
        if (lane == j) mine = chosen[j];
        if (lane == 0) idx[ulong(n) * K + j] = e;
        if (lane == e) b = -INFINITY;
    }
    float total;
    if (serial) {
        total = 0.0f;
        for (uint j = 0; j < K; j++) total += chosen[j];
    } else {
        total = simd_sum(mine);
    }
    if (lane < K) w[ulong(n) * K + lane] = mine / total;
}

// LinearAttention._packed's per-head decay and beta, straight into the delta rule's chunk layout (lay): each a function
// of one bf16 projection output, read from tables of every bf16 value's result that PyTorch itself computed
// (lut_g [H, 65536]: the decay for head h; lut_b [65536]: beta); zeros at padding rows (rows[i] == N).
kernel void gdn_gates(device const ushort* a [[buffer(0)]],     // [N, H] bf16 bits: the decay projection
                      device const ushort* b [[buffer(1)]],     // [N, H] bf16 bits: the beta projection
                      device const float* lut_g [[buffer(2)]],  // [H, 65536]
                      device const float* lut_b [[buffer(3)]],  // [65536]
                      device const long* rows [[buffer(4)]],    // [R] each layout row's token
                      device float* g [[buffer(5)]],            // [R, H]
                      device float* beta [[buffer(6)]],         // [R, H]
                      constant uint& N [[buffer(7)]],
                      constant uint& H [[buffer(8)]],
                      uint i [[thread_position_in_grid]]) {
    long t = rows[i / H];
    uint h = i % H;
    bool real = t < long(N);
    g[i] = real ? lut_g[h * 65536 + a[ulong(t) * H + h]] : 0.0f;
    beta[i] = real ? lut_b[b[ulong(t) * H + h]] : 0.0f;
}

// SwiGLU in bf16 as PyTorch's MPS kernels round it (MLP, MoE): min(g, c); silu in fp32 (its ActivationKernel.metal),
// rounded; times clamp(u, -c, c), rounded. g, u rows `stride` apart (u may be the up half of a gate-up row).
kernel void swiglu(device const bfloat* g [[buffer(0)]],
                   device const bfloat* u [[buffer(1)]],
                   device bfloat* h [[buffer(2)]],         // [R, F]
                   constant uint& F [[buffer(3)]],
                   constant uint& stride [[buffer(4)]],
                   constant float& c [[buffer(5)]],
                   uint t [[thread_position_in_grid]]) {
    uint r = t / (F / 4), j = t % (F / 4) * 4;
    ulong at = ulong(r) * stride + j;
    for (uint i = 0; i < 4; i++) {
        float x = min(float(g[at + i]), c);
        h[ulong(r) * F + j + i] = bfloat(bf(x / (1.0f + exp(-x))) * clamp(float(u[at + i]), -c, c));
    }
}
// (I + L)^-1 for strictly lower-triangular 64 x 64 fp32 matrices (the chunked delta rule's solve), by forward
// substitution: thread c solves for column c, held in registers; L staged in threadgroup memory. One threadgroup each.
// fp32 like MPS's solve_triangular, ~80x faster (its order of sums differs: results agree to fp32 rounding).
kernel void unit_lower_inverse64(device const float* L [[buffer(0)]],  // [M, 64, 64]
                                 device float* X [[buffer(1)]],        // [M, 64, 64]
                                 uint m [[threadgroup_position_in_grid]],
                                 uint c [[thread_index_in_threadgroup]]) {
    threadgroup float Ls[64 * 64];
    device const float* Lm = L + ulong(m) * 4096;
    for (uint i = c; i < 4096; i += 64) Ls[i] = Lm[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float* Xm = X + ulong(m) * 4096;
    float x[64];
    #pragma unroll
    for (uint i = 0; i < 64; i++) {
        float acc = i == c ? 1.0f : 0.0f;
        #pragma unroll
        for (uint j = 0; j < i; j++) acc -= Ls[i * 64 + j] * x[j];
        x[i] = acc;
        Xm[i * 64 + c] = acc;
    }
}

// A pack's Gated DeltaNet inputs (LinearAttention._packed's PyTorch ops): the causal short convolution over each
// token's taps (products, then sums in tap order), silu, bf16; q and k L2-normalized (bf16; q times 128^-0.5), written
// straight into the chunked delta rule's layout (zeros at padding). One simdgroup per (layout row, head).
kernel void gdn_prep(device const bfloat* u [[buffer(0)]],    // [N, 3 * H * 128] the qkv projection
                     device const float* cw [[buffer(1)]],    // [3 * H * 128, 4] taps, oldest first
                     device const long* taps [[buffer(2)]],   // [3, N] rows of the 3 earlier taps (N: zeros)
                     device const long* rows [[buffer(3)]],   // [R] stream row of each layout row (N: padding)
                     device float* q [[buffer(4)]],           // [R / 64, H, 64, 128]
                     device float* k [[buffer(5)]],
                     device float* v [[buffer(6)]],
                     constant uint& N [[buffer(7)]],
                     constant uint& H [[buffer(8)]],
                     constant uint& R [[buffer(9)]],
                     uint gid [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint nsg [[simdgroups_per_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    uint item = gid * nsg + sg;
    if (item >= R * H) return;
    uint r = item / H, h = item % H, C = 3 * H * 128;
    ulong at = ((ulong(r / 64) * H + h) * 64 + r % 64) * 128 + lane * 4;
    long t = rows[r];
    if (t >= long(N)) {
        *(device float4*)(q + at) = 0; *(device float4*)(k + at) = 0; *(device float4*)(v + at) = 0;
        return;
    }
    float4 y[3];
    for (uint p = 0; p < 3; p++) {
        uint ch = p * H * 128 + h * 128 + lane * 4;
        float4 w[4];
        for (uint i = 0; i < 4; i++) w[i] = *(device const float4*)(cw + (ch + i) * 4);  // channel ch + i's taps
        float4 acc = 0;
        for (uint j = 0; j < 4; j++) {
            long s = j < 3 ? taps[j * N + t] : t;
            float4 x = s < long(N) ? float4(*(device const bfloat4*)(u + s * C + ch)) : 0;
            acc += x * float4(w[0][j], w[1][j], w[2][j], w[3][j]);
        }
        y[p] = float4(bfloat4(acc / (1.0f + exp(-acc))));
    }
    float nq = sqrt(simd_sum(y[0].x * y[0].x + y[0].y * y[0].y + y[0].z * y[0].z + y[0].w * y[0].w));
    float nk = sqrt(simd_sum(y[1].x * y[1].x + y[1].y * y[1].y + y[1].z * y[1].z + y[1].w * y[1].w));
    *(device float4*)(q + at) = float4(bfloat4(y[0] / max(nq, 1e-12f))) * 0.08838834764831845f;
    *(device float4*)(k + at) = float4(bfloat4(y[1] / max(nk, 1e-12f)));
    *(device float4*)(v + at) = y[2];
}

// Attention over a pack's documents (Attention._attend_packed), as varlen flash attention computes it on CUDA: a block
// of up to 32 queries of one document runs an online softmax over its parent document's keys (Seq.parent: all of
// them), then its own keys up to each query, 32 keys at a time; scores and softmax in fp32, the probabilities rounded to
// bf16 for the values. Threadgroup (query block, kv head): 4 simdgroups of 8 queries for each of the kv head's query
// heads (up to 3), so each key and value block is loaded once for all of them; 8 x 8 fp32 simdgroup matrices.
kernel void attend_pack(device const bfloat* q [[buffer(0)]],    // [N, H, 128]
                        device const bfloat* k [[buffer(1)]],    // [N, KVH, 128]
                        device const bfloat* v [[buffer(2)]],    // [N, KVH, 128]
                        device const int* work [[buffer(3)]],    // [W, 5]: first query, queries, document start,
                                                                 //         parent start, parent length
                        device bfloat* y [[buffer(4)]],          // [N, H, 128]
                        device float* lse [[buffer(5)]],         // [H, N]
                        constant uint& N [[buffer(6)]],
                        constant uint& H [[buffer(7)]],
                        constant uint& KVH [[buffer(8)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        uint sgi [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint2 ntg [[threads_per_threadgroup]]) {
    threadgroup float KV[32 * 128];    // each head's queries, then each key block, its value block, each head's output
    threadgroup float Sc[12 * 8 * 32]; // each simdgroup's scores, then probabilities
    threadgroup float Dg[12 * 64];     // each simdgroup's rescaling diagonal
    device const int* wk = work + tg.x * 5;
    int q0 = wk[0], nq = wk[1], d0 = wk[2], p0 = wk[3], np = wk[4];
    uint rep = H / KVH, kvh = tg.y, hi = sgi / 4, sg = sgi % 4, h = kvh * rep + hi, nt = ntg.x;
    for (uint i = tid; i < 12 * 64; i += nt) Dg[i] = 0.0f;
    simdgroup_float8x8 Q[16], O[16];
    for (uint j = 0; j < rep; j++) {  // each head's queries in turn
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid * 4; i < 32 * 128; i += nt * 4) {
            uint r = i / 128;
            *(threadgroup float4*)(KV + i) = int(r) < nq
                ? float4(*(device const bfloat4*)(q + (ulong(q0 + r) * H + kvh * rep + j) * 128 + i % 128)) : float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (hi == j)
            for (uint t = 0; t < 16; t++) simdgroup_load(Q[t], KV + 8 * sg * 128 + 8 * t, 128);
    }
    for (uint t = 0; t < 16; t++) O[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint r = lane / 4, c0 = (lane % 4) * 8;  // this lane's row of 8 queries, and 8 of the block's 32 keys
    int qr = q0 + 8 * sg + r;
    float m = -INFINITY, l = 0.0f;
    threadgroup float* S = Sc + sgi * 256;
    threadgroup float* Dm = Dg + sgi * 64;
    int nparent = (np + 31) / 32, nown = (q0 + nq - d0 + 31) / 32;
    for (int b = 0; b < nparent + nown; b++) {
        bool own = b >= nparent;
        int kb = own ? d0 + (b - nparent) * 32 : p0 + b * 32, kend = own ? q0 + nq : p0 + np;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid * 4; i < 32 * 128; i += nt * 4) {
            int kr = kb + int(i / 128);
            *(threadgroup float4*)(KV + i) =
                kr < kend ? float4(*(device const bfloat4*)(k + (ulong(kr) * KVH + kvh) * 128 + i % 128)) : float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = 0; c < 4; c++) {  // scores: 8 queries x 8 keys at a time
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), KT;
            for (uint t = 0; t < 16; t++) {
                simdgroup_load(KT, KV + 8 * c * 128 + 8 * t, 128, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, Q[t], KT, acc);
            }
            simdgroup_store(acc, S + 8 * c, 32);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float s[8], mx = -INFINITY;
        for (uint j = 0; j < 8; j++) {
            int kr = kb + int(c0 + j);
            bool ok = qr < q0 + nq && kr < kend && (!own || kr <= qr);
            s[j] = ok ? S[r * 32 + c0 + j] / sqrt(128.0f) : -INFINITY;
            mx = max(mx, s[j]);
        }
        mx = max(mx, simd_shuffle_xor(mx, 1));
        mx = max(mx, simd_shuffle_xor(mx, 2));
        float mn = max(m, mx), alpha = mn == -INFINITY ? 1.0f : exp(m - mn), sum = 0.0f;
        for (uint j = 0; j < 8; j++) {
            float p = mn == -INFINITY ? 0.0f : exp(s[j] - mn);
            sum += p;
            S[r * 32 + c0 + j] = bf(p);
        }
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 2);
        l = l * alpha + sum;
        m = mn;
        if (lane % 4 == 0) Dm[r * 9] = alpha;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid * 4; i < 32 * 128; i += nt * 4) {  // the value block
            int kr = kb + int(i / 128);
            *(threadgroup float4*)(KV + i) =
                kr < kend ? float4(*(device const bfloat4*)(v + (ulong(kr) * KVH + kvh) * 128 + i % 128)) : float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 D, P[4];
        simdgroup_load(D, Dm, 8);
        for (uint c = 0; c < 4; c++) simdgroup_load(P[c], S + 8 * c, 32);
        for (uint t = 0; t < 16; t++) {
            simdgroup_multiply(O[t], D, O[t]);
            for (uint c = 0; c < 4; c++) {
                simdgroup_float8x8 V8;
                simdgroup_load(V8, KV + 8 * c * 128 + 8 * t, 128);
                simdgroup_multiply_accumulate(O[t], P[c], V8, O[t]);
            }
        }
    }
    for (uint j = 0; j < rep; j++) {  // each head's output in turn
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (hi == j) {
            for (uint t = 0; t < 16; t++) simdgroup_store(O[t], KV + 8 * sg * 128 + 8 * t, 128);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (qr < q0 + nq) {
                for (uint c = 0; c < 32; c++) {
                    uint col = (lane % 4) * 32 + c;
                    y[(ulong(qr) * H + h) * 128 + col] = bfloat(KV[(8 * sg + r) * 128 + col] / l);
                }
                if (lane % 4 == 0) lse[ulong(h) * N + qr] = m + log(l);
            }
        }
    }
}


// Depth attention (Attention Residuals) over the S stacked sources, for NQ <= 2 pseudo-queries, in fp32 as the CUDA
// path's Triton kernel computes it (kernels/depth_attn.py): softmax over sources of q . RMSNorm(x_s), then the mix of
// the raw sources; one simdgroup per token, an online softmax. Reads each source once.
kernel void depth_attn(device const bfloat* src [[buffer(0)]],  // [S, N, D]
                       device const float* qs [[buffer(1)]],    // [NQ, D]
                       device float* out [[buffer(2)]],         // [NQ, N, D]
                       device float* lse [[buffer(3)]],         // [NQ, N]
                       constant uint& S [[buffer(4)]],
                       constant uint& N [[buffer(5)]],
                       constant uint& D [[buffer(6)]],
                       constant uint& NQ [[buffer(7)]],
                       constant float& eps [[buffer(8)]],
                       uint tg [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint nsg [[simdgroups_per_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    uint t = tg * nsg + sg, G = D / 128;  // float4 groups per lane, D <= 1024
    if (t >= N) return;
    float4 a0[8], a1[8];
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0, l1 = 0;
    for (uint g = 0; g < G; g++) { a0[g] = 0; a1[g] = 0; }
    for (uint s = 0; s < S; s++) {
        device const bfloat* x = src + (ulong(s) * N + t) * D + lane * 4;
        float4 xv[8];
        float ss = 0, d0 = 0, d1 = 0;
        for (uint g = 0; g < G; g++) {
            xv[g] = float4(*(device const bfloat4*)(x + g * 128));
            ss += dot(xv[g], xv[g]);
            d0 += dot(xv[g], *(device const float4*)(qs + g * 128 + lane * 4));
            if (NQ > 1) d1 += dot(xv[g], *(device const float4*)(qs + D + g * 128 + lane * 4));
        }
        float r = 1.0f / sqrt(simd_sum(ss) / float(D) + eps);
        float sc = simd_sum(d0) * r, mn = max(m0, sc), a = exp(m0 - mn), b = exp(sc - mn);
        for (uint g = 0; g < G; g++) a0[g] = a0[g] * a + b * xv[g];
        l0 = l0 * a + b;
        m0 = mn;
        if (NQ > 1) {
            sc = simd_sum(d1) * r; mn = max(m1, sc); a = exp(m1 - mn); b = exp(sc - mn);
            for (uint g = 0; g < G; g++) a1[g] = a1[g] * a + b * xv[g];
            l1 = l1 * a + b;
            m1 = mn;
        }
    }
    for (uint g = 0; g < G; g++) *(device float4*)(out + ulong(t) * D + g * 128 + lane * 4) = a0[g] / l0;
    if (lane == 0) lse[t] = m0 + log(l0);
    if (NQ > 1) {
        for (uint g = 0; g < G; g++) *(device float4*)(out + (ulong(N) + t) * D + g * 128 + lane * 4) = a1[g] / l1;
        if (lane == 0) lse[N + t] = m1 + log(l1);
    }
}

// depth_attn with D = 128 G and NQ fixed at compile time: the same operations in the same order, in fewer registers.
template <uint G, uint NQ>
inline void depth_attn_fixed(device const bfloat* src, device const float* qs, device float* out, device float* lse,
                             uint S, uint N, float eps, uint t, uint lane) {
    constexpr uint D = G * 128;
    if (t >= N) return;
    float4 a0[G], a1[G];
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0, l1 = 0;
    for (uint g = 0; g < G; g++) { a0[g] = 0; a1[g] = 0; }
    for (uint s = 0; s < S; s++) {
        device const bfloat* x = src + (ulong(s) * N + t) * D + lane * 4;
        float4 xv[G];
        float ss = 0, d0 = 0, d1 = 0;
        for (uint g = 0; g < G; g++) {
            xv[g] = float4(*(device const bfloat4*)(x + g * 128));
            ss += dot(xv[g], xv[g]);
            d0 += dot(xv[g], *(device const float4*)(qs + g * 128 + lane * 4));
            if (NQ > 1) d1 += dot(xv[g], *(device const float4*)(qs + D + g * 128 + lane * 4));
        }
        float r = 1.0f / sqrt(simd_sum(ss) / float(D) + eps);
        float sc = simd_sum(d0) * r, mn = max(m0, sc), a = exp(m0 - mn), b = exp(sc - mn);
        for (uint g = 0; g < G; g++) a0[g] = a0[g] * a + b * xv[g];
        l0 = l0 * a + b;
        m0 = mn;
        if (NQ > 1) {
            sc = simd_sum(d1) * r; mn = max(m1, sc); a = exp(m1 - mn); b = exp(sc - mn);
            for (uint g = 0; g < G; g++) a1[g] = a1[g] * a + b * xv[g];
            l1 = l1 * a + b;
            m1 = mn;
        }
    }
    for (uint g = 0; g < G; g++) *(device float4*)(out + ulong(t) * D + g * 128 + lane * 4) = a0[g] / l0;
    if (lane == 0) lse[t] = m0 + log(l0);
    if (NQ > 1) {
        for (uint g = 0; g < G; g++) *(device float4*)(out + (ulong(N) + t) * D + g * 128 + lane * 4) = a1[g] / l1;
        if (lane == 0) lse[N + t] = m1 + log(l1);
    }
}

#define DEPTH_ATTN_FIXED(G, NQ)                                                                                       \
kernel void depth_attn_##G##_##NQ(device const bfloat* src [[buffer(0)]], device const float* qs [[buffer(1)]],      \
                                  device float* out [[buffer(2)]], device float* lse [[buffer(3)]],                  \
                                  constant uint& S [[buffer(4)]], constant uint& N [[buffer(5)]],                    \
                                  constant float& eps [[buffer(6)]], uint tg [[threadgroup_position_in_grid]],       \
                                  uint sg [[simdgroup_index_in_threadgroup]],                                        \
                                  uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    depth_attn_fixed<G, NQ>(src, qs, out, lse, S, N, eps, tg * nsg + sg, lane);                                      \
}
DEPTH_ATTN_FIXED(6, 1)
DEPTH_ATTN_FIXED(6, 2)
"""

_LIB = _EVAL_LIB = None


def available():
    return torch.backends.mps.is_available()


def moe_fits(E, k, D, F):
    """Whether moe_decode handles this MoE: its kernels read 256-element strips, stage the input and the hidden units
    in threadgroup memory, and route up to 32 experts."""
    return E <= 32 and k <= 8 and D % 256 == 0 and F % 256 == 0 and D <= 1024 and (k + 1) * F <= 4096


def _lib():
    global _LIB
    if _LIB is None:
        _LIB = torch.mps.compile_shader(_SOURCE)
    return _LIB


def _eval_lib():
    global _EVAL_LIB
    if _EVAL_LIB is None:
        _EVAL_LIB = torch.mps.compile_shader(_EVAL_SOURCE)
    return _EVAL_LIB


@torch.library.custom_op("chrysalis::moe_decode", mutates_args=())
def moe_decode(x: torch.Tensor, router: torch.Tensor, bias: torch.Tensor, w_gu: torch.Tensor, w_down: torch.Tensor,
               shared_gate: torch.Tensor, shared_up: torch.Tensor, shared_down: torch.Tensor, k: int,
               clamp: float) -> torch.Tensor:
    """MoE.forward for one token (x [1, D] fp32): route, the k chosen experts and the shared one, mixed. bf16 weights:
    router [E, D], w_gu [E, 2F, D], w_down [E, D, F], shared gate/up [F, D], down [D, F]. Three dispatches."""
    E, F2, D = w_gu.shape
    F, dev = F2 // 2, x.device
    assert moe_fits(E, k, D, F), (E, k, D, F)
    lib = _lib()
    idx, w = torch.empty(k, dtype=torch.int32, device=dev), torch.empty(k, device=dev)
    h, y = torch.empty(k + 1, F, dtype=torch.bfloat16, device=dev), torch.empty(1, D, device=dev)
    x = x.contiguous()
    lib.moe_route(x, router, bias, idx, w, D, E, k, threads=1024, group_size=1024)
    lib.moe_gate_up(x, w_gu, shared_gate, shared_up, idx, h, D, F, k, clamp, threads=(k + 1) * F * 32, group_size=256)
    lib.moe_down(h, w_down, shared_down, idx, w, y, D, F, k, threads=D * 32, group_size=256)
    return y


@moe_decode.register_fake
def _(x, router, bias, w_gu, w_down, shared_gate, shared_up, shared_down, k, clamp):
    return torch.empty(1, w_gu.shape[2], dtype=torch.float32, device=x.device)


@torch.library.custom_op("chrysalis::attend_decode", mutates_args=())
def attend_decode(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, pos: torch.Tensor, sink: torch.Tensor,
                  use_sink: bool) -> torch.Tensor:
    """Attention.forward's attention for one decoded token: q [1, H, 128] bf16 over the cached k, v [slots, KVH, 128]
    bf16 at positions 0..pos ([1] int64), times sigmoid(lse - sink) [H] when use_sink. Returns y [1, H, 128] bf16."""
    H, KVH, dh = q.shape[1], k.shape[1], q.shape[2]
    assert dh == 128 and H % KVH == 0 and q.dtype == k.dtype == v.dtype == torch.bfloat16, (q.shape, k.shape, q.dtype)
    NS = 16  # splits per head: a short context leaves most of them empty, a long one keeps the GPU busy
    chunk = -(-k.shape[0] // NS)
    part, y = torch.empty(H, NS, 132, device=q.device), torch.empty_like(q)
    lib = _lib()
    lib.attend_partial(q.contiguous(), k, v, pos, part, H, KVH, NS, chunk, threads=H * NS * 256, group_size=256)
    lib.attend_combine(part, sink, y, NS, int(use_sink), threads=H * 32, group_size=32)
    return y


@attend_decode.register_fake
def _(q, k, v, pos, sink, use_sink):
    return torch.empty_like(q)


@torch.library.custom_op("chrysalis::gdn_decode", mutates_args=())
def gdn_decode(x: torch.Tensor, u: torch.Tensor, wb: torch.Tensor, wa: torch.Tensor, conv_w: torch.Tensor,
               conv: torch.Tensor, state: torch.Tensor, A_log: torch.Tensor, dt_bias: torch.Tensor,
               onorm_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A Gated DeltaNet layer's decoding step after its qkv projection: x [1, D] fp32, u = qkv(x) [1, 3 * H * 128]
    bf16, the beta and decay projections [H, D] bf16, the convolution's weight [3 * H * 128, 1, 4] fp32 and window
    [3, 3 * H * 128] bf16, the state [H, 128, 128] fp32, A_log, dt_bias [H] and onorm's weight [128]. Returns (the
    normalized output [1, H, 128] fp32, the next window, the next state)."""
    H = state.shape[0]
    assert state.shape[1:] == (128, 128) and u.dtype == conv.dtype == wb.dtype == wa.dtype == torch.bfloat16
    o = torch.empty(1, H, 128, device=x.device)
    conv_next, state_next = torch.empty_like(conv), torch.empty_like(state)
    _lib().gdn_decode(x.contiguous(), u.contiguous(), wb, wa, conv_w, conv, state, A_log, dt_bias, onorm_w, o,
                      conv_next, state_next, x.shape[-1], H, threads=H * 1024, group_size=1024)
    return o, conv_next, state_next


@gdn_decode.register_fake
def _(x, u, wb, wa, conv_w, conv, state, A_log, dt_bias, onorm_w):
    return x.new_empty(1, state.shape[0], 128), torch.empty_like(conv), torch.empty_like(state)


def moe_combine(out, pos, w):
    """MoE._experts_portable's mix, in CUDA's slot order: y [T, D] fp32 = the sum over slots j of w [T, K] times the
    expert's output, out [P, D] bf16 at rows pos [T * K]."""
    T, K = w.shape
    D = out.shape[1]
    assert D % 4 == 0, D
    y = w.new_empty(T, D)
    _eval_lib().moe_combine(out, pos, w.float().contiguous(), y, T, D, K, threads=T * (D // 4), group_size=256)
    return y


def moe_rows(xb, src):
    """xb [N, D] bf16 rows by index src [R] (int64; N: a zero row): MoE._experts_portable's grouped-matmul input."""
    N, D = xb.shape
    assert D % 4 == 0, D
    xs = xb.new_empty(src.shape[0], D)
    _eval_lib().moe_rows(xb.contiguous(), src, xs, N, D // 4, threads=src.shape[0] * (D // 4), group_size=256)
    return xs


def gated_norm_in(x, w, eps):
    """GatedNorm's normalization, x [M, D] fp32: (n = rms_norm(x) * (1 + w) fp32, n in bf16), as PyTorch computes it."""
    M, D = x.shape
    n, nb = torch.empty_like(x), x.new_empty(M, D, dtype=torch.bfloat16)
    _eval_lib().gated_norm_in(x.contiguous(), w.float().contiguous(), n, nb, M, D, float(eps),
                              threads=-(-M // 8) * 256, group_size=256)
    return n, nb


def gated_norm_out(n, s):
    """GatedNorm's output: (n * 2) * sigmoid(s), n fp32, s the gate's up projection (bf16, same shape). Returns it in
    fp32 and in bf16."""
    assert n.numel() % 4 == 0 and n.shape == s.shape
    out, outb = torch.empty_like(n), torch.empty_like(s)
    _eval_lib().gated_norm_out(n.contiguous(), s.contiguous(), out, outb, threads=n.numel() // 4, group_size=256)
    return out, outb


def gdn_out_norm(o, inv, gate, w, eps):
    """LinearAttention._packed's output norm and gate: o [NC, H, 64, 128] fp32 in the chunk layout, inv [N] int64 each
    token's layout row, gate [N, H * 128] bf16, the norm's weight w [128]. Returns [N, H * 128] bf16."""
    H, N = o.shape[1], inv.shape[0]
    assert o.shape[3] == 128 and gate.shape == (N, H * 128)
    out = gate.new_empty(N, H * 128)
    _eval_lib().gdn_out_norm(o.contiguous(), inv, gate.contiguous(), w.float().contiguous(), out, N, H, float(eps),
                             threads=-(-N * H * 8 // 256) * 256, group_size=256)
    return out


def qk_norm_rope(x, w, cos, sin, eps):
    """Attention's query (or key) norm and partial RoPE: x [N, H, 128] bf16 (a view: rows `x.stride(0)` apart), w [128],
    cos, sin [N, 32] fp32. Returns [N, H, 128] bf16."""
    N, H, D = x.shape
    assert D == 128 and x.stride(1) == 128 and x.stride(2) == 1 and cos.shape == sin.shape == (N, 32)
    out = x.new_empty(N, H, D)
    _eval_lib().qk_norm_rope(x, w.float().contiguous(), cos.contiguous(), sin.contiguous(), out, N, H, x.stride(0),
                             float(eps), threads=-(-N * H * 8 // 256) * 256, group_size=256)
    return out


def merge_depth(out, lse, p, dot, eps):
    """kernels/reference.merge given dot = p @ q under autocast (bf16 [M]): out [M, D], lse [M], p [M, D] fp32."""
    M, D = p.shape
    y = torch.empty_like(out)
    _eval_lib().merge_depth(out.contiguous(), lse.contiguous(), p.contiguous(), dot.contiguous(), y, M, D, float(eps),
                            threads=-(-M // 8) * 256, group_size=256)
    return y


def mome_values(table, tok, gate, mix, v):
    """v + MoME(x) in bf16, as Attention computes it: table [rows, slots, 128] fp32, tok [N] int64, gate [N, heads *
    slots] and mix [N, heads] bf16 (MoME's projections of x), v [N, heads, 128] bf16 (a view: rows v.stride(0) apart)."""
    rows, slots, D = table.shape
    N, heads = mix.shape
    assert D == 128 and v.shape == (N, heads, D) and v.stride(1) == 128 and v.stride(2) == 1 and 2 <= slots
    out = v.new_empty(N, heads, D)
    _eval_lib().mome_values(table.contiguous(), tok.contiguous(), gate.contiguous(), mix.contiguous(), v, out, N, heads,
                            slots, rows, v.stride(0), threads=N * heads * 32, group_size=256)
    return out


def attn_gates(y, lse, sink, gate):
    """Attention's sink and output gates on y [N, H, 128] bf16: lse [H, N], sink [H] fp32, gate [N, H * 128] bf16."""
    N, H, D = y.shape
    assert D == 128
    out = torch.empty_like(y)
    _eval_lib().attn_gates(y.contiguous(), lse.contiguous(), sink.float().contiguous(), gate.contiguous(), out, N, H,
                           threads=N * H * 32, group_size=256)
    return out


_ROUTE_LUT = None


def moe_route_pack(logits, bias, k):
    """MoE.forward's routing for a pack: logits [N, E] bf16 (the router's output), bias [E] fp32. Returns (idx [N, k]
    int64, w [N, k] fp32), as sqrt(softplus(logits.float())), topk and the normalization compute them on MPS: the
    scores come from a table of every bf16 logit's score, computed once by those same PyTorch ops."""
    global _ROUTE_LUT
    N, E = logits.shape
    assert E <= 32 and k <= 8 and logits.dtype == torch.bfloat16
    if _ROUTE_LUT is None or _ROUTE_LUT.device != logits.device:
        _ROUTE_LUT = torch.sqrt(F.softplus(bf16_values(logits.device).view(-1, 32).float())).flatten()
    idx, w = logits.new_empty(N, k, dtype=torch.long), logits.new_empty(N, k, dtype=torch.float32)
    serial = int(N * k >= 65536)  # how w.sum(-1) reduces [N, k] (ReduceOps.mm: chunk kernel from 65,536 elements)
    _eval_lib().moe_route_pack(logits.contiguous().view(torch.int16), _ROUTE_LUT, bias.float().contiguous(), idx, w,
                               N, E, k, serial, threads=-(-N // 8) * 256, group_size=256)
    return idx, w


def bf16_values(device):
    """Every bf16 value, by bit pattern [65536] (NaNs included): the inputs of a table of an elementwise function."""
    return torch.arange(1 << 16, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).to(device)


def gdn_gates(a, b, lut_g, lut_b, rows, chunk=64):
    """The decay and beta of LinearAttention._packed in gdn_plan's chunk layout, as lay() lays them out: a, b [N, H]
    bf16 (the projections), lut_g [H, 65536] and lut_b [65536] (each bf16 value's decay per head, and beta), rows [R]
    int64. Returns (g, beta), each [R / chunk, H, chunk] fp32 (views, with lay's strides)."""
    N, H = a.shape
    R = rows.shape[0]
    g, beta = a.new_empty(R, H, dtype=torch.float32), a.new_empty(R, H, dtype=torch.float32)
    _eval_lib().gdn_gates(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16), lut_g, lut_b, rows, g,
                          beta, N, H, threads=R * H, group_size=256)
    return g.view(-1, chunk, H).transpose(1, 2), beta.view(-1, chunk, H).transpose(1, 2)


def swiglu(g, u, clamp):
    """bf16 silu(min(g, clamp)) * clamp(u, -clamp, clamp), as PyTorch rounds it on MPS: g, u [R, F] bf16, rows with the
    same stride, unit column stride (u may be a view of g's buffer: MoE's gate-up output split in two)."""
    R, F = g.shape
    assert F % 4 == 0 and g.stride() == u.stride() and g.stride(1) == 1 and g.dtype == u.dtype == torch.bfloat16
    h = g.new_empty(R, F)
    _eval_lib().swiglu(g, u, h, F, g.stride(0), float(clamp), threads=R * (F // 4), group_size=256)
    return h


def unit_lower_inverse(lower):
    """(I + lower)^-1 for strictly lower-triangular [..., 64, 64] fp32 matrices: chrysalis.model.unit_lower_inverse's
    triangular solve, which MPS runs ~80x slower (406 ms vs 5 for a 64K-token pack's 6,144 matrices)."""
    flat = lower.reshape(-1, 64, 64).contiguous()
    out = torch.empty_like(flat)
    _eval_lib().unit_lower_inverse64(flat, out, threads=flat.shape[0] * 64, group_size=64)
    return out.view(lower.shape)


def gdn_prep(u, conv_w, taps, rows):
    """LinearAttention._packed's convolution, silu and normalization for a pack, into the chunk layout: u [N, 3 * H * 128]
    bf16, the convolution's weight [3 * H * 128, 1, 4] fp32, taps [3, N] and rows [R] int64 (gdn_plan). Returns q
    (scaled), k, v [R / 64, H, 64, 128] fp32."""
    N, H, R = u.shape[0], u.shape[1] // 384, rows.shape[0]
    q, k, v = (u.new_empty(R // 64, H, 64, 128, dtype=torch.float32) for _ in range(3))
    _eval_lib().gdn_prep(u.contiguous(), conv_w.contiguous(), taps, rows, q, k, v, N, H, R,
                         threads=-(-R * H // 8) * 256, group_size=256)
    return q, k, v


def attend_pack(q, k, v, work):
    """Attention._attend_packed's attention, as varlen flash attention computes it: q [N, H, 128], k, v [N, KVH, 128]
    bf16; work [W, 5] int32 query blocks (chrysalis.model.attn_work). Returns (y [N, H, 128] bf16, lse [H, N] fp32)."""
    N, H = q.shape[:2]
    y, lse = torch.empty_like(q), q.new_empty(H, N, dtype=torch.float32)
    KVH = k.shape[1]
    assert H % KVH == 0 and H // KVH <= 3, (H, KVH)  # the kernel's threadgroup memory holds 3 heads' scores
    _eval_lib().attend_pack(q.contiguous(), k.contiguous(), v.contiguous(), work, y, lse, N, H, KVH,
                            threads=(work.shape[0] * 128 * (H // KVH), KVH), group_size=(128 * (H // KVH), 1))
    return y, lse


def depth_attn_fits(sources, qs):
    """Whether depth_attn handles these: sources stacked [S, N, D] bf16 on MPS, D a multiple of 128 up to 1024, NQ <= 2."""
    return (torch.is_tensor(sources) and sources.is_mps and sources.dtype == torch.bfloat16 and sources.shape[-1] % 128 == 0
            and sources.shape[-1] <= 1024 and qs.shape[0] <= 2)


def depth_attn(sources, qs, eps=1e-6):
    """Depth attention over sources stacked [S, N, D] bf16, in fp32 as the CUDA path's Triton kernel computes it:
    (out [NQ, N, D], lse [NQ, N])."""
    S, N, D = sources.shape
    NQ = qs.shape[0]
    out, lse = sources.new_empty(NQ, N, D, dtype=torch.float32), sources.new_empty(NQ, N, dtype=torch.float32)
    if D == 768:  # d 768 (Chrysalis 4): the compile-time-sized copy
        getattr(_eval_lib(), f"depth_attn_6_{NQ}")(sources.contiguous(), qs.float().contiguous(), out, lse, S, N, eps,
                                                   threads=-(-N // 8) * 256, group_size=256)
    else:
        _eval_lib().depth_attn(sources.contiguous(), qs.float().contiguous(), out, lse, S, N, D, NQ, eps,
                               threads=-(-N // 8) * 256, group_size=256)
    return out, lse


def gdn_recurrence(w, u, qg, kd, P, gl, step_off, nch, src, S_in, o, keep=True):
    """The chunked delta rule's recurrence for segments sorted by chunk count (chrysalis.model._chunk_gated_delta_packed):
    w, u, qg, kd [NC, H, 64, 128], P [NC, H, 64, 64], gl [NC, H] fp32; step_off [steps], nch, src [segments] int32;
    S_in [*, H, 128, 128] the states that src indexes. Writes these segments' chunks of o [NC, H, 64, 128]; returns
    their final states [segments, H, 128, 128]. One dispatch, instead of ~10 PyTorch ops per chunk index."""
    H, segs = w.shape[1], nch.shape[0]
    assert o.is_contiguous()
    S_out = w.new_empty(segs if keep else 1, H, 128, 128)  # 0.4 MB per segment: only what continuations read
    if segs:
        w, u, qg, kd, P, gl, S_in = (t.contiguous() for t in (w, u, qg, kd, P, gl, S_in))
        _eval_lib().gdn_recurrence(w, u, qg, kd, P, gl, step_off, nch, src, S_in, S_out, o, H, int(keep),
                                   threads=(8 * 128, H, segs), group_size=(128, 1, 1))
    return S_out
