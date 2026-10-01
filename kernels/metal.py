"""Metal kernels for decoding on a Mac (one token at a time), where the compiled PyTorch step is bound by the number of
GPU dispatches, not by memory: ~570 kernels per token, a few microseconds each. Each op here does in a few dispatches
what PyTorch does in many, reading every weight once and in place.

Each op is a torch custom op (opaque to torch.compile, so the compiled decoding step calls it without a graph break)
whose reference is the PyTorch code path it replaces, in chrysalis/model.py; tests/test_metal.py checks them against
each other. bf16 roundings sit where the compiled PyTorch step has them (each matmul's output; a fused elementwise
chain rounds once at the end), so the two agree to bf16 precision.

Requires the MPS backend (Apple GPU, Metal 3.1 for bfloat); `available()` says whether these ops can run.
"""
import torch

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

_LIB = None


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

