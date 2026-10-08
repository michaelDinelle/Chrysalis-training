import torch

_EVAL_SOURCE = r"""
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#include <metal_stdlib>
using namespace metal;

inline float bf(float x) { return float(bfloat(x)); }

inline void round_bf(thread simdgroup_float8x8& m) {
    thread auto& e = m.thread_elements();
    e[0] = bf(e[0]);
    e[1] = bf(e[1]);
}

kernel void gdn_recurrence(device const float* w [[buffer(0)]],
                           device const float* u [[buffer(1)]],
                           device const float* qg [[buffer(2)]],
                           device const float* kd [[buffer(3)]],
                           device const float* P [[buffer(4)]],
                           device const float* gl [[buffer(5)]],
                           device const int* step_off [[buffer(6)]],
                           device const int* nch [[buffer(7)]],
                           device const int* src [[buffer(8)]],
                           device const float* S_in [[buffer(9)]],
                           device float* S_out [[buffer(10)]],
                           device float* o [[buffer(11)]],
                           constant uint& H [[buffer(12)]],
                           constant uint& keep [[buffer(13)]],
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
        for (uint k = 0; k < 128; k += 8) {
            simdgroup_float8x8 A[2], B[2];
            for (uint a = 0; a < 2; a++) simdgroup_load(A[a], wc + (16 * sg + 8 * a) * 128 + k, 128);
            for (uint b = 0; b < 2; b++) { simdgroup_load(B[b], S + k * 16 + 8 * b, 16); round_bf(B[b]); }
            for (uint a = 0; a < 2; a++) for (uint b = 0; b < 2; b++) simdgroup_multiply_accumulate(acc[a][b], A[a], B[b], acc[a][b]);
        }
        for (uint a = 0; a < 2; a++) for (uint b = 0; b < 2; b++) simdgroup_store(acc[a][b], V + (16 * sg + 8 * a) * 16 + 8 * b, 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const float* uc = u + ch * 8192 + vb * 16;
        for (uint i = tid; i < 64 * 16; i += 128) V[i] = bf(uc[(i / 16) * 128 + i % 16] - bf(V[i]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const float* qc = qg + ch * 8192;
        device const float* pc = P + ch * 4096;
        simdgroup_float8x8 t3[2][2];
        for (uint a = 0; a < 2; a++) for (uint b = 0; b < 2; b++) {
            acc[a][b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            t3[a][b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint k = 0; k < 128; k += 8) {
            simdgroup_float8x8 A[2], B[2];
            for (uint a = 0; a < 2; a++) simdgroup_load(A[a], qc + (16 * sg + 8 * a) * 128 + k, 128);
            for (uint b = 0; b < 2; b++) { simdgroup_load(B[b], S + k * 16 + 8 * b, 16); round_bf(B[b]); }
            for (uint a = 0; a < 2; a++) for (uint b = 0; b < 2; b++) simdgroup_multiply_accumulate(acc[a][b], A[a], B[b], acc[a][b]);
        }
        for (uint k = 0; k < 64; k += 8) {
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
        simdgroup_float8x8 t4[4][2];
        for (uint a = 0; a < 4; a++) for (uint b = 0; b < 2; b++) t4[a][b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        device const float* kc = kd + ch * 8192;
        for (uint k = 0; k < 64; k += 8) {
            simdgroup_float8x8 A[4], B[2];
            for (uint a = 0; a < 4; a++) simdgroup_load(A[a], kc + k * 128 + 32 * sg + 8 * a, 128, ulong2(0, 0), true);
            for (uint b = 0; b < 2; b++) simdgroup_load(B[b], V + k * 16 + 8 * b, 16);
            for (uint a = 0; a < 4; a++) for (uint b = 0; b < 2; b++) simdgroup_multiply_accumulate(t4[a][b], A[a], B[b], t4[a][b]);
        }
        float g = gl[ch];
        for (uint a = 0; a < 4; a++) for (uint b = 0; b < 2; b++) {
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

kernel void moe_combine(device const bfloat* out [[buffer(0)]],
                        device const long* pos [[buffer(1)]],
                        device const float* w [[buffer(2)]],
                        device float* y [[buffer(3)]],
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
inline float rms128(thread const float* v, uint lane, float eps) {
    float acc = 0;
    for (uint i = 0; i < 16; i++) acc += v[i] * v[i];
    acc = acc + simd_shuffle_down(acc, 4);
    acc = acc + simd_shuffle_down(acc, 2);
    acc = acc + simd_shuffle_down(acc, 1);
    return 1 / sqrt(simd_shuffle(acc, lane & ~7u) / 128.0f + eps);
}

kernel void gated_norm_in(device const float* x [[buffer(0)]],
                          device const float* w [[buffer(1)]],
                          device float* n [[buffer(2)]],
                          device bfloat* nb [[buffer(3)]],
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

kernel void gdn_out_norm(device const float* o [[buffer(0)]],
                         device const long* inv [[buffer(1)]],
                         device const bfloat* gate [[buffer(2)]],
                         device const float* w [[buffer(3)]],
                         device bfloat* out [[buffer(4)]],
                         constant uint& N [[buffer(5)]],
                         constant uint& H [[buffer(6)]],
                         constant float& eps [[buffer(7)]],
                         uint t [[thread_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    uint row = t / 8, l = lane % 8;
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

kernel void qk_norm_rope(device const bfloat* x [[buffer(0)]],
                         device const float* w [[buffer(1)]],
                         device const float* cs [[buffer(2)]],
                         device const float* sn [[buffer(3)]],
                         device bfloat* out [[buffer(4)]],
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

kernel void mome_values(device const float* table [[buffer(0)]],
                        device const long* tok [[buffer(1)]],
                        device const bfloat* gate [[buffer(2)]],
                        device const bfloat* mix [[buffer(3)]],
                        device const bfloat* v [[buffer(4)]],
                        device bfloat* out [[buffer(5)]],
                        constant uint& N [[buffer(6)]],
                        constant uint& heads [[buffer(7)]],
                        constant uint& slots [[buffer(8)]],
                        constant uint& rows [[buffer(9)]],
                        constant uint& stride [[buffer(10)]],
                        uint t [[thread_position_in_grid]]) {
    uint row = t / 32, c = t % 32 * 4;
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

kernel void attn_gates(device const bfloat* y [[buffer(0)]],
                       device const float* lse [[buffer(1)]],
                       device const float* sink [[buffer(2)]],
                       device const bfloat* gate [[buffer(3)]],
                       device bfloat* out [[buffer(4)]],
                       constant uint& N [[buffer(5)]],
                       constant uint& H [[buffer(6)]],
                       uint t [[thread_position_in_grid]]) {
    uint row = t / 32, c = t % 32 * 4;
    if (row >= N * H) return;
    float s = bf(1.0f / (1.0f + exp(-(lse[ulong(row % H) * N + row / H] - sink[row % H]))));
    for (uint i = 0; i < 4; i++) {
        ulong at = ulong(row) * 128 + c + i;
        out[at] = bfloat(bf(float(y[at]) * s) * bf(1.0f / (1.0f + exp(-float(gate[at])))));
    }
}

kernel void gdn_gates(device const ushort* a [[buffer(0)]],
                      device const ushort* b [[buffer(1)]],
                      device const float* lut_g [[buffer(2)]],
                      device const float* lut_b [[buffer(3)]],
                      device const long* rows [[buffer(4)]],
                      device float* g [[buffer(5)]],
                      device float* beta [[buffer(6)]],
                      constant uint& N [[buffer(7)]],
                      constant uint& H [[buffer(8)]],
                      uint i [[thread_position_in_grid]]) {
    long t = rows[i / H];
    uint h = i % H;
    bool real = t < long(N);
    g[i] = real ? lut_g[h * 65536 + a[ulong(t) * H + h]] : 0.0f;
    beta[i] = real ? lut_b[b[ulong(t) * H + h]] : 0.0f;
}

kernel void unit_lower_inverse64(device const float* L [[buffer(0)]],
                                 device float* X [[buffer(1)]],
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

kernel void gdn_prep(device const bfloat* u [[buffer(0)]],
                     device const float* cw [[buffer(1)]],
                     device const long* taps [[buffer(2)]],
                     device const long* rows [[buffer(3)]],
                     device float* q [[buffer(4)]],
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
        for (uint i = 0; i < 4; i++) w[i] = *(device const float4*)(cw + (ch + i) * 4);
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

kernel void attend_pack(device const bfloat* q [[buffer(0)]],
                        device const bfloat* k [[buffer(1)]],
                        device const bfloat* v [[buffer(2)]],
                        device const int* work [[buffer(3)]],
                        device bfloat* y [[buffer(4)]],
                        device float* lse [[buffer(5)]],
                        constant uint& N [[buffer(6)]],
                        constant uint& H [[buffer(7)]],
                        constant uint& KVH [[buffer(8)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        uint sgi [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint2 ntg [[threads_per_threadgroup]]) {
    threadgroup float KV[32 * 128];
    threadgroup float Sc[12 * 8 * 32];
    threadgroup float Dg[12 * 64];
    device const int* wk = work + tg.x * 5;
    int q0 = wk[0], nq = wk[1], d0 = wk[2], p0 = wk[3], np = wk[4];
    uint rep = H / KVH, kvh = tg.y, hi = sgi / 4, sg = sgi % 4, h = kvh * rep + hi, nt = ntg.x;
    for (uint i = tid; i < 12 * 64; i += nt) Dg[i] = 0.0f;
    simdgroup_float8x8 Q[16], O[16];
    for (uint j = 0; j < rep; j++) {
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
    uint r = lane / 4, c0 = (lane % 4) * 8;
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
        for (uint c = 0; c < 4; c++) {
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
        for (uint i = tid * 4; i < 32 * 128; i += nt * 4) {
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
    for (uint j = 0; j < rep; j++) {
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


inline float sigm(float x) { return 1.0f / (1.0f + exp(-x)); }

template <typename T>
inline void store4(device T* p, float4 v) { *(device vec<T, 4>*)p = vec<T, 4>(v); }

template <uint G, typename T>
inline void dar_read(thread const float4* h0, thread const float4* h1, device const float* w, device const float* ab,
                     device const float* sc, device T* xo, device float* bo, float eps, uint lane) {
    constexpr uint D = G * 128;
    float e = 0, z0 = 0, z1 = 0, z2 = 0, z3 = 0;
    device const float* wl = w + lane * 4;
    for (uint g = 0; g < G; g++) {
        e += dot(h0[g], h0[g]) + dot(h1[g], h1[g]);
        z0 += dot(h0[g], *(device const float4*)(wl + g * 128)) + dot(h1[g], *(device const float4*)(wl + D + g * 128));
        z1 += dot(h0[g], *(device const float4*)(wl + 2 * D + g * 128))
            + dot(h1[g], *(device const float4*)(wl + 3 * D + g * 128));
        z2 += dot(h0[g], *(device const float4*)(wl + 4 * D + g * 128))
            + dot(h1[g], *(device const float4*)(wl + 5 * D + g * 128));
        z3 += dot(h0[g], *(device const float4*)(wl + 6 * D + g * 128))
            + dot(h1[g], *(device const float4*)(wl + 7 * D + g * 128));
    }
    float r = 1.0f / sqrt(simd_sum(e) / float(2 * D) + eps / float(2 * D));
    float a0 = sigm(simd_sum(z0) * r * sc[0] + ab[0]), a1 = sigm(simd_sum(z1) * r * sc[0] + ab[1]);
    float b0 = 2 * sigm(simd_sum(z2) * r * sc[1] + ab[2]), b1 = 2 * sigm(simd_sum(z3) * r * sc[1] + ab[3]);
    for (uint g = 0; g < G; g++) store4(xo + g * 128 + lane * 4, a0 * h0[g] + a1 * h1[g]);
    if (lane == 0) { bo[0] = b0; bo[1] = b1; }
}

template <uint G, bool READ, typename T>
inline void dar_attn_fixed(device const bfloat* src, device const float* qs, device T* out, device float* lse,
                           device T* xo, device float* beta, device const float* w, device const float* ab,
                           device const float* sc, uint S, uint N, float eps, uint t, uint q, uint lane) {
    constexpr uint D = G * 128;
    if (t >= N) return;
    device const float* q0 = qs + 2 * q * D + lane * 4;
    float4 a0[G], a1[G];
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0, l1 = 0;
    for (uint g = 0; g < G; g++) { a0[g] = 0; a1[g] = 0; }
    for (uint s = 0; s < S; s++) {
        device const bfloat* x = src + (ulong(s) * N + t) * 2 * D + lane * 4;
        float4 x0[G], x1[G];
        float e0 = 0, e1 = 0, d0 = 0, d1 = 0;
        for (uint g = 0; g < G; g++) {
            x0[g] = float4(*(device const bfloat4*)(x + g * 128));
            x1[g] = float4(*(device const bfloat4*)(x + D + g * 128));
            e0 += dot(x0[g], x0[g]);
            e1 += dot(x1[g], x1[g]);
            d0 += dot(x1[g], *(device const float4*)(q0 + g * 128));
            d1 += dot(x0[g], *(device const float4*)(q0 + D + g * 128));
        }
        float r0 = 1.0f / sqrt(simd_sum(e0) / float(D) + eps), r1 = 1.0f / sqrt(simd_sum(e1) / float(D) + eps);
        float c = simd_sum(d0) * r1, mn = max(m0, c), a = exp(m0 - mn), b = exp(c - mn);
        for (uint g = 0; g < G; g++) a0[g] = a0[g] * a + b * x0[g];
        l0 = l0 * a + b;
        m0 = mn;
        c = simd_sum(d1) * r0; mn = max(m1, c); a = exp(m1 - mn); b = exp(c - mn);
        for (uint g = 0; g < G; g++) a1[g] = a1[g] * a + b * x1[g];
        l1 = l1 * a + b;
        m1 = mn;
    }
    for (uint g = 0; g < G; g++) { a0[g] = a0[g] / l0; a1[g] = a1[g] / l1; }
    if (READ && q == 0) {
        dar_read<G, T>(a0, a1, w, ab, sc, xo + ulong(t) * D, beta + 2 * t, eps, lane);
        return;
    }
    ulong o = (READ ? q - 1 : q) * ulong(N) + t;
    for (uint g = 0; g < G; g++) {
        store4(out + o * 2 * D + g * 128 + lane * 4, a0[g]);
        store4(out + o * 2 * D + D + g * 128 + lane * 4, a1[g]);
    }
    if (lane == 0) { lse[2 * o] = m0 + log(l0); lse[2 * o + 1] = m1 + log(l1); }
}

#define DAR_ATTN(NAME, G, READ, T)                                                                                   \
kernel void NAME(device const bfloat* src [[buffer(0)]], device const float* qs [[buffer(1)]],                       \
                 device T* out [[buffer(2)]], device float* lse [[buffer(3)]], device T* xo [[buffer(4)]],           \
                 device float* beta [[buffer(5)]], device const float* w [[buffer(6)]],                              \
                 device const float* ab [[buffer(7)]], device const float* sc [[buffer(8)]],                         \
                 constant uint& S [[buffer(9)]], constant uint& N [[buffer(10)]], constant uint& NQ [[buffer(11)]],  \
                 constant float& eps [[buffer(12)]], uint tg [[threadgroup_position_in_grid]],                       \
                 uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],                \
                 uint lane [[thread_index_in_simdgroup]]) {                                                          \
    uint i = tg * nsg + sg;                                                                                          \
    dar_attn_fixed<G, READ, T>(src, qs, out, lse, xo, beta, w, ab, sc, S, N, eps, i / NQ, i % NQ, lane);            \
}
DAR_ATTN(dar_attn_3, 3, false, float)
DAR_ATTN(dar_attn_6, 6, false, float)
DAR_ATTN(dar_layer_3, 3, true, bfloat)
DAR_ATTN(dar_layer_6, 6, true, bfloat)

template <uint G>
inline void dar_read2_fixed(device const bfloat* out, device const float* lse, device const bfloat* u,
                            device const float* beta, device const bfloat* y, device const float* q,
                            device const float* w, device const float* ab, device const float* sc,
                            device const float* kw, device const float* kb, device const float* ks, device bfloat* xo,
                            device float* beta2, device float* rho, uint N, uint has_y, float eps, uint t, uint lane) {
    constexpr uint D = G * 128;
    if (t >= N) return;
    float b0 = beta[2 * t], b1 = beta[2 * t + 1];
    float4 p0[G], p1[G], h0[G], h1[G];
    float e0 = 0, e1 = 0, d0 = 0, d1 = 0, k = 0;
    for (uint g = 0; g < G; g++) {
        ulong at = ulong(t) * D + g * 128 + lane * 4;
        float4 uv = float4(*(device const bfloat4*)(u + at)), yv = has_y ? float4(*(device const bfloat4*)(y + at)) : float4(0);
        p0[g] = float4(bfloat4(yv + b0 * uv));
        p1[g] = float4(bfloat4(yv + b1 * uv));
        h0[g] = float4(*(device const bfloat4*)(out + ulong(t) * 2 * D + g * 128 + lane * 4));
        h1[g] = float4(*(device const bfloat4*)(out + ulong(t) * 2 * D + D + g * 128 + lane * 4));
        e0 += dot(p0[g], p0[g]);
        e1 += dot(p1[g], p1[g]);
        d0 += dot(p1[g], *(device const float4*)(q + g * 128 + lane * 4));
        d1 += dot(p0[g], *(device const float4*)(q + D + g * 128 + lane * 4));
        k += dot(p0[g], *(device const float4*)(kw + g * 128 + lane * 4))
           + dot(p1[g], *(device const float4*)(kw + D + g * 128 + lane * 4));
    }
    e0 = simd_sum(e0);
    e1 = simd_sum(e1);
    float lp0 = simd_sum(d0) * (1.0f / sqrt(e1 / float(D) + eps)), lp1 = simd_sum(d1) * (1.0f / sqrt(e0 / float(D) + eps));
    float l = lse[2 * t], m = max(l, lp0), wa = exp(l - m), wb = exp(lp0 - m);
    for (uint g = 0; g < G; g++) h0[g] = (h0[g] * wa + p0[g] * wb) / (wa + wb);
    l = lse[2 * t + 1]; m = max(l, lp1); wa = exp(l - m); wb = exp(lp1 - m);
    for (uint g = 0; g < G; g++) h1[g] = (h1[g] * wa + p1[g] * wb) / (wa + wb);
    dar_read<G, bfloat>(h0, h1, w, ab, sc, xo + ulong(t) * D, beta2 + 2 * t, eps, lane);
    float r = 1.0f / sqrt((e0 + e1) / float(2 * D) + eps / float(2 * D));
    k = simd_sum(k) * r;
    if (lane == 0) rho[t] = sigm(k * ks[0] + kb[0]);
}

#define DAR_READ2(G)                                                                                                 \
kernel void dar_read2_##G(device const bfloat* out [[buffer(0)]], device const float* lse [[buffer(1)]],            \
                          device const bfloat* u [[buffer(2)]], device const float* beta [[buffer(3)]],             \
                          device const bfloat* y [[buffer(4)]], device const float* q [[buffer(5)]],                \
                          device const float* w [[buffer(6)]], device const float* ab [[buffer(7)]],                \
                          device const float* sc [[buffer(8)]], device const float* kw [[buffer(9)]],               \
                          device const float* kb [[buffer(10)]], device const float* ks [[buffer(11)]],             \
                          device bfloat* xo [[buffer(12)]], device float* beta2 [[buffer(13)]],                     \
                          device float* rho [[buffer(14)]], constant uint& N [[buffer(15)]],                        \
                          constant uint& has_y [[buffer(16)]], constant float& eps [[buffer(17)]],                  \
                          uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],     \
                          uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {       \
    dar_read2_fixed<G>(out, lse, u, beta, y, q, w, ab, sc, kw, kb, ks, xo, beta2, rho, N, has_y, eps, tg * nsg + sg, \
                       lane);                                                                                        \
}
DAR_READ2(3)
DAR_READ2(6)

template <typename TM>
inline void dar_write_t(device const bfloat4* u, device const float* beta, device const bfloat4* y,
                        device const float* rho, device const float* beta2, device const vec<TM, 4>* m,
                        device bfloat4* out, uint D4, uint has_y, uint i) {
    uint t = i / D4;
    float4 uv = float4(u[i]), yv = has_y ? float4(y[i]) : float4(0), mv = float4(m[i]);
    float4 p0 = float4(bfloat4(yv + beta[2 * t] * uv)), p1 = float4(bfloat4(yv + beta[2 * t + 1] * uv));
    float r = rho[t];
    out[i + t * D4] = bfloat4(r * p0 + (1 - r) * p1 + beta2[2 * t] * mv);
    out[i + t * D4 + D4] = bfloat4(r * p1 + (1 - r) * p0 + beta2[2 * t + 1] * mv);
}

#define DAR_WRITE(NAME, TM)                                                                                          \
kernel void NAME(device const bfloat4* u [[buffer(0)]], device const float* beta [[buffer(1)]],                      \
                 device const bfloat4* y [[buffer(2)]], device const float* rho [[buffer(3)]],                      \
                 device const float* beta2 [[buffer(4)]], device const vec<TM, 4>* m [[buffer(5)]],                  \
                 device bfloat4* out [[buffer(6)]], constant uint& D4 [[buffer(7)]], constant uint& has_y [[buffer(8)]], \
                 uint i [[thread_position_in_grid]]) {                                                               \
    dar_write_t<TM>(u, beta, y, rho, beta2, m, out, D4, has_y, i);                                                   \
}
DAR_WRITE(dar_write_bf16, bfloat)
DAR_WRITE(dar_write_f32, float)
"""

_EVAL_LIB = None


def available():
    return torch.backends.mps.is_available()


def _eval_lib():
    global _EVAL_LIB
    if _EVAL_LIB is None:
        _EVAL_LIB = torch.mps.compile_shader(_EVAL_SOURCE)
    return _EVAL_LIB


def moe_combine(out, pos, w):
    T, K = w.shape
    D = out.shape[1]
    assert D % 4 == 0, D
    y = w.new_empty(T, D)
    _eval_lib().moe_combine(out, pos, w.float().contiguous(), y, T, D, K, threads=T * (D // 4), group_size=256)
    return y


def gated_norm_in(x, w, eps):
    M, D = x.shape
    n, nb = torch.empty_like(x), x.new_empty(M, D, dtype=torch.bfloat16)
    _eval_lib().gated_norm_in(x.contiguous(), w.float().contiguous(), n, nb, M, D, float(eps),
                              threads=-(-M // 8) * 256, group_size=256)
    return n, nb


def gated_norm_out(n, s):
    assert n.numel() % 4 == 0 and n.shape == s.shape
    out, outb = torch.empty_like(n), torch.empty_like(s)
    _eval_lib().gated_norm_out(n.contiguous(), s.contiguous(), out, outb, threads=n.numel() // 4, group_size=256)
    return out, outb


def gdn_out_norm(o, inv, gate, w, eps):
    H, N = o.shape[1], inv.shape[0]
    assert o.shape[3] == 128 and gate.shape == (N, H * 128)
    out = gate.new_empty(N, H * 128)
    _eval_lib().gdn_out_norm(o.contiguous(), inv, gate.contiguous(), w.float().contiguous(), out, N, H, float(eps),
                             threads=-(-N * H * 8 // 256) * 256, group_size=256)
    return out


def qk_norm_rope(x, w, cos, sin, eps):
    N, H, D = x.shape
    assert D == 128 and x.stride(1) == 128 and x.stride(2) == 1 and cos.shape == sin.shape == (N, 32)
    out = x.new_empty(N, H, D)
    _eval_lib().qk_norm_rope(x, w.float().contiguous(), cos.contiguous(), sin.contiguous(), out, N, H, x.stride(0),
                             float(eps), threads=-(-N * H * 8 // 256) * 256, group_size=256)
    return out


def mome_values(table, tok, gate, mix, v):
    rows, slots, D = table.shape
    N, heads = mix.shape
    assert D == 128 and v.shape == (N, heads, D) and v.stride(1) == 128 and v.stride(2) == 1 and 2 <= slots
    out = v.new_empty(N, heads, D)
    _eval_lib().mome_values(table.contiguous(), tok.contiguous(), gate.contiguous(), mix.contiguous(), v, out, N, heads,
                            slots, rows, v.stride(0), threads=N * heads * 32, group_size=256)
    return out


def attn_gates(y, lse, sink, gate):
    N, H, D = y.shape
    assert D == 128
    out = torch.empty_like(y)
    _eval_lib().attn_gates(y.contiguous(), lse.contiguous(), sink.float().contiguous(), gate.contiguous(), out, N, H,
                           threads=N * H * 32, group_size=256)
    return out


def bf16_values(device):
    return torch.arange(1 << 16, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).to(device)


def gdn_gates(a, b, lut_g, lut_b, rows, chunk=64):
    N, H = a.shape
    R = rows.shape[0]
    g, beta = a.new_empty(R, H, dtype=torch.float32), a.new_empty(R, H, dtype=torch.float32)
    _eval_lib().gdn_gates(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16), lut_g, lut_b, rows, g,
                          beta, N, H, threads=R * H, group_size=256)
    return g.view(-1, chunk, H).transpose(1, 2), beta.view(-1, chunk, H).transpose(1, 2)


def unit_lower_inverse(lower):
    flat = lower.reshape(-1, 64, 64).contiguous()
    out = torch.empty_like(flat)
    _eval_lib().unit_lower_inverse64(flat, out, threads=flat.shape[0] * 64, group_size=64)
    return out.view(lower.shape)


def gdn_prep(u, conv_w, taps, rows):
    N, H, R = u.shape[0], u.shape[1] // 384, rows.shape[0]
    q, k, v = (u.new_empty(R // 64, H, 64, 128, dtype=torch.float32) for _ in range(3))
    _eval_lib().gdn_prep(u.contiguous(), conv_w.contiguous(), taps, rows, q, k, v, N, H, R,
                         threads=-(-R * H // 8) * 256, group_size=256)
    return q, k, v


def attend_pack(q, k, v, work):
    N, H = q.shape[:2]
    y, lse = torch.empty_like(q), q.new_empty(H, N, dtype=torch.float32)
    KVH = k.shape[1]
    assert H % KVH == 0 and H // KVH <= 3, (H, KVH)
    _eval_lib().attend_pack(q.contiguous(), k.contiguous(), v.contiguous(), work, y, lse, N, H, KVH,
                            threads=(work.shape[0] * 128 * (H // KVH), KVH), group_size=(128 * (H // KVH), 1))
    return y, lse


def dar_fits(x):
    return x.is_mps and x.dtype == torch.bfloat16 and x.shape[-1] in (384, 768)


def dar_attn(sources, qs, eps):
    S, N, _, D = sources.shape
    NQ = qs.shape[0]
    out, lse = sources.new_empty(NQ, N, 2, D, dtype=torch.float32), sources.new_empty(NQ, N, 2, dtype=torch.float32)
    getattr(_eval_lib(), f"dar_attn_{D // 128}")(sources.contiguous(), qs.float().contiguous(), out, lse, out, lse, lse,
                                                 lse, lse, S, N, NQ, eps, threads=-(-N * NQ // 8) * 256, group_size=256)
    return out, lse


def dar_layer(sources, qs, w, bias, scale, eps):
    S, N, _, D = sources.shape
    x, beta = sources.new_empty(N, D), sources.new_empty(N, 2, dtype=torch.float32)
    out, lse = sources.new_empty(N, 2, D), sources.new_empty(N, 2, dtype=torch.float32)
    f = lambda t: t.float().contiguous()
    getattr(_eval_lib(), f"dar_layer_{D // 128}")(sources.contiguous(), f(qs), out, lse, x, beta, f(w), f(bias),
                                                  f(scale), S, N, 2, eps, threads=-(-N * 2 // 8) * 256, group_size=256)
    return x, beta, out, lse


def dar_read2(out, lse, u, beta, y, q, w, bias, scale, kw, kbias, kscale, eps):
    N, _, D = out.shape
    x, beta2, rho = u.new_empty(N, D), lse.new_empty(N, 2), lse.new_empty(N)
    f = lambda t: t.float().contiguous()
    getattr(_eval_lib(), f"dar_read2_{D // 128}")(out.contiguous(), f(lse), u.contiguous(), f(beta),
                                                  u if y is None else y.contiguous(), f(q), f(w), f(bias), f(scale),
                                                  f(kw), f(kbias), f(kscale), x, beta2, rho, N, int(y is not None), eps,
                                                  threads=-(-N // 8) * 256, group_size=256)
    return x, beta2, rho


def dar_write(u, beta, y, rho, beta2, m):
    N, D = u.shape
    out = u.new_empty(N, 2, D)
    f = lambda t: t.float().contiguous()
    getattr(_eval_lib(), "dar_write_" + ("bf16" if m.dtype == torch.bfloat16 else "f32"))(
        u.contiguous(), f(beta), u if y is None else y.contiguous(), f(rho), f(beta2), m.contiguous(), out, D // 4,
        int(y is not None), threads=N * (D // 4), group_size=256)
    return out


def gdn_recurrence(w, u, qg, kd, P, gl, step_off, nch, src, S_in, o, keep=True):
    H, segs = w.shape[1], nch.shape[0]
    assert o.is_contiguous()
    S_out = w.new_empty(segs if keep else 1, H, 128, 128)
    if segs:
        w, u, qg, kd, P, gl, S_in = (t.contiguous() for t in (w, u, qg, kd, P, gl, S_in))
        _eval_lib().gdn_recurrence(w, u, qg, kd, P, gl, step_off, nch, src, S_in, S_out, o, H, int(keep),
                                   threads=(8 * 128, H, segs), group_size=(128, 1, 1))
    return S_out


_DECODE_HEADER = """
#include <metal_stdlib>
using namespace metal;
constant constexpr uint D = {}, F = {}, EH = {}, SMAX = {}, V = {}, NZ = {};
"""

_DECODE_SOURCE = r"""
constant constexpr uint R = D / 8, Q = D / 4, NSPLIT = 16;

inline float bf(float x) { return float(bfloat(x)); }
inline float sigm(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float softplus(float x) { return x > 20.0f ? x : log(1.0f + exp(x)); }
inline float4 ld(device const bfloat* p) { return float4(*(device const bfloat4*)p); }

inline float tg_sum(float v, threadgroup float* s, uint tid) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 31) == 0) s[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_sum(s[tid & 31]);
}

inline float tg_max(float v, threadgroup float* s, uint tid) {
    v = simd_max(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 31) == 0) s[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_max(s[tid & 31]);
}

inline float4 tg_sum5(float4 v, thread float& e, threadgroup float4* s4, threadgroup float* s, uint tid) {
    v = simd_sum(v);
    e = simd_sum(e);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 31) == 0) { s4[tid >> 5] = v; s[tid >> 5] = e; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    e = simd_sum(s[tid & 31]);
    return simd_sum(s4[tid & 31]);
}

inline bool prefetch(device const uint4* pf, uint pfn, device float* sink, uint tg, uint ntg, uint tid) {
    uint acc = 0;
    for (uint i = (tg - 1) * 1024 + tid; i < pfn; i += (ntg - 1) * 1024) acc ^= pf[i].x;
    if (acc == 0x9e3779b9u && tid == 1023) sink[0] = float(acc);
    return true;
}

inline bool last_group(device atomic_uint* cnt, uint n, uint tid, threadgroup uint* flag) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0) *flag = atomic_fetch_add_explicit(cnt, 1u, memory_order_relaxed) == n - 1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!*flag) return false;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    if (tid == 0) atomic_store_explicit(cnt, 0u, memory_order_relaxed);
    return true;
}

inline void gn_down(threadgroup float* tx, threadgroup float* red, device const float* nw, device const bfloat* wd,
                    device float* ab, uint g, uint tid) {
    uint sg = tid >> 5, lane = tid & 31;
    float e = 0;
    for (uint d = tid; d < D; d += 1024) e += tx[d] * tx[d];
    float r = rsqrt(tg_sum(e, red, tid) / float(D) + 1e-6f);
    for (uint d = tid; d < D; d += 1024) tx[d] = bf(bf(tx[d] * r) * bf(1.0f + nw[d]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 8) {
        uint row = g * 8 + sg;
        device const bfloat* w = wd + row * D;
        float acc = 0;
        for (uint i = lane; i < D / 8; i += 32)
            acc += dot(ld(w + 8 * i), ((threadgroup float4*)tx)[2 * i]) + dot(ld(w + 8 * i + 4), ((threadgroup float4*)tx)[2 * i + 1]);
        float a = bf(simd_sum(acc));
        if (lane == 0) ab[row] = bf(a / (1.0f + exp(-a)));
    }
}

inline void gn_up(threadgroup float* tx, threadgroup float* ta, threadgroup float4* tp, device const float* ab,
                  device const bfloat* wut, device bfloat* out, uint tid) {
    if (tid < R) ta[tid] = ab[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 4 * Q) {
        uint q = tid % Q, j0 = (tid / Q) * (R / 4);
        float4 v = 0;
        for (uint j = 0; j < R / 4; j++) v += ta[j0 + j] * ld(wut + (j0 + j) * D + 4 * q);
        tp[tid] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < Q) {
        float4 a = tp[tid] + tp[Q + tid] + tp[2 * Q + tid] + tp[3 * Q + tid];
        float4 n = ((threadgroup float4*)tx)[tid];
        float4 o;
        for (uint c = 0; c < 4; c++) o[c] = n[c] * 2.0f * bf(sigm(bf(a[c])));
        *(device bfloat4*)(out + 4 * tid) = bfloat4(o);
    }
}

inline void dar_read(threadgroup float* th, threadgroup float* tx, threadgroup float4* r4, threadgroup float* red,
                     device const float* w, device const float* ab, device const float* sc, thread float* beta, uint tid) {
    float e = 0;
    float4 z = 0;
    for (uint i = tid; i < 2 * D; i += 1024) {
        float h = th[i];
        e += h * h;
        z += h * float4(w[i], w[2 * D + i], w[4 * D + i], w[6 * D + i]);
    }
    z = tg_sum5(z, e, r4, red, tid);
    float r = 1.0f / sqrt(e / float(2 * D) + 1e-5f / float(2 * D));
    float a0 = sigm(z.x * r * sc[0] + ab[0]), a1 = sigm(z.y * r * sc[0] + ab[1]);
    beta[0] = 2 * sigm(z.z * r * sc[1] + ab[2]);
    beta[1] = 2 * sigm(z.w * r * sc[1] + ab[3]);
    for (uint d = tid; d < D; d += 1024) tx[d] = bf(a0 * th[d] + a1 * th[D + d]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void write_embed(device bfloat* out, device const int* toks, uint p, device const float* embed,
                        device const bfloat* bigram, float lam, uint rows, uint tid) {
    int tok = toks[p], prev = p > 0 ? toks[p - 1] : -1;
    uint row = rows - 1;
    if (prev >= 0) {
        int c = int(36313u * uint(tok)) ^ int(27191u * uint(prev)), M = int(rows - 1);
        row = uint(((c % M) + M) % M);
    }
    for (uint d = tid; d < D; d += 1024) {
        bfloat v = bfloat(embed[ulong(tok) * D + d] + lam * float(bigram[ulong(row) * D + d]));
        out[d] = v;
        out[D + d] = v;
    }
    threadgroup_barrier(mem_flags::mem_device);
}

inline void write_prev(device bfloat* out, device const bfloat* u, device const bfloat* m, device const float* pp,
                       device bfloat* ct, device const float* ps, uint tid, bool shift = true) {
    device const float* cw = pp + 24 * D;
    float b0 = ps[0], b1 = ps[1], r = ps[6], c0 = ps[4], c1 = ps[5];
    for (uint d = tid; d < D; d += 1024) {
        float mv = float(m[d]), t0 = float(ct[d]), t1 = float(ct[D + d]), t2 = float(ct[2 * D + d]);
        float mc = bf(mv * (1.0f + cw[d]) + (t2 * cw[D + d] + t1 * cw[2 * D + d] + t0 * cw[3 * D + d]));
        if (shift) { ct[d] = bfloat(t1); ct[D + d] = bfloat(t2); ct[2 * D + d] = m[d]; }
        float uv = float(u[d]), p0 = bf(b0 * uv), p1 = bf(b1 * uv);
        out[d] = bfloat(r * p0 + (1 - r) * p1 + c0 * mc);
        out[D + d] = bfloat(r * p1 + (1 - r) * p0 + c1 * mc);
    }
    threadgroup_barrier(mem_flags::mem_device);
}

inline void dar_weights(device const bfloat* src, uint S, device const float* qs, uint NQ, threadgroup float* sc,
                        threadgroup float* wt, threadgroup float* lse, uint tid) {
    uint sg = tid >> 5, lane = tid & 31;
    if (sg < S) {
        device const bfloat* x0 = src + sg * 2 * D;
        device const float4* q = (device const float4*)qs;
        float e0 = 0, e1 = 0;
        float4 d = 0;
        for (uint i = lane; i < Q; i += 32) {
            float4 a = ld(x0 + 4 * i), b = ld(x0 + D + 4 * i);
            e0 += dot(a, a); e1 += dot(b, b);
            d.x += dot(b, q[i]); d.y += dot(a, q[Q + i]);
            if (NQ > 1) { d.z += dot(b, q[2 * Q + i]); d.w += dot(a, q[3 * Q + i]); }
        }
        float r0 = 1.0f / sqrt(simd_sum(e0) / float(D) + 1e-5f), r1 = 1.0f / sqrt(simd_sum(e1) / float(D) + 1e-5f);
        d = simd_sum(d);
        if (lane == 0) { sc[sg * 4] = d.x * r1; sc[sg * 4 + 1] = d.y * r0; sc[sg * 4 + 2] = d.z * r1; sc[sg * 4 + 3] = d.w * r0; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        for (uint j = 0; j < 2 * NQ; j++) {
            float v = lane < S ? sc[lane * 4 + j] : -INFINITY, m = simd_max(v), x = lane < S ? exp(v - m) : 0.0f;
            float l = simd_sum(x);
            if (lane < SMAX) wt[lane * 4 + j] = x / l;
            if (lane == 0) lse[j] = m + log(l);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void blk_in(device bfloat* src [[buffer(0)]], device const int* toks [[buffer(1)]],
                   device const float* embed [[buffer(2)]], device const bfloat* bigram [[buffer(3)]],
                   device const bfloat* u [[buffer(4)]], device const bfloat* m [[buffer(5)]],
                   device const float* pp [[buffer(6)]], device bfloat* ct [[buffer(7)]],
                   device const float* ps [[buffer(8)]], device const float* pc [[buffer(9)]],
                   device const bfloat* gw [[buffer(10)]], device float* st [[buffer(11)]],
                   device bfloat* part [[buffer(12)]], device bfloat* xn [[buffer(13)]],
                   constant uint& S [[buffer(14)]], constant uint& p [[buffer(15)]], constant float& lam [[buffer(16)]],
                   constant uint& rows [[buffer(17)]], device const uint4* pf [[buffer(18)]], constant uint& pfn [[buffer(19)]],
                   device float* ab [[buffer(20)]], device atomic_uint* cnt [[buffer(21)]],
                   uint tid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]],
                   uint ntg [[threadgroups_per_grid]]) {
    if (tg >= R / 8) { prefetch(pf, pfn, st + 7, tg - R / 8 + 1, ntg - R / 8 + 1, tid); return; }
    threadgroup float4 th4[2 * Q], tx4[Q], tp4[4 * Q], r4[32];
    threadgroup float ta[R], red[32], sc[SMAX * 4], wt[SMAX * 4], lse[4];
    threadgroup uint flag;
    threadgroup float* th = (threadgroup float*)th4, * tx = (threadgroup float*)tx4;
    if (S == 1) write_embed(src, toks, p, embed, bigram, lam, rows, tid);
    else write_prev(src + (S - 1) * 2 * D, u, m, pp, ct, ps, tid, false);
    dar_weights(src, S, pc, 2, sc, wt, lse, tid);
    if (tid < D) {
        uint j = tid / Q, q = tid % Q, c = j & 1;
        float4 acc = 0;
        for (uint s = 0; s < SMAX; s++) acc += wt[s * 4 + j] * ld(src + (min(s, S - 1) * 2 + c) * D + 4 * q);
        if (j < 2) th4[c * Q + q] = acc;
        else *(device bfloat4*)(part + c * D + 4 * q) = bfloat4(acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float beta[2];
    dar_read(th, tx, r4, red, pc + 4 * D, pc + 28 * D, pc + 28 * D + 4, beta, tid);
    if (tid == 0) { st[0] = beta[0]; st[1] = beta[1]; st[2] = lse[2]; st[3] = lse[3]; }
    gn_down(tx, red, pc + 22 * D, gw, ab, tg, tid);
    if (!last_group(cnt, R / 8, tid, &flag)) return;
    if (S > 1)
        for (uint d = tid; d < D; d += 1024) { bfloat t1 = ct[D + d], t2 = ct[2 * D + d]; ct[d] = t1; ct[D + d] = t2; ct[2 * D + d] = m[d]; }
    gn_up(tx, ta, tp4, ab, gw + R * D, xn, tid);
}

kernel void blk_mid(device const bfloat* part [[buffer(0)]], device const bfloat* u [[buffer(1)]],
                    device const float* pc [[buffer(2)]], device const bfloat* gw [[buffer(3)]],
                    device float* st [[buffer(4)]], device bfloat* xn [[buffer(5)]], device const uint4* pf [[buffer(6)]],
                    constant uint& pfn [[buffer(7)]], device float* ab [[buffer(8)]], device atomic_uint* cnt [[buffer(9)]],
                    uint tid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]],
                    uint ntg [[threadgroups_per_grid]]) {
    if (tg >= R / 8) { prefetch(pf, pfn, st + 7, tg - R / 8 + 1, ntg - R / 8 + 1, tid); return; }
    threadgroup float4 th4[2 * Q], tx4[Q], tp4[4 * Q], r4[32];
    threadgroup float ta[R], red[32];
    threadgroup uint flag;
    threadgroup float* th = (threadgroup float*)th4, * tx = (threadgroup float*)tx4, * tp = (threadgroup float*)tp4;
    float b0 = st[0], b1 = st[1], k = 0;
    float4 v = 0;
    device const float* q = pc + 2 * D;
    device const float* kw = pc + 20 * D;
    for (uint d = tid; d < D; d += 1024) {
        float uv = float(u[d]), p0 = bf(b0 * uv), p1 = bf(b1 * uv);
        tp[d] = p0; tp[D + d] = p1;
        v += float4(p0 * p0, p1 * p1, p1 * q[d], p0 * q[D + d]);
        k += p0 * kw[d] + p1 * kw[D + d];
    }
    v = tg_sum5(v, k, r4, red, tid);
    float lp0 = v.z / sqrt(v.y / float(D) + 1e-5f), lp1 = v.w / sqrt(v.x / float(D) + 1e-5f);
    float l = st[2], mx = max(l, lp0), wa0 = exp(l - mx), wb0 = exp(lp0 - mx);
    l = st[3]; mx = max(l, lp1);
    float wa1 = exp(l - mx), wb1 = exp(lp1 - mx);
    for (uint d = tid; d < D; d += 1024) {
        th[d] = (float(part[d]) * wa0 + tp[d] * wb0) / (wa0 + wb0);
        th[D + d] = (float(part[D + d]) * wa1 + tp[D + d] * wb1) / (wa1 + wb1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float beta[2];
    dar_read(th, tx, r4, red, pc + 12 * D, pc + 28 * D + 6, pc + 28 * D + 10, beta, tid);
    float r = 1.0f / sqrt((v.x + v.y) / float(2 * D) + 1e-5f / float(2 * D));
    float rho = sigm(k * r * pc[28 * D + 13] + pc[28 * D + 12]);
    gn_down(tx, red, pc + 23 * D, gw + 2 * R * D, ab, tg, tid);
    if (!last_group(cnt, R / 8, tid, &flag)) return;
    if (tid == 0) { st[4] = beta[0]; st[5] = beta[1]; st[6] = rho; }
    gn_up(tx, ta, tp4, ab, gw + 3 * R * D, xn, tid);
}

kernel void blk_out(device bfloat* src [[buffer(0)]], device const bfloat* u [[buffer(1)]],
                    device const bfloat* m [[buffer(2)]], device const float* pp [[buffer(3)]],
                    device bfloat* ct [[buffer(4)]], device const float* ps [[buffer(5)]],
                    device const float* fq [[buffer(6)]], device const float* nw [[buffer(7)]],
                    device bfloat* hb [[buffer(8)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float th[D], red[32], sc[SMAX * 4], wt[SMAX * 4], lse[4];
    write_prev(src + (SMAX - 1) * 2 * D, u, m, pp, ct, ps, tid);
    dar_weights(src, SMAX, fq, 1, sc, wt, lse, tid);
    float e = 0;
    for (uint d = tid; d < D; d += 1024) {
        float a0 = 0, a1 = 0;
        for (uint s = 0; s < SMAX; s++) { a0 += wt[s * 4] * float(src[s * 2 * D + d]); a1 += wt[s * 4 + 1] * float(src[(s * 2 + 1) * D + d]); }
        th[d] = a0 + a1;
        e += th[d] * th[d];
    }
    float r = rsqrt(tg_sum(e, red, tid) / float(D) + 1e-6f);
    for (uint d = tid; d < D; d += 1024) hb[d] = bfloat(th[d] * r * (1.0f + nw[d]));
}

template <uint K>
inline void mv_row(device const bfloat* W, device const bfloat* x, device bfloat* y, device const bfloat* bias, uint N,
                   uint mode, uint split, uint row, uint lane) {
    if (row >= N) return;
    device const bfloat* w = W + ulong(row) * K;
    float acc = 0;
    for (uint i = lane * 8; i < K; i += 256) acc += dot(ld(w + i), ld(x + i)) + dot(ld(w + i + 4), ld(x + i + 4));
    acc = simd_sum(acc);
    if (lane != 0) return;
    if (mode == 1) acc += float(bias[row]);
    if (mode == 2 && row >= split) { float t = max(bf(acc), 0.0f); acc = t * t; }
    y[row] = bfloat(acc);
}

template <uint K>
kernel void mv(device const bfloat* W [[buffer(0)]], device const bfloat* x [[buffer(1)]], device bfloat* y [[buffer(2)]],
               device const bfloat* bias [[buffer(3)]], constant uint& N [[buffer(4)]], constant uint& mode [[buffer(5)]],
               constant uint& split [[buffer(6)]], uint tg [[threadgroup_position_in_grid]],
               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    mv_row<K>(W, x, y, bias, N, mode, split, tg * 8 + sg, lane);
}
template [[host_name("mv_d")]] kernel void mv<D>(device const bfloat*, device const bfloat*, device bfloat*,
    device const bfloat*, constant uint&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("mv_f")]] kernel void mv<F>(device const bfloat*, device const bfloat*, device bfloat*,
    device const bfloat*, constant uint&, constant uint&, constant uint&, uint, uint, uint);

inline void mv_tg(device const bfloat* W, threadgroup float4* xs4, device bfloat* y, uint N, uint row, uint lane) {
    if (row >= N) return;
    device const bfloat* w = W + ulong(row) * 768;
    float acc = 0;
    for (uint i = lane * 8; i < 768; i += 256) acc += dot(ld(w + i), xs4[i / 4]) + dot(ld(w + i + 4), xs4[i / 4 + 1]);
    acc = simd_sum(acc);
    if (lane == 0) y[row] = bfloat(acc);
}

inline void route(device const bfloat* rl, device const float* rb, threadgroup int* ei, threadgroup float* ew, uint tid) {
    if (tid < 32) {
        float s[4], v[4], sw[3];
        uint e[3];
        for (uint i = 0; i < 4; i++) { s[i] = sqrt(softplus(float(rl[tid * 4 + i]))); v[i] = s[i] + rb[tid * 4 + i]; }
        for (uint k = 0; k < 3; k++) {
            uint bi = 0;
            for (uint i = 1; i < 4; i++) if (v[i] > v[bi]) bi = i;
            float best = simd_max(v[bi]);
            uint win = simd_min(v[bi] == best ? tid : 32u);
            sw[k] = simd_shuffle(s[bi], win);
            e[k] = simd_shuffle(tid * 4 + bi, win);
            if (tid == win) v[bi] = -INFINITY;
        }
        float tot = sw[0] + sw[1] + sw[2];
        if (tid < 3) { ei[tid] = int(e[tid]); ew[tid] = sw[tid] / tot * 2.5f; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void moe_up(device const bfloat* Wg [[buffer(0)]], device const bfloat* x [[buffer(1)]],
                   device const bfloat* rl [[buffer(2)]], device const float* rb [[buffer(3)]], device bfloat* h [[buffer(4)]],
                   uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int ei[3];
    threadgroup float ew[3];
    route(rl, rb, ei, ew, tid);
    uint row = tg * 8 + sg;
    if (row >= 3 * EH) return;
    device const bfloat* w = Wg + (ulong(ei[row / EH]) * EH + row % EH) * D;
    float acc = 0;
    for (uint i = lane * 8; i < D; i += 256) acc += dot(ld(w + i), ld(x + i)) + dot(ld(w + i + 4), ld(x + i + 4));
    acc = simd_sum(acc);
    if (lane == 0) { float t = max(bf(acc), 0.0f); h[row] = bfloat(t * t); }
}

kernel void moe_down(device const bfloat* Wd [[buffer(0)]], device const bfloat* Ws [[buffer(1)]],
                     device const bfloat* h [[buffer(2)]], device const bfloat* hs [[buffer(3)]],
                     device const bfloat* rl [[buffer(4)]], device const float* rb [[buffer(5)]], device bfloat* y [[buffer(6)]],
                     uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int ei[3];
    threadgroup float ew[3];
    route(rl, rb, ei, ew, tid);
    uint row = tg * 8 + sg;
    if (row >= D) return;
    float a[4] = {0, 0, 0, 0};
    for (uint i = lane * 4; i < EH; i += 128) {
        for (uint j = 0; j < 3; j++) a[j] += dot(ld(Wd + (ulong(ei[j]) * D + row) * EH + i), ld(h + j * EH + i));
        a[3] += dot(ld(Ws + ulong(row) * EH + i), ld(hs + i));
    }
    float e = 0;
    for (uint j = 0; j < 3; j++) e += ew[j] * bf(simd_sum(a[j]));
    float s = bf(simd_sum(a[3]));
    if (lane == 0) y[row] = bfloat(bf(e) + s);
}

kernel void gdn_step(device const bfloat* P [[buffer(0)]], device const float* cw [[buffer(1)]],
                     device bfloat* ut [[buffer(2)]], device float* S [[buffer(3)]], device const float* A_log [[buffer(4)]],
                     device const float* dt_bias [[buffer(5)]], device bfloat* o [[buffer(6)]], constant uint& p [[buffer(7)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float qk[256], vv[32], red[16], pk[8 * 32], pq[8 * 32], vn[32];
    constexpr uint C = 3 * 768;
    uint h = tg.y, vb = tg.x, sg = tid >> 5, lane = tid & 31;
    device const bfloat* t0 = ut + ((p + 1) % 4) * C;
    device const bfloat* t1 = ut + ((p + 2) % 4) * C;
    device const bfloat* t2 = ut + ((p + 3) % 4) * C;
    device bfloat* tw = ut + (p % 4) * C;
    {
        uint c = (tid / 128) * 768 + h * 128 + tid % 128;
        float acc = float(t0[c]) * cw[c * 4] + float(t1[c]) * cw[c * 4 + 1] + float(t2[c]) * cw[c * 4 + 2]
                  + float(P[c]) * cw[c * 4 + 3];
        qk[tid] = bf(acc / (1.0f + exp(-acc)));
        if ((tid % 128) / 32 == vb) tw[c] = P[c];
    }
    if (tid < 32) {
        uint c = 1536 + h * 128 + vb * 32 + tid;
        float acc = float(t0[c]) * cw[c * 4] + float(t1[c]) * cw[c * 4 + 1] + float(t2[c]) * cw[c * 4 + 2]
                  + float(P[c]) * cw[c * 4 + 3];
        vv[tid] = bf(acc / (1.0f + exp(-acc)));
        tw[c] = P[c];
    }
    float e = simd_sum(qk[tid] * qk[tid]);
    if (lane == 0) red[sg] = e;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float nq = sqrt(red[0] + red[1] + red[2] + red[3]), nk = sqrt(red[4] + red[5] + red[6] + red[7]);
    float x = tid < 128 ? bf(qk[tid] / max(nq, 1e-12f)) * 0.08838834764831845f : bf(qk[tid] / max(nk, 1e-12f));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qk[tid] = x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float d = simd_sum(tid < 128 ? x * qk[tid + 128] : 0.0f);
    if (lane == 0) red[8 + sg] = d;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float qkd = red[8] + red[9] + red[10] + red[11];
    float beta = bf(sigm(float(P[C + 768 + 6 + h])));
    float decay = exp(bf(-exp(A_log[h]) * softplus(float(P[C + 768 + h]) + dt_bias[h])));
    uint col = vb * 32 + lane;
    device float* Sh = S + ulong(h) * 128 * 128 + col;
    float sv[16], ks = 0, qs = 0;
    for (uint i = 0; i < 16; i++) {
        uint k = sg * 16 + i;
        sv[i] = Sh[k * 128];
        ks += qk[128 + k] * sv[i];
        qs += qk[k] * sv[i];
    }
    pk[sg * 32 + lane] = ks;
    pq[sg * 32 + lane] = qs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        float a = 0, b2 = 0;
        for (uint g = 0; g < 8; g++) { a += pk[g * 32 + tid]; b2 += pq[g * 32 + tid]; }
        float nv = beta * (vv[tid] - decay * a);
        vn[tid] = nv;
        o[h * 128 + vb * 32 + tid] = bfloat(decay * b2 + qkd * nv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float nv = vn[lane];
    for (uint i = 0; i < 16; i++) {
        uint k = sg * 16 + i;
        Sh[k * 128] = decay * sv[i] + qk[128 + k] * nv;
    }
}

kernel void mv_gdn(device const bfloat* W [[buffer(0)]], device const bfloat* o [[buffer(1)]],
                   device const bfloat* P [[buffer(2)]], device const float* onw [[buffer(3)]], device bfloat* y [[buffer(4)]],
                   constant uint& goff [[buffer(5)]], uint tg [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                   uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float4 xs4[192];
    threadgroup float hs[24];
    threadgroup float* xs = (threadgroup float*)xs4;
    float v[3];
    for (uint j = 0; j < 3; j++) {
        v[j] = float(o[tid + 256 * j]);
        float e = simd_sum(v[j] * v[j]);
        if (lane == 0) hs[sg * 3 + j] = e;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < 3; j++) {
        uint i = tid + 256 * j, h = i / 128, base = (h % 2) * 4, jj = h / 2;
        float r = rsqrt((hs[base * 3 + jj] + hs[(base + 1) * 3 + jj] + hs[(base + 2) * 3 + jj] + hs[(base + 3) * 3 + jj]) / 128.0f + 1e-6f);
        xs[i] = bf(bf(bf(v[j] * r) * bf(1.0f + onw[i % 128])) * bf(sigm(float(P[goff + i]))));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mv_tg(W, xs4, y, D, tg * 8 + sg, lane);
}

inline void attn_prep(device const bfloat* P, device const float* cw, device bfloat* kt, device const float* table,
                      device const int* toks, device const float* qnw, device const float* knw, device const float* inv,
                      device bfloat* Kc, device bfloat* Vc, device bfloat* qo, device const int* rowof, uint p, uint sg,
                      uint lane) {
    bool isk = sg >= 6;
    uint hh = isk ? sg - 6 : sg;
    float x[4];
    for (uint i = 0; i < 4; i++) {
        uint d = lane * 4 + i;
        if (isk) {
            uint c = hh * 128 + d;
            float kv = float(P[768 + c]), t0 = float(kt[c]), t1 = float(kt[256 + c]), t2 = float(kt[512 + c]);
            x[i] = bf(kv * (1.0f + cw[c]) + (t2 * cw[256 + c] + t1 * cw[512 + c] + t0 * cw[768 + c]));
            kt[c] = bfloat(t1); kt[256 + c] = bfloat(t2); kt[512 + c] = P[768 + c];
        } else {
            x[i] = float(P[hh * 128 + d]);
        }
    }
    if (isk) {
        float g = lane < 24 ? float(P[2048 + hh * 24 + lane]) : -INFINITY;
        float g0 = simd_max(g);
        uint a0 = simd_min(g == g0 ? lane : 32u);
        float g1 = simd_max(lane == a0 ? -INFINITY : g);
        uint a1 = simd_min(lane != a0 && g == g1 ? lane : 32u);
        float w0 = sigm(g0), w1 = sigm(g1), sw = w0 + w1;
        w0 /= sw; w1 /= sw;
        float k2 = 2.0f * sigm(float(P[2096 + hh]));
        ulong row = ulong(rowof[toks[p]]) * 24;
        for (uint i = 0; i < 4; i++) {
            uint d = lane * 4 + i;
            float mv = bf(k2 * (w0 * table[(row + a0) * 128 + d] + w1 * table[(row + a1) * 128 + d]));
            Vc[(ulong(p) * 2 + hh) * 128 + d] = bfloat(float(P[1024 + hh * 128 + d]) + mv);
        }
    }
    float e = simd_sum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]);
    float r = rsqrt(e / 128.0f + 1e-6f);
    device const float* w = isk ? knw : qnw;
    for (uint i = 0; i < 4; i++) x[i] = bf(bf(x[i] * r) * bf(1.0f + w[lane * 4 + i]));
    float o[4];
    for (uint i = 0; i < 4; i++) {
        uint d = lane * 4 + i;
        float partner = simd_shuffle_xor(x[i], 8u);
        if (d < 64) {
            float ang = float(p) * inv[d % 32], c = precise::cos(ang), sn = precise::sin(ang);
            o[i] = d < 32 ? x[i] * c - partner * sn : partner * sn + x[i] * c;
        } else {
            o[i] = x[i];
        }
    }
    for (uint i = 0; i < 4; i++) {
        uint d = lane * 4 + i;
        if (isk) Kc[(ulong(p) * 2 + hh) * 128 + d] = bfloat(o[i]);
        else qo[hh * 128 + d] = bfloat(o[i]);
    }
}

kernel void proj_attn(device const bfloat* W [[buffer(0)]], device const bfloat* xn [[buffer(1)]],
                      device bfloat* P [[buffer(2)]], device const bfloat* bias [[buffer(3)]],
                      device const float* cw [[buffer(4)]], device bfloat* kt [[buffer(5)]],
                      device const float* table [[buffer(6)]], device const int* toks [[buffer(7)]],
                      device const float* qnw [[buffer(8)]], device const float* knw [[buffer(9)]],
                      device const float* inv [[buffer(10)]], device bfloat* Kc [[buffer(11)]],
                      device bfloat* Vc [[buffer(12)]], device bfloat* qo [[buffer(13)]],
                      device const int* rowof [[buffer(14)]], device atomic_uint* cnt [[buffer(15)]],
                      constant uint& N [[buffer(16)]], constant uint& p [[buffer(17)]],
                      uint tid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]],
                      uint ntg [[threadgroups_per_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint flag;
    mv_row<D>(W, xn, P, bias, N, 1, 0, tg * 32 + sg, lane);
    if (!last_group(cnt, ntg, tid, &flag)) return;
    if (sg < 8) attn_prep(P, cw, kt, table, toks, qnw, knw, inv, Kc, Vc, qo, rowof, p, sg, lane);
}

kernel void attn_part(device const bfloat* q [[buffer(0)]], device const bfloat* Kc [[buffer(1)]],
                      device const bfloat* Vc [[buffer(2)]], device float* part [[buffer(3)]],
                      constant uint& n [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float4 qs[96], to[8 * 96];
    threadgroup float tm[24], tl[24];
    uint g = tg.y, j0 = tg.x * 256 + sg * 32, j = j0 + lane;
    if (tid < 96) qs[tid] = ld(q + (g * 3 + tid / 32) * 128 + (tid % 32) * 4);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool ok = j < n;
    device const bfloat* kr = Kc + (ulong(min(j, n - 1)) * 2 + g) * 128;
    float a0 = 0, a1 = 0, a2 = 0;
    for (uint i = 0; i < 32; i++) {
        float4 kk = ld(kr + 4 * i);
        a0 += dot(qs[i], kk); a1 += dot(qs[32 + i], kk); a2 += dot(qs[64 + i], kk);
    }
    float s0 = ok ? a0 / sqrt(128.0f) : -INFINITY, s1 = ok ? a1 / sqrt(128.0f) : -INFINITY;
    float s2 = ok ? a2 / sqrt(128.0f) : -INFINITY;
    float m0 = simd_max(s0), m1 = simd_max(s1), m2 = simd_max(s2);
    float p0 = ok ? exp(s0 - m0) : 0.0f, p1 = ok ? exp(s1 - m1) : 0.0f, p2 = ok ? exp(s2 - m2) : 0.0f;
    float l0 = simd_sum(p0), l1 = simd_sum(p1), l2 = simd_sum(p2);
    p0 = bf(p0); p1 = bf(p1); p2 = bf(p2);
    float4 o0 = 0, o1 = 0, o2 = 0;
    for (uint jj = 0; jj < 32; jj++) {
        float4 vv = ld(Vc + (ulong(min(j0 + jj, n - 1)) * 2 + g) * 128 + lane * 4);
        o0 += simd_shuffle(p0, jj) * vv; o1 += simd_shuffle(p1, jj) * vv; o2 += simd_shuffle(p2, jj) * vv;
    }
    bool any = j0 < n;
    to[sg * 96 + lane] = o0; to[sg * 96 + 32 + lane] = o1; to[sg * 96 + 64 + lane] = o2;
    if (lane == 0) {
        tm[sg * 3] = any ? m0 : -INFINITY; tm[sg * 3 + 1] = any ? m1 : -INFINITY; tm[sg * 3 + 2] = any ? m2 : -INFINITY;
        tl[sg * 3] = l0; tl[sg * 3 + 1] = l1; tl[sg * 3 + 2] = l2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 96) {
        uint h = tid / 32, d = tid % 32;
        float M = -INFINITY;
        for (uint k = 0; k < 8; k++) M = max(M, tm[k * 3 + h]);
        float L = 0;
        float4 O = 0;
        for (uint k = 0; k < 8; k++) {
            float w = tm[k * 3 + h] == -INFINITY ? 0.0f : exp(tm[k * 3 + h] - M);
            L += tl[k * 3 + h] * w;
            O += to[k * 96 + h * 32 + d] * w;
        }
        device float* pp = part + ((tg.x * 2 + g) * 3 + h) * 132;
        *(device float4*)(pp + 4 + d * 4) = O;
        if (d == 0) { pp[0] = M; pp[1] = L; }
    }
}

kernel void mv_attn(device const bfloat* W [[buffer(0)]], device const float* part [[buffer(1)]],
                    device const float* sink [[buffer(2)]], device const bfloat* P [[buffer(3)]], device bfloat* y [[buffer(4)]],
                    constant uint& goff [[buffer(5)]], constant uint& ns [[buffer(6)]], uint tg [[threadgroup_position_in_grid]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float4 xs4[192];
    threadgroup float hw[6 * NSPLIT], hl[6];
    threadgroup float* xs = (threadgroup float*)xs4;
    if (tid < 6 * NSPLIT) {
        uint h = tid / NSPLIT, s = tid % NSPLIT;
        float m = s < ns ? part[(s * 6 + h) * 132] : -INFINITY, M = m;
        for (uint k = NSPLIT / 2; k > 0; k /= 2) M = max(M, simd_shuffle_xor(M, k));
        float w = m == -INFINITY ? 0.0f : exp(m - M), L = w * (s < ns ? part[(s * 6 + h) * 132 + 1] : 0.0f);
        for (uint k = NSPLIT / 2; k > 0; k /= 2) L += simd_shuffle_xor(L, k);
        hw[tid] = w;
        if (s == 0) hl[h] = M + log(L);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < 3; j++) {
        uint i = tid + 256 * j, h = i / 128, d = i % 128;
        float O = 0;
        for (uint s = 0; s < NSPLIT; s++) O += hw[h * NSPLIT + s] * part[(min(s, ns - 1) * 6 + h) * 132 + 4 + d];
        float lse = hl[h], sgt = bf(sigm(lse - sink[h]));
        float L = 0;
        for (uint s = 0; s < NSPLIT; s++) L += hw[h * NSPLIT + s] * part[(min(s, ns - 1) * 6 + h) * 132 + 1];
        xs[i] = bf(bf(bf(O / L) * sgt) * bf(sigm(float(P[goff + i]))));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mv_tg(W, xs4, y, D, tg * 8 + sg, lane);
}

kernel void head_ptr(device const bfloat* W [[buffer(0)]], device const bfloat* x [[buffer(1)]], device float* y [[buffer(2)]],
                     device float* zp [[buffer(3)]], device const float* psink [[buffer(4)]], device bfloat* keys [[buffer(5)]],
                     device const int* toks [[buffer(6)]], device atomic_uint* pcopy [[buffer(7)]],
                     device float* asink [[buffer(8)]], device atomic_uint* cnt [[buffer(9)]],
                     constant float& gain [[buffer(10)]], constant uint& p [[buffer(11)]], constant uint& row0 [[buffer(12)]],
                     uint tg [[threadgroup_position_in_grid]], uint ntg [[threadgroups_per_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                     uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tz[32];
    threadgroup float4 q4[32];
    threadgroup float red[32];
    threadgroup uint flag;
    uint row = row0 + tg * 32 + sg;
    float e = 0;
    if (row < V + 256) {
        device const bfloat* w = W + ulong(row) * D;
        float acc = 0;
        for (uint i = lane * 8; i < D; i += 256) acc += dot(ld(w + i), ld(x + i)) + dot(ld(w + i + 4), ld(x + i + 4));
        acc = bf(simd_sum(acc));
        float l = acc;
        if (row < V) { l = 10.0f * precise::tanh(acc / 10.0f); e = exp(l - 10.0f); }
        if (lane == 0) y[row] = l;
    }
    if (lane == 0) tz[sg] = e;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float s = simd_sum(tz[lane]);
        if (lane == 0) zp[tg] = s;
    }
    if (!last_group(cnt, ntg, tid, &flag)) return;
    threadgroup float* q = (threadgroup float*)q4;
    device const float* qk = y + V;
    float v = tid < 256 ? qk[tid] : 0;
    float eq = tg_sum(tid < 128 ? v * v : 0, red, tid), ek = tg_sum(tid >= 128 && tid < 256 ? v * v : 0, red, tid);
    if (tid < 128) q[tid] = bf(v * rsqrt(eq / 128.0f + 1.1920929e-07f) * gain);
    else if (tid < 256) keys[ulong(p) * 128 + tid - 128] = bfloat(v * rsqrt(ek / 128.0f + 1.1920929e-07f));
    if (row0 > 0) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = -INFINITY;
    float sc[4];
    for (uint r = 0; r < 4; r++) {
        uint j = tid + 1024 * r;
        sc[r] = -INFINITY;
        if (j < p) {
            device const bfloat* kr = keys + ulong(j) * 128;
            float a = 0;
            for (uint i = 0; i < 32; i++) a += dot(q4[i], ld(kr + 4 * i));
            sc[r] = a * 0.08838834764831845f;
            m = max(m, sc[r]);
        }
    }
    float ss = 0;
    for (uint i = 0; i < 32; i++) ss += dot(q4[i], *(device const float4*)(psink + 4 * i));
    ss *= 0.08838834764831845f;
    m = max(tg_max(m, red, tid), ss);
    float l = 0;
    for (uint r = 0; r < 4; r++) if (tid + 1024 * r < p) l += exp(sc[r] - m);
    l = tg_sum(l, red, tid) + exp(ss - m);
    for (uint r = 0; r < 4; r++) {
        uint j = tid + 1024 * r;
        if (j < p) atomic_fetch_add_explicit(pcopy + toks[j], uint(exp(sc[r] - m) / l * 2147483648.0f), memory_order_relaxed);
    }
    if (tid == 0) asink[0] = exp(ss - m) / l;
}

kernel void dry(device const int* toks [[buffer(0)]], device const bool* brk [[buffer(1)]],
                device atomic_uint* best [[buffer(2)]], constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i + 1 >= n) return;
    int nxt = toks[i + 1];
    if (brk[nxt]) return;
    uint run = 0;
    for (uint b = 0; b < 50; b++) {
        if (b + 1 > n) break;
        int tail = toks[n - 1 - b];
        if (brk[tail] || b > i || toks[i - b] != tail) break;
        run++;
    }
    atomic_fetch_max_explicit(best + nxt, run, memory_order_relaxed);
}

inline uint hash32(uint x) {
    x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16;
    return x;
}

inline void tg_argmax(float v, uint i, threadgroup float* tv, threadgroup uint* ti, thread float& bv, thread uint& bi,
                      uint tid) {
    float sv = simd_max(v);
    uint si = simd_min(v == sv ? i : 0xffffffffu);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 31) == 0) { tv[tid >> 5] = sv; ti[tid >> 5] = si; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float a = tv[tid & 31];
    bv = simd_max(a);
    bi = simd_min(a == bv ? ti[tid & 31] : 0xffffffffu);
}

inline uint bin1(float y, float M) { return uint(min((M - y) * 64.0f, 4095.0f)); }
inline uint bin2(float y, float M, uint b) { return uint(min(max((M - y) * 64.0f - float(b), 0.0f) * 4096.0f, 4095.0f)); }

inline uint crossing(device const uint* h, uint target, float frac, thread uint* before, thread uint* total,
                     threadgroup uint* ts, threadgroup uint* tb, uint tid) {
    uint c[4], s = 0;
    for (uint j = 0; j < 4; j++) { c[j] = h[tid * 4 + j]; s += c[j]; }
    uint pre = simd_prefix_exclusive_sum(s), sgt = simd_sum(s);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 31) == 0) ts[tid >> 5] = sgt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sv = ts[tid & 31];
    pre += simd_shuffle(simd_prefix_exclusive_sum(sv), tid >> 5);
    *total = simd_sum(sv);
    if (frac > 0) target = uint(ceil(frac * float(*total)));
    if (tid == 0) { tb[0] = 4096; tb[1] = 0; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (pre < target && pre + s >= target) {
        uint acc = pre, j = 0;
        for (; j < 3 && acc + c[j] < target; j++) acc += c[j];
        tb[0] = tid * 4 + j;
        tb[1] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    *before = tb[1];
    return tb[0];
}

struct Cut {
    float it, M, lo, lthr;
    uint kb, ks, pb, ps;
};

inline bool keep(float y, thread const Cut& C) {
    if (!(y >= C.lo)) return false;
    uint b = bin1(y, C.M);
    if (b > C.kb || (b == C.kb && bin2(y, C.M, b) > C.ks)) return false;
    if (b > C.pb || (b == C.pb && bin2(y, C.M, b) > C.ps)) return false;
    return y - C.M >= C.lthr || y == C.M;
}

kernel void samp(device const float* logits [[buffer(0)]], device const float* zp [[buffer(1)]],
                 device float* pcopy [[buffer(2)]], device const float* asink [[buffer(3)]],
                 device float* counts [[buffer(4)]], device uint* drym [[buffer(5)]], device const float* prm [[buffer(6)]],
                 device int* toks [[buffer(7)]], device float* out [[buffer(8)]], device float* xs [[buffer(9)]],
                 device float* fs [[buffer(10)]], device float* part [[buffer(11)]], device uint* hist [[buffer(12)]],
                 constant uint& p [[buffer(13)]], constant uint& seed [[buffer(14)]], constant uint& phase [[buffer(15)]],
                 uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float red[32], tv[32];
    threadgroup uint ti[32], tsu[32], tbu[2];
    uint flags = uint(prm[11]), v = tg * 1024 + tid, lane = tid & 31;
    device float* pt = part + tg * 20;
    float T = prm[0];
    if (phase == 1) {
        float z = 0;
        for (uint i = tid; i < NZ; i += 1024) z += zp[i];
        float lse = 10.0f + log(tg_sum(z, red, tid));
        float alpha = exp(logits[1] - lse), gain = 1.0f + alpha * asink[0] / max(1.0f - alpha, 1e-6f);
        float pc = float(as_type<uint>(pcopy[v])) / 2147483648.0f;
        float f = log(max(v == 1 ? 0.0f : exp(logits[v] - lse) * gain + alpha * pc, 1e-30f));
        pcopy[v] = 0;
        fs[v] = f;
        float x = f;
        if (flags & 64) { float c = counts[v]; x -= prm[7] * c + prm[6] * (c > 0 ? 1.0f : 0.0f); }
        if (flags & 1) {
            float mm = float(drym[v]);
            drym[v] = 0;
            if (mm >= prm[10]) x -= min(prm[8] * pow(prm[9], mm - prm[10]), 1e4f);
        }
        xs[v] = x;
        if (tid < 256) hist[tg * 256 + tid] = 0;
        float4 a = simd_sum(float4(exp(f), x, x * x, 0));
        float b = simd_max(x), it = 1.0f / max(T, 1e-4f), ez = simd_sum(exp((x - b) * it));
        threadgroup float4 t4[32];
        threadgroup float tz[32];
        threadgroup float cv[160];
        threadgroup uint ci[160];
        uint sg = tid >> 5;
        bool taken = false;
        for (uint k = 0; k < 5; k++) {
            float m = simd_max(taken ? -INFINITY : f);
            uint w = simd_min(!taken && f == m ? v : 0xffffffffu);
            taken = taken || w == v;
            if (lane == 0) { cv[sg * 5 + k] = m; ci[sg * 5 + k] = w; }
        }
        if (lane == 0) { t4[sg] = a; tv[sg] = b; tz[sg] = ez; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float4 s = simd_sum(t4[lane]);
            float mx = simd_max(tv[lane]), zt = simd_sum(tz[lane] * exp((tv[lane] - mx) * it));
            if (lane == 0) { pt[0] = s.x; pt[1] = mx; pt[2] = s.y; pt[3] = s.z; pt[18] = zt; }
            float c5[5];
            uint i5[5];
            for (uint j = 0; j < 5; j++) { c5[j] = cv[lane * 5 + j]; i5[j] = ci[lane * 5 + j]; }
            uint h = 0;
            for (uint k = 0; k < 5; k++) {
                float mine = h < 5 ? c5[min(h, 4u)] : -INFINITY;
                uint mi = h < 5 ? i5[min(h, 4u)] : 0xffffffffu;
                float m = simd_max(mine);
                uint w = simd_min(mine == m ? mi : 0xffffffffu);
                if (h < 5 && mi == w) h++;
                if (lane == 0) { pt[4 + k] = m; pt[9 + k] = float(w); }
            }
        }
        return;
    }
    if (phase == 8) {
        float zf = part[lane * 20] + part[(lane + 32) * 20];
        zf = simd_sum(zf);
        float b0 = part[lane * 20 + 16], b1 = part[(lane + 32) * 20 + 16];
        uint i0 = uint(part[lane * 20 + 17]), i1 = uint(part[(lane + 32) * 20 + 17]);
        float bv = b1 > b0 || (b1 == b0 && i1 < i0) ? b1 : b0;
        uint bi = b1 > b0 || (b1 == b0 && i1 < i0) ? i1 : i0;
        float gv = simd_max(bv);
        uint choice = simd_min(bv == gv ? bi : 0xffffffffu);
        float cv[10];
        uint ci[10];
        for (uint k = 0; k < 10; k++) {
            uint c = lane + 32 * k;
            cv[k] = part[(c / 5) * 20 + 4 + c % 5];
            ci[k] = uint(part[(c / 5) * 20 + 9 + c % 5]);
        }
        uint taken = 0;
        for (uint r = 0; r < 5; r++) {
            float mv = -INFINITY;
            uint mi = 0xffffffffu, mk = 0;
            for (uint k = 0; k < 10; k++)
                if (!(taken & (1u << k)) && (cv[k] > mv || (cv[k] == mv && ci[k] < mi))) { mv = cv[k]; mi = ci[k]; mk = k; }
            float wv = simd_max(mv);
            uint wi = simd_min(mv == wv ? mi : 0xffffffffu);
            if (mi == wi) taken |= 1u << mk;
            if (lane == 0) { out[2 + r] = exp(wv) / zf; out[7 + r] = float(wi); }
        }
        if (lane == 0) {
            out[0] = float(choice);
            out[1] = exp(fs[choice]) / zf;
            counts[choice] += 1.0f;
            toks[p + 1] = int(choice);
        }
        return;
    }
    float4 st = tid < 64 ? float4(part[tid * 20], part[tid * 20 + 2], part[tid * 20 + 3], 0) : float4(0);
    float xm = tid < 64 ? part[tid * 20 + 1] : -INFINITY;
    st = simd_sum(st);
    xm = simd_max(xm);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0 || tid == 32) { red[tid / 32 * 4] = st.x; red[tid / 32 * 4 + 1] = st.y; red[tid / 32 * 4 + 2] = st.z; red[tid / 32 * 4 + 3] = xm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s1 = red[1] + red[5], s2 = red[2] + red[6];
    xm = max(red[3], red[7]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Cut C = {1.0f / max(T, 1e-4f), 0, -INFINITY, -INFINITY, 4096, 0, 4096, 0};
    C.M = xm * C.it;
    if (flags & 2) {
        float mean = s1 / float(V);
        C.lo = (xm - prm[5] * sqrt(max(s2 / float(V) - mean * mean, 0.0f))) * C.it;
    }
    float y = xs[v] * C.it;
    uint before, total;
    if ((flags & 4) && phase >= 3) {
        C.kb = crossing(hist, uint(prm[1]), 0, &before, &total, tsu, tbu, tid);
        C.ks = 4095;
        if (phase >= 4 && C.kb < 4096) C.ks = crossing(hist + 4096, uint(prm[1]) - before, 0, &before, &total, tsu, tbu, tid);
    }
    if (phase == 2 || phase == 3) {
        bool k = y >= C.lo;
        if (phase == 2 && k) atomic_fetch_add_explicit((device atomic_uint*)hist + bin1(y, C.M), 1u, memory_order_relaxed);
        if (phase == 3 && k && bin1(y, C.M) == C.kb)
            atomic_fetch_add_explicit((device atomic_uint*)hist + 4096 + bin2(y, C.M, C.kb), 1u, memory_order_relaxed);
        return;
    }
    if ((flags & 8) && phase >= 5) {
        uint all;
        C.pb = crossing(hist + 8192, 0, prm[2], &before, &all, tsu, tbu, tid);
        C.ps = 4095;
        if (phase >= 6 && C.pb < 4096)
            C.ps = crossing(hist + 12288, uint(ceil(prm[2] * float(all))) - before, 0, &before, &total, tsu, tbu, tid);
    }
    if (phase == 4 || phase == 5) {
        float zt = tid < 64 ? part[tid * 20 + 18] * exp(part[tid * 20 + 1] * C.it - C.M) : 0.0f;
        float z = tg_sum(zt, red, tid);
        Cut K = C;
        K.pb = 4096;
        uint w = uint(exp(y - C.M) / z * 2147483648.0f);
        if (keep(y, K) && w > 0) {
            uint b = bin1(y, C.M);
            if (phase == 4) atomic_fetch_add_explicit((device atomic_uint*)hist + 8192 + b, w, memory_order_relaxed);
            else if (b == C.pb)
                atomic_fetch_add_explicit((device atomic_uint*)hist + 12288 + bin2(y, C.M, b), w, memory_order_relaxed);
        }
        return;
    }
    if (flags & 16) C.lo = max(C.lo, C.M + log(prm[3]));
    if (phase == 6) {
        bool k = keep(y, C);
        float e = k ? exp(y - C.M) : 0.0f, ed = k ? e * (y - C.M) : 0.0f;
        e = tg_sum(e, red, tid);
        ed = tg_sum(ed, red, tid);
        if (tid == 0) { pt[14] = e; pt[15] = ed; }
        return;
    }
    if (flags & 32) {
        float e = tg_sum(tid < 64 ? part[tid * 20 + 14] : 0.0f, red, tid);
        float ed = tg_sum(tid < 64 ? part[tid * 20 + 15] : 0.0f, red, tid);
        float lz = log(e), ent = lz - ed / e;
        C.lthr = log(min(prm[4], sqrt(prm[4]) * exp(-ent))) + lz;
    }
    float best = -INFINITY;
    uint bi = 0xffffffffu;
    if (keep(y, C)) {
        if (T > 0) {
            uint key = hash32(seed ^ hash32(p * 0x9e3779b9u + 0x7f4a7c15u));
            y -= log(-log((float(hash32(key ^ hash32(v)) >> 8) + 0.5f) * (1.0f / 16777216.0f)));
        }
        best = y;
        bi = v;
    }
    float gb;
    uint gi;
    tg_argmax(best, bi, tv, ti, gb, gi, tid);
    if (tid == 0) { pt[16] = gb; pt[17] = float(gi); }
}
"""

_DECODE_LIBS = {}


def decode_lib(*dims):
    if dims not in _DECODE_LIBS:
        _DECODE_LIBS[dims] = torch.mps.compile_shader(_DECODE_HEADER.format(*dims) + _DECODE_SOURCE)
    return _DECODE_LIBS[dims]
