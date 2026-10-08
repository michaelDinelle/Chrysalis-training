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
