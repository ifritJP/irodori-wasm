// The WASM SIMD128 kernels: products, the snake and the attention on 128-bit vectors and the
// threads of parallel_for.
//
// The linear memory is at most 4 GiB, so no weight of the Q8_0 file is copied: the int8 products and the f32 products
// of the encoders read the file's blocks in place (34 bytes: a half scale and 32 int8), and only weights of other types
// (the codec's F32 ones at int8) are quantized into a copy. WASM has no conversion from half precision and no BF16 or
// int8-by-uint8 dot product that is exact: int8 products widen both sides to int16 (i16x8.load8x8_s) and multiply
// pairs (i32x4.dot_i16x8_s), whose integer sums are exact; bf16 is not offered.

#include <wasm_simd128.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

#include "gguf.h"
#include "kernels.h"
#include "numeric.h"
#include "kernels/spectral.h"
#include "parallel.h"

namespace irodori {
namespace {

constexpr int64_t kQ8Bytes = 34;
int64_t blocks(int64_t in) { return (in + kBlock - 1) / kBlock; }

// n values of a block of 32 as int8 and their scale, zeros past n (0.1.2's numeric.h; the WASM products keep a scale
// for each block of 32 inputs).
inline float quantize_block(const float * v, int64_t n, int8_t * q) {
    float most = 0;
    for (int64_t i = 0; i < n; i++) most = std::fmax(most, std::fabs(v[i]));
    const float inverse = most > 0 ? 127.0f / most : 0.0f;
    for (int64_t i = 0; i < kBlock; i++) q[i] = i < n ? (int8_t) std::nearbyint(v[i] * inverse) : (int8_t) 0;
    return most / 127.0f;
}

Pages<uint8_t> zeroed_pages(size_t n) {
    Pages<uint8_t> p = allocate_pages<uint8_t>(n);
    std::memset(p.get(), 0, n);
    return p;
}

// int8 products, fast (default): weights repacked so that each 32-bit lane is an output channel holding four inputs,
// summed by i32x4.relaxed_dot_i8x16_i7x16_add (vpdpbusd where the CPU has AVX-VNNI). Its second operand must be 7-bit,
// so the input is quantized to [-63, 63] (one bit below the native kernels) and offset by 64, which -64 times the
// weights' sum takes off. Exact: the weights read in place and both sides widened to int16 (i32x4.dot_i16x8_s), the
// input at the native kernels' 8 bits, about 3 times slower.
bool g_exact_int8 = false;
constexpr int64_t kLane = 4;  // channels per vector

inline float hsum(v128_t v) {
    return (wasm_f32x4_extract_lane(v, 0) + wasm_f32x4_extract_lane(v, 1)) +
           (wasm_f32x4_extract_lane(v, 2) + wasm_f32x4_extract_lane(v, 3));
}

// Four halves to floats: the exponent rebiased by a multiply by 2^112, exact for normal and subnormal halves (the
// weights hold no infinity or NaN).
inline v128_t half4(const uint16_t * h) {
    const v128_t u = wasm_u32x4_extend_low_u16x8(wasm_v128_load64_zero(h));
    const v128_t sign = wasm_i32x4_shl(wasm_v128_and(u, wasm_i32x4_splat(0x8000)), 16);
    const v128_t em = wasm_i32x4_shl(wasm_v128_and(u, wasm_i32x4_splat(0x7fff)), 13);
    return wasm_v128_or(sign, wasm_f32x4_mul(em, wasm_f32x4_splat(5.192296858534828e+33f)));
}

// ─── packing ────────────────────────────────────────────────────────────────

void pack(const Source & w, Format format, Packed & p) {
    // A once-per-sentence Q8_0 weight (Format::Q8_0) is read in place as the f32 products read Q8_0 blocks.
    if (format == Format::Q8_0) format = Format::F16;
    p.format = format;
    p.in = w.in;
    p.out = w.out;
    p.k = w.k;
    p.src = w.type;
    if (format == Format::BF16) throw std::runtime_error("the WASM kernels run f32 and int8, not bf16");
    const int64_t rows = w.k * w.out, nb = blocks(w.in);
    if (format == Format::Int8 && !g_exact_int8) {
        // [tap][group of 4 channels][block][8 quads][4 channels][4 inputs], a scale and -64 times the block's sum per
        // [tap][group][block][channel]; channels past `out` zero.
        p.src = DType::BF16;  // marks the lane layout
        const int64_t groups = (w.out + kLane - 1) / kLane;
        p.store = zeroed_pages((size_t) (w.k * groups * nb * kBlock * kLane));
        p.scales.assign((size_t) (w.k * groups * nb * kLane), 0.0f);
        p.sums.assign(p.scales.size(), 0);
        parallel_for(w.k * groups, [&](int64_t job) {
            const int64_t tap = job / groups, g = job % groups;
            std::vector<float> row((size_t) w.in);
            int8_t q[kBlock];
            for (int64_t o = g * kLane; o < std::min(w.out, (g + 1) * kLane); o++) {
                const int64_t r = tap * w.out + o;
                if (w.type != DType::Q8_0) {
                    for (int64_t i = 0; i < w.in; i++) {
                        row[(size_t) i] = w.type == DType::F32 ? static_cast<const float *>(w.data)[r * w.in + i]
                                                               : f16_to_f32(static_cast<const uint16_t *>(w.data)[r * w.in + i]);
                    }
                }
                for (int64_t j = 0; j < nb; j++) {
                    float scale;
                    if (w.type == DType::Q8_0) {
                        const Q8Block & b = static_cast<const Q8Block *>(w.data)[r * nb + j];
                        std::copy(b.q, b.q + kBlock, q);
                        scale = f16_to_f32(b.d);
                    } else {
                        std::fill(q, q + kBlock, (int8_t) 0);
                        scale = quantize_block(row.data() + j * kBlock, std::min(kBlock, w.in - j * kBlock), q);
                    }
                    const size_t block = (size_t) ((tap * groups + g) * nb + j);
                    int8_t * panel = reinterpret_cast<int8_t *>(p.store.get()) + block * kBlock * kLane;
                    int32_t sum = 0;
                    for (int64_t i = 0; i < kBlock; i++) sum += q[i];
                    for (int64_t i = 0; i < kBlock; i += 4) std::memcpy(panel + (i / 4 * kLane + o % kLane) * 4, q + i, 4);
                    p.scales[block * kLane + (size_t) (o % kLane)] = scale;
                    p.sums[block * kLane + (size_t) (o % kLane)] = -64 * sum;
                }
            }
        });
        p.values = p.store.get();
        return;
    }
    if (w.type == DType::Q8_0) {
        // In place; the blocks' scales widened once, since every product reads them.
        p.values = w.data;
        p.scales.resize((size_t) (rows * nb));
        const Q8Block * b = static_cast<const Q8Block *>(w.data);
        parallel_for(rows, [&](int64_t r) {
            for (int64_t j = 0; j < nb; j++) p.scales[(size_t) (r * nb + j)] = f16_to_f32(b[r * nb + j].d);
        });
        return;
    }
    if (format != Format::Int8) {
        if (format == Format::F32 && w.type != DType::F32) throw std::logic_error("an F32 weight is packed from F32 alone");
        p.values = w.data;  // F32 or F16 rows, read in place
        return;
    }
    // Int8 from F32 or F16: quantized as the plain kernels quantize it.
    p.src = DType::F32;  // marks the copied layout (32-byte blocks with float scales)
    p.store = zeroed_pages((size_t) (rows * nb * kBlock));
    p.scales.resize((size_t) (rows * nb));
    parallel_for(rows, [&](int64_t r) {
        std::vector<float> row((size_t) w.in);
        const int64_t at = r * w.in;
        for (int64_t i = 0; i < w.in; i++) {
            row[(size_t) i] = w.type == DType::F32 ? static_cast<const float *>(w.data)[at + i]
                                                   : f16_to_f32(static_cast<const uint16_t *>(w.data)[at + i]);
        }
        int8_t * dst = reinterpret_cast<int8_t *>(p.store.get()) + r * nb * kBlock;
        for (int64_t j = 0; j < nb; j++) {
            p.scales[(size_t) (r * nb + j)] = quantize_block(row.data() + j * kBlock, std::min(kBlock, w.in - j * kBlock), dst + j * kBlock);
        }
    });
    p.values = p.store.get();
}

// ─── snake ──────────────────────────────────────────────────────────────────

// sin^2 x as the AVX-512 kernels take it: x - q pi/2 = r in three parts, Cephes's sinf polynomial, squared, and
// cos^2 r = 1 - sin^2 r for odd q.
inline v128_t sin2(v128_t x) {
    const v128_t qf = wasm_f32x4_nearest(wasm_f32x4_mul(x, wasm_f32x4_splat(0.63661977236758134f)));
    const v128_t q = wasm_i32x4_trunc_sat_f32x4(qf);
    v128_t r = wasm_f32x4_relaxed_nmadd(qf, wasm_f32x4_splat(1.5703125f), x);
    r = wasm_f32x4_relaxed_nmadd(qf, wasm_f32x4_splat(4.837512969970703125e-4f), r);
    r = wasm_f32x4_relaxed_nmadd(qf, wasm_f32x4_splat(7.54978995489188216e-8f), r);
    const v128_t r2 = wasm_f32x4_mul(r, r);
    v128_t s = wasm_f32x4_relaxed_madd(r2, wasm_f32x4_splat(-1.9515295891e-4f), wasm_f32x4_splat(8.3321608736e-3f));
    s = wasm_f32x4_relaxed_madd(s, r2, wasm_f32x4_splat(-1.6666654611e-1f));
    s = wasm_f32x4_relaxed_madd(wasm_f32x4_mul(s, r2), r, r);
    const v128_t s2 = wasm_f32x4_mul(s, s);
    const v128_t odd = wasm_i32x4_eq(wasm_v128_and(q, wasm_i32x4_splat(1)), wasm_i32x4_splat(1));
    return wasm_v128_bitselect(wasm_f32x4_sub(wasm_f32x4_splat(1.0f), s2), s2, odd);
}

void snake_row(const float * x, float * y, int64_t c, const float * alpha, const float * inv_alpha) {
    int64_t i = 0;
    for (; i + 4 <= c; i += 4) {
        const v128_t v = wasm_v128_load(x + i);
        const v128_t s2 = sin2(wasm_f32x4_mul(v, wasm_v128_load(alpha + i)));
        wasm_v128_store(y + i, wasm_f32x4_relaxed_madd(s2, wasm_v128_load(inv_alpha + i), v));
    }
    for (; i < c; i++) {
        const float s = std::sin(x[i] * alpha[i]);
        y[i] = x[i] + s * s * inv_alpha[i];
    }
}

void snake(const float * x, float * y, int64_t t, int64_t c, const float * alpha, const float * inv_alpha) {
    parallel_for((t + 31) / 32, [&](int64_t j) {
        for (int64_t n = j * 32; n < std::min(t, (j + 1) * 32); n++) snake_row(x + n * c, y + n * c, c, alpha, inv_alpha);
    });
}

// ─── products ───────────────────────────────────────────────────────────────

inline float quantize_lane_regs8(v128_t v0, v128_t v1, v128_t v2, v128_t v3,
                                 v128_t v4, v128_t v5, v128_t v6, v128_t v7, uint8_t * dst) {
    const v128_t m0 = wasm_f32x4_pmax(wasm_f32x4_abs(v0), wasm_f32x4_abs(v1));
    const v128_t m1 = wasm_f32x4_pmax(wasm_f32x4_abs(v2), wasm_f32x4_abs(v3));
    const v128_t m2 = wasm_f32x4_pmax(wasm_f32x4_abs(v4), wasm_f32x4_abs(v5));
    const v128_t m3 = wasm_f32x4_pmax(wasm_f32x4_abs(v6), wasm_f32x4_abs(v7));
    v128_t mx = wasm_f32x4_pmax(wasm_f32x4_pmax(m0, m1), wasm_f32x4_pmax(m2, m3));
    mx = wasm_f32x4_pmax(mx, wasm_i32x4_shuffle(mx, mx, 2, 3, 0, 1));
    mx = wasm_f32x4_pmax(mx, wasm_i32x4_shuffle(mx, mx, 1, 0, 3, 2));
    const float amax = wasm_f32x4_extract_lane(mx, 0);
    const float d = amax * (1.0f / 63.0f);
    const v128_t vid = wasm_f32x4_splat(d > 0.0f ? 1.0f / d : 0.0f);
    const v128_t c64 = wasm_i32x4_splat(64);
    const v128_t q0 = wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(wasm_f32x4_mul(v0, vid))), c64);
    const v128_t q1 = wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(wasm_f32x4_mul(v1, vid))), c64);
    const v128_t q2 = wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(wasm_f32x4_mul(v2, vid))), c64);
    const v128_t q3 = wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(wasm_f32x4_mul(v3, vid))), c64);
    const v128_t q4 = wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(wasm_f32x4_mul(v4, vid))), c64);
    const v128_t q5 = wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(wasm_f32x4_mul(v5, vid))), c64);
    const v128_t q6 = wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(wasm_f32x4_mul(v6, vid))), c64);
    const v128_t q7 = wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(wasm_f32x4_mul(v7, vid))), c64);
    wasm_v128_store(dst + 0, wasm_u8x16_narrow_i16x8(wasm_i16x8_narrow_i32x4(q0, q1), wasm_i16x8_narrow_i32x4(q2, q3)));
    wasm_v128_store(dst + 16, wasm_u8x16_narrow_i16x8(wasm_i16x8_narrow_i32x4(q4, q5), wasm_i16x8_narrow_i32x4(q6, q7)));
    return d;
}

inline float quantize_lane_block32(const float * xb, uint8_t * dst) {
    return quantize_lane_regs8(wasm_v128_load(xb + 0),  wasm_v128_load(xb + 4),
                               wasm_v128_load(xb + 8),  wasm_v128_load(xb + 12),
                               wasm_v128_load(xb + 16), wasm_v128_load(xb + 20),
                               wasm_v128_load(xb + 24), wasm_v128_load(xb + 28), dst);
}

inline v128_t snake4(const float * x, const float * alpha, const float * inv_alpha) {
    const v128_t v = wasm_v128_load(x);
    return wasm_f32x4_relaxed_madd(sin2(wasm_f32x4_mul(v, wasm_v128_load(alpha))), wasm_v128_load(inv_alpha), v);
}

inline float snake_quantize_lane_block32(const float * xb, const float * alpha, const float * inv_alpha, uint8_t * dst) {
    return quantize_lane_regs8(
        snake4(xb + 0, alpha + 0, inv_alpha + 0),   snake4(xb + 4, alpha + 4, inv_alpha + 4),
        snake4(xb + 8, alpha + 8, inv_alpha + 8),   snake4(xb + 12, alpha + 12, inv_alpha + 12),
        snake4(xb + 16, alpha + 16, inv_alpha + 16), snake4(xb + 20, alpha + 20, inv_alpha + 20),
        snake4(xb + 24, alpha + 24, inv_alpha + 24), snake4(xb + 28, alpha + 28, inv_alpha + 28),
        dst);
}

/** The input of a product: float32 rows, or, for int8, each block's 32 values as int16 and a scale. */
struct Input {
    std::vector<int16_t> q;
    std::unique_ptr<uint8_t[]> u;  // lane layout: each block's 32 values in [-63, 63] plus 64 (uninitialized alloc)
    std::unique_ptr<float[]> scales;
    const float * x = nullptr;
    int64_t in, nb, t;

    Input(const Packed & w, const float * x_in, int64_t t_in, const Snake * pre, float * work)
        : x(x_in), in(w.in), nb(blocks(w.in)), t(t_in) {
        if (w.format != Format::Int8) {
            if (pre) {
                snake(x_in, work, t, in, pre->alpha, pre->inv_alpha);
                x = work;
            }
            return;
        }
        const bool lane = w.src == DType::BF16;
        if (lane) u.reset(new uint8_t[(size_t) (t * nb * kBlock)]);
        else q.resize((size_t) (t * nb * kBlock));
        scales.reset(new float[(size_t) (t * nb)]);
        const int64_t chunk = t >= 1024 ? 64 : 16;
        parallel_for((t + chunk - 1) / chunk, [&](int64_t c) {
            std::vector<float> row((pre && (!lane || (in % kBlock != 0))) ? (size_t) in : 0);
            int8_t b8[kBlock];
            const int64_t r_end = std::min(t, (c + 1) * chunk);
            for (int64_t r = c * chunk; r < r_end; r++) {
                const float * xr = x_in + r * in;
                if (lane) {
                    const int64_t full = in / kBlock;
                    float * sc = &scales[(size_t) (r * nb)];
                    uint8_t * dst_row = &u[(size_t) (r * nb * kBlock)];
                    if (pre) {
                        for (int64_t j = 0; j < full; j++) {
                            const int64_t off = j * kBlock;
                            sc[j] = snake_quantize_lane_block32(xr + off, pre->alpha + off, pre->inv_alpha + off, dst_row + off);
                        }
                        if (full < nb) {
                            const int64_t off = full * kBlock;
                            const int64_t n = in - off;
                            snake_row(xr + off, row.data(), n, pre->alpha + off, pre->inv_alpha + off);
                            float amax = 0;
                            for (int64_t i = 0; i < n; i++) amax = std::max(amax, std::fabs(row[(size_t) i]));
                            const float d = amax / 63.0f, id = d > 0 ? 1.0f / d : 0.0f;
                            sc[full] = d;
                            uint8_t * dst = dst_row + off;
                            for (int64_t i = 0; i < kBlock; i++) dst[i] = (uint8_t) (64 + (i < n ? (int) std::nearbyint(row[(size_t) i] * id) : 0));
                        }
                    } else {
                        for (int64_t j = 0; j < full; j++) {
                            sc[j] = quantize_lane_block32(xr + j * kBlock, dst_row + j * kBlock);
                        }
                        if (full < nb) {
                            const int64_t n = in - full * kBlock;
                            const float * xb = xr + full * kBlock;
                            float amax = 0;
                            for (int64_t i = 0; i < n; i++) amax = std::max(amax, std::fabs(xb[i]));
                            const float d = amax / 63.0f, id = d > 0 ? 1.0f / d : 0.0f;
                            sc[full] = d;
                            uint8_t * dst = dst_row + full * kBlock;
                            for (int64_t i = 0; i < kBlock; i++) dst[i] = (uint8_t) (64 + (i < n ? (int) std::nearbyint(xb[i] * id) : 0));
                        }
                    }
                    continue;
                }
                if (pre) {
                    snake_row(xr, row.data(), in, pre->alpha, pre->inv_alpha);
                    xr = row.data();
                }
                for (int64_t j = 0; j < nb; j++) {
                    scales[(size_t) (r * nb + j)] = quantize_block(xr + j * kBlock, std::min(kBlock, in - j * kBlock), b8);
                    int16_t * dst = &q[(size_t) ((r * nb + j) * kBlock)];
                    for (int64_t i = 0; i < kBlock; i++) dst[i] = b8[i];
                }
            }
        });
    }
};

/** One input of a product: output row r reads input row r + offset when lo <= r < hi, and nothing otherwise. */
struct Term {
    int64_t offset, lo, hi, tap;
};

/** y[r * y_stride + o] = bias[o] + sum over terms of input row r + offset times the tap's weight, for r < rows. */
struct Product {
    float * y;
    int64_t y_stride, rows;
    Term terms[8];
    int n_terms;
};

constexpr int kR = 4;  // output rows of a tile
constexpr int kC = 4;  // output channels of a tile

// Weight row (tap, o): its int8 values (34-byte blocks in place, or 32-byte copied blocks) and float scales.
struct WRow {
    const int8_t * q;
    int64_t stride;
    const float * s;
};

inline WRow wrow(const Packed & w, int64_t tap, int64_t o, int64_t nb) {
    const int64_t r = tap * w.out + o;
    if (w.src == DType::Q8_0) return {static_cast<const int8_t *>(w.values) + r * nb * kQ8Bytes + 2, kQ8Bytes, &w.scales[(size_t) (r * nb)]};
    return {static_cast<const int8_t *>(w.values) + r * nb * kBlock, kBlock, &w.scales[(size_t) (r * nb)]};
}

void tile_int8(const Product & p, const Packed & w, const Input & in, int64_t r0, int64_t nr, int64_t o0, int64_t nc, const float * bias) {
    const int64_t nb = in.nb;
    float out[kR][kC];
    for (int rr = 0; rr < kR; rr++)
        for (int cc = 0; cc < kC; cc++) out[rr][cc] = 0;
    for (int j = 0; j < p.n_terms; j++) {
        const Term & term = p.terms[j];
        const int16_t * xq[kR];
        const float * xs[kR];
        bool any = false;
        for (int rr = 0; rr < kR; rr++) {
            const int64_t r = r0 + rr;
            const bool ok = rr < nr && r >= term.lo && r < term.hi;
            xq[rr] = ok ? &in.q[(size_t) ((r + term.offset) * nb * kBlock)] : nullptr;
            xs[rr] = ok ? &in.scales[(size_t) ((r + term.offset) * nb)] : nullptr;
            any |= ok;
        }
        if (!any) continue;
        WRow wr[kC];
        for (int cc = 0; cc < kC; cc++) wr[cc] = wrow(w, term.tap, std::min(o0 + cc, w.out - 1), nb);
        v128_t acc[kR][kC];
        for (int rr = 0; rr < kR; rr++)
            for (int cc = 0; cc < kC; cc++) acc[rr][cc] = wasm_f32x4_splat(0);
        for (int64_t b = 0; b < nb; b++) {
            v128_t x[kR][4];
            for (int rr = 0; rr < kR; rr++) {
                if (!xq[rr]) continue;
                const int16_t * xb = xq[rr] + b * kBlock;
                for (int g = 0; g < 4; g++) x[rr][g] = wasm_v128_load(xb + g * 8);
            }
            for (int cc = 0; cc < kC; cc++) {
                const int8_t * wb = wr[cc].q + b * wr[cc].stride;
                const v128_t w0 = wasm_i16x8_load8x8(wb), w1 = wasm_i16x8_load8x8(wb + 8);
                const v128_t w2 = wasm_i16x8_load8x8(wb + 16), w3 = wasm_i16x8_load8x8(wb + 24);
                const float ws = wr[cc].s[b];
                for (int rr = 0; rr < kR; rr++) {
                    if (!xq[rr]) continue;
                    const v128_t d = wasm_i32x4_add(wasm_i32x4_add(wasm_i32x4_dot_i16x8(x[rr][0], w0), wasm_i32x4_dot_i16x8(x[rr][1], w1)),
                                                    wasm_i32x4_add(wasm_i32x4_dot_i16x8(x[rr][2], w2), wasm_i32x4_dot_i16x8(x[rr][3], w3)));
                    acc[rr][cc] = wasm_f32x4_add(acc[rr][cc], wasm_f32x4_mul(wasm_f32x4_convert_i32x4(d), wasm_f32x4_splat(ws * xs[rr][b])));
                }
            }
        }
        for (int rr = 0; rr < kR; rr++)
            for (int cc = 0; cc < kC; cc++) out[rr][cc] += hsum(acc[rr][cc]);
    }
    for (int rr = 0; rr < nr; rr++)
        for (int cc = 0; cc < nc; cc++) p.y[(r0 + rr) * p.y_stride + o0 + cc] = bias[o0 + cc] + out[rr][cc];
}

// int8 in the lane layout: 2 groups (8 channels o0..o0+7) by 6 rows r0..r0+5.
void tile_lane2(const Product & p, const Packed & w, const Input & in, int64_t r0, int64_t nr, int64_t o0, int64_t nc, const float * bias) {
    const int64_t nb = in.nb, groups = (w.out + kLane - 1) / kLane, g0 = o0 / kLane, g1 = g0 + 1;
    const int64_t row_u = nb * kBlock;
    v128_t out0[6], out1[6];
    for (int rr = 0; rr < 6; rr++) {
        out0[rr] = wasm_f32x4_splat(0);
        out1[rr] = wasm_f32x4_splat(0);
    }
    for (int j = 0; j < p.n_terms; j++) {
        const Term & term = p.terms[j];
        const size_t base0 = (size_t) ((term.tap * groups + g0) * nb);
        const size_t base1 = (size_t) ((term.tap * groups + g1) * nb);
        const int8_t * wq0 = reinterpret_cast<const int8_t *>(w.values) + base0 * kBlock * kLane;
        const int8_t * wq1 = reinterpret_cast<const int8_t *>(w.values) + base1 * kBlock * kLane;
        const float * ws0 = &w.scales[base0 * kLane];
        const float * ws1 = &w.scales[base1 * kLane];
        const int32_t * wsum0 = &w.sums[base0 * kLane];
        const int32_t * wsum1 = &w.sums[base1 * kLane];

        if (nr == 6 && r0 >= term.lo && r0 + 6 <= term.hi) {
            const uint8_t * x0 = &in.u[(size_t) ((r0 + term.offset) * row_u)];
            const uint8_t * x1 = x0 + row_u, * x2 = x1 + row_u, * x3 = x2 + row_u, * x4 = x3 + row_u, * x5 = x4 + row_u;
            const float * s0 = &in.scales[(size_t) ((r0 + term.offset) * nb)];
            const float * s1 = s0 + nb, * s2 = s1 + nb, * s3 = s2 + nb, * s4 = s3 + nb, * s5 = s4 + nb;
            for (int64_t b = 0; b < nb; b++) {
                const int8_t * wb0 = wq0 + b * kBlock * kLane;
                const int8_t * wb1 = wq1 + b * kBlock * kLane;
                const uint8_t * xb0 = x0 + b * kBlock, * xb1 = x1 + b * kBlock, * xb2 = x2 + b * kBlock;
                const uint8_t * xb3 = x3 + b * kBlock, * xb4 = x4 + b * kBlock, * xb5 = x5 + b * kBlock;
                v128_t d00 = wasm_v128_load(wsum0 + b * kLane);
                v128_t d01 = d00, d02 = d00, d03 = d00, d04 = d00, d05 = d00;
                v128_t d10 = wasm_v128_load(wsum1 + b * kLane);
                v128_t d11 = d10, d12 = d10, d13 = d10, d14 = d10, d15 = d10;
                for (int k = 0; k < 8; k++) {
                    const v128_t w0 = wasm_v128_load(wb0 + k * 16);
                    const v128_t w1 = wasm_v128_load(wb1 + k * 16);
                    v128_t xv = wasm_v128_load32_splat(xb0 + k * 4);
                    d00 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(w0, xv, d00);
                    d10 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(w1, xv, d10);
                    xv = wasm_v128_load32_splat(xb1 + k * 4);
                    d01 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(w0, xv, d01);
                    d11 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(w1, xv, d11);
                    xv = wasm_v128_load32_splat(xb2 + k * 4);
                    d02 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(w0, xv, d02);
                    d12 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(w1, xv, d12);
                    xv = wasm_v128_load32_splat(xb3 + k * 4);
                    d03 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(w0, xv, d03);
                    d13 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(w1, xv, d13);
                    xv = wasm_v128_load32_splat(xb4 + k * 4);
                    d04 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(w0, xv, d04);
                    d14 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(w1, xv, d14);
                    xv = wasm_v128_load32_splat(xb5 + k * 4);
                    d05 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(w0, xv, d05);
                    d15 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(w1, xv, d15);
                }
                const v128_t sw0 = wasm_v128_load(ws0 + b * kLane);
                const v128_t sw1 = wasm_v128_load(ws1 + b * kLane);
                const v128_t xs0 = wasm_f32x4_splat(s0[b]), xs1 = wasm_f32x4_splat(s1[b]);
                const v128_t xs2 = wasm_f32x4_splat(s2[b]), xs3 = wasm_f32x4_splat(s3[b]);
                const v128_t xs4 = wasm_f32x4_splat(s4[b]), xs5 = wasm_f32x4_splat(s5[b]);
                out0[0] = wasm_f32x4_relaxed_madd(wasm_f32x4_convert_i32x4(d00), wasm_f32x4_mul(sw0, xs0), out0[0]);
                out0[1] = wasm_f32x4_relaxed_madd(wasm_f32x4_convert_i32x4(d01), wasm_f32x4_mul(sw0, xs1), out0[1]);
                out0[2] = wasm_f32x4_relaxed_madd(wasm_f32x4_convert_i32x4(d02), wasm_f32x4_mul(sw0, xs2), out0[2]);
                out0[3] = wasm_f32x4_relaxed_madd(wasm_f32x4_convert_i32x4(d03), wasm_f32x4_mul(sw0, xs3), out0[3]);
                out0[4] = wasm_f32x4_relaxed_madd(wasm_f32x4_convert_i32x4(d04), wasm_f32x4_mul(sw0, xs4), out0[4]);
                out0[5] = wasm_f32x4_relaxed_madd(wasm_f32x4_convert_i32x4(d05), wasm_f32x4_mul(sw0, xs5), out0[5]);
                out1[0] = wasm_f32x4_relaxed_madd(wasm_f32x4_convert_i32x4(d10), wasm_f32x4_mul(sw1, xs0), out1[0]);
                out1[1] = wasm_f32x4_relaxed_madd(wasm_f32x4_convert_i32x4(d11), wasm_f32x4_mul(sw1, xs1), out1[1]);
                out1[2] = wasm_f32x4_relaxed_madd(wasm_f32x4_convert_i32x4(d12), wasm_f32x4_mul(sw1, xs2), out1[2]);
                out1[3] = wasm_f32x4_relaxed_madd(wasm_f32x4_convert_i32x4(d13), wasm_f32x4_mul(sw1, xs3), out1[3]);
                out1[4] = wasm_f32x4_relaxed_madd(wasm_f32x4_convert_i32x4(d14), wasm_f32x4_mul(sw1, xs4), out1[4]);
                out1[5] = wasm_f32x4_relaxed_madd(wasm_f32x4_convert_i32x4(d15), wasm_f32x4_mul(sw1, xs5), out1[5]);
            }
            continue;
        }

        const uint8_t * xq[6];
        const float * xs[6];
        bool any = false;
        for (int rr = 0; rr < 6; rr++) {
            const int64_t r = r0 + rr;
            const bool ok = rr < nr && r >= term.lo && r < term.hi;
            xq[rr] = ok ? &in.u[(size_t) ((r + term.offset) * row_u)] : nullptr;
            xs[rr] = ok ? &in.scales[(size_t) ((r + term.offset) * nb)] : nullptr;
            any |= ok;
        }
        if (!any) continue;
        for (int64_t b = 0; b < nb; b++) {
            const int8_t * wb0 = wq0 + b * kBlock * kLane;
            const int8_t * wb1 = wq1 + b * kBlock * kLane;
            const v128_t sw0 = wasm_v128_load(ws0 + b * kLane), c0 = wasm_v128_load(wsum0 + b * kLane);
            const v128_t sw1 = wasm_v128_load(ws1 + b * kLane), c1 = wasm_v128_load(wsum1 + b * kLane);
            for (int rr = 0; rr < 6; rr++) {
                if (!xq[rr]) continue;
                const uint8_t * xb = xq[rr] + b * kBlock;
                v128_t d0 = c0, d1 = c1;
                for (int k = 0; k < 8; k++) {
                    const v128_t xv = wasm_v128_load32_splat(xb + k * 4);
                    d0 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(wasm_v128_load(wb0 + k * 16), xv, d0);
                    d1 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(wasm_v128_load(wb1 + k * 16), xv, d1);
                }
                const v128_t xsr = wasm_f32x4_splat(xs[rr][b]);
                out0[rr] = wasm_f32x4_relaxed_madd(wasm_f32x4_convert_i32x4(d0), wasm_f32x4_mul(sw0, xsr), out0[rr]);
                out1[rr] = wasm_f32x4_relaxed_madd(wasm_f32x4_convert_i32x4(d1), wasm_f32x4_mul(sw1, xsr), out1[rr]);
            }
        }
    }
    if (nc == 8) {
        const v128_t b0 = wasm_v128_load(bias + o0);
        const v128_t b1 = wasm_v128_load(bias + o0 + 4);
        for (int rr = 0; rr < nr; rr++) {
            float * dst = p.y + (r0 + rr) * p.y_stride + o0;
            wasm_v128_store(dst, wasm_f32x4_add(b0, out0[rr]));
            wasm_v128_store(dst + 4, wasm_f32x4_add(b1, out1[rr]));
        }
    } else {
        for (int rr = 0; rr < nr; rr++) {
            float o[8];
            wasm_v128_store(o, out0[rr]);
            wasm_v128_store(o + 4, out1[rr]);
            for (int cc = 0; cc < nc; cc++) p.y[(r0 + rr) * p.y_stride + o0 + cc] = bias[o0 + cc] + o[cc];
        }
    }
}

// int8 in the lane layout: rows r0.. by the four channels o0..o0+3 (o0 a multiple of 4), one f32x4 per row.
template <int R>
void tile_lane(const Product & p, const Packed & w, const Input & in, int64_t r0, int64_t nr, int64_t o0, int64_t nc, const float * bias) {
    const int64_t nb = in.nb, groups = (w.out + kLane - 1) / kLane, g = o0 / kLane;
    v128_t out[R];
    for (int rr = 0; rr < R; rr++) out[rr] = wasm_f32x4_splat(0);
    for (int j = 0; j < p.n_terms; j++) {
        const Term & term = p.terms[j];
        const uint8_t * xq[R];
        const float * xs[R];
        bool any = false;
        for (int rr = 0; rr < R; rr++) {
            const int64_t r = r0 + rr;
            const bool ok = rr < nr && r >= term.lo && r < term.hi;
            xq[rr] = ok ? &in.u[(size_t) ((r + term.offset) * nb * kBlock)] : nullptr;
            xs[rr] = ok ? &in.scales[(size_t) ((r + term.offset) * nb)] : nullptr;
            any |= ok;
        }
        if (!any) continue;
        const size_t base = (size_t) ((term.tap * groups + g) * nb);
        const int8_t * wq = reinterpret_cast<const int8_t *>(w.values) + base * kBlock * kLane;
        const float * ws = &w.scales[base * kLane];
        const int32_t * wsum = &w.sums[base * kLane];
        for (int64_t b = 0; b < nb; b++) {
            const int8_t * wb = wq + b * kBlock * kLane;
            const v128_t s = wasm_v128_load(ws + b * kLane), c = wasm_v128_load(wsum + b * kLane);
            for (int rr = 0; rr < R; rr++) {
                if (!xq[rr]) continue;
                const uint8_t * xb = xq[rr] + b * kBlock;
                v128_t d = c;
                for (int k = 0; k < 8; k++) d = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(wasm_v128_load(wb + k * 16), wasm_v128_load32_splat(xb + k * 4), d);
                out[rr] = wasm_f32x4_relaxed_madd(wasm_f32x4_convert_i32x4(d), wasm_f32x4_mul(s, wasm_f32x4_splat(xs[rr][b])), out[rr]);
            }
        }
    }
    for (int rr = 0; rr < nr; rr++) {
        float o[4];
        wasm_v128_store(o, out[rr]);
        for (int cc = 0; cc < nc; cc++) p.y[(r0 + rr) * p.y_stride + o0 + cc] = bias[o0 + cc] + o[cc];
    }
}
constexpr int kRL = 6;  // rows of a lane tile

// Four weights of row (tap, o) from i on, as floats; i a multiple of 4.
struct FRow {
    const Packed * w;
    const void * base;
    const float * s;
};

inline FRow frow(const Packed & w, int64_t tap, int64_t o) {
    const int64_t r = tap * w.out + o, nb = blocks(w.in);
    if (w.src == DType::Q8_0) return {&w, static_cast<const uint8_t *>(w.values) + r * nb * kQ8Bytes, &w.scales[(size_t) (r * nb)]};
    if (w.src == DType::F16) return {&w, static_cast<const uint16_t *>(w.values) + r * w.in, nullptr};
    return {&w, static_cast<const float *>(w.values) + r * w.in, nullptr};
}

inline v128_t fload(const FRow & f, int64_t i) {
    if (f.w->src == DType::Q8_0) {
        const int8_t * q = reinterpret_cast<const int8_t *>(static_cast<const uint8_t *>(f.base) + (i / kBlock) * kQ8Bytes + 2) + i % kBlock;
        const v128_t v = wasm_i32x4_extend_low_i16x8(wasm_i16x8_extend_low_i8x16(wasm_v128_load32_zero(q)));
        return wasm_f32x4_mul(wasm_f32x4_convert_i32x4(v), wasm_f32x4_splat(f.s[i / kBlock]));
    }
    if (f.w->src == DType::F16) return half4(static_cast<const uint16_t *>(f.base) + i);
    return wasm_v128_load(static_cast<const float *>(f.base) + i);
}

inline float fscalar(const FRow & f, int64_t i) {
    if (f.w->src == DType::Q8_0) {
        const uint8_t * b = static_cast<const uint8_t *>(f.base) + (i / kBlock) * kQ8Bytes;
        return f.s[i / kBlock] * (float) reinterpret_cast<const int8_t *>(b + 2)[i % kBlock];
    }
    if (f.w->src == DType::F16) return f16_to_f32(static_cast<const uint16_t *>(f.base)[i]);
    return static_cast<const float *>(f.base)[i];
}

void tile_f32(const Product & p, const Packed & w, const Input & in, int64_t r0, int64_t nr, int64_t o0, int64_t nc, const float * bias) {
    const int64_t n = w.in, n4 = n / 4 * 4;
    float out[kR][kC];
    for (int rr = 0; rr < kR; rr++)
        for (int cc = 0; cc < kC; cc++) out[rr][cc] = 0;
    for (int j = 0; j < p.n_terms; j++) {
        const Term & term = p.terms[j];
        const float * xr[kR];
        bool any = false;
        for (int rr = 0; rr < kR; rr++) {
            const int64_t r = r0 + rr;
            const bool ok = rr < nr && r >= term.lo && r < term.hi;
            xr[rr] = ok ? in.x + (r + term.offset) * n : nullptr;
            any |= ok;
        }
        if (!any) continue;
        FRow fr[kC];
        for (int cc = 0; cc < kC; cc++) fr[cc] = frow(w, term.tap, std::min(o0 + cc, w.out - 1));
        v128_t acc[kR][kC];
        for (int rr = 0; rr < kR; rr++)
            for (int cc = 0; cc < kC; cc++) acc[rr][cc] = wasm_f32x4_splat(0);
        for (int64_t i = 0; i < n4; i += 4) {
            v128_t x[kR];
            for (int rr = 0; rr < kR; rr++) x[rr] = xr[rr] ? wasm_v128_load(xr[rr] + i) : wasm_f32x4_splat(0);
            for (int cc = 0; cc < kC; cc++) {
                const v128_t wv = fload(fr[cc], i);
                for (int rr = 0; rr < kR; rr++) acc[rr][cc] = wasm_f32x4_add(acc[rr][cc], wasm_f32x4_mul(x[rr], wv));
            }
        }
        for (int rr = 0; rr < kR; rr++) {
            if (!xr[rr]) continue;
            for (int cc = 0; cc < kC; cc++) {
                float s = hsum(acc[rr][cc]);
                for (int64_t i = n4; i < n; i++) s += xr[rr][i] * fscalar(fr[cc], i);
                out[rr][cc] += s;
            }
        }
    }
    for (int rr = 0; rr < nr; rr++)
        for (int cc = 0; cc < nc; cc++) p.y[(r0 + rr) * p.y_stride + o0 + cc] = bias[o0 + cc] + out[rr][cc];
}

void run(const std::vector<Product> & ps, const Packed & w, const Input & in, const float * bias) {
    static const std::vector<float> zero_bias(65536, 0.0f);
    if (!bias) {
        if (w.out > (int64_t) zero_bias.size()) throw std::logic_error("a product without bias wider than 65536");
        bias = zero_bias.data();
    }
    // Adapt job rows for long-sequence codec layers so weights stay hot in L1/L2 cache.
    constexpr int64_t kJobCols = 64;
    const int64_t col_tiles = (w.out + kJobCols - 1) / kJobCols;
    int64_t total_rows = 0;
    for (const Product & p : ps) total_rows += p.rows;
    const int64_t target_jobs = std::max<int64_t>(1, (int64_t) threads() * 8);
    int64_t job_rows = 24;
    if (total_rows * col_tiles > target_jobs * 24) {
        job_rows = std::min<int64_t>(240, std::max<int64_t>(24, ((total_rows * col_tiles / target_jobs) + 23) / 24 * 24));
    }
    struct Job {
        const Product * p;
        int64_t r0, r1, o0, o1;
    };
    std::vector<Job> jobs;
    for (const Product & p : ps)
        for (int64_t r = 0; r < p.rows; r += job_rows)
            for (int64_t o = 0; o < w.out; o += kJobCols) jobs.push_back({&p, r, std::min(p.rows, r + job_rows), o, std::min(w.out, o + kJobCols)});
    const bool int8 = w.format == Format::Int8;
    if (int8 && w.src == DType::BF16) {
        parallel_for((int64_t) jobs.size(), [&](int64_t j) {
            const Job & job = jobs[(size_t) j];
            int64_t o = job.o0;
            for (; o + 2 * kLane <= job.o1; o += 2 * kLane) {
                for (int64_t r = job.r0; r < job.r1; r += kRL) {
                    tile_lane2(*job.p, w, in, r, std::min<int64_t>(kRL, job.r1 - r), o, 2 * kLane, bias);
                }
            }
            if (o < job.o1) {
                const int64_t rem = job.o1 - o;
                if (rem > kLane) {
                    for (int64_t r = job.r0; r < job.r1; r += kRL) {
                        tile_lane2(*job.p, w, in, r, std::min<int64_t>(kRL, job.r1 - r), o, rem, bias);
                    }
                } else {
                    for (int64_t r = job.r0; r < job.r1; r += kRL) {
                        tile_lane<kRL>(*job.p, w, in, r, std::min<int64_t>(kRL, job.r1 - r), o, rem, bias);
                    }
                }
            }
        });
        return;
    }
    parallel_for((int64_t) jobs.size(), [&](int64_t j) {
        const Job & job = jobs[(size_t) j];
        for (int64_t o = job.o0; o < job.o1; o += kC) {
            for (int64_t r = job.r0; r < job.r1; r += kR) {
                const int64_t nr = std::min<int64_t>(kR, job.r1 - r), nc = std::min<int64_t>(kC, job.o1 - o);
                if (int8) tile_int8(*job.p, w, in, r, nr, o, nc, bias);
                else tile_f32(*job.p, w, in, r, nr, o, nc, bias);
            }
        }
    });
}

void convolve(const float * x, int64_t t, const Packed & w, const float * bias, int64_t dilation, float * y, const Snake * pre, float * work) {
    if (w.k > 8) throw std::logic_error("convolutions wider than 8 taps are not written");
    const Input in(w, x, t, pre, work);
    Product p{y, w.out, t, {}, (int) w.k};
    const int64_t pad = (w.k - 1) * dilation / 2;
    for (int64_t tap = 0; tap < w.k; tap++) {
        const int64_t offset = tap * dilation - pad;
        p.terms[tap] = {offset, std::max<int64_t>(0, -offset), std::min<int64_t>(t, t - offset), tap};
    }
    run({p}, w, in, bias);
}

void convolve_transposed(const float * x, int64_t t, const Packed & w, const float * bias, int64_t stride, float * y, const Snake * pre, float * work) {
    // As the AVX-512 kernels: output sample f * s + j of phase j takes tap j + s/2 of frame f and tap j + s/2 + s of
    // frame f - 1 (first half of the phases) or tap j - s/2 of frame f + 1 (second half).
    const Input in(w, x, t, pre, work);
    const int64_t half = stride / 2;
    std::vector<Product> ps;
    for (int64_t j = 0; j < stride; j++) {
        Product p{y + j * w.out, stride * w.out, t, {}, 2};
        p.terms[0] = {0, 0, t, j + half};
        p.terms[1] = j < half ? Term{-1, 1, t, j + half + stride} : Term{1, 0, t - 1, j - half};
        ps.push_back(p);
    }
    run(ps, w, in, bias);
}

void conv1d(const float * x, int64_t t, const Packed & w, const float * bias, int64_t dilation, float * y) {
    convolve(x, t, w, bias, dilation, y, nullptr, nullptr);
}
void conv_transpose(const float * x, int64_t t, const Packed & w, const float * bias, int64_t stride, float * y) {
    convolve_transposed(x, t, w, bias, stride, y, nullptr, nullptr);
}
void snake_conv1d(const float * x, int64_t t, const Snake & s, float * work, const Packed & w, const float * bias, int64_t dilation, float * y) {
    convolve(x, t, w, bias, dilation, y, &s, work);
}
void snake_conv_transpose(const float * x, int64_t t, const Snake & s, float * work, const Packed & w, const float * bias, int64_t stride, float * y) {
    convolve_transposed(x, t, w, bias, stride, y, &s, work);
}

// ─── attention ──────────────────────────────────────────────────────────────

inline float dot4(const float * a, const float * b, int64_t n) {
    v128_t s = wasm_f32x4_splat(0);
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) s = wasm_f32x4_add(s, wasm_f32x4_mul(wasm_v128_load(a + i), wasm_v128_load(b + i)));
    float r = hsum(s);
    for (; i < n; i++) r += a[i] * b[i];
    return r;
}

void attention(const float * q, int64_t n_q, const KvSegment * segs, int n_segs, int64_t heads, int64_t head_dim, float scale, float * y) {
    const int64_t width = heads * head_dim;
    int64_t n_kv = 0;
    for (int s = 0; s < n_segs; s++) n_kv += segs[s].len;
    constexpr int64_t kRowsPerJob = 8;
    const int64_t chunks = (n_q + kRowsPerJob - 1) / kRowsPerJob;
    parallel_for(heads * chunks, [&](int64_t job) {
        const int64_t h = job / chunks, c = job % chunks;
        std::vector<float> w((size_t) n_kv);
        for (int64_t r = c * kRowsPerJob; r < std::min(n_q, (c + 1) * kRowsPerJob); r++) {
            const float * qr = q + r * width + h * head_dim;
            float most = -INFINITY;
            int64_t pos = 0;
            // A segment's scale multiplies its keys and values (the speaker's, as the official code scales them).
            for (int s = 0; s < n_segs; s++) {
                const KvSegment & seg = segs[s];
                const float ks = seg.scale * scale;
                for (int64_t j = 0; j < seg.len; j++, pos++) {
                    w[(size_t) pos] = dot4(qr, seg.k + j * width + h * head_dim, head_dim) * ks;
                    most = std::max(most, w[(size_t) pos]);
                }
            }
            double sum = 0;
            for (int64_t j = 0; j < n_kv; j++) sum += (w[(size_t) j] = std::exp(w[(size_t) j] - most));
            const float inv = (float) (1.0 / sum);
            float * yr = y + r * width + h * head_dim;
            const int64_t d4 = head_dim / 4 * 4;
            for (int64_t e = 0; e < head_dim; e++) yr[e] = 0;
            pos = 0;
            for (int s = 0; s < n_segs; s++) {
                const KvSegment & seg = segs[s];
                for (int64_t j = 0; j < seg.len; j++, pos++) {
                    const float * vj = seg.v + j * width + h * head_dim;
                    const float wj = w[(size_t) pos] * inv * seg.scale;
                    const v128_t ws = wasm_f32x4_splat(wj);
                    int64_t e = 0;
                    for (; e < d4; e += 4) wasm_v128_store(yr + e, wasm_f32x4_add(wasm_v128_load(yr + e), wasm_f32x4_mul(ws, wasm_v128_load(vj + e))));
                    for (; e < head_dim; e++) yr[e] += wj * vj[e];
                }
            }
        }
    });
}

void swiglu(float * a, const float * b, int64_t n) {
    parallel_for((n + 4095) / 4096, [&](int64_t c) {
        for (int64_t i = c * 4096; i < std::min(n, (c + 1) * 4096); i++) a[i] = a[i] / (1.0f + std::exp(-a[i])) * b[i];
    });
}

void sigmoid_gate(float * y, const float * g, int64_t n) {
    parallel_for((n + 4095) / 4096, [&](int64_t c) {
        for (int64_t i = c * 4096; i < std::min(n, (c + 1) * 4096); i++) y[i] *= 1.0f / (1.0f + std::exp(-g[i]));
    });
}

// ─── composite operations of 0.2.0's kernel table, on the products above ─────

// spectral::Fft's operations on one value.
struct Scalar {
    using V = float;
    static float add(float a, float b) { return a + b; }
    static float sub(float a, float b) { return a - b; }
    static float mul(float a, float b) { return a * b; }
    static float fmadd(float a, float b, float c) { return std::fma(a, b, c); }
    static float fmsub(float a, float b, float c) { return std::fma(a, b, -c); }
    static float neg(float a) { return -a; }
    static float set(float v) { return v; }
};

// conv1d of width 7 through the DFT (kernels/spectral.h): each block's spectrum, one product a bin over all the blocks
// of a dilation's phase at once, here a linear layer on the WASM products, and back.
void conv1d_spectral(const float * x, int64_t t, const Packed * bins, const float * bias, int64_t dilation, float * y) {
    using namespace spectral;
    using Fft = spectral::Fft<Scalar>;
    const int64_t c = bins[0].in, d = dilation;
    if (bins[1].in != 2 * c || bins[1].out != c) throw std::logic_error("a spectral convolution's bins do not fit its channels");
    const Blocks blocks{t, d};
    for (int64_t p = 0; p < d; p++) {
        const int64_t frames = blocks.frames(p);
        if (frames <= 0) continue;
        const int64_t nblk = (frames + kStep - 1) / kStep;
        // Bin b's rows: a real bin's [Ur] for each block; a complex bin's [Ur, -Ui] and [Ui, Ur] for each block.
        std::vector<std::vector<float>> in(kBins), out(kBins);
        for (int b = 0; b < kBins; b++) {
            in[(size_t) b].assign((size_t) (is_real(b) ? nblk * c : 2 * nblk * 2 * c), 0.0f);
            out[(size_t) b].resize((size_t) ((is_real(b) ? 1 : 2) * nblk * c));
        }
        parallel_for(nblk, [&](int64_t blk) {
            const int64_t s0 = blk * kStep;
            for (int64_t ch = 0; ch < c; ch++) {
                float u[kSize], ur[kBins], ui[kBins];
                for (int n = 0; n < kSize; n++) {
                    const int64_t s = s0 - kReach + n;
                    u[n] = s >= 0 && s < frames ? x[(s * d + p) * c + ch] : 0.0f;
                }
                Fft::forward(u, ur, ui);
                for (int b = 0; b < kBins; b++) {
                    float * rows = in[(size_t) b].data();
                    if (is_real(b)) {
                        rows[blk * c + ch] = ur[b];
                    } else {
                        float * r0 = rows + (2 * blk) * 2 * c, * r1 = r0 + 2 * c;
                        r0[ch] = ur[b];
                        r0[c + ch] = -ui[b];
                        r1[ch] = ui[b];
                        r1[c + ch] = ur[b];
                    }
                }
            }
        });
        for (int b = 0; b < kBins; b++) {
            conv1d(in[(size_t) b].data(), (is_real(b) ? 1 : 2) * nblk, bins[b], nullptr, 1, out[(size_t) b].data());
        }
        parallel_for(nblk, [&](int64_t blk) {
            const int64_t s0 = blk * kStep, outputs = std::min<int64_t>(kStep, frames - s0);
            for (int64_t ch = 0; ch < c; ch++) {
                float br[kBins], bi[kBins], v[kSize];
                for (int b = 0; b < kBins; b++) {
                    const float * o = out[(size_t) b].data();
                    br[b] = is_real(b) ? o[blk * c + ch] : o[(2 * blk) * c + ch];
                    bi[b] = is_real(b) ? 0.0f : o[(2 * blk + 1) * c + ch];
                }
                Fft::inverse(br, bi, v);
                for (int64_t m = 0; m < outputs; m++) y[((s0 + m) * d + p) * c + ch] = v[m] + bias[ch];
            }
        });
    }
}

void rms_norm_modulate_rows(const float * x, int64_t rows, int64_t dim, float eps, const float * shift, const float * scale, float * y) {
    parallel_for(rows, [&](int64_t r) {
        const float * xr = x + r * dim;
        float * yr = y + r * dim;
        double ss = 0;
        for (int64_t i = 0; i < dim; i++) ss += (double) xr[i] * xr[i];
        const float inv = 1.0f / std::sqrt((float) (ss / (double) dim) + eps);
        for (int64_t i = 0; i < dim; i++) yr[i] = (xr[i] * inv) * (scale[i] + 1.0f) + shift[i];
    });
}

void linear_group(const float * x, int64_t t, const LinearOut * outs, int n, const RmsModulate * mod, float * work) {
    if (n <= 0) return;
    const float * src = x;
    std::vector<float> tmp;
    if (mod) {
        const int64_t in = outs[0].w->in;
        if (!work) {
            tmp.resize((size_t) (t * in));
            work = tmp.data();
        }
        rms_norm_modulate_rows(x, t, in, mod->eps, mod->shift, mod->scale, work);
        src = work;
    }
    for (int i = 0; i < n; i++) conv1d(src, t, *outs[i].w, outs[i].bias, 1, outs[i].y);
}

float * residual_units(float * x, int64_t t, const ResidualUnit * us, int n, float * work) {
    std::vector<float> h, a;
    for (int j = 0; j < n; j++) {
        const ResidualUnit & u = us[j];
        h.resize((size_t) (t * u.conv2->in));
        a.resize((size_t) (t * u.conv2->out));
        if (u.spectrum) {
            snake(x, work, t, u.conv2->in, u.snake1.alpha, u.snake1.inv_alpha);
            conv1d_spectral(work, t, u.spectrum, u.bias1, u.dilation, h.data());
        } else {
            snake_conv1d(x, t, u.snake1, work, *u.conv1, u.bias1, u.dilation, h.data());
        }
        snake_conv1d(h.data(), t, u.snake2, h.data(), *u.conv2, u.bias2, 1, a.data());
        const int64_t total = (int64_t) a.size();
        parallel_for((total + 16383) / 16384, [&](int64_t c) {
            for (int64_t i = c * 16384; i < std::min(total, (c + 1) * 16384); i++) x[i] += a[(size_t) i];
        });
    }
    return x;
}

}  // namespace

const Kernels & wasm_kernels() {
    const char * exact = std::getenv("IRODORI_WASM_EXACT");
    g_exact_int8 = exact && *exact && *exact != '0';
    // The norms and activations the WASM set does not write are plain's; every operation on a packed weight is the
    // WASM set's, whose layout plain's would not read. upsample stays null, so the codec upsamples by
    // snake_conv_transpose.
    static const Kernels k = [] {
        Kernels w = plain_kernels();
        w.name = "wasm-simd128";
        w.pack = pack;
        w.conv1d = conv1d;
        w.conv1d_spectral = conv1d_spectral;
        w.linear_group = linear_group;
        w.conv_transpose = conv_transpose;
        w.snake = snake;
        w.snake_conv1d = snake_conv1d;
        w.snake_conv_transpose = snake_conv_transpose;
        w.upsample = nullptr;
        w.residual_units = residual_units;
        w.attention = attention;
        w.swiglu = swiglu;
        w.sigmoid_gate = sigmoid_gate;
        w.release_scratch = nullptr;
        w.attention_bf16 = nullptr;
        return w;
    }();
    return k;
}

}  // namespace irodori
