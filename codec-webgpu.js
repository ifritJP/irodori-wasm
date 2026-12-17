// Irodori-TTS DACVAE デコーダ（codec）用 WebGPU コンピュート実装（高速版 v4）
// - 4x4 レジスタタイリング（64 時刻 × 64 出力チャネル / WG、16x16 スレッド）
// - 共有メモリを array<vec4<f32>> 化し、内側 K ループの共有メモリ読込命令数を 8 回 → 2 回（1/4）に削減
// - 重みをロード時に [tap, in_ch, out_ch] へ事前転置し、グローバル完全コアレス読込と共有メモリ・バンクコンフリクト 0 を両立
// - shader-f16 対応 GPU では重み・中間バッファを f16（VRAM・帯域半減）、共有メモリと積和演算は f32 で高精度・高 occupancy 維持
(() => {
  if (globalThis.IrodoriWebGpuCodec) return;

  const WG_X = 16;
  const WG_Y = 16;
  const TILE_M = 64; // 16 * 4 時刻
  const TILE_N = 64; // 16 * 4 出力チャネル
  const TILE_K = 16; // 入力チャネル方向タイル
  const UNIFORM_STRIDE = 256; // WebGPU minUniformBufferOffsetAlignment
  const MAX_GROUPS_PER_DIM = 65535;
  const K_RESIDUAL_UNITS = 3;

  // IEEE 754 f16 (uint16) -> f32
  function f16ToF32(h) {
    const s = (h & 0x8000) >> 15;
    const e = (h & 0x7c00) >> 10;
    const f = h & 0x03ff;
    if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
    if (e === 31) return f ? NaN : (s ? -Infinity : Infinity);
    return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
  }

  // IEEE 754 f32 -> f16 (uint16)
  const _f32Buf = new Float32Array(1);
  const _u32Buf = new Uint32Array(_f32Buf.buffer);
  function f32ToF16(val) {
    _f32Buf[0] = val;
    const x = _u32Buf[0];
    const sign = (x >>> 16) & 0x8000;
    const exp = ((x >>> 23) & 0xff) - 127 + 15;
    let mant = x & 0x007fffff;
    if (exp <= 0) {
      if (exp < -10) return sign;
      mant = (mant | 0x00800000) >>> (1 - exp);
      return sign | ((mant + 0x00001000) >>> 13);
    }
    if (exp >= 31) return sign | 0x7bff;
    return sign | (exp << 10) | ((mant + 0x00001000) >>> 13);
  }

  function readTensorF32(heapU8, tInfo) {
    const count = tInfo.ne.reduce((a, b) => a * b, 1);
    const ptr = tInfo.ptr >>> 0;
    if (tInfo.type === "F32") {
      const out = new Float32Array(count);
      const dv = new DataView(heapU8.buffer, heapU8.byteOffset + ptr, count * 4);
      for (let i = 0; i < count; i++) out[i] = dv.getFloat32(i * 4, true);
      return out;
    }
    if (tInfo.type === "F16") {
      const out = new Float32Array(count);
      const dv = new DataView(heapU8.buffer, heapU8.byteOffset + ptr, count * 2);
      for (let i = 0; i < count; i++) out[i] = f16ToF32(dv.getUint16(i * 2, true));
      return out;
    }
    if (tInfo.type === "Q8_0") {
      const out = new Float32Array(count);
      const nb = Math.ceil(count / 32);
      const dv = new DataView(heapU8.buffer, heapU8.byteOffset + ptr, nb * 34);
      let dst = 0;
      for (let b = 0; b < nb; b++) {
        const off = b * 34;
        const d = f16ToF32(dv.getUint16(off, true));
        for (let i = 0; i < 32 && dst < count; i++, dst++) {
          out[dst] = d * dv.getInt8(off + 2 + i);
        }
      }
      return out;
    }
    throw new Error(`未対応のテンソル型: ${tInfo.type}`);
  }

  function packArray(f32Arr, useF16) {
    if (!useF16) return f32Arr;
    const padded = f32Arr.length % 2 === 0 ? f32Arr.length : f32Arr.length + 1;
    const u16 = new Uint16Array(padded);
    for (let i = 0; i < f32Arr.length; i++) u16[i] = f32ToF16(f32Arr[i]);
    return u16;
  }

  // 重み [k, out_ch, in_ch] -> [k, in_ch, out_ch] へ転置しつつ pack（グローバル完全コアレス読込用）
  function transposeAndPackWeight(wF32, inCh, outCh, k, useF16) {
    const total = k * inCh * outCh;
    const dst = useF16 ? new Uint16Array(total % 2 === 0 ? total : total + 1) : new Float32Array(total);
    const plane = inCh * outCh;
    for (let tap = 0; tap < k; tap++) {
      const base = tap * plane;
      for (let o = 0; o < outCh; o++) {
        const srcRow = base + o * inCh;
        for (let i = 0; i < inCh; i++) {
          const val = wF32[srcRow + i];
          const dstIdx = base + i * outCh + o;
          dst[dstIdx] = useF16 ? f32ToF16(val) : val;
        }
      }
    }
    return dst;
  }

  function buildShaders(useF16) {
    const header = useF16 ? "enable f16;\n" : "";
    const T = useF16 ? "f16" : "f32";
    const toF32 = (e) => (useF16 ? `f32(${e})` : e);
    const fromF32 = (e) => (useF16 ? `f16(${e})` : e);

    // 1. Snake: y[t, c] = x[t, c] + sin^2(x[t, c] * alpha[c]) * inv_alpha[c]（演算は f32）
    const snakeWgsl = `${header}
      struct SnakeParams {
        n: u32,
        channels: u32,
        offset: u32,
        _pad: u32,
      };
      @group(0) @binding(0) var<uniform> p: SnakeParams;
      @group(0) @binding(1) var<storage, read> src: array<${T}>;
      @group(0) @binding(2) var<storage, read> alpha: array<f32>;
      @group(0) @binding(3) var<storage, read> inv_alpha: array<f32>;
      @group(0) @binding(4) var<storage, read_write> dst: array<${T}>;

      @compute @workgroup_size(256)
      fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
        let idx = gid.x + p.offset;
        if (idx >= p.n) { return; }
        let c = idx % p.channels;
        let v = ${toF32("src[idx]")};
        let s = sin(v * alpha[c]);
        dst[idx] = ${fromF32("fma(s * s, inv_alpha[c], v)")};
      }
    `;

    // 2. Residual Add: x[idx] += a[idx]
    const addWgsl = `${header}
      struct AddParams {
        n: u32,
        offset: u32,
        _p0: u32,
        _p1: u32,
      };
      @group(0) @binding(0) var<uniform> p: AddParams;
      @group(0) @binding(1) var<storage, read_write> x: array<${T}>;
      @group(0) @binding(2) var<storage, read> a: array<${T}>;

      @compute @workgroup_size(256)
      fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
        let idx = gid.x + p.offset;
        if (idx >= p.n) { return; }
        x[idx] = ${fromF32(`${toF32("x[idx]")} + ${toF32("a[idx]")}`)};
      }
    `;

    // 3. Conv1d（4x4 レジスタタイリング: 64 時刻 × 64 出力チャネル / WG、転置共有メモリ）
    // outAsF32=true のバリアントは conv_out + tanh 用（出力バッファが array<f32>）
    const makeConv1dWgsl = (outAsF32) => `${header}
      struct ConvParams {
        t_len: u32,
        in_ch: u32,
        out_ch: u32,
        k: u32,
        dilation: u32,
        pad: u32,
        t_offset: u32,
        apply_tanh: u32,
      };
      @group(0) @binding(0) var<uniform> p: ConvParams;
      @group(0) @binding(1) var<storage, read> x: array<${T}>;
      @group(0) @binding(2) var<storage, read> w: array<${T}>;
      @group(0) @binding(3) var<storage, read> bias: array<f32>;
      @group(0) @binding(4) var<storage, read_write> y: array<${outAsF32 ? "f32" : T}>;

      // sh_x[k (0..15), t_block (0..15)] (ストライド 17 でバンク衝突緩和): 4 時刻を vec4<f32> 化
      // sh_w[k (0..15), o_block (0..15)]: 4 出力チャネルを vec4<f32> 化（読込・書込ともバンクコンフリクト 0）
      var<workgroup> sh_x: array<vec4<f32>, 272>;
      var<workgroup> sh_w: array<vec4<f32>, 256>;

      @compute @workgroup_size(${WG_X}, ${WG_Y})
      fn main(
        @builtin(workgroup_id) wgid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>
      ) {
        let o_wg = wgid.x * ${TILE_N}u;
        let t_wg = wgid.y * ${TILE_M}u + p.t_offset;
        let o_loc = lid.x * 4u;
        let t_loc = lid.y * 4u;

        var acc0 = vec4<f32>(0.0);
        var acc1 = vec4<f32>(0.0);
        var acc2 = vec4<f32>(0.0);
        var acc3 = vec4<f32>(0.0);

        let pad_i = i32(p.pad);
        let dil_i = i32(p.dilation);
        let t_len_i = i32(p.t_len);
        let t_base = t_wg + t_loc;
        let o_base = o_wg + o_loc;

        for (var tap: u32 = 0u; tap < p.k; tap = tap + 1u) {
          let tap_off = i32(tap) * dil_i - pad_i;
          let w_tap_base = tap * p.in_ch * p.out_ch;

          var i0: u32 = 0u;
          loop {
            if (i0 >= p.in_ch) { break; }

            // 256 スレッドで sh_x (16 x 16 の vec4) を協調ロード（各スレッド 1 個の vec4<f32>）
            let xi = i0 + lid.x;
            var xv_load = vec4<f32>(0.0);
            if (xi < p.in_ch) {
              let st0 = i32(t_base + 0u) + tap_off;
              let st1 = i32(t_base + 1u) + tap_off;
              let st2 = i32(t_base + 2u) + tap_off;
              let st3 = i32(t_base + 3u) + tap_off;
              if (t_base + 3u < p.t_len && st0 >= 0 && st3 < t_len_i) {
                xv_load = vec4<f32>(
                  ${toF32("x[u32(st0) * p.in_ch + xi]")},
                  ${toF32("x[u32(st1) * p.in_ch + xi]")},
                  ${toF32("x[u32(st2) * p.in_ch + xi]")},
                  ${toF32("x[u32(st3) * p.in_ch + xi]")}
                );
              } else {
                var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;
                if (t_base + 0u < p.t_len && st0 >= 0 && st0 < t_len_i) { a0 = ${toF32("x[u32(st0) * p.in_ch + xi]")}; }
                if (t_base + 1u < p.t_len && st1 >= 0 && st1 < t_len_i) { a1 = ${toF32("x[u32(st1) * p.in_ch + xi]")}; }
                if (t_base + 2u < p.t_len && st2 >= 0 && st2 < t_len_i) { a2 = ${toF32("x[u32(st2) * p.in_ch + xi]")}; }
                if (t_base + 3u < p.t_len && st3 >= 0 && st3 < t_len_i) { a3 = ${toF32("x[u32(st3) * p.in_ch + xi]")}; }
                xv_load = vec4<f32>(a0, a1, a2, a3);
              }
            }
            sh_x[lid.x * 17u + lid.y] = xv_load;

            // 256 スレッドで sh_w (16 x 16 の vec4) を協調ロード（事前転置重みで連続 4 要素）
            let wi = i0 + lid.y;
            var wv_load = vec4<f32>(0.0);
            if (wi < p.in_ch) {
              let w_row = w_tap_base + wi * p.out_ch + o_base;
              if (o_base + 3u < p.out_ch) {
                wv_load = vec4<f32>(
                  ${toF32("w[w_row + 0u]")},
                  ${toF32("w[w_row + 1u]")},
                  ${toF32("w[w_row + 2u]")},
                  ${toF32("w[w_row + 3u]")}
                );
              } else {
                var b0: f32 = 0.0; var b1: f32 = 0.0; var b2: f32 = 0.0; var b3: f32 = 0.0;
                if (o_base + 0u < p.out_ch) { b0 = ${toF32("w[w_row + 0u]")}; }
                if (o_base + 1u < p.out_ch) { b1 = ${toF32("w[w_row + 1u]")}; }
                if (o_base + 2u < p.out_ch) { b2 = ${toF32("w[w_row + 2u]")}; }
                if (o_base + 3u < p.out_ch) { b3 = ${toF32("w[w_row + 3u]")}; }
                wv_load = vec4<f32>(b0, b1, b2, b3);
              }
            }
            sh_w[lid.y * 16u + lid.x] = wv_load;

            workgroupBarrier();

            // 共有メモリ読込を 1 ステップ 2 命令（1/4）に削減＋2 ステップアンロール
            for (var kk: u32 = 0u; kk < ${TILE_K}u; kk = kk + 2u) {
              let xv0 = sh_x[kk * 17u + lid.y];
              let wv0 = sh_w[kk * 16u + lid.x];
              let xv1 = sh_x[(kk + 1u) * 17u + lid.y];
              let wv1 = sh_w[(kk + 1u) * 16u + lid.x];
              acc0 = fma(vec4<f32>(xv0.x), wv0, acc0);
              acc1 = fma(vec4<f32>(xv0.y), wv0, acc1);
              acc2 = fma(vec4<f32>(xv0.z), wv0, acc2);
              acc3 = fma(vec4<f32>(xv0.w), wv0, acc3);
              acc0 = fma(vec4<f32>(xv1.x), wv1, acc0);
              acc1 = fma(vec4<f32>(xv1.y), wv1, acc1);
              acc2 = fma(vec4<f32>(xv1.z), wv1, acc2);
              acc3 = fma(vec4<f32>(xv1.w), wv1, acc3);
            }

            workgroupBarrier();
            i0 = i0 + ${TILE_K}u;
          }
        }

        let o0 = o_wg + o_loc;
        let b0 = select(0.0, bias[min(o0 + 0u, p.out_ch - 1u)], o0 + 0u < p.out_ch);
        let b1 = select(0.0, bias[min(o0 + 1u, p.out_ch - 1u)], o0 + 1u < p.out_ch);
        let b2 = select(0.0, bias[min(o0 + 2u, p.out_ch - 1u)], o0 + 2u < p.out_ch);
        let b3 = select(0.0, bias[min(o0 + 3u, p.out_ch - 1u)], o0 + 3u < p.out_ch);
        let bv = vec4<f32>(b0, b1, b2, b3);

        var rows = array<vec4<f32>, 4>(acc0 + bv, acc1 + bv, acc2 + bv, acc3 + bv);
        for (var r: u32 = 0u; r < 4u; r = r + 1u) {
          let cur_t = t_wg + t_loc + r;
          if (cur_t >= p.t_len) { continue; }
          var rv = rows[r];
          if (p.apply_tanh != 0u) { rv = tanh(rv); }
          let base_y = cur_t * p.out_ch + o0;
          if (o0 + 0u < p.out_ch) { y[base_y + 0u] = ${outAsF32 ? "rv.x" : fromF32("rv.x")}; }
          if (o0 + 1u < p.out_ch) { y[base_y + 1u] = ${outAsF32 ? "rv.y" : fromF32("rv.y")}; }
          if (o0 + 2u < p.out_ch) { y[base_y + 2u] = ${outAsF32 ? "rv.z" : fromF32("rv.z")}; }
          if (o0 + 3u < p.out_ch) { y[base_y + 3u] = ${outAsF32 ? "rv.w" : fromF32("rv.w")}; }
        }
      }
    `;

    // 4. ConvTranspose1d（4x4 レジスタタイリング: 64 フレーム × 64 出力チャネル / WG、wgid.z = 位相 j）
    const convTransposeWgsl = `${header}
      struct TrParams {
        t_in: u32,
        in_ch: u32,
        out_ch: u32,
        stride: u32,
        f_offset: u32,
        _p0: u32,
        _p1: u32,
        _p2: u32,
      };
      @group(0) @binding(0) var<uniform> p: TrParams;
      @group(0) @binding(1) var<storage, read> x: array<${T}>;
      @group(0) @binding(2) var<storage, read> w: array<${T}>;
      @group(0) @binding(3) var<storage, read> bias: array<f32>;
      @group(0) @binding(4) var<storage, read_write> y: array<${T}>;

      var<workgroup> sh_x: array<vec4<f32>, 272>;
      var<workgroup> sh_w: array<vec4<f32>, 256>;

      @compute @workgroup_size(${WG_X}, ${WG_Y})
      fn main(
        @builtin(workgroup_id) wgid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>
      ) {
        let o_wg = wgid.x * ${TILE_N}u;
        let f_wg = wgid.y * ${TILE_M}u + p.f_offset;
        let j = wgid.z;
        let o_loc = lid.x * 4u;
        let f_loc = lid.y * 4u;

        let half = p.stride / 2u;
        let tap0 = j + half;
        let tap1 = select(j - half, j + half + p.stride, j < half);
        let f1_delta = select(1, -1, j < half);
        let t_in_i = i32(p.t_in);
        let f_base = f_wg + f_loc;
        let o_base = o_wg + o_loc;

        var acc0 = vec4<f32>(0.0);
        var acc1 = vec4<f32>(0.0);
        var acc2 = vec4<f32>(0.0);
        var acc3 = vec4<f32>(0.0);

        let w_base0 = tap0 * p.in_ch * p.out_ch;
        let w_base1 = tap1 * p.in_ch * p.out_ch;

        for (var term: u32 = 0u; term < 2u; term = term + 1u) {
          let use_t1 = (term == 1u);
          let w_base = select(w_base0, w_base1, use_t1);
          let delta = select(0, f1_delta, use_t1);

          var i0: u32 = 0u;
          loop {
            if (i0 >= p.in_ch) { break; }

            let xi = i0 + lid.x;
            var xv_load = vec4<f32>(0.0);
            if (xi < p.in_ch) {
              let sf0 = i32(f_base + 0u) + delta;
              let sf1 = i32(f_base + 1u) + delta;
              let sf2 = i32(f_base + 2u) + delta;
              let sf3 = i32(f_base + 3u) + delta;
              if (f_base + 3u < p.t_in && sf0 >= 0 && sf3 < t_in_i) {
                xv_load = vec4<f32>(
                  ${toF32("x[u32(sf0) * p.in_ch + xi]")},
                  ${toF32("x[u32(sf1) * p.in_ch + xi]")},
                  ${toF32("x[u32(sf2) * p.in_ch + xi]")},
                  ${toF32("x[u32(sf3) * p.in_ch + xi]")}
                );
              } else {
                var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;
                if (f_base + 0u < p.t_in && sf0 >= 0 && sf0 < t_in_i) { a0 = ${toF32("x[u32(sf0) * p.in_ch + xi]")}; }
                if (f_base + 1u < p.t_in && sf1 >= 0 && sf1 < t_in_i) { a1 = ${toF32("x[u32(sf1) * p.in_ch + xi]")}; }
                if (f_base + 2u < p.t_in && sf2 >= 0 && sf2 < t_in_i) { a2 = ${toF32("x[u32(sf2) * p.in_ch + xi]")}; }
                if (f_base + 3u < p.t_in && sf3 >= 0 && sf3 < t_in_i) { a3 = ${toF32("x[u32(sf3) * p.in_ch + xi]")}; }
                xv_load = vec4<f32>(a0, a1, a2, a3);
              }
            }
            sh_x[lid.x * 17u + lid.y] = xv_load;

            let wi = i0 + lid.y;
            var wv_load = vec4<f32>(0.0);
            if (wi < p.in_ch) {
              let w_row = w_base + wi * p.out_ch + o_base;
              if (o_base + 3u < p.out_ch) {
                wv_load = vec4<f32>(
                  ${toF32("w[w_row + 0u]")},
                  ${toF32("w[w_row + 1u]")},
                  ${toF32("w[w_row + 2u]")},
                  ${toF32("w[w_row + 3u]")}
                );
              } else {
                var b0: f32 = 0.0; var b1: f32 = 0.0; var b2: f32 = 0.0; var b3: f32 = 0.0;
                if (o_base + 0u < p.out_ch) { b0 = ${toF32("w[w_row + 0u]")}; }
                if (o_base + 1u < p.out_ch) { b1 = ${toF32("w[w_row + 1u]")}; }
                if (o_base + 2u < p.out_ch) { b2 = ${toF32("w[w_row + 2u]")}; }
                if (o_base + 3u < p.out_ch) { b3 = ${toF32("w[w_row + 3u]")}; }
                wv_load = vec4<f32>(b0, b1, b2, b3);
              }
            }
            sh_w[lid.y * 16u + lid.x] = wv_load;

            workgroupBarrier();

            for (var kk: u32 = 0u; kk < ${TILE_K}u; kk = kk + 2u) {
              let xv0 = sh_x[kk * 17u + lid.y];
              let wv0 = sh_w[kk * 16u + lid.x];
              let xv1 = sh_x[(kk + 1u) * 17u + lid.y];
              let wv1 = sh_w[(kk + 1u) * 16u + lid.x];
              acc0 = fma(vec4<f32>(xv0.x), wv0, acc0);
              acc1 = fma(vec4<f32>(xv0.y), wv0, acc1);
              acc2 = fma(vec4<f32>(xv0.z), wv0, acc2);
              acc3 = fma(vec4<f32>(xv0.w), wv0, acc3);
              acc0 = fma(vec4<f32>(xv1.x), wv1, acc0);
              acc1 = fma(vec4<f32>(xv1.y), wv1, acc1);
              acc2 = fma(vec4<f32>(xv1.z), wv1, acc2);
              acc3 = fma(vec4<f32>(xv1.w), wv1, acc3);
            }

            workgroupBarrier();
            i0 = i0 + ${TILE_K}u;
          }
        }

        if (j >= p.stride) { return; }
        let o0 = o_wg + o_loc;
        let b0 = select(0.0, bias[min(o0 + 0u, p.out_ch - 1u)], o0 + 0u < p.out_ch);
        let b1 = select(0.0, bias[min(o0 + 1u, p.out_ch - 1u)], o0 + 1u < p.out_ch);
        let b2 = select(0.0, bias[min(o0 + 2u, p.out_ch - 1u)], o0 + 2u < p.out_ch);
        let b3 = select(0.0, bias[min(o0 + 3u, p.out_ch - 1u)], o0 + 3u < p.out_ch);
        let bv = vec4<f32>(b0, b1, b2, b3);

        var rows = array<vec4<f32>, 4>(acc0 + bv, acc1 + bv, acc2 + bv, acc3 + bv);
        for (var r: u32 = 0u; r < 4u; r = r + 1u) {
          let cur_f = f_wg + f_loc + r;
          if (cur_f >= p.t_in) { continue; }
          let rv = rows[r];
          let out_t = cur_f * p.stride + j;
          let base_y = out_t * p.out_ch + o0;
          if (o0 + 0u < p.out_ch) { y[base_y + 0u] = ${fromF32("rv.x")}; }
          if (o0 + 1u < p.out_ch) { y[base_y + 1u] = ${fromF32("rv.y")}; }
          if (o0 + 2u < p.out_ch) { y[base_y + 2u] = ${fromF32("rv.z")}; }
          if (o0 + 3u < p.out_ch) { y[base_y + 3u] = ${fromF32("rv.w")}; }
        }
      }
    `;

    return {
      snakeWgsl,
      addWgsl,
      conv1dWgsl: makeConv1dWgsl(false),
      conv1dOutF32Wgsl: makeConv1dWgsl(true),
      convTransposeWgsl,
    };
  }

  class WebGpuCodec {
    constructor(device, useF16, meta, logFn) {
      this.device = device;
      this.useF16 = useF16;
      this.elemBytes = useF16 ? 2 : 4;
      this.meta = meta;
      this.log = logFn || (() => {});
      this.layers = new Map();
      this.snakes = new Map();
      this.workBufs = [null, null, null];
      this.workCap = 0;
      this.outF32Buf = null;
      this.outF32Cap = 0;
      this.latentBuf = null;
      this.latentCap = 0;
      this.readBuf = null;
      this.readCap = 0;
      this.paramBuf = null;
      this.paramSlots = 512;
      this._initPipelines();
    }

    _initPipelines() {
      const d = this.device;
      const { snakeWgsl, addWgsl, conv1dWgsl, conv1dOutF32Wgsl, convTransposeWgsl } = buildShaders(this.useF16);

      const mkLayout = (entries) => d.createBindGroupLayout({ entries });
      const uEntry = { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform", hasDynamicOffset: true } };
      const rEntry = (b) => ({ binding: b, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } });
      const rwEntry = (b) => ({ binding: b, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } });

      this.bglSnake = mkLayout([uEntry, rEntry(1), rEntry(2), rEntry(3), rwEntry(4)]);
      this.bglAdd = mkLayout([uEntry, rwEntry(1), rEntry(2)]);
      this.bglConv = mkLayout([uEntry, rEntry(1), rEntry(2), rEntry(3), rwEntry(4)]);

      const mkPipe = (bgl, code) =>
        d.createComputePipeline({
          layout: d.createPipelineLayout({ bindGroupLayouts: [bgl] }),
          compute: { module: d.createShaderModule({ code }), entryPoint: "main" },
        });

      this.pipeSnake = mkPipe(this.bglSnake, snakeWgsl);
      this.pipeAdd = mkPipe(this.bglAdd, addWgsl);
      this.pipeConv1d = mkPipe(this.bglConv, conv1dWgsl);
      this.pipeConv1dOutF32 = mkPipe(this.bglConv, conv1dOutF32Wgsl);
      this.pipeConvTr = mkPipe(this.bglConv, convTransposeWgsl);

      this.paramBuf = d.createBuffer({
        size: this.paramSlots * UNIFORM_STRIDE,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
    }

    _uploadStorage(typedArray) {
      const byteLength = Math.max(4, Math.ceil(typedArray.byteLength / 4) * 4);
      const buf = this.device.createBuffer({
        size: byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      this.device.queue.writeBuffer(buf, 0, typedArray.buffer, typedArray.byteOffset, typedArray.byteLength);
      return buf;
    }

    uploadWeights(heapU8) {
      const t0 = performance.now();
      const tensors = this.meta.tensors;
      let totalBytes = 0;

      const addConv = (name) => {
        const wt = tensors[name + ".weight"];
        const bt = tensors[name + ".bias"];
        if (!wt || !bt) throw new Error(`WebGPU codec: テンソル不足 ${name}`);
        const wF32 = readTensorF32(heapU8, wt);
        const wPacked = transposeAndPackWeight(wF32, wt.ne[0], wt.ne[1], wt.ne[2], this.useF16);
        const bF32 = readTensorF32(heapU8, bt);
        const wBuf = this._uploadStorage(wPacked);
        const bBuf = this._uploadStorage(bF32);
        totalBytes += wPacked.byteLength + bF32.byteLength;
        this.layers.set(name, { in: wt.ne[0], out: wt.ne[1], k: wt.ne[2], wBuf, bBuf });
      };

      const addSnake = (name) => {
        const at = tensors[name + ".alpha"];
        const it = tensors[name + ".inv_alpha"];
        if (!at || !it) throw new Error(`WebGPU codec: Snake テンソル不足 ${name}`);
        const aF32 = readTensorF32(heapU8, at);
        const iF32 = readTensorF32(heapU8, it);
        const aBuf = this._uploadStorage(aF32);
        const iBuf = this._uploadStorage(iF32);
        totalBytes += aF32.byteLength + iF32.byteLength;
        this.snakes.set(name, { aBuf, iBuf });
      };

      addConv("codec.dec.in_proj");
      addConv("codec.dec.conv_in");
      for (let b = 0; b < this.meta.rates.length; b++) {
        const blk = `codec.dec.blk.${b}`;
        addSnake(`${blk}.snake`);
        addConv(`${blk}.up`);
        for (let j = 0; j < K_RESIDUAL_UNITS; j++) {
          const res = `${blk}.res.${j}`;
          addSnake(`${res}.snake1`);
          addConv(`${res}.conv1`);
          addSnake(`${res}.snake2`);
          addConv(`${res}.conv2`);
        }
      }
      addSnake("codec.dec.out_snake");
      addConv("codec.dec.conv_out");

      const sec = (performance.now() - t0) / 1000;
      this.log(
        `[WebGPU] codec 重みを GPU へ展開完了 (${(totalBytes / 1048576).toFixed(1)} MiB, ${this.useF16 ? "f16転置重み+f16中間+vec4共有/f32演算" : "f32転置重み+vec4共有"}, ${sec.toFixed(2)} 秒)`
      );
      this.reach = this._computeReach();
      this.floatsPerFrame = this._computeFloatsPerFrame();
    }

    _computeReach() {
      let reach = Math.floor((this.layers.get("codec.dec.conv_out").k - 1) / 2);
      for (let b = this.meta.rates.length - 1; b >= 0; b--) {
        const blk = `codec.dec.blk.${b}`;
        for (let j = 0, dilation = 1; j < K_RESIDUAL_UNITS; j++, dilation *= 3) {
          reach += Math.floor(((this.layers.get(`${blk}.res.${j}.conv1`).k - 1) * dilation) / 2);
          reach += Math.floor((this.layers.get(`${blk}.res.${j}.conv2`).k - 1) / 2);
        }
        const r = this.meta.rates[b];
        reach = Math.floor((reach + Math.floor(r / 2) + r - 1) / r);
      }
      reach +=
        Math.floor((this.layers.get("codec.dec.conv_in").k - 1) / 2) +
        Math.floor((this.layers.get("codec.dec.in_proj").k - 1) / 2);
      return reach;
    }

    _computeFloatsPerFrame() {
      const inProj = this.layers.get("codec.dec.in_proj");
      const convIn = this.layers.get("codec.dec.conv_in");
      let perFrame = Math.max(inProj.out, convIn.out);
      for (let b = 0, s = 1; b < this.meta.rates.length; b++) {
        s *= this.meta.rates[b];
        perFrame = Math.max(perFrame, s * this.layers.get(`codec.dec.blk.${b}.up`).out);
      }
      return perFrame;
    }

    _ensureWorkBuffers(maxElems, latentElems, outSamples) {
      const workBytes = Math.max(4, Math.ceil((maxElems * this.elemBytes) / 4) * 4);
      if (maxElems > this.workCap) {
        for (let i = 0; i < 3; i++) {
          if (this.workBufs[i]) this.workBufs[i].destroy();
          this.workBufs[i] = this.device.createBuffer({
            size: workBytes,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
          });
        }
        this.workCap = maxElems;
      }
      const latBytes = Math.max(4, Math.ceil((latentElems * this.elemBytes) / 4) * 4);
      if (latentElems > this.latentCap) {
        if (this.latentBuf) this.latentBuf.destroy();
        this.latentBuf = this.device.createBuffer({
          size: latBytes,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        this.latentCap = latentElems;
      }
      if (outSamples > this.outF32Cap) {
        if (this.outF32Buf) this.outF32Buf.destroy();
        this.outF32Buf = this.device.createBuffer({
          size: Math.max(4, outSamples * 4),
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
        });
        this.outF32Cap = outSamples;
      }
      if (outSamples > this.readCap) {
        if (this.readBuf) this.readBuf.destroy();
        this.readBuf = this.device.createBuffer({
          size: Math.max(4, outSamples * 4),
          usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
        this.readCap = outSamples;
      }
    }

    async decode(latentF32, targetSamples, opts) {
      const d = this.device;
      const latentDim = this.meta.latent_dim;
      const hop = this.meta.hop_length;
      const totalFrames = Math.floor(latentF32.length / latentDim);
      const totalOutSamples = totalFrames * hop;
      const copySamples = targetSamples > 0 ? Math.min(targetSamples, totalOutSamples) : totalOutSamples;
      const neededFrames = Math.min(totalFrames, Math.ceil(copySamples / hop));

      // f16 中間バッファ時は 1 フレームあたりのバイト数が半減するため、96 MiB 上限で 9〜12 秒音声を 1 チャンクで処理できる
      const defaultCap = Math.min(d.limits.maxStorageBufferBindingSize * 0.85, 96 * 1048576);
      const limitBytes = opts && opts.maxBindingBytes ? opts.maxBindingBytes * 0.85 : defaultCap;
      const maxChunkFrames = Math.floor(limitBytes / (this.floatsPerFrame * this.elemBytes));
      if (maxChunkFrames <= 0) {
        throw new Error(`1 フレームの中間バッファ (${((this.floatsPerFrame * this.elemBytes) / 1048576).toFixed(2)} MiB) が GPU 上限を超過しました`);
      }
      const reach = this.reach;
      if (totalFrames <= maxChunkFrames) {
        return await this._decodeSingle(latentF32, copySamples, "1/1");
      }

      const step = maxChunkFrames - 2 * reach;
      if (step <= 0) {
        throw new Error(`GPU 上限が小さすぎてオーバーラップ分割できません (maxChunkFrames=${maxChunkFrames}, reach=${reach})`);
      }
      const totalChunks = Math.ceil(neededFrames / step);
      const out = new Float32Array(copySamples);
      for (let start = 0, ci = 1; start < neededFrames; start += step, ci++) {
        const end = Math.min(neededFrames, start + step);
        const inStart = Math.max(0, start - reach);
        const inEnd = Math.min(totalFrames, end + reach);
        const subLatent = latentF32.subarray(inStart * latentDim, inEnd * latentDim);
        const subOut = await this._decodeSingle(subLatent, (inEnd - inStart) * hop, `${ci}/${totalChunks}`);
        const validOff = (start - inStart) * hop;
        const validLen = Math.min((end - start) * hop, copySamples - start * hop);
        out.set(subOut.subarray(validOff, validOff + validLen), start * hop);
      }
      return out;
    }

    async _decodeSingle(latentF32, copySamples, chunkLabel) {
      const d = this.device;
      const latentDim = this.meta.latent_dim;
      let t = Math.floor(latentF32.length / latentDim);
      const convIn = this.layers.get("codec.dec.conv_in");
      const most = t * this.floatsPerFrame;
      const fullOutSamples = t * this.meta.hop_length;

      this._ensureWorkBuffers(most, latentF32.length, fullOutSamples);
      const latentPacked = packArray(latentF32, this.useF16);
      d.queue.writeBuffer(this.latentBuf, 0, latentPacked.buffer, latentPacked.byteOffset, latentPacked.byteLength);

      const tChunk0 = performance.now();
      const paramCpu = new Uint32Array((this.paramSlots * UNIFORM_STRIDE) / 4);
      let slot = 0;
      const pushParams = (vals) => {
        if (slot >= this.paramSlots) throw new Error("WebGPU param slots overflow");
        const off = (slot * UNIFORM_STRIDE) / 4;
        for (let i = 0; i < vals.length; i++) paramCpu[off + i] = vals[i] >>> 0;
        return slot++ * UNIFORM_STRIDE;
      };

      // 全ステージのコマンドバッファを一括エンコードし、paramBuf 1 回転送＋分割 submit で同期バブルを削減
      const cmdBuffers = [];
      const recordStage = (buildFn) => {
        const enc = d.createCommandEncoder();
        const pass = enc.beginComputePass();
        buildFn(pass);
        pass.end();
        cmdBuffers.push(enc.finish());
      };

      const runSnake = (pass, snakeName, inBuf, outBuf, curT, ch) => {
        const sn = this.snakes.get(snakeName);
        const n = curT * ch;
        const bg = d.createBindGroup({
          layout: this.bglSnake,
          entries: [
            { binding: 0, resource: { buffer: this.paramBuf, size: 16 } },
            { binding: 1, resource: { buffer: inBuf } },
            { binding: 2, resource: { buffer: sn.aBuf } },
            { binding: 3, resource: { buffer: sn.iBuf } },
            { binding: 4, resource: { buffer: outBuf } },
          ],
        });
        pass.setPipeline(this.pipeSnake);
        const chunk = MAX_GROUPS_PER_DIM * 256;
        for (let off = 0; off < n; off += chunk) {
          const cnt = Math.min(chunk, n - off);
          const dynOff = pushParams([n, ch, off, 0]);
          pass.setBindGroup(0, bg, [dynOff]);
          pass.dispatchWorkgroups(Math.ceil(cnt / 256), 1, 1);
        }
      };

      const runAdd = (pass, xBuf, aBuf, n) => {
        const bg = d.createBindGroup({
          layout: this.bglAdd,
          entries: [
            { binding: 0, resource: { buffer: this.paramBuf, size: 16 } },
            { binding: 1, resource: { buffer: xBuf } },
            { binding: 2, resource: { buffer: aBuf } },
          ],
        });
        pass.setPipeline(this.pipeAdd);
        const chunk = MAX_GROUPS_PER_DIM * 256;
        for (let off = 0; off < n; off += chunk) {
          const cnt = Math.min(chunk, n - off);
          const dynOff = pushParams([n, off, 0, 0]);
          pass.setBindGroup(0, bg, [dynOff]);
          pass.dispatchWorkgroups(Math.ceil(cnt / 256), 1, 1);
        }
      };

      const runConv1d = (pass, convName, inBuf, outBuf, curT, dilation = 1, applyTanh = 0, outF32 = false) => {
        const cv = this.layers.get(convName);
        const pad = Math.floor(((cv.k - 1) * dilation) / 2);
        const bg = d.createBindGroup({
          layout: this.bglConv,
          entries: [
            { binding: 0, resource: { buffer: this.paramBuf, size: 32 } },
            { binding: 1, resource: { buffer: inBuf } },
            { binding: 2, resource: { buffer: cv.wBuf } },
            { binding: 3, resource: { buffer: cv.bBuf } },
            { binding: 4, resource: { buffer: outBuf } },
          ],
        });
        pass.setPipeline(outF32 ? this.pipeConv1dOutF32 : this.pipeConv1d);
        const gx = Math.ceil(cv.out / TILE_N);
        const maxTChunk = MAX_GROUPS_PER_DIM * TILE_M;
        for (let tOff = 0; tOff < curT; tOff += maxTChunk) {
          const cntT = Math.min(maxTChunk, curT - tOff);
          const dynOff = pushParams([curT, cv.in, cv.out, cv.k, dilation, pad, tOff, applyTanh]);
          pass.setBindGroup(0, bg, [dynOff]);
          pass.dispatchWorkgroups(gx, Math.ceil(cntT / TILE_M), 1);
        }
      };

      const runConvTranspose = (pass, convName, inBuf, outBuf, curT, stride) => {
        const cv = this.layers.get(convName);
        const bg = d.createBindGroup({
          layout: this.bglConv,
          entries: [
            { binding: 0, resource: { buffer: this.paramBuf, size: 32 } },
            { binding: 1, resource: { buffer: inBuf } },
            { binding: 2, resource: { buffer: cv.wBuf } },
            { binding: 3, resource: { buffer: cv.bBuf } },
            { binding: 4, resource: { buffer: outBuf } },
          ],
        });
        pass.setPipeline(this.pipeConvTr);
        const gx = Math.ceil(cv.out / TILE_N);
        const maxFChunk = MAX_GROUPS_PER_DIM * TILE_M;
        for (let fOff = 0; fOff < curT; fOff += maxFChunk) {
          const cntF = Math.min(maxFChunk, curT - fOff);
          const dynOff = pushParams([curT, cv.in, cv.out, stride, fOff, 0, 0, 0]);
          pass.setBindGroup(0, bg, [dynOff]);
          pass.dispatchWorkgroups(gx, Math.ceil(cntF / TILE_M), stride);
        }
      };

      let xBuf = this.workBufs[0];
      let aBuf = this.workBufs[1];
      let hBuf = this.workBufs[2];

      recordStage((pass) => {
        runConv1d(pass, "codec.dec.in_proj", this.latentBuf, aBuf, t, 1, 0, false);
        runConv1d(pass, "codec.dec.conv_in", aBuf, xBuf, t, 1, 0, false);
      });
      let c = convIn.out;

      for (let b = 0; b < this.meta.rates.length; b++) {
        const rate = this.meta.rates[b];
        const blk = `codec.dec.blk.${b}`;
        const up = this.layers.get(`${blk}.up`);
        recordStage((pass) => {
          runSnake(pass, `${blk}.snake`, xBuf, hBuf, t, c);
          runConvTranspose(pass, `${blk}.up`, hBuf, aBuf, t, rate);
        });
        [xBuf, aBuf] = [aBuf, xBuf];
        t *= rate;
        c = up.out;

        for (let j = 0, dilation = 1; j < K_RESIDUAL_UNITS; j++, dilation *= 3) {
          const res = `${blk}.res.${j}`;
          recordStage((pass) => {
            runSnake(pass, `${res}.snake1`, xBuf, aBuf, t, c);
            runConv1d(pass, `${res}.conv1`, aBuf, hBuf, t, dilation, 0, false);
            runSnake(pass, `${res}.snake2`, hBuf, aBuf, t, c);
            runConv1d(pass, `${res}.conv2`, aBuf, hBuf, t, 1, 0, false);
            runAdd(pass, xBuf, hBuf, t * c);
          });
        }
      }

      // out_snake + conv_out (f32 出力) + tanh + readback
      const encOut = d.createCommandEncoder();
      const passOut = encOut.beginComputePass();
      runSnake(passOut, "codec.dec.out_snake", xBuf, aBuf, t, c);
      runConv1d(passOut, "codec.dec.conv_out", aBuf, this.outF32Buf, t, 1, 1, true);
      passOut.end();
      encOut.copyBufferToBuffer(this.outF32Buf, 0, this.readBuf, 0, copySamples * 4);
      cmdBuffers.push(encOut.finish());

      // 全パラメータを一括転送し、ステージ単位で submit（中間 1 回のみ同期して Android Watchdog を回避）
      if (slot > 0) d.queue.writeBuffer(this.paramBuf, 0, paramCpu.buffer, 0, slot * UNIFORM_STRIDE);
      const midIdx = Math.floor(cmdBuffers.length / 2);
      let midMs = 0;
      for (let i = 0; i < cmdBuffers.length; i++) {
        d.queue.submit([cmdBuffers[i]]);
        if (i === midIdx) {
          await d.queue.onSubmittedWorkDone();
          midMs = performance.now() - tChunk0;
        }
      }

      await this.readBuf.mapAsync(GPUMapMode.READ, 0, copySamples * 4);
      const mapped = new Float32Array(this.readBuf.getMappedRange(0, copySamples * 4));
      const out = new Float32Array(copySamples);
      out.set(mapped);
      this.readBuf.unmap();
      const totalMs = performance.now() - tChunk0;
      this.log(
        `[WebGPU] chunk ${chunkLabel} (${latentF32.length / latentDim}f, ${((most * this.elemBytes) / 1048576).toFixed(1)}MiB, ${cmdBuffers.length} submits): ${totalMs.toFixed(0)}ms (firstHalf=${midMs.toFixed(0)}ms, secondHalf=${(totalMs - midMs).toFixed(0)}ms)`
      );
      return out;
    }

    destroy() {
      for (const lv of this.layers.values()) {
        try { lv.wBuf.destroy(); } catch {}
        try { lv.bBuf.destroy(); } catch {}
      }
      this.layers.clear();
      for (const sn of this.snakes.values()) {
        try { sn.aBuf.destroy(); } catch {}
        try { sn.iBuf.destroy(); } catch {}
      }
      this.snakes.clear();
      for (let i = 0; i < 3; i++) {
        if (this.workBufs[i]) try { this.workBufs[i].destroy(); } catch {}
        this.workBufs[i] = null;
      }
      if (this.outF32Buf) try { this.outF32Buf.destroy(); } catch {}
      if (this.latentBuf) try { this.latentBuf.destroy(); } catch {}
      if (this.readBuf) try { this.readBuf.destroy(); } catch {}
      if (this.paramBuf) try { this.paramBuf.destroy(); } catch {}
      this.outF32Buf = null;
      this.latentBuf = null;
      this.readBuf = null;
      this.paramBuf = null;
      try { this.device.destroy(); } catch {}
    }
  }

  async function createWebGpuCodec(heapU8, meta, logFn) {
    const log = logFn || (() => {});
    if (typeof navigator === "undefined" || !navigator.gpu) return null;
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) return null;
    const useF16 = !!(adapter.features && adapter.features.has("shader-f16"));
    const device = await adapter.requestDevice(useF16 ? { requiredFeatures: ["shader-f16"] } : {});
    device.lost.then((info) => log(`[WebGPU][WARN] GPU device lost: ${info && info.message}`));
    const codec = new WebGpuCodec(device, useF16, meta, log);
    codec.uploadWeights(heapU8);
    return codec;
  }

  globalThis.IrodoriWebGpuCodec = { create: createWebGpuCodec, f16ToF32, f32ToF16 };
})();
