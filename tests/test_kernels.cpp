// Numerical verification and microbenchmark for ArcFlux SYCL/oneMKL kernels on Intel Arc B580.
#include "device.h"
#include "kernels.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using arcflux::bf16;

namespace {

// Reference H256 = kron(kron(H4, H4), kron(H4, H4)) matching flux3_xpu_opt.py::build_hadamard_256
std::vector<float> build_h256_ref() {
    const float h4[4][4] = {
        { 0.5f,  0.5f,  0.5f, -0.5f},
        { 0.5f,  0.5f, -0.5f,  0.5f},
        { 0.5f, -0.5f,  0.5f,  0.5f},
        {-0.5f,  0.5f,  0.5f,  0.5f},
    };
    std::vector<float> h16(16 * 16);
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            for (int k = 0; k < 4; ++k)
                for (int l = 0; l < 4; ++l)
                    h16[(i * 4 + k) * 16 + (j * 4 + l)] = h4[i][j] * h4[k][l];

    std::vector<float> h256(256 * 256);
    for (int i = 0; i < 16; ++i)
        for (int j = 0; j < 16; ++j)
            for (int k = 0; k < 16; ++k)
                for (int l = 0; l < 16; ++l)
                    h256[(i * 16 + k) * 256 + (j * 16 + l)] = h16[i * 16 + j] * h16[k * 16 + l];
    return h256;
}

void ref_h256_row(const float * in, float * out, int K, const std::vector<float> & h256) {
    for (int b = 0; b < K; b += 256) {
        for (int j = 0; j < 256; ++j) {
            double s = 0.0;
            for (int i = 0; i < 256; ++i) s += static_cast<double>(in[b + i]) * h256[i * 256 + j];
            out[b + j] = static_cast<float>(s);
        }
    }
}

}  // namespace

int main() {
    auto q = arcflux::make_dit_queue();
    auto info = arcflux::describe_device(q.get_device());
    std::printf("Testing ArcFlux kernels on %s (free %.2f GiB)\n",
                info.name.c_str(), info.free_bytes / 1073741824.0);

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const auto h256 = build_h256_ref();

    // -------------------------------------------------------------------------
    // 1. Verify fused LayerNorm + AdaLN + Radix-4 H256 + INT8 quant + oneMKL INT8 GEMM
    // -------------------------------------------------------------------------
    {
        const int M = 16, K = 3072, N = 512;
        std::vector<bf16> hx(M * K), hsc(K), hsh(K);
        std::vector<int8_t> hw(N * K);
        std::vector<float> hsw(N);
        for (auto & v : hx) v = static_cast<bf16>(nd(rng));
        for (auto & v : hsc) v = static_cast<bf16>(0.1f * nd(rng));
        for (auto & v : hsh) v = static_cast<bf16>(0.1f * nd(rng));
        std::uniform_int_distribution<int> id(-127, 127);
        for (auto & v : hw) v = static_cast<int8_t>(id(rng));
        for (auto & v : hsw) v = 0.01f + 0.005f * std::fabs(nd(rng));

        // CPU reference
        std::vector<int8_t> ref_q(M * K);
        std::vector<float> ref_sx(M), ref_out(M * N);
        std::vector<float> row(K), rot(K);
        for (int m = 0; m < M; ++m) {
            double mean = 0.0;
            for (int k = 0; k < K; ++k) mean += static_cast<float>(hx[m * K + k]);
            mean /= K;
            double var = 0.0;
            for (int k = 0; k < K; ++k) {
                double d = static_cast<float>(hx[m * K + k]) - mean;
                var += d * d;
            }
            float inv = 1.0f / std::sqrt(static_cast<float>(var / K) + 1e-6f);
            for (int k = 0; k < K; ++k) {
                float mv = (1.0f + static_cast<float>(hsc[k])) * ((static_cast<float>(hx[m * K + k]) - static_cast<float>(mean)) * inv)
                         + static_cast<float>(hsh[k]);
                row[k] = static_cast<float>(static_cast<bf16>(mv));
            }
            ref_h256_row(row.data(), rot.data(), K, h256);
            float amax = 0.0f;
            for (int k = 0; k < K; ++k) amax = std::max(amax, std::fabs(rot[k]));
            float sx = std::max(amax / 127.0f, 1e-12f);
            ref_sx[m] = sx;
            for (int k = 0; k < K; ++k) {
                float qv = std::rint(rot[k] / sx);
                qv = std::max(-127.0f, std::min(127.0f, qv));
                ref_q[m * K + k] = static_cast<int8_t>(static_cast<int>(qv));
            }
            for (int n = 0; n < N; ++n) {
                int64_t acc = 0;
                for (int k = 0; k < K; ++k) acc += static_cast<int64_t>(ref_q[m * K + k]) * hw[n * K + k];
                ref_out[m * N + n] = static_cast<float>(static_cast<bf16>(static_cast<float>(acc) * sx * hsw[n]));
            }
        }

        // GPU run
        auto * dx = sycl::malloc_device<bf16>(M * K, q);
        auto * dsc = sycl::malloc_device<bf16>(K, q);
        auto * dsh = sycl::malloc_device<bf16>(K, q);
        auto * dq = sycl::malloc_device<int8_t>(M * K, q);
        auto * dsx = sycl::malloc_device<float>(M, q);
        auto * dw = sycl::malloc_device<int8_t>(N * K, q);
        auto * dsw = sycl::malloc_device<float>(N, q);
        auto * dtmp = sycl::malloc_device<int32_t>(M * N, q);
        auto * dout = sycl::malloc_device<bf16>(M * N, q);

        q.memcpy(dx, hx.data(), hx.size() * sizeof(bf16));
        q.memcpy(dsc, hsc.data(), hsc.size() * sizeof(bf16));
        q.memcpy(dsh, hsh.data(), hsh.size() * sizeof(bf16));
        q.memcpy(dw, hw.data(), hw.size() * sizeof(int8_t));
        q.memcpy(dsw, hsw.data(), hsw.size() * sizeof(float));

        arcflux::layernorm_adaln_convrot_quant_int8(
            q, dx, arcflux::SegMod::single(dsc, M), arcflux::SegMod::single(dsh, M), dq, dsx, M, K);
        arcflux::int8_gemm_scale_bf16(q, dq, dw, dsx, dsw, dtmp, dout, M, N, K);

        std::vector<int8_t> gpu_q(M * K);
        std::vector<float> gpu_sx(M);
        std::vector<bf16> gpu_out(M * N);
        q.memcpy(gpu_q.data(), dq, gpu_q.size() * sizeof(int8_t));
        q.memcpy(gpu_sx.data(), dsx, gpu_sx.size() * sizeof(float));
        q.memcpy(gpu_out.data(), dout, gpu_out.size() * sizeof(bf16));
        q.wait();

        int max_q_diff = 0;
        for (size_t i = 0; i < gpu_q.size(); ++i)
            max_q_diff = std::max(max_q_diff, std::abs(int(gpu_q[i]) - int(ref_q[i])));
        float max_sx_diff = 0.0f;
        for (int m = 0; m < M; ++m)
            max_sx_diff = std::max(max_sx_diff, std::fabs(gpu_sx[m] - ref_sx[m]));
        float max_out_diff = 0.0f;
        double rms_ref = 0.0, rms_err = 0.0;
        for (size_t i = 0; i < gpu_out.size(); ++i) {
            float d = std::fabs(static_cast<float>(gpu_out[i]) - ref_out[i]);
            max_out_diff = std::max(max_out_diff, d);
            rms_ref += ref_out[i] * ref_out[i];
            rms_err += d * d;
        }
        double rel_rms = std::sqrt(rms_err / (rms_ref + 1e-12));
        std::printf("[PASS CHECK 1] LN+AdaLN+H256+INT8+GEMM: max_q_diff=%d, max_sx_diff=%.2e, rel_rms=%.5f -> %s\n",
                    max_q_diff, max_sx_diff, rel_rms, (max_q_diff <= 1 && rel_rms < 0.005) ? "OK" : "FAIL");

        sycl::free(dx, q); sycl::free(dsc, q); sycl::free(dsh, q);
        sycl::free(dq, q); sycl::free(dsx, q); sycl::free(dw, q);
        sycl::free(dsw, q); sycl::free(dtmp, q); sycl::free(dout, q);
    }

    // -------------------------------------------------------------------------
    // 2. Verify fused QK-RMSNorm + 4D RoPE
    // -------------------------------------------------------------------------
    {
        const int H = 24, L = 64, D = 128;
        std::vector<bf16> hq(H * L * D), hk(H * L * D);
        std::vector<float> hqs(D), hks(D), hfr(L * 64 * 4);
        for (auto & v : hq) v = static_cast<bf16>(nd(rng));
        for (auto & v : hk) v = static_cast<bf16>(nd(rng));
        for (int d = 0; d < D; ++d) { hqs[d] = 1.0f + 0.1f * nd(rng); hks[d] = 1.0f + 0.1f * nd(rng); }
        for (int l = 0; l < L; ++l) {
            for (int p = 0; p < 64; ++p) {
                float ang = 0.03f * l * (p + 1);
                float c = std::cos(ang), s = std::sin(ang);
                hfr[(l * 64 + p) * 4 + 0] = c;
                hfr[(l * 64 + p) * 4 + 1] = -s;
                hfr[(l * 64 + p) * 4 + 2] = s;
                hfr[(l * 64 + p) * 4 + 3] = c;
            }
        }

        auto ref_qk = [&](const std::vector<bf16> & in, const std::vector<float> & sc) {
            std::vector<float> out(in.size());
            for (int h = 0; h < H; ++h) {
                for (int l = 0; l < L; ++l) {
                    const size_t base = (static_cast<size_t>(h) * L + l) * D;
                    double ss = 0.0;
                    for (int d = 0; d < D; ++d) { float v = static_cast<float>(in[base + d]); ss += v * v; }
                    float inv = 1.0f / std::sqrt(static_cast<float>(ss / D) + 1e-6f);
                    for (int p = 0; p < 64; ++p) {
                        float y0 = static_cast<float>(in[base + 2 * p]) * inv * sc[2 * p];
                        float y1 = static_cast<float>(in[base + 2 * p + 1]) * inv * sc[2 * p + 1];
                        const float * fp = &hfr[(l * 64 + p) * 4];
                        out[base + 2 * p]     = static_cast<float>(static_cast<bf16>(fp[0] * y0 + fp[1] * y1));
                        out[base + 2 * p + 1] = static_cast<float>(static_cast<bf16>(fp[2] * y0 + fp[3] * y1));
                    }
                }
            }
            return out;
        };
        auto ref_q = ref_qk(hq, hqs);
        auto ref_k = ref_qk(hk, hks);

        auto * dq = sycl::malloc_device<bf16>(hq.size(), q);
        auto * dk = sycl::malloc_device<bf16>(hk.size(), q);
        auto * dqs = sycl::malloc_device<float>(D, q);
        auto * dks = sycl::malloc_device<float>(D, q);
        auto * dfr = sycl::malloc_device<float>(hfr.size(), q);

        q.memcpy(dq, hq.data(), hq.size() * sizeof(bf16));
        q.memcpy(dk, hk.data(), hk.size() * sizeof(bf16));
        q.memcpy(dqs, hqs.data(), D * sizeof(float));
        q.memcpy(dks, hks.data(), D * sizeof(float));
        q.memcpy(dfr, hfr.data(), hfr.size() * sizeof(float));

        arcflux::qk_rmsnorm_rope_4d(q, dq, dk, dqs, dks, dfr, H, L);

        std::vector<bf16> gq(hq.size()), gk(hk.size());
        q.memcpy(gq.data(), dq, gq.size() * sizeof(bf16));
        q.memcpy(gk.data(), dk, gk.size() * sizeof(bf16));
        q.wait();

        float md = 0.0f;
        for (size_t i = 0; i < gq.size(); ++i) {
            md = std::max(md, std::fabs(static_cast<float>(gq[i]) - ref_q[i]));
            md = std::max(md, std::fabs(static_cast<float>(gk[i]) - ref_k[i]));
        }
        std::printf("[PASS CHECK 2] QK-RMSNorm+4D-RoPE: max_diff=%.5f -> %s\n", md, md < 0.02f ? "OK" : "FAIL");

        sycl::free(dq, q); sycl::free(dk, q); sycl::free(dqs, q); sycl::free(dks, q); sycl::free(dfr, q);
    }

    // -------------------------------------------------------------------------
    // 3. Microbenchmark: FLUX.3 Klein block front (M=4096, K=3072, N=27648)
    // -------------------------------------------------------------------------
    {
        const int M = 4096, K = 3072, N = 27648;
        auto * dx = sycl::malloc_device<bf16>(static_cast<size_t>(M) * K, q);
        auto * dsc = sycl::malloc_device<bf16>(K, q);
        auto * dsh = sycl::malloc_device<bf16>(K, q);
        auto * dq = sycl::malloc_device<int8_t>(static_cast<size_t>(M) * K, q);
        auto * dsx = sycl::malloc_device<float>(M, q);
        auto * dw = sycl::malloc_device<int8_t>(static_cast<size_t>(N) * K, q);
        auto * dsw = sycl::malloc_device<float>(N, q);
        auto * dtmp = sycl::malloc_device<int32_t>(static_cast<size_t>(M) * N, q);
        auto * dout = sycl::malloc_device<bf16>(static_cast<size_t>(M) * N, q);

        q.memset(dx, 0, static_cast<size_t>(M) * K * sizeof(bf16));
        q.memset(dsc, 0, K * sizeof(bf16));
        q.memset(dsh, 0, K * sizeof(bf16));
        q.memset(dw, 1, static_cast<size_t>(N) * K);
        q.memset(dsw, 0, N * sizeof(float));
        q.wait();

        // Warmup
        for (int i = 0; i < 3; ++i) {
            arcflux::layernorm_adaln_convrot_quant_int8(
                q, dx, arcflux::SegMod::single(dsc, M), arcflux::SegMod::single(dsh, M), dq, dsx, M, K);
            arcflux::int8_gemm_scale_bf16(q, dq, dw, dsx, dsw, dtmp, dout, M, N, K);
        }
        q.wait();

        const int iters = 10;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            arcflux::layernorm_adaln_convrot_quant_int8(
                q, dx, arcflux::SegMod::single(dsc, M), arcflux::SegMod::single(dsh, M), dq, dsx, M, K);
        }
        q.wait();
        auto t1 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            arcflux::int8_gemm_scale_bf16(q, dq, dw, dsx, dsw, dtmp, dout, M, N, K);
        }
        q.wait();
        auto t2 = std::chrono::steady_clock::now();

        const double ms_quant = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        const double ms_gemm = std::chrono::duration<double, std::milli>(t2 - t1).count() / iters;
        const double tops = (2.0 * M * N * K) / (ms_gemm * 1e-3) / 1e12;
        std::printf("[BENCH M=4096 K=3072 N=27648] fused LN+AdaLN+FWHT256+INT8: %.3f ms | INT8 GEMM+scale: %.3f ms (%.1f TOPS)\n",
                    ms_quant, ms_gemm, tops);

        sycl::free(dx, q); sycl::free(dsc, q); sycl::free(dsh, q);
        sycl::free(dq, q); sycl::free(dsx, q); sycl::free(dw, q);
        sycl::free(dsw, q); sycl::free(dtmp, q); sycl::free(dout, q);
    }

    // -------------------------------------------------------------------------
    // 4. Verify & benchmark XMX Bidirectional FlashAttention (head_dim=128)
    // -------------------------------------------------------------------------
    {
        const int H = 4, L = 77, D = 128;
        std::vector<bf16> hq(H * L * D), hk(H * L * D), hv(H * L * D);
        for (auto & v : hq) v = static_cast<bf16>(0.5f * nd(rng));
        for (auto & v : hk) v = static_cast<bf16>(0.5f * nd(rng));
        for (auto & v : hv) v = static_cast<bf16>(0.5f * nd(rng));

        // CPU reference: [L, H * D]
        std::vector<float> ref(L * H * D, 0.0f);
        const double sc = 1.0 / std::sqrt(static_cast<double>(D));
        for (int h = 0; h < H; ++h) {
            for (int qi = 0; qi < L; ++qi) {
                std::vector<double> scores(L);
                double mx = -1e30;
                for (int ki = 0; ki < L; ++ki) {
                    double s = 0.0;
                    for (int d = 0; d < D; ++d)
                        s += static_cast<double>(static_cast<float>(hq[(h * L + qi) * D + d])) *
                             static_cast<double>(static_cast<float>(hk[(h * L + ki) * D + d]));
                    scores[ki] = s * sc;
                    mx = std::max(mx, scores[ki]);
                }
                double sum = 0.0;
                for (int ki = 0; ki < L; ++ki) { scores[ki] = std::exp(scores[ki] - mx); sum += scores[ki]; }
                for (int d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (int ki = 0; ki < L; ++ki)
                        acc += (scores[ki] / sum) * static_cast<double>(static_cast<float>(hv[(h * L + ki) * D + d]));
                    ref[qi * (H * D) + h * D + d] = static_cast<float>(acc);
                }
            }
        }

        auto * dq = sycl::malloc_device<bf16>(hq.size(), q);
        auto * dk = sycl::malloc_device<bf16>(hk.size(), q);
        auto * dv = sycl::malloc_device<bf16>(hv.size(), q);
        auto * dout = sycl::malloc_device<bf16>(L * H * D, q);
        q.memcpy(dq, hq.data(), hq.size() * sizeof(bf16));
        q.memcpy(dk, hk.data(), hk.size() * sizeof(bf16));
        q.memcpy(dv, hv.data(), hv.size() * sizeof(bf16));

        arcflux::flash_attn_xmx_bf16(q, dq, dk, dv, dout, H, L);
        std::vector<bf16> gout(L * H * D);
        q.memcpy(gout.data(), dout, gout.size() * sizeof(bf16)).wait();

        float md = 0.0f;
        double rr = 0.0, re = 0.0;
        for (size_t i = 0; i < gout.size(); ++i) {
            float d = std::fabs(static_cast<float>(gout[i]) - ref[i]);
            md = std::max(md, d);
            rr += ref[i] * ref[i];
            re += d * d;
        }
        double rel = std::sqrt(re / (rr + 1e-12));
        std::printf("[PASS CHECK 3] XMX FlashAttention (H=%d, L=%d): max_diff=%.5f, rel_rms=%.5f -> %s\n",
                    H, L, md, rel, rel < 0.01 ? "OK" : "FAIL");

        sycl::free(dq, q); sycl::free(dk, q); sycl::free(dv, q); sycl::free(dout, q);

        // Benchmark at FLUX.3 1024x1024 size (H=24, L=4096, D=128)
        const int BH = 24, BL = 4096;
        auto * bq = sycl::malloc_device<bf16>(static_cast<size_t>(BH) * BL * D, q);
        auto * bk = sycl::malloc_device<bf16>(static_cast<size_t>(BH) * BL * D, q);
        auto * bv = sycl::malloc_device<bf16>(static_cast<size_t>(BH) * BL * D, q);
        auto * bo = sycl::malloc_device<bf16>(static_cast<size_t>(BH) * BL * D, q);
        q.memset(bq, 0, static_cast<size_t>(BH) * BL * D * sizeof(bf16));
        q.memset(bk, 0, static_cast<size_t>(BH) * BL * D * sizeof(bf16));
        q.memset(bv, 0, static_cast<size_t>(BH) * BL * D * sizeof(bf16));
        q.wait();

        for (int i = 0; i < 2; ++i) arcflux::flash_attn_xmx_bf16(q, bq, bk, bv, bo, BH, BL);
        q.wait();
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 5; ++i) arcflux::flash_attn_xmx_bf16(q, bq, bk, bv, bo, BH, BL);
        q.wait();
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 5.0;
        double tflops = (4.0 * BH * BL * BL * D) / (ms * 1e-3) / 1e12;
        std::printf("[BENCH FlashAttn XMX H=24 L=4096 D=128]: %.3f ms (%.1f TFLOPS)\n", ms, tflops);

        sycl::free(bq, q); sycl::free(bk, q); sycl::free(bv, q); sycl::free(bo, q);
    }

    return 0;
}
