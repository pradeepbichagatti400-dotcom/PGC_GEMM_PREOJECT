
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <algorithm>
#include <limits>

// CUDA error checking.
#define CUDA_CHECK(call)                                      \
    do {                                                      \
        cudaError_t err = (call);                             \
        if (err != cudaSuccess) {                             \
            std::cerr << "CUDA error: "                       \
                      << cudaGetErrorString(err) << '\n';     \
            return 1;                                         \
        }                                                     \
    } while (0)

// cuBLAS error checking.
#define CUBLAS_CHECK(call)                                    \
    do {                                                      \
        cublasStatus_t status = (call);                       \
        if (status != CUBLAS_STATUS_SUCCESS) {                \
            std::cerr << "cuBLAS error code: "                \
                      << static_cast<int>(status) << '\n';    \
            return 1;                                         \
        }                                                     \
    } while (0)

// CPU reference GEMM.
// C[M x N] = A[M x K] * B[K x N]
// All matrices use row-major storage.
void cpu_gemm(
    const std::vector<float>& A,
    const std::vector<float>& B,
    std::vector<float>& C,
    int M,
    int N,
    int K)
{
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {

            float sum = 0.0f;

            for (int k = 0; k < K; k++) {
                sum += A[i * K + k] * B[k * N + j];
            }

            C[i * N + j] = sum;
        }
    }
}

int main(int argc, char* argv[])
{
    if (argc < 4 || argc > 5) {
        std::cerr
            << "Usage: gemm_l1_cublas_fp32.exe M N K [iterations]\n";
        return 1;
    }

    int M = std::atoi(argv[1]);
    int N = std::atoi(argv[2]);
    int K = std::atoi(argv[3]);

    int iterations =
        (argc == 5) ? std::atoi(argv[4]) : 100;

    if (M <= 0 || N <= 0 || K <= 0 || iterations <= 0) {
        std::cerr << "Invalid matrix dimensions or iterations.\n";
        return 1;
    }

    size_t sizeA = static_cast<size_t>(M) * K;
    size_t sizeB = static_cast<size_t>(K) * N;
    size_t sizeC = static_cast<size_t>(M) * N;

    std::vector<float> A(sizeA);
    std::vector<float> B(sizeB);
    std::vector<float> C(sizeC, 0.0f);
    std::vector<float> C_ref(sizeC, 0.0f);

    // Same deterministic input generation as K3.
    for (size_t i = 0; i < sizeA; i++) {
        A[i] = (static_cast<int>(i % 13) - 6) * 0.1f;
    }

    for (size_t i = 0; i < sizeB; i++) {
        B[i] = (static_cast<int>(i % 11) - 5) * 0.1f;
    }

    float *d_A = nullptr;
    float *d_B = nullptr;
    float *d_C = nullptr;

    CUDA_CHECK(cudaMalloc(
        &d_A, sizeA * sizeof(float)));

    CUDA_CHECK(cudaMalloc(
        &d_B, sizeB * sizeof(float)));

    CUDA_CHECK(cudaMalloc(
        &d_C, sizeC * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(
        d_A, A.data(), sizeA * sizeof(float),
        cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(
        d_B, B.data(), sizeB * sizeof(float),
        cudaMemcpyHostToDevice));

    // Create cuBLAS handle.
    cublasHandle_t handle;

    CUBLAS_CHECK(cublasCreate(&handle));

    // Explicitly request pedantic FP32 arithmetic.
    // This prevents reduced-precision Tensor Core math
    // from silently changing the L1 FP32 baseline.
    CUBLAS_CHECK(cublasSetMathMode(
        handle, CUBLAS_PEDANTIC_MATH));

    const float alpha = 1.0f;
    const float beta = 0.0f;

    // Row-major conversion:
    //
    // C_row = A_row * B_row
    //
    // Equivalent column-major operation:
    //
    // C_col(N x M) = B_col(N x K) * A_col(K x M)
    //
    // Therefore operands are intentionally reversed.

    auto run_gemm = [&]() -> cublasStatus_t {
        return cublasSgemm(
            handle,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            N, M, K,
            &alpha,
            d_B, N,
            d_A, K,
            &beta,
            d_C, N
        );
    };

    // Warm-up.
    for (int i = 0; i < 10; i++) {
        CUBLAS_CHECK(run_gemm());
    }

    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Measure GPU execution only.
    CUDA_CHECK(cudaEventRecord(start));

    for (int i = 0; i < iterations; i++) {
        CUBLAS_CHECK(run_gemm());
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float totalMs = 0.0f;

    CUDA_CHECK(cudaEventElapsedTime(
        &totalMs, start, stop));

    float avgMs = totalMs / iterations;

    // Copy result back for correctness validation.
    CUDA_CHECK(cudaMemcpy(
        C.data(), d_C, sizeC * sizeof(float),
        cudaMemcpyDeviceToHost));

    cpu_gemm(A, B, C_ref, M, N, K);

    float maxAbsError = 0.0f;
    double squaredErrorSum = 0.0;
    bool finiteResults = true;

    for (size_t i = 0; i < sizeC; i++) {

        if (!std::isfinite(C[i])) {
            finiteResults = false;
            break;
        }

        float error = std::fabs(C[i] - C_ref[i]);

        maxAbsError = std::max(maxAbsError, error);

        squaredErrorSum +=
            static_cast<double>(error) * error;
    }

    double rmsError = finiteResults
        ? std::sqrt(squaredErrorSum / sizeC)
        : std::numeric_limits<double>::infinity();

    double operations =
        2.0 * static_cast<double>(M) * N * K;

    double gflops =
        operations / (avgMs * 1.0e6);

    // Same initial correctness threshold as K3.
    bool passed =
        finiteResults &&
        maxAbsError < 1.0e-3f &&
        std::isfinite(rmsError);

    std::cout << std::fixed << std::setprecision(8);

    std::cout << "\n===== L1 cuBLAS FP32 GEMM =====\n";
    std::cout << "M: " << M << "\n";
    std::cout << "N: " << N << "\n";
    std::cout << "K: " << K << "\n";
    std::cout << "Iterations: " << iterations << "\n";

    std::cout << "Precision: FP32 pedantic\n";

    std::cout << "Average GPU time: "
              << avgMs << " ms\n";

    std::cout << "GFLOPS: "
              << gflops << "\n";

    std::cout << "Max absolute error: "
              << maxAbsError << "\n";

    std::cout << "RMS error: "
              << rmsError << "\n";

    std::cout << "Correctness: "
              << (passed ? "PASS" : "FAIL") << "\n";

    // Cleanup.
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cublasDestroy(handle);

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return passed ? 0 : 1;
}
