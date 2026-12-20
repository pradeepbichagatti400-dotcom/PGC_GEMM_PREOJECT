
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/layout/matrix.h"

// ============================================================
// L2: CUTLASS FP32 SIMT GEMM
// Architecture: NVIDIA SM120
// CUTLASS version: 4.8.1
// Matrix layout: Row-major
// ============================================================

using CutlassGemm = cutlass::gemm::device::Gemm<
    float,
    cutlass::layout::RowMajor,
    float,
    cutlass::layout::RowMajor,
    float,
    cutlass::layout::RowMajor,
    float,
    cutlass::arch::OpClassSimt,
    cutlass::arch::Sm120
>;

#define CUDA_CHECK(call)                                                \
    do {                                                                \
        cudaError_t error = (call);                                     \
        if (error != cudaSuccess) {                                     \
            std::cerr << "CUDA error: " << cudaGetErrorString(error)   \
                      << " at line " << __LINE__ << std::endl;          \
            std::exit(EXIT_FAILURE);                                    \
        }                                                               \
    } while (0)

// ------------------------------------------------------------
// CPU reference GEMM
// C[M x N] = A[M x K] * B[K x N]
// ------------------------------------------------------------

void cpu_reference_gemm(
    const std::vector<float>& A,
    const std::vector<float>& B,
    std::vector<float>& C,
    int M,
    int N,
    int K
) {
    std::fill(C.begin(), C.end(), 0.0f);

    for (int row = 0; row < M; ++row) {
        for (int col = 0; col < N; ++col) {
            float sum = 0.0f;

            for (int k = 0; k < K; ++k) {
                sum += A[row * K + k] * B[k * N + col];
            }

            C[row * N + col] = sum;
        }
    }
}

// ------------------------------------------------------------
// Main
// ------------------------------------------------------------

int main(int argc, char* argv[]) {

    if (argc != 5) {
        std::cerr
            << "Usage: gemm_l2_cutlass_fp32.exe M N K iterations\n";
        return EXIT_FAILURE;
    }

    const int M = std::atoi(argv[1]);
    const int N = std::atoi(argv[2]);
    const int K = std::atoi(argv[3]);
    const int iterations = std::atoi(argv[4]);

    if (M <= 0 || N <= 0 || K <= 0 || iterations <= 0) {
        std::cerr << "Error: M, N, K and iterations must be positive.\n";
        return EXIT_FAILURE;
    }

    const size_t sizeA = static_cast<size_t>(M) * K;
    const size_t sizeB = static_cast<size_t>(K) * N;
    const size_t sizeC = static_cast<size_t>(M) * N;

    // --------------------------------------------------------
    // Initialize deterministic FP32 input matrices
    // Same input pattern used by the other GEMM implementations
    // --------------------------------------------------------

    std::vector<float> h_A(sizeA);
    std::vector<float> h_B(sizeB);
    std::vector<float> h_C(sizeC, 0.0f);
    std::vector<float> h_reference(sizeC, 0.0f);

    for (size_t i = 0; i < sizeA; ++i) {
        h_A[i] =
            (static_cast<int>(i % 13) - 6) * 0.1f;
    }

    for (size_t i = 0; i < sizeB; ++i) {
        h_B[i] =
            (static_cast<int>(i % 11) - 5) * 0.1f;
    }

    // --------------------------------------------------------
    // Allocate GPU memory
    // --------------------------------------------------------

    float* d_A = nullptr;
    float* d_B = nullptr;
    float* d_C = nullptr;
    void* workspace = nullptr;

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&d_A),
        sizeA * sizeof(float)));

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&d_B),
        sizeB * sizeof(float)));

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&d_C),
        sizeC * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(
        d_A, h_A.data(), sizeA * sizeof(float),
        cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(
        d_B, h_B.data(), sizeB * sizeof(float),
        cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemset(
        d_C, 0, sizeC * sizeof(float)));

    // --------------------------------------------------------
    // Configure CUTLASS GEMM
    // --------------------------------------------------------

    CutlassGemm gemm_operator;

    typename CutlassGemm::Arguments arguments(
        {M, N, K},
        {d_A, K},
        {d_B, N},
        {d_C, N},
        {d_C, N},
        {1.0f, 0.0f}
    );

    cutlass::Status status =
        CutlassGemm::can_implement(arguments);

    if (status != cutlass::Status::kSuccess) {
        std::cerr << "CUTLASS can_implement failed. Status: "
                  << static_cast<int>(status) << std::endl;
        return EXIT_FAILURE;
    }

    const size_t workspace_size =
        CutlassGemm::get_workspace_size(arguments);

    if (workspace_size > 0) {
        CUDA_CHECK(cudaMalloc(&workspace, workspace_size));
    }

    status = gemm_operator.initialize(arguments, workspace);

    if (status != cutlass::Status::kSuccess) {
        std::cerr << "CUTLASS initialization failed. Status: "
                  << static_cast<int>(status) << std::endl;
        return EXIT_FAILURE;
    }

    // --------------------------------------------------------
    // Warm-up executions
    // --------------------------------------------------------

    const int warmup_iterations = 10;

    for (int i = 0; i < warmup_iterations; ++i) {
        status = gemm_operator();

        if (status != cutlass::Status::kSuccess) {
            std::cerr << "CUTLASS warm-up failed. Status: "
                      << static_cast<int>(status) << std::endl;
            return EXIT_FAILURE;
        }
    }

    CUDA_CHECK(cudaDeviceSynchronize());

    // --------------------------------------------------------
    // GPU execution timing
    // --------------------------------------------------------

    cudaEvent_t start_event;
    cudaEvent_t stop_event;

    CUDA_CHECK(cudaEventCreate(&start_event));
    CUDA_CHECK(cudaEventCreate(&stop_event));

    CUDA_CHECK(cudaEventRecord(start_event));

    for (int i = 0; i < iterations; ++i) {
        status = gemm_operator();

        if (status != cutlass::Status::kSuccess) {
            std::cerr << "CUTLASS execution failed. Status: "
                      << static_cast<int>(status) << std::endl;
            return EXIT_FAILURE;
        }
    }

    CUDA_CHECK(cudaEventRecord(stop_event));
    CUDA_CHECK(cudaEventSynchronize(stop_event));

    float total_gpu_time_ms = 0.0f;

    CUDA_CHECK(cudaEventElapsedTime(
        &total_gpu_time_ms,
        start_event,
        stop_event));

    const double average_gpu_time_ms =
        static_cast<double>(total_gpu_time_ms) / iterations;

    const double total_operations =
        2.0 * static_cast<double>(M) * N * K;

    const double gflops =
        total_operations / (average_gpu_time_ms * 1.0e6);

    // --------------------------------------------------------
    // Copy result from GPU
    // --------------------------------------------------------

    CUDA_CHECK(cudaMemcpy(
        h_C.data(),
        d_C,
        sizeC * sizeof(float),
        cudaMemcpyDeviceToHost));

    // --------------------------------------------------------
    // CPU reference and numerical accuracy
    // --------------------------------------------------------

    cpu_reference_gemm(
        h_A,
        h_B,
        h_reference,
        M,
        N,
        K);

    double max_absolute_error = 0.0;
    double sum_squared_error = 0.0;
    bool finite_output = true;

    for (size_t i = 0; i < sizeC; ++i) {

        if (!std::isfinite(h_C[i])) {
            finite_output = false;
            break;
        }

        const double difference =
            static_cast<double>(h_C[i]) -
            static_cast<double>(h_reference[i]);

        const double absolute_error = std::abs(difference);

        max_absolute_error =
            std::max(max_absolute_error, absolute_error);

        sum_squared_error += difference * difference;
    }

    double rms_error =
        std::numeric_limits<double>::infinity();

    if (finite_output) {
        rms_error = std::sqrt(sum_squared_error / sizeC);
    }

    const bool correctness_passed =
        finite_output &&
        std::isfinite(max_absolute_error) &&
        std::isfinite(rms_error) &&
        max_absolute_error < 1.0e-3;

    // --------------------------------------------------------
    // Results
    // --------------------------------------------------------

    std::cout << "\n===== L2 CUTLASS FP32 GEMM =====\n";

    std::cout << "M: " << M << "\n";
    std::cout << "N: " << N << "\n";
    std::cout << "K: " << K << "\n";
    std::cout << "Iterations: " << iterations << "\n";

    std::cout << "Average GPU time: "
              << average_gpu_time_ms << " ms\n";

    std::cout << "GFLOPS: "
              << gflops << "\n";

    std::cout << "Max absolute error: "
              << max_absolute_error << "\n";

    std::cout << "RMS error: "
              << rms_error << "\n";

    std::cout << "Correctness: "
              << (correctness_passed ? "PASS" : "FAIL")
              << "\n";

    // --------------------------------------------------------
    // Cleanup
    // --------------------------------------------------------

    CUDA_CHECK(cudaEventDestroy(start_event));
    CUDA_CHECK(cudaEventDestroy(stop_event));

    if (workspace != nullptr) {
        CUDA_CHECK(cudaFree(workspace));
    }

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));

    return correctness_passed
        ? EXIT_SUCCESS
        : EXIT_FAILURE;
}
