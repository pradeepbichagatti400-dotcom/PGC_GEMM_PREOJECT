
#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <iomanip>

#define CUDA_CHECK(call)                                      \
    do {                                                      \
        cudaError_t err = (call);                             \
        if (err != cudaSuccess) {                             \
            std::cerr << "CUDA Error: "                       \
                      << cudaGetErrorString(err) << '\n';     \
            return 1;                                         \
        }                                                     \
    } while (0)

// K1: Naive FP32 GEMM
// C[M x N] = A[M x K] * B[K x N]

__global__ void gemm_naive(
    const float* A,
    const float* B,
    float* C,
    int M, int N, int K)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;

        for (int k = 0; k < K; k++) {
            sum += A[row * K + k] * B[k * N + col];
        }

        C[row * N + col] = sum;
    }
}

// Independent CPU reference
void cpu_gemm(
    const std::vector<float>& A,
    const std::vector<float>& B,
    std::vector<float>& C,
    int M, int N, int K)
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

int main(int argc, char** argv)
{
    int M = 256;
    int N = 256;
    int K = 256;
    int iterations = 100;

    if (argc >= 4) {
        M = std::atoi(argv[1]);
        N = std::atoi(argv[2]);
        K = std::atoi(argv[3]);
    }

    if (argc >= 5) {
        iterations = std::atoi(argv[4]);
    }

    if (M <= 0 || N <= 0 || K <= 0 || iterations <= 0) {
        std::cerr << "Invalid dimensions or iteration count.\n";
        return 1;
    }

    std::cout << "====================================\n";
    std::cout << " K1: NAIVE FP32 CUDA GEMM\n";
    std::cout << "====================================\n";

    std::cout << "M = " << M
              << ", N = " << N
              << ", K = " << K << '\n';

    std::cout << "Iterations = " << iterations << '\n';

    size_t sizeA = static_cast<size_t>(M) * K;
    size_t sizeB = static_cast<size_t>(K) * N;
    size_t sizeC = static_cast<size_t>(M) * N;

    std::vector<float> A(sizeA);
    std::vector<float> B(sizeB);
    std::vector<float> C(sizeC);
    std::vector<float> reference(sizeC);

    for (size_t i = 0; i < sizeA; i++)
        A[i] = (static_cast<int>(i % 13) - 6) * 0.1f;

    for (size_t i = 0; i < sizeB; i++)
        B[i] = (static_cast<int>(i % 11) - 5) * 0.1f;

    cpu_gemm(A, B, reference, M, N, K);

    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;

    CUDA_CHECK(cudaMalloc(&d_A, sizeA * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, sizeB * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C, sizeC * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(
        d_A, A.data(), sizeA * sizeof(float),
        cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(
        d_B, B.data(), sizeB * sizeof(float),
        cudaMemcpyHostToDevice));

    dim3 block(16, 16);
    dim3 grid(
        (N + block.x - 1) / block.x,
        (M + block.y - 1) / block.y
    );

    for (int i = 0; i < 10; i++) {
        gemm_naive<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    }

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));

    for (int i = 0; i < iterations; i++) {
        gemm_naive<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    }

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float total_ms = 0.0f;

    CUDA_CHECK(cudaEventElapsedTime(
        &total_ms, start, stop));

    float avg_ms = total_ms / iterations;

    CUDA_CHECK(cudaMemcpy(
        C.data(), d_C, sizeC * sizeof(float),
        cudaMemcpyDeviceToHost));

    float max_abs_error = 0.0f;
    double sum_squared_error = 0.0;

    for (size_t i = 0; i < sizeC; i++) {
        float error = std::fabs(C[i] - reference[i]);

        max_abs_error = std::max(max_abs_error, error);
        sum_squared_error +=
            static_cast<double>(error) * error;
    }

    double rms_error =
        std::sqrt(sum_squared_error / sizeC);

    double gflops =
        (2.0 * M * N * K) / (avg_ms * 1.0e6);

    std::cout << std::fixed << std::setprecision(8);

    std::cout << "\n--- RESULTS ---\n";
    std::cout << "Average GPU time: "
              << avg_ms << " ms\n";

    std::cout << "GFLOPS: "
              << gflops << '\n';

    std::cout << "Max absolute error: "
              << max_abs_error << '\n';

    std::cout << "RMS error: "
              << rms_error << '\n';

    std::cout << "Correctness: "
              << (max_abs_error < 1e-3f ? "PASS" : "FAIL")
              << '\n';

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return max_abs_error < 1e-3f ? 0 : 2;
}
