
#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <algorithm>

#define TILE_M 16
#define TILE_N 32
#define TILE_K 16

#define CUDA_CHECK(call)                                      \
    do {                                                      \
        cudaError_t err = (call);                             \
        if (err != cudaSuccess) {                             \
            std::cerr << "CUDA error: "                       \
                      << cudaGetErrorString(err) << '\n';     \
            return 1;                                         \
        }                                                     \
    } while (0)

// K3 Optimization 2:
// Register-tiled FP32 GEMM with vectorized B loading.
// Each thread computes two adjacent output columns.
// B is loaded using float2 when alignment and bounds permit.
// C[M x N] = A[M x K] * B[K x N]
// Row-major matrices.

__global__ void gemm_k3_vectorized_b_load(
    const float* A,
    const float* B,
    float* C,
    int M,
    int N,
    int K)
{
    __shared__ float As[TILE_M][TILE_K];
    __shared__ float Bs[TILE_K][TILE_N];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int row = blockIdx.y * TILE_M + ty;
    int col = blockIdx.x * TILE_N + tx * 2;

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    int numTiles = (K + TILE_K - 1) / TILE_K;

    for (int t = 0; t < numTiles; t++) {

        int aCol = t * TILE_K + tx;
        int bRow = t * TILE_K + ty;

        // Load A cooperatively.
        if (row < M && aCol < K) {
            As[ty][tx] = A[row * K + aCol];
        }
        else {
            As[ty][tx] = 0.0f;
        }

        // Vectorized B loading using float2.
        size_t bIndex =
            static_cast<size_t>(bRow) * N + col;

        if (bRow < K &&
            col + 1 < N &&
            (bIndex % 2 == 0)) {

            const float2* B_vector =
                reinterpret_cast<const float2*>(
                    &B[bIndex]
                );

            float2 values = *B_vector;

            Bs[ty][tx * 2] = values.x;
            Bs[ty][tx * 2 + 1] = values.y;
        }
        else {

            // Safe scalar fallback.
            Bs[ty][tx * 2] =
                (bRow < K && col < N)
                ? B[bIndex] : 0.0f;

            Bs[ty][tx * 2 + 1] =
                (bRow < K && col + 1 < N)
                ? B[bIndex + 1] : 0.0f;
        }

        __syncthreads();

        // Reuse A value for two output accumulators.
        #pragma unroll
        for (int k = 0; k < TILE_K; k++) {

            float aValue = As[ty][k];

            sum0 += aValue * Bs[k][tx * 2];
            sum1 += aValue * Bs[k][tx * 2 + 1];
        }

        __syncthreads();
    }

    // Store two output elements.
    if (row < M && col < N) {
        C[row * N + col] = sum0;
    }

    if (row < M && col + 1 < N) {
        C[row * N + col + 1] = sum1;
    }
}

// CPU reference implementation.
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
            << "Usage: gemm_k3_vectorized_b_load_fp32.exe M N K [iterations]\n";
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

    for (size_t i = 0; i < sizeA; i++) {
        A[i] = (static_cast<int>(i % 13) - 6) * 0.1f;
    }

    for (size_t i = 0; i < sizeB; i++) {
        B[i] = (static_cast<int>(i % 11) - 5) * 0.1f;
    }

    float *d_A = nullptr;
    float *d_B = nullptr;
    float *d_C = nullptr;

    CUDA_CHECK(cudaMalloc(&d_A, sizeA * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, sizeB * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C, sizeC * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(
        d_A, A.data(), sizeA * sizeof(float),
        cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(
        d_B, B.data(), sizeB * sizeof(float),
        cudaMemcpyHostToDevice));

    dim3 threads(16, 16);

    dim3 blocks(
        (N + TILE_N - 1) / TILE_N,
        (M + TILE_M - 1) / TILE_M
    );

    // Warm-up.
    for (int i = 0; i < 10; i++) {
        gemm_k3_vectorized_b_load<<<blocks, threads>>>(
            d_A, d_B, d_C, M, N, K);
    }

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));

    for (int i = 0; i < iterations; i++) {
        gemm_k3_vectorized_b_load<<<blocks, threads>>>(
            d_A, d_B, d_C, M, N, K);
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());

    float totalMs = 0.0f;

    CUDA_CHECK(cudaEventElapsedTime(
        &totalMs, start, stop));

    float avgMs = totalMs / iterations;

    CUDA_CHECK(cudaMemcpy(
        C.data(), d_C, sizeC * sizeof(float),
        cudaMemcpyDeviceToHost));

    cpu_gemm(A, B, C_ref, M, N, K);

    float maxAbsError = 0.0f;
    double squaredErrorSum = 0.0;

    for (size_t i = 0; i < sizeC; i++) {

        float error = std::fabs(C[i] - C_ref[i]);

        maxAbsError = std::max(maxAbsError, error);

        squaredErrorSum +=
            static_cast<double>(error) * error;
    }

    double rmsError =
        std::sqrt(squaredErrorSum / sizeC);

    double operations =
        2.0 * M * N * K;

    double gflops =
        operations / (avgMs * 1.0e6);

    bool passed = maxAbsError < 1.0e-3f;

    std::cout << std::fixed << std::setprecision(8);

    std::cout << "\n===== K3 VECTORIZED-B-LOAD FP32 GEMM =====\n";
    std::cout << "M: " << M << "\n";
    std::cout << "N: " << N << "\n";
    std::cout << "K: " << K << "\n";
    std::cout << "Iterations: " << iterations << "\n";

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

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return passed ? 0 : 1;
}
