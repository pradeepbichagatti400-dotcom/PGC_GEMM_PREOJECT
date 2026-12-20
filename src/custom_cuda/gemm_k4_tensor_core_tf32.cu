
#include <cuda_runtime.h>
#include <mma.h>

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>

using namespace nvcuda;

#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 8

#define CUDA_CHECK(call)                                      \
do {                                                         \
    cudaError_t err = call;                                  \
    if (err != cudaSuccess) {                                \
        fprintf(stderr, "CUDA error: %s\n",                   \
                cudaGetErrorString(err));                    \
        exit(EXIT_FAILURE);                                  \
    }                                                        \
} while (0)

__global__ void gemm_k4_tensor_core_tf32(
    const float* A,
    const float* B,
    float* C,
    int M,
    int N,
    int K
) {
    int warpM = blockIdx.y;
    int warpN = blockIdx.x;

    int lane = threadIdx.x;

    if (lane >= 32) return;

    int row = warpM * WMMA_M;
    int col = warpN * WMMA_N;

    wmma::fragment<
        wmma::matrix_a,
        WMMA_M,
        WMMA_N,
        WMMA_K,
        wmma::precision::tf32,
        wmma::row_major
    > a_frag;

    wmma::fragment<
        wmma::matrix_b,
        WMMA_M,
        WMMA_N,
        WMMA_K,
        wmma::precision::tf32,
        wmma::row_major
    > b_frag;

    wmma::fragment<
        wmma::accumulator,
        WMMA_M,
        WMMA_N,
        WMMA_K,
        float
    > acc_frag;

    wmma::fill_fragment(acc_frag, 0.0f);

    for (int tileK = 0; tileK < K; tileK += WMMA_K) {

        wmma::load_matrix_sync(
            a_frag,
            A + row * K + tileK,
            K
        );

        wmma::load_matrix_sync(
            b_frag,
            B + tileK * N + col,
            N
        );

        wmma::mma_sync(
            acc_frag,
            a_frag,
            b_frag,
            acc_frag
        );
    }

    wmma::store_matrix_sync(
        C + row * N + col,
        acc_frag,
        N,
        wmma::mem_row_major
    );
}

void cpu_reference(
    const std::vector<float>& A,
    const std::vector<float>& B,
    std::vector<float>& C,
    int M,
    int N,
    int K
) {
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

int main(int argc, char** argv) {

    if (argc != 5) {
        printf(
            "Usage: %s M N K iterations\n",
            argv[0]
        );
        return EXIT_FAILURE;
    }

    int M = atoi(argv[1]);
    int N = atoi(argv[2]);
    int K = atoi(argv[3]);
    int iterations = atoi(argv[4]);

    if (M <= 0 || N <= 0 || K <= 0 || iterations <= 0) {
        printf("Invalid matrix dimensions or iterations.\n");
        return EXIT_FAILURE;
    }

    // WMMA tile and alignment requirements.
    if (M % WMMA_M != 0 ||
        N % WMMA_N != 0 ||
        K % WMMA_K != 0) {
        printf(
            "Dimensions must satisfy M %% 16 == 0, "
            "N %% 16 == 0, K %% 8 == 0.\n"
        );
        return EXIT_FAILURE;
    }

    size_t sizeA = (size_t)M * K * sizeof(float);
    size_t sizeB = (size_t)K * N * sizeof(float);
    size_t sizeC = (size_t)M * N * sizeof(float);

    std::vector<float> h_A((size_t)M * K);
    std::vector<float> h_B((size_t)K * N);
    std::vector<float> h_C((size_t)M * N);
    std::vector<float> h_reference((size_t)M * N);

    // Deterministic input data.
    for (size_t i = 0; i < h_A.size(); i++) {
        h_A[i] = sinf((float)i * 0.01f) * 0.5f;
    }

    for (size_t i = 0; i < h_B.size(); i++) {
        h_B[i] = cosf((float)i * 0.01f) * 0.5f;
    }

    float *d_A = nullptr;
    float *d_B = nullptr;
    float *d_C = nullptr;

    CUDA_CHECK(cudaMalloc(&d_A, sizeA));
    CUDA_CHECK(cudaMalloc(&d_B, sizeB));
    CUDA_CHECK(cudaMalloc(&d_C, sizeC));

    CUDA_CHECK(cudaMemcpy(
        d_A, h_A.data(), sizeA, cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemcpy(
        d_B, h_B.data(), sizeB, cudaMemcpyHostToDevice
    ));

    dim3 block(32);
    dim3 grid(N / WMMA_N, M / WMMA_M);

    // Warmup.
    for (int i = 0; i < 10; i++) {
        gemm_k4_tensor_core_tf32<<<grid, block>>>(
            d_A, d_B, d_C, M, N, K
        );
    }

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));

    for (int i = 0; i < iterations; i++) {
        gemm_k4_tensor_core_tf32<<<grid, block>>>(
            d_A, d_B, d_C, M, N, K
        );
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float totalMs = 0.0f;

    CUDA_CHECK(cudaEventElapsedTime(
        &totalMs, start, stop
    ));

    float averageMs = totalMs / iterations;

    CUDA_CHECK(cudaMemcpy(
        h_C.data(), d_C, sizeC, cudaMemcpyDeviceToHost
    ));

    cpu_reference(
        h_A, h_B, h_reference, M, N, K
    );

    float maxError = 0.0f;
    double squaredError = 0.0;

    for (size_t i = 0; i < h_C.size(); i++) {

        float error = fabsf(h_C[i] - h_reference[i]);

        maxError = std::max(maxError, error);
        squaredError += (double)error * error;
    }

    float rmsError = sqrt(
        squaredError / h_C.size()
    );

    double operations =
        2.0 * (double)M * N * K;

    double gflops =
        operations / (averageMs * 1.0e6);

    printf("\n===== K4 TENSOR CORE TF32 GEMM =====\n");
    printf("M: %d\n", M);
    printf("N: %d\n", N);
    printf("K: %d\n", K);
    printf("Iterations: %d\n", iterations);

    printf("Average GPU time: %.8f ms\n", averageMs);
    printf("GFLOPS: %.4f\n", gflops);

    printf("Max absolute error: %.8f\n", maxError);
    printf("RMS error: %.8f\n", rmsError);

    // Initial diagnostic threshold; validation will assess
    // accuracy across the full workload set.
    if (maxError < 0.01f) {
        printf("Correctness: PASS\n");
    } else {
        printf("Correctness: FAIL\n");
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));

    return (maxError < 0.01f)
        ? EXIT_SUCCESS
        : EXIT_FAILURE;
}
