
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

__global__ void gemm_k4_tensor_core_tf32_padded(
    const float* A,
    const float* B,
    float* C,
    int M,
    int N,
    int K,
    int paddedN,
    int paddedK
) {
    int row = blockIdx.y * WMMA_M;
    int col = blockIdx.x * WMMA_N;

    wmma::fragment<
        wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K,
        wmma::precision::tf32, wmma::row_major
    > a_frag;

    wmma::fragment<
        wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K,
        wmma::precision::tf32, wmma::row_major
    > b_frag;

    wmma::fragment<
        wmma::accumulator, WMMA_M, WMMA_N, WMMA_K,
        float
    > acc_frag;

    wmma::fill_fragment(acc_frag, 0.0f);

    for (int tileK = 0; tileK < paddedK; tileK += WMMA_K) {
        wmma::load_matrix_sync(
            a_frag,
            A + row * paddedK + tileK,
            paddedK
        );

        wmma::load_matrix_sync(
            b_frag,
            B + tileK * paddedN + col,
            paddedN
        );

        wmma::mma_sync(
            acc_frag, a_frag, b_frag, acc_frag
        );
    }

    // Store to a padded output buffer. Crop on the host.
    wmma::store_matrix_sync(
        C + row * paddedN + col,
        acc_frag,
        paddedN,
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
                sum += A[(size_t)i * K + k] *
                       B[(size_t)k * N + j];
            }

            C[(size_t)i * N + j] = sum;
        }
    }
}

int main(int argc, char** argv) {
    if (argc != 5) {
        printf("Usage: %s M N K iterations\n", argv[0]);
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

    // Pad dimensions to satisfy WMMA tile requirements.
    int paddedM = ((M + WMMA_M - 1) / WMMA_M) * WMMA_M;
    int paddedN = ((N + WMMA_N - 1) / WMMA_N) * WMMA_N;
    int paddedK = ((K + WMMA_K - 1) / WMMA_K) * WMMA_K;

    size_t paddedSizeA = (size_t)paddedM * paddedK;
    size_t paddedSizeB = (size_t)paddedK * paddedN;
    size_t paddedSizeC = (size_t)paddedM * paddedN;

    std::vector<float> h_A((size_t)M * K);
    std::vector<float> h_B((size_t)K * N);
    std::vector<float> h_reference((size_t)M * N);

    std::vector<float> h_paddedA(paddedSizeA, 0.0f);
    std::vector<float> h_paddedB(paddedSizeB, 0.0f);
    std::vector<float> h_paddedC(paddedSizeC, 0.0f);

    std::vector<float> h_C((size_t)M * N);

    // Deterministic original input data.
    for (size_t i = 0; i < h_A.size(); i++) {
        h_A[i] = sinf((float)i * 0.01f) * 0.5f;
    }

    for (size_t i = 0; i < h_B.size(); i++) {
        h_B[i] = cosf((float)i * 0.01f) * 0.5f;
    }

    // Copy original A into padded row-major storage.
    for (int i = 0; i < M; i++) {
        for (int k = 0; k < K; k++) {
            h_paddedA[(size_t)i * paddedK + k] =
                h_A[(size_t)i * K + k];
        }
    }

    // Copy original B into padded row-major storage.
    for (int k = 0; k < K; k++) {
        for (int j = 0; j < N; j++) {
            h_paddedB[(size_t)k * paddedN + j] =
                h_B[(size_t)k * N + j];
        }
    }

    float *d_A = nullptr;
    float *d_B = nullptr;
    float *d_C = nullptr;

    CUDA_CHECK(cudaMalloc(
        &d_A, paddedSizeA * sizeof(float)
    ));
    CUDA_CHECK(cudaMalloc(
        &d_B, paddedSizeB * sizeof(float)
    ));
    CUDA_CHECK(cudaMalloc(
        &d_C, paddedSizeC * sizeof(float)
    ));

    CUDA_CHECK(cudaMemcpy(
        d_A, h_paddedA.data(),
        paddedSizeA * sizeof(float),
        cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemcpy(
        d_B, h_paddedB.data(),
        paddedSizeB * sizeof(float),
        cudaMemcpyHostToDevice
    ));

    dim3 block(32);
    dim3 grid(paddedN / WMMA_N, paddedM / WMMA_M);

    // Warmup.
    for (int i = 0; i < 10; i++) {
        gemm_k4_tensor_core_tf32_padded<<<grid, block>>>(
            d_A, d_B, d_C,
            M, N, K, paddedN, paddedK
        );
    }

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));

    for (int i = 0; i < iterations; i++) {
        gemm_k4_tensor_core_tf32_padded<<<grid, block>>>(
            d_A, d_B, d_C,
            M, N, K, paddedN, paddedK
        );
    }

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float totalMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(
        &totalMs, start, stop
    ));

    float averageMs = totalMs / iterations;

    CUDA_CHECK(cudaMemcpy(
        h_paddedC.data(), d_C,
        paddedSizeC * sizeof(float),
        cudaMemcpyDeviceToHost
    ));

    // Crop the padded output to its original dimensions.
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            h_C[(size_t)i * N + j] =
                h_paddedC[(size_t)i * paddedN + j];
        }
    }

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

    float rmsError = (float)sqrt(
        squaredError / h_C.size()
    );

    double operations = 2.0 * (double)M * N * K;
    double gflops = operations / (averageMs * 1.0e6);

    printf("\n===== K4 PADDED TENSOR CORE TF32 GEMM =====\n");
    printf("Original M: %d\n", M);
    printf("Original N: %d\n", N);
    printf("Original K: %d\n", K);

    printf("Padded M: %d\n", paddedM);
    printf("Padded N: %d\n", paddedN);
    printf("Padded K: %d\n", paddedK);

    printf("Iterations: %d\n", iterations);
    printf("Average GPU time: %.8f ms\n", averageMs);
    printf("GFLOPS: %.4f\n", gflops);

    printf("Max absolute error: %.8f\n", maxError);
    printf("RMS error: %.8f\n", rmsError);

    bool passed = std::isfinite(maxError) &&
                  std::isfinite(rmsError) &&
                  maxError < 0.01f;

    printf("Correctness: %s\n", passed ? "PASS" : "FAIL");

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));

    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
