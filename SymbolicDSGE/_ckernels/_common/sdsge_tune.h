/*
 * SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
 *
 * SPDX-License-Identifier: MIT
 */
#ifndef SDSGE_TUNE_H
#define SDSGE_TUNE_H
#include <stdint.h>

/* Architecture dependent threshold macro. */
#if defined(__x86_64__) || defined(_M_X64)
#define SDSGE_TUNE(x86, arm) x86
#else
#define SDSGE_TUNE(x86, arm) arm
#endif
/* Smallest problem handed to BLAS or LAPACK per kernel type.
 * Tuning on x86_64 and ARM via `benchmarks/linalg/` from repo root.*/

#ifndef SDSGE_BLAS_GEMM_NN_WORK
#define SDSGE_BLAS_GEMM_NN_WORK 216
#endif
#ifndef SDSGE_BLAS_TRSM_RIGHT_WORK
#define SDSGE_BLAS_TRSM_RIGHT_WORK 512
#endif
#ifndef SDSGE_BLAS_GEMM_TRANS_WORK
#define SDSGE_BLAS_GEMM_TRANS_WORK SDSGE_TUNE(512, 216)
#endif
#ifndef SDSGE_BLAS_GEMV_N_WORK
#define SDSGE_BLAS_GEMV_N_WORK SDSGE_TUNE(576, INT64_MAX)
#endif
#ifndef SDSGE_BLAS_GEMV_T_WORK
#define SDSGE_BLAS_GEMV_T_WORK SDSGE_TUNE(256, INT64_MAX)
#endif
#ifndef SDSGE_BLAS_TRSM_LEFT_WORK
#define SDSGE_BLAS_TRSM_LEFT_WORK SDSGE_TUNE(4096, 32768)
#endif
/* ARM is measured up to order 320 and 40 columns on N1 BLAS agains N1 native.
 * x86_64 is unmeasured but doesn't take INT64_MAX because it is likely to
 * crossover much earlier than ARM suggests. At baseline x86_64 has no AVX and
 * no FMA, BLAS gets both from DYNAMIC_ARCH. Native x86_64 is handicapped before
 * the function is called. */
#ifndef SDSGE_BLAS_TRSM_LEFT_UPPER_WORK
#define SDSGE_BLAS_TRSM_LEFT_UPPER_WORK SDSGE_TUNE(4096, INT64_MAX)
#endif
#ifndef SDSGE_BLAS_TRMM_LEFT_ORDER
#define SDSGE_BLAS_TRMM_LEFT_ORDER SDSGE_TUNE(INT64_MAX, 32)
#endif
#ifndef SDSGE_BLAS_SYRK_WORK
#define SDSGE_BLAS_SYRK_WORK SDSGE_TUNE(13824, 32768)
#endif
#ifndef SDSGE_BLAS_GRAM_WORK
#define SDSGE_BLAS_GRAM_WORK SDSGE_TUNE(INT64_MAX, 64)
#endif
/* The nD LU solve, on n^3 / m^2 rather than a work product: more right-hand
 * sides measured in favor of loops and more rows in favor of the blocked
 * kernels. Compared by dividing because x86_64 sets INT64_MAX (it is unmeasured
 * as of now). */
#ifndef SDSGE_BLAS_LU_TRSM_RATIO
#define SDSGE_BLAS_LU_TRSM_RATIO SDSGE_TUNE(INT64_MAX, 32)
#endif
#ifndef SDSGE_LAPACK_LU_ORDER
#define SDSGE_LAPACK_LU_ORDER SDSGE_TUNE(INT64_MAX, 64)
#endif
#ifndef SDSGE_LAPACK_CHOL_ORDER
#define SDSGE_LAPACK_CHOL_ORDER SDSGE_TUNE(25, 13)
#endif

#endif // !SDSGE_TUNE_H
