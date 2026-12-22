/*
 * SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
 *
 * SPDX-License-Identifier: MIT
 */

/* sdsge_linalg kernels at square sizes, single thread. build_linalg.py builds
 * this three ways: shipped thresholds (baseline), every threshold forced to
 * the hand-written loops (sdsge), and every threshold forced to BLAS (blas).
 * Candidate kernels do not dispatch yet; the blas build calls BLAS or LAPACK
 * for them directly, conversions included.
 *
 * Usage: bench_linalg [--batches N] [--target-ns T] [--sizes n,n,...]
 *                     [--panel [--rows r,..] [--inner p,..] [--cols m,..]]
 *                     [kernel ...]
 * Each data line is: kernel, n (or rowsxinnerxcols with --panel), work, output
 * checksum, then the per-call time in ns of each batch. A batch repeats the
 * call for at least T ns. --sizes replaces the square sweep; --panel times the
 * transposed products over the product of rows, inner, and cols instead. The
 * LU and trmm panels read those three as order, repeats against one setup, and
 * right-hand sides. */

#include "sdsge_blas.h"
#include "sdsge_common.h"
#include "sdsge_linalg.h"
#include "sdsge_tune.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
static double now_ns(void) {
  static LARGE_INTEGER freq;
  LARGE_INTEGER t;
  if (!freq.QuadPart)
    QueryPerformanceFrequency(&freq);
  QueryPerformanceCounter(&t);
  return (double)t.QuadPart * 1e9 / (double)freq.QuadPart;
}
#else
#include <time.h>
static double now_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}
#endif

#define MAX_BATCHES 256

static int g_batches = 5;
static double g_target_ns = 2e6;

#define TIME_IT(t, ...)                                                        \
  do {                                                                         \
    long reps_ = 1;                                                            \
    for (;;) {                                                                 \
      double t0_ = now_ns();                                                   \
      for (long r_ = 0; r_ < reps_; ++r_) {                                    \
        __VA_ARGS__;                                                           \
      }                                                                        \
      if (now_ns() - t0_ >= g_target_ns)                                       \
        break;                                                                 \
      reps_ *= 2;                                                              \
    }                                                                          \
    for (int k_ = 0; k_ < g_batches; ++k_) {                                   \
      double t0_ = now_ns();                                                   \
      for (long r_ = 0; r_ < reps_; ++r_) {                                    \
        __VA_ARGS__;                                                           \
      }                                                                        \
      (t)[k_] = (now_ns() - t0_) / (double)reps_;                              \
    }                                                                          \
  } while (0)

typedef struct {
  i64 n;
  lapack_int n32;
  f64 *A, *B, *C, *S, *L, *x, *y; /* S = A A^T + n I is SPD, L its factor */
  f64 *U;         /* L^T, the upper triangle of the same factor */
  f64 *w, *v, *u; /* n*n scratch, n and n*n outputs */
  i64 *piv64;
  lapack_int *piv32;
} bench;

static u64 rng_state;

static f64 uniform(void) {
  rng_state ^= rng_state << 13;
  rng_state ^= rng_state >> 7;
  rng_state ^= rng_state << 17;
  return (f64)(rng_state >> 11) * (2.0 / 9007199254740992.0) - 1.0;
}

/* S and L come from BLAS and LAPACK called directly, not through the
 * threshold-dispatched kernels: every build links the same library and sees
 * the same bits. */
static void bench_init(bench *b, i64 n) {
  const size_t nn = (size_t)(n * n) * sizeof(f64);
  const size_t nv = (size_t)n * sizeof(f64);
  rng_state = 0x9E3779B97F4A7C15ull;
  b->n = n;
  b->n32 = (lapack_int)n;
  b->A = malloc(nn);
  b->B = malloc(nn);
  b->C = malloc(nn);
  b->S = malloc(nn);
  b->L = malloc(nn);
  b->U = malloc(nn);
  b->w = malloc(nn);
  b->u = malloc(nn);
  b->x = malloc(nv);
  b->y = malloc(nv);
  b->v = malloc(nv);
  b->piv64 = malloc((size_t)n * sizeof(i64));
  b->piv32 = malloc((size_t)n * sizeof(lapack_int));
  for (i64 i = 0; i < n * n; ++i) {
    b->A[i] = uniform();
    b->B[i] = uniform();
    b->C[i] = uniform();
  }
  for (i64 i = 0; i < n; ++i) {
    b->x[i] = uniform();
    b->y[i] = uniform();
  }
  sdsgeob_cblas_dsyrk(CblasRowMajor, CblasLower, CblasNoTrans, b->n32, b->n32,
                      1.0, b->A, b->n32, 0.0, b->S, b->n32);
  for (i64 i = 0; i < n; ++i) {
    b->S[i * n + i] += (f64)n;
    for (i64 j = 0; j < i; ++j)
      b->S[j * n + i] = b->S[i * n + j];
  }
  /* Row-major lower is column-major upper: LAPACK runs with uplo 'U'. */
  const char uplo = 'U';
  lapack_int info;
  memcpy(b->L, b->S, nn);
  sdsgeob_dpotrf_(&uplo, &b->n32, b->L, &b->n32, &info, 1);
  for (i64 i = 0; i < n; ++i)
    for (i64 j = i + 1; j < n; ++j)
      b->L[i * n + j] = 0.0;
  for (i64 i = 0; i < n; ++i)
    for (i64 j = 0; j < n; ++j)
      b->U[i * n + j] = j < i ? 0.0 : b->L[j * n + i];
}

static void bench_free(bench *b) {
  free(b->A);
  free(b->B);
  free(b->C);
  free(b->S);
  free(b->L);
  free(b->U);
  free(b->w);
  free(b->u);
  free(b->x);
  free(b->y);
  free(b->v);
  free(b->piv64);
  free(b->piv32);
}

static f64 checksum(const f64 *a, i64 len) {
  f64 s = 0.0;
  for (i64 i = 0; i < len; ++i)
    s += a[i] * (1.0 + (f64)(i % 7) / 7.0);
  return s;
}

static f64 k_matmul(bench *b, f64 *t) {
  const i64 n = b->n;
  TIME_IT(t, sdsge_matmul(b->A, b->B, b->w, n, n, n));
  return checksum(b->w, n * n);
}

static f64 k_matmul_plus_c(bench *b, f64 *t) {
  const i64 n = b->n;
  TIME_IT(t, sdsge_matmul_plus_c(b->A, b->B, b->C, b->w, n, n, n));
  return checksum(b->w, n * n);
}

static f64 k_matmul_acc(bench *b, f64 *t) {
  const i64 n = b->n;
  const size_t nn = (size_t)(n * n) * sizeof(f64);
  TIME_IT(t, memcpy(b->w, b->C, nn);
          sdsge_matmul_acc(b->A, b->B, 1.0, b->w, n, n, n));
  return checksum(b->w, n * n);
}

static f64 k_matmul_atb(bench *b, f64 *t) {
  const i64 n = b->n;
  TIME_IT(t, sdsge_matmul_atb(b->A, b->B, b->w, n, n, n));
  return checksum(b->w, n * n);
}

static f64 k_matmul_abt(bench *b, f64 *t) {
  const i64 n = b->n;
  TIME_IT(t, sdsge_matmul_abt(b->A, b->B, b->w, n, n, n));
  return checksum(b->w, n * n);
}

static f64 k_matmul_abt_plus_c(bench *b, f64 *t) {
  const i64 n = b->n;
  TIME_IT(t, sdsge_matmul_abt_plus_c(b->A, b->B, b->C, b->w, n, n, n));
  return checksum(b->w, n * n);
}

/* The accumulating and in-place kernels restore their operand each call, so
 * every rep and every build computes the same thing. */
static f64 k_matmul_atb_acc(bench *b, f64 *t) {
  const i64 n = b->n;
  const size_t nn = (size_t)(n * n) * sizeof(f64);
  TIME_IT(t, memcpy(b->w, b->C, nn);
          sdsge_matmul_atb_acc(b->A, b->B, -1.0, b->w, n, n, n));
  return checksum(b->w, n * n);
}

static f64 k_matmul_abt_acc(bench *b, f64 *t) {
  const i64 n = b->n;
  const size_t nn = (size_t)(n * n) * sizeof(f64);
  TIME_IT(t, memcpy(b->w, b->C, nn);
          sdsge_matmul_abt_acc(b->A, b->B, -1.0, b->w, n, n, n));
  return checksum(b->w, n * n);
}

static f64 k_trsm_right_lower_t(bench *b, f64 *t) {
  const i64 n = b->n;
  const size_t nn = (size_t)(n * n) * sizeof(f64);
  TIME_IT(t, memcpy(b->w, b->C, nn);
          sdsge_trsm_right_lower_t(b->L, b->w, b->w, n, n));
  return checksum(b->w, n * n);
}

static f64 k_trsm_right_lower(bench *b, f64 *t) {
  const i64 n = b->n;
  TIME_IT(t, sdsge_trsm_right_lower(b->L, b->C, b->w, n, n));
  return checksum(b->w, n * n);
}

static f64 k_trsm_left_lower(bench *b, f64 *t) {
  const i64 n = b->n;
  TIME_IT(t, sdsge_trsm_left_lower(b->L, b->C, b->w, n, n));
  return checksum(b->w, n * n);
}

static f64 k_trsm_left_upper(bench *b, f64 *t) {
  const i64 n = b->n;
  TIME_IT(t, sdsge_trsm_left_upper(b->U, b->C, b->w, n, n));
  return checksum(b->w, n * n);
}

static f64 k_trmm_lower(bench *b, f64 *t) {
  const i64 n = b->n;
  const size_t nn = (size_t)(n * n) * sizeof(f64);
  TIME_IT(t, memcpy(b->w, b->C, nn);
          sdsge_trmm_lower_inplace(b->L, b->w, 0.5, n, n));
  return checksum(b->w, n * n);
}

/* x := alpha * L @ x two ways, since dtrmv carries no alpha: against a scal
 * after it, and against a one-column dtrmm, which does carry one. */
static f64 k_trmv_dtrmv(bench *b, f64 *t) {
  const i64 n = b->n;
  const size_t nv = (size_t)n * sizeof(f64);
#ifdef SDSGE_BENCH_BLAS
  TIME_IT(t, memcpy(b->v, b->y, nv);
          sdsgeob_cblas_dtrmv(CblasRowMajor, CblasLower, CblasNoTrans,
                              CblasNonUnit, b->n32, b->L, b->n32, b->v, 1);
          sdsgeob_cblas_dscal(b->n32, 0.5, b->v, 1));
#else
  TIME_IT(t, memcpy(b->v, b->y, nv);
          sdsge_trmv_lower_inplace(b->L, b->v, 0.5, n));
#endif
  return checksum(b->v, n);
}

static f64 k_trmv_dtrmm(bench *b, f64 *t) {
  const i64 n = b->n;
  const size_t nv = (size_t)n * sizeof(f64);
#ifdef SDSGE_BENCH_BLAS
  TIME_IT(t, memcpy(b->v, b->y, nv); sdsgeob_cblas_dtrmm(
              CblasRowMajor, CblasLeft, CblasLower, CblasNoTrans, CblasNonUnit,
              b->n32, 1, 0.5, b->L, b->n32, b->v, 1));
#else
  TIME_IT(t, memcpy(b->v, b->y, nv);
          sdsge_trmv_lower_inplace(b->L, b->v, 0.5, n));
#endif
  return checksum(b->v, n);
}

static f64 k_syrk_downdate(bench *b, f64 *t) {
  const i64 n = b->n;
  TIME_IT(t, sdsge_syrk_downdate(b->S, b->A, b->w, n, n));
  return checksum(b->w, n * n);
}

static f64 k_matvec(bench *b, f64 *t) {
  const i64 n = b->n;
  TIME_IT(t, sdsge_matvec(b->A, b->x, b->v, n, n));
  return checksum(b->v, n);
}

static f64 k_matvec_plus_vec(bench *b, f64 *t) {
  const i64 n = b->n;
  TIME_IT(t, sdsge_matvec_plus_vec(b->A, b->x, b->y, b->v, n, n));
  return checksum(b->v, n);
}

static f64 k_matvec_atb(bench *b, f64 *t) {
  const i64 n = b->n;
  TIME_IT(t, sdsge_matvec_atb(b->A, b->x, b->v, n, n));
  return checksum(b->v, n);
}

static f64 k_matvec_atb_plus_vec(bench *b, f64 *t) {
  const i64 n = b->n;
  TIME_IT(t, sdsge_matvec_atb_plus_vec(b->A, b->x, b->y, b->v, n, n));
  return checksum(b->v, n);
}

static f64 k_chol(bench *b, f64 *t) {
  const i64 n = b->n;
  TIME_IT(t, sdsge_chol(b->S, 0.0, b->w, n));
  return checksum(b->w, n * n);
}

static f64 k_dot(bench *b, f64 *t) {
  volatile f64 sink = 0.0;
#ifdef SDSGE_BENCH_BLAS
  TIME_IT(t, sink = sdsgeob_cblas_ddot(b->n32, b->x, 1, b->y, 1));
#else
  TIME_IT(t, sink = sdsge_dot(b->x, b->y, b->n));
#endif
  return sink;
}

/* The upper mirror of forward_subst, against dtrsv on the same triangle. No
 * dispatch of its own yet, so the blas column calls BLAS directly. */
static f64 k_backward_subst(bench *b, f64 *t) {
  const i64 n = b->n;
  const size_t nv = (size_t)n * sizeof(f64);
#ifdef SDSGE_BENCH_BLAS
  TIME_IT(t, memcpy(b->v, b->y, nv);
          sdsgeob_cblas_dtrsv(CblasRowMajor, CblasUpper, CblasNoTrans,
                              CblasNonUnit, b->n32, b->U, b->n32, b->v, 1));
#else
  TIME_IT(t, memcpy(b->v, b->y, nv); sdsge_backward_subst(b->U, b->v, b->v, n));
#endif
  return checksum(b->v, n);
}

static f64 k_forward_subst(bench *b, f64 *t) {
  const i64 n = b->n;
  const size_t nv = (size_t)n * sizeof(f64);
#ifdef SDSGE_BENCH_BLAS
  TIME_IT(t, memcpy(b->v, b->y, nv);
          sdsgeob_cblas_dtrsv(CblasRowMajor, CblasLower, CblasNoTrans,
                              CblasNonUnit, b->n32, b->L, b->n32, b->v, 1));
#else
  TIME_IT(t, memcpy(b->v, b->y, nv); sdsge_forward_subst(b->L, b->v, b->v, n));
#endif
  return checksum(b->v, n);
}

/* Row-major lower L is column-major upper: LAPACK runs with uplo 'U'. */
static f64 k_chol_solve(bench *b, f64 *t) {
  const i64 n = b->n;
#ifdef SDSGE_BENCH_BLAS
  const size_t nn = (size_t)(n * n) * sizeof(f64);
  const size_t nv = (size_t)n * sizeof(f64);
  const char uplo = 'U';
  const lapack_int one = 1;
  lapack_int info;
  TIME_IT(t, memcpy(b->w, b->S, nn); memcpy(b->v, b->y, nv);
          sdsgeob_dpotrf_(&uplo, &b->n32, b->w, &b->n32, &info, 1);
          sdsgeob_dpotrs_(&uplo, &b->n32, &one, b->w, &b->n32, b->v, &b->n32,
                          &info, 1));
#else
  TIME_IT(t, sdsge_chol_solve(b->S, b->y, b->v, b->w, n));
#endif
  return checksum(b->v, n);
}

/* The builds leave different factors behind, ours of A and dgetrf's of A^T, so
 * the comparable quantity is log|det| off the diagonal they share. */
static f64 log_abs_det(const f64 *LU, i64 n) {
  f64 s = 0.0;
  for (i64 i = 0; i < n; ++i)
    s += log(fabs(LU[i * n + i]));
  return s;
}

static f64 k_lu_factor(bench *b, f64 *t) {
  const i64 n = b->n;
  const size_t nn = (size_t)(n * n) * sizeof(f64);
  TIME_IT(t, memcpy(b->w, b->A, nn);
          sdsge_lu_factor_inplace(b->w, b->piv64, n));
  return log_abs_det(b->w, n);
}

static f64 k_lu_solve_vec(bench *b, f64 *t) {
  const i64 n = b->n;
  const size_t nn = (size_t)(n * n) * sizeof(f64);
  TIME_IT(t, memcpy(b->w, b->A, nn); sdsge_lu_factor_inplace(b->w, b->piv64, n);
          sdsge_lu_solve_vec(b->w, b->piv64, b->y, b->v, n));
  return checksum(b->v, n);
}

static f64 k_lu_solve_mat(bench *b, f64 *t) {
  const i64 n = b->n;
  const size_t nn = (size_t)(n * n) * sizeof(f64);
  TIME_IT(t, memcpy(b->w, b->A, nn); sdsge_lu_factor_inplace(b->w, b->piv64, n);
          sdsge_lu_solve(b->w, b->piv64, b->B, b->u, n, n));
  return checksum(b->u, n * n);
}

/* A B^T + C where the result is symmetric by construction. Both arms write the
 * compute the lower triangle and mirror it into the upper.
 * Proposed as part of #737. */
static f64 k_matmul_abt_plus_c_sym(bench *b, f64 *t) {
  const i64 n = b->n;
#ifdef SDSGE_BENCH_BLAS
  /* beta = 0 leaves w unread, so C enters in the mirror pass. */
  TIME_IT(
      t, sdsgeob_cblas_dgemmt(CblasRowMajor, CblasLower, CblasNoTrans,
                              CblasTrans, b->n32, b->n32, 1.0, b->A, b->n32,
                              b->B, b->n32, 0.0, b->w, b->n32);
      for (i64 i = 0; i < n; ++i) {
        for (i64 j = 0; j <= i; ++j) {
          const f64 v = b->C[i * n + j] + b->w[i * n + j];
          b->w[i * n + j] = v;
          b->w[j * n + i] = v;
        }
      });
#else
  TIME_IT(
      t, for (i64 i = 0; i < n; ++i) {
        const f64 *Ai = b->A + i * n;
        for (i64 j = 0; j <= i; ++j) {
          const f64 *Bj = b->B + j * n;
          f64 s = 0.0;
          for (i64 k = 0; k < n; ++k)
            s += Ai[k] * Bj[k];
          const f64 v = s + b->C[i * n + j];
          b->w[i * n + j] = v;
          b->w[j * n + i] = v;
        }
      });
#endif
  return checksum(b->w, n * n);
}

/* Both tables name a threshold and carry the value this build resolved it to,
 * from the one token THRESH stringizes. NO_THRESH marks a
 * candidate, which does not dispatch. */
#define THRESH(x) #x, (i64)(x)
#define NO_THRESH NULL, 0

/* work = n^order: the quantity the kernel's threshold compares against. */
typedef struct {
  const char *name;
  int order;
  const char *threshold;
  i64 limit;
  f64 (*run)(bench *, f64 *);
} kernel;

static const kernel KERNELS[] = {
    {"matmul", 3, THRESH(SDSGE_BLAS_GEMM_NN_WORK), k_matmul},
    {"matmul_plus_c", 3, THRESH(SDSGE_BLAS_GEMM_NN_WORK), k_matmul_plus_c},
    {"matmul_acc", 3, THRESH(SDSGE_BLAS_GEMM_NN_WORK), k_matmul_acc},
    {"matmul_atb", 3, THRESH(SDSGE_BLAS_GEMM_TRANS_WORK), k_matmul_atb},
    {"matmul_abt", 3, THRESH(SDSGE_BLAS_GEMM_TRANS_WORK), k_matmul_abt},
    {"matmul_abt_plus_c", 3, THRESH(SDSGE_BLAS_GEMM_TRANS_WORK),
     k_matmul_abt_plus_c},
    {"matmul_atb_acc", 3, THRESH(SDSGE_BLAS_GEMM_TRANS_WORK), k_matmul_atb_acc},
    {"matmul_abt_acc", 3, THRESH(SDSGE_BLAS_GEMM_TRANS_WORK), k_matmul_abt_acc},
    {"trsm_right_lower_t", 3, THRESH(SDSGE_BLAS_TRSM_RIGHT_WORK),
     k_trsm_right_lower_t},
    {"trsm_right_lower", 3, THRESH(SDSGE_BLAS_TRSM_RIGHT_WORK),
     k_trsm_right_lower},
    {"trsm_left_lower", 3, THRESH(SDSGE_BLAS_TRSM_LEFT_WORK),
     k_trsm_left_lower},
    {"trsm_left_upper", 3, THRESH(SDSGE_BLAS_TRSM_LEFT_UPPER_WORK),
     k_trsm_left_upper},
    {"trmm_lower", 3, THRESH(SDSGE_BLAS_TRMM_LEFT_ORDER), k_trmm_lower},
    {"trmv_dtrmv", 2, NO_THRESH, k_trmv_dtrmv},
    {"trmv_dtrmm", 2, NO_THRESH, k_trmv_dtrmm},
    {"syrk_downdate", 3, THRESH(SDSGE_BLAS_SYRK_WORK), k_syrk_downdate},
    {"matvec", 2, THRESH(SDSGE_BLAS_GEMV_N_WORK), k_matvec},
    {"matvec_plus_vec", 2, THRESH(SDSGE_BLAS_GEMV_N_WORK), k_matvec_plus_vec},
    {"matvec_atb", 2, THRESH(SDSGE_BLAS_GEMV_T_WORK), k_matvec_atb},
    {"matvec_atb_plus_vec", 2, THRESH(SDSGE_BLAS_GEMV_T_WORK),
     k_matvec_atb_plus_vec},
    {"chol", 1, THRESH(SDSGE_LAPACK_CHOL_ORDER), k_chol},
    {"dot", 1, NO_THRESH, k_dot},
    {"forward_subst", 2, NO_THRESH, k_forward_subst},
    {"backward_subst", 2, NO_THRESH, k_backward_subst},
    {"chol_solve", 1, NO_THRESH, k_chol_solve},
    {"lu_factor", 1, THRESH(SDSGE_LAPACK_LU_ORDER), k_lu_factor},
    {"lu_solve_vec", 1, THRESH(SDSGE_LAPACK_LU_ORDER), k_lu_solve_vec},
    {"lu_solve_mat", 1, THRESH(SDSGE_LAPACK_LU_ORDER), k_lu_solve_mat},
    {"matmul_abt_plus_c_sym", 3, NO_THRESH, k_matmul_abt_plus_c_sym},
};

#define N_KERNELS (sizeof(KERNELS) / sizeof(KERNELS[0]))

/* Panel shapes: A(rows, inner) @ B(cols, inner)^T, the tall product the
 * time-panel call sites hand the gemm kernels. work = rows * inner * cols. */
typedef struct {
  i64 rows, inner, cols;
  f64 *A, *B, *C, *w;
  f64 *M, *LU; /* rows-by-rows, pristine and working */
  i64 *piv;
  f64 *G; /* gram: C is X(rows, cols), G is cols-by-cols */
  f64 *U; /* rows-by-rows, upper triangular and diagonally dominant */
} panel;

static void panel_init(panel *q, i64 rows, i64 inner, i64 cols) {
  rng_state = 0x9E3779B97F4A7C15ull;
  q->rows = rows;
  q->inner = inner;
  q->cols = cols;
  q->A = malloc((size_t)(rows * inner) * sizeof(f64));
  q->B = malloc((size_t)(cols * inner) * sizeof(f64));
  q->C = malloc((size_t)(rows * cols) * sizeof(f64));
  q->w = malloc((size_t)(rows * cols) * sizeof(f64));
  for (i64 i = 0; i < rows * inner; ++i)
    q->A[i] = uniform();
  for (i64 i = 0; i < cols * inner; ++i)
    q->B[i] = uniform();
  for (i64 i = 0; i < rows * cols; ++i)
    q->C[i] = uniform();
  q->M = malloc((size_t)(rows * rows) * sizeof(f64));
  q->LU = malloc((size_t)(rows * rows) * sizeof(f64));
  q->piv = malloc((size_t)rows * sizeof(i64));
  for (i64 i = 0; i < rows * rows; ++i)
    q->M[i] = uniform();
  q->G = malloc((size_t)(cols * cols) * sizeof(f64));
  q->U = malloc((size_t)(rows * rows) * sizeof(f64));
  for (i64 i = 0; i < rows; ++i) {
    for (i64 j = 0; j < rows; ++j)
      q->U[i * rows + j] = j < i ? 0.0 : uniform();
    q->U[i * rows + i] += (f64)rows;
  }
}

static void panel_free(panel *q) {
  free(q->A);
  free(q->B);
  free(q->C);
  free(q->w);
  free(q->M);
  free(q->LU);
  free(q->piv);
  free(q->G);
  free(q->U);
}

static f64 p_matmul_abt(panel *q, f64 *t) {
  TIME_IT(t, sdsge_matmul_abt(q->A, q->B, q->w, q->rows, q->inner, q->cols));
  return checksum(q->w, q->rows * q->cols);
}

static f64 p_matmul_acc(panel *q, f64 *t) {
  TIME_IT(t,
          sdsge_matmul_acc(q->A, q->B, 1.0, q->w, q->rows, q->inner, q->cols));
  return checksum(q->w, q->rows * q->cols);
}

static f64 p_matmul_abt_acc(panel *q, f64 *t) {
  const size_t nw = (size_t)(q->rows * q->cols) * sizeof(f64);
  TIME_IT(t, memcpy(q->w, q->C, nw); sdsge_matmul_abt_acc(
              q->A, q->B, -1.0, q->w, q->rows, q->inner, q->cols));
  return checksum(q->w, q->rows * q->cols);
}

/* One factorization of M(n,n) against `inner` solves of C(n,m) into w(n,m),
 * the shape the nD callers run. The cost per solve is the slope across inner,
 * which nets the factorization out without reading it off another kernel. */
static void lu_solve_inner(panel *q) {
  for (i64 s = 0; s < q->inner; ++s) {
    sdsge_lu_solve(q->LU, q->piv, q->C, q->w, q->rows, q->cols);
  }
}

static f64 p_lu_solve_mat(panel *q, f64 *t) {
  const i64 n = q->rows;
  const size_t nn = (size_t)(n * n) * sizeof(f64);
  TIME_IT(t, memcpy(q->LU, q->M, nn); sdsge_lu_factor_inplace(q->LU, q->piv, n);
          lu_solve_inner(q));
  return checksum(q->w, n * q->cols);
}

/* `inner` products of M(n,n) against C(n,m) into w(n,m), the shape the
 * unscented cache builds. The cost per product is the slope across inner,
 * which leaves the restore out. */
static void trmm_inner(panel *q) {
  for (i64 s = 0; s < q->inner; ++s) {
    sdsge_trmm_lower_inplace(q->M, q->w, 0.5, q->rows, q->cols);
  }
}

static f64 p_trmm_lower(panel *q, f64 *t) {
  const size_t nw = (size_t)(q->rows * q->cols) * sizeof(f64);
  TIME_IT(t, memcpy(q->w, q->C, nw); trmm_inner(q));
  return checksum(q->w, q->rows * q->cols);
}

/* X is C(rows, cols), so rows is the observation count and cols the predictor
 * count of the regression and diagnostic sites. inner repeats the product
 * against one fixture. */
static void gram_inner(panel *q) {
  for (i64 s = 0; s < q->inner; ++s)
    sdsge_gram(q->C, q->G, q->rows, q->cols);
}

static f64 p_gram(panel *q, f64 *t) {
  TIME_IT(t, gram_inner(q));
  return checksum(q->G, q->cols * q->cols);
}

/* U(rows, rows) against C(rows, cols): rows is the equation count and cols the
 * right-hand sides a Sylvester recursion carries, which is one or two per
 * diagonal block rather than the wide shape the other panels read. inner
 * repeats the solve against one fixture. */
static void trsm_left_upper_inner(panel *q) {
  for (i64 s = 0; s < q->inner; ++s)
    sdsge_trsm_left_upper(q->U, q->C, q->w, q->rows, q->cols);
}

static f64 p_trsm_left_upper(panel *q, f64 *t) {
  TIME_IT(t, trsm_left_upper_inner(q));
  return checksum(q->w, q->rows * q->cols);
}

typedef struct {
  const char *name;
  const char *threshold;
  i64 limit;
  f64 (*run)(panel *, f64 *);
} panel_kernel;

static const panel_kernel PANEL_KERNELS[] = {
    {"matmul_abt", THRESH(SDSGE_BLAS_GEMM_TRANS_WORK), p_matmul_abt},
    {"matmul_abt_acc", THRESH(SDSGE_BLAS_GEMM_TRANS_WORK), p_matmul_abt_acc},
    {"lu_solve_mat", THRESH(SDSGE_LAPACK_LU_ORDER), p_lu_solve_mat},
    {"trmm_lower", THRESH(SDSGE_BLAS_TRMM_LEFT_ORDER), p_trmm_lower},
    {"gram", THRESH(SDSGE_BLAS_GRAM_WORK), p_gram},
    {"trsm_left_upper", THRESH(SDSGE_BLAS_TRSM_LEFT_UPPER_WORK),
     p_trsm_left_upper},
};

#define N_PANEL_KERNELS (sizeof(PANEL_KERNELS) / sizeof(PANEL_KERNELS[0]))

/* Every integer through 10, then about 1.25x: order-3 work steps stay near 2x
 * and odd sizes sample the remainder handling that powers of two skip. */
static const i64 SIZES[] = {1,  2,  3,  4,  5,  6,  7,  8,  9,   10, 13,
                            16, 20, 25, 32, 40, 50, 64, 80, 100, 128};
static const i64 PANEL_ROWS[] = {200, 1000};
static const i64 PANEL_INNER[] = {1, 2, 3, 5, 8};
static const i64 PANEL_COLS[] = {2, 4, 8, 16, 32};

#define MAX_LIST 64

typedef struct {
  i64 v[MAX_LIST];
  size_t n;
} list;

static list list_of(const i64 *v, size_t n) {
  list l;
  memcpy(l.v, v, n * sizeof(i64));
  l.n = n;
  return l;
}

/* Comma-separated positive integers; returns 0 on a malformed or long list.
 */
static int parse_list(const char *s, list *l) {
  char *end;
  l->n = 0;
  while (*s) {
    if (l->n == MAX_LIST)
      return 0;
    l->v[l->n] = strtoll(s, &end, 10);
    if (end == s || l->v[l->n] < 1)
      return 0;
    ++l->n;
    s = *end == ',' ? end + 1 : end;
  }
  return l->n > 0;
}

static void print_samples(const f64 *t) {
  for (int i = 0; i < g_batches; ++i)
    printf("\t%.6g", t[i]);
  printf("\n");
  fflush(stdout);
}

int main(int argc, char **argv) {
  const char *names[N_KERNELS];
  size_t n_names = 0;
  int panel_mode = 0;
  list sizes = list_of(SIZES, sizeof(SIZES) / sizeof(SIZES[0]));
  list rows = list_of(PANEL_ROWS, sizeof(PANEL_ROWS) / sizeof(i64));
  list inner = list_of(PANEL_INNER, sizeof(PANEL_INNER) / sizeof(i64));
  list cols = list_of(PANEL_COLS, sizeof(PANEL_COLS) / sizeof(i64));
  for (int i = 1; i < argc; ++i) {
    const char *a = argv[i];
    list *target = strcmp(a, "--sizes") == 0   ? &sizes
                   : strcmp(a, "--rows") == 0  ? &rows
                   : strcmp(a, "--inner") == 0 ? &inner
                   : strcmp(a, "--cols") == 0  ? &cols
                                               : NULL;
    if (strcmp(a, "--batches") == 0 && i + 1 < argc) {
      g_batches = atoi(argv[++i]);
    } else if (strcmp(a, "--target-ns") == 0 && i + 1 < argc) {
      g_target_ns = atof(argv[++i]);
    } else if (strcmp(a, "--panel") == 0) {
      panel_mode = 1;
    } else if (target != NULL && i + 1 < argc) {
      if (!parse_list(argv[++i], target)) {
        fprintf(stderr, "%s takes up to %d positive integers: %s\n", a,
                MAX_LIST, argv[i]);
        return 2;
      }
    } else if (a[0] == '-' || n_names == N_KERNELS) {
      fprintf(stderr, "unknown argument: %s\n", a);
      return 2;
    } else {
      names[n_names++] = a;
    }
  }
  if (g_batches < 1 || g_batches > MAX_BATCHES || g_target_ns <= 0.0) {
    fprintf(stderr, "batches must be in [1, %d], target-ns positive\n",
            MAX_BATCHES);
    return 2;
  }

  const size_t n_avail = panel_mode ? N_PANEL_KERNELS : N_KERNELS;
  int picked[N_KERNELS] = {0};
  for (size_t j = 0; j < n_names; ++j) {
    size_t k = 0;
    while (k < n_avail && strcmp(names[j], panel_mode ? PANEL_KERNELS[k].name
                                                      : KERNELS[k].name) != 0)
      ++k;
    if (k == n_avail) {
      fprintf(stderr, "unknown %s kernel: %s\n",
              panel_mode ? "panel" : "square", names[j]);
      return 2;
    }
    picked[k] = 1;
  }

  printf("# config %s\n# core %s\n# mode %s\n", sdsgeob_openblas_get_config(),
         sdsgeob_openblas_get_corename(), panel_mode ? "panel" : "square");
  for (size_t k = 0; k < n_avail; ++k) {
    if (n_names && !picked[k])
      continue;
    const char *name = panel_mode ? PANEL_KERNELS[k].name : KERNELS[k].name;
    const char *thr =
        panel_mode ? PANEL_KERNELS[k].threshold : KERNELS[k].threshold;
    const i64 lim = panel_mode ? PANEL_KERNELS[k].limit : KERNELS[k].limit;
    printf("# kernel %s %s %lld\n", name, thr ? thr : "-", (long long)lim);
  }

  f64 t[MAX_BATCHES];
  for (size_t k = 0; k < n_avail; ++k) {
    if (n_names && !picked[k])
      continue;
    if (panel_mode) {
      for (size_t r = 0; r < rows.n; ++r)
        for (size_t p = 0; p < inner.n; ++p)
          for (size_t c = 0; c < cols.n; ++c) {
            panel q;
            panel_init(&q, rows.v[r], inner.v[p], cols.v[c]);
            const f64 check = PANEL_KERNELS[k].run(&q, t);
            printf("%s\t%lldx%lldx%lld\t%lld\t%.17g", PANEL_KERNELS[k].name,
                   (long long)q.rows, (long long)q.inner, (long long)q.cols,
                   (long long)(q.rows * q.inner * q.cols), check);
            print_samples(t);
            panel_free(&q);
          }
      continue;
    }
    for (size_t s = 0; s < sizes.n; ++s) {
      const i64 n = sizes.v[s];
      i64 work = 1;
      for (int o = 0; o < KERNELS[k].order; ++o)
        work *= n;
      bench b;
      bench_init(&b, n);
      const f64 check = KERNELS[k].run(&b, t);
      printf("%s\t%lld\t%lld\t%.17g", KERNELS[k].name, (long long)n,
             (long long)work, check);
      print_samples(t);
      bench_free(&b);
    }
  }
  return 0;
}
