/*
 * SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
 *
 * SPDX-License-Identifier: MIT
 */

#include "sdsge_complex.h"

/* Scalar c128 arithmetic is now defined `static inline` in sdsge_complex.h. */

void c128_matmul(const c128 *SDSGE_RESTRICT A, const c128 *SDSGE_RESTRICT B,
                 const i64 m, const i64 n, const i64 p,
                 c128 *SDSGE_RESTRICT out) {
  /* GEMM row-major */

  for (i64 i = 0; i < m; ++i) {
    for (i64 j = 0; j < p; ++j) {
      c128 sum = c128_make(0.0, 0.0);

      for (i64 k = 0; k < n; ++k) {
        sum = c128_add(sum, c128_mul(A[i * n + k], B[k * p + j]));
      }
      out[i * p + j] = sum;
    }
  }
}
