/*
 * SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
 *
 * SPDX-License-Identifier: MIT
 */

#include "second_order.h"
#include "../_common/sdsge_blas.h"   /* dgees */
#include "../_common/sdsge_linalg.h" /* sdsge_matmul, LU */
#include <string.h>                  /* memcpy */

#define SDSGE_SO_LWORK_PER_N 64

/* Second-order perturbation by the chain rule Juillard and Kamenik (2004),
 * with algorithmic references to Dynare's dyn_second_order_solver.m
 *
 * The Hessian `f_xx` spans z = (lag, cur, lead, eps), so the contraction to
 * state space is one product against zx = dz/dx and zu = dz/du. Nothing is
 * folded into a two-date form, which is what lets a variable entering at all
 * three dates carry its own second-order terms.
 *
 * The lag block of the Jacobian never appears in a coefficient: y_{t-1} is the
 * differentiation variable, so its second derivative is zero. It reaches the
 * result only through zx's identity block. */

/* out(n, cl*cr)[i, p*cr + q] = sum_{u,v} f_xx[i,u,v] Zl[u,p] Zr[v,q].
 * `stage` is nz*cr scratch, reused per equation. */
static void sdsge_contract2(const f64 *SDSGE_RESTRICT f_xx,
                            const f64 *SDSGE_RESTRICT zl, const i64 cl,
                            const f64 *SDSGE_RESTRICT zr, const i64 cr,
                            const i64 n, const i64 nz,
                            f64 *SDSGE_RESTRICT stage,
                            f64 *SDSGE_RESTRICT out) {
  for (i64 i = 0; i < n; ++i) {
    const f64 *SDSGE_RESTRICT fi = f_xx + i * nz * nz;
    for (i64 u = 0; u < nz; ++u) {
      for (i64 q = 0; q < cr; ++q) {
        f64 s = 0.0;
        for (i64 v = 0; v < nz; ++v) {
          s += fi[u * nz + v] * zr[v * cr + q];
        }
        stage[u * cr + q] = s;
      }
    }
    for (i64 p = 0; p < cl; ++p) {
      for (i64 q = 0; q < cr; ++q) {
        f64 s = 0.0;
        for (i64 u = 0; u < nz; ++u) {
          s += zl[u * cl + p] * stage[u * cr + q];
        }
        out[i * cl * cr + p * cr + q] = s;
      }
    }
  }
}

/* out(n, cl*cr)[j, p*cr + q] = sum_{k,l} X[j,k,l] L[k,p] R[l,q], the
 * A_times_B_kronecker_C of the .m. */
static void sdsge_kron_right(const f64 *SDSGE_RESTRICT x,
                             const f64 *SDSGE_RESTRICT l_mat, const i64 nl,
                             const i64 cl, const f64 *SDSGE_RESTRICT r_mat,
                             const i64 nr, const i64 cr, const i64 n,
                             f64 *SDSGE_RESTRICT out) {
  for (i64 j = 0; j < n; ++j) {
    const f64 *SDSGE_RESTRICT xj = x + j * nl * nr;
    for (i64 p = 0; p < cl; ++p) {
      for (i64 q = 0; q < cr; ++q) {
        f64 s = 0.0;
        for (i64 k = 0; k < nl; ++k) {
          const f64 lk = l_mat[k * cl + p];
          if (lk == 0.0) {
            continue;
          }
          for (i64 m = 0; m < nr; ++m) {
            s += xj[k * nr + m] * lk * r_mat[m * cr + q];
          }
        }
        out[j * cl * cr + p * cr + q] = s;
      }
    }
  }
}

/* ---- ghxx by the Kronecker-structured Sylvester solve ------------------
 *
 * The block is X + M X (hx (x) hx) = R with M = A^-1 B and R = A^-1 C. Real
 * Schur on both sides, M = U S U^T and hx = Q T Q^T, turns it into
 *
 *     V + S V (T (x) T) = U^T R (Q (x) Q),    V = U^T X (Q (x) Q)
 *
 * which separates over T's diagonal blocks: the column group belonging to
 * blocks J1 and J2 depends only on groups at or after it.
 *
 * S and T are lower quasi-triangular here, and the vector buffers hold U^T and
 * Q^T. Neither leaves this block. The wide arrays are held with the Kronecker
 * index as the row, nxx by n, so a column of V is contiguous for the recursion
 * that walks them.
 */

/* Starts of S's diagonal blocks, 1x1 or 2x2. S is lower, so a superdiagonal
 * entry opens a 2x2: dgees leaves the rest of the upper triangle at zero. */
static i64 sdsge_qt_blocks(const f64 *SDSGE_RESTRICT S, const i64 n,
                           i64 *SDSGE_RESTRICT blk) {
  i64 nb = 0;
  for (i64 i = 0; i < n;) {
    blk[nb++] = i;
    i += (i + 1 < n && S[i * n + i + 1] != 0.0) ? 2 : 1;
  }
  blk[nb] = n;
  return nb;
}

/* The block system at its widest, a 2x2 block of S against w columns, plus its
 * right-hand side and solution held apart: the LU solve may not alias them.
 * The u = v B cache for every row of V follows. */
static inline arena_size sdsge_qt_sylv_group_arena_size(const i64 n,
                                                        const i64 w) {
  const i64 m = 2 * w;
  return make_sizer(m * m + 2 * m + n * w, m);
}

/* Solve V(n,w) + S V B = V for S(n,n) lower quasi-triangular and B(w,w), in
 * place on V. Returns SDSGE_SECOND_ORDER_SINGULAR on failure. */
static i64 sdsge_qt_sylv_group(const f64 *SDSGE_RESTRICT S, const i64 n,
                               const i64 *SDSGE_RESTRICT blk, const i64 nb,
                               const f64 *SDSGE_RESTRICT B, const i64 w,
                               f64 *SDSGE_RESTRICT V, f64 *SDSGE_RESTRICT arena,
                               i64 *SDSGE_RESTRICT iarena) {
  f64 *sys = arena;
  f64 *Ub = arena + 4 * w * w + 4 * w;
  for (i64 b = 0; b < nb; ++b) {
    const i64 i0 = blk[b];
    const i64 p = blk[b + 1] - i0; /* 1 or 2 */
    const i64 m = p * w;
    f64 *SDSGE_RESTRICT rhs = arena + m * m;
    f64 *SDSGE_RESTRICT sol = rhs + m;

    /* rhs: the block's own rows of V, less S's columns ahead of the block
     * against the cached Ub. */
    for (i64 r = 0; r < p; ++r) {
      const f64 *Sr = S + (i0 + r) * n;
      f64 *dst = rhs + r * w;
      for (i64 c = 0; c < w; ++c)
        dst[c] = V[(i0 + r) * w + c];
      for (i64 k = 0; k < i0; ++k) {
        const f64 s = Sr[k];
        if (s == 0.0)
          continue;
        const f64 *uk = Ub + k * w;
        for (i64 c = 0; c < w; ++c)
          dst[c] -= s * uk[c];
      }
    }

    /* (I_m + (S_block (x) B^T)) vec = rhs, with vec taken row-major over (row
     * of the block, column of V). */
    for (i64 r = 0; r < p; ++r) {
      for (i64 c = 0; c < w; ++c) {
        f64 *row = sys + (r * w + c) * m;
        for (i64 k = 0; k < m; ++k)
          row[k] = 0.0;
        row[r * w + c] += 1.0;
        for (i64 r2 = 0; r2 < p; ++r2) {
          const f64 s = S[(i0 + r) * n + i0 + r2];
          if (s == 0.0)
            continue;
          for (i64 c2 = 0; c2 < w; ++c2)
            row[r2 * w + c2] += s * B[c2 * w + c];
        }
      }
    }
    if (sdsge_lu_factor_inplace(sys, iarena, m) != SDSGE_LU_SUCCESS)
      return SDSGE_SECOND_ORDER_SINGULAR;
    sdsge_lu_solve_vec(sys, iarena, rhs, sol, m);

    /* Land the rows and cache u = v B for the rows below. */
    for (i64 r = 0; r < p; ++r) {
      f64 *vr = V + (i0 + r) * w;
      f64 *ur = Ub + (i0 + r) * w;
      for (i64 c = 0; c < w; ++c)
        vr[c] = sol[r * w + c];
      for (i64 c = 0; c < w; ++c) {
        f64 acc = 0.0;
        for (i64 k = 0; k < w; ++k)
          acc += vr[k] * B[k * w + c];
        ur[c] = acc;
      }
    }
  }
  return SDSGE_SECOND_ORDER_OK;
}

static void sdsge_transpose(const f64 *SDSGE_RESTRICT in, const i64 rows,
                            const i64 cols, f64 *SDSGE_RESTRICT out) {
  for (i64 r = 0; r < rows; ++r) {
    for (i64 c = 0; c < cols; ++c) {
      out[c * rows + r] = in[r * cols + c];
    }
  }
}

/* One Kronecker factor of the row index rotated by Q, which dgees left stored
 * transposed. Axis 0 reads the array as nx by nx*n, so the outer factor is a
 * single product; axis 1 runs one product per outer index over nx by n blocks.
 * `tr` applies Q where the default applies Q^T. `out` must not alias `in`. */
static void sdsge_kron2_rotate(const f64 *SDSGE_RESTRICT in,
                               const f64 *SDSGE_RESTRICT Qt, const i64 nx,
                               const i64 n, const int axis, const int tr,
                               f64 *SDSGE_RESTRICT out) {
  if (axis == 0) {
    if (tr)
      sdsge_matmul_atb(Qt, in, out, nx, nx, nx * n);
    else
      sdsge_matmul(Qt, in, out, nx, nx, nx * n);
    return;
  }
  for (i64 a = 0; a < nx; ++a) {
    const f64 *src = in + a * nx * n;
    f64 *dst = out + a * nx * n;
    if (tr) {
      sdsge_matmul_atb(Qt, src, dst, nx, nx, n);
    } else {
      sdsge_matmul(Qt, src, dst, nx, nx, n);
    }
  }
}

/* The already-solved part of S V (T (x) T) for one column group, which the
 * group's own system does not carry. Zout[i1*q + k] is the n-vector sum over i2
 * past the J2 block of V's column (i1,i2) scaled by T[i2][c2+k], built once per
 * J2 pass out of columns that are all finished. What this adds is the J2
 * block's own columns, for the row blocks past J1 only, which the pass has
 * solved by the time it reaches J1. Terms with both indices inside the two
 * blocks are the group's system and stay out. `out` is w n-vectors, row-major
 * over (r, k). S is applied by the caller. */
static void sdsge_kron2_correction(const f64 *SDSGE_RESTRICT T, const i64 nx,
                                   const f64 *SDSGE_RESTRICT V, const i64 n,
                                   const i64 c1, const i64 p, const i64 c2,
                                   const i64 q, const f64 *SDSGE_RESTRICT Zout,
                                   f64 *SDSGE_RESTRICT out) {
  for (i64 e = 0; e < p * q * n; ++e) {
    out[e] = 0.0;
  }
  for (i64 r = 0; r < p; ++r) {
    for (i64 i1 = c1; i1 < nx; ++i1) {
      const f64 t1 = T[i1 * nx + c1 + r];
      if (t1 == 0.0)
        continue;
      for (i64 k = 0; k < q; ++k) {
        f64 *dst = out + (r * q + k) * n;
        const f64 *z = Zout + (i1 * q + k) * n;
        for (i64 e = 0; e < n; ++e) {
          dst[e] += t1 * z[e];
        }
        if (i1 < c1 + p)
          continue;
        for (i64 kk = 0; kk < q; ++kk) {
          const f64 t2 = T[(c2 + kk) * nx + c2 + k];
          if (t2 == 0.0)
            continue;
          const f64 f = t1 * t2;
          const f64 *vc = V + (i1 * nx + c2 + kk) * n;
          for (i64 e = 0; e < n; ++e) {
            dst[e] += f * vc[e];
          }
        }
      }
    }
  }
}

/* The walk's own buffers plus the group solve's, which runs inside it. */
static inline arena_size sdsge_kron2_walk_arena_size(const i64 n,
                                                     const i64 nx) {
  return add_arena(make_sizer(2 * nx * n  /* Zout */
                                  + 9 * n /* corr, Vg, tmp */
                                  + 16,   /* B_g */
                              (n + 1) + (nx + 1) /* block starts */),
                   sdsge_qt_sylv_group_arena_size(n, 4));
}

/* Solve V + S V (T (x) T) = G in place on V, nxx by n with the Kronecker index
 * as the row. J2 and J1 both run descending because T is lower, so a group
 * reads only columns at or after it. */
static i64 sdsge_kron2_walk(const f64 *SDSGE_RESTRICT S,
                            const f64 *SDSGE_RESTRICT T, const i64 n,
                            const i64 nx, f64 *SDSGE_RESTRICT V,
                            f64 *SDSGE_RESTRICT arena,
                            i64 *SDSGE_RESTRICT iarena) {
  f64 *p = arena;
  f64 *SDSGE_RESTRICT Zout = p;
  p += 2 * nx * n;
  f64 *SDSGE_RESTRICT corr = p;
  p += 4 * n;
  f64 *SDSGE_RESTRICT Vg = p;
  p += 4 * n;
  f64 *SDSGE_RESTRICT tmp = p;
  p += n;
  f64 *SDSGE_RESTRICT Bg = p;
  p += 16;
  f64 *SDSGE_RESTRICT small = p;
  i64 *SDSGE_RESTRICT sblk = iarena;
  i64 *SDSGE_RESTRICT tblk = sblk + n + 1;
  i64 *SDSGE_RESTRICT gpiv = tblk + nx + 1;
  const i64 nsb = sdsge_qt_blocks(S, n, sblk);
  const i64 ntb = sdsge_qt_blocks(T, nx, tblk);

  for (i64 b2 = ntb - 1; b2 >= 0; --b2) {
    const i64 c2 = tblk[b2];
    const i64 q = tblk[b2 + 1] - c2;

    for (i64 e = 0; e < nx * q * n; ++e) {
      Zout[e] = 0.0;
    }
    for (i64 i1 = 0; i1 < nx; ++i1) {
      for (i64 i2 = c2 + q; i2 < nx; ++i2) {
        const f64 *vc = V + (i1 * nx + i2) * n;
        for (i64 k = 0; k < q; ++k) {
          const f64 t2 = T[i2 * nx + c2 + k];
          if (t2 == 0.0)
            continue;
          f64 *dst = Zout + (i1 * q + k) * n;
          for (i64 e = 0; e < n; ++e) {
            dst[e] += t2 * vc[e];
          }
        }
      }
    }

    for (i64 b1 = ntb - 1; b1 >= 0; --b1) {
      const i64 c1 = tblk[b1];
      const i64 pb = tblk[b1 + 1] - c1;
      const i64 w = pb * q;

      sdsge_kron2_correction(T, nx, V, n, c1, pb, c2, q, Zout, corr);

      /* rhs into Vg(n, w), row-major: the group's columns less S times the
       * correction. */
      for (i64 r = 0; r < pb; ++r) {
        for (i64 k = 0; k < q; ++k) {
          const i64 g = r * q + k;
          sdsge_matvec(S, corr + g * n, tmp, n, n);
          const f64 *gc = V + ((c1 + r) * nx + c2 + k) * n;
          for (i64 i = 0; i < n; ++i)
            Vg[i * w + g] = gc[i] - tmp[i];
        }
      }

      /* B_g[(r',k'),(r,k)] = T[c1+r'][c1+r] T[c2+k'][c2+k]. */
      for (i64 r2 = 0; r2 < pb; ++r2) {
        for (i64 k2 = 0; k2 < q; ++k2) {
          for (i64 r = 0; r < pb; ++r) {
            for (i64 k = 0; k < q; ++k) {
              Bg[(r2 * q + k2) * w + r * q + k] =
                  T[(c1 + r2) * nx + c1 + r] * T[(c2 + k2) * nx + c2 + k];
            }
          }
        }
      }
      const i64 rc =
          sdsge_qt_sylv_group(S, n, sblk, nsb, Bg, w, Vg, small, gpiv);
      if (rc != SDSGE_SECOND_ORDER_OK)
        return rc;

      for (i64 r = 0; r < pb; ++r) {
        for (i64 k = 0; k < q; ++k) {
          f64 *dst = V + ((c1 + r) * nx + c2 + k) * n;
          for (i64 i = 0; i < n; ++i) {
            dst[i] = Vg[i * w + r * q + k];
          }
        }
      }
    }
  }
  return SDSGE_SECOND_ORDER_OK;
}

/* S, T and their vectors live for the whole call. The dgees workspace is dead
 * once both are factored, so V takes its place; stage is idle while the walk
 * runs, so the walk's arena takes stage's. */
static inline arena_size sdsge_kron2_arena_size(const i64 n, const i64 nx) {
  const i64 nxx = nx * nx;
  const i64 mx = n > nx ? n : nx;
  const arena_size dgees = make_sizer((2 + SDSGE_SO_LWORK_PER_N) * mx, 0);
  const arena_size after =
      add_arena(make_sizer(nxx * n, 0) /* V */,
                sdsge_max_arena(make_sizer(nxx * n, 0) /* stage */,
                                sdsge_kron2_walk_arena_size(n, nx)));
  return add_arena(make_sizer(2 * n * n + 2 * nxx, 0) /* S, U^T, T, Q^T */,
                   sdsge_max_arena(dgees, after));
}

/* X + M X (hx (x) hx) = R, with M = A^-1 B off the factorization the caller
 * already holds and R = A^-1 C. Writes X(n, nx*nx) row-major. `piv` must not
 * share `iarena`'s span: the walk carves its block starts and pivots there. */
static i64 sdsge_sylvester_kron2(const f64 *SDSGE_RESTRICT lu,
                                 const i64 *SDSGE_RESTRICT piv,
                                 const f64 *SDSGE_RESTRICT bmat,
                                 const f64 *SDSGE_RESTRICT hx,
                                 const f64 *SDSGE_RESTRICT C, const i64 n,
                                 const i64 nx, f64 *SDSGE_RESTRICT X,
                                 f64 *SDSGE_RESTRICT arena,
                                 i64 *SDSGE_RESTRICT iarena) {
  const i64 nxx = nx * nx;
  const i64 mx = n > nx ? n : nx;
  f64 *S = arena;
  f64 *Ut = S + n * n;
  f64 *T = Ut + n * n;
  f64 *Qt = T + nxx;
  f64 *V = Qt + nxx;
  f64 *wr = Qt + nxx;
  f64 *wi = wr + mx;
  f64 *dwork = wi + mx;
  f64 *stage = V + nxx * n;

  const char jobvs = 'V', sort = 'N';
  const int n32 = (int)n, nx32 = (int)nx;
  int sdim = 0, info = 0;

  /* M = A^-1 B, overwritten by its Schur form. dgees is column-major, so what
   * comes back viewed row-major is the transpose: S lower quasi-triangular and
   * the vector buffer holding U^T. Both stay inside this routine. */
  sdsge_lu_solve(lu, piv, bmat, S, n, n);
  const int lwork_n = (int)(SDSGE_SO_LWORK_PER_N * n);
  sdsgeob_dgees_(&jobvs, &sort, NULL, &n32, S, &n32, &sdim, wr, wi, Ut, &n32,
                 dwork, &lwork_n, NULL, &info, 1, 1);
  if (info != 0)
    return SDSGE_SECOND_ORDER_SCHUR;

  memcpy(T, hx, (size_t)nxx * sizeof(f64));
  const int lwork_x = (int)(SDSGE_SO_LWORK_PER_N * nx);
  sdsgeob_dgees_(&jobvs, &sort, NULL, &nx32, T, &nx32, &sdim, wr, wi, Qt, &nx32,
                 dwork, &lwork_x, NULL, &info, 1, 1);
  if (info != 0)
    return SDSGE_SECOND_ORDER_SCHUR;

  /* R = A^-1 C, then G = U^T R (Q (x) Q), held with the Kronecker index as the
   * row so a column is a contiguous n-vector for the walk below. */
  sdsge_lu_solve(lu, piv, C, V, n, nxx);
  sdsge_transpose(V, n, nxx, stage);
  sdsge_matmul_abt(stage, Ut, V, nxx, n, n);
  sdsge_kron2_rotate(V, Qt, nx, n, 0, 0, stage);
  sdsge_kron2_rotate(stage, Qt, nx, n, 1, 0, V);

  const i64 rc = sdsge_kron2_walk(S, T, n, nx, V, stage, iarena);
  if (rc != SDSGE_SECOND_ORDER_OK)
    return rc;

  /* X = U V (Q (x) Q)^T, back to n by nxx. */
  sdsge_kron2_rotate(V, Qt, nx, n, 1, 1, stage);
  sdsge_kron2_rotate(stage, Qt, nx, n, 0, 1, V);
  sdsge_matmul(V, Ut, stage, nxx, n, n);
  sdsge_transpose(stage, nxx, n, X);
  return SDSGE_SECOND_ORDER_OK;
}

arena_size sdsge_second_order_arena_size(const i64 n, const i64 nx,
                                         const i64 ne) {
  const i64 nz = 3 * n + ne;
  const i64 nxx = nx * nx, nxu = nx * ne, nuu = ne * ne;
  const i64 wide =
      nxx > nxu ? (nxx > nuu ? nxx : nuu) : (nxu > nuu ? nxu : nuu);
  const arena_size own = make_sizer(n * nx             /* ghx */
                                        + 2 * n * n    /* A, Bm */
                                        + n * n        /* LU copy */
                                        + nz * nx      /* zx */
                                        + 2 * nz * ne  /* zu, zlead */
                                        + n * nx       /* n-by-nx staging */
                                        + nz * wide    /* contraction stage */
                                        + 3 * n * wide /* rhs, kron, sol */
                                        + n * nxx      /* ghxx */
                                        + n * nuu      /* ghuu */
                                        + n,           /* ghs2 */
                                    n /* A's pivots */);
  return add_arena(own, sdsge_kron2_arena_size(n, nx));
}

i64 sdsge_second_order(
    const f64 *SDSGE_RESTRICT a, const f64 *SDSGE_RESTRICT b,
    const f64 *SDSGE_RESTRICT f_xx, const f64 *SDSGE_RESTRICT gx,
    const f64 *SDSGE_RESTRICT hx, const f64 *SDSGE_RESTRICT bu,
    const f64 *SDSGE_RESTRICT q, const i64 n, const i64 nx, const i64 ne,
    f64 *SDSGE_RESTRICT gxx, f64 *SDSGE_RESTRICT hxx, f64 *SDSGE_RESTRICT gxu,
    f64 *SDSGE_RESTRICT hxu, f64 *SDSGE_RESTRICT guu, f64 *SDSGE_RESTRICT huu,
    f64 *SDSGE_RESTRICT gss, f64 *SDSGE_RESTRICT hss, f64 *SDSGE_RESTRICT arena,
    i64 *SDSGE_RESTRICT iarena) {
  const i64 ny = n - nx;
  const i64 nz = 3 * n + ne;
  const i64 nxx = nx * nx, nxu = nx * ne, nuu = ne * ne;
  const i64 wide =
      nxx > nxu ? (nxx > nuu ? nxx : nuu) : (nxu > nuu ? nxu : nuu);
  const i64 lag = 0, cur = n, lead = 2 * n, eps = 3 * n;
  /* The state rows of the impact, which is where a shock has to land to move
   * anything forward. Row-major puts them at the head of bu. */
  const f64 *bx = bu;

  f64 *SDSGE_RESTRICT p = arena;
  f64 *SDSGE_RESTRICT ghx = p;
  p += n * nx;
  f64 *SDSGE_RESTRICT amat = p;
  p += n * n;
  f64 *SDSGE_RESTRICT bmat = p;
  p += n * n;
  f64 *SDSGE_RESTRICT lu = p;
  p += n * n;
  f64 *SDSGE_RESTRICT zx = p;
  p += nz * nx;
  f64 *SDSGE_RESTRICT zu = p;
  p += nz * ne;
  f64 *SDSGE_RESTRICT zlead = p;
  p += nz * ne;
  f64 *SDSGE_RESTRICT nnx = p;
  p += n * nx;
  f64 *SDSGE_RESTRICT stage = p;
  p += nz * wide;
  f64 *SDSGE_RESTRICT rhs = p;
  p += n * wide;
  f64 *SDSGE_RESTRICT kron = p;
  p += n * wide;
  f64 *SDSGE_RESTRICT sol = p;
  p += n * wide;
  f64 *SDSGE_RESTRICT ghxx = p;
  p += n * nxx;
  f64 *SDSGE_RESTRICT ghuu = p;
  p += n * nuu;
  f64 *SDSGE_RESTRICT ghs2 = p;
  p += n;

  /* ghx stacked over the canonical order: the states lead, so hx sits on top of
   * gx and the two are contiguous views of one policy. */
  for (i64 i = 0; i < nx * nx; ++i) {
    ghx[i] = hx[i];
  }
  for (i64 i = 0; i < ny * nx; ++i) {
    ghx[nx * nx + i] = gx[i];
  }

  /* A = dF/dy_t, with the lead's own state dependence folded into the state
   * columns; B = dF/dy_{t+1}. klein_preproc negates the cur sweep. */
  for (i64 i = 0; i < n * n; ++i) {
    amat[i] = -b[i];
    bmat[i] = a[i];
  }
  sdsge_matmul(a, ghx, nnx, n, n, nx);
  for (i64 i = 0; i < n; ++i) {
    for (i64 j = 0; j < nx; ++j) {
      amat[i * n + j] += nnx[i * nx + j];
    }
  }

  /* zx = dz/dx: the lag block is the state selection, the current block the
   * rule, the lead block the rule applied twice, and the innovations do not
   * move with the state. */
  for (i64 i = 0; i < nz * nx; ++i) {
    zx[i] = 0.0;
  }
  for (i64 i = 0; i < nx; ++i) {
    zx[(lag + i) * nx + i] = 1.0;
  }
  for (i64 i = 0; i < n; ++i) {
    for (i64 j = 0; j < nx; ++j) {
      zx[(cur + i) * nx + j] = ghx[i * nx + j];
    }
  }
  sdsge_matmul(ghx, hx, nnx, n, nx, nx);
  for (i64 i = 0; i < n; ++i) {
    for (i64 j = 0; j < nx; ++j) {
      zx[(lead + i) * nx + j] = nnx[i * nx + j];
    }
  }

  /* zu = dz/du: nothing lagged moves, the current block is the impact, the lead
   * block carries it forward, and the innovation block is the identity. */
  for (i64 i = 0; i < nz * ne; ++i) {
    zu[i] = 0.0;
    zlead[i] = 0.0;
  }
  for (i64 i = 0; i < n; ++i) {
    for (i64 j = 0; j < ne; ++j) {
      zu[(cur + i) * ne + j] = bu[i * ne + j];
      zlead[(lead + i) * ne + j] = bu[i * ne + j];
    }
  }
  sdsge_matmul(ghx, bx, rhs, n, nx, ne); /* ghx @ bx, staged in rhs */
  for (i64 i = 0; i < n; ++i) {
    for (i64 j = 0; j < ne; ++j) {
      zu[(lead + i) * ne + j] = rhs[i * ne + j];
    }
  }
  for (i64 i = 0; i < ne; ++i) {
    zu[(eps + i) * ne + i] = 1.0;
  }

  /* A is the coefficient of every block, so it factors once. */
  for (i64 i = 0; i < n * n; ++i) {
    lu[i] = amat[i];
  }
  if (sdsge_lu_factor_inplace(lu, iarena, n) != SDSGE_LU_SUCCESS) {
    return SDSGE_SECOND_ORDER_SINGULAR;
  }

  /* --- ghxx: A X + B X (hx (x) hx) = -f_xx (zx (x) zx) ---------------------
   */
  sdsge_contract2(f_xx, zx, nx, zx, nx, n, nz, stage, rhs);
  for (i64 i = 0; i < n * nxx; ++i) {
    rhs[i] = -rhs[i];
  }
  const i64 rc = sdsge_sylvester_kron2(lu, iarena, bmat, hx, rhs, n, nx, ghxx,
                                       p, iarena + n);
  if (rc != SDSGE_SECOND_ORDER_OK) {
    return rc;
  }

  /* --- ghxu: A X = -f_xx (zx (x) zu) - B ghxx (hx (x) bu) ----------------- */
  sdsge_contract2(f_xx, zx, nx, zu, ne, n, nz, stage, rhs);
  sdsge_kron_right(ghxx, hx, nx, nx, bx, nx, ne, n, kron);
  for (i64 i = 0; i < n; ++i) {
    for (i64 col = 0; col < nxu; ++col) {
      f64 s = 0.0;
      for (i64 j = 0; j < n; ++j) {
        s += bmat[i * n + j] * kron[j * nxu + col];
      }
      rhs[i * nxu + col] = -rhs[i * nxu + col] - s;
    }
  }
  sdsge_lu_solve(lu, iarena, rhs, sol, n, nxu);
  for (i64 i = 0; i < nx * nxu; ++i) {
    hxu[i] = sol[i];
  }
  for (i64 i = 0; i < ny * nxu; ++i) {
    gxu[i] = sol[nx * nxu + i];
  }

  /* --- ghuu: A X = -f_xx (zu (x) zu) - B ghxx (bu (x) bu) ----------------- */
  sdsge_contract2(f_xx, zu, ne, zu, ne, n, nz, stage, rhs);
  sdsge_kron_right(ghxx, bx, nx, ne, bx, nx, ne, n, kron);
  for (i64 i = 0; i < n; ++i) {
    for (i64 col = 0; col < nuu; ++col) {
      f64 s = 0.0;
      for (i64 j = 0; j < n; ++j) {
        s += bmat[i * n + j] * kron[j * nuu + col];
      }
      rhs[i * nuu + col] = -rhs[i * nuu + col] - s;
    }
  }
  sdsge_lu_solve(lu, iarena, rhs, sol, n, nuu);
  for (i64 i = 0; i < n * nuu; ++i) {
    ghuu[i] = sol[i];
  }
  for (i64 i = 0; i < nx * nuu; ++i) {
    huu[i] = sol[i];
  }
  for (i64 i = 0; i < ny * nuu; ++i) {
    guu[i] = sol[nx * nuu + i];
  }

  /* --- ghs2: (A + B) X = -(B ghuu + f_xx (zlead (x) zlead)) vec(Q) ---------
   * The risk correction is the only block that reads the covariance rather than
   * its factor, and only the lead block of the Hessian enters: the term is the
   * expectation of next period's innovation. */
  sdsge_contract2(f_xx, zlead, ne, zlead, ne, n, nz, stage, kron);
  for (i64 i = 0; i < n; ++i) {
    f64 acc = 0.0;
    for (i64 col = 0; col < nuu; ++col) {
      f64 s = kron[i * nuu + col];
      for (i64 j = 0; j < n; ++j) {
        s += bmat[i * n + j] * ghuu[j * nuu + col];
      }
      acc += s * q[col];
    }
    rhs[i] = -acc;
  }
  for (i64 i = 0; i < n * n; ++i) {
    lu[i] = amat[i] + bmat[i];
  }
  if (sdsge_lu_factor_inplace(lu, iarena, n) != SDSGE_LU_SUCCESS) {
    return SDSGE_SECOND_ORDER_RISK;
  }
  sdsge_lu_solve_vec(lu, iarena, rhs, ghs2, n);
  for (i64 i = 0; i < nx; ++i) {
    hss[i] = ghs2[i];
  }
  for (i64 i = 0; i < ny; ++i) {
    gss[i] = ghs2[nx + i];
  }

  /* The split is a row cut at n_state: the states lead the canonical order. */
  for (i64 i = 0; i < nx * nxx; ++i) {
    hxx[i] = ghxx[i];
  }
  for (i64 i = 0; i < ny * nxx; ++i) {
    gxx[i] = ghxx[nx * nxx + i];
  }
  return SDSGE_SECOND_ORDER_OK;
}
