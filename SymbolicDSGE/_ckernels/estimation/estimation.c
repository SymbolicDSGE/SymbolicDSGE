/*
 * SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
 *
 * SPDX-License-Identifier: MIT
 */

#include "estimation.h"
#include "../_common/sdsge_common.h"
#include "../_common/sdsge_complex.h"
#include "../core/klein_classify.h"
#include "../core/klein_solve.h"
#include "../kalman/extended.h"
#include "../kalman/kalman.h"
#include "../kalman/linear.h"
#include "../kalman/unscented.h"
#include "../optim/lbfgsb.h"
#include "../optim/nelder_mead.h"
#include "../optim/optim.h"
#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Direct includes for the primitives used here (native-include hygiene). */
#include "../_common/sdsge_linalg.h" /* sdsge_chol_upper, sdsge_matmul_abt */
#include "prior_program.h"           /* sdsge_transform_inverse_and_logjac,
                              sdsge_transform_jac_sgn,
                              sdsge_corr_entries_from_unconstrained */
#include "../_common/sdsge_common.h" /* arena_size, sdsge_max_arena, add_arena,
                                        max_i64, max_f64 */

/* sdsge_classify outcomes. */
#define SDSGE_SOLVE_OK 0
#define SDSGE_SOLVE_BK                                                         \
  1 /* stab != 0 or QZ breakdown; caller counts a BK violation */
#define SDSGE_SOLVE_INFEASIBLE                                                 \
  2 /* the draw has no solution to filter; sentinel, not a BK count */

void sdsge_lk_max_dims(const sdsge_cov_spec *qspec, const sdsge_cov_spec *rspec,
                       i64 *lmax, i64 *kmax) {
  *lmax = 0;
  *kmax = 0;
  const sdsge_cov_spec *specs[2] = {qspec, rspec};
  for (int sp = 0; sp < 2; ++sp) {
    if (!sdsge_spec_has_block(specs[sp])) {
      continue;
    }
    *lmax = max_i64(*lmax, specs[sp]->block_theta_len);
    *kmax = max_i64(*kmax, specs[sp]->K);
  }
}

/* theta -> params fill. params is in calib_params order and is the residual
 * argument vector directly (no gather). Non-estimated slots never move across
 * evals, so they are seeded once here; the per-eval fill touches only the
 * estimated entries. */

void sdsge_init_params(f64 *SDSGE_RESTRICT params,
                       const f64 *SDSGE_RESTRICT base_params, i64 n_par) {
  for (i64 i = 0; i < n_par; ++i) {
    params[i] = base_params[i];
  }
}

static inline void sdsge_fill_params(sdsge_obj_common *base,
                                     const f64 *SDSGE_RESTRICT theta) {
  sdsge_prior_tables *pr = &base->prior;
  sdsge_param_map *pmap = &base->pmap;
  f64 x, logjac;
  i64 len;
  for (i64 i = 0; i < pr->n_theta; ++i) {
    len = sdsge_block_run_len(pr, i);
    if (len) {
      i += len - 1; // skip the block fill
      continue;
    }
    sdsge_transform_inverse_and_logjac(
        pr->transform_codes[i],
        &pr->transform_params[i * SDSGE_N_TRANSFORM_PARAMS], theta[i], &x,
        &logjac);
    base->params[pmap->param_slot[i]] = x;
  }
}

static inline void sdsge_scatter_block_corr(sdsge_obj_common *base,
                                            const sdsge_cov_build *cb) {
  const sdsge_cov_spec *spec = &cb->spec;
  if (!sdsge_spec_has_block(spec)) {
    return;
  }
  const i64 K = spec->K;
  const i64 *slot = base->pmap.param_slot + spec->block_theta_off;

  i64 m = 0;
  for (i64 i = 0; i < K; ++i) {
    for (i64 j = 0; j < i; ++j) {
      f64 s = 0.0;
      for (i64 c = 0; c <= j; ++c) {
        s += cb->corr[i * K + c] * cb->corr[j * K + c];
      }
      base->params[slot[m++]] = s;
    }
  }
}

/* corr(K*K) := I, then off-diagonal pairs corr[i,j]=corr[j,i]=params[slot]. */
static inline void sdsge_assemble_corr(const i64 *SDSGE_RESTRICT pair_i,
                                       const i64 *SDSGE_RESTRICT pair_j,
                                       const i64 *SDSGE_RESTRICT pair_slot,
                                       i64 n_pairs,
                                       const f64 *SDSGE_RESTRICT params, i64 K,
                                       f64 *SDSGE_RESTRICT corr) {
  for (i64 r = 0; r < K; ++r) {
    for (i64 c = 0; c < K; ++c) {
      corr[r * K + c] = (r == c) ? 1.0 : 0.0;
    }
  }
  for (i64 p = 0; p < n_pairs; ++p) {
    const i64 i = pair_i[p];
    const i64 j = pair_j[p];
    const f64 v = params[pair_slot[p]];
    corr[i * K + j] = v;
    corr[j * K + i] = v;
  }
}

/* out(K*K) := outer(std, std) * corr, with std[k] = params[std_slots[k]]. */
static inline void sdsge_cov_from_std_corr(const i64 *SDSGE_RESTRICT std_slots,
                                           const f64 *SDSGE_RESTRICT params,
                                           const f64 *SDSGE_RESTRICT corr,
                                           i64 K, f64 *SDSGE_RESTRICT out) {
  for (i64 i = 0; i < K; ++i) {
    const f64 si = params[std_slots[i]];
    for (i64 j = 0; j < K; ++j) {
      const f64 sj = params[std_slots[j]];
      out[i * K + j] = si * sj * corr[i * K + j];
    }
  }
}

/* Build one covariance (Q or R) into the `out` slot on the build context.
 * std scratch is K, corr is K * K */
static inline void sdsge_build_cov(const sdsge_cov_build *cb,
                                   const f64 *SDSGE_RESTRICT theta,
                                   const f64 *SDSGE_RESTRICT params) {
  const sdsge_cov_spec *spec = &cb->spec;
  if (spec->is_constant) {
    return;
  }
  const i64 K = spec->K;
  if (spec->corr_from_block) {
    for (i64 k = 0; k < K; ++k) {
      cb->std[k] = params[spec->std_slots[k]];
    }
    sdsge_cov_from_unconstrained(theta + spec->block_theta_off, cb->std, K,
                                 cb->corr, cb->out);
  } else {
    sdsge_assemble_corr(spec->pair_i, spec->pair_j, spec->pair_slot,
                        spec->n_pairs, params, K, cb->corr);
    sdsge_cov_from_std_corr(spec->std_slots, params, cb->corr, K, cb->out);
  }
}

static inline void sdsge_fill_at_theta(sdsge_obj_common *base,
                                       const f64 *SDSGE_RESTRICT theta) {
  sdsge_fill_params(base, theta);
  sdsge_build_cov(&base->q, theta, base->params);
  sdsge_build_cov(&base->r, theta, base->params);
  sdsge_scatter_block_corr(base, &base->q);
  sdsge_scatter_block_corr(base, &base->r);
}

/* Estimation's reading of a core solve verdict: every way the pencil half can
 * fail leaves f/p/stab unusable, and so does a nonzero stab, so all of them
 * reject the draw as a Blanchard-Kahn violation. A missing steady state, an
 * allocation failure and a second-order breakdown make the draw infeasible
 * rather than indeterminate, so none of them are counted as violations. */
static inline int sdsge_classify(const i64 rc, const i64 stab) {
  switch (rc) {
  case SDSGE_KLEIN_SOLVE_OK:
    return (stab != 0) ? SDSGE_SOLVE_BK : SDSGE_SOLVE_OK;
  case SDSGE_KLEIN_SOLVE_QZ:
  case SDSGE_KLEIN_SOLVE_SHOCK_SINGULAR:
  case SDSGE_KLEIN_SOLVE_NO_STATES:
  case SDSGE_KLEIN_RANK_FAIL:
  case SDSGE_KLEIN_INFINITE_ROOT:
  case SDSGE_KLEIN_NO_STABLE_SOLUTION:
    return SDSGE_SOLVE_BK;
  default:
    return SDSGE_SOLVE_INFEASIBLE;
  }
}

static inline int sdsge_solve1_run(klein_spec *sp, sdsge_solve1 *out,
                                   f64 *arena, i64 *iarena) {
  const i64 rc = sdsge_klein_solve1(sp, out, arena, iarena);
  return sdsge_classify(rc, out->stab);
}

static inline int sdsge_solve2_run(sgu_klein_spec *sp, sdsge_solve1 *out1,
                                   sdsge_solve2 *out2, f64 *arena,
                                   i64 *iarena) {
  const i64 rc = sdsge_sgu_klein_solve2(sp, out1, out2, arena, iarena);
  return sdsge_classify(rc, out1->stab);
}

/* Whether a stationary covariance exists: every state root, the leading
 * n_pred + n_both slots of `eig`, lies below 1 - tol. */
static inline int sdsge_states_stationary(const sdsge_solve1 *out,
                                          const i64 n_state) {
  const f64 r = 1.0 - SDSGE_CLASSIFICATION_TOL;
  const f64 rr = r * r;
  for (i64 i = 0; i < n_state; ++i) {
    if (c128_abs2(out->eig[i]) >= rr) {
      return 0;
    }
  }
  return 1;
}

/* Fold the log-prior into a computed loglik. Non-finite loglik or logprior ->
 * the -inf sentinel; has_priors == 0 returns loglik as-is. */
static inline f64 sdsge_add_lp(const sdsge_obj_common *b,
                               const f64 *SDSGE_RESTRICT theta, f64 ll,
                               int has_priors) {
  if (!isfinite(ll)) {
    return -INFINITY;
  }
  if (!has_priors) {
    return ll;
  }
  const sdsge_prior_tables *pr = &b->prior;
  const f64 lp = sdsge_logprior_program((f64 *)theta, pr);
  if (!isfinite(lp)) {
    return -INFINITY;
  }
  return ll + lp;
}

/* Public: the log-prior alone at a theta (e.g. x_best), from the packed tables.
 * No filter. 0 when the run carries no prior (MLE). */
f64 sdsge_logprior_at(const sdsge_obj_common *SDSGE_RESTRICT base,
                      const f64 *SDSGE_RESTRICT theta) {
  const sdsge_prior_tables *pr = &base->prior;
  if (!pr->has_prior) {
    return 0.0;
  }
  return sdsge_logprior_program((f64 *)theta, pr);
}

/* Per-mode objective arena: the solve, the filter, and the P0 derivation run in
 * sequence off one buffer, so the need is their componentwise max. */
arena_size sdsge_linear_obj_arena_size(i64 n_var, i64 n_state, i64 n_ctrl,
                                       i64 n_par, i64 n_exog, i64 n_obs,
                                       i64 nd) {
  return sdsge_max_arena(
      sdsge_max_arena(sdsge_klein_solve1_arena_size(n_var, n_state, n_ctrl,
                                                    n_par, n_exog, nd),
                      kf_arena_size(n_var, n_obs, n_exog)),
      kf_stationary_covariance_arena_size(n_var, n_exog));
}

arena_size sdsge_extended_obj_arena_size(i64 n_var, i64 n_state, i64 n_ctrl,
                                         i64 n_par, i64 n_exog, i64 n_obs,
                                         i64 nd) {
  return sdsge_max_arena(
      sdsge_max_arena(sdsge_klein_solve1_arena_size(n_var, n_state, n_ctrl,
                                                    n_par, n_exog, nd),
                      ekf_arena_size(n_var, n_obs, n_exog)),
      kf_stationary_covariance_arena_size(n_var, n_exog));
}

/* The unscented filter runs on the augmented state, so its P0 derivation is
 * n_state square, not n_var: see sdsge_obj_unscented's own call. */
arena_size sdsge_unscented_obj_arena_size(i64 n_var, i64 n_state, i64 n_ctrl,
                                          i64 n_par, i64 n_exog, i64 n_obs,
                                          i64 nd) {
  return sdsge_max_arena(
      sdsge_max_arena(sdsge_sgu_klein_solve2_arena_size(n_var, n_state, n_ctrl,
                                                        n_par, n_exog, nd),
                      ukf_arena_size(n_state, n_ctrl, n_exog, n_obs)),
      kf_stationary_covariance_arena_size(n_state, n_exog));
}

/* Linear measurement (C, d) from the meas/jac cfuncs at the linearization
 * point. C is n_obs*n_var, d is n_obs. */
static inline void sdsge_build_measurement(sdsge_linear_ctx *ctx) {
  const sdsge_obj_common *b = &ctx->base;
  sdsge_solve1 *s = &ctx->solve_out;
  kf_inputs *kfin = &ctx->kf_ctx;

  ctx->meas(s->ss, b->params, (f64 *)kfin->d);
  ctx->jac(s->ss, b->params, (f64 *)kfin->C);
}

f64 sdsge_obj_linear(sdsge_linear_ctx *ctx, const f64 *SDSGE_RESTRICT theta,
                     int has_priors) {
  sdsge_obj_common *b = &ctx->base;
  sdsge_solve1 *out = &ctx->solve_out;
  klein_spec *s = &ctx->solve_ctx;
  kf_inputs *kfin = &ctx->kf_ctx;

  sdsge_fill_at_theta(b, theta);
  const int solve_rc =
      sdsge_solve1_run(&ctx->solve_ctx, out, b->arena, b->iarena);
  if (solve_rc == SDSGE_SOLVE_BK) {
    b->bk_violations++;
    return -INFINITY;
  }
  if (solve_rc != SDSGE_SOLVE_OK) {
    return -INFINITY;
  }
  sdsge_build_measurement(ctx);

  if (b->derive_P0) {
    if (!sdsge_states_stationary(out, s->n_state)) {
      return -INFINITY;
    }
    if (kf_stationary_covariance(out->A, out->B, kfin->Q, 1e-12, 64, b->arena,
                                 (f64 *)kfin->P0, s->n_var, s->n_exog,
                                 s->n_var) != KF_OK) {
      return -INFINITY;
    }
  }

  f64 ll = 0.0;
  kf_outputs llout = {.loglik = &ll};
  if (kf_forward(kfin, b->arena, &llout) != KF_OK) {
    return -INFINITY;
  }
  return sdsge_add_lp(b, theta, ll, has_priors);
}

f64 sdsge_obj_extended(sdsge_extended_ctx *ctx, const f64 *SDSGE_RESTRICT theta,
                       int has_priors) {
  sdsge_obj_common *b = &ctx->base;
  sdsge_solve1 *out = &ctx->solve_out;
  klein_spec *s = &ctx->solve_ctx;
  ekf_inputs *ekfin = &ctx->ekf_ctx;

  sdsge_fill_at_theta(b, theta);
  const int solve_rc =
      sdsge_solve1_run(&ctx->solve_ctx, out, b->arena, b->iarena);
  if (solve_rc == SDSGE_SOLVE_BK) {
    b->bk_violations++;
    return -INFINITY;
  }
  if (solve_rc != SDSGE_SOLVE_OK) {
    return -INFINITY;
  }

  if (b->derive_P0) {
    if (!sdsge_states_stationary(out, s->n_state)) {
      return -INFINITY;
    }
    if (kf_stationary_covariance(out->A, out->B, ekfin->Q, 1e-12, 64, b->arena,
                                 (f64 *)ekfin->P0, s->n_var, s->n_exog,
                                 s->n_var) != KF_OK) {
      return -INFINITY;
    }
  }

  f64 ll = 0.0;
  ekf_outputs llout = {.loglik = &ll};
  if (ekf_forward(ekfin, b->arena, &llout) != KF_OK) {
    return -INFINITY;
  }
  return sdsge_add_lp(b, theta, ll, has_priors);
}

f64 sdsge_obj_unscented(sdsge_unscented_ctx *ctx,
                        const f64 *SDSGE_RESTRICT theta, int has_priors) {
  sdsge_obj_common *b = &ctx->base;
  sdsge_solve1 *out1 = &ctx->solve1_out;
  sdsge_solve2 *out2 = &ctx->solve2_out;
  sgu_klein_spec *s = &ctx->solve_ctx;
  ukf_inputs *ukfin = &ctx->ukf_ctx;

  sdsge_fill_at_theta(b, theta);
  const int rc = sdsge_solve2_run(s, out1, out2, b->arena, b->iarena);

  if (rc == SDSGE_SOLVE_BK) {
    b->bk_violations++;
    return -INFINITY;
  }
  if (rc != SDSGE_SOLVE_OK) {
    return -INFINITY;
  }

  if (b->derive_P0) {
    if (!sdsge_states_stationary(out1, s->first.n_state)) {
      return -INFINITY;
    }
    if (kf_stationary_covariance(
            out1->p, out1->B, ukfin->Q, 1e-12, 64, b->arena, (f64 *)ukfin->P0,
            s->first.n_state, s->first.n_exog, 2 * s->first.n_state) != KF_OK) {
      return -INFINITY;
    }
  }

  f64 ll = 0.0;
  ukf_outputs ukfout = {.loglik = &ll};
  if (ukf_forward(ukfin, b->arena, &ukfout) != KF_OK) {

    return -INFINITY;
  }
  return sdsge_add_lp(b, theta, ll, has_priors);
}

/* --- Driver-facing closures (see estimation.h for the sign convention) ---
 */

f64 sdsge_min_linear_ll(const f64 *SDSGE_RESTRICT x, void *ctx) {
  return -sdsge_obj_linear((sdsge_linear_ctx *)ctx, x, 0);
}

f64 sdsge_min_linear_lp(const f64 *SDSGE_RESTRICT x, void *ctx) {
  return -sdsge_obj_linear((sdsge_linear_ctx *)ctx, x, 1);
}

f64 sdsge_min_extended_ll(const f64 *SDSGE_RESTRICT x, void *ctx) {
  return -sdsge_obj_extended((sdsge_extended_ctx *)ctx, x, 0);
}

f64 sdsge_min_extended_lp(const f64 *SDSGE_RESTRICT x, void *ctx) {
  return -sdsge_obj_extended((sdsge_extended_ctx *)ctx, x, 1);
}

f64 sdsge_min_unscented_ll(const f64 *SDSGE_RESTRICT x, void *ctx) {
  return -sdsge_obj_unscented((sdsge_unscented_ctx *)ctx, x, 0);
}

f64 sdsge_min_unscented_lp(const f64 *SDSGE_RESTRICT x, void *ctx) {
  return -sdsge_obj_unscented((sdsge_unscented_ctx *)ctx, x, 1);
}

f64 sdsge_post_linear(const f64 *SDSGE_RESTRICT x, void *ctx) {
  return sdsge_obj_linear((sdsge_linear_ctx *)ctx, x, 1);
}

f64 sdsge_post_extended(const f64 *SDSGE_RESTRICT x, void *ctx) {
  return sdsge_obj_extended((sdsge_extended_ctx *)ctx, x, 1);
}

f64 sdsge_post_unscented(const f64 *SDSGE_RESTRICT x, void *ctx) {
  return sdsge_obj_unscented((sdsge_unscented_ctx *)ctx, x, 1);
}

static const sdsge_objective_fn obj_table[2][3] = {
    {sdsge_min_linear_ll, sdsge_min_extended_ll, sdsge_min_unscented_ll},
    {sdsge_min_linear_lp, sdsge_min_extended_lp, sdsge_min_unscented_lp}};

/* The likelihood alone, unnegated. sdsge_post_* already covers the
 * with-priors row; these three complete the table the covariance needs, which
 * is the +value objective rather than the one the optimizer minimizes. */
static f64 sdsge_pos_linear_ll(const f64 *SDSGE_RESTRICT x, void *ctx) {
  return sdsge_obj_linear((sdsge_linear_ctx *)ctx, x, 0);
}

static f64 sdsge_pos_extended_ll(const f64 *SDSGE_RESTRICT x, void *ctx) {
  return sdsge_obj_extended((sdsge_extended_ctx *)ctx, x, 0);
}

static f64 sdsge_pos_unscented_ll(const f64 *SDSGE_RESTRICT x, void *ctx) {
  return sdsge_obj_unscented((sdsge_unscented_ctx *)ctx, x, 0);
}

static const sdsge_objective_fn pos_table[2][3] = {
    {sdsge_pos_linear_ll, sdsge_pos_extended_ll, sdsge_pos_unscented_ll},
    {sdsge_post_linear, sdsge_post_extended, sdsge_post_unscented}};

/* The tables as one lookup. `negate` pick the minimized form a driver wants
 * over the +value form a reported density wants. Callers outside this file go
 * through here rather than re-spelling which symbol belongs to which mode,
 * and it is what reaches the likelihood row, whose entries are file-static.
 */
sdsge_objective_fn sdsge_select_objective(int negate, int has_priors,
                                          int filter_mode) {
  return negate ? obj_table[has_priors][filter_mode]
                : pos_table[has_priors][filter_mode];
}

static inline i64 sdsge_cov_axis_step(f64 theta, f64 mag, f64 central_rel,
                                      f64 sided_rel, int has_lo, f64 lo,
                                      int has_hi, f64 hi, f64 *h, f64 *s) {
  const f64 hc = mag * central_rel;
  if (!isfinite(hc) || hc == 0.0) {
    return SDSGE_ESTIMATION_EHESSIAN;
  }
  const int lo_ok = !has_lo || theta - hc >= lo;
  const int hi_ok = !has_hi || theta + hc <= hi;
  if (lo_ok && hi_ok) {
    *s = 0.0;
    *h = hc;
    return SDSGE_ESTIMATION_OK;
  }
  if (hi_ok) {
    *s = 1.0;
  } else if (lo_ok) {
    *s = -1.0;
  } else {
    *s = (hi - theta >= theta - lo) ? 1.0 : -1.0;
  }
  *h = mag * sided_rel;
  const f64 reach = theta + 2.0 * *s * *h;
  if ((*s > 0.0 && has_hi && reach > hi) ||
      (*s < 0.0 && has_lo && reach < lo)) {
    return SDSGE_ESTIMATION_EHESSIAN;
  }
  return SDSGE_ESTIMATION_OK;
}

/* Covariance of an estimate at `theta`, in factored form. The optimizer takes
 * it as the asymptotic covariance of the point it just found, and the sampler
 * takes it as the proposal it starts from. The objective returns +logpost, so
 * every finite-difference expression below is written directly for H = -d^2
 * logpost.
 *
 * Probes stay inside the estimator's box by using sided first-order steps
 * towards the inner region when a central step won't fit. A mixed partial
 * involving a one-sided coordinate takes the single corner in the stepped
 * directions, a central coordinate stepping up.
 *
 * After H = U U^T, solving U^T X = I gives a lower-triangular X with
 * X X^T = H^-1. */
i64 sdsge_estimation_cov_factor(sdsge_objective_fn logpost, void *obj_ctx,
                                const f64 *SDSGE_RESTRICT theta,
                                const f64 *SDSGE_RESTRICT lo,
                                const f64 *SDSGE_RESTRICT hi,
                                const i64 *SDSGE_RESTRICT nbd, const i64 d,
                                f64 fd_step_scale, f64 fd_absolute_floor,
                                f64 *SDSGE_RESTRICT factor,
                                f64 *SDSGE_RESTRICT work) {
  if (d <= 0 || fd_step_scale <= 0.0 || fd_absolute_floor <= 0.0) {
    return SDSGE_ESTIMATION_EHESSIAN;
  }
  const f64 central_rel = sqrt(cbrt(DBL_EPSILON)) * fd_step_scale;
  const f64 sided_rel = cbrt(DBL_EPSILON) * fd_step_scale;
  if (!isfinite(central_rel) || central_rel <= 0.0) {
    return SDSGE_ESTIMATION_EHESSIAN;
  }

  const size_t nv = (size_t)d;
  const size_t nm = nv * nv;

  f64 *x = work;
  f64 *h = x + nv;
  f64 *f1 = h + nv;  /* f(theta + s h e_i), s = +1 for a central coordinate */
  f64 *f2 = f1 + nv; /* f(theta - h e_i); sided: f(theta + 2 s h e_i) */
  f64 *H = f2 + nv;
  f64 *U = H + nm;
  /* U is unused until the Cholesky, so the step directions live there while
   * H is built: 0 for central, else the sign of the one-sided step. */
  f64 *s = U;

  memcpy(x, theta, nv * sizeof(f64));
  const f64 lp0 = logpost(theta, obj_ctx);
  if (!isfinite(lp0)) {
    return SDSGE_ESTIMATION_EHESSIAN;
  }

  for (i64 i = 0; i < d; ++i) {
    const int has_lo = nbd != NULL && nbd[i] != 0 && nbd[i] <= 2;
    const int has_hi = nbd != NULL && nbd[i] >= 2;
    if (sdsge_cov_axis_step(theta[i], fmax(fabs(theta[i]), fd_absolute_floor),
                            central_rel, sided_rel, has_lo,
                            has_lo ? lo[i] : 0.0, has_hi, has_hi ? hi[i] : 0.0,
                            &h[i], &s[i]) != SDSGE_ESTIMATION_OK) {
      return SDSGE_ESTIMATION_EHESSIAN;
    }
    x[i] = theta[i] + (s[i] == 0.0 ? h[i] : s[i] * h[i]);
    f1[i] = logpost(x, obj_ctx);
    x[i] = theta[i] + (s[i] == 0.0 ? -h[i] : 2.0 * s[i] * h[i]);
    f2[i] = logpost(x, obj_ctx);
    x[i] = theta[i];
    if (!isfinite(f1[i]) || !isfinite(f2[i])) {
      return SDSGE_ESTIMATION_EHESSIAN;
    }
  }

  for (i64 i = 0; i < d; ++i) {
    const f64 hii = h[i] * h[i];
    H[i * d + i] = (s[i] == 0.0) ? (2.0 * lp0 - f1[i] - f2[i]) / hii
                                 : (2.0 * f1[i] - lp0 - f2[i]) / hii;
    for (i64 j = i + 1; j < d; ++j) {
      f64 hij;
      if (s[i] == 0.0 && s[j] == 0.0) {
        x[i] = theta[i] + h[i];
        x[j] = theta[j] + h[j];
        const f64 lp_pp = logpost(x, obj_ctx);
        x[i] = theta[i] - h[i];
        x[j] = theta[j] - h[j];
        const f64 lp_mm = logpost(x, obj_ctx);
        x[i] = theta[i];
        x[j] = theta[j];
        if (!isfinite(lp_pp) || !isfinite(lp_mm)) {
          return SDSGE_ESTIMATION_EHESSIAN;
        }
        hij = (-lp_pp - lp_mm + f1[i] + f2[i] + f1[j] + f2[j] - 2.0 * lp0) /
              (2.0 * h[i] * h[j]);
      } else {
        const f64 si = (s[i] == 0.0) ? 1.0 : s[i];
        const f64 sj = (s[j] == 0.0) ? 1.0 : s[j];
        x[i] = theta[i] + si * h[i];
        x[j] = theta[j] + sj * h[j];
        const f64 lp_c = logpost(x, obj_ctx);
        x[i] = theta[i];
        x[j] = theta[j];
        if (!isfinite(lp_c)) {
          return SDSGE_ESTIMATION_EHESSIAN;
        }
        hij = -(lp_c - f1[i] - f1[j] + lp0) / (si * sj * h[i] * h[j]);
      }
      H[i * d + j] = hij;
      H[j * d + i] = hij;
    }
  }

  if (sdsge_chol_ul(H, 0.0, U, d) != SDSGE_OK) {
    return SDSGE_ESTIMATION_ENOTSPD;
  }

  /* Column j is U^T x = e_j, whose solution is zero for i < j, so each column
   * starts at its diagonal and the result is lower triangular. */
  for (i64 j = 0; j < d; ++j) {
    for (i64 i = 0; i < j; ++i) {
      factor[i * d + j] = 0.0;
    }
    factor[j * d + j] = 1.0 / U[j * d + j];
    for (i64 i = j + 1; i < d; ++i) {
      f64 s = 0.0;
      for (i64 k = j; k < i; ++k) {
        s += U[k * d + i] * factor[k * d + j];
      }
      factor[i * d + j] = -s / U[i * d + i];
    }
  }

  return SDSGE_ESTIMATION_OK;
}

static arena_size sdsge_factor_to_paramspace_arena_size(i64 L, i64 K) {
  return make_sizer(L * L + 3 * L + K * K, 0);
}
static void sdsge_factor_to_paramspace(const sdsge_obj_common *SDSGE_RESTRICT b,
                                       i64 d, const f64 *SDSGE_RESTRICT theta,
                                       f64 *SDSGE_RESTRICT factor,
                                       f64 *SDSGE_RESTRICT work) {
  const sdsge_prior_tables *pr = &b->prior;
  f64 x, logjac;
  i64 len;
  for (i64 i = 0; i < pr->n_theta; ++i) {
    len = sdsge_block_run_len(pr, i);
    if (len) {
      i += len - 1; // skip the block fill
      continue;
    }
    const i64 code = pr->transform_codes[i];
    sdsge_transform_inverse_and_logjac(
        code, pr->transform_params + i * SDSGE_N_TRANSFORM_PARAMS, theta[i], &x,
        &logjac);
    const f64 jac = sdsge_transform_jac_sgn(code) * exp(logjac);
    f64 *row = factor + i * d;
    for (i64 k = 0; k <= i; ++k) {
      row[k] *= jac;
    }
  }

  i64 lmax, kmax;
  sdsge_lk_max_dims(&b->q.spec, &b->r.spec, &lmax, &kmax);

  f64 *jac = work;                /* L*L: d(corr entries)/dz */
  f64 *probe = jac + lmax * lmax; /* L: the perturbed z */
  f64 *plus = probe + lmax;       /* L */
  f64 *minus = plus + lmax;       /* L */
  f64 *chol = minus + lmax;       /* K*K: the entries kernel's factor */

  /* First-derivative central step, independent of the Hessian's step. */
  const f64 step = cbrt(DBL_EPSILON);
  const sdsge_cov_spec *specs[2] = {&b->q.spec, &b->r.spec};
  for (int sp = 0; sp < 2; ++sp) {
    const sdsge_cov_spec *spec = specs[sp];
    if (!sdsge_spec_has_block(spec)) {
      continue;
    }
    const i64 off = spec->block_theta_off;
    const i64 blen = spec->block_theta_len;
    const f64 *z = theta + off;
    f64 unused_logjac;

    for (i64 j = 0; j < blen; ++j) {
      const f64 h = step * max_f64(fabs(z[j]), 1.0);
      for (i64 c = 0; c < blen; ++c) {
        probe[c] = z[c];
      }
      probe[j] = z[j] + h;
      sdsge_corr_entries_from_unconstrained(probe, spec->K, chol, plus,
                                            &unused_logjac);
      probe[j] = z[j] - h;
      sdsge_corr_entries_from_unconstrained(probe, spec->K, chol, minus,
                                            &unused_logjac);
      const f64 scale = 0.5 / h;
      for (i64 i = 0; i < blen; ++i) {
        jac[i * blen + j] = (plus[i] - minus[i]) * scale;
      }
    }

    f64 *band = factor + off * d;
    for (i64 k = 0; k < off + blen; ++k) {
      for (i64 i = blen - 1; i >= 0; --i) {
        f64 acc = 0.0;
        for (i64 m = 0; m <= i; ++m) {
          acc += jac[i * blen + m] * band[m * d + k];
        }
        band[i * d + k] = acc;
      }
    }
  }
}

/* vcov = (J L)(J L)^T, the covariance in parameter space. */
static arena_size sdsge_fill_cov_arena_size(i64 d, i64 L, i64 K) {
  return sdsge_max_arena(
      make_sizer(3 * d * d + 4 * d, 0),
      add_arena(make_sizer(d * d, 0),
                sdsge_factor_to_paramspace_arena_size(L, K)));
}
static void sdsge_fill_cov(void *ctx, i64 d, const f64 *SDSGE_RESTRICT theta,
                           const sdsge_estimation_options *opt,
                           f64 *SDSGE_RESTRICT work,
                           sdsge_estimation_result *out) {
  const size_t nm = (size_t)d * (size_t)d;
  for (size_t i = 0; i < nm; ++i) {
    out->vcov[i] = NAN;
  }
  if (out->base.status != SDSGE_OPTIM_OK) {
    out->cov_status = SDSGE_ESTIMATION_ECOVNOTRUN;
    return;
  }

  f64 *factor = work;
  f64 *scratch = factor + nm;

  const i64 status = sdsge_estimation_cov_factor(
      pos_table[opt->has_priors][opt->filter_mode], ctx, theta, opt->lo,
      opt->hi, opt->nbd, d, opt->cov_fd_step_scale, opt->cov_fd_absolute_floor,
      factor, scratch);
  if (status != SDSGE_ESTIMATION_OK) {
    out->cov_status = status;
    return;
  }

  sdsge_factor_to_paramspace((const sdsge_obj_common *)ctx, d, theta, factor,
                             scratch);
  sdsge_matmul_abt(factor, factor, out->vcov, d, d, d);
  out->cov_status = SDSGE_ESTIMATION_OK;
}

static inline void sdsge_gather_params(const sdsge_obj_common *base,
                                       const i64 n_theta,
                                       f64 *SDSGE_RESTRICT params) {
  for (i64 i = 0; i < n_theta; ++i) {
    params[i] = base->params[base->pmap.param_slot[i]];
  }
}

arena_size sdsge_run_estimation_work_size(sdsge_estimation_method method, i64 m,
                                          int compute_cov, i64 n_theta, i64 L,
                                          i64 K) {
  arena_size cov = make_sizer(0, 0), optim = make_sizer(0, 0);
  if (compute_cov) {
    cov = sdsge_fill_cov_arena_size(n_theta, L, K);
  }
  if (method == ESTIMATION_LBFGSB) {
    optim = sdsge_lbfgsb_arena_size(n_theta, m);
  } else if (method == ESTIMATION_NELDER_MEAD) {
    optim = sdsge_neldermead_arena_size(n_theta);
  }
  return sdsge_max_arena(cov, optim);
}
void sdsge_run_estimation(void *ctx, i64 n_theta, f64 *SDSGE_RESTRICT theta,
                          const sdsge_estimation_options *opt,
                          sdsge_estimation_result *out) {

  sdsge_obj_common *b = (sdsge_obj_common *)ctx;
  const sdsge_objective_fn obj = obj_table[opt->has_priors][opt->filter_mode];
  switch (opt->method) {
  case ESTIMATION_LBFGSB:
    sdsge_lbfgsb(obj, ctx, n_theta, theta, opt->lo, opt->hi, opt->nbd,
                 &opt->optim, b->work, b->iwork, &out->base);
    break;
  case ESTIMATION_NELDER_MEAD:
    sdsge_neldermead(obj, ctx, n_theta, theta, opt->lo, opt->hi, opt->nbd,
                     &opt->optim, b->work, &out->base);
    break;
  }

  out->cov_status = SDSGE_ESTIMATION_OK;
  if (opt->compute_cov && out->vcov != NULL) {
    sdsge_fill_cov(ctx, n_theta, theta, opt, b->work, out);
  }

  /* Last, not before the covariance: its probes scatter perturbed params, and
   * callers read the ctx expecting it to sit at the returned theta. */
  sdsge_fill_at_theta(b, theta);
  if (out->params != NULL) {
    sdsge_gather_params(b, n_theta, out->params);
  }
}
