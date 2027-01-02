//! Self-contained `#![no_std]` + `alloc` damped Levenberg-Marquardt solver
//! backed by `faer`'s column-pivoted QR factorization.

use alloc::vec;
use alloc::vec::Vec;

use faer::Mat;
use faer::linalg::solvers::SolveLstsq;
#[allow(unused_imports)]
use num_traits::Float as _;

use crate::FitError;

/// Nonlinear least-squares problem interface for Levenberg-Marquardt.
pub(crate) trait LeastSquaresProblem {
    /// Number of free parameters `p`.
    fn num_params(&self) -> usize;

    /// Number of scalar residuals `m`.
    fn num_residuals(&self) -> usize;

    /// Evaluates residual vector `r(params)` into `out` (length `m`).
    fn eval_residuals(&self, params: &[f64], out: &mut [f64]);

    /// Evaluates Jacobian matrix `J(params)` (shape `m x p`) into `jac`.
    fn eval_jacobian(&self, params: &[f64], jac: &mut Mat<f64>);
}

/// Convergence and iteration controls for Levenberg-Marquardt.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LmConfig {
    pub ftol: f64,
    pub xtol: f64,
    pub gtol: f64,
    pub max_iterations: usize,
}

/// Result returned by [`solve_lm`].
#[derive(Debug, Clone)]
pub(crate) struct LmSolution {
    pub params: Vec<f64>,
    pub evaluations: usize,
}

/// Computes `0.5 * ||r||_2^2`.
#[inline]
fn half_norm_sq(r: &[f64]) -> f64 { 0.5 * r.iter().map(|&v| v * v).sum::<f64>() }

/// Computes Euclidean norm `||v||_2` with simple overflow protection.
#[inline]
fn vec_norm(v: &[f64]) -> f64 {
    let max_abs = v.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()));
    if max_abs == 0.0 || !max_abs.is_finite() {
        return max_abs;
    }
    let scaled_sq: f64 = v
        .iter()
        .map(|&x| {
            let s = x / max_abs;
            s * s
        })
        .sum();
    max_abs * scaled_sq.sqrt()
}

/// Solves a nonlinear least-squares problem using damped Levenberg-Marquardt
/// with augmented column-pivoted QR steps:
///
/// ```text
/// [     J      ] * delta = [ -r ]
/// [ sqrt(l) D  ]           [  0 ]
/// ```
///
/// Avoiding normal equations preserves `kappa(J)` rather than `kappa(J)^2`.
pub(crate) fn solve_lm<P: LeastSquaresProblem>(
    problem: &P,
    initial: &[f64],
    config: LmConfig,
) -> Result<LmSolution, FitError> {
    let p = problem.num_params();
    let m = problem.num_residuals();
    debug_assert_eq!(initial.len(), p);

    let mut x = initial.to_vec();
    let mut r = vec![0.0_f64; m];
    let mut r_trial = vec![0.0_f64; m];
    let mut j = Mat::<f64>::zeros(m, p);
    let mut aug = Mat::<f64>::zeros(m + p, p);
    let mut rhs = Mat::<f64>::zeros(m + p, 1);
    let mut scale = vec![0.0_f64; p];
    let mut delta = vec![0.0_f64; p];
    let mut x_trial = vec![0.0_f64; p];

    let mut evaluations = 0usize;
    problem.eval_residuals(&x, &mut r);
    evaluations += 1;
    let mut cost = half_norm_sq(&r);
    if !cost.is_finite() {
        return Err(FitError::ConvergenceFailed {
            reason: "initial residual evaluation produced non-finite values",
        });
    }
    if cost == 0.0 {
        return Ok(LmSolution {
            params: x,
            evaluations,
        });
    }

    let mut lambda = 1e-3_f64;
    let mut nu = 2.0_f64;

    for _iter in 0..config.max_iterations {
        problem.eval_jacobian(&x, &mut j);
        evaluations += 1;

        // Monotonic column-norm scaling (MINPACK mode = 1 style).
        for (col, s) in scale.iter_mut().enumerate() {
            let col_slice = j.col_as_slice(col);
            let norm = vec_norm(col_slice);
            if !norm.is_finite() {
                return Err(FitError::ConvergenceFailed {
                    reason: "Jacobian evaluation produced non-finite values",
                });
            }
            if norm > *s {
                *s = norm;
            }
        }
        let eff_scale = |col: usize| {
            let s = scale[col];
            if s > 0.0 { s } else { 1.0 }
        };

        // Check scaled gradient optimality: max_j |J_j^T r| / max(d_j * ||r||,
        // 1.0) <= gtol.
        let r_norm = (2.0 * cost).sqrt();
        let mut max_grad = 0.0_f64;
        for col in 0..p {
            let col_slice = j.col_as_slice(col);
            let dot: f64 = col_slice.iter().zip(r.iter()).map(|(&a, &b)| a * b).sum();
            let denom = (eff_scale(col) * r_norm).max(1.0);
            max_grad = max_grad.max(dot.abs() / denom);
        }
        if max_grad <= config.gtol {
            return Ok(LmSolution {
                params: x,
                evaluations,
            });
        }

        // Inner damping loop: try steps until one decreases cost or step
        // vanishes.
        let mut accepted = false;
        while !accepted {
            let sqrt_lambda = lambda.sqrt();

            // Fill augmented matrix [J; sqrt(lambda) * D] and RHS [-r; 0].
            for col in 0..p {
                let src_col = j.col_as_slice(col);
                for row in 0..m {
                    aug[(row, col)] = src_col[row];
                }
                for row in 0..p {
                    aug[(m + row, col)] = if row == col {
                        sqrt_lambda * eff_scale(col)
                    } else {
                        0.0
                    };
                }
            }
            for row in 0..m {
                rhs[(row, 0)] = -r[row];
            }
            for row in 0..p {
                rhs[(m + row, 0)] = 0.0;
            }

            let qr = aug.col_piv_qr();
            qr.solve_lstsq_in_place(rhs.as_mut());

            for col in 0..p {
                let d = rhs[(col, 0)];
                if !d.is_finite() {
                    return Err(FitError::ConvergenceFailed {
                        reason: "QR step produced non-finite values",
                    });
                }
                delta[col] = d;
                x_trial[col] = x[col] + d;
            }

            // Compute scaled parameter norm and scaled step norm.
            let mut d_delta_sq = 0.0_f64;
            let mut d_x_sq = 0.0_f64;
            for col in 0..p {
                let d = eff_scale(col);
                let sd = d * delta[col];
                let sx = d * x[col];
                d_delta_sq += sd * sd;
                d_x_sq += sx * sx;
            }
            let d_delta_norm = d_delta_sq.sqrt();
            let d_x_norm = d_x_sq.sqrt();

            // Predicted reduction: 0.5 * (||r||^2 - ||r + J * delta||^2).
            let mut lin_norm_sq = 0.0_f64;
            for row in 0..m {
                let mut jd = 0.0_f64;
                for col in 0..p {
                    jd += j[(row, col)] * delta[col];
                }
                let v = r[row] + jd;
                lin_norm_sq += v * v;
            }
            let pred_red = cost - 0.5 * lin_norm_sq;

            problem.eval_residuals(&x_trial, &mut r_trial);
            evaluations += 1;
            let trial_cost = half_norm_sq(&r_trial);
            let act_red = cost - trial_cost;

            if trial_cost.is_finite() && act_red > 0.0 {
                // Accept step.
                x.copy_from_slice(&x_trial);
                r.copy_from_slice(&r_trial);
                cost = trial_cost;

                let rho = if pred_red > 0.0 {
                    act_red / pred_red
                } else {
                    1.0
                };
                let t = 2.0 * rho - 1.0;
                let factor = (1.0 - t * t * t).max(1.0 / 3.0);
                lambda = (lambda * factor).max(1e-15);
                nu = 2.0;
                accepted = true;

                let denom_cost = cost.max(1e-30);
                if (act_red <= config.ftol * denom_cost && pred_red <= config.ftol * denom_cost)
                    || d_delta_norm <= config.xtol * (d_x_norm + config.xtol)
                    || cost == 0.0
                {
                    return Ok(LmSolution {
                        params: x,
                        evaluations,
                    });
                }
            } else {
                // Reject step and increase damping.
                if d_delta_norm <= config.xtol * (d_x_norm + config.xtol) {
                    return Ok(LmSolution {
                        params: x,
                        evaluations,
                    });
                }
                lambda = (lambda * nu).min(1e16);
                nu *= 2.0;
                if lambda >= 1e16 {
                    if max_grad <= config.gtol.max(1e-8)
                        || d_delta_norm <= config.xtol * (d_x_norm + 1.0)
                    {
                        return Ok(LmSolution {
                            params: x,
                            evaluations,
                        });
                    }
                    return Err(FitError::ConvergenceFailed {
                        reason: "damping parameter reached upper limit without reducing cost",
                    });
                }
            }
        }
    }

    Err(FitError::ConvergenceFailed {
        reason: "maximum iterations reached without convergence",
    })
}
