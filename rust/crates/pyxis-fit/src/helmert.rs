//! 3-, 6-, and 7-parameter 3D Helmert transformation least-squares fitting.

use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::PI;

use faer::Mat;
#[allow(unused_imports)]
use num_traits::Float as _;

use crate::FitError;
use crate::lm::{LeastSquaresProblem, LmConfig, solve_lm};

const RAD_TO_ARCSEC: f64 = (180.0 * 3600.0) / PI;

/// Rotation sign convention matching `pyxis-proj`'s Helmert operation.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum HelmertConvention {
    /// PROJ / EPSG 9606 Position Vector transformation (default, sign = `+1`).
    #[default]
    PositionVector,
    /// EPSG 9607 Coordinate Frame rotation (sign = `-1`).
    CoordinateFrame,
}

impl HelmertConvention {
    #[inline]
    const fn sign(self) -> f64 {
        match self {
            Self::PositionVector => 1.0,
            Self::CoordinateFrame => -1.0,
        }
    }
}

/// Solver and model options for 3D Helmert fitting.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HelmertOptions {
    /// Rotation sign convention.
    pub convention: HelmertConvention,
    /// Use exact `SO(3)` rotation matrix instead of small-angle linearization.
    pub exact: bool,
    /// Relative tolerance on cost reduction.
    pub ftol: f64,
    /// Relative tolerance on parameter step size.
    pub xtol: f64,
    /// Tolerance on scaled gradient optimality.
    pub gtol: f64,
    /// Optional maximum number of outer iterations (`None` uses `200 * (p +
    /// 1)`).
    pub max_iterations: Option<usize>,
    /// Shift source points by their centroid during optimization to eliminate
    /// translation-rotation/scale coupling on large ECEF coordinates.
    pub center_points: bool,
}

impl Default for HelmertOptions {
    fn default() -> Self {
        Self {
            convention: HelmertConvention::PositionVector,
            exact: false,
            ftol: 1e-12,
            xtol: 1e-12,
            gtol: 1e-12,
            max_iterations: None,
            center_points: true,
        }
    }
}

/// 3-parameter translation `(tx, ty, tz)`.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Helmert3Params {
    /// Translation along X.
    pub tx: f64,
    /// Translation along Y.
    pub ty: f64,
    /// Translation along Z.
    pub tz: f64,
}

impl Helmert3Params {
    /// Returns `[tx, ty, tz]`.
    #[must_use]
    pub const fn to_array(self) -> [f64; 3] { [self.tx, self.ty, self.tz] }

    /// Applies this translation to a 3D point.
    #[must_use]
    pub fn apply(self, p: [f64; 3]) -> [f64; 3] { [p[0] + self.tx, p[1] + self.ty, p[2] + self.tz] }
}

/// 6-parameter rigid transform `(tx, ty, tz, rx, ry, rz)` with rotations in
/// radians.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Helmert6Params {
    /// Translation along X.
    pub tx: f64,
    /// Translation along Y.
    pub ty: f64,
    /// Translation along Z.
    pub tz: f64,
    /// Rotation around X in radians.
    pub rx: f64,
    /// Rotation around Y in radians.
    pub ry: f64,
    /// Rotation around Z in radians.
    pub rz: f64,
}

impl Helmert6Params {
    /// Returns `[tx, ty, tz, rx, ry, rz]`.
    #[must_use]
    pub const fn to_array(self) -> [f64; 6] {
        [self.tx, self.ty, self.tz, self.rx, self.ry, self.rz]
    }

    /// Returns rotations `[rx, ry, rz]` converted to arcseconds.
    #[must_use]
    pub fn rotation_arcsec(self) -> [f64; 3] {
        [
            self.rx * RAD_TO_ARCSEC,
            self.ry * RAD_TO_ARCSEC,
            self.rz * RAD_TO_ARCSEC,
        ]
    }

    /// Applies this rigid transformation to a 3D point.
    #[must_use]
    pub fn apply(self, p: [f64; 3], convention: HelmertConvention, exact: bool) -> [f64; 3] {
        apply_helmert(
            p,
            [self.tx, self.ty, self.tz],
            [self.rx, self.ry, self.rz],
            0.0,
            convention,
            exact,
        )
    }
}

/// 7-parameter Helmert transform `(tx, ty, tz, rx, ry, rz, scale)` with
/// rotations in radians and dimensionless scale offset `s` (multiplier `1 +
/// s`).
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Helmert7Params {
    /// Translation along X.
    pub tx: f64,
    /// Translation along Y.
    pub ty: f64,
    /// Translation along Z.
    pub tz: f64,
    /// Rotation around X in radians.
    pub rx: f64,
    /// Rotation around Y in radians.
    pub ry: f64,
    /// Rotation around Z in radians.
    pub rz: f64,
    /// Dimensionless scale offset `s` (applied as `1 + s`).
    pub scale: f64,
}

impl Helmert7Params {
    /// Returns `[tx, ty, tz, rx, ry, rz, scale]`.
    #[must_use]
    pub const fn to_array(self) -> [f64; 7] {
        [
            self.tx, self.ty, self.tz, self.rx, self.ry, self.rz, self.scale,
        ]
    }

    /// Returns rotations `[rx, ry, rz]` converted to arcseconds.
    #[must_use]
    pub fn rotation_arcsec(self) -> [f64; 3] {
        [
            self.rx * RAD_TO_ARCSEC,
            self.ry * RAD_TO_ARCSEC,
            self.rz * RAD_TO_ARCSEC,
        ]
    }

    /// Returns scale offset converted to parts per million (ppm).
    #[must_use]
    pub fn scale_ppm(self) -> f64 { self.scale * 1e6 }

    /// Converts parameters to PROJ `+towgs84` layout
    /// `[tx, ty, tz, rx_arcsec, ry_arcsec, rz_arcsec, scale_ppm]`.
    #[must_use]
    pub fn to_towgs84(self) -> [f64; 7] {
        let rot = self.rotation_arcsec();
        [
            self.tx,
            self.ty,
            self.tz,
            rot[0],
            rot[1],
            rot[2],
            self.scale_ppm(),
        ]
    }

    /// Applies this 7-parameter Helmert transformation to a 3D point.
    #[must_use]
    pub fn apply(self, p: [f64; 3], convention: HelmertConvention, exact: bool) -> [f64; 3] {
        apply_helmert(
            p,
            [self.tx, self.ty, self.tz],
            [self.rx, self.ry, self.rz],
            self.scale,
            convention,
            exact,
        )
    }
}

/// Fitted parameters together with residual diagnostics on the original points.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, PartialEq)]
pub struct FitReport<P> {
    /// Fitted transformation parameters.
    pub params: P,
    /// Per-point residuals `transformed(src[i]) - dst[i]`.
    pub residuals: Vec<[f64; 3]>,
    /// Root-mean-square 3D residual magnitude `sqrt(mean(||r_i||^2))`.
    pub rmse: f64,
    /// Maximum 3D residual magnitude `max_i ||r_i||`.
    pub max_residual: f64,
    /// Objective value `0.5 * sum(||r_i||^2)`.
    pub objective: f64,
    /// Total residual and Jacobian evaluations performed by the solver.
    pub evaluations: usize,
}

type Mat3 = [[f64; 3]; 3];

/// Exact rotation matrix matching `pyxis-proj`'s `Helmert::rot_matrix`:
/// `R(rx, ry, rz) = Rz(-rz) * Ry(-ry) * Rx(-rx)` in `pyxis-proj` convention.
#[inline]
fn rot_matrix(rx: f64, ry: f64, rz: f64) -> Mat3 {
    let (sx, cx) = rx.sin_cos();
    let (sy, cy) = ry.sin_cos();
    let (sz, cz) = rz.sin_cos();
    [
        [cy * cz, cx * sz + sx * sy * cz, sx * sz - cx * sy * cz],
        [-cy * sz, cx * cz - sx * sy * sz, sx * cz + cx * sy * sz],
        [sy, -sx * cy, cx * cy],
    ]
}

/// Exact partial derivatives `[dR/drx, dR/dry, dR/drz]` of [`rot_matrix`].
#[inline]
fn rot_matrix_derivs(rx: f64, ry: f64, rz: f64) -> [Mat3; 3] {
    let (sx, cx) = rx.sin_cos();
    let (sy, cy) = ry.sin_cos();
    let (sz, cz) = rz.sin_cos();

    let drx = [
        [0.0, -sx * sz + cx * sy * cz, cx * sz + sx * sy * cz],
        [0.0, -sx * cz - cx * sy * sz, cx * cz - sx * sy * sz],
        [0.0, -cx * cy, -sx * cy],
    ];
    let dry = [
        [-sy * cz, sx * cy * cz, -cx * cy * cz],
        [sy * sz, -sx * cy * sz, cx * cy * sz],
        [cy, sx * sy, -cx * sy],
    ];
    let drz = [
        [-cy * sz, cx * cz - sx * sy * sz, sx * cz + cx * sy * sz],
        [-cy * cz, -cx * sz - sx * sy * cz, -sx * sz + cx * sy * cz],
        [0.0, 0.0, 0.0],
    ];
    [drx, dry, drz]
}

#[inline]
fn mat_vec(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
fn rotation_matrix_for(rot: [f64; 3], convention: HelmertConvention, exact: bool) -> [[f64; 3]; 3] {
    let sign = convention.sign();
    let [rx, ry, rz] = [sign * rot[0], sign * rot[1], sign * rot[2]];
    if exact {
        rot_matrix(rx, ry, rz)
    } else {
        [[1.0, -rz, ry], [rz, 1.0, -rx], [-ry, rx, 1.0]]
    }
}

#[inline]
fn apply_helmert(
    p: [f64; 3],
    tr: [f64; 3],
    rot: [f64; 3],
    scale: f64,
    convention: HelmertConvention,
    exact: bool,
) -> [f64; 3] {
    let r = rotation_matrix_for(rot, convention, exact);
    let rp = mat_vec(&r, p);
    let s = 1.0 + scale;
    [tr[0] + s * rp[0], tr[1] + s * rp[1], tr[2] + s * rp[2]]
}

fn validate_common(
    src: &[[f64; 3]],
    dst: &[[f64; 3]],
    model: &'static str,
    min_points: usize,
    options: &HelmertOptions,
) -> Result<(), FitError> {
    if src.len() != dst.len() {
        return Err(FitError::LengthMismatch {
            source: src.len(),
            target: dst.len(),
        });
    }
    if src.len() < min_points {
        return Err(FitError::InsufficientPoints {
            model,
            got: src.len(),
            min: min_points,
        });
    }
    if src.iter().any(|p| p.iter().any(|v| !v.is_finite())) {
        return Err(FitError::NonFiniteInput {
            field: "source_points",
        });
    }
    if dst.iter().any(|p| p.iter().any(|v| !v.is_finite())) {
        return Err(FitError::NonFiniteInput {
            field: "target_points",
        });
    }
    if !options.ftol.is_finite()
        || !options.xtol.is_finite()
        || !options.gtol.is_finite()
        || options.ftol < 0.0
        || options.xtol < 0.0
        || options.gtol < 0.0
    {
        return Err(FitError::InvalidOption {
            reason: "ftol, xtol, and gtol must be finite and non-negative",
        });
    }
    if let Some(max_iter) = options.max_iterations
        && max_iter == 0
    {
        return Err(FitError::InvalidOption {
            reason: "max_iterations must be positive",
        });
    }
    Ok(())
}

fn validate_initial(initial: &[f64]) -> Result<(), FitError> {
    if initial.iter().any(|v| !v.is_finite()) {
        return Err(FitError::NonFiniteInput {
            field: "initial_guess",
        });
    }
    Ok(())
}

fn compute_centroid(points: &[[f64; 3]]) -> [f64; 3] {
    let n = points.len() as f64;
    let mut sum = [0.0_f64; 3];
    for p in points {
        sum[0] += p[0];
        sum[1] += p[1];
        sum[2] += p[2];
    }
    [sum[0] / n, sum[1] / n, sum[2] / n]
}

fn compute_diagnostics(
    src: &[[f64; 3]],
    dst: &[[f64; 3]],
    tr: [f64; 3],
    rot: [f64; 3],
    scale: f64,
    options: &HelmertOptions,
) -> (Vec<[f64; 3]>, f64, f64, f64) {
    let mut residuals = Vec::with_capacity(src.len());
    let mut sum_sq = 0.0_f64;
    let mut max_res = 0.0_f64;
    for (p, q) in src.iter().zip(dst.iter()) {
        let t = apply_helmert(*p, tr, rot, scale, options.convention, options.exact);
        let r = [t[0] - q[0], t[1] - q[1], t[2] - q[2]];
        let norm_sq = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
        sum_sq += norm_sq;
        let norm = norm_sq.sqrt();
        if norm > max_res {
            max_res = norm;
        }
        residuals.push(r);
    }
    let rmse = (sum_sq / (src.len() as f64)).sqrt();
    let objective = 0.5 * sum_sq;
    (residuals, rmse, max_res, objective)
}

#[derive(Clone, Copy)]
enum HelmertMode {
    P3,
    P6,
    P7,
}

impl HelmertMode {
    const fn num_params(self) -> usize {
        match self {
            Self::P3 => 3,
            Self::P6 => 6,
            Self::P7 => 7,
        }
    }
}

struct HelmertProblem<'a> {
    src: &'a [[f64; 3]],
    dst: &'a [[f64; 3]],
    mode: HelmertMode,
    convention: HelmertConvention,
    exact: bool,
}

impl LeastSquaresProblem for HelmertProblem<'_> {
    fn num_params(&self) -> usize { self.mode.num_params() }

    fn num_residuals(&self) -> usize { self.src.len() * 3 }

    fn eval_residuals(&self, params: &[f64], out: &mut [f64]) {
        let tr = [params[0], params[1], params[2]];
        let rot = match self.mode {
            HelmertMode::P3 => [0.0; 3],
            HelmertMode::P6 | HelmertMode::P7 => [params[3], params[4], params[5]],
        };
        let scale = match self.mode {
            HelmertMode::P3 | HelmertMode::P6 => 0.0,
            HelmertMode::P7 => params[6],
        };
        let r_mat = rotation_matrix_for(rot, self.convention, self.exact);
        let s = 1.0 + scale;

        for (i, (p, q)) in self.src.iter().zip(self.dst.iter()).enumerate() {
            let rp = mat_vec(&r_mat, *p);
            let base = i * 3;
            out[base] = tr[0] + s * rp[0] - q[0];
            out[base + 1] = tr[1] + s * rp[1] - q[1];
            out[base + 2] = tr[2] + s * rp[2] - q[2];
        }
    }

    fn eval_jacobian(&self, params: &[f64], jac: &mut Mat<f64>) {
        let sign = self.convention.sign();
        let rot = match self.mode {
            HelmertMode::P3 => [0.0; 3],
            HelmertMode::P6 | HelmertMode::P7 => [params[3], params[4], params[5]],
        };
        let scale = match self.mode {
            HelmertMode::P3 | HelmertMode::P6 => 0.0,
            HelmertMode::P7 => params[6],
        };
        let s = 1.0 + scale;
        let r_mat = rotation_matrix_for(rot, self.convention, self.exact);
        let derivs = match self.mode {
            HelmertMode::P3 => None,
            HelmertMode::P6 | HelmertMode::P7 => {
                if self.exact {
                    Some(rot_matrix_derivs(
                        sign * rot[0],
                        sign * rot[1],
                        sign * rot[2],
                    ))
                } else {
                    Some([
                        [[0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
                        [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]],
                        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                    ])
                }
            }
        };

        for (i, p) in self.src.iter().enumerate() {
            let base = i * 3;
            // d/d(tx, ty, tz) = I_3
            jac[(base, 0)] = 1.0;
            jac[(base + 1, 0)] = 0.0;
            jac[(base + 2, 0)] = 0.0;
            jac[(base, 1)] = 0.0;
            jac[(base + 1, 1)] = 1.0;
            jac[(base + 2, 1)] = 0.0;
            jac[(base, 2)] = 0.0;
            jac[(base + 1, 2)] = 0.0;
            jac[(base + 2, 2)] = 1.0;

            if let Some([drx, dry, drz]) = derivs {
                let dpx = mat_vec(&drx, *p);
                let dpy = mat_vec(&dry, *p);
                let dpz = mat_vec(&drz, *p);
                let factor = s * sign;
                for k in 0..3 {
                    jac[(base + k, 3)] = factor * dpx[k];
                    jac[(base + k, 4)] = factor * dpy[k];
                    jac[(base + k, 5)] = factor * dpz[k];
                }
            }

            if matches!(self.mode, HelmertMode::P7) {
                let rp = mat_vec(&r_mat, *p);
                jac[(base, 6)] = rp[0];
                jac[(base + 1, 6)] = rp[1];
                jac[(base + 2, 6)] = rp[2];
            }
        }
    }
}

struct SolvedHelmert {
    params: Vec<f64>,
    residuals: Vec<[f64; 3]>,
    rmse: f64,
    max_residual: f64,
    objective: f64,
    evaluations: usize,
}

fn solve_helmert(
    src: &[[f64; 3]],
    dst: &[[f64; 3]],
    initial: &[f64],
    mode: HelmertMode,
    options: &HelmertOptions,
) -> Result<SolvedHelmert, FitError> {
    let p = mode.num_params();
    let max_iterations = options.max_iterations.unwrap_or(200 * (p + 1));

    let centroid = if options.center_points {
        compute_centroid(src)
    } else {
        [0.0; 3]
    };

    let shifted_src: Vec<[f64; 3]> = if options.center_points {
        src.iter()
            .map(|pt| {
                [
                    pt[0] - centroid[0],
                    pt[1] - centroid[1],
                    pt[2] - centroid[2],
                ]
            })
            .collect()
    } else {
        vec![]
    };
    let active_src = if options.center_points {
        &shifted_src
    } else {
        src
    };

    // Shift initial guess translation: t' = t + (1 + s) * R(r) * centroid.
    let mut init_shifted = initial.to_vec();
    if options.center_points {
        let rot = match mode {
            HelmertMode::P3 => [0.0; 3],
            HelmertMode::P6 | HelmertMode::P7 => [initial[3], initial[4], initial[5]],
        };
        let scale = match mode {
            HelmertMode::P3 | HelmertMode::P6 => 0.0,
            HelmertMode::P7 => initial[6],
        };
        let r_mat = rotation_matrix_for(rot, options.convention, options.exact);
        let rc = mat_vec(&r_mat, centroid);
        let s = 1.0 + scale;
        init_shifted[0] += s * rc[0];
        init_shifted[1] += s * rc[1];
        init_shifted[2] += s * rc[2];
    }

    let problem = HelmertProblem {
        src: active_src,
        dst,
        mode,
        convention: options.convention,
        exact: options.exact,
    };

    let config = LmConfig {
        ftol: options.ftol,
        xtol: options.xtol,
        gtol: options.gtol,
        max_iterations,
    };

    let mut sol = solve_lm(&problem, &init_shifted, config)?;

    let rot = match mode {
        HelmertMode::P3 => [0.0; 3],
        HelmertMode::P6 | HelmertMode::P7 => [sol.params[3], sol.params[4], sol.params[5]],
    };
    let scale = match mode {
        HelmertMode::P3 | HelmertMode::P6 => 0.0,
        HelmertMode::P7 => sol.params[6],
    };

    // Unshift translation back to original frame: t = t' - (1 + s) * R(r) *
    // centroid.
    if options.center_points {
        let r_mat = rotation_matrix_for(rot, options.convention, options.exact);
        let rc = mat_vec(&r_mat, centroid);
        let s = 1.0 + scale;
        sol.params[0] -= s * rc[0];
        sol.params[1] -= s * rc[1];
        sol.params[2] -= s * rc[2];
    }

    let tr = [sol.params[0], sol.params[1], sol.params[2]];
    let (residuals, rmse, max_residual, objective) =
        compute_diagnostics(src, dst, tr, rot, scale, options);
    Ok(SolvedHelmert {
        params: sol.params,
        residuals,
        rmse,
        max_residual,
        objective,
        evaluations: sol.evaluations,
    })
}

/// Fits a 3-parameter translation `(tx, ty, tz)` between 3D point sets.
///
/// Requires at least 1 point pair.
///
/// # Errors
///
/// Returns [`FitError`] if inputs have mismatched lengths, fewer than 1 point,
/// non-finite values, invalid options, or if the solver fails to converge.
pub fn fit_helmert3(
    source_points: &[[f64; 3]],
    target_points: &[[f64; 3]],
    initial: Helmert3Params,
    options: &HelmertOptions,
) -> Result<FitReport<Helmert3Params>, FitError> {
    validate_common(source_points, target_points, "helmert3", 1, options)?;
    let init = initial.to_array();
    validate_initial(&init)?;
    let s = solve_helmert(
        source_points,
        target_points,
        &init,
        HelmertMode::P3,
        options,
    )?;
    Ok(FitReport {
        params: Helmert3Params {
            tx: s.params[0],
            ty: s.params[1],
            tz: s.params[2],
        },
        residuals: s.residuals,
        rmse: s.rmse,
        max_residual: s.max_residual,
        objective: s.objective,
        evaluations: s.evaluations,
    })
}

/// Fits a 6-parameter rigid transform `(tx, ty, tz, rx, ry, rz)` between 3D
/// point sets.
///
/// Rotations are in radians. Requires at least 2 point pairs.
///
/// # Errors
///
/// Returns [`FitError`] if inputs have mismatched lengths, fewer than 2 points,
/// non-finite values, invalid options, or if the solver fails to converge.
pub fn fit_helmert6(
    source_points: &[[f64; 3]],
    target_points: &[[f64; 3]],
    initial: Helmert6Params,
    options: &HelmertOptions,
) -> Result<FitReport<Helmert6Params>, FitError> {
    validate_common(source_points, target_points, "helmert6", 2, options)?;
    let init = initial.to_array();
    validate_initial(&init)?;
    let s = solve_helmert(
        source_points,
        target_points,
        &init,
        HelmertMode::P6,
        options,
    )?;
    Ok(FitReport {
        params: Helmert6Params {
            tx: s.params[0],
            ty: s.params[1],
            tz: s.params[2],
            rx: s.params[3],
            ry: s.params[4],
            rz: s.params[5],
        },
        residuals: s.residuals,
        rmse: s.rmse,
        max_residual: s.max_residual,
        objective: s.objective,
        evaluations: s.evaluations,
    })
}

/// Fits a 7-parameter Helmert transform `(tx, ty, tz, rx, ry, rz, scale)`
/// between 3D point sets.
///
/// Rotations are in radians and `scale` is the dimensionless offset `s`
/// (applied as `1 + s`). Requires at least 3 point pairs.
///
/// # Errors
///
/// Returns [`FitError`] if inputs have mismatched lengths, fewer than 3 points,
/// non-finite values, invalid options, or if the solver fails to converge.
pub fn fit_helmert7(
    source_points: &[[f64; 3]],
    target_points: &[[f64; 3]],
    initial: Helmert7Params,
    options: &HelmertOptions,
) -> Result<FitReport<Helmert7Params>, FitError> {
    validate_common(source_points, target_points, "helmert7", 3, options)?;
    let init = initial.to_array();
    validate_initial(&init)?;
    let s = solve_helmert(
        source_points,
        target_points,
        &init,
        HelmertMode::P7,
        options,
    )?;
    Ok(FitReport {
        params: Helmert7Params {
            tx: s.params[0],
            ty: s.params[1],
            tz: s.params[2],
            rx: s.params[3],
            ry: s.params[4],
            rz: s.params[5],
            scale: s.params[6],
        },
        residuals: s.residuals,
        rmse: s.rmse,
        max_residual: s.max_residual,
        objective: s.objective,
        evaluations: s.evaluations,
    })
}

#[cfg(test)]
mod tests {
    use float_cmp::assert_approx_eq;
    use proptest::prelude::*;

    use super::*;

    fn sample_points() -> Vec<[f64; 3]> {
        vec![
            [0.0, 0.0, 0.0],
            [100.0, 0.0, 0.0],
            [0.0, 100.0, 0.0],
            [0.0, 0.0, 100.0],
            [50.0, 50.0, 50.0],
        ]
    }

    #[test]
    fn test_fit_helmert3_noiseless() {
        let src = sample_points();
        let truth = Helmert3Params {
            tx: 1.0,
            ty: -2.0,
            tz: 3.0,
        };
        let dst: Vec<[f64; 3]> = src.iter().map(|&p| truth.apply(p)).collect();
        let rep = fit_helmert3(
            &src,
            &dst,
            Helmert3Params::default(),
            &HelmertOptions::default(),
        )
        .unwrap();
        assert_approx_eq!(f64, rep.params.tx, truth.tx, epsilon = 1e-9);
        assert_approx_eq!(f64, rep.params.ty, truth.ty, epsilon = 1e-9);
        assert_approx_eq!(f64, rep.params.tz, truth.tz, epsilon = 1e-9);
        assert!(rep.rmse < 1e-12);
        assert!(rep.max_residual < 1e-12);
    }

    #[test]
    fn test_fit_helmert6_both_conventions() {
        let src = sample_points();
        let truth = Helmert6Params {
            tx: 12.5,
            ty: -7.25,
            tz: 3.75,
            rx: 1e-4,
            ry: -2e-4,
            rz: 3e-4,
        };
        for convention in [
            HelmertConvention::PositionVector,
            HelmertConvention::CoordinateFrame,
        ] {
            let opts = HelmertOptions {
                convention,
                exact: false,
                ..HelmertOptions::default()
            };
            let dst: Vec<[f64; 3]> = src
                .iter()
                .map(|&p| truth.apply(p, convention, false))
                .collect();
            let rep = fit_helmert6(&src, &dst, Helmert6Params::default(), &opts).unwrap();
            assert_approx_eq!(f64, rep.params.tx, truth.tx, epsilon = 1e-8);
            assert_approx_eq!(f64, rep.params.ty, truth.ty, epsilon = 1e-8);
            assert_approx_eq!(f64, rep.params.tz, truth.tz, epsilon = 1e-8);
            assert_approx_eq!(f64, rep.params.rx, truth.rx, epsilon = 1e-11);
            assert_approx_eq!(f64, rep.params.ry, truth.ry, epsilon = 1e-11);
            assert_approx_eq!(f64, rep.params.rz, truth.rz, epsilon = 1e-11);
            assert!(rep.rmse < 1e-10);
        }
    }

    #[test]
    fn test_fit_helmert7_exact_large_angle() {
        let src = sample_points();
        let truth = Helmert7Params {
            tx: 10.0,
            ty: -20.0,
            tz: 30.0,
            rx: 15.0_f64.to_radians(),
            ry: -10.0_f64.to_radians(),
            rz: 25.0_f64.to_radians(),
            scale: 0.002,
        };
        let opts = HelmertOptions {
            exact: true,
            ..HelmertOptions::default()
        };
        let dst: Vec<[f64; 3]> = src
            .iter()
            .map(|&p| truth.apply(p, opts.convention, true))
            .collect();
        let rep = fit_helmert7(&src, &dst, Helmert7Params::default(), &opts).unwrap();
        assert_approx_eq!(f64, rep.params.tx, truth.tx, epsilon = 1e-8);
        assert_approx_eq!(f64, rep.params.ty, truth.ty, epsilon = 1e-8);
        assert_approx_eq!(f64, rep.params.tz, truth.tz, epsilon = 1e-8);
        assert_approx_eq!(f64, rep.params.rx, truth.rx, epsilon = 1e-10);
        assert_approx_eq!(f64, rep.params.ry, truth.ry, epsilon = 1e-10);
        assert_approx_eq!(f64, rep.params.rz, truth.rz, epsilon = 1e-10);
        assert_approx_eq!(f64, rep.params.scale, truth.scale, epsilon = 1e-10);
        assert!(rep.rmse < 1e-9);
    }

    #[test]
    fn test_fit_helmert7_large_ecef_centered() {
        // Regional network on Earth's surface (~6.37e6 m offset, ~10 km
        // spread).
        let base = [-2_764_000.0, 4_787_000.0, 3_170_000.0];
        let offsets = [
            [0.0, 0.0, 0.0],
            [10_000.0, 0.0, 0.0],
            [0.0, 10_000.0, 0.0],
            [0.0, 0.0, 10_000.0],
            [5_000.0, 7_000.0, -3_000.0],
            [-4_000.0, 6_000.0, 8_000.0],
        ];
        let src: Vec<[f64; 3]> = offsets
            .iter()
            .map(|o| [base[0] + o[0], base[1] + o[1], base[2] + o[2]])
            .collect();
        let truth = Helmert7Params {
            tx: 25.0,
            ty: -12.0,
            tz: 8.5,
            rx: 5e-6,
            ry: -3e-6,
            rz: 7e-6,
            scale: 2e-6,
        };
        let opts = HelmertOptions {
            center_points: true,
            exact: true,
            ..HelmertOptions::default()
        };
        let dst: Vec<[f64; 3]> = src
            .iter()
            .map(|&p| truth.apply(p, opts.convention, opts.exact))
            .collect();
        let rep = fit_helmert7(&src, &dst, Helmert7Params::default(), &opts).unwrap();
        assert_approx_eq!(f64, rep.params.tx, truth.tx, epsilon = 1e-4);
        assert_approx_eq!(f64, rep.params.ty, truth.ty, epsilon = 1e-4);
        assert_approx_eq!(f64, rep.params.tz, truth.tz, epsilon = 1e-4);
        assert_approx_eq!(f64, rep.params.rx, truth.rx, epsilon = 1e-10);
        assert_approx_eq!(f64, rep.params.ry, truth.ry, epsilon = 1e-10);
        assert_approx_eq!(f64, rep.params.rz, truth.rz, epsilon = 1e-10);
        assert_approx_eq!(f64, rep.params.scale, truth.scale, epsilon = 1e-10);
        assert!(rep.rmse < 1e-7);
    }

    #[test]
    fn test_validation_errors() {
        let src = sample_points();
        let opts = HelmertOptions::default();

        assert!(matches!(
            fit_helmert3(&src, &src[..3], Helmert3Params::default(), &opts),
            Err(FitError::LengthMismatch {
                source: 5,
                target: 3
            })
        ));
        assert!(matches!(
            fit_helmert7(&src[..2], &src[..2], Helmert7Params::default(), &opts),
            Err(FitError::InsufficientPoints {
                model: "helmert7",
                got: 2,
                min: 3
            })
        ));
        assert!(matches!(
            fit_helmert3(
                &[[f64::NAN, 0.0, 0.0]],
                &[[0.0, 0.0, 0.0]],
                Helmert3Params::default(),
                &opts
            ),
            Err(FitError::NonFiniteInput {
                field: "source_points"
            })
        ));
        assert!(matches!(
            fit_helmert3(
                &src,
                &src,
                Helmert3Params::default(),
                &HelmertOptions { ftol: -1.0, ..opts }
            ),
            Err(FitError::InvalidOption { .. })
        ));
    }

    #[test]
    fn test_towgs84_and_unit_helpers() {
        let p = Helmert7Params {
            tx: 1.0,
            ty: 2.0,
            tz: 3.0,
            rx: PI / (180.0 * 3600.0),
            ry: 0.0,
            rz: 0.0,
            scale: 1e-6,
        };
        let towgs = p.to_towgs84();
        assert_approx_eq!(f64, towgs[3], 1.0, epsilon = 1e-12);
        assert_approx_eq!(f64, towgs[6], 1.0, epsilon = 1e-12);
    }

    proptest! {
        #[test]
        fn test_helmert7_linear_recovery(
            tx in -100.0_f64..100.0,
            ty in -100.0_f64..100.0,
            tz in -100.0_f64..100.0,
            rx in -1e-3_f64..1e-3,
            ry in -1e-3_f64..1e-3,
            rz in -1e-3_f64..1e-3,
            scale in -1e-2_f64..1e-2,
        ) {
            let src = sample_points();
            let truth = Helmert7Params { tx, ty, tz, rx, ry, rz, scale };
            let opts = HelmertOptions::default();
            let dst: Vec<[f64; 3]> = src.iter().map(|&p| truth.apply(p, opts.convention, opts.exact)).collect();
            let rep = fit_helmert7(&src, &dst, Helmert7Params::default(), &opts).unwrap();
            assert_approx_eq!(f64, rep.params.tx, tx, epsilon = 1e-7);
            assert_approx_eq!(f64, rep.params.ty, ty, epsilon = 1e-7);
            assert_approx_eq!(f64, rep.params.tz, tz, epsilon = 1e-7);
            assert_approx_eq!(f64, rep.params.rx, rx, epsilon = 1e-9);
            assert_approx_eq!(f64, rep.params.ry, ry, epsilon = 1e-9);
            assert_approx_eq!(f64, rep.params.rz, rz, epsilon = 1e-9);
            assert_approx_eq!(f64, rep.params.scale, scale, epsilon = 1e-9);
        }
    }
}
