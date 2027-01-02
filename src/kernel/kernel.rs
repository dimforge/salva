use crate::math::{Real, Vector};
use approx::AbsDiffEq;
use na::Unit;

/// Kernel functions for performing approximations within the PBF/SPH methods.
pub trait Kernel: Send + Sync {
    /// Evaluates the kernel for the given scalar `r` and the reference support length `h`.
    fn scalar_apply(r: Real, h: Real) -> Real;
    /// Evaluates the kernel derivative for the given scalar `r` and the reference support length `h`.
    fn scalar_apply_diff(r: Real, h: Real) -> Real;

    /// Evaluates the kernel using a precomputed `inv_h = 1.0 / h`.
    #[inline]
    fn scalar_apply_with_inv_h(r: Real, h: Real, _inv_h: Real) -> Real {
        Self::scalar_apply(r, h)
    }

    /// Evaluates `scalar_apply_diff(r, h) / r` using a precomputed `inv_h = 1.0 / h`,
    /// returning `0.0` when `r <= Real::default_epsilon()`.
    #[inline]
    fn scalar_apply_diff_over_r(r: Real, h: Real, _inv_h: Real) -> Real {
        if r > Real::default_epsilon() {
            Self::scalar_apply_diff(r, h) / r
        } else {
            na::zero::<Real>()
        }
    }

    /// Evaluate the kernel for the given vector.
    #[inline]
    fn apply(v: Vector<Real>, h: Real) -> Real {
        Self::scalar_apply(v.norm(), h)
    }

    /// Differential wrt. the coordinates of `v`.
    #[inline]
    fn apply_diff(v: Vector<Real>, h: Real) -> Vector<Real> {
        if let Some((dir, norm)) = Unit::try_new_and_get(v, Real::default_epsilon()) {
            *dir * Self::scalar_apply_diff(norm, h)
        } else {
            Vector::zeros()
        }
    }

    /// Evaluate the kernel for the vector equal to `p1 - p2`.
    #[inline]
    fn points_apply(p1: &Vector<Real>, p2: &Vector<Real>, h: Real) -> Real {
        Self::apply(p1 - p2, h)
    }

    /// Differential wrt. the coordinates of `p1`.
    #[inline]
    fn points_apply_diff1(p1: &Vector<Real>, p2: &Vector<Real>, h: Real) -> Vector<Real> {
        Self::apply_diff(p1 - p2, h)
    }

    /// Differential wrt. the coordinates of `p2`.
    #[inline]
    fn points_apply_diff2(p1: &Vector<Real>, p2: &Vector<Real>, h: Real) -> Vector<Real> {
        -Self::apply_diff(p1 - p2, h)
    }
}
