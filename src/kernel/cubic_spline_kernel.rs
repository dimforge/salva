use crate::kernel::Kernel;
use crate::math::Real;
use approx::AbsDiffEq;
use na::RealField;

/// The cubic spline smoothing kernel.
///
/// See <https://pysph.readthedocs.io/en/latest/reference/kernels.html>.
#[derive(Copy, Clone, Debug)]
pub struct CubicSplineKernel;

impl CubicSplineKernel {
    #[inline]
    fn normalizer(h: Real) -> Real {
        #[cfg(feature = "dim2")]
        {
            na::convert::<_, Real>(40.0 / 7.0) / (Real::pi() * h * h)
        }
        #[cfg(feature = "dim3")]
        {
            na::convert::<_, Real>(8.0) / (Real::pi() * h * h * h)
        }
    }
}

impl Kernel for CubicSplineKernel {
    #[inline]
    fn scalar_apply(r: Real, h: Real) -> Real {
        assert!(r >= na::zero::<Real>());

        let normalizer = Self::normalizer(h);
        let _2: Real = na::convert::<_, Real>(2.0);
        let q = r / h;

        let rhs = if q <= na::convert::<_, Real>(0.5) {
            let q2 = q * q;
            na::one::<Real>() + (q2 * q - q2) * na::convert::<_, Real>(6.0)
        } else if q <= na::one::<Real>() {
            let one_q = na::one::<Real>() - q;
            one_q * one_q * one_q * _2
        } else {
            na::zero::<Real>()
        };

        normalizer * rhs
    }

    #[inline]
    fn scalar_apply_diff(r: Real, h: Real) -> Real {
        assert!(r >= na::zero::<Real>());

        let normalizer = Self::normalizer(h);
        let _1: Real = na::convert::<_, Real>(1.0);
        let _2: Real = na::convert::<_, Real>(2.0);
        let _3: Real = na::convert::<_, Real>(3.0);
        let _eps: Real = na::convert::<_, Real>(1.0e-5);
        let q = r / h;

        let rhs = if q > _1 || q <= _eps {
            na::zero::<Real>()
        } else if q <= na::convert::<_, Real>(0.5) {
            (q * _3 - _2) * q * na::convert::<_, Real>(6.0)
        } else {
            // 0.5 < q <= 1.0
            let one_q = _1 - q;
            -one_q * one_q * na::convert::<_, Real>(6.0)
        };

        normalizer * rhs / h
    }

    #[inline]
    fn scalar_apply_with_inv_h(r: Real, h: Real, inv_h: Real) -> Real {
        assert!(r >= na::zero::<Real>());

        let normalizer = Self::normalizer(h);
        let q = r * inv_h;

        let rhs = if q <= na::convert::<_, Real>(0.5) {
            let q2 = q * q;
            na::one::<Real>() + (q2 * q - q2) * na::convert::<_, Real>(6.0)
        } else if r <= h {
            let one_q = (na::one::<Real>() - q).max(na::zero::<Real>());
            one_q * one_q * one_q * na::convert::<_, Real>(2.0)
        } else {
            na::zero::<Real>()
        };

        normalizer * rhs
    }

    #[inline]
    fn scalar_apply_diff_over_r(r: Real, h: Real, inv_h: Real) -> Real {
        assert!(r >= na::zero::<Real>());

        let q = r * inv_h;
        let _1 = na::one::<Real>();
        if r <= Real::default_epsilon() || r > h || r <= h * na::convert::<_, Real>(1.0e-5) {
            return na::zero::<Real>();
        }

        let normalizer = Self::normalizer(h);
        let six_norm_inv_h = normalizer * na::convert::<_, Real>(6.0) * inv_h;

        if q <= na::convert::<_, Real>(0.5) {
            // (normalizer * (3*q - 2) * q * 6 / h) / r == (6 * normalizer / h^2) * (3*q - 2)
            (q * na::convert::<_, Real>(3.0) - na::convert::<_, Real>(2.0))
                * (six_norm_inv_h * inv_h)
        } else {
            let one_q = (_1 - q).max(na::zero::<Real>());
            -(one_q * one_q) * six_norm_inv_h / r
        }
    }
}

#[cfg(test)]
mod tests {
    use super::CubicSplineKernel;
    use crate::kernel::{Kernel, Poly6Kernel, SpikyKernel, ViscosityKernel};
    use crate::math::{Real, Vector};
    use approx::AbsDiffEq;

    #[test]
    fn cubic_spline_inv_h_and_diff_over_r_parity() {
        let hs: [Real; 3] = [
            na::convert::<_, Real>(0.125),
            na::convert::<_, Real>(0.1),
            na::convert::<_, Real>(0.05),
        ];
        let qs: [Real; 13] = [
            na::convert::<_, Real>(0.0),
            na::convert::<_, Real>(1.0e-9),
            na::convert::<_, Real>(1.0e-6),
            na::convert::<_, Real>(1.0e-5),
            na::convert::<_, Real>(2.0e-5),
            na::convert::<_, Real>(0.1),
            na::convert::<_, Real>(0.25),
            na::convert::<_, Real>(0.5),
            na::convert::<_, Real>(0.5001),
            na::convert::<_, Real>(0.75),
            na::convert::<_, Real>(1.0),
            na::convert::<_, Real>(1.0001),
            na::convert::<_, Real>(2.0),
        ];
        let rel_tol: Real = if cfg!(feature = "f32") {
            na::convert::<_, Real>(1.0e-5)
        } else {
            na::convert::<_, Real>(1.0e-12)
        };

        for &h in &hs {
            let inv_h = na::one::<Real>() / h;
            for &q in &qs {
                let r = q * h;
                let w_ref = CubicSplineKernel::scalar_apply(r, h);
                let w_opt = CubicSplineKernel::scalar_apply_with_inv_h(r, h, inv_h);
                let w_err = (w_opt - w_ref).abs();
                let w_scale = w_ref.abs().max(na::one::<Real>());
                assert!(
                    w_err <= rel_tol * w_scale,
                    "weight mismatch at h={h}, q={q}: ref={w_ref}, opt={w_opt}"
                );

                let mut v = Vector::zeros();
                v[0] = r;
                let g_ref = CubicSplineKernel::apply_diff(v, h);
                let g_opt = v * CubicSplineKernel::scalar_apply_diff_over_r(r, h, inv_h);
                let g_err = (g_opt - g_ref).norm();
                let g_scale = g_ref.norm().max(na::one::<Real>());
                assert!(
                    g_err <= rel_tol * g_scale,
                    "gradient mismatch at h={h}, q={q}: ref={g_ref:?}, opt={g_opt:?}"
                );
            }

            // Very small non-zero r <= Real::default_epsilon() must yield zero derivative scale.
            let tiny = Real::default_epsilon() * na::convert::<_, Real>(0.5);
            assert_eq!(
                CubicSplineKernel::scalar_apply_diff_over_r(tiny, h, inv_h),
                na::zero::<Real>()
            );

            // At exact r == h, weight and gradient must remain non-negative / non-positive and finite.
            let w_at_h = CubicSplineKernel::scalar_apply_with_inv_h(h, h, inv_h);
            let dw_at_h = CubicSplineKernel::scalar_apply_diff_over_r(h, h, inv_h);
            assert!(w_at_h.is_finite() && w_at_h >= na::zero::<Real>());
            assert!(dw_at_h.is_finite() && dw_at_h <= na::zero::<Real>());
        }
    }

    #[test]
    fn poly6_spiky_viscosity_diff_over_r_parity() {
        let h: Real = na::convert::<_, Real>(0.1);
        let inv_h = na::one::<Real>() / h;
        let rel_tol: Real = if cfg!(feature = "f32") {
            na::convert::<_, Real>(1.0e-5)
        } else {
            na::convert::<_, Real>(1.0e-12)
        };

        for &q in &[
            na::convert::<_, Real>(0.0),
            na::convert::<_, Real>(0.25),
            na::convert::<_, Real>(0.75),
            na::convert::<_, Real>(1.0),
            na::convert::<_, Real>(1.5),
        ] {
            let r = q * h;
            let mut v = Vector::zeros();
            v[0] = r;

            for (g_ref, g_opt) in [
                (
                    Poly6Kernel::apply_diff(v, h),
                    v * Poly6Kernel::scalar_apply_diff_over_r(r, h, inv_h),
                ),
                (
                    SpikyKernel::apply_diff(v, h),
                    v * SpikyKernel::scalar_apply_diff_over_r(r, h, inv_h),
                ),
                (
                    ViscosityKernel::apply_diff(v, h),
                    v * ViscosityKernel::scalar_apply_diff_over_r(r, h, inv_h),
                ),
            ] {
                let err = (g_opt - g_ref).norm();
                let scale = g_ref.norm().max(na::one::<Real>());
                assert!(err <= rel_tol * scale, "ref={g_ref:?}, opt={g_opt:?}");
            }
        }
    }
}
