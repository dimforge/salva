use crate::kernel::Kernel;
use crate::math::Real;
use approx::AbsDiffEq;
use na::RealField;

/// The Poly6 smoothing kernel.
///
/// Refer to "Particle-Based Fluid Simulation for Interactive Applications", Müller et al.
#[derive(Copy, Clone, Debug)]
pub struct Poly6Kernel;

impl Kernel for Poly6Kernel {
    #[inline]
    fn scalar_apply(r: Real, h: Real) -> Real {
        assert!(r >= na::zero::<Real>());

        #[cfg(feature = "dim2")]
        let normalizer = na::convert::<_, Real>(4.0) / (Real::pi() * h.powi(8));
        #[cfg(feature = "dim3")]
        let normalizer = na::convert::<_, Real>(315.0 / 64.0) / (Real::pi() * h.powi(9));

        if r <= h {
            let d = h * h - r * r;
            normalizer * (d * d * d)
        } else {
            na::zero::<Real>()
        }
    }

    #[inline]
    fn scalar_apply_diff(r: Real, h: Real) -> Real {
        assert!(r >= na::zero::<Real>());

        #[cfg(feature = "dim2")]
        let normalizer = na::convert::<_, Real>(4.0) / (Real::pi() * h.powi(8));
        #[cfg(feature = "dim3")]
        let normalizer = na::convert::<_, Real>(315.0 / 64.0) / (Real::pi() * h.powi(9));

        if r <= h {
            let d = h * h - r * r;
            normalizer * (d * d) * r * na::convert::<_, Real>(-6.0)
        } else {
            na::zero::<Real>()
        }
    }

    #[inline]
    fn scalar_apply_diff_over_r(r: Real, h: Real, _inv_h: Real) -> Real {
        assert!(r >= na::zero::<Real>());

        #[cfg(feature = "dim2")]
        let normalizer = na::convert::<_, Real>(4.0) / (Real::pi() * h.powi(8));
        #[cfg(feature = "dim3")]
        let normalizer = na::convert::<_, Real>(315.0 / 64.0) / (Real::pi() * h.powi(9));

        if r > Real::default_epsilon() && r <= h {
            let d = h * h - r * r;
            normalizer * (d * d) * na::convert::<_, Real>(-6.0)
        } else {
            na::zero::<Real>()
        }
    }
}
