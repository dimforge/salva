use crate::geometry::ParticlesContacts;
use crate::kernel::Kernel;
use crate::math::{Real, Vector};
use crate::object::{Boundary, Fluid};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[inline]
pub(crate) fn eval_contact_kernel<KernelDensity: Kernel, KernelGradient: Kernel>(
    pi: &Vector<Real>,
    pj: &Vector<Real>,
    kernel_radius: Real,
    inv_h: Real,
) -> (Real, Vector<Real>) {
    let v = pi - pj;
    let r = v.norm();
    let weight = KernelDensity::scalar_apply_with_inv_h(r, kernel_radius, inv_h);
    let diff_over_r = KernelGradient::scalar_apply_diff_over_r(r, kernel_radius, inv_h);
    let gradient = v * diff_over_r;
    (weight, gradient)
}

fn update_contacts_single<KernelDensity: Kernel, KernelGradient: Kernel>(
    contacts: &mut ParticlesContacts,
    pos_i: &[Vector<Real>],
    pos_j: &[Vector<Real>],
    kernel_radius: Real,
    inv_h: Real,
) {
    par_iter_mut!(contacts.contacts_mut()).for_each(|contacts| {
        for c in contacts.get_mut().unwrap() {
            let (weight, gradient) = eval_contact_kernel::<KernelDensity, KernelGradient>(
                &pos_i[c.i],
                &pos_j[c.j],
                kernel_radius,
                inv_h,
            );
            c.weight = weight;
            c.gradient = gradient;
        }
    });
}

pub fn update_fluid_contacts<KernelDensity: Kernel, KernelGradient: Kernel>(
    kernel_radius: Real,
    fluid_fluid_contacts: &mut [ParticlesContacts],
    fluid_boundary_contacts: &mut [ParticlesContacts],
    fluids: &[Fluid],
    boundaries: &[Boundary],
) {
    let inv_h = na::one::<Real>() / kernel_radius;

    if fluids.len() == 1 {
        let fpos = &fluids[0].positions;
        if let Some(contacts) = fluid_fluid_contacts.first_mut() {
            update_contacts_single::<KernelDensity, KernelGradient>(
                contacts,
                fpos,
                fpos,
                kernel_radius,
                inv_h,
            );
        }
    } else {
        for contacts in fluid_fluid_contacts.iter_mut() {
            par_iter_mut!(contacts.contacts_mut()).for_each(|contacts| {
                for c in contacts.get_mut().unwrap() {
                    let (weight, gradient) = eval_contact_kernel::<KernelDensity, KernelGradient>(
                        &fluids[c.i_model].positions[c.i],
                        &fluids[c.j_model].positions[c.j],
                        kernel_radius,
                        inv_h,
                    );
                    c.weight = weight;
                    c.gradient = gradient;
                }
            });
        }
    }

    if fluids.len() == 1 && boundaries.len() == 1 {
        if let Some(contacts) = fluid_boundary_contacts.first_mut() {
            update_contacts_single::<KernelDensity, KernelGradient>(
                contacts,
                &fluids[0].positions,
                &boundaries[0].positions,
                kernel_radius,
                inv_h,
            );
        }
    } else {
        for contacts in fluid_boundary_contacts.iter_mut() {
            par_iter_mut!(contacts.contacts_mut()).for_each(|contacts| {
                for c in contacts.get_mut().unwrap() {
                    let (weight, gradient) = eval_contact_kernel::<KernelDensity, KernelGradient>(
                        &fluids[c.i_model].positions[c.i],
                        &boundaries[c.j_model].positions[c.j],
                        kernel_radius,
                        inv_h,
                    );
                    c.weight = weight;
                    c.gradient = gradient;
                }
            });
        }
    }
}

pub fn update_boundary_contacts<KernelDensity: Kernel, KernelGradient: Kernel>(
    kernel_radius: Real,
    boundary_boundary_contacts: &mut [ParticlesContacts],
    boundaries: &[Boundary],
) {
    let inv_h = na::one::<Real>() / kernel_radius;

    if boundaries.len() == 1 {
        let bpos = &boundaries[0].positions;
        if let Some(contacts) = boundary_boundary_contacts.first_mut() {
            update_contacts_single::<KernelDensity, KernelGradient>(
                contacts,
                bpos,
                bpos,
                kernel_radius,
                inv_h,
            );
        }
    } else {
        for contacts in boundary_boundary_contacts.iter_mut() {
            par_iter_mut!(contacts.contacts_mut()).for_each(|contacts| {
                for c in contacts.get_mut().unwrap() {
                    let (weight, gradient) = eval_contact_kernel::<KernelDensity, KernelGradient>(
                        &boundaries[c.i_model].positions[c.i],
                        &boundaries[c.j_model].positions[c.j],
                        kernel_radius,
                        inv_h,
                    );
                    c.weight = weight;
                    c.gradient = gradient;
                }
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{eval_contact_kernel, update_boundary_contacts, update_fluid_contacts};
    use crate::geometry::{ContactManager, HGrid};
    use crate::kernel::{CubicSplineKernel, Kernel};
    use crate::math::{Real, Vector};
    use crate::object::interaction_groups::InteractionGroups;
    use crate::object::{Boundary, Fluid};

    #[test]
    fn eval_and_update_contacts_preserve_weight_and_gradient_direction() {
        let h: Real = na::convert::<_, Real>(0.1);
        let inv_h = na::one::<Real>() / h;
        let pi = Vector::repeat(na::convert::<_, Real>(0.06));
        let pj = Vector::repeat(na::convert::<_, Real>(0.02));

        let (w, g) =
            eval_contact_kernel::<CubicSplineKernel, CubicSplineKernel>(&pi, &pj, h, inv_h);
        let w_ref = CubicSplineKernel::apply(pi - pj, h);
        let g_ref = CubicSplineKernel::apply_diff(pi - pj, h);
        assert!((w - w_ref).abs() <= na::convert::<_, Real>(1.0e-5) * w_ref.abs().max(na::one()));
        // Gradient of a radially decreasing kernel at pi - pj must point opposite to pi - pj.
        assert!(g.dot(&(pi - pj)) < na::zero::<Real>());
        assert!(
            (g - g_ref).norm() <= na::convert::<_, Real>(1.0e-4) * g_ref.norm().max(na::one()),
            "gradient mismatch: got {g:?}, ref {g_ref:?}"
        );

        let fluids = vec![Fluid::new(
            vec![pi, pj],
            na::convert::<_, Real>(0.025),
            na::convert::<_, Real>(1000.0),
            InteractionGroups::default(),
        )];
        let boundaries = vec![Boundary::new(
            vec![Vector::repeat(na::convert::<_, Real>(0.03))],
            InteractionGroups::default(),
        )];

        let mut counters = crate::counters::Counters::new();
        let mut grid = HGrid::new(h);
        crate::geometry::insert_fluids_to_grid(&fluids, &mut grid);
        crate::geometry::insert_boundaries_to_grid(&boundaries, &mut grid);
        let mut cm = ContactManager::new();
        cm.update_contacts(&mut counters, h, &fluids, &boundaries, &mut grid);
        update_fluid_contacts::<CubicSplineKernel, CubicSplineKernel>(
            h,
            &mut cm.fluid_fluid_contacts,
            &mut cm.fluid_boundary_contacts,
            &fluids,
            &boundaries,
        );
        update_boundary_contacts::<CubicSplineKernel, CubicSplineKernel>(
            h,
            &mut cm.boundary_boundary_contacts,
            &boundaries,
        );

        let ff0 = cm.fluid_fluid_contacts[0]
            .particle_contacts(0)
            .read()
            .unwrap();
        let c_ff = ff0
            .iter()
            .find(|c| c.j == 1)
            .expect("expected 0->1 contact");
        assert_eq!(c_ff.weight, w);
        assert_eq!(c_ff.gradient, g);

        let fb0 = cm.fluid_boundary_contacts[0]
            .particle_contacts(0)
            .read()
            .unwrap();
        let c_fb = fb0
            .iter()
            .find(|c| c.j == 0)
            .expect("expected 0->b0 contact");
        let diff_fb = fluids[0].positions[0] - boundaries[0].positions[0];
        let g_fb_ref = CubicSplineKernel::apply_diff(diff_fb, h);
        assert!(c_fb.gradient.dot(&diff_fb) < na::zero::<Real>());
        assert!(
            (c_fb.gradient - g_fb_ref).norm()
                <= na::convert::<_, Real>(1.0e-4) * g_fb_ref.norm().max(na::one())
        );

        let bb0 = cm.boundary_boundary_contacts[0]
            .particle_contacts(0)
            .read()
            .unwrap();
        assert!(bb0.iter().all(|c| c.weight > na::zero::<Real>()));
    }
}
