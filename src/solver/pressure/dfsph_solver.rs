use std::marker::PhantomData;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use num::Zero;

use crate::counters::Counters;
use crate::geometry::{ContactManager, ParticlesContacts};
use crate::kernel::{CubicSplineKernel, Kernel};
use crate::math::{Real, Vector, DIM};
use crate::object::{Boundary, Fluid};
use crate::solver::{helper, PressureSolver};
use crate::TimestepManager;

macro_rules! for_each_particle_contacts {
    ($slice:expr, $ff:expr, $fb:expr, |$i:ident, $item:ident, $ff_c:ident, $fb_c:ident| $body:block) => {{
        #[cfg(not(feature = "parallel"))]
        {
            let ff_slice = $ff.contacts_mut();
            let fb_slice = $fb.contacts_mut();
            for ($i, $item) in $slice.iter_mut().enumerate() {
                let $ff_c = ff_slice[$i].get_mut().unwrap().as_slice();
                let $fb_c = fb_slice[$i].get_mut().unwrap().as_slice();
                $body
            }
        }
        #[cfg(feature = "parallel")]
        {
            $slice.par_iter_mut().enumerate().for_each(|($i, $item)| {
                let ff_guard = $ff.particle_contacts($i).read().unwrap();
                let fb_guard = $fb.particle_contacts($i).read().unwrap();
                let $ff_c = ff_guard.as_slice();
                let $fb_c = fb_guard.as_slice();
                $body
            });
        }
    }};
}

macro_rules! reduce_sum_particle_contacts {
    ($slice:expr, $ff:expr, $fb:expr, |$i:ident, $item:ident, $ff_c:ident, $fb_c:ident| $body:block) => {{
        #[cfg(not(feature = "parallel"))]
        {
            let ff_slice = $ff.contacts_mut();
            let fb_slice = $fb.contacts_mut();
            let mut acc = na::zero::<Real>();
            for ($i, $item) in $slice.iter_mut().enumerate() {
                let $ff_c = ff_slice[$i].get_mut().unwrap().as_slice();
                let $fb_c = fb_slice[$i].get_mut().unwrap().as_slice();
                acc += { $body };
            }
            acc
        }
        #[cfg(feature = "parallel")]
        {
            $slice
                .par_iter_mut()
                .enumerate()
                .map(|($i, $item)| {
                    let ff_guard = $ff.particle_contacts($i).read().unwrap();
                    let fb_guard = $fb.particle_contacts($i).read().unwrap();
                    let $ff_c = ff_guard.as_slice();
                    let $fb_c = fb_guard.as_slice();
                    $body
                })
                .reduce(|| na::zero::<Real>(), |a, b| a + b)
        }
    }};
}

/// Tuning parameters for the DFSPH solver.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DfsphParameters {
    /// Minimum number of pressure iterations.
    pub min_pressure_iter: usize,
    /// Maximum number of pressure iterations.
    pub max_pressure_iter: usize,
    /// Maximum acceptable density error.
    pub max_density_error: Real,
    /// Minimum number of divergence iterations.
    pub min_divergence_iter: usize,
    /// Maximum number of divergence iterations.
    pub max_divergence_iter: usize,
    /// Maximum acceptable divergence error.
    pub max_divergence_error: Real,
}

impl Default for DfsphParameters {
    fn default() -> Self {
        Self {
            min_pressure_iter: 1,
            max_pressure_iter: 50,
            max_density_error: na::convert::<_, Real>(0.05),
            min_divergence_iter: 1,
            max_divergence_iter: 50,
            max_divergence_error: na::convert::<_, Real>(0.1),
        }
    }
}

/// A DFSPH (Divergence Free Smoothed Particle Hydrodynamics) pressure solver.
pub struct DFSPHSolver<
    KernelDensity: Kernel = CubicSplineKernel,
    KernelGradient: Kernel = CubicSplineKernel,
> {
    /// Minimum number of iterations that must be executed for pressure resolution.
    pub min_pressure_iter: usize,
    /// Maximum number of iterations that must be executed for pressure resolution.
    pub max_pressure_iter: usize,
    /// Maximum acceptable density error (in percents).
    ///
    /// The pressure solver will continue iterating until the density error drops bellow this
    /// threshold, or until the maximum number of pressure iterations is reached.
    pub max_density_error: Real,
    /// Minimum number of iterations that must be executed for divergence resolution.
    pub min_divergence_iter: usize,
    /// Maximum number of iterations that must be executed for divergence resolution.
    pub max_divergence_iter: usize,
    /// Maximum acceptable divergence error (in percents).
    ///
    /// The pressure solver will continue iterating until the divergence error drops bellow this
    /// threshold, or until the maximum number of pressure iterations is reached.
    pub max_divergence_error: Real,
    min_neighbors_for_divergence_solve: usize,
    alphas: Vec<Vec<Real>>,
    densities: Vec<Vec<Real>>,
    predicted_densities: Vec<Vec<Real>>,
    divergences: Vec<Vec<Real>>,
    velocity_changes: Vec<Vec<Vector<Real>>>,
    predicted_velocities: Vec<Vec<Vector<Real>>>,
    k_factors: Vec<Vec<Real>>,
    particle_masses: Vec<Vec<Real>>,
    phantoms: PhantomData<(KernelDensity, KernelGradient)>,
}

impl<KernelDensity, KernelGradient> DFSPHSolver<KernelDensity, KernelGradient>
where
    KernelDensity: Kernel,
    KernelGradient: Kernel,
{
    /// Initialize a new DFSPH pressure solver.
    pub fn new() -> Self {
        let parameters = DfsphParameters::default();
        Self {
            min_pressure_iter: parameters.min_pressure_iter,
            max_pressure_iter: parameters.max_pressure_iter,
            max_density_error: parameters.max_density_error,
            min_divergence_iter: parameters.min_divergence_iter,
            max_divergence_iter: parameters.max_divergence_iter,
            max_divergence_error: parameters.max_divergence_error,
            min_neighbors_for_divergence_solve: if DIM == 2 { 6 } else { 20 },
            alphas: Vec::new(),
            densities: Vec::new(),
            predicted_densities: Vec::new(),
            divergences: Vec::new(),
            velocity_changes: Vec::new(),
            predicted_velocities: Vec::new(),
            k_factors: Vec::new(),
            particle_masses: Vec::new(),
            phantoms: PhantomData,
        }
    }

    /// Initialize a new DFSPH pressure solver with custom parameters.
    pub fn with_parameters(parameters: DfsphParameters) -> Self {
        let mut solver = Self::new();
        solver.set_parameters(parameters);
        solver
    }

    /// Current tuning parameters.
    pub fn parameters(&self) -> DfsphParameters {
        DfsphParameters {
            min_pressure_iter: self.min_pressure_iter,
            max_pressure_iter: self.max_pressure_iter,
            max_density_error: self.max_density_error,
            min_divergence_iter: self.min_divergence_iter,
            max_divergence_iter: self.max_divergence_iter,
            max_divergence_error: self.max_divergence_error,
        }
    }

    /// Set tuning parameters.
    pub fn set_parameters(&mut self, parameters: DfsphParameters) {
        self.max_pressure_iter = parameters.max_pressure_iter.max(1);
        self.min_pressure_iter = parameters.min_pressure_iter.min(self.max_pressure_iter);
        self.max_density_error = parameters.max_density_error;
        self.max_divergence_iter = parameters.max_divergence_iter.max(1);
        self.min_divergence_iter = parameters.min_divergence_iter.min(self.max_divergence_iter);
        self.max_divergence_error = parameters.max_divergence_error;
    }

    fn compute_boundary_volumes(
        &mut self,
        boundary_boundary_contacts: &[ParticlesContacts],
        boundaries: &mut [Boundary],
    ) {
        for boundary_id in 0..boundaries.len() {
            par_iter_mut!(boundaries[boundary_id].volumes)
                .enumerate()
                .for_each(|(i, volume)| {
                    let mut denominator = na::zero::<Real>();

                    for c in boundary_boundary_contacts[boundary_id]
                        .particle_contacts(i)
                        .read()
                        .unwrap()
                        .iter()
                    {
                        denominator += c.weight;
                    }

                    if denominator.is_zero() {
                        *volume = na::zero();
                    } else {
                        *volume = na::one::<Real>() / denominator;
                    }
                })
        }
    }

    fn update_particle_masses(&mut self, fluids: &[Fluid]) {
        for (fluid, masses) in fluids.iter().zip(self.particle_masses.iter_mut()) {
            let density0 = fluid.density0;
            for (m, &v) in masses.iter_mut().zip(fluid.volumes.iter()) {
                *m = v * density0;
            }
        }
    }

    fn update_predicted_velocities(&mut self, fluids: &[Fluid]) {
        for (fluid, vel_changes, pred_vels) in itertools::multizip((
            fluids.iter(),
            self.velocity_changes.iter(),
            self.predicted_velocities.iter_mut(),
        )) {
            for ((pv, v), dv) in pred_vels
                .iter_mut()
                .zip(fluid.velocities.iter())
                .zip(vel_changes.iter())
            {
                *pv = *v + *dv;
            }
        }
    }

    fn compute_predicted_densities(
        &mut self,
        timestep: &TimestepManager,
        fluid_fluid_contacts: &mut [ParticlesContacts],
        fluid_boundary_contacts: &mut [ParticlesContacts],
        fluids: &[Fluid],
        boundaries: &[Boundary],
    ) -> Real {
        self.update_predicted_velocities(fluids);
        let predicted_velocities = &self.predicted_velocities;
        let particle_masses = &self.particle_masses;
        let densities = &self.densities;
        let dt = timestep.dt();
        let mut max_error = na::zero::<Real>();

        for fluid_id in 0..fluids.len() {
            let fluid_i = &fluids[fluid_id];
            let density0 = fluid_i.density0;
            let ff_contacts = &mut fluid_fluid_contacts[fluid_id];
            let fb_contacts = &mut fluid_boundary_contacts[fluid_id];
            let pred_vels_i = &predicted_velocities[fluid_id];
            let densities_i = &densities[fluid_id];

            let err = reduce_sum_particle_contacts!(
                self.predicted_densities[fluid_id],
                ff_contacts,
                fb_contacts,
                |i, predicted_density, ff, fb| {
                    let vi = pred_vels_i[i];
                    let mut delta = na::zero::<Real>();

                    for c in ff {
                        let vj = predicted_velocities[c.j_model][c.j];
                        delta += particle_masses[c.j_model][c.j] * (vi - vj).dot(&c.gradient);
                    }

                    for c in fb {
                        let b = &boundaries[c.j_model];
                        let vj = b.velocities[c.j];
                        delta += b.volumes[c.j] * density0 * (vi - vj).dot(&c.gradient);
                    }

                    *predicted_density = densities_i[i] + delta * dt;
                    assert!(!predicted_density.is_zero());

                    if *predicted_density < density0 {
                        na::zero::<Real>()
                    } else {
                        *predicted_density / density0 - na::one::<Real>()
                    }
                }
            );

            let nparts = fluid_i.num_particles();
            if nparts != 0 {
                max_error = max_error.max(err / na::convert::<_, Real>(nparts as f64));
            }
        }

        max_error
    }

    // NOTE: this actually computes alpha_i / density_i
    fn compute_alphas(
        &mut self,
        fluid_fluid_contacts: &mut [ParticlesContacts],
        fluid_boundary_contacts: &mut [ParticlesContacts],
        fluids: &[Fluid],
        boundaries: &[Boundary],
    ) {
        let particle_masses = &self.particle_masses;
        for fluid_id in 0..fluids.len() {
            let ff_contacts = &mut fluid_fluid_contacts[fluid_id];
            let fb_contacts = &mut fluid_boundary_contacts[fluid_id];
            let alphas_i = &mut self.alphas[fluid_id];
            let density0 = fluids[fluid_id].density0;

            for_each_particle_contacts!(
                alphas_i,
                ff_contacts,
                fb_contacts,
                |i, alpha_i, ff, fb| {
                    let mut grad_sum = Vector::zeros();
                    let mut squared_grad_sum = na::zero::<Real>();

                    for c in ff {
                        let grad_i = c.gradient * particle_masses[c.j_model][c.j];
                        squared_grad_sum += grad_i.norm_squared();
                        grad_sum += grad_i;
                    }

                    for c in fb {
                        let grad_i = c.gradient * boundaries[c.j_model].volumes[c.j] * density0;
                        squared_grad_sum += grad_i.norm_squared();
                        grad_sum += grad_i;
                    }

                    let denominator = squared_grad_sum + grad_sum.norm_squared();

                    if denominator <= na::convert::<_, Real>(1.0e-5) {
                        *alpha_i = na::zero::<Real>();
                    } else {
                        *alpha_i = na::one::<Real>() / denominator;
                    }
                }
            );
        }
    }

    fn compute_velocity_changes(
        &mut self,
        timestep: &TimestepManager,
        fluid_fluid_contacts: &mut [ParticlesContacts],
        fluid_boundary_contacts: &mut [ParticlesContacts],
        fluids: &[Fluid],
        boundaries: &[Boundary],
    ) {
        let zero = na::zero::<Real>();
        for (fluid, pred_dens, alphas, ks) in itertools::multizip((
            fluids.iter(),
            self.predicted_densities.iter(),
            self.alphas.iter(),
            self.k_factors.iter_mut(),
        )) {
            let density0 = fluid.density0;
            for ((k, &rho), &alpha) in ks.iter_mut().zip(pred_dens.iter()).zip(alphas.iter()) {
                *k = ((rho - density0) * alpha).max(zero);
            }
        }

        let k_factors = &self.k_factors;
        let particle_masses = &self.particle_masses;
        let inv_dt = timestep.inv_dt();

        for (fluid_id, fluid1) in fluids.iter().enumerate() {
            let density0 = fluid1.density0;
            let k_i_slice = &k_factors[fluid_id];
            let masses_i = &particle_masses[fluid_id];
            let ff_contacts = &mut fluid_fluid_contacts[fluid_id];
            let fb_contacts = &mut fluid_boundary_contacts[fluid_id];

            for_each_particle_contacts!(
                self.velocity_changes[fluid_id],
                ff_contacts,
                fb_contacts,
                |i, velocity_change, ff, fb| {
                    let ki = k_i_slice[i];

                    for c in ff {
                        let kij = ki + k_factors[c.j_model][c.j];
                        if kij > zero {
                            let coeff = kij * particle_masses[c.j_model][c.j];
                            *velocity_change -= c.gradient * (coeff * inv_dt);
                        }
                    }

                    if ki > zero {
                        let particle_mass = masses_i[i];
                        for c in fb {
                            let b = &boundaries[c.j_model];
                            let coeff = ki * b.volumes[c.j] * density0;
                            let delta = c.gradient * (coeff * inv_dt);

                            *velocity_change -= delta;
                            b.apply_force(c.j, delta * (inv_dt * particle_mass));
                        }
                    }
                }
            );
        }
    }

    fn compute_divergences(
        &mut self,
        fluid_fluid_contacts: &mut [ParticlesContacts],
        fluid_boundary_contacts: &mut [ParticlesContacts],
        fluids: &[Fluid],
        boundaries: &[Boundary],
    ) -> Real {
        self.update_predicted_velocities(fluids);
        let predicted_velocities = &self.predicted_velocities;
        let particle_masses = &self.particle_masses;
        let min_neighbors_for_divergence_solve = self.min_neighbors_for_divergence_solve;
        let mut max_error = na::zero::<Real>();

        for fluid_id in 0..fluids.len() {
            let ff_contacts = &mut fluid_fluid_contacts[fluid_id];
            let fb_contacts = &mut fluid_boundary_contacts[fluid_id];
            let divergences_i = &mut self.divergences[fluid_id];
            let fluid_i = &fluids[fluid_id];
            let density0 = fluid_i.density0;
            let pred_vels_i = &predicted_velocities[fluid_id];

            let err = reduce_sum_particle_contacts!(
                divergences_i,
                ff_contacts,
                fb_contacts,
                |i, divergence_i, ff, fb| {
                    if ff.len() + fb.len() < min_neighbors_for_divergence_solve {
                        *divergence_i = na::zero::<Real>();
                        na::zero::<Real>()
                    } else {
                        let v_i = pred_vels_i[i];
                        let mut div = na::zero::<Real>();

                        for c in ff {
                            let v_j = predicted_velocities[c.j_model][c.j];
                            let dvel = v_i - v_j;
                            div += dvel.dot(&c.gradient) * particle_masses[c.j_model][c.j];
                        }

                        for c in fb {
                            div += v_i.dot(&c.gradient)
                                * boundaries[c.j_model].volumes[c.j]
                                * density0;
                        }

                        let clamped = div.max(na::zero::<Real>());
                        *divergence_i = clamped;
                        clamped / density0
                    }
                }
            );

            let nparts = fluid_i.num_particles();
            if nparts != 0 {
                max_error = max_error.max(err / na::convert::<_, Real>(nparts as f64));
            }
        }

        max_error
    }

    fn compute_velocity_changes_for_divergence(
        &mut self,
        timestep: &TimestepManager,
        fluid_fluid_contacts: &mut [ParticlesContacts],
        fluid_boundary_contacts: &mut [ParticlesContacts],
        fluids: &[Fluid],
        boundaries: &[Boundary],
    ) {
        for (divs, alphas, ks) in itertools::multizip((
            self.divergences.iter(),
            self.alphas.iter(),
            self.k_factors.iter_mut(),
        )) {
            for ((k, &div), &alpha) in ks.iter_mut().zip(divs.iter()).zip(alphas.iter()) {
                *k = div * alpha;
            }
        }

        let k_factors = &self.k_factors;
        let particle_masses = &self.particle_masses;
        let neg_inv_dt = -timestep.inv_dt();

        for (fluid_id, fluid1) in fluids.iter().enumerate() {
            let density0 = fluid1.density0;
            let k_i_slice = &k_factors[fluid_id];
            let masses_i = &particle_masses[fluid_id];
            let ff_contacts = &mut fluid_fluid_contacts[fluid_id];
            let fb_contacts = &mut fluid_boundary_contacts[fluid_id];

            for_each_particle_contacts!(
                self.velocity_changes[fluid_id],
                ff_contacts,
                fb_contacts,
                |i, velocity_change, ff, fb| {
                    let ki = k_i_slice[i];

                    for c in ff {
                        let kj = k_factors[c.j_model][c.j];
                        let coeff = -(ki + kj) * particle_masses[c.j_model][c.j];
                        *velocity_change += c.gradient * coeff;
                    }

                    let particle_mass = masses_i[i];
                    for c in fb {
                        let boundary2 = &boundaries[c.j_model];
                        let coeff = -ki * boundary2.volumes[c.j] * density0;
                        let delta = c.gradient * coeff;
                        *velocity_change += delta;
                        boundary2.apply_force(c.j, delta * (neg_inv_dt * particle_mass));
                    }
                }
            );
        }
    }

    fn update_positions(&mut self, timestep: &TimestepManager, fluids: &mut [Fluid]) {
        for (fluid, velocity_changes) in fluids.iter_mut().zip(self.velocity_changes.iter()) {
            par_iter_mut!(fluid.positions)
                .zip(par_iter!(fluid.velocities))
                .zip(par_iter!(velocity_changes))
                .for_each(|((pos, vel), delta)| {
                    *pos += (*vel + delta) * timestep.dt();
                })
        }
    }

    fn update_velocities(&mut self, fluids: &mut [Fluid]) {
        for (fluid, delta) in fluids.iter_mut().zip(self.velocity_changes.iter()) {
            par_iter_mut!(fluid.velocities)
                .zip(par_iter!(delta))
                .for_each(|(vel, delta)| {
                    *vel += delta;
                })
        }
    }

    fn pressure_solve(
        &mut self,
        timestep: &TimestepManager,
        contact_manager: &mut ContactManager,
        fluids: &mut [Fluid],
        boundaries: &[Boundary],
    ) {
        for i in 0..self.max_pressure_iter {
            let avg_err = self.compute_predicted_densities(
                timestep,
                &mut contact_manager.fluid_fluid_contacts,
                &mut contact_manager.fluid_boundary_contacts,
                fluids,
                boundaries,
            );

            if avg_err <= self.max_density_error && i >= self.min_pressure_iter {
                break;
            }

            self.compute_velocity_changes(
                timestep,
                &mut contact_manager.fluid_fluid_contacts,
                &mut contact_manager.fluid_boundary_contacts,
                fluids,
                boundaries,
            );
        }
    }

    fn divergence_solve(
        &mut self,
        counters: &mut Counters,
        timestep: &TimestepManager,
        contact_manager: &mut ContactManager,
        fluids: &mut [Fluid],
        boundaries: &[Boundary],
    ) {
        for i in 0..self.max_divergence_iter {
            let avg_err = self.compute_divergences(
                &mut contact_manager.fluid_fluid_contacts,
                &mut contact_manager.fluid_boundary_contacts,
                fluids,
                boundaries,
            );

            let max_err =
                self.max_divergence_error * timestep.inv_dt() * na::convert::<_, Real>(0.01);
            if avg_err <= max_err && i >= self.min_divergence_iter {
                break;
            }

            counters.custom.resume();

            self.compute_velocity_changes_for_divergence(
                timestep,
                &mut contact_manager.fluid_fluid_contacts,
                &mut contact_manager.fluid_boundary_contacts,
                fluids,
                boundaries,
            );
            counters.custom.pause();
        }
    }

    fn integrate_and_clear_accelerations(
        &mut self,
        timestep: &TimestepManager,
        fluids: &mut [Fluid],
    ) {
        for (velocity_changes, fluid) in self.velocity_changes.iter_mut().zip(fluids.iter_mut()) {
            par_iter_mut!(velocity_changes)
                .zip(par_iter_mut!(fluid.accelerations))
                .for_each(|(velocity_change, acceleration)| {
                    *velocity_change += *acceleration * timestep.dt();
                    acceleration.fill(na::zero::<Real>());
                })
        }
    }
}

impl<KernelDensity, KernelGradient> PressureSolver for DFSPHSolver<KernelDensity, KernelGradient>
where
    KernelDensity: Kernel,
    KernelGradient: Kernel,
{
    fn dfsph_parameters(&self) -> Option<DfsphParameters> {
        Some(self.parameters())
    }

    fn set_dfsph_parameters(&mut self, parameters: DfsphParameters) -> bool {
        self.set_parameters(parameters);
        true
    }

    fn init_with_fluids(&mut self, fluids: &[Fluid]) {
        // Resize every buffer.
        self.alphas.resize(fluids.len(), Vec::new());
        self.densities.resize(fluids.len(), Vec::new());
        self.predicted_densities.resize(fluids.len(), Vec::new());
        self.divergences.resize(fluids.len(), Vec::new());
        self.velocity_changes.resize(fluids.len(), Vec::new());
        self.predicted_velocities.resize(fluids.len(), Vec::new());
        self.k_factors.resize(fluids.len(), Vec::new());
        self.particle_masses.resize(fluids.len(), Vec::new());

        for (
            fluid,
            alphas,
            densities,
            predicted_densities,
            divergences,
            velocity_changes,
            predicted_velocities,
            k_factors,
            particle_masses,
        ) in itertools::multizip((
            fluids.iter(),
            self.alphas.iter_mut(),
            self.densities.iter_mut(),
            self.predicted_densities.iter_mut(),
            self.divergences.iter_mut(),
            self.velocity_changes.iter_mut(),
            self.predicted_velocities.iter_mut(),
            self.k_factors.iter_mut(),
            self.particle_masses.iter_mut(),
        )) {
            alphas.resize(fluid.num_particles(), na::zero::<Real>());
            densities.resize(fluid.num_particles(), na::zero::<Real>());
            predicted_densities.resize(fluid.num_particles(), na::zero::<Real>());
            divergences.resize(fluid.num_particles(), na::zero::<Real>());
            velocity_changes.resize(fluid.num_particles(), Vector::zeros());
            predicted_velocities.resize(fluid.num_particles(), Vector::zeros());
            k_factors.resize(fluid.num_particles(), na::zero::<Real>());
            particle_masses.resize(fluid.num_particles(), na::zero::<Real>());

            if fluid.num_deleted_particles() != 0 {
                crate::helper::filter_from_mask(fluid.deleted_particles_mask(), alphas);
                crate::helper::filter_from_mask(fluid.deleted_particles_mask(), densities);
                crate::helper::filter_from_mask(
                    fluid.deleted_particles_mask(),
                    predicted_densities,
                );
                crate::helper::filter_from_mask(fluid.deleted_particles_mask(), divergences);
                crate::helper::filter_from_mask(fluid.deleted_particles_mask(), velocity_changes);
                crate::helper::filter_from_mask(
                    fluid.deleted_particles_mask(),
                    predicted_velocities,
                );
                crate::helper::filter_from_mask(fluid.deleted_particles_mask(), k_factors);
                crate::helper::filter_from_mask(fluid.deleted_particles_mask(), particle_masses);
            }
        }
    }

    fn init_with_boundaries(&mut self, _boundaries: &[Boundary]) {}

    fn predict_advection(
        &mut self,
        timestep: &TimestepManager,
        kernel_radius: Real,
        contact_manager: &ContactManager,
        gravity: &Vector<Real>,
        fluids: &mut [Fluid],
        boundaries: &[Boundary],
    ) {
        for fluid in fluids.iter_mut() {
            par_iter_mut!(fluid.accelerations).for_each(|acceleration| {
                *acceleration += gravity;
            })
        }

        for (fluid, fluid_fluid_contacts, fluid_boundary_contacts, densities) in
            itertools::multizip((
                &mut *fluids,
                &contact_manager.fluid_fluid_contacts,
                &contact_manager.fluid_boundary_contacts,
                &self.densities,
            ))
        {
            let mut forces = std::mem::replace(&mut fluid.nonpressure_forces, Vec::new());

            for np_force in &mut forces {
                np_force.solve(
                    timestep,
                    kernel_radius,
                    fluid_fluid_contacts,
                    fluid_boundary_contacts,
                    fluid,
                    boundaries,
                    densities,
                );
            }

            fluid.nonpressure_forces = forces;
        }
    }

    fn evaluate_kernels(
        &mut self,
        kernel_radius: Real,
        contact_manager: &mut ContactManager,
        fluids: &[Fluid],
        boundaries: &[Boundary],
    ) {
        helper::update_fluid_contacts::<KernelDensity, KernelGradient>(
            kernel_radius,
            &mut contact_manager.fluid_fluid_contacts,
            &mut contact_manager.fluid_boundary_contacts,
            fluids,
            boundaries,
        );

        helper::update_boundary_contacts::<KernelDensity, KernelGradient>(
            kernel_radius,
            &mut contact_manager.boundary_boundary_contacts,
            boundaries,
        );
    }

    fn compute_densities(
        &mut self,
        contact_manager: &ContactManager,
        fluids: &[Fluid],
        boundaries: &mut [Boundary],
    ) {
        self.compute_boundary_volumes(&contact_manager.boundary_boundary_contacts, boundaries);

        for fluid_id in 0..fluids.len() {
            par_iter_mut!(self.densities[fluid_id])
                .enumerate()
                .for_each(|(i, density)| {
                    *density = na::zero::<Real>();

                    for c in contact_manager.fluid_fluid_contacts[fluid_id]
                        .particle_contacts(i)
                        .read()
                        .unwrap()
                        .iter()
                    {
                        *density += fluids[c.j_model].particle_mass(c.j) * c.weight;
                    }

                    for c in contact_manager.fluid_boundary_contacts[fluid_id]
                        .particle_contacts(i)
                        .read()
                        .unwrap()
                        .iter()
                    {
                        *density += boundaries[c.j_model].volumes[c.j]
                            * fluids[c.i_model].density0
                            * c.weight;
                    }

                    assert!(!density.is_zero());
                })
        }
    }

    fn step(
        &mut self,
        counters: &mut Counters,
        timestep: &mut TimestepManager,
        gravity: &Vector<Real>,
        contact_manager: &mut ContactManager,
        kernel_radius: Real,
        fluids: &mut [Fluid],
        boundaries: &[Boundary],
    ) {
        counters.solver.pressure_resolution_time.resume();

        self.update_particle_masses(fluids);

        self.compute_alphas(
            &mut contact_manager.fluid_fluid_contacts,
            &mut contact_manager.fluid_boundary_contacts,
            fluids,
            boundaries,
        );

        self.divergence_solve(counters, timestep, contact_manager, fluids, boundaries);

        self.update_velocities(fluids);
        self.velocity_changes
            .iter_mut()
            .for_each(|vs| vs.iter_mut().for_each(|v| v.fill(na::zero::<Real>())));

        self.predict_advection(
            timestep,
            kernel_radius,
            contact_manager,
            gravity,
            fluids,
            boundaries,
        );

        timestep.advance(fluids);

        self.integrate_and_clear_accelerations(timestep, fluids);
        self.pressure_solve(timestep, contact_manager, fluids, boundaries);
        self.update_positions(timestep, fluids);
        counters.solver.pressure_resolution_time.pause();
    }
}

#[cfg(test)]
mod tests {
    use super::DFSPHSolver;
    use crate::kernel::{CubicSplineKernel, Poly6Kernel, SpikyKernel};
    use crate::math::{Real, Vector};
    use crate::object::interaction_groups::InteractionGroups;
    use crate::object::{Boundary, Fluid};
    use crate::solver::ArtificialViscosity;
    use crate::LiquidWorld;

    fn grid_positions(
        nx: usize,
        ny: usize,
        offset_x: Real,
        offset_y: Real,
        diam: Real,
    ) -> Vec<Vector<Real>> {
        let mut pts = Vec::new();
        #[cfg(feature = "dim2")]
        {
            for i in 0..nx {
                for j in 0..ny {
                    pts.push(Vector::new(
                        offset_x + na::convert::<_, Real>(i as f64) * diam,
                        offset_y + na::convert::<_, Real>(j as f64) * diam,
                    ));
                }
            }
        }
        #[cfg(feature = "dim3")]
        {
            for i in 0..nx {
                for j in 0..ny {
                    for k in 0..nx {
                        pts.push(Vector::new(
                            offset_x + na::convert::<_, Real>(i as f64) * diam,
                            offset_y + na::convert::<_, Real>(j as f64) * diam,
                            offset_x + na::convert::<_, Real>(k as f64) * diam,
                        ));
                    }
                }
            }
        }
        pts
    }

    fn gravity() -> Vector<Real> {
        let mut g = Vector::zeros();
        g[1] = na::convert::<_, Real>(-9.81);
        g
    }

    #[test]
    fn dfsph_step_multi_fluid_boundary_and_deletion() {
        let r: Real = na::convert::<_, Real>(0.025);
        let diam = r * na::convert::<_, Real>(2.0);
        let dt: Real = na::convert::<_, Real>(1.0 / 200.0);
        let density0: Real = na::convert::<_, Real>(1000.0);

        let mut world = LiquidWorld::new(
            DFSPHSolver::<CubicSplineKernel, CubicSplineKernel>::new(),
            r,
            na::convert::<_, Real>(2.0),
            na::one::<Real>(),
        );

        let mut f0 = Fluid::new(
            grid_positions(4, 4, na::zero(), diam, diam),
            r,
            density0,
            InteractionGroups::default(),
        );
        f0.nonpressure_forces
            .push(Box::new(ArtificialViscosity::new(na::one(), na::zero())));
        let h0 = world.add_fluid(f0);

        let f1 = Fluid::new(
            grid_positions(3, 3, na::convert(0.25), diam, diam),
            r,
            density0,
            InteractionGroups::default(),
        );
        let _h1 = world.add_fluid(f1);

        let bpos = grid_positions(8, 1, na::convert(-0.1), na::zero(), diam);
        let _hb = world.add_boundary(Boundary::new(bpos, InteractionGroups::default()));

        let g = gravity();
        for _ in 0..8 {
            world.step(dt, &g);
        }

        // Verify finite state, gravity response, and non-trivial pressure correction
        // (free fall alone would leave lateral velocity at zero and vy == g_y * 8 * dt).
        let free_fall_vy = g[1] * dt * na::convert::<_, Real>(8.0);
        let mut max_lateral_speed: Real = na::zero();
        let mut max_vy_deviation: Real = na::zero();
        for f in world.fluids().as_slice() {
            for (p, v) in f.positions.iter().zip(f.velocities.iter()) {
                assert!(p.iter().all(|x| x.is_finite()));
                assert!(v.iter().all(|x| x.is_finite()));
                max_lateral_speed = max_lateral_speed.max(v[0].abs());
                max_vy_deviation = max_vy_deviation.max((v[1] - free_fall_vy).abs());
            }
        }
        assert!(
            max_lateral_speed > na::convert::<_, Real>(1.0e-3),
            "expected DFSPH pressure forces to generate lateral spread, got {max_lateral_speed}"
        );
        assert!(
            max_vy_deviation > na::convert::<_, Real>(1.0e-2),
            "expected DFSPH pressure correction to deviate from free fall, got {max_vy_deviation}"
        );

        // Exercise particle deletion filtering across all solver scratch buffers.
        let initial_len = world.fluids().get(h0).unwrap().num_particles();
        world
            .fluids_mut()
            .get_mut(h0)
            .unwrap()
            .delete_particle_at_next_timestep(0);
        world.step(dt, &g);
        assert_eq!(
            world.fluids().get(h0).unwrap().num_particles(),
            initial_len - 1
        );
        for p in &world.fluids().get(h0).unwrap().positions {
            assert!(p.iter().all(|x| x.is_finite()));
        }
    }

    #[test]
    fn dfsph_mixed_kernel_step() {
        let r: Real = na::convert::<_, Real>(0.025);
        let diam = r * na::convert::<_, Real>(2.0);
        let dt: Real = na::convert::<_, Real>(1.0 / 200.0);
        let mut world = LiquidWorld::new(
            DFSPHSolver::<Poly6Kernel, SpikyKernel>::new(),
            r,
            na::convert::<_, Real>(2.0),
            na::one::<Real>(),
        );
        let f0 = Fluid::new(
            grid_positions(3, 3, na::zero(), diam, diam),
            r,
            na::convert::<_, Real>(1000.0),
            InteractionGroups::default(),
        );
        let _ = world.add_fluid(f0);
        let _ = world.add_boundary(Boundary::new(
            grid_positions(5, 1, na::convert(-0.05), na::zero(), diam),
            InteractionGroups::default(),
        ));
        let g = gravity();
        for _ in 0..5 {
            world.step(dt, &g);
        }
        for p in &world.fluids().as_slice()[0].positions {
            assert!(p.iter().all(|x| x.is_finite()));
        }
    }

    #[test]
    fn dfsph_compressed_fluid_expands_without_boundaries() {
        let r: Real = na::convert::<_, Real>(0.025);
        let spacing = r * na::convert::<_, Real>(1.4);
        let dt: Real = na::convert::<_, Real>(1.0 / 200.0);
        let mut world = LiquidWorld::new(
            DFSPHSolver::<CubicSplineKernel, CubicSplineKernel>::new(),
            r,
            na::convert::<_, Real>(2.0),
            na::one::<Real>(),
        );
        let f0 = Fluid::new(
            grid_positions(4, 4, na::zero(), na::zero(), spacing),
            r,
            na::convert::<_, Real>(1000.0),
            InteractionGroups::default(),
        );
        let _ = world.add_fluid(f0);
        let zero_g = Vector::zeros();
        for _ in 0..3 {
            world.step(dt, &zero_g);
        }
        let max_speed = world.fluids().as_slice()[0]
            .velocities
            .iter()
            .map(|v| v.norm())
            .fold(na::zero::<Real>(), Real::max);
        assert!(
            max_speed > na::convert::<_, Real>(1.0e-3),
            "expected fluid-fluid pressure expansion, got max_speed={max_speed}"
        );
    }
}
