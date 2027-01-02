use crate::counters::Counters;
use crate::geometry::HGrid;
use crate::math::{Real, Vector};
use crate::object::Boundary;
use crate::object::Fluid;

use std::sync::RwLock;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[derive(Copy, Clone, Debug)]
/// A particle inserted on a spacial grid.
pub enum HGridEntry {
    /// A fluid particle with its fluid ID and particle ID.
    FluidParticle(usize, usize),
    /// A fluid particle with its boundary ID and particle ID.
    BoundaryParticle(usize, usize),
}

impl HGridEntry {
    /// Returns (object ID, particle ID, is_boundary).
    ///
    /// The last tuple entry is `true` if this is a fluid particle, or `false` if it is a boundary particle.
    pub fn into_tuple(self) -> (usize, usize, bool) {
        match self {
            HGridEntry::FluidParticle(a, b) => (a, b, false),
            HGridEntry::BoundaryParticle(a, b) => (a, b, true),
        }
    }
}

#[derive(Copy, Clone, Debug)]
/// A contact between two particles.
///
/// If the contact is between two fluid particles, it is assumed "one-way", i.e., this contact can
/// only result in a force applied by the particle `j` to the particle `i`. The force applied by
/// `i` on `j` will result from another contacts.
/// In other words, for each par of distinct fluid particles, there will be be two symmetric contacts.
pub struct Contact {
    /// The index of the first particle involved in this contact.
    pub i: usize,
    /// The index of the first fluid involved in this contact.
    pub i_model: usize,
    /// The index of the second particle involved in this contact.
    pub j: usize,
    /// The index of the second fluid boundary involved in this contact.
    pub j_model: usize,
    /// The kernel evaluated at `xi - xj` where `xi` is the position of the
    /// particle `i`, and `xj` is the position of the particle `j`.
    pub weight: Real,
    /// The kernel gradient evaluated at `xi - xj` where `xi` is the position of the
    /// particle `i`, and `xj` is the position of the particle `j`.
    pub gradient: Vector<Real>,
}

impl Contact {
    /// Flips this contact by swapping `i` with `j`, `i_model` with `j_model`, and by negating the gradient.
    pub fn flip(&self) -> Self {
        Self {
            i: self.j,
            i_model: self.j_model,
            j: self.i,
            j_model: self.i_model,
            weight: self.weight,
            gradient: -self.gradient,
        }
    }

    /// Returns `true` if this contact involves a single particle with itself.
    pub fn is_same_particle_contact(&self) -> bool {
        self.i_model == self.j_model && self.i == self.j
    }

    /// Returns `true` if this contact involves two particles from the same fluid.
    pub fn is_same_model_contact(&self) -> bool {
        self.i_model == self.j_model
    }
}

#[derive(Debug)]
/// The set of contacts affecting the particles of a single fluid.
pub struct ParticlesContacts {
    // All the particle contact for one model.
    // `self.contacts[i]` contains all the contacts involving the particle `i`.
    contacts: Vec<RwLock<Vec<Contact>>>,
}

impl ParticlesContacts {
    /// Creates an empty set of contacts.
    pub fn new() -> Self {
        Self {
            contacts: Vec::new(),
        }
    }

    /// The set of contacts affecting the particle `i`.
    pub fn particle_contacts(&self, i: usize) -> &RwLock<Vec<Contact>> {
        &self.contacts[i]
    }

    /// The set of mutable contacts affecting the particle `i`.
    pub fn particle_contacts_mut(&mut self, i: usize) -> &mut RwLock<Vec<Contact>> {
        &mut self.contacts[i]
    }

    /// All the contacts in this set.
    ///
    /// The `self.contacts()[i]` contains all the contact affecting the particle `i`.
    pub fn contacts(&self) -> &[RwLock<Vec<Contact>>] {
        &self.contacts[..]
    }

    /// All the mutable contacts in this set.
    ///
    /// The `self.contacts()[i]` contains all the contact affecting the particle `i`.
    pub fn contacts_mut(&mut self) -> &mut [RwLock<Vec<Contact>>] {
        &mut self.contacts[..]
    }

    /// The total number of contacts in this set.
    pub fn len(&self) -> usize {
        self.contacts.iter().map(|c| c.read().unwrap().len()).sum()
    }

    /// Apply a permutation to this set of contacts.
    pub fn apply_permutation(&mut self, _permutation: &[usize]) {
        unimplemented!()
    }
}

/// Insert all the particles from the given fluids into the `grid`.
pub fn insert_fluids_to_grid(fluids: &[Fluid], grid: &mut HGrid<HGridEntry>) {
    for (fluid_id, fluid) in fluids.iter().enumerate() {
        for (particle_id, point) in fluid.positions.iter().enumerate() {
            grid.insert(&point, HGridEntry::FluidParticle(fluid_id, particle_id));
        }
    }
}

/// Insert all the particles from the given boundaries into the `grid`.
pub fn insert_boundaries_to_grid(boundaries: &[Boundary], grid: &mut HGrid<HGridEntry>) {
    for (boundary_id, boundary) in boundaries.iter().enumerate() {
        for (particle_id, point) in boundary.positions.iter().enumerate() {
            grid.insert(
                &point,
                HGridEntry::BoundaryParticle(boundary_id, particle_id),
            );
        }
    }
}

/// Compute all the contacts between the particles inserted in `grid`.
pub fn compute_contacts(
    counters: &mut Counters,
    h: Real,
    fluids: &[Fluid],
    boundaries: &[Boundary],
    fluid_fluid_contacts: &mut Vec<ParticlesContacts>,
    fluid_boundary_contacts: &mut Vec<ParticlesContacts>,
    boundary_boundary_contacts: &mut Vec<ParticlesContacts>,
    grid: &HGrid<HGridEntry>,
) {
    // Needed so the loop in -1..=1 bellow works.
    assert_eq!(h, grid.cell_width());
    counters.cd.neighborhood_search_time.resume();

    fluid_fluid_contacts.resize_with(fluids.len(), || ParticlesContacts::new());
    fluid_boundary_contacts.resize_with(fluids.len(), || ParticlesContacts::new());
    boundary_boundary_contacts.resize_with(boundaries.len(), || ParticlesContacts::new());

    for (fluid, contacts) in fluids.iter().zip(fluid_fluid_contacts.iter_mut()) {
        contacts
            .contacts
            .iter_mut()
            .for_each(|c| c.get_mut().unwrap().clear());
        contacts
            .contacts
            .resize_with(fluid.num_particles(), || RwLock::new(Vec::new()))
    }

    for (fluid, contacts) in fluids.iter().zip(fluid_boundary_contacts.iter_mut()) {
        contacts
            .contacts
            .iter_mut()
            .for_each(|c| c.get_mut().unwrap().clear());
        contacts
            .contacts
            .resize_with(fluid.num_particles(), || RwLock::new(Vec::new()))
    }

    for (boundary, contacts) in boundaries.iter().zip(boundary_boundary_contacts.iter_mut()) {
        contacts
            .contacts
            .iter_mut()
            .for_each(|c| c.get_mut().unwrap().clear());
        contacts
            .contacts
            .resize_with(boundary.num_particles(), || RwLock::new(Vec::new()))
    }

    // Half-space neighbor offsets excluding (0, 0[, 0]), which is handled directly without a hash lookup.
    #[cfg(feature = "dim2")]
    let neighbor_offsets: [(i64, i64); 4] = [(0, 1), (1, -1), (1, 0), (1, 1)];
    #[cfg(feature = "dim3")]
    let neighbor_offsets: [(i64, i64, i64); 13] = [
        (0, 0, 1),
        (0, 1, -1),
        (0, 1, 0),
        (0, 1, 1),
        (1, -1, -1),
        (1, -1, 0),
        (1, -1, 1),
        (1, 0, -1),
        (1, 0, 0),
        (1, 0, 1),
        (1, 1, -1),
        (1, 1, 0),
        (1, 1, 1),
    ];

    let h2 = h * h;

    #[cfg(not(feature = "parallel"))]
    {
        for (curr_cell, curr_particles) in grid.inner_table() {
            compute_contacts_for_pair_of_cells_seq::<true>(
                h2,
                fluids,
                boundaries,
                fluid_fluid_contacts,
                fluid_boundary_contacts,
                boundary_boundary_contacts,
                curr_particles,
                curr_particles,
            );

            for &val in neighbor_offsets.iter() {
                #[cfg(feature = "dim2")]
                let neighbor_cell = {
                    let (i, j) = val;
                    curr_cell + Vector::new(i, j)
                };
                #[cfg(feature = "dim3")]
                let neighbor_cell = {
                    let (i, j, k) = val;
                    curr_cell + Vector::new(i, j, k)
                };
                if let Some(neighbor_particles) = grid.cell(&neighbor_cell) {
                    compute_contacts_for_pair_of_cells_seq::<false>(
                        h2,
                        fluids,
                        boundaries,
                        fluid_fluid_contacts,
                        fluid_boundary_contacts,
                        boundary_boundary_contacts,
                        curr_particles,
                        neighbor_particles,
                    );
                }
            }
        }
    }

    #[cfg(feature = "parallel")]
    {
        grid.inner_table().par_iter().for_each_init(
            Vec::new,
            |local_buf, (curr_cell, curr_particles)| {
                compute_contacts_for_pair_of_cells_par::<true>(
                    h2,
                    fluids,
                    boundaries,
                    fluid_fluid_contacts,
                    fluid_boundary_contacts,
                    boundary_boundary_contacts,
                    curr_particles,
                    curr_particles,
                    local_buf,
                );

                for &val in neighbor_offsets.iter() {
                    #[cfg(feature = "dim2")]
                    let neighbor_cell = {
                        let (i, j) = val;
                        curr_cell + Vector::new(i, j)
                    };
                    #[cfg(feature = "dim3")]
                    let neighbor_cell = {
                        let (i, j, k) = val;
                        curr_cell + Vector::new(i, j, k)
                    };
                    if let Some(neighbor_particles) = grid.cell(&neighbor_cell) {
                        compute_contacts_for_pair_of_cells_par::<false>(
                            h2,
                            fluids,
                            boundaries,
                            fluid_fluid_contacts,
                            fluid_boundary_contacts,
                            boundary_boundary_contacts,
                            curr_particles,
                            neighbor_particles,
                            local_buf,
                        );
                    }
                }
            },
        );
    }

    counters.cd.neighborhood_search_time.pause();
}

#[cfg(not(feature = "parallel"))]
fn compute_contacts_for_pair_of_cells_seq<const SAME_CELL: bool>(
    h2: Real,
    fluids: &[Fluid],
    boundaries: &[Boundary],
    fluid_fluid_contacts: &mut [ParticlesContacts],
    fluid_boundary_contacts: &mut [ParticlesContacts],
    boundary_boundary_contacts: &mut [ParticlesContacts],
    curr_particles: &[HGridEntry],
    neighbor_particles: &[HGridEntry],
) {
    let zero_w = na::zero::<Real>();
    let zero_g = Vector::zeros();

    for &entry in curr_particles {
        match entry {
            HGridEntry::BoundaryParticle(boundary_i, particle_i) => {
                let bi = &boundaries[boundary_i];
                let pi = bi.positions[particle_i];
                let groups_i = bi.interaction_groups;

                for &entry_j in neighbor_particles {
                    match entry_j {
                        HGridEntry::BoundaryParticle(boundary_j, particle_j) => {
                            let bj = &boundaries[boundary_j];
                            if boundary_i != boundary_j && !groups_i.test(bj.interaction_groups) {
                                continue;
                            }

                            let pj = bj.positions[particle_j];

                            if (pi - pj).norm_squared() <= h2 {
                                let contact = Contact {
                                    i_model: boundary_i,
                                    j_model: boundary_j,
                                    i: particle_i,
                                    j: particle_j,
                                    weight: zero_w,
                                    gradient: zero_g,
                                };

                                boundary_boundary_contacts[boundary_i].contacts[particle_i]
                                    .get_mut()
                                    .unwrap()
                                    .push(contact);

                                if !SAME_CELL {
                                    boundary_boundary_contacts[boundary_j].contacts[particle_j]
                                        .get_mut()
                                        .unwrap()
                                        .push(contact.flip());
                                }
                            }
                        }
                        HGridEntry::FluidParticle(fluid_j, particle_j) => {
                            if SAME_CELL {
                                continue;
                            }
                            let fj = &fluids[fluid_j];
                            if !groups_i.test(fj.interaction_groups) {
                                continue;
                            }
                            let pj = fj.positions[particle_j];

                            if (pi - pj).norm_squared() <= h2 {
                                let contact = Contact {
                                    i_model: fluid_j,
                                    j_model: boundary_i,
                                    i: particle_j,
                                    j: particle_i,
                                    weight: zero_w,
                                    gradient: zero_g,
                                };

                                fluid_boundary_contacts[fluid_j].contacts[particle_j]
                                    .get_mut()
                                    .unwrap()
                                    .push(contact);
                            }
                        }
                    }
                }
            }
            HGridEntry::FluidParticle(fluid_i, particle_i) => {
                let fi = &fluids[fluid_i];
                let pi = fi.positions[particle_i];
                let groups_i = fi.interaction_groups;

                for &entry_j in neighbor_particles {
                    match entry_j {
                        HGridEntry::BoundaryParticle(boundary_j, particle_j) => {
                            let bj = &boundaries[boundary_j];
                            if !groups_i.test(bj.interaction_groups) {
                                continue;
                            }
                            let pj = bj.positions[particle_j];

                            if (pi - pj).norm_squared() <= h2 {
                                let contact = Contact {
                                    i_model: fluid_i,
                                    j_model: boundary_j,
                                    i: particle_i,
                                    j: particle_j,
                                    weight: zero_w,
                                    gradient: zero_g,
                                };

                                fluid_boundary_contacts[fluid_i].contacts[particle_i]
                                    .get_mut()
                                    .unwrap()
                                    .push(contact);
                            }
                        }
                        HGridEntry::FluidParticle(fluid_j, particle_j) => {
                            let fj = &fluids[fluid_j];
                            if fluid_i != fluid_j && !groups_i.test(fj.interaction_groups) {
                                continue;
                            }
                            let pj = fj.positions[particle_j];

                            if (pi - pj).norm_squared() <= h2 {
                                let contact = Contact {
                                    i_model: fluid_i,
                                    j_model: fluid_j,
                                    i: particle_i,
                                    j: particle_j,
                                    weight: zero_w,
                                    gradient: zero_g,
                                };

                                fluid_fluid_contacts[fluid_i].contacts[particle_i]
                                    .get_mut()
                                    .unwrap()
                                    .push(contact);

                                if !SAME_CELL {
                                    fluid_fluid_contacts[fluid_j].contacts[particle_j]
                                        .get_mut()
                                        .unwrap()
                                        .push(contact.flip());
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(feature = "parallel")]
fn compute_contacts_for_pair_of_cells_par<const SAME_CELL: bool>(
    h2: Real,
    fluids: &[Fluid],
    boundaries: &[Boundary],
    fluid_fluid_contacts: &[ParticlesContacts],
    fluid_boundary_contacts: &[ParticlesContacts],
    boundary_boundary_contacts: &[ParticlesContacts],
    curr_particles: &[HGridEntry],
    neighbor_particles: &[HGridEntry],
    local_buf: &mut Vec<Contact>,
) {
    let zero_w = na::zero::<Real>();
    let zero_g = Vector::zeros();

    for &entry in curr_particles {
        match entry {
            HGridEntry::BoundaryParticle(boundary_i, particle_i) => {
                let bi = &boundaries[boundary_i];
                let pi = bi.positions[particle_i];
                let groups_i = bi.interaction_groups;
                local_buf.clear();

                for &entry_j in neighbor_particles {
                    match entry_j {
                        HGridEntry::BoundaryParticle(boundary_j, particle_j) => {
                            let bj = &boundaries[boundary_j];
                            if boundary_i != boundary_j && !groups_i.test(bj.interaction_groups) {
                                continue;
                            }

                            let pj = bj.positions[particle_j];

                            if (pi - pj).norm_squared() <= h2 {
                                let contact = Contact {
                                    i_model: boundary_i,
                                    j_model: boundary_j,
                                    i: particle_i,
                                    j: particle_j,
                                    weight: zero_w,
                                    gradient: zero_g,
                                };

                                local_buf.push(contact);

                                if !SAME_CELL {
                                    boundary_boundary_contacts[boundary_j].contacts[particle_j]
                                        .write()
                                        .unwrap()
                                        .push(contact.flip());
                                }
                            }
                        }
                        HGridEntry::FluidParticle(fluid_j, particle_j) => {
                            if SAME_CELL {
                                continue;
                            }
                            let fj = &fluids[fluid_j];
                            if !groups_i.test(fj.interaction_groups) {
                                continue;
                            }
                            let pj = fj.positions[particle_j];

                            if (pi - pj).norm_squared() <= h2 {
                                let contact = Contact {
                                    i_model: fluid_j,
                                    j_model: boundary_i,
                                    i: particle_j,
                                    j: particle_i,
                                    weight: zero_w,
                                    gradient: zero_g,
                                };

                                fluid_boundary_contacts[fluid_j].contacts[particle_j]
                                    .write()
                                    .unwrap()
                                    .push(contact);
                            }
                        }
                    }
                }

                if !local_buf.is_empty() {
                    boundary_boundary_contacts[boundary_i].contacts[particle_i]
                        .write()
                        .unwrap()
                        .extend_from_slice(local_buf);
                }
            }
            HGridEntry::FluidParticle(fluid_i, particle_i) => {
                let fi = &fluids[fluid_i];
                let pi = fi.positions[particle_i];
                let groups_i = fi.interaction_groups;
                local_buf.clear();

                for &entry_j in neighbor_particles {
                    match entry_j {
                        HGridEntry::BoundaryParticle(boundary_j, particle_j) => {
                            let bj = &boundaries[boundary_j];
                            if !groups_i.test(bj.interaction_groups) {
                                continue;
                            }
                            let pj = bj.positions[particle_j];

                            if (pi - pj).norm_squared() <= h2 {
                                let contact = Contact {
                                    i_model: fluid_i,
                                    j_model: boundary_j,
                                    i: particle_i,
                                    j: particle_j,
                                    weight: zero_w,
                                    gradient: zero_g,
                                };

                                fluid_boundary_contacts[fluid_i].contacts[particle_i]
                                    .write()
                                    .unwrap()
                                    .push(contact);
                            }
                        }
                        HGridEntry::FluidParticle(fluid_j, particle_j) => {
                            let fj = &fluids[fluid_j];
                            if fluid_i != fluid_j && !groups_i.test(fj.interaction_groups) {
                                continue;
                            }
                            let pj = fj.positions[particle_j];

                            if (pi - pj).norm_squared() <= h2 {
                                let contact = Contact {
                                    i_model: fluid_i,
                                    j_model: fluid_j,
                                    i: particle_i,
                                    j: particle_j,
                                    weight: zero_w,
                                    gradient: zero_g,
                                };

                                local_buf.push(contact);

                                if !SAME_CELL {
                                    fluid_fluid_contacts[fluid_j].contacts[particle_j]
                                        .write()
                                        .unwrap()
                                        .push(contact.flip());
                                }
                            }
                        }
                    }
                }

                if !local_buf.is_empty() {
                    fluid_fluid_contacts[fluid_i].contacts[particle_i]
                        .write()
                        .unwrap()
                        .extend_from_slice(local_buf);
                }
            }
        }
    }
}

/// Compute all the contacts between the particles of a single fluid object.
pub fn compute_self_contacts(h: Real, fluid: &Fluid, contacts: &mut ParticlesContacts) {
    contacts
        .contacts
        .iter_mut()
        .for_each(|c| c.get_mut().unwrap().clear());

    contacts
        .contacts
        .resize_with(fluid.num_particles(), || RwLock::new(Vec::new()));

    let mut grid = HGrid::new(h);
    for (i, particle) in fluid.positions.iter().enumerate() {
        grid.insert(particle, i);
    }

    let h2 = h * h;
    for (cell, curr_particles) in grid.cells() {
        let neighbors: Vec<_> = grid.neighbor_cells(cell, h).collect();

        for &particle_i in curr_particles {
            let pi = fluid.positions[particle_i];
            let dst = contacts.contacts[particle_i].get_mut().unwrap();
            for (_, nbh_particles) in &neighbors {
                for &particle_j in *nbh_particles {
                    let pj = fluid.positions[particle_j];

                    if (pi - pj).norm_squared() <= h2 {
                        dst.push(Contact {
                            i_model: 0,
                            j_model: 0,
                            i: particle_i,
                            j: particle_j,
                            weight: na::zero::<Real>(),
                            gradient: Vector::zeros(),
                        });
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::counters::Counters;
    use crate::object::interaction_groups::{Group, InteractionGroups};

    fn vec_x(x: Real) -> Vector<Real> {
        let mut v = Vector::zeros();
        v[0] = x;
        v
    }

    #[test]
    fn compute_contacts_same_and_neighbor_cells_and_groups() {
        let h: Real = na::convert::<_, Real>(0.1);
        let r: Real = na::convert::<_, Real>(0.025);
        let density0: Real = na::convert::<_, Real>(1000.0);

        // Fluid 0: two particles in cell 0 (x=0.01, x=0.06), one in cell 1 (x=0.12), one far (x=0.50).
        let f0 = Fluid::new(
            vec![
                vec_x(na::convert(0.01)),
                vec_x(na::convert(0.06)),
                vec_x(na::convert(0.12)),
                vec_x(na::convert(0.50)),
            ],
            r,
            density0,
            InteractionGroups::new(Group::GROUP_1, Group::GROUP_1),
        );
        // Fluid 1: non-interacting group, close to f0[0].
        let f1 = Fluid::new(
            vec![vec_x(na::convert(0.02))],
            r,
            density0,
            InteractionGroups::new(Group::GROUP_2, Group::GROUP_2),
        );
        // Boundary 0: one in cell 0 (x=0.03), one in cell 1 (x=0.11).
        let b0 = Boundary::new(
            vec![vec_x(na::convert(0.03)), vec_x(na::convert(0.11))],
            InteractionGroups::new(Group::GROUP_1, Group::GROUP_1),
        );

        let fluids = [f0, f1];
        let boundaries = [b0];
        let mut grid = HGrid::new(h);
        insert_fluids_to_grid(&fluids, &mut grid);
        insert_boundaries_to_grid(&boundaries, &mut grid);

        let mut counters = Counters::new();
        let mut ff = Vec::new();
        let mut fb = Vec::new();
        let mut bb = Vec::new();
        compute_contacts(
            &mut counters,
            h,
            &fluids,
            &boundaries,
            &mut ff,
            &mut fb,
            &mut bb,
            &grid,
        );

        // f0[0] (0.01) contacts f0[0] and f0[1] (0.06), NOT f0[2] (0.12, d=0.11>0.1), NOT f1[0] (group).
        assert_eq!(ff[0].particle_contacts(0).read().unwrap().len(), 2);
        // f0[1] (0.06) contacts f0[0], f0[1], f0[2] (0.12, d=0.06<=0.1, cross-cell).
        assert_eq!(ff[0].particle_contacts(1).read().unwrap().len(), 3);
        // f0[2] (0.12) contacts f0[1] (symmetric flip!) and f0[2].
        assert_eq!(ff[0].particle_contacts(2).read().unwrap().len(), 2);
        // f0[3] (0.50) contacts only itself.
        assert_eq!(ff[0].particle_contacts(3).read().unwrap().len(), 1);
        // f1[0] contacts only itself (group filtered from f0 and b0).
        assert_eq!(ff[1].particle_contacts(0).read().unwrap().len(), 1);
        assert_eq!(fb[1].particle_contacts(0).read().unwrap().len(), 0);

        // Fluid-boundary: f0[0] (0.01) sees b0[0] (0.03) and b0[1] (0.11, d=0.10<=0.1, cross-cell).
        assert_eq!(fb[0].particle_contacts(0).read().unwrap().len(), 2);
        // f0[1] (0.06) sees b0[0] (0.03) and b0[1] (0.11).
        assert_eq!(fb[0].particle_contacts(1).read().unwrap().len(), 2);
        // f0[2] (0.12) sees b0[0] (0.03, d=0.09<=0.1, cross-cell boundary->fluid) and b0[1] (0.11).
        assert_eq!(fb[0].particle_contacts(2).read().unwrap().len(), 2);
        assert_eq!(fb[0].particle_contacts(3).read().unwrap().len(), 0);

        // Boundary-boundary: b0[0] (0.03) and b0[1] (0.11, d=0.08<=0.1) see each other symmetrically + self.
        assert_eq!(bb[0].particle_contacts(0).read().unwrap().len(), 2);
        assert_eq!(bb[0].particle_contacts(1).read().unwrap().len(), 2);

        // Self-contacts on f0.
        let mut sc = ParticlesContacts::new();
        compute_self_contacts(h, &fluids[0], &mut sc);
        assert_eq!(sc.particle_contacts(0).read().unwrap().len(), 2);
        assert_eq!(sc.particle_contacts(1).read().unwrap().len(), 3);
        assert_eq!(sc.particle_contacts(2).read().unwrap().len(), 2);
        assert_eq!(sc.particle_contacts(3).read().unwrap().len(), 1);
    }
}
