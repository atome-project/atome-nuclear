// SPDX-License-Identifier: MIT

//! # Woodcock — delta-tracking data adapters & multi-region partitions
//!
//! Homogeneous ([`MaterialTotalXs`]) and position-dependent multi-region
//! ([`MultiRegionTotalXs`]) adapters bridging `atome-mc-data` tables to the
//! kernel [`TotalXs`] trait, [`RegionMap`] multi-cell CSG partition builders
//! (multi-region slabs and concentric reflected spheres), and majorant table
//! construction via [`Majorant::from_tables`].
//!
//! The full Woodcock delta-tracking history driver (`run_delta_history`,
//! `run_delta_history_with_fission`, `run_delta_batch`, and
//! `run_delta_fixed_source`) lives on [`crate::transport::history::CpuTransport`],
//! pairing [`atome_mc_kernel::woodcock::DeltaTracker`] with fail-closed
//! [`MAX_DELTA_STEPS`] virtual-collision budgets and collision-estimator
//! scoring (runtime twin of `rocq/L1_MC_Woodcock.v`).

use crate::data::schema::TemperatureTable;
use crate::data::xs::{HashedTableLookup, Material, TableLookup, union_grid};
use atome_mc_kernel::error::McError;
use atome_mc_kernel::geometry::{
    Cell, CellId, CellOp, Direction, Geometry, Plane, Point, Sense, Sphere, SurfaceKind,
};
use atome_mc_kernel::woodcock::{Majorant, TotalXs};

use crate::transport::error::McTransportError;
use crate::transport::history::TransportContext;

// - constants section                                                                - //

/// Hard fail-closed cap on delta-tracking steps (virtual + real + boundary)
/// per history.
///
/// Matches the `10_000`-step budget convention of `MAX_COLLISIONS_PER_HISTORY`
/// and `MAX_SURFACE_CROSSINGS` and fits inside `HISTORY_RNG_STRIDE = 65_536`
/// (`2 * 10_000` delta draws + collision/source slack).
pub const MAX_DELTA_STEPS: u32 = 10_000;

/// Grid-length threshold above which Woodcock adapters build a [`LogHashGrid`].
const HASH_LOOKUP_MIN_GRID_LEN: usize = 128;

fn maybe_build_hash(tables: &[TemperatureTable]) -> Option<HashedTableLookup> {
    if tables
        .iter()
        .any(|t| t.grid.len() >= HASH_LOOKUP_MIN_GRID_LEN)
    {
        HashedTableLookup::build_default(tables).ok()
    } else {
        None
    }
}

// - region partition section                                                         - //

/// Analytic fast-path descriptor for structured multi-region partitions.
#[derive(Debug, Clone, PartialEq)]
enum PartitionKind {
    Generic,
    SlabX(Vec<f64>),
    ConcentricSpheres(Vec<f64>),
}

/// Multi-region cell partition sharing a [`Geometry`]'s surface arena.
///
/// Each entry `cells[i]` is a CSG [`Cell`] evaluated against the parent
/// [`Geometry::surfaces`], mapping points inside `cells[i]` to [`CellId`] `i`
/// (and thus to `ctx.materials[i]`).
///
/// ```
/// use atome_mc_kernel::geometry::Point;
/// use atome_continuous_mc::transport::woodcock::RegionMap;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let (geo, regions) = RegionMap::slab_x_regions(&[0.0, 30.0, 80.0])?;
/// assert_eq!(regions.locate(&geo, &Point::new(10.0, 0.0, 0.0)), Some(0));
/// assert_eq!(regions.locate(&geo, &Point::new(50.0, 0.0, 0.0)), Some(1));
/// assert_eq!(regions.locate(&geo, &Point::new(90.0, 0.0, 0.0)), None);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct RegionMap {
    /// Disjoint cell CSG trees in `CellId` order (`0..cells.len()`).
    cells: Vec<Cell>,
    /// Fast analytic location layout matching `cells` identically.
    kind: PartitionKind,
}

impl RegionMap {
    /// Constructs a validated multi-region map.
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::History`] when `cells` is empty or its
    /// length overflows `u32`.
    pub fn new(cells: Vec<Cell>) -> Result<Self, McTransportError> {
        if cells.is_empty() {
            return Err(McTransportError::History(
                "region map needs at least one cell".into(),
            ));
        }
        if u32::try_from(cells.len()).is_err() {
            return Err(McTransportError::History(
                "region map cell count overflows u32".into(),
            ));
        }
        Ok(Self {
            cells,
            kind: PartitionKind::Generic,
        })
    }

    /// Wraps a single-cell [`Geometry`]'s root cell as a one-region map.
    #[must_use]
    pub fn single(geometry: &Geometry) -> Self {
        Self {
            cells: vec![geometry.root.clone()],
            kind: PartitionKind::Generic,
        }
    }

    /// Disjoint cell CSG trees in `CellId` order (`0..self.len()`).
    #[must_use]
    pub fn cells(&self) -> &[Cell] {
        &self.cells
    }

    /// Number of cells in this partition.
    #[must_use]
    pub fn len(&self) -> usize {
        self.cells.len()
    }

    /// Returns `true` when the map contains no cells.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }

    /// Locates the first cell containing `point`, or `None` outside all cells.
    #[inline]
    #[must_use]
    pub fn locate(&self, geometry: &Geometry, point: &Point) -> Option<CellId> {
        match &self.kind {
            PartitionKind::SlabX(bounds) if geometry.surfaces.len() == bounds.len() => {
                if !point.y.is_finite() || !point.z.is_finite() {
                    return None;
                }
                let x = point.x;
                let k = bounds.len().saturating_sub(1);
                if k <= 4 {
                    for i in 0..k {
                        if x - bounds[i] > 0.0 && x - bounds[i + 1] < 0.0 {
                            return u32::try_from(i).ok();
                        }
                    }
                } else {
                    let pos = bounds.partition_point(|&b| x - b > 0.0);
                    if pos > 0 && pos <= k && x - bounds[pos] < 0.0 {
                        return u32::try_from(pos - 1).ok();
                    }
                }
            }
            PartitionKind::ConcentricSpheres(radii_sq)
                if geometry.surfaces.len() == radii_sq.len() =>
            {
                let r2 = point.x * point.x + point.y * point.y + point.z * point.z;
                if !r2.is_finite() {
                    return None;
                }
                if r2 - radii_sq[0] < 0.0 {
                    return Some(0);
                }
                for i in 1..radii_sq.len() {
                    if r2 - radii_sq[i - 1] > 0.0 && r2 - radii_sq[i] < 0.0 {
                        return u32::try_from(i).ok();
                    }
                }
            }
            _ => {
                for (idx, cell) in self.cells.iter().enumerate() {
                    if cell.contains(geometry, point) {
                        return u32::try_from(idx).ok();
                    }
                }
            }
        }
        None
    }

    /// Builds a multi-region slab along the x-axis partitioned at strictly
    /// increasing plane coordinates `boundaries = [x_0, x_1, ..., x_k]`.
    ///
    /// Cell `i` spans `(x_i, x_{i+1})` for `0 <= i < k`, while the parent
    /// `Geometry::root` spans the outer domain `(x_0, x_k)`.
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::History`] if fewer than two boundaries are
    /// supplied, any coordinate is non-finite, or coordinates are not strictly
    /// increasing.
    pub fn slab_x_regions(
        boundaries: &[f64],
    ) -> Result<(Geometry, Self), McTransportError> {
        if boundaries.len() < 2 {
            return Err(McTransportError::History(
                "slab_x_regions requires at least two x-boundaries".into(),
            ));
        }
        if boundaries.iter().any(|x| !x.is_finite()) {
            return Err(McTransportError::History(
                "slab_x_regions boundaries must be finite".into(),
            ));
        }
        let mut idx = 1_usize;
        while idx < boundaries.len() {
            if boundaries[idx - 1] >= boundaries[idx] {
                return Err(McTransportError::History(
                    "slab_x_regions boundaries must be strictly increasing".into(),
                ));
            }
            idx += 1;
        }
        let normal = Direction::new(1.0, 0.0, 0.0).map_err(|err| {
            #[cfg(kani)]
            {
                let _ = err;
                McTransportError::History("slab normal error".into())
            }
            #[cfg(not(kani))]
            {
                McTransportError::History(format!("slab normal: {err}"))
            }
        })?;
        let mut surfaces = Vec::with_capacity(boundaries.len());
        for &x in boundaries {
            let plane = Plane::new(&normal, -x).map_err(|err| {
                #[cfg(kani)]
                {
                    let _ = err;
                    McTransportError::History("slab plane error".into())
                }
                #[cfg(not(kani))]
                {
                    McTransportError::History(format!("slab plane: {err}"))
                }
            })?;
            surfaces.push(SurfaceKind::Plane(plane));
        }
        let last = boundaries.len() - 1;
        let mut cells = Vec::with_capacity(last);
        for i in 0..last {
            cells.push(Cell::Op {
                op: CellOp::Intersection,
                left: Box::new(Cell::Region {
                    surface: i,
                    sense: Sense::Positive,
                }),
                right: Box::new(Cell::Region {
                    surface: i + 1,
                    sense: Sense::Negative,
                }),
            });
        }
        let root = Cell::Op {
            op: CellOp::Intersection,
            left: Box::new(Cell::Region {
                surface: 0,
                sense: Sense::Positive,
            }),
            right: Box::new(Cell::Region {
                surface: last,
                sense: Sense::Negative,
            }),
        };
        let geometry = Geometry { surfaces, root };
        let mut regions = Self::new(cells)?;
        regions.kind = PartitionKind::SlabX(boundaries.to_vec());
        Ok((geometry, regions))
    }

    /// Builds concentric origin-centered spherical shells for strictly
    /// increasing positive radii `radii = [r_0, r_1, ..., r_{k-1}]`.
    ///
    /// Cell `0` is the inner core `r < r_0`; cell `i >= 1` is the shell
    /// `r_{i-1} < r < r_i`; `Geometry::root` is the outer sphere `r < r_{k-1}`.
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::History`] if `radii` is empty, contains
    /// non-positive or non-finite values, or is not strictly increasing.
    pub fn concentric_spheres(
        radii: &[f64],
    ) -> Result<(Geometry, Self), McTransportError> {
        if radii.is_empty() {
            return Err(McTransportError::History(
                "concentric_spheres requires at least one radius".into(),
            ));
        }
        if radii.iter().any(|r| !r.is_finite() || *r <= 0.0) {
            return Err(McTransportError::History(
                "concentric_spheres radii must be positive and finite".into(),
            ));
        }
        let mut idx = 1_usize;
        while idx < radii.len() {
            if radii[idx - 1] >= radii[idx] {
                return Err(McTransportError::History(
                    "concentric_spheres radii must be strictly increasing".into(),
                ));
            }
            idx += 1;
        }
        let origin = Point::new(0.0, 0.0, 0.0);
        let mut surfaces = Vec::with_capacity(radii.len());
        for &r in radii {
            let sphere = Sphere::new(origin.clone(), r).map_err(|err| {
                #[cfg(kani)]
                {
                    let _ = err;
                    McTransportError::History("sphere error".into())
                }
                #[cfg(not(kani))]
                {
                    McTransportError::History(format!("sphere: {err}"))
                }
            })?;
            surfaces.push(SurfaceKind::Sphere(sphere));
        }
        let mut cells = Vec::with_capacity(radii.len());
        cells.push(Cell::Region {
            surface: 0,
            sense: Sense::Negative,
        });
        for i in 1..radii.len() {
            cells.push(Cell::Op {
                op: CellOp::Intersection,
                left: Box::new(Cell::Region {
                    surface: i - 1,
                    sense: Sense::Positive,
                }),
                right: Box::new(Cell::Region {
                    surface: i,
                    sense: Sense::Negative,
                }),
            });
        }
        let root = Cell::Region {
            surface: radii.len() - 1,
            sense: Sense::Negative,
        };
        let geometry = Geometry { surfaces, root };
        let mut regions = Self::new(cells)?;
        regions.kind =
            PartitionKind::ConcentricSpheres(radii.iter().map(|&r| r * r).collect());
        Ok((geometry, regions))
    }
}

// - total cross-section adapters section                                             - //

/// Position-independent total-xs provider over one material,
/// bridging `atome-mc-data` lookups to the kernel [`TotalXs`] trait
/// so [`atome_mc_kernel::woodcock::DeltaTracker`] can run against
/// real table data.
///
/// ```
/// use atome_continuous_mc::data::toy;
/// use atome_mc_kernel::geometry::Point;
/// use atome_mc_kernel::woodcock::TotalXs;
/// use atome_continuous_mc::transport::woodcock::MaterialTotalXs;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let tables = vec![toy::fissile_table()?];
/// let mat = toy::fissile_material();
/// let adapter = MaterialTotalXs::new(&mat, &tables);
/// let xs = adapter.total(&Point::new(0.0, 0.0, 0.0), toy::TOY_SOURCE_ENERGY)?;
/// assert!((xs - 0.02).abs() < 1e-12);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct MaterialTotalXs<'a> {
    /// Material mixture.
    material: &'a Material,
    /// Cross-section tables, index-aligned with material nuclides.
    tables: &'a [TemperatureTable],
    /// Lookup engine.
    lookup: TableLookup,
    /// Optional equal-lethargy hash index for large CE grids (immutable/`Sync`).
    hashed: Option<HashedTableLookup>,
}

impl<'a> MaterialTotalXs<'a> {
    /// Creates an adapter over one material and its tables.
    #[must_use]
    pub fn new(material: &'a Material, tables: &'a [TemperatureTable]) -> Self {
        Self {
            material,
            tables,
            lookup: TableLookup,
            hashed: maybe_build_hash(tables),
        }
    }

    /// Builds a majorant over `grid` dominating this material's
    /// interpolated total xs everywhere on the grid (pointwise-max
    /// construction; see [`Majorant::from_tables`] for the validity
    /// argument). `grid` is typically the unionized grid
    /// (`atome_continuous_mc::data::xs::union_grid`).
    ///
    /// # Errors
    ///
    /// Returns [`McError::Tracking`] when the grid is invalid, a
    /// lookup fails, or majorant construction fails.
    pub fn majorant(&self, grid: &[f64]) -> Result<Majorant, McError> {
        let totals = self
            .lookup
            .macro_xs_on_grid(self.material, self.tables, grid, 1)
            .map_err(|err| McError::Tracking(format!("majorant totals: {err}")))?;
        Majorant::from_tables(grid, &[totals.as_slice()])
    }
}

impl TotalXs for MaterialTotalXs<'_> {
    #[inline]
    fn total(&self, _position: &Point, energy: f64) -> Result<f64, McError> {
        let res = match &self.hashed {
            Some(hashed) => hashed.macro_xs_mt(self.material, self.tables, 1, energy),
            None => self
                .lookup
                .macro_xs_mt(self.material, self.tables, 1, energy),
        };
        res.map_err(|err| McError::Tracking(format!("total xs: {err}")))
    }
}

/// Position-dependent multi-region total-xs provider bridging a
/// [`Geometry`], optional [`RegionMap`], material table, and CE tables to
/// [`TotalXs`] for Woodcock delta-tracking.
///
/// Points outside all regions return `Ok(0.0)` (vacuum).
#[derive(Debug, Clone)]
pub struct MultiRegionTotalXs<'a> {
    geometry: &'a Geometry,
    regions: Option<&'a RegionMap>,
    materials: &'a [Material],
    tables: &'a [TemperatureTable],
    lookup: TableLookup,
    /// Optional equal-lethargy hash index for large CE grids (immutable/`Sync`).
    hashed: Option<HashedTableLookup>,
}

impl<'a> MultiRegionTotalXs<'a> {
    /// Creates a position-dependent total-xs provider over `geometry` and
    /// `materials`. When `regions` is `None`, delegates location to
    /// [`Geometry::locate`] (single-cell mode).
    #[must_use]
    pub fn new(
        geometry: &'a Geometry,
        regions: Option<&'a RegionMap>,
        materials: &'a [Material],
        tables: &'a [TemperatureTable],
    ) -> Self {
        Self {
            geometry,
            regions,
            materials,
            tables,
            lookup: TableLookup,
            hashed: maybe_build_hash(tables),
        }
    }

    /// Creates a multi-region total-xs provider directly from a
    /// [`TransportContext`] and optional [`RegionMap`].
    #[must_use]
    pub fn from_context(
        ctx: &'a TransportContext,
        regions: Option<&'a RegionMap>,
    ) -> Self {
        Self::new(&ctx.geometry, regions, &ctx.materials, &ctx.tables)
    }

    /// Builds a pointwise-maximum [`Majorant`] over `grid` dominating every
    /// material in this multi-region geometry.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Tracking`] if there are no materials, the grid is
    /// invalid, or any cross-section lookup fails.
    pub fn majorant(&self, grid: &[f64]) -> Result<Majorant, McError> {
        if self.materials.is_empty() {
            return Err(McError::Tracking(
                "multi-region majorant requires at least one material".into(),
            ));
        }
        let mut worst = vec![0.0_f64; grid.len()];
        for material in self.materials {
            let totals = self
                .lookup
                .macro_xs_on_grid(material, self.tables, grid, 1)
                .map_err(|err| {
                    #[cfg(kani)]
                    {
                        let _ = err;
                        McError::Tracking("majorant totals error".into())
                    }
                    #[cfg(not(kani))]
                    {
                        McError::Tracking(format!("majorant totals: {err}"))
                    }
                })?;
            for (dst, &val) in worst.iter_mut().zip(&totals) {
                if val > *dst {
                    *dst = val;
                }
            }
        }
        Majorant::new(grid.to_vec(), worst)
    }

    /// Builds the unionized energy grid over all nuclide tables and constructs
    /// the dominating [`Majorant`] across every material region.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Tracking`] when union-grid or majorant construction
    /// fails.
    pub fn majorant_over_tables(&self) -> Result<Majorant, McError> {
        let grid = union_grid(self.tables).map_err(|err| {
            #[cfg(kani)]
            {
                let _ = err;
                McError::Tracking("union grid error".into())
            }
            #[cfg(not(kani))]
            {
                McError::Tracking(format!("union grid: {err}"))
            }
        })?;
        self.majorant(&grid)
    }
}

impl TotalXs for MultiRegionTotalXs<'_> {
    #[inline]
    fn total(&self, position: &Point, energy: f64) -> Result<f64, McError> {
        let cell = match self.regions {
            Some(regions) => regions.locate(self.geometry, position),
            None => self.geometry.locate(position),
        };
        let Some(cell_id) = cell else {
            return Ok(0.0);
        };
        let idx = usize::try_from(cell_id)
            .map_err(|_| McError::Tracking("cell id overflow".into()))?;
        let material = self.materials.get(idx).ok_or_else(|| {
            #[cfg(kani)]
            {
                McError::Tracking("no material for region cell".into())
            }
            #[cfg(not(kani))]
            {
                McError::Tracking(format!("no material for region cell {cell_id}"))
            }
        })?;
        let res = match &self.hashed {
            Some(hashed) => hashed.macro_xs_mt(material, self.tables, 1, energy),
            None => self.lookup.macro_xs_mt(material, self.tables, 1, energy),
        };
        res.map_err(|err| {
            #[cfg(kani)]
            {
                let _ = err;
                McError::Tracking("total xs error".into())
            }
            #[cfg(not(kani))]
            {
                McError::Tracking(format!("total xs: {err}"))
            }
        })
    }
}

// - tests section                                                                    - //

#[cfg(all(test, not(creusot)))]
mod tests {
    use super::*;
    use crate::data::toy;
    use atome_mc_kernel::rng::SplitMix64;
    use atome_mc_kernel::tracking::ParticleState;
    use atome_mc_kernel::woodcock::{DeltaTracker, DeltaTracking};

    fn approx(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-12
    }

    #[test]
    fn total_matches_macro_xs() -> Result<(), McError> {
        let tables = vec![
            toy::fissile_table()
                .map_err(|err| McError::Tracking(format!("table: {err}")))?,
        ];
        let material = toy::fissile_material();
        let adapter = MaterialTotalXs::new(&material, &tables);
        let origin = Point::new(0.0, 0.0, 0.0);
        assert!(approx(
            adapter.total(&origin, toy::TOY_SOURCE_ENERGY)?,
            0.02
        ));
        assert!(adapter.total(&origin, 1.0e9).is_err());
        Ok(())
    }

    #[test]
    fn majorant_dominates_and_delta_tracking_never_violates() -> Result<(), McError> {
        let fissile_tables = vec![
            toy::fissile_table()
                .map_err(|err| McError::Tracking(format!("table: {err}")))?,
        ];
        let absorber_tables = vec![
            toy::absorber_table()
                .map_err(|err| McError::Tracking(format!("table: {err}")))?,
        ];
        let fissile = toy::fissile_material();
        let absorber = toy::slab_material();
        let fissile_adapter = MaterialTotalXs::new(&fissile, &fissile_tables);
        let absorber_adapter = MaterialTotalXs::new(&absorber, &absorber_tables);
        let grid = union_grid(&[fissile_tables[0].clone(), absorber_tables[0].clone()])
            .map_err(|err| McError::Tracking(format!("grid: {err}")))?;
        let fissile_totals = fissile_adapter.majorant(&grid)?;
        let absorber_totals = absorber_adapter.majorant(&grid)?;
        let majorant = Majorant::from_tables(
            &grid,
            &[
                fissile_totals.values.as_slice(),
                absorber_totals.values.as_slice(),
            ],
        )?;
        let origin = Point::new(0.0, 0.0, 0.0);
        for energy in [1.0e5, 5.0e5, 1.0e6, 5.0e6, 1.0e7] {
            let ceiling = majorant.at(energy)?;
            assert!(ceiling >= fissile_adapter.total(&origin, energy)? - 1e-12);
            assert!(ceiling >= absorber_adapter.total(&origin, energy)? - 1e-12);
        }
        let mut tracker = DeltaTracker::new();
        let mut rng = SplitMix64::from_state(0xDE1A_7A11);
        let direction = Direction::new(1.0, 0.0, 0.0)
            .map_err(|err| McError::Tracking(format!("dir: {err}")))?;
        let mut state = ParticleState::new(
            Point::new(0.0, 0.0, 0.0),
            direction,
            toy::TOY_SOURCE_ENERGY,
            1.0,
            0,
        )?;
        for _ in 0..2_000 {
            tracker.step(&majorant, &fissile_adapter, &mut state, &mut rng, None)?;
        }
        assert!((tracker.virtual_fraction() - 0.2).abs() < 0.05);
        Ok(())
    }

    #[test]
    fn region_map_slab_and_concentric_spheres_locate() -> Result<(), McTransportError> {
        let (slab_geo, slab_regions) = RegionMap::slab_x_regions(&[0.0, 25.0, 100.0])?;
        assert_eq!(slab_regions.len(), 2);
        assert_eq!(
            slab_regions.locate(&slab_geo, &Point::new(10.0, 0.0, 0.0)),
            Some(0)
        );
        assert_eq!(
            slab_regions.locate(&slab_geo, &Point::new(60.0, 0.0, 0.0)),
            Some(1)
        );
        assert_eq!(
            slab_regions.locate(&slab_geo, &Point::new(-1.0, 0.0, 0.0)),
            None
        );
        assert!(RegionMap::slab_x_regions(&[0.0]).is_err());
        assert!(RegionMap::slab_x_regions(&[10.0, 5.0]).is_err());

        let (sph_geo, sph_regions) = RegionMap::concentric_spheres(&[4.5, 24.0])?;
        assert_eq!(sph_regions.len(), 2);
        assert_eq!(
            sph_regions.locate(&sph_geo, &Point::new(2.0, 0.0, 0.0)),
            Some(0)
        );
        assert_eq!(
            sph_regions.locate(&sph_geo, &Point::new(10.0, 0.0, 0.0)),
            Some(1)
        );
        assert_eq!(
            sph_regions.locate(&sph_geo, &Point::new(30.0, 0.0, 0.0)),
            None
        );
        assert!(RegionMap::concentric_spheres(&[]).is_err());
        assert!(RegionMap::concentric_spheres(&[0.0, 5.0]).is_err());
        assert!(RegionMap::concentric_spheres(&[5.0, 5.0]).is_err());
        Ok(())
    }

    #[test]
    fn multi_region_total_xs_evaluates_per_region_and_majorant() -> Result<(), McError> {
        let (geo, regions) = RegionMap::slab_x_regions(&[0.0, 30.0, 80.0])
            .map_err(|err| McError::Tracking(format!("regions: {err}")))?;
        let tables = vec![
            toy::fissile_table()
                .map_err(|err| McError::Tracking(format!("fissile: {err}")))?,
            toy::absorber_table()
                .map_err(|err| McError::Tracking(format!("absorber: {err}")))?,
        ];
        let mat0 = Material {
            id: 0,
            nuclides: vec![(0, toy::TOY_FISSILE_DENSITY)],
        };
        let mat1 = Material {
            id: 1,
            nuclides: vec![(1, toy::TOY_ABSORBER_DENSITY)],
        };
        let materials = vec![mat0, mat1];
        let xs = MultiRegionTotalXs::new(&geo, Some(&regions), &materials, &tables);
        assert!(approx(
            xs.total(&Point::new(10.0, 0.0, 0.0), toy::TOY_SOURCE_ENERGY)?,
            0.02
        ));
        assert!(approx(
            xs.total(&Point::new(50.0, 0.0, 0.0), toy::TOY_SOURCE_ENERGY)?,
            0.025
        ));
        assert!(approx(
            xs.total(&Point::new(90.0, 0.0, 0.0), toy::TOY_SOURCE_ENERGY)?,
            0.0
        ));
        let maj = xs.majorant_over_tables()?;
        assert!(approx(maj.at(toy::TOY_SOURCE_ENERGY)?, 0.025));
        Ok(())
    }
}
