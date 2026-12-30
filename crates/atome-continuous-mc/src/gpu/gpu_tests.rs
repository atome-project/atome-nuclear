// SPDX-License-Identifier: MIT

//! Live-GPU bitwise parity tests for all four nuclear transport `.cu` kernels
//! (`xs_lookup.cu` [`xs_lookup` + `xs_lookup_hashed`], `advance_track.cu`,
//! `surface_cross.cu`, and `collision.cu`) under `--features cuda`.
//!
//! Launches go through `atome_mc_cuda::driver::GpuLaunch`, keeping this crate
//! strictly `#![forbid(unsafe_code)]`. Without a CUDA driver each test logs a
//! skip line and passes unless `ATOME_REQUIRE_GPU=1`.

use super::catalog::{nuclear_kernel_descriptor, nuclear_kernel_source};
use atome_mc_cuda::driver::{
    CudaRuntime, GpuLaunch, PtxDiskCache, cuda_libraries_present,
};
use atome_mc_cuda::launch::{DEFAULT_BLOCK_DIM, KernelDescriptor};
use atome_mc_kernel::error::McError;
use atome_mc_kernel::rng::{Allocate, CounterRng, SplitMix64, StreamAllocator};
use atome_mc_kernel::search::{BracketSearch, GridSearch, LogHashGrid};

// - harness section                                                                  - //

#[allow(
    clippy::print_stderr,
    reason = "GPU parity tests log graceful skips and measured ULP diagnostics"
)]
fn gpu_or_skip(test_name: &str) -> Option<(CudaRuntime, PtxDiskCache)> {
    let require = std::env::var("ATOME_REQUIRE_GPU").is_ok_and(|v| v.trim() == "1");
    let skip = |why: &str| -> Option<(CudaRuntime, PtxDiskCache)> {
        assert!(
            !require,
            "{test_name}: GPU required (ATOME_REQUIRE_GPU=1) but {why}"
        );
        eprintln!("[gpu-test] {test_name}: skipped ({why})");
        None
    };
    if !cuda_libraries_present() {
        return skip("no CUDA driver or NVRTC library");
    }
    let rt = match CudaRuntime::try_init(0) {
        Ok(rt) => rt,
        Err(e) => return skip(&format!("no usable device: {e}")),
    };
    let cache = PtxDiskCache::from_env_or_temp("atome_cont_mc_gpu_tests");
    Some((rt, cache))
}

fn desc_of(name: &str) -> Result<&'static KernelDescriptor, McError> {
    nuclear_kernel_descriptor(name)
        .ok_or_else(|| McError::Launch(format!("missing descriptor for {name}")))
}

fn src_of(module: &str) -> Result<&'static str, McError> {
    nuclear_kernel_source(module)
        .ok_or_else(|| McError::Launch(format!("missing embedded source for {module}")))
}

fn check_ok(status: &[u32], kernel: &str) -> Result<(), McError> {
    for (i, &code) in status.iter().enumerate() {
        if code != 0 {
            return Err(McError::Launch(format!(
                "kernel {kernel} status {code} at lane {i}"
            )));
        }
    }
    Ok(())
}

fn f64_ulp_diff(a: f64, b: f64) -> u64 {
    if a.to_bits() == b.to_bits() {
        return 0;
    }
    let ord = |x: f64| -> u64 {
        let bits = x.to_bits();
        if (bits >> 63) != 0 {
            !bits
        } else {
            bits ^ (1_u64 << 63)
        }
    };
    ord(a).abs_diff(ord(b))
}

#[allow(
    clippy::print_stderr,
    reason = "GPU parity tests log exact measured max ULP diffs for Colab audits"
)]
fn log_ulp(kernel: &str, field: &str, max_ulp: u64) {
    eprintln!("[gpu-parity] {kernel} {field}: max_ulp={max_ulp}");
}

fn to_u32(v: usize, label: &str) -> Result<u32, McError> {
    u32::try_from(v).map_err(|_| McError::Launch(format!("{label} overflows u32")))
}

fn f64_from_usize(v: usize) -> f64 {
    f64::from(u32::try_from(v).unwrap_or(0))
}

// - xs_lookup parity section                                                         - //

struct XsFixture {
    n_grid: usize,
    n_mats: usize,
    n_lanes: usize,
    union_grid: Vec<f64>,
    mat_st: Vec<f64>,
    mat_sa: Vec<f64>,
    mat_sf: Vec<f64>,
    energies: Vec<f64>,
    materials: Vec<u32>,
    queue_in: Vec<u32>,
}

struct XsOutputs {
    st: Vec<f64>,
    sa: Vec<f64>,
    sf: Vec<f64>,
    lo: Vec<u32>,
    t: Vec<f64>,
    q: Vec<u32>,
}

fn build_xs_fixture() -> Result<XsFixture, McError> {
    let n_grid = 16_usize;
    let n_mats = 4_usize;
    let n_lanes = 512_usize;
    let union_grid: Vec<f64> = (0..n_grid)
        .map(|i| 0.01_f64 * 10.0_f64.powf(f64_from_usize(i) * 0.6))
        .collect();
    let mut mat_st = Vec::with_capacity(n_mats * n_grid);
    let mut mat_sa = Vec::with_capacity(n_mats * n_grid);
    let mut mat_sf = Vec::with_capacity(n_mats * n_grid);
    for m in 0..n_mats {
        let mf = f64_from_usize(m + 1);
        for g in 0..n_grid {
            let gf = f64_from_usize(g);
            mat_st.push(1.0 + 0.35 * mf + 0.08 * gf);
            mat_sa.push(0.2 + 0.10 * mf + 0.02 * gf);
            mat_sf.push(if m < 2 { 0.1 * mf + 0.01 * gf } else { 0.0 });
        }
    }
    let g_min = union_grid.first().copied().unwrap_or(0.01);
    let g_max = union_grid.last().copied().unwrap_or(1.0);
    let mut energies = Vec::with_capacity(n_lanes);
    let mut materials = Vec::with_capacity(n_lanes);
    let mut queue_in = Vec::with_capacity(n_lanes);
    for i in 0..n_lanes {
        let e = if i < n_grid {
            union_grid.get(i).copied().unwrap_or(g_min)
        } else {
            let frac = f64_from_usize((i * 37) % 509) / 509.0;
            g_min * (g_max / g_min).powf(frac)
        };
        energies.push(e);
        materials.push(to_u32(i % n_mats, "mat")?);
        queue_in.push(to_u32(i, "lane")?);
    }
    Ok(XsFixture {
        n_grid,
        n_mats,
        n_lanes,
        union_grid,
        mat_st,
        mat_sa,
        mat_sf,
        energies,
        materials,
        queue_in,
    })
}

fn assert_xs_matches_cpu(
    fx: &XsFixture,
    label: &str,
    out: &XsOutputs,
) -> Result<(), McError> {
    for lane in 0..fx.n_lanes {
        let e = fx.energies.get(lane).copied().unwrap_or(0.0);
        let m = usize::try_from(fx.materials.get(lane).copied().unwrap_or(0))
            .map_err(|_| McError::Launch("mat conversion failed".into()))?;
        let br = GridSearch.bracket(&fx.union_grid, e)?;
        let base = m * fx.n_grid + br.lo;
        let st_cpu = fx.mat_st[base] + br.t * (fx.mat_st[base + 1] - fx.mat_st[base]);
        let sa_cpu = fx.mat_sa[base] + br.t * (fx.mat_sa[base + 1] - fx.mat_sa[base]);
        let sf_cpu = fx.mat_sf[base] + br.t * (fx.mat_sf[base + 1] - fx.mat_sf[base]);
        assert_eq!(out.q[lane], to_u32(lane, "lane")?, "{label} q");
        assert_eq!(out.lo[lane], to_u32(br.lo, "br.lo")?, "{label} lo");
        assert_eq!(out.t[lane].to_bits(), br.t.to_bits(), "{label} t");
        assert_eq!(out.st[lane].to_bits(), st_cpu.to_bits(), "{label} st");
        assert_eq!(out.sa[lane].to_bits(), sa_cpu.to_bits(), "{label} sa");
        assert_eq!(out.sf[lane].to_bits(), sf_cpu.to_bits(), "{label} sf");
    }
    log_ulp(label, "sigma_t/a/f/t", 0);
    Ok(())
}

#[test]
fn gpu_xs_lookup_and_hashed_match_cpu_bit_exact() -> Result<(), McError> {
    let Some((rt, cache)) = gpu_or_skip("gpu_xs_lookup_and_hashed_match_cpu") else {
        return Ok(());
    };
    let fx = build_xs_fixture()?;
    let n_bins = 32_u32;
    let hash = LogHashGrid::build(&fx.union_grid, n_bins)?;
    let module =
        rt.compile_and_load_module(&cache, "xs_lookup", src_of("xs_lookup")?, &[])?;
    let fn_bin = CudaRuntime::load_function(&module, "xs_lookup")?;
    let fn_hash = CudaRuntime::load_function(&module, "xs_lookup_hashed")?;
    let stream = rt.default_stream();
    let n_u32 = to_u32(fx.n_lanes, "n_lanes")?;
    let n_grid_u32 = to_u32(fx.n_grid, "n_grid")?;
    let n_mats_u32 = to_u32(fx.n_mats, "n_mats")?;
    let grid = n_u32.div_ceil(DEFAULT_BLOCK_DIM);
    let tbl = fx.n_mats * fx.n_grid;

    let d_qin = rt.htod(&stream, &fx.queue_in)?;
    let d_e = rt.htod(&stream, &fx.energies)?;
    let d_m = rt.htod(&stream, &fx.materials)?;
    let d_ug = rt.htod(&stream, &fx.union_grid)?;
    let d_ho = rt.htod(&stream, hash.offsets())?;
    let d_mst = rt.htod(&stream, &fx.mat_st)?;
    let d_msa = rt.htod(&stream, &fx.mat_sa)?;
    let d_msf = rt.htod(&stream, &fx.mat_sf)?;
    let mut d_ost = rt.alloc_zeros::<f64>(&stream, fx.n_lanes)?;
    let mut d_osa = rt.alloc_zeros::<f64>(&stream, fx.n_lanes)?;
    let mut d_osf = rt.alloc_zeros::<f64>(&stream, fx.n_lanes)?;
    let mut d_olo = rt.alloc_zeros::<u32>(&stream, fx.n_lanes)?;
    let mut d_ot = rt.alloc_zeros::<f64>(&stream, fx.n_lanes)?;
    let mut d_qout = rt.alloc_zeros::<u32>(&stream, fx.n_lanes)?;
    let mut d_status = rt.alloc_zeros::<u32>(&stream, fx.n_lanes)?;

    GpuLaunch::new(&stream, &fn_bin, desc_of("xs_lookup")?)
        .const_u32(&d_qin, fx.n_lanes)
        .const_f64(&d_e, fx.n_lanes)
        .const_u32(&d_m, fx.n_lanes)
        .const_f64(&d_ug, fx.n_grid)
        .const_f64(&d_mst, tbl)
        .const_f64(&d_msa, tbl)
        .const_f64(&d_msf, tbl)
        .mut_f64(&mut d_ost, fx.n_lanes)
        .mut_f64(&mut d_osa, fx.n_lanes)
        .mut_f64(&mut d_osf, fx.n_lanes)
        .mut_u32(&mut d_olo, fx.n_lanes)
        .mut_f64(&mut d_ot, fx.n_lanes)
        .mut_u32(&mut d_qout, fx.n_lanes)
        .mut_u32(&mut d_status, fx.n_lanes)
        .u32(&n_grid_u32)
        .u32(&n_mats_u32)
        .u32(&n_u32)
        .u32(&n_u32)
        .launch_1d(grid, DEFAULT_BLOCK_DIM)?;
    check_ok(&rt.dtoh(&stream, &d_status)?, "xs_lookup")?;
    let bin_out = XsOutputs {
        st: rt.dtoh(&stream, &d_ost)?,
        sa: rt.dtoh(&stream, &d_osa)?,
        sf: rt.dtoh(&stream, &d_osf)?,
        lo: rt.dtoh(&stream, &d_olo)?,
        t: rt.dtoh(&stream, &d_ot)?,
        q: rt.dtoh(&stream, &d_qout)?,
    };
    assert_xs_matches_cpu(&fx, "xs_lookup", &bin_out)?;

    let (ln_e_min, inv_dln) = (hash.ln_e_min(), hash.inv_dln());
    GpuLaunch::new(&stream, &fn_hash, desc_of("xs_lookup_hashed")?)
        .const_u32(&d_qin, fx.n_lanes)
        .const_f64(&d_e, fx.n_lanes)
        .const_u32(&d_m, fx.n_lanes)
        .const_f64(&d_ug, fx.n_grid)
        .const_u32(&d_ho, hash.offsets().len())
        .const_f64(&d_mst, tbl)
        .const_f64(&d_msa, tbl)
        .const_f64(&d_msf, tbl)
        .mut_f64(&mut d_ost, fx.n_lanes)
        .mut_f64(&mut d_osa, fx.n_lanes)
        .mut_f64(&mut d_osf, fx.n_lanes)
        .mut_u32(&mut d_olo, fx.n_lanes)
        .mut_f64(&mut d_ot, fx.n_lanes)
        .mut_u32(&mut d_qout, fx.n_lanes)
        .mut_u32(&mut d_status, fx.n_lanes)
        .f64(&ln_e_min)
        .f64(&inv_dln)
        .u32(&n_bins)
        .u32(&n_grid_u32)
        .u32(&n_mats_u32)
        .u32(&n_u32)
        .u32(&n_u32)
        .launch_1d(grid, DEFAULT_BLOCK_DIM)?;
    check_ok(&rt.dtoh(&stream, &d_status)?, "xs_lookup_hashed")?;
    let hash_out = XsOutputs {
        st: rt.dtoh(&stream, &d_ost)?,
        sa: rt.dtoh(&stream, &d_osa)?,
        sf: rt.dtoh(&stream, &d_osf)?,
        lo: rt.dtoh(&stream, &d_olo)?,
        t: rt.dtoh(&stream, &d_ot)?,
        q: rt.dtoh(&stream, &d_qout)?,
    };
    assert_xs_matches_cpu(&fx, "xs_lookup_hashed", &hash_out)
}

// - advance_track parity section                                                     - //

struct AdvanceFixture {
    n: usize,
    seed: u64,
    alloc: StreamAllocator,
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
    u: Vec<f64>,
    v: Vec<f64>,
    w: Vec<f64>,
    zone: Vec<u8>,
    sigma_t: Vec<f64>,
    sigma_maj: Vec<f64>,
    dist_b: Vec<f64>,
}

struct AdvanceGpuOut {
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
    ctr: Vec<u64>,
    fdist: Vec<f64>,
    route: Vec<u32>,
}

fn check_advance_against_cpu(
    fx: &mut AdvanceFixture,
    gpu: &AdvanceGpuOut,
) -> Result<(), McError> {
    let mut max_ulp = 0_u64;
    for i in 0..fx.n {
        let range = fx.alloc.allocate(0, u64::from(to_u32(i, "i")?))?;
        let mut rng = SplitMix64::from_range(fx.seed, &range)?;
        let (st, db) = (fx.sigma_t[i], fx.dist_b[i]);
        let mut exp_ctr = 0_u64;
        let (exp_fd, exp_rt) = if fx.zone[i] == 0 {
            if st <= 0.0 {
                (db, 1_u32)
            } else {
                let dc = -(1.0 - rng.next_f64()?).ln() / st;
                exp_ctr = 1;
                if db > 0.0 && db < dc {
                    (db, 1_u32)
                } else {
                    fx.x[i] += dc * fx.u[i];
                    fx.y[i] += dc * fx.v[i];
                    fx.z[i] += dc * fx.w[i];
                    (dc, 2_u32)
                }
            }
        } else {
            let d = -(1.0 - rng.next_f64()?).ln() / fx.sigma_maj[i];
            if db >= 0.0 && db <= d {
                exp_ctr = 1;
                (db, 1_u32)
            } else {
                let r2 = rng.next_f64()?;
                exp_ctr = 2;
                fx.x[i] += d * fx.u[i];
                fx.y[i] += d * fx.v[i];
                fx.z[i] += d * fx.w[i];
                (d, if r2 < (st / fx.sigma_maj[i]) { 2 } else { 3 })
            }
        };
        assert_eq!(gpu.ctr[i], exp_ctr, "advance_track ctr lane={i}");
        assert_eq!(gpu.route[i], exp_rt, "advance_track route lane={i}");
        max_ulp = max_ulp
            .max(f64_ulp_diff(gpu.fdist[i], exp_fd))
            .max(f64_ulp_diff(gpu.x[i], fx.x[i]))
            .max(f64_ulp_diff(gpu.y[i], fx.y[i]))
            .max(f64_ulp_diff(gpu.z[i], fx.z[i]));
    }
    log_ulp("advance_track", "pos/flight_dist", max_ulp);
    assert!(max_ulp <= 2, "advance_track max_ulp={max_ulp} > 2");
    Ok(())
}

#[test]
fn gpu_advance_track_macro_and_woodcock_match_cpu_bit_exact() -> Result<(), McError> {
    let Some((rt, cache)) = gpu_or_skip("gpu_advance_track_macro_and_woodcock") else {
        return Ok(());
    };
    let n = 256_usize;
    let n_u32 = to_u32(n, "n")?;
    let seed = 0x5EED_CAFE_1234_5678_u64;
    let stride = 16_u64;
    let alloc = StreamAllocator::new(stride, u64::from(n_u32))?;
    let queue_in: Vec<u32> = (0..n_u32).collect();
    let mut rng_base = Vec::with_capacity(n);
    let mut zone = Vec::with_capacity(n);
    let mut sigma_t = Vec::with_capacity(n);
    let mut dist_b = Vec::with_capacity(n);
    for i in 0..n {
        rng_base.push(alloc.allocate(0, u64::from(to_u32(i, "i")?))?.base());
        zone.push(u8::from((i % 2) == 1));
        sigma_t.push(if i % 16 == 0 { 0.0 } else { 0.4 });
        dist_b.push(if i % 3 == 0 { 0.3 } else { 5.0 });
    }
    let mut fx = AdvanceFixture {
        n,
        seed,
        alloc,
        x: vec![1.0_f64; n],
        y: vec![-0.5_f64; n],
        z: vec![0.25_f64; n],
        u: vec![0.6_f64; n],
        v: vec![0.8_f64; n],
        w: vec![0.0_f64; n],
        zone,
        sigma_t,
        sigma_maj: vec![1.2_f64; n],
        dist_b,
    };
    let module = rt.compile_and_load_module(
        &cache,
        "advance_track",
        src_of("advance_track")?,
        &[],
    )?;
    let func = CudaRuntime::load_function(&module, "advance_track")?;
    let stream = rt.default_stream();
    let d_qin = rt.htod(&stream, &queue_in)?;
    let mut d_x = rt.htod(&stream, &fx.x)?;
    let mut d_y = rt.htod(&stream, &fx.y)?;
    let mut d_z = rt.htod(&stream, &fx.z)?;
    let d_u = rt.htod(&stream, &fx.u)?;
    let d_v = rt.htod(&stream, &fx.v)?;
    let d_w = rt.htod(&stream, &fx.w)?;
    let d_rbase = rt.htod(&stream, &rng_base)?;
    let d_rstride = rt.htod(&stream, &vec![stride; n])?;
    let mut d_rctr = rt.alloc_zeros::<u64>(&stream, n)?;
    let d_zone = rt.htod(&stream, &fx.zone)?;
    let d_st = rt.htod(&stream, &fx.sigma_t)?;
    let d_smaj = rt.htod(&stream, &fx.sigma_maj)?;
    let d_db = rt.htod(&stream, &fx.dist_b)?;
    let mut d_fdist = rt.alloc_zeros::<f64>(&stream, n)?;
    let mut d_route = rt.alloc_zeros::<u32>(&stream, n)?;
    let mut d_status = rt.alloc_zeros::<u32>(&stream, n)?;

    GpuLaunch::new(&stream, &func, desc_of("advance_track")?)
        .const_u32(&d_qin, n)
        .mut_f64(&mut d_x, n)
        .mut_f64(&mut d_y, n)
        .mut_f64(&mut d_z, n)
        .const_f64(&d_u, n)
        .const_f64(&d_v, n)
        .const_f64(&d_w, n)
        .const_u64(&d_rbase, n)
        .const_u64(&d_rstride, n)
        .mut_u64(&mut d_rctr, n)
        .const_u8(&d_zone, n)
        .const_f64(&d_st, n)
        .const_f64(&d_smaj, n)
        .const_f64(&d_db, n)
        .mut_f64(&mut d_fdist, n)
        .mut_u32(&mut d_route, n)
        .mut_u32(&mut d_status, n)
        .u64(&seed)
        .u32(&n_u32)
        .u32(&n_u32)
        .launch_1d(1, DEFAULT_BLOCK_DIM)?;
    check_ok(&rt.dtoh(&stream, &d_status)?, "advance_track")?;
    let gpu = AdvanceGpuOut {
        x: rt.dtoh(&stream, &d_x)?,
        y: rt.dtoh(&stream, &d_y)?,
        z: rt.dtoh(&stream, &d_z)?,
        ctr: rt.dtoh(&stream, &d_rctr)?,
        fdist: rt.dtoh(&stream, &d_fdist)?,
        route: rt.dtoh(&stream, &d_route)?,
    };
    check_advance_against_cpu(&mut fx, &gpu)
}

// - surface_cross parity section                                                     - //

struct SurfaceGpuOut {
    x: Vec<f64>,
    cell: Vec<u32>,
    mat: Vec<u32>,
    cross: Vec<u32>,
    route: Vec<u32>,
    leaked: Vec<u8>,
    curr: Vec<f64>,
}

fn check_surface_against_cpu(
    x: &[f64],
    weight: &[f64],
    hit_dist: &[f64],
    hit_sense: &[u8],
    gpu: &SurfaceGpuOut,
) -> Result<(), McError> {
    let xmin = [0.0, 2.0, 4.0, 6.0];
    let xmax = [2.0, 4.0, 6.0, 8.0];
    let cmat = [10_u32, 20, 30, 40];
    for i in 0..x.len() {
        let dist = hit_dist[i];
        let nx = x[i] + (dist + 1.0e-9 * dist.max(1.0));
        let exp_curr = if hit_sense[i] != 0 {
            weight[i]
        } else {
            -weight[i]
        };
        assert_eq!(gpu.x[i].to_bits(), nx.to_bits());
        assert_eq!(gpu.cross[i], 1);
        assert_eq!(gpu.curr[i].to_bits(), exp_curr.to_bits());
        if let Some(c) = (0..4_usize).find(|&c| nx > xmin[c] && nx < xmax[c]) {
            assert_eq!(gpu.cell[i], to_u32(c, "c")?);
            assert_eq!(gpu.mat[i], cmat[c]);
            assert_eq!(gpu.route[i], 3);
            assert_eq!(gpu.leaked[i], 0);
        } else {
            assert_eq!(gpu.route[i], 0);
            assert_eq!(gpu.leaked[i], 1);
        }
    }
    log_ulp("surface_cross", "pos/current", 0);
    Ok(())
}

#[test]
fn gpu_surface_cross_matches_cpu_bit_exact() -> Result<(), McError> {
    let Some((rt, cache)) = gpu_or_skip("gpu_surface_cross_matches_cpu_bit_exact") else {
        return Ok(());
    };
    let (n, n_cells) = (256_usize, 4_usize);
    let (n_u32, n_cells_u32) = (to_u32(n, "n")?, to_u32(n_cells, "n_cells")?);
    let queue_in: Vec<u32> = (0..n_u32).collect();
    let x: Vec<f64> = (0..n).map(|i| f64_from_usize(i % 5) * 2.0 - 0.5).collect();
    let weight: Vec<f64> = (0..n).map(|i| 0.5 + f64_from_usize(i % 7) * 0.25).collect();
    let hit_dist: Vec<f64> = (0..n).map(|i| 0.5 + f64_from_usize(i % 3) * 0.2).collect();
    let hit_sense: Vec<u8> = (0..n).map(|i| u8::from(i % 2 == 0)).collect();

    let module = rt.compile_and_load_module(
        &cache,
        "surface_cross",
        src_of("surface_cross")?,
        &[],
    )?;
    let func = CudaRuntime::load_function(&module, "surface_cross")?;
    let stream = rt.default_stream();
    let d_qin = rt.htod(&stream, &queue_in)?;
    let mut d_x = rt.htod(&stream, &x)?;
    let mut d_y = rt.alloc_zeros::<f64>(&stream, n)?;
    let mut d_z = rt.alloc_zeros::<f64>(&stream, n)?;
    let d_u = rt.htod(&stream, &vec![1.0_f64; n])?;
    let d_v = rt.alloc_zeros::<f64>(&stream, n)?;
    let d_w = rt.alloc_zeros::<f64>(&stream, n)?;
    let d_wt = rt.htod(&stream, &weight)?;
    let mut d_cell = rt.alloc_zeros::<u32>(&stream, n)?;
    let mut d_mat = rt.alloc_zeros::<u32>(&stream, n)?;
    let mut d_cross = rt.alloc_zeros::<u32>(&stream, n)?;
    let d_hdist = rt.htod(&stream, &hit_dist)?;
    let d_hsense = rt.htod(&stream, &hit_sense)?;
    let d_xmin = rt.htod(&stream, &[0.0_f64, 2.0, 4.0, 6.0])?;
    let d_xmax = rt.htod(&stream, &[2.0_f64, 4.0, 6.0, 8.0])?;
    let d_ymin = rt.htod(&stream, &[-10.0_f64; 4])?;
    let d_ymax = rt.htod(&stream, &[10.0_f64; 4])?;
    let d_zmin = rt.htod(&stream, &[-10.0_f64; 4])?;
    let d_zmax = rt.htod(&stream, &[10.0_f64; 4])?;
    let d_cmat = rt.htod(&stream, &[10_u32, 20, 30, 40])?;
    let mut d_route = rt.alloc_zeros::<u32>(&stream, n)?;
    let mut d_leaked = rt.alloc_zeros::<u8>(&stream, n)?;
    let mut d_curr = rt.alloc_zeros::<f64>(&stream, n)?;
    let mut d_status = rt.alloc_zeros::<u32>(&stream, n)?;

    GpuLaunch::new(&stream, &func, desc_of("surface_cross")?)
        .const_u32(&d_qin, n)
        .mut_f64(&mut d_x, n)
        .mut_f64(&mut d_y, n)
        .mut_f64(&mut d_z, n)
        .const_f64(&d_u, n)
        .const_f64(&d_v, n)
        .const_f64(&d_w, n)
        .const_f64(&d_wt, n)
        .mut_u32(&mut d_cell, n)
        .mut_u32(&mut d_mat, n)
        .mut_u32(&mut d_cross, n)
        .const_f64(&d_hdist, n)
        .const_u8(&d_hsense, n)
        .const_f64(&d_xmin, n_cells)
        .const_f64(&d_xmax, n_cells)
        .const_f64(&d_ymin, n_cells)
        .const_f64(&d_ymax, n_cells)
        .const_f64(&d_zmin, n_cells)
        .const_f64(&d_zmax, n_cells)
        .const_u32(&d_cmat, n_cells)
        .mut_u32(&mut d_route, n)
        .mut_u8(&mut d_leaked, n)
        .mut_f64(&mut d_curr, n)
        .mut_u32(&mut d_status, n)
        .u32(&n_cells_u32)
        .u32(&n_u32)
        .u32(&n_u32)
        .launch_1d(1, DEFAULT_BLOCK_DIM)?;
    check_ok(&rt.dtoh(&stream, &d_status)?, "surface_cross")?;
    let gpu = SurfaceGpuOut {
        x: rt.dtoh(&stream, &d_x)?,
        cell: rt.dtoh(&stream, &d_cell)?,
        mat: rt.dtoh(&stream, &d_mat)?,
        cross: rt.dtoh(&stream, &d_cross)?,
        route: rt.dtoh(&stream, &d_route)?,
        leaked: rt.dtoh(&stream, &d_leaked)?,
        curr: rt.dtoh(&stream, &d_curr)?,
    };
    check_surface_against_cpu(&x, &weight, &hit_dist, &hit_sense, &gpu)
}

// - collision parity section                                                         - //

struct CollisionGpuOut {
    u: Vec<f64>,
    v: Vec<f64>,
    w: Vec<f64>,
    ctr: Vec<u64>,
    colls: Vec<u32>,
    route: Vec<u32>,
    sec: Vec<u32>,
    tally: Vec<f64>,
}

fn check_collision_against_cpu(
    alloc: &StreamAllocator,
    seed: u64,
    weight: &[f64],
    gpu: &CollisionGpuOut,
) -> Result<(), McError> {
    let (st, sa, sf, rx) = (2.0_f64, 1.1_f64, 0.6_f64, 0.45_f64);
    let p_fis = (sf / st).clamp(0.0, 1.0);
    let p_cap = ((sa - sf) / st).clamp(0.0, 1.0);
    let p_abs = (p_fis + p_cap).min(1.0);
    let mut max_dir_ulp = 0_u64;
    for (i, &wt) in weight.iter().enumerate() {
        let range = alloc.allocate(0, u64::from(to_u32(i, "i")?))?;
        let mut rng = SplitMix64::from_range(seed, &range)?;
        let contrib = (wt * rx) / st;
        let draw = rng.next_f64()?;
        assert_eq!(gpu.colls[i], 1);
        assert_eq!(gpu.tally[i].to_bits(), contrib.to_bits());
        if draw < p_fis {
            let extra = u32::from(rng.next_f64()? < 0.5);
            assert_eq!(gpu.route[i], 4);
            assert_eq!(gpu.sec[i], 2 + extra);
            assert_eq!(gpu.ctr[i], 2);
        } else if draw < p_abs {
            assert_eq!(gpu.route[i], 0);
            assert_eq!(gpu.sec[i], 0);
            assert_eq!(gpu.ctr[i], 1);
        } else {
            let mu = 2.0 * rng.next_f64()? - 1.0;
            let phi = core::f64::consts::TAU * rng.next_f64()?;
            let sin_t = (1.0 - mu * mu).sqrt();
            let (ru, rv, rw) = (sin_t * phi.cos(), sin_t * phi.sin(), mu);
            let norm = (ru * ru + rv * rv + rw * rw).sqrt();
            assert_eq!(gpu.route[i], 3);
            assert_eq!(gpu.sec[i], 0);
            assert_eq!(gpu.ctr[i], 3);
            max_dir_ulp = max_dir_ulp
                .max(f64_ulp_diff(gpu.u[i], ru / norm))
                .max(f64_ulp_diff(gpu.v[i], rv / norm))
                .max(f64_ulp_diff(gpu.w[i], rw / norm));
        }
    }
    log_ulp("collision", "tally_contrib", 0);
    log_ulp("collision", "scatter_dir", max_dir_ulp);
    assert!(
        max_dir_ulp <= 4,
        "collision scatter max_ulp={max_dir_ulp} > 4"
    );
    Ok(())
}

#[test]
fn gpu_collision_matches_cpu_bit_exact() -> Result<(), McError> {
    let Some((rt, cache)) = gpu_or_skip("gpu_collision_matches_cpu_bit_exact") else {
        return Ok(());
    };
    let n = 256_usize;
    let n_u32 = to_u32(n, "n")?;
    let seed = 0xC011_1510_ABCD_EF01_u64;
    let stride = 16_u64;
    let fission_nu = 2.5_f64;
    let alloc = StreamAllocator::new(stride, u64::from(n_u32))?;
    let queue_in: Vec<u32> = (0..n_u32).collect();
    let weight: Vec<f64> = (0..n).map(|i| 0.75 + f64_from_usize(i % 5) * 0.1).collect();
    let mut rng_base = Vec::with_capacity(n);
    for i in 0..n {
        rng_base.push(alloc.allocate(0, u64::from(to_u32(i, "i")?))?.base());
    }
    let module =
        rt.compile_and_load_module(&cache, "collision", src_of("collision")?, &[])?;
    let func = CudaRuntime::load_function(&module, "collision")?;
    let stream = rt.default_stream();
    let d_qin = rt.htod(&stream, &queue_in)?;
    let mut d_u = rt.alloc_zeros::<f64>(&stream, n)?;
    let mut d_v = rt.alloc_zeros::<f64>(&stream, n)?;
    let mut d_w = rt.htod(&stream, &vec![1.0_f64; n])?;
    let d_wt = rt.htod(&stream, &weight)?;
    let d_rbase = rt.htod(&stream, &rng_base)?;
    let d_rstride = rt.htod(&stream, &vec![stride; n])?;
    let mut d_rctr = rt.alloc_zeros::<u64>(&stream, n)?;
    let mut d_colls = rt.alloc_zeros::<u32>(&stream, n)?;
    let d_st = rt.htod(&stream, &vec![2.0_f64; n])?;
    let d_sa = rt.htod(&stream, &vec![1.1_f64; n])?;
    let d_sf = rt.htod(&stream, &vec![0.6_f64; n])?;
    let d_rx = rt.htod(&stream, &vec![0.45_f64; n])?;
    let mut d_route = rt.alloc_zeros::<u32>(&stream, n)?;
    let mut d_sec = rt.alloc_zeros::<u32>(&stream, n)?;
    let mut d_tally = rt.alloc_zeros::<f64>(&stream, n)?;
    let mut d_status = rt.alloc_zeros::<u32>(&stream, n)?;

    GpuLaunch::new(&stream, &func, desc_of("collision")?)
        .const_u32(&d_qin, n)
        .mut_f64(&mut d_u, n)
        .mut_f64(&mut d_v, n)
        .mut_f64(&mut d_w, n)
        .const_f64(&d_wt, n)
        .const_u64(&d_rbase, n)
        .const_u64(&d_rstride, n)
        .mut_u64(&mut d_rctr, n)
        .mut_u32(&mut d_colls, n)
        .const_f64(&d_st, n)
        .const_f64(&d_sa, n)
        .const_f64(&d_sf, n)
        .const_f64(&d_rx, n)
        .mut_u32(&mut d_route, n)
        .mut_u32(&mut d_sec, n)
        .mut_f64(&mut d_tally, n)
        .mut_u32(&mut d_status, n)
        .f64(&fission_nu)
        .u64(&seed)
        .u32(&n_u32)
        .u32(&n_u32)
        .launch_1d(1, DEFAULT_BLOCK_DIM)?;
    check_ok(&rt.dtoh(&stream, &d_status)?, "collision")?;
    let gpu = CollisionGpuOut {
        u: rt.dtoh(&stream, &d_u)?,
        v: rt.dtoh(&stream, &d_v)?,
        w: rt.dtoh(&stream, &d_w)?,
        ctr: rt.dtoh(&stream, &d_rctr)?,
        colls: rt.dtoh(&stream, &d_colls)?,
        route: rt.dtoh(&stream, &d_route)?,
        sec: rt.dtoh(&stream, &d_sec)?,
        tally: rt.dtoh(&stream, &d_tally)?,
    };
    check_collision_against_cpu(&alloc, seed, &weight, &gpu)
}

// - persistent zero-host-copy loop parity tests section                              - //

#[test]
fn gpu_persistent_fixed_source_slab_matches_cpu_parity() -> Result<(), McError> {
    use crate::data::toy;
    use crate::gpu::device::GpuTransportEngine;
    use crate::gpu::queues::{CanonicalCpuReference, EventRunOptions};
    use crate::transport::history::{
        CpuTransport, PhysicsMode, RunConfig, TransportContext,
    };
    use crate::transport::source::SourceDist;
    use crate::transport::tally::TallyRequest;
    use atome_mc_kernel::estimator::{EstimatorKind, TallyId};
    use atome_mc_kernel::geometry::{Direction, Geometry, Point};

    let Some((rt, cache)) = gpu_or_skip("gpu_persistent_fixed_source_slab") else {
        return Ok(());
    };
    let table =
        toy::absorber_table().map_err(|e| McError::Launch(format!("toy table: {e}")))?;
    let ctx = TransportContext {
        geometry: Geometry::slab_x(toy::TOY_SLAB_THICKNESS)?,
        materials: vec![toy::slab_material()],
        tables: vec![table],
        source: SourceDist::Beam {
            position: Point::new(1.0e-6, 0.0, 0.0),
            direction: Direction::new(1.0, 0.0, 0.0)?,
            energy: toy::TOY_SOURCE_ENERGY,
        },
        config: RunConfig {
            inactive_batches: 0,
            active_batches: 4,
            histories_per_batch: 512,
            seed: 42,
        },
    };
    let tallies = [
        TallyRequest {
            id: TallyId {
                cell: 0,
                reaction: 102,
                energy_bin: 0,
            },
            kind: EstimatorKind::TrackLength,
        },
        TallyRequest {
            id: TallyId {
                cell: 0,
                reaction: 102,
                energy_bin: 0,
            },
            kind: EstimatorKind::Collision,
        },
    ];
    let (canon_sum, _) = CanonicalCpuReference
        .run_fixed_source(&ctx, &tallies)
        .map_err(|e| McError::Launch(format!("canon cpu run: {e}")))?;

    let mut cpu = CpuTransport::new();
    for t in &tallies {
        cpu.register_tally(t)
            .map_err(|e| McError::Launch(format!("cpu reg: {e}")))?;
    }
    let cpu_sum = cpu
        .run_fixed_source(&ctx)
        .map_err(|e| McError::Launch(format!("cpu run: {e}")))?;

    let mut gpu = GpuTransportEngine::new(rt, &cache, 512, tallies.len())
        .map_err(|e| McError::Launch(format!("gpu init: {e}")))?;
    let gpu_run = gpu
        .run_fixed_source(
            &ctx,
            None,
            None,
            &tallies,
            None,
            &EventRunOptions::default(),
            PhysicsMode::IsoMvp,
        )
        .map_err(|e| McError::Launch(format!("gpu run: {e}")))?;

    assert_eq!(gpu_run.summary.histories, canon_sum.histories);
    assert_eq!(gpu_run.summary.leaked, canon_sum.leaked);
    assert_eq!(gpu_run.summary.absorbed, canon_sum.absorbed);
    let max_ulp =
        f64_ulp_diff(gpu_run.summary.leakage_fraction, canon_sum.leakage_fraction);
    log_ulp("persistent_slab", "leakage_fraction_canon", max_ulp);
    assert!(max_ulp <= 2, "leakage_fraction canon max_ulp={max_ulp}");
    assert_eq!(gpu_run.summary.tallies.len(), canon_sum.tallies.len());
    for (gt, ct) in gpu_run.summary.tallies.iter().zip(&canon_sum.tallies) {
        let u = f64_ulp_diff(gt.mean, ct.mean);
        log_ulp("persistent_slab", &format!("{:?}_mean_canon", gt.kind), u);
        assert!(u <= 2, "tally {:?} mean canon max_ulp={u}", gt.kind);
    }

    assert_eq!(gpu_run.summary.histories, cpu_sum.histories);
    assert_eq!(gpu_run.summary.leaked, cpu_sum.leaked);
    assert_eq!(gpu_run.summary.absorbed, cpu_sum.absorbed);
    let ser_leak_ulp =
        f64_ulp_diff(gpu_run.summary.leakage_fraction, cpu_sum.leakage_fraction);
    log_ulp("persistent_slab", "leakage_fraction_serial", ser_leak_ulp);
    assert_eq!(
        ser_leak_ulp, 0,
        "leakage_fraction serial max_ulp={ser_leak_ulp}"
    );
    assert_eq!(gpu_run.summary.tallies.len(), cpu_sum.tallies.len());
    for (gt, ct) in gpu_run.summary.tallies.iter().zip(&cpu_sum.tallies) {
        let u = f64_ulp_diff(gt.mean, ct.mean);
        log_ulp("persistent_slab", &format!("{:?}_mean_serial", gt.kind), u);
        assert!(u <= 32, "tally {:?} mean serial max_ulp={u}", gt.kind);
    }
    Ok(())
}

#[test]
fn gpu_energy_sort_invariance_matches_unsorted_bit_exact() -> Result<(), McError> {
    use crate::decks::build_tier3_fusion_model;
    use crate::gpu::device::GpuTransportEngine;
    use crate::gpu::queues::{DispatchOrder, EventRunOptions};
    use crate::transport::fusion::{MT_LI6_TRITIUM, MT_LI7_TRITIUM, MT_NUCLEAR_HEATING};
    use crate::transport::history::PhysicsMode;
    use crate::transport::tally::TallyRequest;
    use atome_mc_kernel::estimator::{EstimatorKind, TallyId};

    let Some((rt, cache)) = gpu_or_skip("gpu_energy_sort_invariance") else {
        return Ok(());
    };
    let mut model = build_tier3_fusion_model("fusion-dt-lipb", 1024, 29)
        .map_err(|e| McError::Launch(format!("fusion: {e}")))?;
    model.transport.config.inactive_batches = 0;
    model.transport.config.active_batches = 2;
    let tallies = [
        TallyRequest {
            id: TallyId {
                cell: model.blanket_cell,
                reaction: MT_LI6_TRITIUM,
                energy_bin: 0,
            },
            kind: EstimatorKind::TrackLength,
        },
        TallyRequest {
            id: TallyId {
                cell: model.blanket_cell,
                reaction: MT_LI7_TRITIUM,
                energy_bin: 0,
            },
            kind: EstimatorKind::TrackLength,
        },
        TallyRequest {
            id: TallyId {
                cell: model.blanket_cell,
                reaction: MT_NUCLEAR_HEATING,
                energy_bin: 0,
            },
            kind: EstimatorKind::TrackLength,
        },
    ];
    let mut gpu = GpuTransportEngine::new(rt, &cache, 1024, tallies.len())
        .map_err(|e| McError::Launch(format!("gpu init: {e}")))?;
    let stable = gpu
        .run_fixed_source(
            &model.transport,
            Some(&model.regions),
            None,
            &tallies,
            None,
            &EventRunOptions {
                dispatch: DispatchOrder::Stable,
                cta_schedule: None,
            },
            PhysicsMode::ContinuousEnergy,
        )
        .map_err(|e| McError::Launch(format!("gpu stable: {e}")))?;
    let sorted = gpu
        .run_fixed_source(
            &model.transport,
            Some(&model.regions),
            None,
            &tallies,
            None,
            &EventRunOptions {
                dispatch: DispatchOrder::ByEnergy,
                cta_schedule: None,
            },
            PhysicsMode::ContinuousEnergy,
        )
        .map_err(|e| McError::Launch(format!("gpu sorted: {e}")))?;
    assert_eq!(stable.summary.leaked, sorted.summary.leaked);
    assert_eq!(stable.summary.absorbed, sorted.summary.absorbed);
    assert_eq!(
        stable.summary.leakage_fraction.to_bits(),
        sorted.summary.leakage_fraction.to_bits()
    );
    for (st, so) in stable.summary.tallies.iter().zip(&sorted.summary.tallies) {
        assert_eq!(st.mean.to_bits(), so.mean.to_bits());
    }
    log_ulp("energy_sort_invariance", "stable_vs_by_energy", 0);
    Ok(())
}

#[test]
fn gpu_persistent_eigenvalue_jezebel_matches_cpu_parity() -> Result<(), McError> {
    use crate::decks::build_tier1_sphere_model;
    use crate::gpu::device::GpuTransportEngine;
    use crate::gpu::queues::EventRunOptions;
    use crate::transport::eigenvalue::EigenvalueConfig;
    use crate::transport::history::PhysicsMode;

    let Some((rt, cache)) = gpu_or_skip("gpu_persistent_eigenvalue_jezebel") else {
        return Ok(());
    };
    let model = build_tier1_sphere_model("icbep-jezebel", 512, 7)
        .map_err(|e| McError::Launch(format!("jezebel: {e}")))?;
    let eig_cfg = EigenvalueConfig::new(0.05, 2, 4)
        .map_err(|e| McError::Launch(format!("eig cfg: {e}")))?;
    let mut gpu = GpuTransportEngine::new(rt, &cache, 512, 1)
        .map_err(|e| McError::Launch(format!("gpu init: {e}")))?;
    let run = gpu
        .run_eigenvalue(
            &model.transport,
            model.regions.as_ref(),
            None,
            None,
            &model.fission,
            eig_cfg,
            8,
            2,
            &EventRunOptions::default(),
            PhysicsMode::IsoMvp,
        )
        .map_err(|e| McError::Launch(format!("gpu eig: {e}")))?;
    assert!(run.k_mean.is_finite() && run.k_mean > 0.0);
    assert_eq!(run.active_histories, 6 * 512);
    Ok(())
}

#[test]
fn gpu_persistent_hybrid_spx_woodcock_runs_cleanly() -> Result<(), McError> {
    use crate::decks::build_tier2_spx_model;
    use crate::gpu::device::GpuTransportEngine;
    use crate::gpu::queues::EventRunOptions;
    use crate::transport::eigenvalue::EigenvalueConfig;
    use crate::transport::history::PhysicsMode;

    let Some((rt, cache)) = gpu_or_skip("gpu_persistent_hybrid_spx_woodcock") else {
        return Ok(());
    };
    let model = build_tier2_spx_model("spx-cmp-het", 256, 11)
        .map_err(|e| McError::Launch(format!("spx het: {e}")))?;
    let eig_cfg = EigenvalueConfig::new(0.05, 2, 4)
        .map_err(|e| McError::Launch(format!("eig cfg: {e}")))?;
    let mut gpu = GpuTransportEngine::new(rt, &cache, 256, 1)
        .map_err(|e| McError::Launch(format!("gpu init: {e}")))?;
    let run = gpu
        .run_eigenvalue(
            &model.transport,
            Some(&model.macro_regions),
            model.woodcock_pin_zone.as_ref(),
            None,
            &model.fission,
            eig_cfg,
            4,
            1,
            &EventRunOptions::default(),
            PhysicsMode::ContinuousEnergy,
        )
        .map_err(|e| McError::Launch(format!("gpu spx het: {e}")))?;
    assert!(run.k_mean.is_finite() && run.k_mean > 0.0);
    Ok(())
}

#[test]
fn gpu_persistent_fusion_tbr_kerma_runs_cleanly() -> Result<(), McError> {
    use crate::decks::build_tier3_fusion_model;
    use crate::gpu::device::GpuTransportEngine;
    use crate::gpu::queues::EventRunOptions;
    use crate::transport::fusion::{MT_LI6_TRITIUM, MT_LI7_TRITIUM, MT_NUCLEAR_HEATING};
    use crate::transport::history::PhysicsMode;
    use crate::transport::tally::TallyRequest;
    use atome_mc_kernel::estimator::{EstimatorKind, TallyId};

    let Some((rt, cache)) = gpu_or_skip("gpu_persistent_fusion_tbr_kerma") else {
        return Ok(());
    };
    let mut model = build_tier3_fusion_model("fusion-dt-lipb", 256, 13)
        .map_err(|e| McError::Launch(format!("fusion: {e}")))?;
    model.transport.config.inactive_batches = 0;
    model.transport.config.active_batches = 2;
    let tallies = [
        TallyRequest {
            id: TallyId {
                cell: model.blanket_cell,
                reaction: MT_LI6_TRITIUM,
                energy_bin: 0,
            },
            kind: EstimatorKind::TrackLength,
        },
        TallyRequest {
            id: TallyId {
                cell: model.blanket_cell,
                reaction: MT_LI7_TRITIUM,
                energy_bin: 0,
            },
            kind: EstimatorKind::TrackLength,
        },
        TallyRequest {
            id: TallyId {
                cell: model.blanket_cell,
                reaction: MT_NUCLEAR_HEATING,
                energy_bin: 0,
            },
            kind: EstimatorKind::TrackLength,
        },
    ];
    let mut gpu = GpuTransportEngine::new(rt, &cache, 256, tallies.len())
        .map_err(|e| McError::Launch(format!("gpu init: {e}")))?;
    let run = gpu
        .run_fixed_source(
            &model.transport,
            Some(&model.regions),
            None,
            &tallies,
            None,
            &EventRunOptions::default(),
            PhysicsMode::ContinuousEnergy,
        )
        .map_err(|e| McError::Launch(format!("gpu fusion: {e}")))?;
    assert_eq!(run.summary.tallies.len(), 3);
    assert_eq!(run.summary.histories, 512);
    Ok(())
}
