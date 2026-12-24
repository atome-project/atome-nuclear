// SPDX-License-Identifier: MIT
#![no_main]

use libfuzzer_sys::fuzz_target;

const MAX_FUZZ_HDF5_BYTES: usize = 256 * 1024;

fuzz_target!(|data: &[u8]| {
    if data.len() > MAX_FUZZ_HDF5_BYTES {
        return;
    }
    let path = std::env::temp_dir()
        .join(format!("atome_fuzz_{}.h5", std::process::id()));
    if std::fs::write(&path, data).is_ok() {
        let _ = atome_io::load_openmc_core_statepoint(&path, None);
        let _ = std::fs::remove_file(&path);
    }
});
