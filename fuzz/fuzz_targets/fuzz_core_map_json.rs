// SPDX-License-Identifier: MIT
#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let _ = atome_io::parse_core_map_bytes(data);
});
