// SPDX-License-Identifier: MIT
#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let _ = atome_neutronics::AtgCompressedTrajectory::from_bytes(data);
});
