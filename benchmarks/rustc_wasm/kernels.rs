//! Standalone `#![no_std]` Rust kernels compiled with `rustc --target wasm32-unknown-unknown`
//! for end-to-end lifting, `egg` superoptimization, and Z3/Wasmtime equivalence testing.
#![no_std]

use core::panic::PanicInfo;

#[panic_handler]
fn panic(_info: &PanicInfo<'_>) -> ! {
    loop {}
}

#[no_mangle]
pub extern "C" fn abs_diff_i32(a: i32, b: i32) -> i32 {
    if a > b {
        a.wrapping_sub(b)
    } else {
        b.wrapping_sub(a)
    }
}

#[no_mangle]
pub extern "C" fn clamp_u8(x: i32) -> i32 {
    if x < 0 {
        0
    } else if x > 255 {
        255
    } else {
        x
    }
}

#[no_mangle]
pub extern "C" fn branchless_min_i32(a: i32, b: i32) -> i32 {
    if a < b {
        a
    } else {
        b
    }
}

#[no_mangle]
pub extern "C" fn blend_mask_i32(a: i32, b: i32, cond: i32) -> i32 {
    let m = if cond != 0 { -1 } else { 0 };
    (a & m) | (b & !m)
}

#[no_mangle]
pub extern "C" fn byte_xor_checksum(ptr: i32, val: i32) -> i32 {
    let base = (ptr & 0x0FFF) as usize as *mut u8;
    // Safety: caller provides an in-bounds scratch offset within linear memory page 0.
    // Separate offsets (0 and 4) prevent LLVM store-merging into i32.store16.
    unsafe {
        base.write((val & 0xFF) as u8);
        base.add(4).write((((val as u32) >> 8) & 0xFF) as u8);
        let lo = i32::from(base.read());
        let hi = i32::from(base.add(4).read());
        (lo ^ hi) & 0xFF
    }
}

#[no_mangle]
pub extern "C" fn u32_hash_mix(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x
}

#[no_mangle]
pub extern "C" fn i64_bit_mix(mut x: i64, s: i64) -> i64 {
    let sh = s & 15;
    x ^= (x as u64).wrapping_shr(sh as u32) as i64;
    x = x.wrapping_shl(1) ^ 0x5555_5555;
    x
}

#[no_mangle]
pub extern "C" fn dsp_soft_clip_f32(x: f32) -> f32 {
    let ax = if x < 0.0 { -x } else { x };
    x / (1.0 + ax)
}

#[no_mangle]
pub extern "C" fn masked_shift_mix_i32(x: i32, s: i32) -> i32 {
    let sh = s & 31;
    x.wrapping_shl(sh as u32) ^ x.wrapping_shr(sh as u32)
}

#[no_mangle]
pub extern "C" fn redundant_mask_blend_i32(a: i32, b: i32, mask: i32) -> i32 {
    ((a & mask) & mask) | ((b & !mask) & !mask)
}
