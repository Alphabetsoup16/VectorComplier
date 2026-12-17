// Curated Apache-2.0 `#![no_std]` Rust -> WebAssembly typed kernel suite for VectorCompiler.
// Compiled cleanly with `rustc --target wasm32-unknown-unknown --crate-type=cdylib -O`
// and lifted via `vc_lower_wasm::lift_wasm_function`.

#![no_std]

use core::panic::PanicInfo;

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    loop {}
}

// --- 1. Bit-twiddling / SyGuS-BV / Hacker's Delight (i32) ---

#[no_mangle]
pub extern "C" fn clear_lowest_set_bit(x: i32) -> i32 {
    x & x.wrapping_sub(1)
}

#[no_mangle]
pub extern "C" fn isolate_lowest_set_bit(x: i32) -> i32 {
    x & x.wrapping_neg()
}

#[no_mangle]
pub extern "C" fn parity_xor_fold_4(x: i32) -> i32 {
    let v = (x ^ ((x as u32) >> 1) as i32) & 0x0f;
    (v ^ (v >> 2)) & 1
}

#[no_mangle]
pub extern "C" fn saturated_clamp_0_16(x: i32) -> i32 {
    if x < 0 {
        0
    } else if x > 16 {
        16
    } else {
        x
    }
}

#[no_mangle]
pub extern "C" fn wrapping_abs_i32(x: i32) -> i32 {
    if x < 0 {
        0i32.wrapping_sub(x)
    } else {
        x
    }
}

#[no_mangle]
pub extern "C" fn branchless_min_i32(a: i32, b: i32) -> i32 {
    if a < b { a } else { b }
}

#[no_mangle]
pub extern "C" fn branchless_max_i32(a: i32, b: i32) -> i32 {
    if a > b { a } else { b }
}

#[no_mangle]
pub extern "C" fn overflow_free_avg_i32(a: i32, b: i32) -> i32 {
    (a & b).wrapping_add((a ^ b) >> 1)
}

#[no_mangle]
pub extern "C" fn byte_mask_low(x: i32, y: i32) -> i32 {
    (x & 16).wrapping_add(y & 8)
}

// --- 2. 64-bit Arithmetic & Bit Mixing (i64) ---

#[no_mangle]
pub extern "C" fn mix_add_xor_i64(a: i64, b: i64) -> i64 {
    (a ^ b).wrapping_add(a.wrapping_mul(b))
}

#[no_mangle]
pub extern "C" fn wrapping_diff_sq_i64(a: i64, b: i64) -> i64 {
    let d = a.wrapping_sub(b);
    d.wrapping_mul(d)
}

#[no_mangle]
pub extern "C" fn min_i64(a: i64, b: i64) -> i64 {
    if a < b { a } else { b }
}

#[no_mangle]
pub extern "C" fn widen_sum_i32_to_i64(a: i32, b: i32) -> i64 {
    (a as i64).wrapping_add(b as i64)
}

#[no_mangle]
pub extern "C" fn high_low_xor_wrap(x: i64) -> i32 {
    ((x ^ 1).wrapping_add(x)) as i32
}

// --- 3. IEEE-754 DSP / Activation Kernels (f32) ---

#[no_mangle]
pub extern "C" fn f32_relu(x: f32) -> f32 {
    if x > 0.0 { x } else { 0.0 }
}

#[no_mangle]
pub extern "C" fn f32_abs_val(x: f32) -> f32 {
    if x < 0.0 { -x } else { x }
}

#[no_mangle]
pub extern "C" fn f32_clamp_unit(x: f32) -> f32 {
    if x < 0.0 {
        0.0
    } else if x > 1.0 {
        1.0
    } else {
        x
    }
}

#[no_mangle]
pub extern "C" fn f32_soft_clip_abs(x: f32) -> f32 {
    let ax = if x < 0.0 { -x } else { x };
    x / (1.0 + ax)
}

#[no_mangle]
pub extern "C" fn f32_diff_sq(a: f32, b: f32) -> f32 {
    let d = a - b;
    d * d
}

#[no_mangle]
pub extern "C" fn f32_blend_half_bias(a: f32, b: f32) -> f32 {
    (a + b) / (1.0 + (a * a) + (b * b))
}

// --- 4. Bounded Loops & Linear Memory Kernels (i32 loop / mem) ---

#[no_mangle]
pub extern "C" fn loop_count_sum_i32(x: i32, mut n: i32) -> i32 {
    let mut acc = 0i32;
    while n > 0 {
        acc = acc.wrapping_add(x);
        n = n.wrapping_sub(1);
    }
    acc
}

#[no_mangle]
pub extern "C" fn loop_tri_sum_i32(mut n: i32) -> i32 {
    let mut acc = 0i32;
    while n > 0 {
        acc = acc.wrapping_add(n);
        n = n.wrapping_sub(1);
    }
    acc
}

#[no_mangle]
pub extern "C" fn mem_swap_sum_2(ptr: i32, delta: i32) -> i32 {
    let base = (ptr & 16) as *mut i32;
    // SAFETY: helper benchmark compiled for wasm32 linear memory inspection only; not part of workspace Rust.
    unsafe {
        let a = core::ptr::read_volatile(base);
        let b = core::ptr::read_volatile(base.add(1));
        let sum = a.wrapping_add(b).wrapping_add(delta);
        core::ptr::write_volatile(base, sum);
        sum
    }
}

#[no_mangle]
pub extern "C" fn mem_dot2_i32(ptr: i32, w0: i32, w1: i32) -> i32 {
    let base = (ptr & 16) as *const i32;
    unsafe {
        let x0 = core::ptr::read_volatile(base);
        let x1 = core::ptr::read_volatile(base.add(1));
        x0.wrapping_mul(w0).wrapping_add(x1.wrapping_mul(w1))
    }
}
