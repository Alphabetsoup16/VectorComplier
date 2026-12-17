// Expanded Apache-2.0 `#![no_std]` Rust -> WebAssembly typed kernel suite for VectorCompiler v1.1.0.
// Compiled cleanly with `rustc --target wasm32-unknown-unknown --crate-type=cdylib -O`
// and lifted via `vc_lower_wasm::lift_wasm_function`.

#![no_std]

use core::panic::PanicInfo;

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    loop {}
}

// --- 1. Bit-twiddling / Hacker's Delight / Branchless (i32_core: 18 kernels) ---

#[no_mangle]
pub extern "C" fn clear_lowest_set_bit(x: i32) -> i32 {
    x & x.wrapping_sub(1)
}

#[no_mangle]
pub extern "C" fn isolate_lowest_set_bit(x: i32) -> i32 {
    x & x.wrapping_neg()
}

#[no_mangle]
pub extern "C" fn set_lowest_zero_bit(x: i32) -> i32 {
    x | x.wrapping_add(1)
}

#[no_mangle]
pub extern "C" fn isolate_lowest_zero_bit(x: i32) -> i32 {
    (!x) & x.wrapping_add(1)
}

#[no_mangle]
pub extern "C" fn is_pow2_nonzero(x: i32) -> i32 {
    i32::from(x > 0 && (x & x.wrapping_sub(1)) == 0)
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
pub extern "C" fn signum_i32(x: i32) -> i32 {
    i32::from(x > 0).wrapping_sub(i32::from(x < 0))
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
pub extern "C" fn abs_diff_i32(a: i32, b: i32) -> i32 {
    if a >= b {
        a.wrapping_sub(b)
    } else {
        b.wrapping_sub(a)
    }
}

#[no_mangle]
pub extern "C" fn overflow_free_avg_i32(a: i32, b: i32) -> i32 {
    (a & b).wrapping_add((a ^ b) >> 1)
}

#[no_mangle]
pub extern "C" fn overflow_free_ceil_avg_i32(a: i32, b: i32) -> i32 {
    (a | b).wrapping_sub((a ^ b) >> 1)
}

#[no_mangle]
pub extern "C" fn byte_mask_low(x: i32, y: i32) -> i32 {
    (x & 16).wrapping_add(y & 8)
}

#[no_mangle]
pub extern "C" fn masked_blend_i32(a: i32, b: i32, mask: i32) -> i32 {
    a ^ ((a ^ b) & mask)
}

#[no_mangle]
pub extern "C" fn min_max_span_i32(a: i32, b: i32, c: i32) -> i32 {
    let lo = if a < b { a } else { b };
    let lo2 = if lo < c { lo } else { c };
    let hi = if a > b { a } else { b };
    let hi2 = if hi > c { hi } else { c };
    hi2.wrapping_sub(lo2)
}

#[no_mangle]
pub extern "C" fn unsigned_saturating_sub_i32(a: i32, b: i32) -> i32 {
    let ua = a as u32;
    let ub = b as u32;
    if ua > ub { (ua - ub) as i32 } else { 0 }
}

// --- 2. 64-bit Arithmetic & Bit Mixing (typed_i64: 15 kernels) ---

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
pub extern "C" fn clear_lsb_i64(x: i64) -> i64 {
    x & x.wrapping_sub(1)
}

#[no_mangle]
pub extern "C" fn isolate_lsb_i64(x: i64) -> i64 {
    x & x.wrapping_neg()
}

#[no_mangle]
pub extern "C" fn abs_i64(x: i64) -> i64 {
    if x < 0 { 0i64.wrapping_sub(x) } else { x }
}

#[no_mangle]
pub extern "C" fn min_i64(a: i64, b: i64) -> i64 {
    if a < b { a } else { b }
}

#[no_mangle]
pub extern "C" fn max_i64(a: i64, b: i64) -> i64 {
    if a > b { a } else { b }
}

#[no_mangle]
pub extern "C" fn avg_no_overflow_i64(a: i64, b: i64) -> i64 {
    (a & b).wrapping_add((a ^ b) >> 1)
}

#[no_mangle]
pub extern "C" fn clamp_nonneg_i64(x: i64) -> i64 {
    if x < 0 { 0 } else { x }
}

#[no_mangle]
pub extern "C" fn xor_shift_mix_i64(x: i64) -> i64 {
    let y = x ^ ((x as u64) >> 13) as i64;
    y ^ (y << 7)
}

#[no_mangle]
pub extern "C" fn select_positive_sum_i64(a: i64, b: i64) -> i64 {
    if a > 0 { a.wrapping_add(b) } else { b }
}

#[no_mangle]
pub extern "C" fn widen_sum_i32_to_i64(a: i32, b: i32) -> i64 {
    (a as i64).wrapping_add(b as i64)
}

#[no_mangle]
pub extern "C" fn widen_mul_i32_to_i64(a: i32, b: i32) -> i64 {
    (a as i64).wrapping_mul(b as i64)
}

#[no_mangle]
pub extern "C" fn high_low_xor_wrap(x: i64) -> i32 {
    ((x ^ 1).wrapping_add(x)) as i32
}

#[no_mangle]
pub extern "C" fn fold_i64_to_i32_sign(x: i64) -> i32 {
    i32::from(x > 0).wrapping_sub(i32::from(x < 0))
}

// --- 3. IEEE-754 DSP / Activation Kernels (typed_f32: 15 kernels) ---

#[no_mangle]
pub extern "C" fn f32_relu(x: f32) -> f32 {
    if x > 0.0 { x } else { 0.0 }
}

#[no_mangle]
pub extern "C" fn f32_abs_val(x: f32) -> f32 {
    if x < 0.0 { -x } else { x }
}

#[no_mangle]
pub extern "C" fn f32_neg_abs(x: f32) -> f32 {
    if x > 0.0 { -x } else { x }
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
pub extern "C" fn f32_clamp_sym(x: f32) -> f32 {
    if x < -1.0 {
        -1.0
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

#[no_mangle]
pub extern "C" fn f32_min_val(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

#[no_mangle]
pub extern "C" fn f32_max_val(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

#[no_mangle]
pub extern "C" fn f32_abs_diff(a: f32, b: f32) -> f32 {
    let d = a - b;
    if d < 0.0 { -d } else { d }
}

#[no_mangle]
pub extern "C" fn f32_norm_ratio(a: f32, b: f32) -> f32 {
    let ab = if b < 0.0 { -b } else { b };
    a / (1.0 + ab)
}

#[no_mangle]
pub extern "C" fn f32_sum_sq(a: f32, b: f32) -> f32 {
    a * a + b * b
}

#[no_mangle]
pub extern "C" fn f32_from_i32_bias(x: i32) -> f32 {
    (x as f32) + 1.0
}

#[no_mangle]
pub extern "C" fn f32_trunc_to_i32(x: f32) -> i32 {
    let cx = if x < -1000.0 {
        -1000.0
    } else if x > 1000.0 {
        1000.0
    } else {
        x
    };
    cx as i32
}

// --- 4. Bounded Loops (loop_i32: 6 kernels; clean single-exit guards) ---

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
pub extern "C" fn loop_tri_sum_i32(n: i32) -> i32 {
    let mut k = (n & 7).wrapping_add(1);
    let mut acc = 0i32;
    loop {
        acc = acc.wrapping_add(k);
        k = k.wrapping_sub(1);
        if k <= 0 {
            break;
        }
    }
    acc
}

#[no_mangle]
pub extern "C" fn loop_xor_stride_i32(x: i32, n: i32) -> i32 {
    let mut k = (n & 7).wrapping_add(1);
    let mut acc = x;
    loop {
        acc ^= k;
        k = k.wrapping_sub(1);
        if k <= 0 {
            break;
        }
    }
    acc
}

#[no_mangle]
pub extern "C" fn loop_shift_accum_i32(x: i32, n: i32) -> i32 {
    let mut k = (n & 3).wrapping_add(1);
    let mut acc = x;
    loop {
        acc = (acc << 1).wrapping_add(1);
        k = k.wrapping_sub(1);
        if k <= 0 {
            break;
        }
    }
    acc
}

#[no_mangle]
pub extern "C" fn loop_double_add_i32(mut a: i32, b: i32) -> i32 {
    let mut k = 4i32;
    loop {
        a = a.wrapping_add(b);
        k = k.wrapping_sub(1);
        if k <= 0 {
            break;
        }
    }
    a
}

#[no_mangle]
pub extern "C" fn loop_sub_decay_i32(mut a: i32, b: i32) -> i32 {
    let mut k = 4i32;
    loop {
        a = (a ^ b).wrapping_add(k);
        k = k.wrapping_sub(1);
        if k <= 0 {
            break;
        }
    }
    a
}

// --- 5. Linear Memory Kernels (memory_i32 / memory_f32: 11 kernels) ---

#[no_mangle]
pub extern "C" fn mem_swap_sum_2(ptr: i32, delta: i32) -> i32 {
    let base = (ptr & 16) as *mut i32;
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

#[no_mangle]
pub extern "C" fn mem_load_add_store(ptr: i32, x: i32) -> i32 {
    let base = (ptr & 16) as *mut i32;
    unsafe {
        let old = core::ptr::read_volatile(base);
        let next = old.wrapping_add(x);
        core::ptr::write_volatile(base, next);
        core::ptr::read_volatile(base).wrapping_add(1)
    }
}

#[no_mangle]
pub extern "C" fn mem_xor_acc_2(ptr: i32, x: i32) -> i32 {
    let base = (ptr & 16) as *const i32;
    unsafe {
        let a = core::ptr::read_volatile(base);
        let b = core::ptr::read_volatile(base.add(1));
        (a ^ b).wrapping_add(x)
    }
}

#[no_mangle]
pub extern "C" fn mem_prefix2_i32(ptr: i32, v: i32) -> i32 {
    let base = (ptr & 16) as *mut i32;
    unsafe {
        core::ptr::write_volatile(base, v);
        core::ptr::write_volatile(base.add(1), v.wrapping_add(4));
        core::ptr::read_volatile(base).wrapping_add(core::ptr::read_volatile(base.add(1)))
    }
}

#[no_mangle]
pub extern "C" fn mem_select_lane_i32(ptr: i32, sel: i32) -> i32 {
    let base = (ptr & 16) as *const i32;
    unsafe {
        let a = core::ptr::read_volatile(base);
        let b = core::ptr::read_volatile(base.add(1));
        if sel != 0 { a } else { b }
    }
}

#[no_mangle]
pub extern "C" fn mem_f32_load_add(ptr: i32, x: f32) -> f32 {
    let base = (ptr & 16) as *const f32;
    unsafe { core::ptr::read_volatile(base) + x }
}

#[no_mangle]
pub extern "C" fn mem_f32_bias_store(ptr: i32, x: f32) -> f32 {
    let base = (ptr & 16) as *mut f32;
    unsafe {
        let v = x + 1.0;
        core::ptr::write_volatile(base, v);
        core::ptr::read_volatile(base) * core::ptr::read_volatile(base.add(1))
    }
}

#[no_mangle]
pub extern "C" fn mem_f32_dot2(ptr: i32, w0: f32, w1: f32) -> f32 {
    let base = (ptr & 16) as *const f32;
    unsafe {
        let x0 = core::ptr::read_volatile(base);
        let x1 = core::ptr::read_volatile(base.add(1));
        x0 * w0 + x1 * w1
    }
}

#[no_mangle]
pub extern "C" fn mem_f32_abs_diff(ptr: i32, x: f32) -> f32 {
    let base = (ptr & 16) as *const f32;
    unsafe {
        let d = core::ptr::read_volatile(base) - x;
        if d < 0.0 { -d } else { d }
    }
}

#[no_mangle]
pub extern "C" fn mem_f32_scale_accum(ptr: i32, a: f32, b: f32) -> f32 {
    let base = (ptr & 16) as *mut f32;
    unsafe {
        core::ptr::write_volatile(base, a + b);
        core::ptr::read_volatile(base) + core::ptr::read_volatile(base.add(1))
    }
}
