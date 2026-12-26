use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread;

type JobFn = dyn Fn(usize, usize) + Send + Sync;

struct PoolShared {
    epoch: u64,
    num_workers: usize,
    remaining: usize,
    job: Option<*const JobFn>,
}

// Job pointer is guaranteed alive until remaining reaches zero inside parallel_for.
unsafe impl Send for PoolShared {}

struct ThreadPool {
    shared: Arc<(Mutex<PoolShared>, Condvar, Condvar)>,
    num_workers: usize,
}

impl ThreadPool {
    fn new(num_workers: usize) -> Self {
        let workers = num_workers.max(1);
        let shared = Arc::new((
            Mutex::new(PoolShared {
                epoch: 0,
                num_workers: workers,
                remaining: 0,
                job: None,
            }),
            Condvar::new(),
            Condvar::new(),
        ));
        if workers > 1 {
            for worker_id in 1..workers {
                let s = Arc::clone(&shared);
                thread::Builder::new()
                    .name(format!("edama-moe-{worker_id}"))
                    .spawn(move || {
                        let (lock, cv_start, cv_done) = &*s;
                        let mut seen_epoch = 0u64;
                        loop {
                            let (job_ptr, total_workers) = {
                                let mut guard = lock.lock().unwrap();
                                while guard.epoch == seen_epoch {
                                    guard = cv_start.wait(guard).unwrap();
                                }
                                seen_epoch = guard.epoch;
                                (guard.job, guard.num_workers)
                            };
                            if let Some(ptr) = job_ptr {
                                unsafe {
                                    (*ptr)(worker_id, total_workers);
                                }
                            }
                            let mut guard = lock.lock().unwrap();
                            guard.remaining -= 1;
                            if guard.remaining == 0 {
                                cv_done.notify_one();
                            }
                        }
                    })
                    .expect("failed to spawn edama cpu moe worker");
            }
        }
        Self {
            shared,
            num_workers: workers,
        }
    }

    fn parallel_for<F>(&self, active_threads: usize, f: F)
    where
        F: Fn(usize, usize) + Send + Sync,
    {
        let use_threads = active_threads.clamp(1, self.num_workers);
        if use_threads == 1 {
            f(0, 1);
            return;
        }
        let trait_obj: &(dyn Fn(usize, usize) + Send + Sync + '_) = &f;
        // Transmute extends lifetime solely during this synchronous barrier before job is cleared.
        let erased: *const JobFn = unsafe { std::mem::transmute(trait_obj) };

        let (lock, cv_start, cv_done) = &*self.shared;
        {
            let mut guard = lock.lock().unwrap();
            guard.num_workers = self.num_workers;
            guard.remaining = self.num_workers - 1;
            guard.job = Some(erased);
            guard.epoch = guard.epoch.wrapping_add(1);
            cv_start.notify_all();
        }
        f(0, self.num_workers);
        let mut guard = lock.lock().unwrap();
        while guard.remaining > 0 {
            guard = cv_done.wait(guard).unwrap();
        }
        guard.job = None;
    }
}

fn global_pool() -> &'static ThreadPool {
    static POOL: OnceLock<ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let cores = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(32);
        ThreadPool::new(cores)
    })
}

fn fp16_table() -> &'static [f32; 65536] {
    static TABLE: OnceLock<Box<[f32; 65536]>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = Box::new([0.0f32; 65536]);
        for h in 0u32..65536u32 {
            let sign = (h & 0x8000) << 16;
            let mut exp = (h >> 10) & 0x1F;
            let mut mant = h & 0x03FF;
            let bits = if exp == 0 {
                if mant == 0 {
                    sign
                } else {
                    exp = 1;
                    while (mant & 0x0400) == 0 {
                        mant <<= 1;
                        exp -= 1;
                    }
                    mant &= 0x03FF;
                    sign | ((exp + (127 - 15)) << 23) | (mant << 13)
                }
            } else if exp == 31 {
                sign | 0x7F80_0000 | (mant << 13)
            } else {
                sign | ((exp + (127 - 15)) << 23) | (mant << 13)
            };
            t[h as usize] = f32::from_bits(bits);
        }
        t
    })
}

#[inline(always)]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline(always)]
fn apply_act(u: f32, is_relu2: bool) -> f32 {
    if is_relu2 {
        if u > 0.0 { u * u } else { 0.0 }
    } else {
        u / (1.0 + (-u).exp())
    }
}

fn quantize_a8_row(src: &[f32], dst: &mut [f32]) {
    let mut amax = 0.0f32;
    for &v in src {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    let sx = (amax / 127.0).max(1e-12);
    let inv_sx = 1.0 / sx;
    for (o, &v) in dst.iter_mut().zip(src.iter()) {
        let q = (v * inv_sx).round_ties_even().clamp(-127.0, 127.0);
        *o = q * sx;
    }
}

fn deinterleave4(v: &[f32], v0: &mut [f32], v1: &mut [f32], v2: &mut [f32], v3: &mut [f32]) {
    for i in 0..v0.len() {
        let base = i * 4;
        v0[i] = v[base];
        v1[i] = v[base + 1];
        v2[i] = v[base + 2];
        v3[i] = v[base + 3];
    }
}

fn deinterleave2(v: &[f32], v0: &mut [f32], v1: &mut [f32]) {
    for i in 0..v0.len() {
        let base = i * 2;
        v0[i] = v[base];
        v1[i] = v[base + 1];
    }
}

#[inline]
fn dot_q2_group64_row(
    q_row: &[u8],
    s_row: &[u16],
    n_groups: usize,
    v0: &[f32],
    v1: &[f32],
    v2: &[f32],
    v3: &[f32],
    lut: &[f32; 65536],
) -> f32 {
    let mut acc = 0.0f32;
    for g in 0..n_groups {
        let qb = g * 16;
        let mut gacc = 0.0f32;
        for b in 0..16 {
            let byte = q_row[qb + b];
            let c0 = ((byte & 0x03) as i32 - 1) as f32;
            let c1 = (((byte >> 2) & 0x03) as i32 - 1) as f32;
            let c2 = (((byte >> 4) & 0x03) as i32 - 1) as f32;
            let c3 = (((byte >> 6) & 0x03) as i32 - 1) as f32;
            gacc += c0 * v0[qb + b] + c1 * v1[qb + b] + c2 * v2[qb + b] + c3 * v3[qb + b];
        }
        acc += gacc * lut[s_row[g] as usize];
    }
    acc
}

#[inline]
fn dot_int4_group64_row(
    p_row: &[u8],
    s_row: &[u16],
    n_groups: usize,
    v0: &[f32],
    v1: &[f32],
) -> f32 {
    let mut acc = 0.0f32;
    for g in 0..n_groups {
        let qb = g * 32;
        let mut gacc = 0.0f32;
        for b in 0..32 {
            let byte = p_row[qb + b];
            let lo = ((byte & 0x0F) as i32 - 8) as f32;
            let hi = (((byte >> 4) & 0x0F) as i32 - 8) as f32;
            gacc += lo * v0[qb + b] + hi * v1[qb + b];
        }
        acc += gacc * bf16_to_f32(s_row[g]);
    }
    acc
}

#[derive(Clone, Copy)]
struct ActivePair {
    tok: usize,
    exp: usize,
    w: f32,
}

#[derive(Clone, Copy)]
struct SyncMutPtr(*mut f32);
unsafe impl Send for SyncMutPtr {}
unsafe impl Sync for SyncMutPtr {}

#[inline]
fn has_avx2_fma() -> bool {
    static DETECTED: OnceLock<bool> = OnceLock::new();
    *DETECTED.get_or_init(|| {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            false
        }
    })
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let sum4 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum4);
    let sum2 = _mm_add_ps(sum4, shuf);
    let shuf2 = _mm_movehl_ps(sum2, sum2);
    _mm_cvtss_f32(_mm_add_ss(sum2, shuf2))
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q2_group64_row_avx2(
    q_row: &[u8],
    s_row: &[u16],
    n_groups: usize,
    v0: &[f32],
    v1: &[f32],
    v2: &[f32],
    v3: &[f32],
    lut: &[f32; 65536],
) -> f32 {
    use std::arch::x86_64::*;
    let mask3 = _mm256_set1_epi32(0x03);
    let one = _mm256_set1_epi32(1);
    let mut acc = 0.0f32;
    let qp = q_row.as_ptr();
    let v0p = v0.as_ptr();
    let v1p = v1.as_ptr();
    let v2p = v2.as_ptr();
    let v3p = v3.as_ptr();
    for g in 0..n_groups {
        let qb = g * 16;
        let mut gacc = _mm256_setzero_ps();
        for step in 0..2 {
            let off = qb + step * 8;
            let raw = std::ptr::read_unaligned(qp.add(off) as *const i64);
            let u32_8 = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(raw));
            let c0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_and_si256(u32_8, mask3), one));
            let c1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_and_si256(_mm256_srli_epi32(u32_8, 2), mask3), one));
            let c2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_and_si256(_mm256_srli_epi32(u32_8, 4), mask3), one));
            let c3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_and_si256(_mm256_srli_epi32(u32_8, 6), mask3), one));
            gacc = _mm256_fmadd_ps(c0, _mm256_loadu_ps(v0p.add(off)), gacc);
            gacc = _mm256_fmadd_ps(c1, _mm256_loadu_ps(v1p.add(off)), gacc);
            gacc = _mm256_fmadd_ps(c2, _mm256_loadu_ps(v2p.add(off)), gacc);
            gacc = _mm256_fmadd_ps(c3, _mm256_loadu_ps(v3p.add(off)), gacc);
        }
        acc += hsum256_ps(gacc) * lut[s_row[g] as usize];
    }
    acc
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_int4_group64_row_avx2(
    p_row: &[u8],
    s_row: &[u16],
    n_groups: usize,
    v0: &[f32],
    v1: &[f32],
) -> f32 {
    use std::arch::x86_64::*;
    let mask15 = _mm256_set1_epi32(0x0F);
    let eight = _mm256_set1_epi32(8);
    let mut acc = 0.0f32;
    let pp = p_row.as_ptr();
    let v0p = v0.as_ptr();
    let v1p = v1.as_ptr();
    for g in 0..n_groups {
        let qb = g * 32;
        let mut gacc = _mm256_setzero_ps();
        for step in 0..4 {
            let off = qb + step * 8;
            let raw = std::ptr::read_unaligned(pp.add(off) as *const i64);
            let u32_8 = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(raw));
            let lo = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_and_si256(u32_8, mask15), eight));
            let hi = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_and_si256(_mm256_srli_epi32(u32_8, 4), mask15), eight));
            gacc = _mm256_fmadd_ps(lo, _mm256_loadu_ps(v0p.add(off)), gacc);
            gacc = _mm256_fmadd_ps(hi, _mm256_loadu_ps(v1p.add(off)), gacc);
        }
        acc += hsum256_ps(gacc) * bf16_to_f32(s_row[g]);
    }
    acc
}

#[no_mangle]
pub extern "C" fn edama_cpu_moe_backend_info() -> i32 {
    // bit 0 = multithreaded pool, bit 1 = AVX2+FMA, bit 2 = rust native cdylib
    let avx = if has_avx2_fma() { 2 } else { 0 };
    1 | avx | 4
}

#[no_mangle]
pub unsafe extern "C" fn edama_cpu_moe_ternary_f32(
    x: *const f32,
    top_k_idx: *const i32,
    top_k_w: *const f32,
    up_q2: *const u8,
    up_scales_fp16: *const u16,
    down_q2: *const u8,
    down_scales_fp16: *const u16,
    out: *mut f32,
    t_dim: i32,
    k_dim: i32,
    m_dim: i32,
    e_dim: i32,
    top_k: i32,
    is_relu2: i32,
    num_threads: i32,
) {
    let t_n = t_dim.max(0) as usize;
    let k_n = k_dim.max(0) as usize;
    let m_n = m_dim.max(0) as usize;
    let e_n = e_dim.max(0) as usize;
    let tk_n = top_k.max(0) as usize;
    let out_slice = std::slice::from_raw_parts_mut(out, t_n * k_n);
    out_slice.fill(0.0);
    if t_n == 0 || k_n == 0 || m_n == 0 || e_n == 0 || tk_n == 0 {
        return;
    }

    let x_s = std::slice::from_raw_parts(x, t_n * k_n);
    let idx_s = std::slice::from_raw_parts(top_k_idx, t_n * tk_n);
    let w_s = std::slice::from_raw_parts(top_k_w, t_n * tk_n);
    let g_k = k_n / 64;
    let g_m = m_n / 64;
    let nb_k = k_n / 4;
    let nb_m = m_n / 4;
    let up_q2_s = std::slice::from_raw_parts(up_q2, e_n * m_n * nb_k);
    let up_sc_s = std::slice::from_raw_parts(up_scales_fp16, e_n * m_n * g_k);
    let dn_q2_s = std::slice::from_raw_parts(down_q2, e_n * k_n * nb_m);
    let dn_sc_s = std::slice::from_raw_parts(down_scales_fp16, e_n * k_n * g_m);

    let mut pairs = Vec::with_capacity(t_n * tk_n);
    for t in 0..t_n {
        for slot in 0..tk_n {
            let e = idx_s[t * tk_n + slot];
            if e >= 0 && (e as usize) < e_n {
                pairs.push(ActivePair {
                    tok: t,
                    exp: e as usize,
                    w: w_s[t * tk_n + slot],
                });
            }
        }
    }
    if pairs.is_empty() {
        return;
    }
    pairs.sort_unstable_by_key(|p| p.exp);

    let s_n = pairs.len();
    let mut xv0 = vec![0.0f32; t_n * nb_k];
    let mut xv1 = vec![0.0f32; t_n * nb_k];
    let mut xv2 = vec![0.0f32; t_n * nb_k];
    let mut xv3 = vec![0.0f32; t_n * nb_k];
    for t in 0..t_n {
        deinterleave4(
            &x_s[t * k_n..(t + 1) * k_n],
            &mut xv0[t * nb_k..(t + 1) * nb_k],
            &mut xv1[t * nb_k..(t + 1) * nb_k],
            &mut xv2[t * nb_k..(t + 1) * nb_k],
            &mut xv3[t * nb_k..(t + 1) * nb_k],
        );
    }

    let lut = fp16_table();
    let pool = global_pool();
    let active_thr = if num_threads > 0 {
        num_threads as usize
    } else {
        (pool.num_workers / 2).clamp(1, 8)
    };
    let relu2_flag = is_relu2 != 0;
    let use_avx2 = has_avx2_fma();

    let mut hidden = vec![0.0f32; s_n * m_n];
    let hid_ptr = SyncMutPtr(hidden.as_mut_ptr());
    let up_total = s_n * m_n;
    pool.parallel_for(active_thr, |wid, total_w| {
        let chunk = (up_total + total_w - 1) / total_w;
        let start = wid * chunk;
        let end = (start + chunk).min(up_total);
        let p = hid_ptr;
        for idx in start..end {
            let s = idx / m_n;
            let row = idx % m_n;
            let ap = pairs[s];
            let r_off = (ap.exp * m_n + row) * nb_k;
            let s_off = (ap.exp * m_n + row) * g_k;
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            let u = if use_avx2 {
                dot_q2_group64_row_avx2(
                    &up_q2_s[r_off..r_off + nb_k],
                    &up_sc_s[s_off..s_off + g_k],
                    g_k,
                    &xv0[ap.tok * nb_k..(ap.tok + 1) * nb_k],
                    &xv1[ap.tok * nb_k..(ap.tok + 1) * nb_k],
                    &xv2[ap.tok * nb_k..(ap.tok + 1) * nb_k],
                    &xv3[ap.tok * nb_k..(ap.tok + 1) * nb_k],
                    lut,
                )
            } else {
                dot_q2_group64_row(
                    &up_q2_s[r_off..r_off + nb_k],
                    &up_sc_s[s_off..s_off + g_k],
                    g_k,
                    &xv0[ap.tok * nb_k..(ap.tok + 1) * nb_k],
                    &xv1[ap.tok * nb_k..(ap.tok + 1) * nb_k],
                    &xv2[ap.tok * nb_k..(ap.tok + 1) * nb_k],
                    &xv3[ap.tok * nb_k..(ap.tok + 1) * nb_k],
                    lut,
                )
            };
            #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
            let u = dot_q2_group64_row(
                &up_q2_s[r_off..r_off + nb_k],
                &up_sc_s[s_off..s_off + g_k],
                g_k,
                &xv0[ap.tok * nb_k..(ap.tok + 1) * nb_k],
                &xv1[ap.tok * nb_k..(ap.tok + 1) * nb_k],
                &xv2[ap.tok * nb_k..(ap.tok + 1) * nb_k],
                &xv3[ap.tok * nb_k..(ap.tok + 1) * nb_k],
                lut,
            );
            *p.0.add(idx) = apply_act(u, relu2_flag);
        }
    });

    let mut hv0 = vec![0.0f32; s_n * nb_m];
    let mut hv1 = vec![0.0f32; s_n * nb_m];
    let mut hv2 = vec![0.0f32; s_n * nb_m];
    let mut hv3 = vec![0.0f32; s_n * nb_m];
    for s in 0..s_n {
        deinterleave4(
            &hidden[s * m_n..(s + 1) * m_n],
            &mut hv0[s * nb_m..(s + 1) * nb_m],
            &mut hv1[s * nb_m..(s + 1) * nb_m],
            &mut hv2[s * nb_m..(s + 1) * nb_m],
            &mut hv3[s * nb_m..(s + 1) * nb_m],
        );
    }

    let mut y_buf = vec![0.0f32; s_n * k_n];
    let y_ptr = SyncMutPtr(y_buf.as_mut_ptr());
    let dn_total = s_n * k_n;
    pool.parallel_for(active_thr, |wid, total_w| {
        let chunk = (dn_total + total_w - 1) / total_w;
        let start = wid * chunk;
        let end = (start + chunk).min(dn_total);
        let p = y_ptr;
        for idx in start..end {
            let s = idx / k_n;
            let row = idx % k_n;
            let ap = pairs[s];
            let r_off = (ap.exp * k_n + row) * nb_m;
            let s_off = (ap.exp * k_n + row) * g_m;
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            let val = if use_avx2 {
                dot_q2_group64_row_avx2(
                    &dn_q2_s[r_off..r_off + nb_m],
                    &dn_sc_s[s_off..s_off + g_m],
                    g_m,
                    &hv0[s * nb_m..(s + 1) * nb_m],
                    &hv1[s * nb_m..(s + 1) * nb_m],
                    &hv2[s * nb_m..(s + 1) * nb_m],
                    &hv3[s * nb_m..(s + 1) * nb_m],
                    lut,
                )
            } else {
                dot_q2_group64_row(
                    &dn_q2_s[r_off..r_off + nb_m],
                    &dn_sc_s[s_off..s_off + g_m],
                    g_m,
                    &hv0[s * nb_m..(s + 1) * nb_m],
                    &hv1[s * nb_m..(s + 1) * nb_m],
                    &hv2[s * nb_m..(s + 1) * nb_m],
                    &hv3[s * nb_m..(s + 1) * nb_m],
                    lut,
                )
            };
            #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
            let val = dot_q2_group64_row(
                &dn_q2_s[r_off..r_off + nb_m],
                &dn_sc_s[s_off..s_off + g_m],
                g_m,
                &hv0[s * nb_m..(s + 1) * nb_m],
                &hv1[s * nb_m..(s + 1) * nb_m],
                &hv2[s * nb_m..(s + 1) * nb_m],
                &hv3[s * nb_m..(s + 1) * nb_m],
                lut,
            );
            *p.0.add(idx) = val;
        }
    });

    for (s, &ap) in pairs.iter().enumerate() {
        let src = &y_buf[s * k_n..(s + 1) * k_n];
        let dst = &mut out_slice[ap.tok * k_n..(ap.tok + 1) * k_n];
        for (d, &val) in dst.iter_mut().zip(src.iter()) {
            *d += val * ap.w;
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn edama_cpu_moe_int4_f32(
    x: *const f32,
    top_k_idx: *const i32,
    top_k_w: *const f32,
    up_packed: *const u8,
    up_scales_bf16: *const u16,
    down_packed: *const u8,
    down_scales_bf16: *const u16,
    out: *mut f32,
    t_dim: i32,
    k_dim: i32,
    m_dim: i32,
    e_dim: i32,
    top_k: i32,
    is_relu2: i32,
    is_w4a8: i32,
    num_threads: i32,
) {
    let t_n = t_dim.max(0) as usize;
    let k_n = k_dim.max(0) as usize;
    let m_n = m_dim.max(0) as usize;
    let e_n = e_dim.max(0) as usize;
    let tk_n = top_k.max(0) as usize;
    let out_slice = std::slice::from_raw_parts_mut(out, t_n * k_n);
    out_slice.fill(0.0);
    if t_n == 0 || k_n == 0 || m_n == 0 || e_n == 0 || tk_n == 0 {
        return;
    }

    let x_s = std::slice::from_raw_parts(x, t_n * k_n);
    let idx_s = std::slice::from_raw_parts(top_k_idx, t_n * tk_n);
    let w_s = std::slice::from_raw_parts(top_k_w, t_n * tk_n);
    let g_k = k_n / 64;
    let g_m = m_n / 64;
    let nb_k = k_n / 2;
    let nb_m = m_n / 2;
    let up_p_s = std::slice::from_raw_parts(up_packed, e_n * m_n * nb_k);
    let up_sc_s = std::slice::from_raw_parts(up_scales_bf16, e_n * m_n * g_k);
    let dn_p_s = std::slice::from_raw_parts(down_packed, e_n * k_n * nb_m);
    let dn_sc_s = std::slice::from_raw_parts(down_scales_bf16, e_n * k_n * g_m);

    let mut pairs = Vec::with_capacity(t_n * tk_n);
    for t in 0..t_n {
        for slot in 0..tk_n {
            let e = idx_s[t * tk_n + slot];
            if e >= 0 && (e as usize) < e_n {
                pairs.push(ActivePair {
                    tok: t,
                    exp: e as usize,
                    w: w_s[t * tk_n + slot],
                });
            }
        }
    }
    if pairs.is_empty() {
        return;
    }
    pairs.sort_unstable_by_key(|p| p.exp);

    let s_n = pairs.len();
    let w4a8_flag = is_w4a8 != 0;
    let mut tmp = if w4a8_flag { vec![0.0f32; k_n.max(m_n)] } else { Vec::new() };

    let mut xv0 = vec![0.0f32; t_n * nb_k];
    let mut xv1 = vec![0.0f32; t_n * nb_k];
    for t in 0..t_n {
        let src_row = &x_s[t * k_n..(t + 1) * k_n];
        let row_in: &[f32] = if w4a8_flag {
            quantize_a8_row(src_row, &mut tmp[..k_n]);
            &tmp[..k_n]
        } else {
            src_row
        };
        deinterleave2(row_in, &mut xv0[t * nb_k..(t + 1) * nb_k], &mut xv1[t * nb_k..(t + 1) * nb_k]);
    }

    let pool = global_pool();
    let active_thr = if num_threads > 0 {
        num_threads as usize
    } else {
        (pool.num_workers / 2).clamp(1, 8)
    };
    let relu2_flag = is_relu2 != 0;
    let use_avx2 = has_avx2_fma();

    let mut hidden = vec![0.0f32; s_n * m_n];
    let hid_ptr = SyncMutPtr(hidden.as_mut_ptr());
    let up_total = s_n * m_n;
    pool.parallel_for(active_thr, |wid, total_w| {
        let chunk = (up_total + total_w - 1) / total_w;
        let start = wid * chunk;
        let end = (start + chunk).min(up_total);
        let p = hid_ptr;
        for idx in start..end {
            let s = idx / m_n;
            let row = idx % m_n;
            let ap = pairs[s];
            let r_off = (ap.exp * m_n + row) * nb_k;
            let s_off = (ap.exp * m_n + row) * g_k;
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            let u = if use_avx2 {
                dot_int4_group64_row_avx2(
                    &up_p_s[r_off..r_off + nb_k],
                    &up_sc_s[s_off..s_off + g_k],
                    g_k,
                    &xv0[ap.tok * nb_k..(ap.tok + 1) * nb_k],
                    &xv1[ap.tok * nb_k..(ap.tok + 1) * nb_k],
                )
            } else {
                dot_int4_group64_row(
                    &up_p_s[r_off..r_off + nb_k],
                    &up_sc_s[s_off..s_off + g_k],
                    g_k,
                    &xv0[ap.tok * nb_k..(ap.tok + 1) * nb_k],
                    &xv1[ap.tok * nb_k..(ap.tok + 1) * nb_k],
                )
            };
            #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
            let u = dot_int4_group64_row(
                &up_p_s[r_off..r_off + nb_k],
                &up_sc_s[s_off..s_off + g_k],
                g_k,
                &xv0[ap.tok * nb_k..(ap.tok + 1) * nb_k],
                &xv1[ap.tok * nb_k..(ap.tok + 1) * nb_k],
            );
            *p.0.add(idx) = apply_act(u, relu2_flag);
        }
    });

    let mut hv0 = vec![0.0f32; s_n * nb_m];
    let mut hv1 = vec![0.0f32; s_n * nb_m];
    for s in 0..s_n {
        let src_row = &hidden[s * m_n..(s + 1) * m_n];
        let row_in: &[f32] = if w4a8_flag {
            quantize_a8_row(src_row, &mut tmp[..m_n]);
            &tmp[..m_n]
        } else {
            src_row
        };
        deinterleave2(row_in, &mut hv0[s * nb_m..(s + 1) * nb_m], &mut hv1[s * nb_m..(s + 1) * nb_m]);
    }

    let mut y_buf = vec![0.0f32; s_n * k_n];
    let y_ptr = SyncMutPtr(y_buf.as_mut_ptr());
    let dn_total = s_n * k_n;
    pool.parallel_for(active_thr, |wid, total_w| {
        let chunk = (dn_total + total_w - 1) / total_w;
        let start = wid * chunk;
        let end = (start + chunk).min(dn_total);
        let p = y_ptr;
        for idx in start..end {
            let s = idx / k_n;
            let row = idx % k_n;
            let ap = pairs[s];
            let r_off = (ap.exp * k_n + row) * nb_m;
            let s_off = (ap.exp * k_n + row) * g_m;
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            let val = if use_avx2 {
                dot_int4_group64_row_avx2(
                    &dn_p_s[r_off..r_off + nb_m],
                    &dn_sc_s[s_off..s_off + g_m],
                    g_m,
                    &hv0[s * nb_m..(s + 1) * nb_m],
                    &hv1[s * nb_m..(s + 1) * nb_m],
                )
            } else {
                dot_int4_group64_row(
                    &dn_p_s[r_off..r_off + nb_m],
                    &dn_sc_s[s_off..s_off + g_m],
                    g_m,
                    &hv0[s * nb_m..(s + 1) * nb_m],
                    &hv1[s * nb_m..(s + 1) * nb_m],
                )
            };
            #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
            let val = dot_int4_group64_row(
                &dn_p_s[r_off..r_off + nb_m],
                &dn_sc_s[s_off..s_off + g_m],
                g_m,
                &hv0[s * nb_m..(s + 1) * nb_m],
                &hv1[s * nb_m..(s + 1) * nb_m],
            );
            *p.0.add(idx) = val;
        }
    });

    for (s, &ap) in pairs.iter().enumerate() {
        let src = &y_buf[s * k_n..(s + 1) * k_n];
        let dst = &mut out_slice[ap.tok * k_n..(ap.tok + 1) * k_n];
        for (d, &val) in dst.iter_mut().zip(src.iter()) {
            *d += val * ap.w;
        }
    }
}
