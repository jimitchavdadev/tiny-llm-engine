#[inline]
pub fn rmsnorm(out: &mut [f32], x: &[f32], weight: &[f32]) {
    debug_assert_eq!(out.len(), x.len());
    debug_assert_eq!(x.len(), weight.len());
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    ss /= x.len() as f32;
    ss += 1e-5f32;
    let inv_rms = 1.0f32 / ss.sqrt();
    for i in 0..x.len() {
        out[i] = weight[i] * (inv_rms * x[i]);
    }
}

#[inline]
pub fn softmax(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let mut max_val = x[0];
    for &v in &x[1..] {
        if v > max_val {
            max_val = v;
        }
    }
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max_val).exp();
        sum += *v;
    }
    let inv_sum = 1.0f32 / sum;
    for v in x.iter_mut() {
        *v *= inv_sum;
    }
}

/// Computes out[i] = dot(w[i * n .. (i + 1) * n], x[0..n]) for i in 0..d.
/// Uses 4-way unrolling in the inner loop to enable better ILP / auto-vectorization.
#[inline]
pub fn matmul(out: &mut [f32], x: &[f32], w: &[f32]) {
    let n = x.len();
    let d = out.len();
    debug_assert_eq!(w.len(), d * n);

    for (i, out_slot) in out.iter_mut().enumerate() {
        let row = &w[i * n..(i + 1) * n];
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;

        let chunks = n / 4;
        let rem_start = chunks * 4;
        for c in 0..chunks {
            let j = c * 4;
            acc0 += row[j] * x[j];
            acc1 += row[j + 1] * x[j + 1];
            acc2 += row[j + 2] * x[j + 2];
            acc3 += row[j + 3] * x[j + 3];
        }
        let mut sum = (acc0 + acc1) + (acc2 + acc3);
        for j in rem_start..n {
            sum += row[j] * x[j];
        }
        *out_slot = sum;
    }
}

#[inline]
pub fn apply_rope(vec: &mut [f32], pos: usize, head_size: usize, theta_base: f32) {
    let mut i = 0;
    while i < vec.len() {
        let head_dim = (i % head_size) as f32;
        let freq = 1.0f32 / theta_base.powf(head_dim / head_size as f32);
        let val = pos as f32 * freq;
        let fcr = val.cos();
        let fci = val.sin();
        let v0 = vec[i];
        let v1 = vec[i + 1];
        vec[i] = v0 * fcr - v1 * fci;
        vec[i + 1] = v0 * fci + v1 * fcr;
        i += 2;
    }
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x * (1.0f32 / (1.0f32 + (-x).exp()))
}
