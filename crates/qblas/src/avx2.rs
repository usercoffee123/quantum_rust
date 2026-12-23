//! AVX2/FMA dense kernels for interleaved complex amplitudes.

use crate::Layout;
use num_complex::{Complex32, Complex64};
use std::arch::x86_64::*;

/// Apply a validated layout to an FP32 state or tile.
///
/// # Safety
/// The CPU must support AVX2 and FMA. The layout must describe disjoint
/// groups of 2, 4, 8, or 16 amplitudes that cover the entire slice.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn apply_f32<const D: usize>(
    data: &mut [Complex32],
    layout: &Layout<D>,
    columns: &[[Complex32; D]; D],
) {
    if D <= 4 && layout.low_stride() >= 4 {
        // SAFETY: The four adjacent bases are within one stride and share no target bits.
        unsafe { streams_f32(data, layout, columns) };
        return;
    }

    let rotated = columns.map(|column| column.map(|z| Complex32::new(-z.im, z.re)));
    apply_groups(data, layout, |group| {
        // SAFETY: The caller validated the CPU features and group width.
        unsafe { group_f32(group, columns, &rotated) }
    });
}

/// Apply a validated layout to an FP64 state or tile.
///
/// # Safety
/// The CPU must support AVX2 and FMA. The layout must describe disjoint
/// groups of 2, 4, 8, or 16 amplitudes that cover the entire slice.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn apply_f64<const D: usize>(
    data: &mut [Complex64],
    layout: &Layout<D>,
    columns: &[[Complex64; D]; D],
) {
    if D <= 4 && layout.low_stride() >= 2 {
        // SAFETY: The two adjacent bases are within one stride and share no target bits.
        unsafe { streams_f64(data, layout, columns) };
        return;
    }

    let rotated = columns.map(|column| column.map(|z| Complex64::new(-z.im, z.re)));
    apply_groups(data, layout, |group| {
        // SAFETY: The caller validated the CPU features and group width.
        unsafe { group_f64(group, columns, &rotated) }
    });
}

#[inline]
fn apply_groups<C: Copy, const D: usize>(
    data: &mut [C],
    layout: &Layout<D>,
    mut apply: impl FnMut(&mut [C; D]),
) {
    if layout.offsets == std::array::from_fn(|i| i) {
        for group in data.chunks_exact_mut(D) {
            apply(group.try_into().expect("complete amplitude group"));
        }
    } else {
        for base in layout.bases(data.len()) {
            let mut group = layout.offsets.map(|offset| data[base | offset]);
            apply(&mut group);
            for (offset, value) in layout.offsets.into_iter().zip(group) {
                data[base | offset] = value;
            }
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn group_f32<const D: usize>(
    group: &mut [Complex32; D],
    columns: &[[Complex32; D]; D],
    rotated: &[[Complex32; D]; D],
) {
    // num_complex::Complex is repr(C) with adjacent real and imaginary fields.
    if D == 2 {
        let mut output = _mm_setzero_ps();
        for (&input, (column, rotated)) in group.iter().zip(columns.iter().zip(rotated)) {
            // SAFETY: Each column holds exactly two complex values, or four f32 lanes.
            let (coefficient, phase) = unsafe {
                (
                    _mm_loadu_ps(column.as_ptr().cast()),
                    _mm_loadu_ps(rotated.as_ptr().cast()),
                )
            };
            output = _mm_fmadd_ps(coefficient, _mm_set1_ps(input.re), output);
            output = _mm_fmadd_ps(phase, _mm_set1_ps(input.im), output);
        }
        // SAFETY: All two inputs have been read and the group has four writable f32 lanes.
        unsafe { _mm_storeu_ps(group.as_mut_ptr().cast(), output) };
        return;
    }

    let mut output = [_mm256_setzero_ps(); 4];
    let output = &mut output[..D / 4];
    for (&input, (column, rotated)) in group.iter().zip(columns.iter().zip(rotated)) {
        let re = _mm256_set1_ps(input.re);
        let im = _mm256_set1_ps(input.im);
        for (block, sum) in output.iter_mut().enumerate() {
            // SAFETY: Each block loads four amplitudes from a column of D amplitudes.
            let (coefficient, phase) = unsafe {
                (
                    _mm256_loadu_ps(column.as_ptr().add(block * 4).cast()),
                    _mm256_loadu_ps(rotated.as_ptr().add(block * 4).cast()),
                )
            };
            *sum = _mm256_fmadd_ps(coefficient, re, *sum);
            *sum = _mm256_fmadd_ps(phase, im, *sum);
        }
    }
    for (block, &value) in output.iter().enumerate() {
        // SAFETY: All inputs have been read and the block is within the group.
        unsafe { _mm256_storeu_ps(group.as_mut_ptr().add(block * 4).cast(), value) };
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn group_f64<const D: usize>(
    group: &mut [Complex64; D],
    columns: &[[Complex64; D]; D],
    rotated: &[[Complex64; D]; D],
) {
    let mut output = [_mm256_setzero_pd(); 8];
    let output = &mut output[..D / 2];
    for (&input, (column, rotated)) in group.iter().zip(columns.iter().zip(rotated)) {
        let re = _mm256_set1_pd(input.re);
        let im = _mm256_set1_pd(input.im);
        for (block, sum) in output.iter_mut().enumerate() {
            // SAFETY: Each block loads two amplitudes from a column of D amplitudes.
            let (coefficient, phase) = unsafe {
                (
                    _mm256_loadu_pd(column.as_ptr().add(block * 2).cast()),
                    _mm256_loadu_pd(rotated.as_ptr().add(block * 2).cast()),
                )
            };
            *sum = _mm256_fmadd_pd(coefficient, re, *sum);
            *sum = _mm256_fmadd_pd(phase, im, *sum);
        }
    }
    for (block, &value) in output.iter().enumerate() {
        // SAFETY: All inputs have been read and the block is within the group.
        unsafe { _mm256_storeu_pd(group.as_mut_ptr().add(block * 2).cast(), value) };
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn streams_f32<const D: usize>(
    data: &mut [Complex32],
    layout: &Layout<D>,
    columns: &[[Complex32; D]; D],
) {
    let sign = _mm256_setr_ps(-0., 0., -0., 0., -0., 0., -0., 0.);
    let data_ptr = data.as_mut_ptr();
    for base in layout.bases(data.len()).step_by(4) {
        let mut output = [_mm256_setzero_ps(); D];
        for (&offset, column) in layout.offsets.iter().zip(columns) {
            // SAFETY: Each stream contains four adjacent amplitudes with the same target bits.
            let input = unsafe { _mm256_loadu_ps(data_ptr.add(base | offset).cast()) };
            let rotated = _mm256_xor_ps(_mm256_permute_ps::<0xb1>(input), sign);
            for (sum, coefficient) in output.iter_mut().zip(column) {
                *sum = _mm256_fmadd_ps(input, _mm256_set1_ps(coefficient.re), *sum);
                *sum = _mm256_fmadd_ps(rotated, _mm256_set1_ps(coefficient.im), *sum);
            }
        }
        for (&offset, value) in layout.offsets.iter().zip(output) {
            // SAFETY: All source streams have been loaded, and these streams are disjoint.
            unsafe { _mm256_storeu_ps(data_ptr.add(base | offset).cast(), value) };
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn streams_f64<const D: usize>(
    data: &mut [Complex64],
    layout: &Layout<D>,
    columns: &[[Complex64; D]; D],
) {
    let sign = _mm256_setr_pd(-0., 0., -0., 0.);
    let data_ptr = data.as_mut_ptr();
    for base in layout.bases(data.len()).step_by(2) {
        let mut output = [_mm256_setzero_pd(); D];
        for (&offset, column) in layout.offsets.iter().zip(columns) {
            // SAFETY: Each stream contains two adjacent amplitudes with the same target bits.
            let input = unsafe { _mm256_loadu_pd(data_ptr.add(base | offset).cast()) };
            let rotated = _mm256_xor_pd(_mm256_permute_pd::<0b0101>(input), sign);
            for (sum, coefficient) in output.iter_mut().zip(column) {
                *sum = _mm256_fmadd_pd(input, _mm256_set1_pd(coefficient.re), *sum);
                *sum = _mm256_fmadd_pd(rotated, _mm256_set1_pd(coefficient.im), *sum);
            }
        }
        for (&offset, value) in layout.offsets.iter().zip(output) {
            // SAFETY: All source streams have been loaded, and these streams are disjoint.
            unsafe { _mm256_storeu_pd(data_ptr.add(base | offset).cast(), value) };
        }
    }
}
