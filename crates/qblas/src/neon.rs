use crate::Layout;
use num_complex::{Complex32, Complex64};
use std::arch::aarch64::*;

/// The caller must check NEON support and pass a complete state or tile for
/// this layout. `D` is one of 2, 4, 8, or 16.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn apply_f32<const D: usize>(
    data: &mut [Complex32],
    layout: &Layout<D>,
    columns: &[[Complex32; D]; D],
) {
    if layout.low_stride() >= 4 {
        // Four consecutive base indices share the same values of all target bits.
        let state = data.as_mut_ptr();
        // SAFETY: num-complex's repr(C) elements contain two adjacent floats.
        // The validated layout and aligned step keep every four-element load
        // and store within its target lane, with separate lanes disjoint.
        unsafe {
            for base in layout.bases(data.len()).step_by(4) {
                let input = layout
                    .offsets
                    .map(|offset| vld2q_f32(state.add(base + offset).cast()));
                for (output, offset) in layout.offsets.into_iter().enumerate() {
                    let mut re = vdupq_n_f32(0.);
                    let mut im = vdupq_n_f32(0.);
                    for (value, column) in input.into_iter().zip(columns) {
                        let weight = column[output];
                        re = vfmaq_n_f32(re, value.0, weight.re);
                        re = vfmsq_n_f32(re, value.1, weight.im);
                        im = vfmaq_n_f32(im, value.0, weight.im);
                        im = vfmaq_n_f32(im, value.1, weight.re);
                    }
                    vst2q_f32(state.add(base + offset).cast(), float32x4x2_t(re, im));
                }
            }
        }
        return;
    }

    if D == 2 {
        // SAFETY: a two-lane deinterleaving load reads precisely one column.
        let packed = columns.map(|column| unsafe { vld2_f32(column.as_ptr().cast()) });
        for base in layout.bases(data.len()) {
            let input = layout.offsets.map(|offset| data[base + offset]);
            let mut re = vdup_n_f32(0.);
            let mut im = vdup_n_f32(0.);
            for (value, weight) in input.into_iter().zip(packed) {
                re = vfma_n_f32(re, weight.0, value.re);
                re = vfms_n_f32(re, weight.1, value.im);
                im = vfma_n_f32(im, weight.0, value.im);
                im = vfma_n_f32(im, weight.1, value.re);
            }
            data[base + layout.offsets[0]] =
                Complex32::new(vget_lane_f32::<0>(re), vget_lane_f32::<0>(im));
            data[base + layout.offsets[1]] =
                Complex32::new(vget_lane_f32::<1>(re), vget_lane_f32::<1>(im));
        }
        return;
    }

    // Vectorize over output coordinates when the target occupies a low bit.
    let zero = vdupq_n_f32(0.);
    let mut packed = [[float32x4x2_t(zero, zero); D]; 4];
    for (block, weights) in packed[..D / 4].iter_mut().enumerate() {
        for (weight, column) in weights.iter_mut().zip(columns) {
            // SAFETY: each block reads exactly four complex values in the column.
            *weight = unsafe { vld2q_f32(column.as_ptr().add(block * 4).cast()) };
        }
    }
    let contiguous = layout.offsets.iter().copied().eq(0..D);
    for base in layout.bases(data.len()) {
        let inputs = layout.offsets.map(|offset| data[base + offset]);
        let mut output = [Complex32::ZERO; D];
        let destination = if contiguous {
            &mut data[base..base + D]
        } else {
            output.as_mut_slice()
        };
        for (block, weights) in packed[..D / 4].iter().enumerate() {
            let mut re = zero;
            let mut im = zero;
            for (value, weight) in inputs.into_iter().zip(weights) {
                re = vfmaq_n_f32(re, weight.0, value.re);
                re = vfmsq_n_f32(re, weight.1, value.im);
                im = vfmaq_n_f32(im, weight.0, value.im);
                im = vfmaq_n_f32(im, weight.1, value.re);
            }
            // SAFETY: the D-value destination has space for this four-value block.
            unsafe {
                vst2q_f32(
                    destination.as_mut_ptr().add(block * 4).cast(),
                    float32x4x2_t(re, im),
                );
            }
        }
        if !contiguous {
            for (offset, value) in layout.offsets.into_iter().zip(output) {
                data[base + offset] = value;
            }
        }
    }
}

/// The caller must check NEON support and pass a complete state or tile for
/// this layout. `D` is one of 2, 4, 8, or 16.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn apply_f64<const D: usize>(
    data: &mut [Complex64],
    layout: &Layout<D>,
    columns: &[[Complex64; D]; D],
) {
    if layout.low_stride() >= 2 {
        let state = data.as_mut_ptr();
        // SAFETY: num-complex's repr(C) elements contain two adjacent floats.
        // Each pair of consecutive bases in this loop has identical target
        // bits. The loads and stores stay within distinct target lanes.
        unsafe {
            for base in layout.bases(data.len()).step_by(2) {
                let input = layout
                    .offsets
                    .map(|offset| vld2q_f64(state.add(base + offset).cast()));
                for (output, offset) in layout.offsets.into_iter().enumerate() {
                    let mut re = vdupq_n_f64(0.);
                    let mut im = vdupq_n_f64(0.);
                    for (value, column) in input.into_iter().zip(columns) {
                        let weight = column[output];
                        re = vfmaq_n_f64(re, value.0, weight.re);
                        re = vfmsq_n_f64(re, value.1, weight.im);
                        im = vfmaq_n_f64(im, value.0, weight.im);
                        im = vfmaq_n_f64(im, value.1, weight.re);
                    }
                    vst2q_f64(state.add(base + offset).cast(), float64x2x2_t(re, im));
                }
            }
        }
        return;
    }

    let zero = vdupq_n_f64(0.);
    let mut packed = [[float64x2x2_t(zero, zero); D]; 8];
    for (block, weights) in packed[..D / 2].iter_mut().enumerate() {
        for (weight, column) in weights.iter_mut().zip(columns) {
            // SAFETY: each block reads exactly two complex values in the column.
            *weight = unsafe { vld2q_f64(column.as_ptr().add(block * 2).cast()) };
        }
    }
    let contiguous = layout.offsets.iter().copied().eq(0..D);
    for base in layout.bases(data.len()) {
        let inputs = layout.offsets.map(|offset| data[base + offset]);
        let mut output = [Complex64::ZERO; D];
        let destination = if contiguous {
            &mut data[base..base + D]
        } else {
            output.as_mut_slice()
        };
        for (block, weights) in packed[..D / 2].iter().enumerate() {
            let mut re = zero;
            let mut im = zero;
            for (value, weight) in inputs.into_iter().zip(weights) {
                re = vfmaq_n_f64(re, weight.0, value.re);
                re = vfmsq_n_f64(re, weight.1, value.im);
                im = vfmaq_n_f64(im, weight.0, value.im);
                im = vfmaq_n_f64(im, weight.1, value.re);
            }
            // SAFETY: the D-value destination has space for this two-value block.
            unsafe {
                vst2q_f64(
                    destination.as_mut_ptr().add(block * 2).cast(),
                    float64x2x2_t(re, im),
                );
            }
        }
        if !contiguous {
            for (offset, value) in layout.offsets.into_iter().zip(output) {
                data[base + offset] = value;
            }
        }
    }
}
