//! In-place quantum gate kernels for caller-owned interleaved complex states.
//!
//! A prepared matrix uses row-major order. The first target is its low bit.
//! SIMD selection occurs outside the amplitude loops. Parallel execution uses
//! the caller's current Rayon pool when the `parallel` feature is enabled.

#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod avx2;
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
mod neon;
pub mod structured;

pub use num_complex::{Complex32, Complex64};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelError {
    InvalidTargets,
    InvalidStateLength,
    NonFiniteMatrix,
    VectorLengthMismatch,
    InvalidControls,
}

impl fmt::Display for KernelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidTargets => {
                "matrix dimension must match one to four distinct valid targets"
            }
            Self::InvalidStateLength => {
                "state length must be a power of two that covers the targets"
            }
            Self::NonFiniteMatrix => "matrix entries must be finite",
            Self::VectorLengthMismatch => "vector lengths must match",
            Self::InvalidControls => "control values must be within disjoint valid control bits",
        })
    }
}

impl std::error::Error for KernelError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Implementation {
    Scalar,
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    Avx2Fma,
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    Neon,
}

/// A kernel selected for the current CPU. `scalar` provides a portable reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Kernel(Implementation);

impl Kernel {
    pub const fn scalar() -> Self {
        Self(Implementation::Scalar)
    }

    pub fn detect() -> Self {
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return Self(Implementation::Avx2Fma);
        }
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        if std::arch::is_aarch64_feature_detected!("neon") {
            return Self(Implementation::Neon);
        }
        Self::scalar()
    }

    pub fn vectorized(self) -> bool {
        self != Self::scalar()
    }

    pub const fn name(self) -> &'static str {
        match self.0 {
            Implementation::Scalar => "scalar",
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            Implementation::Avx2Fma => "avx2_fma",
            #[cfg(all(feature = "simd", target_arch = "aarch64"))]
            Implementation::Neon => "neon",
        }
    }
}

struct Layout<const D: usize> {
    offsets: [usize; D],
    sorted_bits: [usize; 4],
    width: usize,
    span: usize,
}

impl<const D: usize> Layout<D> {
    fn new(targets: &[usize]) -> Result<Self, KernelError> {
        if !(1..=4).contains(&targets.len()) || D != 1 << targets.len() {
            return Err(KernelError::InvalidTargets);
        }
        let width = targets.len();
        let mut sorted = [0; 4];
        sorted[..width].copy_from_slice(targets);
        sorted[..width].sort_unstable();
        let highest = sorted[width - 1];
        if highest >= usize::BITS as usize - 1 || sorted[..width].windows(2).any(|p| p[0] == p[1]) {
            return Err(KernelError::InvalidTargets);
        }
        let offsets = std::array::from_fn(|index| {
            targets
                .iter()
                .enumerate()
                .fold(0, |offset, (bit, &q)| offset | (((index >> bit) & 1) << q))
        });
        Ok(Self {
            offsets,
            sorted_bits: sorted.map(|bit| 1 << bit),
            width,
            span: 2 << highest,
        })
    }

    fn bases(&self, len: usize) -> impl Iterator<Item = usize> + '_ {
        (0..len / D).map(|mut index| {
            for &bit in &self.sorted_bits[..self.width] {
                let lower = bit - 1;
                index = (index & lower) | ((index & !lower) << 1);
            }
            index
        })
    }

    #[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
    fn low_stride(&self) -> usize {
        self.sorted_bits[0]
    }

    fn validate_state(&self, len: usize) -> Result<(), KernelError> {
        if len.is_power_of_two() && len >= self.span {
            Ok(())
        } else {
            Err(KernelError::InvalidStateLength)
        }
    }
}

macro_rules! prepared_gate {
    ($gate:ident, $complex:ty, $apply:ident) => {
        /// Reusable coefficients and target layout for a small dense gate.
        pub struct $gate<const D: usize> {
            layout: Layout<D>,
            columns: [[$complex; D]; D],
        }

        impl<const D: usize> $gate<D> {
            pub fn new(
                targets: &[usize],
                matrix: &[[$complex; D]; D],
            ) -> Result<Self, KernelError> {
                let layout = Layout::new(targets)?;
                if matrix
                    .iter()
                    .flatten()
                    .any(|z| !z.re.is_finite() || !z.im.is_finite())
                {
                    return Err(KernelError::NonFiniteMatrix);
                }
                let columns = std::array::from_fn(|c| std::array::from_fn(|r| matrix[r][c]));
                Ok(Self { layout, columns })
            }

            pub fn apply(&self, data: &mut [$complex], kernel: Kernel) -> Result<(), KernelError> {
                self.apply_with_parallelism(data, kernel, false)
            }

            /// Reuse the current Rayon pool for independent tiles when enabled.
            pub fn apply_with_parallelism(
                &self,
                data: &mut [$complex],
                kernel: Kernel,
                parallel: bool,
            ) -> Result<(), KernelError> {
                self.layout.validate_state(data.len())?;
                #[cfg(feature = "parallel")]
                if parallel {
                    let chunk = self.layout.span.max(8192);
                    if chunk < data.len() {
                        data.par_chunks_exact_mut(chunk)
                            .for_each(|tile| self.apply_tile(tile, kernel));
                        return Ok(());
                    }
                }
                #[cfg(not(feature = "parallel"))]
                let _ = parallel;
                self.apply_tile(data, kernel);
                Ok(())
            }

            fn apply_tile(&self, data: &mut [$complex], kernel: Kernel) {
                match kernel.0 {
                    Implementation::Scalar => {
                        for base in self.layout.bases(data.len()) {
                            let values = self.layout.offsets.map(|offset| data[base + offset]);
                            let mut output = self.columns[0].map(|z| z * values[0]);
                            for (column, &value) in self.columns[1..].iter().zip(&values[1..]) {
                                for (result, &z) in output.iter_mut().zip(column) {
                                    *result += z * value;
                                }
                            }
                            for (offset, result) in self.layout.offsets.into_iter().zip(output) {
                                data[base + offset] = result;
                            }
                        }
                    }
                    // SAFETY: Kernel::detect checked the CPU features. The prepared layout and
                    // power-of-two tile length give non-overlapping in-bounds amplitude groups.
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    Implementation::Avx2Fma => unsafe {
                        avx2::$apply(data, &self.layout, &self.columns)
                    },
                    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                    Implementation::Neon => unsafe {
                        neon::$apply(data, &self.layout, &self.columns)
                    },
                }
            }
        }
    };
}

prepared_gate!(PreparedGate32, Complex32, apply_f32);
prepared_gate!(PreparedGate64, Complex64, apply_f64);
