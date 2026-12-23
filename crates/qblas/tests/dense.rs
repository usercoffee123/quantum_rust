use qblas::{Complex32, Complex64, Kernel, KernelError, PreparedGate32, PreparedGate64};

fn entry(i: usize, j: usize) -> Complex64 {
    let angle = (i * 13 + j * 23) as f64 * 0.137;
    Complex64::new(angle.cos(), angle.sin()) * (1. / 17.)
}

fn source(length: usize) -> Vec<Complex64> {
    (0..length).map(|i| entry(i, 17)).collect()
}

fn reference<const D: usize>(
    input: &[Complex64],
    targets: &[usize],
    matrix: &[[Complex64; D]; D],
) -> Vec<Complex64> {
    let mask = targets.iter().fold(0, |mask, bit| mask | (1 << bit));
    (0..input.len())
        .map(|output| {
            let row = targets
                .iter()
                .rev()
                .fold(0, |row, bit| (row << 1) | ((output >> bit) & 1));
            let base = output & !mask;
            matrix[row]
                .iter()
                .enumerate()
                .map(|(column, &coefficient)| {
                    let index = targets
                        .iter()
                        .enumerate()
                        .fold(base, |index, (i, bit)| index | (((column >> i) & 1) << bit));
                    coefficient * input[index]
                })
                .sum()
        })
        .collect()
}

fn check<const D: usize>(targets: &[usize]) {
    let input = source(512);
    let matrix = std::array::from_fn::<_, D, _>(|i| std::array::from_fn(|j| entry(i, j)));
    let expected = reference(&input, targets, &matrix);
    let f64_gate = PreparedGate64::new(targets, &matrix).unwrap();
    let to_f32 = |z: Complex64| Complex32::new(z.re as f32, z.im as f32);
    let f32_gate = PreparedGate32::new(targets, &matrix.map(|row| row.map(to_f32))).unwrap();
    for kernel in [Kernel::scalar(), Kernel::detect()] {
        // Offset both state slices by one amplitude to exercise unaligned access.
        let mut f64_data = vec![Complex64::ONE];
        f64_data.extend_from_slice(&input);
        let mut f32_data = vec![Complex32::ONE];
        f32_data.extend(input.iter().copied().map(to_f32));
        f64_gate.apply(&mut f64_data[1..], kernel).unwrap();
        f32_gate.apply(&mut f32_data[1..], kernel).unwrap();
        assert_eq!((f64_data[0], f32_data[0]), (Complex64::ONE, Complex32::ONE));
        for (i, expected) in expected.iter().enumerate() {
            let wide = f64_data[i + 1];
            let narrow = f32_data[i + 1];
            assert!(
                (wide - expected).norm() < 2e-15,
                "{targets:?} at {i} on {kernel:?}"
            );
            assert!(
                (narrow - to_f32(*expected)).norm() < 2e-7,
                "{targets:?} at {i} on {kernel:?}"
            );
        }
    }
}

#[test]
fn scalar_and_runtime_simd_match_index_ordered_reference() {
    check::<2>(&[0]);
    check::<2>(&[7]);
    check::<4>(&[0, 1]);
    check::<4>(&[8, 0]);
    check::<4>(&[7, 4]);
    check::<8>(&[1, 0, 2]);
    check::<8>(&[5, 7, 3]);
    check::<16>(&[0, 1, 2, 3]);
    check::<16>(&[3, 0, 2, 6]);
    check::<16>(&[5, 8, 4, 6]);
}

#[test]
fn validation_preserves_the_caller_state() {
    let matrix = [[Complex64::ONE; 4]; 4];
    assert!(matches!(
        PreparedGate64::new(&[1, 1], &matrix),
        Err(KernelError::InvalidTargets)
    ));
    assert!(matches!(
        PreparedGate64::new(&[1], &matrix),
        Err(KernelError::InvalidTargets)
    ));
    assert!(matches!(
        PreparedGate64::new(&[0, usize::BITS as usize], &matrix),
        Err(KernelError::InvalidTargets)
    ));
    let mut invalid = matrix;
    invalid[3][0].re = f64::INFINITY;
    assert!(matches!(
        PreparedGate64::new(&[0, 1], &invalid),
        Err(KernelError::NonFiniteMatrix)
    ));
    let gate = PreparedGate64::new(&[0, 3], &matrix).unwrap();
    let mut too_short = [Complex64::ONE; 8];
    assert_eq!(
        gate.apply(&mut too_short, Kernel::detect()),
        Err(KernelError::InvalidStateLength)
    );
    assert_eq!(too_short, [Complex64::ONE; 8]);
}

#[cfg(feature = "parallel")]
#[test]
fn caller_pool_and_serial_traverse_identical_groups() {
    let mut serial = source(1 << 16);
    let mut parallel = serial.clone();
    let gate = PreparedGate64::new(
        &[10, 4],
        &std::array::from_fn::<_, 4, _>(|i| std::array::from_fn(|j| entry(i, j))),
    )
    .unwrap();
    let kernel = Kernel::detect();
    gate.apply(&mut serial, kernel).unwrap();
    rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap()
        .install(|| {
            gate.apply_with_parallelism(&mut parallel, kernel, true)
                .unwrap();
        });
    assert_eq!(serial, parallel);
}
