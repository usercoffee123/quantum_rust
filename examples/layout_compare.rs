//! Experimental FP64 single-worker layout comparison. Does not replace the simulator.
#[cfg(not(target_arch = "aarch64"))]
fn main() {
    eprintln!("This experiment requires AArch64 NEON");
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use qiskit_rust::Complex64 as C;
    use serde::Deserialize;
    use std::arch::aarch64::*;
    use std::io::{self, BufRead};
    use std::time::Instant;

    type V = float64x2_t;
    type CV = (V, V);
    type Z = [f64; 2];

    #[derive(Deserialize)]
    struct HighPhase {
        bit: usize,
        phases: [Z; 2],
        cz: usize,
    }

    #[derive(Deserialize)]
    struct PhaseTerm {
        mask: usize,
        phases: [Z; 2],
        parity: bool,
    }

    #[derive(Deserialize)]
    #[serde(tag = "kind", rename_all = "snake_case")]
    enum Op {
        Matrix {
            target: usize,
            coefficients: [[Z; 2]; 2],
            real: bool,
        },
        Phase {
            target: usize,
            low: Z,
            high: Z,
        },
        PhaseBatch {
            low: Vec<Z>,
            high: Vec<HighPhase>,
        },
        ParityPhaseBatch {
            tile: usize,
            cross_wires: Vec<usize>,
            tables: Vec<Z>,
            high: Vec<PhaseTerm>,
        },
        Swap {
            target: usize,
            control: Option<usize>,
        },
        ControlledSign {
            target: usize,
            control: usize,
        },
        Dense {
            wires: Vec<usize>,
            coefficients: [[Z; 4]; 4],
        },
        LinearPair {
            wires: [usize; 2],
            order: [usize; 3],
        },
        Structured {
            wires: [usize; 2],
            rotations: [[f64; 2]; 2],
            phases: [Z; 4],
            #[serde(default)]
            exchange: usize,
        },
        Tiled {
            tile: usize,
            operations: Vec<Op>,
        },
    }

    #[derive(Deserialize)]
    struct Request {
        layout: String,
        qubits: usize,
        operations: Vec<Op>,
        probes: Vec<usize>,
    }

    trait State {
        fn zero(n: usize) -> Self;
        fn get(&self, k: usize) -> Z;
        fn put(&mut self, k: usize, value: Z);
        // Caller checks that both lanes are inside the current contiguous span.
        unsafe fn load2(&self, k: usize) -> CV;
        unsafe fn store2(&mut self, k: usize, value: CV);
    }

    struct Aos(Vec<C>);
    impl State for Aos {
        fn zero(n: usize) -> Self {
            Self(vec![C::new(0., 0.); n])
        }
        #[inline(always)]
        fn get(&self, k: usize) -> Z {
            [self.0[k].re, self.0[k].im]
        }
        #[inline(always)]
        fn put(&mut self, k: usize, [r, i]: Z) {
            self.0[k] = C::new(r, i);
        }
        #[inline(always)]
        unsafe fn load2(&self, k: usize) -> CV {
            // Complex64 has C layout with consecutive real and imaginary f64s.
            let q = unsafe { vld2q_f64(self.0.as_ptr().add(k).cast()) };
            (q.0, q.1)
        }
        #[inline(always)]
        unsafe fn store2(&mut self, k: usize, (r, i): CV) {
            unsafe { vst2q_f64(self.0.as_mut_ptr().add(k).cast(), float64x2x2_t(r, i)) };
        }
    }

    struct Soa {
        re: Vec<f64>,
        im: Vec<f64>,
    }
    impl State for Soa {
        fn zero(n: usize) -> Self {
            Self {
                re: vec![0.; n],
                im: vec![0.; n],
            }
        }
        #[inline(always)]
        fn get(&self, k: usize) -> Z {
            [self.re[k], self.im[k]]
        }
        #[inline(always)]
        fn put(&mut self, k: usize, [r, i]: Z) {
            self.re[k] = r;
            self.im[k] = i;
        }
        #[inline(always)]
        unsafe fn load2(&self, k: usize) -> CV {
            unsafe {
                (
                    vld1q_f64(self.re.as_ptr().add(k)),
                    vld1q_f64(self.im.as_ptr().add(k)),
                )
            }
        }
        #[inline(always)]
        unsafe fn store2(&mut self, k: usize, (r, i): CV) {
            unsafe {
                vst1q_f64(self.re.as_mut_ptr().add(k), r);
                vst1q_f64(self.im.as_mut_ptr().add(k), i);
            }
        }
    }

    #[inline(always)]
    fn add([a, b]: Z, [c, d]: Z) -> Z {
        [a + c, b + d]
    }
    #[inline(always)]
    fn mul([a, b]: Z, [c, d]: Z) -> Z {
        [a * c - b * d, a * d + b * c]
    }
    #[inline(always)]
    fn scale(a: f64, [r, i]: Z) -> Z {
        [a * r, a * i]
    }
    #[inline(always)]
    fn vadd((a, b): CV, (c, d): CV) -> CV {
        unsafe { (vaddq_f64(a, c), vaddq_f64(b, d)) }
    }
    #[inline(always)]
    fn vmul([a, b]: Z, (c, d): CV) -> CV {
        unsafe {
            (
                vsubq_f64(vmulq_n_f64(c, a), vmulq_n_f64(d, b)),
                vaddq_f64(vmulq_n_f64(d, a), vmulq_n_f64(c, b)),
            )
        }
    }
    #[inline(always)]
    fn vscale(a: f64, (r, i): CV) -> CV {
        unsafe { (vmulq_n_f64(r, a), vmulq_n_f64(i, a)) }
    }

    // Enumerate spans of active pairs, including when control lies below target.
    #[inline(always)]
    fn spans(
        size: usize,
        target: usize,
        control: Option<usize>,
        mut f: impl FnMut(usize, usize, usize),
    ) {
        let t = 1 << target;
        for base in (0..size).step_by(t * 2) {
            if let Some(c) = control.map(|q| 1 << q) {
                if c < t {
                    for offset in (c..t).step_by(2 * c) {
                        f(base + offset, base + t + offset, c);
                    }
                } else if base & c != 0 {
                    f(base, base + t, t);
                }
            } else {
                f(base, base + t, t);
            }
        }
    }

    #[inline(always)]
    fn paired<S: State, const SIMD: bool>(
        s: &mut S,
        a: usize,
        b: usize,
        n: usize,
        scalar: impl Fn(Z, Z) -> (Z, Z),
        vector: impl Fn(CV, CV) -> (CV, CV),
    ) {
        let mut k = 0;
        if SIMD {
            while k + 1 < n {
                unsafe {
                    let (lo, hi) = vector(s.load2(a + k), s.load2(b + k));
                    s.store2(a + k, lo);
                    s.store2(b + k, hi);
                }
                k += 2;
            }
        }
        for k in k..n {
            let (lo, hi) = scalar(s.get(a + k), s.get(b + k));
            s.put(a + k, lo);
            s.put(b + k, hi);
        }
    }

    #[inline(always)]
    fn phase<S: State, const SIMD: bool>(s: &mut S, a: usize, n: usize, z: Z) {
        if z == [1., 0.] {
            return;
        }
        let mut k = 0;
        if SIMD {
            while k + 1 < n {
                unsafe {
                    let value = s.load2(a + k);
                    s.store2(
                        a + k,
                        if z[1] == 0. {
                            vscale(z[0], value)
                        } else {
                            vmul(z, value)
                        },
                    );
                }
                k += 2;
            }
        }
        for k in k..n {
            let value = s.get(a + k);
            s.put(
                a + k,
                if z[1] == 0. {
                    scale(z[0], value)
                } else {
                    mul(z, value)
                },
            );
        }
    }

    #[inline(always)]
    fn quads<S: State, const SIMD: bool>(
        state: &mut S,
        base: usize,
        size: usize,
        wires: [usize; 2],
        scalar: impl Fn([Z; 4]) -> [Z; 4],
        vector: impl Fn([CV; 4]) -> [CV; 4],
    ) {
        let lo = 1 << wires[0];
        let hi = 1 << wires[1];
        for block in (0..size).step_by(2 * hi) {
            for stripe in (0..hi).step_by(2 * lo) {
                let start = base + block + stripe;
                let offsets = [start, start + lo, start + hi, start + hi + lo];
                let mut k = 0;
                if SIMD {
                    while k + 1 < lo {
                        unsafe {
                            let y = vector(offsets.map(|i| state.load2(i + k)));
                            for (i, v) in offsets.into_iter().zip(y) {
                                state.store2(i + k, v);
                            }
                        }
                        k += 2;
                    }
                }
                for k in k..lo {
                    let y = scalar(offsets.map(|i| state.get(i + k)));
                    for (i, v) in offsets.into_iter().zip(y) {
                        state.put(i + k, v);
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn real_mix(a: f64, [xr, xi]: Z, b: f64, [yr, yi]: Z) -> Z {
        [a.mul_add(xr, b * yr), a.mul_add(xi, b * yi)]
    }

    #[inline(always)]
    fn vreal_mix(a: f64, (xr, xi): CV, b: f64, (yr, yi): CV) -> CV {
        unsafe {
            (
                vfmaq_f64(vmulq_n_f64(yr, b), xr, vdupq_n_f64(a)),
                vfmaq_f64(vmulq_n_f64(yi, b), xi, vdupq_n_f64(a)),
            )
        }
    }

    #[inline(always)]
    fn structured<T: Copy>(
        [x, y, z, w]: [T; 4],
        [[c0, s0], [c1, s1]]: [[f64; 2]; 2],
        phases: [Z; 4],
        exchange: usize,
        mix: impl Fn(f64, T, f64, T) -> T,
        phase: impl Fn(Z, T) -> T,
    ) -> [T; 4] {
        let (u, v) = (mix(c0, x, -s0, y), mix(s0, x, c0, y));
        let (p, q) = (mix(c0, z, -s0, w), mix(s0, z, c0, w));
        let mut result = [
            phase(phases[0], mix(c1, u, -s1, p)),
            phase(phases[1], mix(c1, v, -s1, q)),
            phase(phases[2], mix(s1, u, c1, p)),
            phase(phases[3], mix(s1, v, c1, q)),
        ];
        if exchange != 0 {
            result.swap(3, exchange);
        }
        result
    }

    fn apply<S: State, const SIMD: bool>(s: &mut S, base: usize, size: usize, op: &Op) {
        match *op {
            Op::Matrix {
                target,
                coefficients: [[a, b], [c, d]],
                real,
            } => {
                spans(size, target, None, |l, h, n| {
                    if real {
                        paired::<S, SIMD>(
                            s,
                            base + l,
                            base + h,
                            n,
                            |x, y| {
                                (
                                    add(scale(a[0], x), scale(b[0], y)),
                                    add(scale(c[0], x), scale(d[0], y)),
                                )
                            },
                            |x, y| {
                                (
                                    vadd(vscale(a[0], x), vscale(b[0], y)),
                                    vadd(vscale(c[0], x), vscale(d[0], y)),
                                )
                            },
                        );
                    } else {
                        paired::<S, SIMD>(
                            s,
                            base + l,
                            base + h,
                            n,
                            |x, y| (add(mul(a, x), mul(b, y)), add(mul(c, x), mul(d, y))),
                            |x, y| (vadd(vmul(a, x), vmul(b, y)), vadd(vmul(c, x), vmul(d, y))),
                        );
                    }
                });
            }
            Op::Phase { target, low, high } => spans(size, target, None, |l, h, n| {
                phase::<S, SIMD>(s, base + l, n, low);
                phase::<S, SIMD>(s, base + h, n, high);
            }),
            Op::Swap { target, control } => spans(size, target, control, |l, h, n| {
                paired::<S, SIMD>(s, base + l, base + h, n, |x, y| (y, x), |x, y| (y, x));
            }),
            Op::Dense {
                ref wires,
                coefficients: m,
            } => {
                if wires.len() == 1 {
                    let [[a, b, ..], [c, d, ..], ..] = m;
                    spans(size, wires[0], None, |l, h, n| {
                        paired::<S, SIMD>(
                            s,
                            base + l,
                            base + h,
                            n,
                            |x, y| (add(mul(a, x), mul(b, y)), add(mul(c, x), mul(d, y))),
                            |x, y| (vadd(vmul(a, x), vmul(b, y)), vadd(vmul(c, x), vmul(d, y))),
                        );
                    });
                } else {
                    quads::<S, SIMD>(
                        s,
                        base,
                        size,
                        [wires[0], wires[1]],
                        |x| {
                            m.map(|r| {
                                add(
                                    add(add(mul(r[0], x[0]), mul(r[1], x[1])), mul(r[2], x[2])),
                                    mul(r[3], x[3]),
                                )
                            })
                        },
                        |x| {
                            m.map(|r| {
                                vadd(
                                    vadd(
                                        vadd(vmul(r[0], x[0]), vmul(r[1], x[1])),
                                        vmul(r[2], x[2]),
                                    ),
                                    vmul(r[3], x[3]),
                                )
                            })
                        },
                    );
                }
            }
            Op::Structured {
                wires,
                rotations,
                phases,
                exchange,
            } => {
                quads::<S, SIMD>(
                    s,
                    base,
                    size,
                    wires,
                    |x| structured(x, rotations, phases, exchange, real_mix, mul),
                    |x| structured(x, rotations, phases, exchange, vreal_mix, vmul),
                );
            }
            Op::LinearPair {
                wires,
                order: [a, b, c],
            } => {
                quads::<S, SIMD>(
                    s,
                    base,
                    size,
                    wires,
                    |x| [x[0], x[a], x[b], x[c]],
                    |x| [x[0], x[a], x[b], x[c]],
                );
            }
            Op::Tiled {
                tile,
                ref operations,
            } => {
                let tile = if size < (1 << 17) { size } else { tile };
                for offset in (0..size).step_by(tile) {
                    for child in operations {
                        apply::<S, SIMD>(s, base + offset, tile, child);
                    }
                }
            }
            Op::ControlledSign { target, control } => {
                spans(size, target, Some(control), |_, h, n| {
                    phase::<S, SIMD>(s, base + h, n, [-1., 0.]);
                })
            }
            Op::ParityPhaseBatch {
                tile,
                ref cross_wires,
                ref tables,
                ref high,
            } => {
                for offset in (0..size).step_by(tile) {
                    let pattern = cross_wires
                        .iter()
                        .enumerate()
                        .fold(0, |pattern, (bit, wire)| {
                            pattern | (((offset >> wire) & 1) << bit)
                        });
                    let factor = high.iter().fold([1., 0.], |factor, term| {
                        let active = offset & term.mask;
                        let selected = if term.parity {
                            active.count_ones() & 1 == 1
                        } else {
                            active == term.mask
                        };
                        mul(factor, term.phases[usize::from(selected)])
                    });
                    for (i, &local) in tables[pattern * tile..][..tile].iter().enumerate() {
                        let k = base + offset + i;
                        s.put(k, mul(mul(factor, local), s.get(k)));
                    }
                }
            }
            Op::PhaseBatch { ref low, ref high } => {
                let mask = low.len() - 1;
                for offset in (0..size).step_by(low.len()) {
                    let mut factor = [1., 0.];
                    let mut cross = 0;
                    for wire in high {
                        let set = offset & wire.bit != 0;
                        factor = mul(factor, wire.phases[usize::from(set)]);
                        if set {
                            if (offset & wire.cz).count_ones() & 1 != 0 {
                                factor = scale(-1., factor);
                            }
                            cross ^= wire.cz & mask;
                        }
                    }
                    for (i, &z) in low.iter().enumerate() {
                        let k = base + offset + i;
                        let value = mul(mul(factor, z), s.get(k));
                        s.put(
                            k,
                            if (i & cross).count_ones() & 1 != 0 {
                                scale(-1., value)
                            } else {
                                value
                            },
                        );
                    }
                }
            }
        }
    }

    fn validate(op: &Op, qubits: usize) {
        let check_target = |target, control: Option<usize>| {
            assert!(target < qubits && control.is_none_or(|c| c < qubits && c != target));
        };
        match *op {
            Op::Matrix { target, .. } | Op::Phase { target, .. } => check_target(target, None),
            Op::Swap { target, control } => check_target(target, control),
            Op::ControlledSign { target, control } => check_target(target, Some(control)),
            Op::Dense { ref wires, .. } => {
                assert!((1..=2).contains(&wires.len()) && wires.iter().all(|&w| w < qubits));
                assert!(wires.len() == 1 || wires[0] < wires[1]);
            }
            Op::Structured {
                wires: [lo, hi],
                exchange,
                ..
            } => {
                assert!(lo < hi && hi < qubits && exchange <= 2);
            }
            Op::LinearPair {
                wires: [lo, hi],
                order,
            } => {
                assert!(lo < hi && hi < qubits);
                assert!(matches!(order, [2, 1, 3] | [2, 3, 1] | [3, 1, 2]));
            }
            Op::ParityPhaseBatch {
                tile,
                ref cross_wires,
                ref tables,
                ref high,
            } => {
                let size = 1 << qubits;
                assert!(tile.is_power_of_two() && tile <= size);
                assert!(cross_wires.len() <= 4 && tables.len() == tile << cross_wires.len());
                assert!(
                    cross_wires
                        .iter()
                        .all(|&wire| (tile.ilog2() as usize..qubits).contains(&wire))
                );
                assert!(
                    high.iter().all(
                        |term| (tile..size).contains(&term.mask) && term.mask & (tile - 1) == 0
                    )
                );
            }
            Op::PhaseBatch { ref low, ref high } => {
                let size = 1 << qubits;
                assert!(low.len().is_power_of_two() && low.len() <= size);
                assert!(high.iter().all(|w| w.bit.is_power_of_two()
                    && (low.len()..size).contains(&w.bit)
                    && w.cz < w.bit));
            }
            Op::Tiled {
                tile,
                ref operations,
            } => {
                assert!(tile.is_power_of_two() && tile <= (1 << qubits));
                for child in operations {
                    validate(child, tile.ilog2() as usize);
                }
            }
        }
    }

    fn run<S: State, const SIMD: bool>(r: Request) -> serde_json::Value {
        assert!((1..=28).contains(&r.qubits));
        let size = 1 << r.qubits;
        assert!(r.probes.iter().all(|&i| i < size));
        for op in &r.operations {
            validate(op, r.qubits);
        }
        let start = Instant::now();
        let mut s = S::zero(size);
        s.put(0, [1., 0.]);
        let init = start.elapsed().as_secs_f64();
        let execution = Instant::now();
        for op in &r.operations {
            apply::<S, SIMD>(&mut s, 0, size, op);
        }
        let gate_seconds = execution.elapsed().as_secs_f64();
        let probes: Vec<_> = r.probes.iter().map(|&i| s.get(i)).collect();
        serde_json::json!({"init_seconds":init,"gate_seconds":gate_seconds,"probes":probes})
    }

    pub fn main() {
        for line in io::stdin().lock().lines() {
            let input: Request = serde_json::from_str(&line.unwrap()).unwrap();
            let result = match input.layout.as_str() {
                "aos" => run::<Aos, false>(input),
                "aos-neon" => run::<Aos, true>(input),
                "soa-neon" => run::<Soa, true>(input),
                other => panic!("unknown layout {other}"),
            };
            println!("{result}");
        }
    }
}

#[cfg(target_arch = "aarch64")]
fn main() {
    arm::main();
}
