use crate::fusion::{MIN_TILED_AMPLITUDES, Operation, TILE_AMPLITUDES, collect, compose};
use crate::{
    Amplitude, CompilationStats, CompiledCircuit, Complex32, Complex64, Gate, Precision,
    TypedStateVector,
};
use qblas::{Kernel, PreparedGate32, PreparedGate64};
use rayon::prelude::*;
use std::any::Any;

pub(crate) struct Plan {
    steps: PlanSteps,
    wide_blocks: usize,
}

enum PlanSteps {
    F32(Vec<Step<Complex32>>),
    F64(Vec<Step<Complex64>>),
    Native,
}

impl Plan {
    pub(crate) fn new(circuit: &CompiledCircuit, precision: Precision, vectorized: bool) -> Self {
        let mut wide_blocks = 0;
        let steps = match precision {
            Precision::F32 => {
                PlanSteps::F32(plan(circuit, precision, vectorized, &mut wide_blocks))
            }
            Precision::F64 => {
                PlanSteps::F64(plan(circuit, precision, vectorized, &mut wide_blocks))
            }
            Precision::F16 => PlanSteps::Native,
        };
        Self { steps, wide_blocks }
    }

    pub(crate) fn apply<A: Amplitude>(
        &self,
        state: &mut TypedStateVector<A>,
        kernel: Kernel,
        parallel: bool,
    ) -> bool {
        // Downcast the owned buffer once. A custom Amplitude may use the same
        // precision tag with a different layout and must fall back to native.
        let data = &mut state.data as &mut dyn Any;
        match &self.steps {
            PlanSteps::F32(steps) => data.downcast_mut::<Vec<Complex32>>().is_some_and(|data| {
                apply_steps(steps, data, kernel, parallel);
                true
            }),
            PlanSteps::F64(steps) => data.downcast_mut::<Vec<Complex64>>().is_some_and(|data| {
                apply_steps(steps, data, kernel, parallel);
                true
            }),
            PlanSteps::Native => false,
        }
    }

    pub(crate) fn wide_blocks(&self) -> usize {
        self.wide_blocks
    }
}

trait PreparedAmplitude: Amplitude {
    type Prepared<const D: usize>: Send + Sync;

    fn prepare<const D: usize>(
        wires: &[usize],
        matrix: &[[Complex64; D]; D],
    ) -> Option<Self::Prepared<D>>;

    fn apply_prepared<const D: usize>(
        prepared: &Self::Prepared<D>,
        data: &mut [Self],
        kernel: Kernel,
        parallel: bool,
    );
}

impl PreparedAmplitude for Complex32 {
    type Prepared<const D: usize> = PreparedGate32<D>;

    fn prepare<const D: usize>(
        wires: &[usize],
        matrix: &[[Complex64; D]; D],
    ) -> Option<Self::Prepared<D>> {
        let converted = matrix.map(|row| row.map(Self::coefficient));
        PreparedGate32::new(wires, &converted).ok()
    }

    fn apply_prepared<const D: usize>(
        prepared: &Self::Prepared<D>,
        data: &mut [Self],
        kernel: Kernel,
        parallel: bool,
    ) {
        prepared
            .apply_with_parallelism(data, kernel, parallel)
            .expect("compiled gate fits the validated state or its tile");
    }
}

impl PreparedAmplitude for Complex64 {
    type Prepared<const D: usize> = PreparedGate64<D>;

    fn prepare<const D: usize>(
        wires: &[usize],
        matrix: &[[Complex64; D]; D],
    ) -> Option<Self::Prepared<D>> {
        PreparedGate64::new(wires, matrix).ok()
    }

    fn apply_prepared<const D: usize>(
        prepared: &Self::Prepared<D>,
        data: &mut [Self],
        kernel: Kernel,
        parallel: bool,
    ) {
        prepared
            .apply_with_parallelism(data, kernel, parallel)
            .expect("compiled gate fits the validated state or its tile");
    }
}

enum Step<A: PreparedAmplitude> {
    Native(Operation),
    Tiled(Vec<Self>),
    Dense2(Box<A::Prepared<2>>),
    Dense4(Box<A::Prepared<4>>),
    Dense8(Box<A::Prepared<8>>),
    Dense16(Box<A::Prepared<16>>),
}

impl<A: PreparedAmplitude> Step<A> {
    fn from_native(operation: Operation) -> Self {
        let prepared = match &operation {
            Operation::Gate(Gate::U { target, matrix }) => Self::dense2(&[*target], matrix),
            Operation::Gate(Gate::U2 { targets, matrix }) => Self::dense4(targets, matrix),
            Operation::Fused {
                wires,
                matrix,
                structured: None,
                ..
            } => match wires.as_slice() {
                [wire] => Self::dense2(
                    &[*wire],
                    &[[matrix[0][0], matrix[0][1]], [matrix[1][0], matrix[1][1]]],
                ),
                [_, _] => Self::dense4(wires, matrix),
                _ => unreachable!("native dense fusion width is at most two wires"),
            },
            _ => None,
        };
        if let Some(prepared) = prepared {
            prepared
        } else if let Operation::Tiled(ops) = operation {
            Self::Tiled(ops.into_iter().map(Self::from_native).collect())
        } else {
            Self::Native(operation)
        }
    }

    fn dense2(wires: &[usize], matrix: &[[Complex64; 2]; 2]) -> Option<Self> {
        A::prepare(wires, matrix).map(|gate| Self::Dense2(Box::new(gate)))
    }

    fn dense4(wires: &[usize], matrix: &[[Complex64; 4]; 4]) -> Option<Self> {
        A::prepare(wires, matrix).map(|gate| Self::Dense4(Box::new(gate)))
    }

    fn apply(&self, data: &mut [A], kernel: Kernel, parallel: bool) {
        match self {
            Self::Native(operation) => operation.apply(data, parallel),
            Self::Dense2(gate) => A::apply_prepared::<2>(gate, data, kernel, parallel),
            Self::Dense4(gate) => A::apply_prepared::<4>(gate, data, kernel, parallel),
            Self::Dense8(gate) => A::apply_prepared::<8>(gate, data, kernel, parallel),
            Self::Dense16(gate) => A::apply_prepared::<16>(gate, data, kernel, parallel),
            Self::Tiled(steps) if data.len() < MIN_TILED_AMPLITUDES => {
                apply_steps(steps, data, kernel, parallel);
            }
            Self::Tiled(steps) => {
                let apply_tile = |tile: &mut [A]| apply_steps(steps, tile, kernel, false);
                if parallel {
                    data.par_chunks_mut(TILE_AMPLITUDES).for_each(apply_tile);
                } else {
                    data.chunks_mut(TILE_AMPLITUDES).for_each(apply_tile);
                }
            }
        }
    }
}

fn apply_steps<A: PreparedAmplitude>(
    steps: &[Step<A>],
    data: &mut [A],
    kernel: Kernel,
    parallel: bool,
) {
    for step in steps {
        step.apply(data, kernel, parallel);
    }
}

fn plan<A: PreparedAmplitude>(
    circuit: &CompiledCircuit,
    precision: Precision,
    vectorized: bool,
    wide_blocks: &mut usize,
) -> Vec<Step<A>> {
    let gates = circuit.gates();
    if !circuit.fusion {
        return gates
            .iter()
            .cloned()
            .map(Operation::Gate)
            .map(Step::from_native)
            .collect();
    }

    let mut steps = Vec::new();
    let mut first_unplanned = 0;
    for window in crate::qblas_cost::windows(gates, circuit.n, precision, vectorized) {
        let input = &gates[window.start..window.end];
        let prepared = match window.wires.len() {
            3 => A::prepare(&window.wires, &compose::<8>(input, &window.wires))
                .map(|gate| Step::Dense8(Box::new(gate))),
            4 => A::prepare(&window.wires, &compose::<16>(input, &window.wires))
                .map(|gate| Step::Dense16(Box::new(gate))),
            _ => unreachable!("wide fusion supports three or four wires"),
        };
        if let Some(prepared) = prepared {
            steps.extend(
                collect(
                    &gates[first_unplanned..window.start],
                    circuit.n,
                    &mut CompilationStats::default(),
                )
                .into_iter()
                .map(Step::from_native),
            );
            steps.push(prepared);
            *wide_blocks += 1;
            first_unplanned = window.end;
        }
    }
    steps.extend(
        collect(
            &gates[first_unplanned..],
            circuit.n,
            &mut CompilationStats::default(),
        )
        .into_iter()
        .map(Step::from_native),
    );
    steps
}
