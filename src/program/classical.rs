use crate::{SimError, error};
use serde::Deserialize;
use std::fmt::Write;

/// Keep the common one-word register inline and allocate upper words only as needed.
#[derive(Clone, Debug, Default, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct ClassicalWord {
    pub low: u64,
    pub high: Vec<u64>,
}

impl ClassicalWord {
    pub fn get(&self, index: usize) -> bool {
        let chunk = index / 64;
        let bits = if chunk == 0 {
            self.low
        } else {
            self.high.get(chunk - 1).copied().unwrap_or(0)
        };
        bits >> (index % 64) & 1 != 0
    }

    pub fn write(&mut self, index: usize, value: bool) {
        let chunk = index / 64;
        let shift = index % 64;
        if chunk == 0 {
            set_bit(&mut self.low, shift, value);
            return;
        }
        if chunk > self.high.len() {
            if !value {
                return;
            }
            self.high.resize(chunk, 0);
        }
        set_bit(&mut self.high[chunk - 1], shift, value);
        while self.high.last() == Some(&0) {
            self.high.pop();
        }
    }

    pub fn upper_chunks(width: usize) -> usize {
        width.div_ceil(64).saturating_sub(1)
    }

    /// Exclude scratch bits from user-visible counts and conditional save keys.
    pub fn visible(&self, width: usize) -> Self {
        let chunks = Self::upper_chunks(width);
        let mut word = Self {
            low: self.low,
            high: self.high[..chunks.min(self.high.len())].to_vec(),
        };
        if width < 64 {
            word.low &= (1u64 << width) - 1;
        } else if width % 64 != 0 && word.high.len() == chunks {
            word.high[chunks - 1] &= (1u64 << (width % 64)) - 1;
        }
        while word.high.last() == Some(&0) {
            word.high.pop();
        }
        word
    }

    pub fn hex(&self) -> String {
        let Some((last, rest)) = self.high.split_last() else {
            return format!("{:#x}", self.low);
        };
        let mut value = format!("{last:#x}");
        for part in rest.iter().rev().chain(std::iter::once(&self.low)) {
            write!(value, "{part:016x}").expect("writing to a string succeeds");
        }
        value
    }

    pub fn store(
        &mut self,
        bits: &[usize],
        value: &ClassicalExpr,
        index: Option<&ClassicalExpr>,
    ) -> Result<(), SimError> {
        let value = value.evaluate(self)?;
        if let Some(index) = index {
            let index = usize::try_from(index.evaluate(self)?)
                .map_err(|_| error("store index outside destination"))?;
            let target = bits
                .get(index)
                .ok_or_else(|| error("store index outside destination"))?;
            self.write(*target, value & 1 != 0);
        } else {
            for (offset, &target) in bits.iter().enumerate() {
                self.write(target, value >> offset & 1 != 0);
            }
        }
        Ok(())
    }

    pub fn upper_bytes(width: usize) -> usize {
        Self::upper_chunks(width).saturating_mul(size_of::<u64>())
    }
}

fn set_bit(word: &mut u64, shift: usize, value: bool) {
    *word = (*word & !(1 << shift)) | (u64::from(value) << shift);
}

pub(super) fn format_word(width: usize, low: u64, high: &[u64]) -> String {
    if width <= 64 {
        return format!("{low:0width$b}");
    }
    let chunks = ClassicalWord::upper_chunks(width);
    let first_width = width - 64 * chunks;
    let mut value = String::with_capacity(width);
    for index in (0..chunks).rev() {
        let part_width = if index + 1 == chunks { first_width } else { 64 };
        let part = high.get(index).copied().unwrap_or(0);
        write!(value, "{part:0part_width$b}").expect("writing to a string succeeds");
    }
    write!(value, "{low:064b}").expect("writing to a string succeeds");
    value
}

pub(super) enum Condition<'a> {
    Bit { index: usize, value: bool },
    Mask { mask: u64, value: u64 },
    Expression(&'a ClassicalExpr),
}

impl Condition<'_> {
    pub fn evaluate(&self, word: &ClassicalWord) -> Result<bool, SimError> {
        Ok(match *self {
            Self::Bit { index, value } => word.get(index) == value,
            Self::Mask { mask, value } => word.low & mask == value,
            Self::Expression(expr) => expr.evaluate(word)? != 0,
        })
    }
}

/// Classical expressions over measured bits, booleans, and unsigned integers.
/// Arithmetic is limited to 64 bits. Register comparisons and indexing can use wider operands.
#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ClassicalExpr {
    Literal {
        value: u64,
    },
    Bits {
        bits: Vec<usize>,
    },
    Matches {
        bits: Vec<usize>,
        values: Vec<bool>,
    },
    EqualBits {
        left: Vec<usize>,
        right: Vec<usize>,
    },
    Cast {
        operand: Box<Self>,
        width: usize,
        boolean: bool,
    },
    Unary {
        operator: ClassicalUnary,
        operand: Box<Self>,
        width: usize,
    },
    Binary {
        operator: ClassicalBinary,
        left: Box<Self>,
        right: Box<Self>,
        width: usize,
    },
    Index {
        target: Box<Self>,
        index: Box<Self>,
        width: usize,
    },
    IndexBits {
        bits: Vec<usize>,
        index: Box<Self>,
    },
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClassicalUnary {
    BitNot,
    LogicNot,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClassicalBinary {
    BitAnd,
    BitOr,
    BitXor,
    LogicAnd,
    LogicOr,
    Equal,
    NotEqual,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
    ShiftLeft,
    ShiftRight,
    Add,
    Sub,
    Mul,
    Div,
}

impl ClassicalExpr {
    pub(super) fn validate(&self, num_bits: usize) -> Result<(), SimError> {
        let valid_width = |width| {
            if !(1..=64).contains(&width) {
                Err(error(
                    "classical arithmetic requires integer widths between 1 and 64",
                ))
            } else {
                Ok(())
            }
        };
        let valid_bits = |bits: &[usize]| {
            if bits.is_empty() || bits.iter().any(|&bit| bit >= num_bits) {
                Err(error("classical expression bit outside register"))
            } else {
                Ok(())
            }
        };
        match self {
            Self::Literal { .. } => {}
            Self::Bits { bits } => {
                valid_bits(bits)?;
                valid_width(bits.len())?;
            }
            Self::Matches { bits, values } => {
                valid_bits(bits)?;
                if bits.len() != values.len() {
                    return Err(error("classical match requires one value per bit"));
                }
            }
            Self::EqualBits { left, right } => {
                valid_bits(left)?;
                valid_bits(right)?;
            }
            Self::Cast { operand, width, .. } | Self::Unary { operand, width, .. } => {
                valid_width(*width)?;
                operand.validate(num_bits)?;
            }
            Self::Binary {
                left, right, width, ..
            }
            | Self::Index {
                target: left,
                index: right,
                width,
            } => {
                valid_width(*width)?;
                left.validate(num_bits)?;
                right.validate(num_bits)?;
            }
            Self::IndexBits { bits, index } => {
                valid_bits(bits)?;
                index.validate(num_bits)?;
            }
        }
        Ok(())
    }

    pub(super) fn evaluate(&self, word: &ClassicalWord) -> Result<u64, SimError> {
        Ok(match self {
            Self::Literal { value } => *value,
            Self::Bits { bits } => bits.iter().enumerate().fold(0, |value, (i, &bit)| {
                value | (u64::from(word.get(bit)) << i)
            }),
            Self::Matches { bits, values } => u64::from(
                bits.iter()
                    .zip(values)
                    .all(|(&bit, &value)| word.get(bit) == value),
            ),
            Self::EqualBits { left, right } => {
                // A narrower register is implicitly extended with zeroes.
                let get = |bits: &[usize], index| bits.get(index).is_some_and(|&bit| word.get(bit));
                u64::from((0..left.len().max(right.len())).all(|i| get(left, i) == get(right, i)))
            }
            Self::Cast {
                operand,
                width,
                boolean,
            } => {
                let value = operand.evaluate(word)?;
                if *boolean {
                    u64::from(value != 0)
                } else {
                    truncate(value, *width)
                }
            }
            Self::Unary {
                operator,
                operand,
                width,
            } => {
                let value = operand.evaluate(word)?;
                match operator {
                    ClassicalUnary::BitNot => truncate(!value, *width),
                    ClassicalUnary::LogicNot => u64::from(value == 0),
                }
            }
            Self::Binary {
                operator,
                left,
                right,
                width,
            } => {
                use ClassicalBinary::*;
                let a = left.evaluate(word)?;
                match operator {
                    LogicAnd if a == 0 => return Ok(0),
                    LogicOr if a != 0 => return Ok(1),
                    _ => {}
                }
                let b = right.evaluate(word)?;
                let value = match operator {
                    BitAnd => a & b,
                    BitOr => a | b,
                    BitXor => a ^ b,
                    LogicAnd | LogicOr => u64::from(b != 0),
                    Equal => u64::from(a == b),
                    NotEqual => u64::from(a != b),
                    Less => u64::from(a < b),
                    LessEqual => u64::from(a <= b),
                    Greater => u64::from(a > b),
                    GreaterEqual => u64::from(a >= b),
                    ShiftLeft => a
                        .checked_shl(u32::try_from(b).unwrap_or(u32::MAX))
                        .unwrap_or(0),
                    ShiftRight => a
                        .checked_shr(u32::try_from(b).unwrap_or(u32::MAX))
                        .unwrap_or(0),
                    Add => a.wrapping_add(b),
                    Sub => a.wrapping_sub(b),
                    Mul => a.wrapping_mul(b),
                    Div => a
                        .checked_div(b)
                        .ok_or_else(|| error("classical division by zero"))?,
                };
                truncate(value, *width)
            }
            Self::Index {
                target,
                index,
                width,
            } => {
                let index = index.evaluate(word)?;
                if index >= *width as u64 {
                    return Err(error("classical bit index outside value"));
                }
                (target.evaluate(word)? >> index) & 1
            }
            Self::IndexBits { bits, index } => {
                let bit = usize::try_from(index.evaluate(word)?)
                    .ok()
                    .and_then(|i| bits.get(i))
                    .ok_or_else(|| error("classical bit index outside value"))?;
                u64::from(word.get(*bit))
            }
        })
    }
}

fn truncate(value: u64, width: usize) -> u64 {
    value & (u64::MAX >> (64 - width))
}

#[cfg(test)]
mod tests {
    use super::ClassicalWord;

    #[test]
    fn visible_word_discards_scratch_bits_without_changing_the_register() {
        let mut word = ClassicalWord::default();
        for bit in [0, 62, 63, 64, 65, 127, 128, 191] {
            word.write(bit, true);
        }
        let original = word.clone();
        for width in [0, 1, 63, 64, 65, 66, 127, 128, 129, 192, 256] {
            let visible = word.visible(width);
            let mut expected = ClassicalWord::default();
            for bit in 0..width {
                expected.write(bit, original.get(bit));
            }
            assert_eq!(visible, expected, "width {width}");
            assert_eq!(word, original);
        }
    }
}
