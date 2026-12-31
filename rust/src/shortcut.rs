//! Shorter code for blocks of nodes where all channels are empty, or all full.
//!
//! There, much of what a program computes is known beforehand: no cells, no births, no arrangement to draw; or, on full
//! nodes with volume exclusion, no free channel and one arrangement. `Shortcut` follows the numbers that are known
//! through the stages, and keeps the operations on which something depends that is not. Fields, random numbers and the
//! values of neighbours are unknown, and so is a product with an unknown number that may be infinite: the short code
//! leaves out only what cannot make a difference. It draws fewer random numbers, so that those of a block belong to
//! other draws than in the full code; they are independent all the same.

use std::collections::HashMap;

use crate::machine::evaluate;

/// What is known of a register while the code runs.
#[derive(Clone, Copy)]
struct Value {
    by: Option<usize>, // the instruction that wrote it; None: a constant of the program
    known: Option<f64>,
    range: Option<(f64, f64)>, // finite bounds: it is a number then
}

pub struct Shortcut {
    cell: f64,                    // in every channel: 0 or 1
    globals: HashMap<usize, f64>, // the numbers that earlier stages have stored in these blocks
}

impl Shortcut {
    pub fn new(cell: f64) -> Self {
        Shortcut { cell, globals: HashMap::new() }
    }

    /// The short code of a stage, if it is shorter. `constants` are those of the first registers, `known` those of the
    /// registers from `registers` on, to which it adds what the short code needs. The stages have to come in their order.
    pub fn stage(&mut self, code: &[i32], constants: &[f64], registers: usize, known: &mut Vec<f64>) -> Option<Vec<i32>> {
        let instructions = split(code);
        if instructions.iter().any(|&(_, own)| own[0] == 91) {
            for (_, own) in instructions.iter().filter(|(_, own)| own[0] == 2) { // a loop: too much to follow
                self.globals.remove(&(own[3] as usize));
            }
            return None;
        }
        let nothing = Value { by: None, known: None, range: None };
        let mut now: Vec<Value> = constants.iter().map(|&v| Value { known: Some(v), ..nothing }).collect();
        now.resize(registers, nothing);
        let mut read: Vec<Vec<Value>> = vec![]; // the operands of every instruction
        let mut needed = vec![false; instructions.len()];
        for (index, &(first, own)) in instructions.iter().enumerate() {
            let (operation, outs) = (own[0], own[1] as usize);
            let operands: Vec<Value> = own[first..].iter().map(|&r| now[r as usize]).collect();
            match operation {
                2 => {
                    let global = own[first - 1] as usize;
                    match operands[0].known {
                        Some(value) => self.globals.insert(global, value),
                        None => self.globals.remove(&global),
                    };
                    needed[index] = true;
                }
                3 => needed[index] = true,
                4 => needed[index] = operands[0].known != Some(0.0),
                _ => {
                    let results = self.results(operation, outs, &own[3 + outs..], &operands);
                    for (&r, (known, range)) in own[3..3 + outs].iter().zip(results) {
                        now[r as usize] = Value { by: Some(index), known, range };
                    }
                }
            }
            read.push(operands);
        }
        for index in (0..instructions.len()).rev().filter(|&k| !matches!(instructions[k].1[0], 0..=1)) {
            if instructions[index].1[0] == 97 {
                needed[index] = needed.get(index + 1) == Some(&true); // the stream of the draw behind it
            }
            if needed[index] {
                read[index].iter().filter(|v| v.known.is_none()).filter_map(|v| v.by).for_each(|by| needed[by] = true);
            }
        }
        if needed.iter().all(|&n| n) {
            return None;
        }
        let mut short = vec![];
        for (index, &(first, own)) in instructions.iter().enumerate().filter(|&(index, _)| needed[index]) {
            short.extend_from_slice(&own[..first]);
            for (&register, value) in own[first..].iter().zip(&read[index]) {
                short.push(match value.known {
                    Some(number) if value.by.is_some() || matches!(own[0], 2 | 3) => {
                        let place = known.iter().position(|k| k.to_bits() == number.to_bits()).unwrap_or_else(|| {
                            known.push(number);
                            known.len() - 1
                        });
                        (registers + place) as i32
                    }
                    _ => register,
                });
            }
        }
        Some(short)
    }

    /// The results of an instruction as far as they are known; `input`: the numbers behind the results in the code.
    fn results(&self, operation: i32, outs: usize, input: &[i32], operands: &[Value]) -> Vec<(Option<f64>, Option<(f64, f64)>)> {
        let is = |k: usize, value: f64| operands.get(k).is_some_and(|v| v.known == Some(value));
        // 0, but not -0
        let zero = |k: usize| operands[k].known.is_some_and(|v| v.to_bits() == 0);
        let range = |k: usize| operands[k].known.filter(|v| v.is_finite()).map(|v| (v, v)).or(operands[k].range);
        let below = |r: (f64, f64)| (r.0.is_finite() && r.1.is_finite()).then_some(r);
        let mut bounds = None;
        let known = match operation {
            0 => Some(self.cell),
            1 => self.globals.get(&(input[0] as usize)).copied(),
            10..=62 if operands.iter().all(|v| v.known.is_some()) => {
                Some(evaluate(operation, &operands.iter().filter_map(|v| v.known).collect::<Vec<_>>()))
            }
            51 if is(0, 0.0) || is(1, 0.0) => Some(0.0),
            52 if is(0, 1.0) || is(1, 1.0) => Some(1.0),
            23..=25 | 28 | 47..=52 => {
                bounds = Some((0.0, 1.0));
                None
            }
            42 if zero(0) && range(1).is_some_and(|r| r.0 >= 0.0) || zero(1) && range(0).is_some_and(|r| r.0 >= 0.0) => Some(0.0),
            40..=42 | 44 | 45 => {
                if let (Some(a), Some(b)) = (range(0), range(1)) {
                    let products = [a.0 * b.0, a.0 * b.1, a.1 * b.0, a.1 * b.1];
                    bounds = below(match operation {
                        40 => (a.0 + b.0, a.1 + b.1),
                        41 => (a.0 - b.1, a.1 - b.0),
                        42 => (products.into_iter().fold(f64::INFINITY, f64::min), products.into_iter().fold(f64::NEG_INFINITY, f64::max)),
                        44 => (a.0.min(b.0), a.1.min(b.1)),
                        _ => (a.0.max(b.0), a.1.max(b.1)),
                    });
                }
                // the minimum of 0 and what is not below, e.g. of births and free channels
                match bounds {
                    Some((low, high)) if matches!(operation, 44 | 45) && low == high && low != 0.0 => Some(low),
                    Some((low, high)) if matches!(operation, 44 | 45) && low == high && (zero(0) || zero(1)) => Some(0.0),
                    _ => None,
                }
            }
            60 if operands[0].known.is_some() => {
                let own = &operands[if is(0, 0.0) { 2 } else { 1 }];
                bounds = own.range;
                own.known
            }
            60 => {
                if let (Some(a), Some(b)) = (range(1), range(2)) {
                    bounds = Some((a.0.min(b.0), a.1.max(b.1)));
                }
                None
            }
            61 => {
                let all: Option<Vec<_>> = (0..operands.len()).map(range).collect();
                bounds = all.and_then(|all| below(all.iter().fold((0.0, 0.0), |sum, r| (sum.0 + r.0, sum.1 + r.1))));
                None
            }
            80 => {
                bounds = Some((0.0, 1.0));
                None
            }
            // draws for entries that a mask selects, or for a number of cells: for none
            81 | 94 if is(0, 0.0) => Some(0.0),
            95 if is(1, 0.0) => Some(0.0),
            82..=89 | 93 if is(0, 0.0) => Some(0.0),
            84 | 88 if is(0, outs as f64) => Some(1.0), // one cell in every channel
            82 => {
                bounds = range(0).map(|n| (0.0, n.1.max(0.0)));
                None
            }
            83 => {
                bounds = Some((0.0, 1e18));
                None
            }
            _ => None,
        };
        vec![(known, bounds); outs]
    }
}

/// The instructions of a code, each with the place where the registers that it reads begin.
fn split(code: &[i32]) -> Vec<(usize, &[i32])> {
    let (mut at, mut all) = (0, vec![]);
    while at < code.len() {
        let (operation, outs, ins) = (code[at], code[at + 1] as usize, code[at + 2] as usize);
        let named = match operation {
            0..=1 | 6..=9 | 96 | 97 => ins, // globals, channels and the like only
            2..=4 => 1,
            _ => 0,
        };
        all.push((3 + outs + named, &code[at..at + 3 + outs + ins]));
        at += 3 + outs + ins;
    }
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two channels; births on free channels with a probability from a field, then alignment with the neighbours.
    #[test]
    fn empty_blocks_need_next_to_nothing() {
        let constants = [2.0, 0.3];
        let first = [
            0, 1, 1, 2, 0, // the cells
            0, 1, 1, 3, 1,
            61, 1, 2, 4, 2, 3, // their number
            82, 1, 2, 5, 4, 1, // births
            41, 1, 2, 6, 0, 4, // room
            44, 1, 2, 7, 5, 6,
            2, 0, 2, 9, 7,
            84, 2, 1, 2, 3, 4,
            3, 0, 2, 0, 2,
            3, 0, 2, 1, 3,
        ];
        let mut known = vec![];
        let mut empty = Shortcut::new(0.0);
        let short = empty.stage(&first, &constants, 8, &mut known).unwrap();
        assert_eq!(short, [2, 0, 2, 9, 8, 3, 0, 2, 0, 8, 3, 0, 2, 1, 8]);
        assert_eq!(known, [0.0]);
        // what was stored is known in the next stage; the guard on the values around stays
        let second = [1, 1, 1, 2, 9, 96, 1, 2, 3, 4, 0, 42, 1, 2, 4, 3, 1, 24, 1, 1, 5, 4, 23, 1, 1, 6, 5, 4, 0, 2, 0, 6,
            88, 2, 3, 6, 7, 2, 4, 4, 3, 0, 2, 0, 6, 3, 0, 2, 1, 7];
        let short = empty.stage(&second, &constants, 8, &mut known).unwrap();
        assert_eq!(short, [96, 1, 2, 3, 4, 0, 42, 1, 2, 4, 3, 1, 24, 1, 1, 5, 4, 23, 1, 1, 6, 5, 4, 0, 2, 0, 6, 3, 0, 2, 0, 8, 3, 0, 2, 1, 8]);
        // on full nodes there is no room, and one arrangement
        let short = Shortcut::new(1.0).stage(&first, &constants, 8, &mut known).unwrap();
        assert_eq!(known, [0.0, 1.0]);
        assert_eq!(short, [2, 0, 2, 9, 8, 3, 0, 2, 0, 9, 3, 0, 2, 1, 9]);
    }

    /// 0 times an unknown number is not always 0.
    #[test]
    fn products_with_fields_stay() {
        let code = [0, 1, 1, 0, 0, 1, 1, 1, 1, 5, 42, 1, 2, 2, 0, 1, 2, 0, 2, 6, 2];
        let mut known = vec![];
        let short = Shortcut::new(0.0).stage(&code, &[], 3, &mut known).unwrap();
        assert_eq!((short, known), (vec![1, 1, 1, 1, 5, 42, 1, 2, 2, 3, 1, 2, 0, 2, 6, 2], vec![0.0]));
    }
}
