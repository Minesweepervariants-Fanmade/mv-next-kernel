//! Bind the four public predicates once; internal ASP predicates stay private.
use std::collections::{HashMap, HashSet};

use clingo::{Control, Model, Signature, SolverLiteral as Lit};

use crate::{Answer, Error, Position, Term};

type Atoms = HashMap<Term, Lit>;

#[derive(Debug)]
pub(super) struct Index {
    pub(super) answers: Atoms,
    pub(super) hidden: Atoms,
    pub(super) active: Atoms,
    pub(super) values: HashMap<(Term, Term), Lit>,
}

impl Index {
    pub(super) fn bind(ctl: &Control) -> Result<Self, Error> {
        let symbols = ctl.symbolic_atoms()?;
        let unary = |name: &str| -> Result<Atoms, Error> {
            let mut entries = HashMap::new();
            for atom in symbols.iter_with_signature(Signature::new(name, 1, true)?)? {
                if let [key] = *atom.symbol()?.arguments()? {
                    entries.insert(key, atom.literal()?);
                }
            }
            Ok(entries)
        };
        let mut values = HashMap::new();
        for atom in symbols.iter_with_signature(Signature::new("value", 2, true)?)? {
            if let [slot, value] = *atom.symbol()?.arguments()? {
                values.insert((slot, value), atom.literal()?);
            }
        }
        Ok(Self {
            answers: unary("answer")?,
            hidden: unary("hidden")?,
            active: unary("active")?,
            values,
        })
    }

    pub(super) fn assumptions(&self, position: &Position) -> Result<Vec<Lit>, Error> {
        let mut result = Vec::with_capacity(self.active.len().saturating_add(position.0.len()));
        for (&key, &lit) in &self.active {
            result.push(signed(lit, position.0.contains_key(&key)));
        }
        for (&slot, &reading) in &position.0 {
            if !self.active.contains_key(&slot) {
                return Err(Error::UnknownSlot(slot));
            }
            if let Some(value) = reading {
                result.push(
                    *self
                        .values
                        .get(&(slot, value))
                        .ok_or(Error::UnknownReading(slot, value))?,
                );
            }
        }
        Ok(result)
    }

    pub(super) fn project(&self, model: &Model) -> Result<Answer, Error> {
        Ok(Answer(selected(model, &self.answers)?))
    }
}

pub(super) fn selected(model: &Model, atoms: &Atoms) -> Result<HashSet<Term>, Error> {
    let mut terms = HashSet::new();
    for (&term, &lit) in atoms {
        if model.is_true(lit)? {
            terms.insert(term);
        }
    }
    Ok(terms)
}

pub(super) fn signed(literal: Lit, truth: bool) -> Lit {
    if truth { literal } else { literal.negate() }
}
