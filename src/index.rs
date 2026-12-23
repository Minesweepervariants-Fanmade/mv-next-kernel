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
    unsupported: Vec<(String, Lit)>,
}

impl Index {
    pub(super) fn bind(ctl: &Control) -> Result<Self, Error> {
        let symbols = ctl.symbolic_atoms()?;
        let mut unsupported_facts = Vec::new();
        let mut unsupported = Vec::new();
        for atom in symbols.iter_with_signature(Signature::new("unsupported", 3, true)?)? {
            let text = atom.symbol()?.to_string();
            if atom.is_fact()? {
                unsupported_facts.push(text);
            } else {
                unsupported.push((text, atom.literal()?));
            }
        }
        if !unsupported_facts.is_empty() {
            unsupported_facts.sort();
            unsupported_facts.dedup();
            return Err(Error::Unsupported(unsupported_facts));
        }
        unsupported.sort_by(|a, b| a.0.cmp(&b.0));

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
            unsupported,
        })
    }

    pub(super) fn ensure_supported(&self, model: &Model) -> Result<(), Error> {
        let mut active_reasons = Vec::new();
        for (text, lit) in &self.unsupported {
            if model.is_true(*lit)? {
                active_reasons.push(text.clone());
            }
        }
        if active_reasons.is_empty() {
            Ok(())
        } else {
            active_reasons.dedup();
            Err(Error::Unsupported(active_reasons))
        }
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
        self.ensure_supported(model)?;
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
