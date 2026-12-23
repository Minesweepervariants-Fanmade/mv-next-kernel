use std::collections::HashMap;

use crate::index::signed;
use crate::search::next;
use crate::{Error, Kernel, Position, Solutions, Term};

impl Kernel {
    /// Clingo projects onto `answer/1`; stop at the second distinct answer.
    pub fn solve(&mut self, position: &Position) -> Result<Solutions, Error> {
        let index = &self.index;
        self.search.run(&index.assumptions(position)?, |handle| {
            let Some(model) = next(handle)? else {
                return Ok(Solutions::Unsatisfiable);
            };
            let first = index.project(model)?;
            match next(handle)? {
                Some(other) => Ok(Solutions::Multiple(first, index.project(other)?)),
                None => Ok(Solutions::Unique(first)),
            }
        })
    }

    /// Return every invariant truth value, or `None` for inconsistent evidence.
    /// A counterexample also eliminates all other candidates it contradicts.
    pub fn forced(&mut self, position: &Position) -> Result<Option<HashMap<Term, bool>>, Error> {
        let (first, other) = match self.solve(position)? {
            Solutions::Unsatisfiable => return Ok(None),
            Solutions::Unique(answer) => {
                return Ok(Some(
                    self.targets().map(|t| (t, answer.contains(t))).collect(),
                ));
            }
            Solutions::Multiple(a, b) => (a, b),
        };
        let index = &self.index;
        let mut pending: Vec<_> = index
            .answers
            .iter()
            .filter_map(|(&target, &lit)| {
                let truth = first.contains(target);
                (truth == other.contains(target)).then_some((target, truth, lit))
            })
            .collect();
        let mut forced = HashMap::new();
        let mut trial = index.assumptions(position)?;
        while let Some((target, truth, lit)) = pending.pop() {
            trial.push(signed(lit, !truth));
            let witness = self.search.run(&trial, |handle| {
                next(handle)?.map(|m| index.project(m)).transpose()
            })?;
            trial.pop();
            if let Some(answer) = witness {
                pending.retain(|&(t, value, _)| answer.contains(t) == value);
            } else {
                forced.insert(target, truth);
            }
        }
        Ok(Some(forced))
    }
}
