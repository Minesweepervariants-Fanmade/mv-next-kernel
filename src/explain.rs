//! Explanations weaken evidence while keeping the observation layout fixed.
use std::collections::HashSet;
use std::ops::ControlFlow::{Break, Continue};

use clingo::SolverLiteral as Lit;

use crate::index::signed;
use crate::search::next;
use crate::{Answer, Error, Kernel, Position, Term};

/// A proposition is forced only when its opposite contradicts a feasible position.
#[derive(Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Inference {
    /// No world satisfies the position itself.
    Inconsistent,
    /// Two compatible answers disagree on the requested proposition.
    Open(Answer, Answer),
    /// The given readings suffice; masking any remaining reading breaks the proof.
    Forced {
        /// Value shared by every compatible answer.
        truth: bool,
        /// The original layout with an inclusion-minimal subset of its readings.
        support: Position,
    },
}

impl Kernel {
    /// Return a counterexample pair or a replayable proof using public evidence.
    pub fn explain(&mut self, position: &Position, target: Term) -> Result<Inference, Error> {
        let index = &self.index;
        let &lit = index
            .answers
            .get(&target)
            .ok_or(Error::UnknownTarget(target))?;
        let mut assumptions = index.assumptions(position)?;
        let Some(first) = self.search.run(&assumptions, |handle| {
            next(handle)?.map(|model| index.project(model)).transpose()
        })?
        else {
            return Ok(Inference::Inconsistent);
        };
        let truth = first.contains(target);
        let opposite = signed(lit, !truth);
        assumptions.push(opposite);
        let proof = self
            .search
            .run(&assumptions, |handle| match next(handle)? {
                Some(model) => Ok(Break(index.project(model)?)),
                None => Ok(Continue(handle.core()?.into_iter().collect::<HashSet<_>>())),
            })?;
        match proof {
            Break(other) => Ok(Inference::Open(first, other)),
            Continue(core) => {
                let support = self.shrink(position, opposite, &core)?;
                Ok(Inference::Forced { truth, support })
            }
        }
    }

    fn shrink(
        &mut self,
        position: &Position,
        opposite: Lit,
        core: &HashSet<Lit>,
    ) -> Result<Position, Error> {
        // Keep the entire layout fixed. Test only reading literals in the
        // sufficient core, reusing the same assumption buffer for all probes.
        let mut support = Position::default();
        let mut candidates = Vec::new();
        for (&slot, &reading) in &position.0 {
            support.mask(slot);
            if let Some(value) = reading
                && let Some(&lit) = self.index.values.get(&(slot, value))
                && core.contains(&lit)
            {
                candidates.push((slot, value, lit));
            }
        }
        let mut trial = self.index.assumptions(&support)?;
        trial.push(opposite);
        while let Some((slot, value, lit)) = candidates.pop() {
            let fixed = trial.len();
            trial.extend(candidates.iter().map(|&(_, _, other)| other));
            // Every unsuccessful deletion probe supplies a fresh sufficient core.
            // Drop other untested readings outside that core in the same step.
            let necessary = self.search.run(&trial, |handle| {
                if next(handle)?.is_some() {
                    return Ok(true);
                }
                if !candidates.is_empty() {
                    let smaller = handle.core()?.into_iter().collect::<HashSet<_>>();
                    candidates.retain(|&(_, _, other)| smaller.contains(&other));
                }
                Ok(false)
            })?;
            trial.truncate(fixed);
            if necessary {
                support.reveal(slot, value);
                trial.push(lit);
            }
        }
        Ok(support)
    }
}
