//! Incremental reasoning about a puzzle's public evidence and projected answers.
//!
//! Ground the shared ASP program once with [`Kernel::compile`]. Each query supplies
//! a complete [`Position`], so branching and undo require no solver rollback.

mod explain;
mod generate;
mod index;
mod query;
mod search;

use std::collections::{HashMap, HashSet};

pub use clingo::{Symbol as Term, parse_term};
pub use explain::Inference;
pub use generate::World;
use index::Index;
use search::Search;
pub use search::SolverStats;

/// Failures are distinct from a proof that no answer exists.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// Parsing, grounding or solving failed.
    #[error(transparent)]
    Solver(#[from] clingo::ClingoError),
    /// Search ended before proving the requested result.
    #[error("incomplete search")]
    Incomplete,
    /// A previous native failure consumed the underlying control.
    #[error("solver session unavailable after a native failure")]
    Closed,
    /// Statistics require a completed solve call.
    #[error("no solve has completed yet")]
    NotSolved,
    /// No such observation point exists in this program.
    #[error("unknown slot: {0}")]
    UnknownSlot(Term),
    /// This observation is outside the slot's grounded domain.
    #[error("unknown reading: value({0},{1})")]
    UnknownReading(Term, Term),
    /// This proposition falls outside the grounded answer domain.
    #[error("unknown answer proposition: {0}")]
    UnknownTarget(Term),
    /// One or more rule, clue, or topology combinations are unsupported.
    #[error("unsupported: {}", .0.join("; "))]
    Unsupported(Vec<String>),
}

/// Public information. Absence, masked presence and a known reading are distinct.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Position(HashMap<Term, Option<Term>>);

impl Position {
    /// Activate a slot without constraining its reading.
    pub fn mask(&mut self, slot: Term) {
        self.0.insert(slot, None);
    }

    /// Activate a slot with a known reading, replacing any previous reading.
    pub fn reveal(&mut self, slot: Term, value: Term) {
        self.0.insert(slot, Some(value));
    }

    /// Remove the slot itself. This can change other observations.
    pub fn remove(&mut self, slot: Term) {
        self.0.remove(&slot);
    }

    /// All active slots and their optional public readings.
    pub const fn slots(&self) -> &HashMap<Term, Option<Term>> {
        &self.0
    }
}

/// Exactly the true `answer/1` terms, independent of any hidden choices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Answer(HashSet<Term>);

impl Answer {
    /// Whether the proposition holds in this answer.
    pub fn contains(&self, target: Term) -> bool {
        self.0.contains(&target)
    }

    /// True propositions of this answer.
    pub const fn terms(&self) -> &HashSet<Term> {
        &self.0
    }
}

/// Multiplicity on the answer projection. Ambiguity includes a counterexample.
#[derive(Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Solutions {
    /// Evidence and constraints conflict.
    Unsatisfiable,
    /// Every compatible model has this answer.
    Unique(Answer),
    /// Two distinct answers suffice to witness ambiguity.
    Multiple(Answer, Answer),
}

/// A single grounded program and its reusable solver session.
#[derive(Debug)]
pub struct Kernel {
    search: Search,
    index: Index,
}

impl Kernel {
    /// Compose trusted ASP fragments into one `base` program before grounding.
    pub fn compile(sources: &[&str]) -> Result<Self, Error> {
        let (search, index) = Search::compile(sources)?;
        Ok(Self { search, index })
    }

    /// Compile with randomized solver branching (`--sign-def=rnd`, `--rand-freq=0.5`)
    /// so `draw()` samples dispersed worlds while preserving exact uniqueness proofs.
    pub fn compile_randomized(sources: &[&str], seed: u32) -> Result<Self, Error> {
        let (search, index) = Search::compile_with_seed(sources, Some(seed))?;
        Ok(Self { search, index })
    }

    /// Grounding and the most recent native solve, not a sum over a multi-probe query.
    pub fn statistics(&self) -> Result<SolverStats, Error> {
        self.search.statistics()
    }

    /// Declared observation points. Keys can be arbitrary ground ASP terms.
    pub fn slots(&self) -> impl Iterator<Item = Term> + '_ {
        self.index.active.keys().copied()
    }

    /// The grounded domain of potentially true answer propositions.
    pub fn targets(&self) -> impl Iterator<Item = Term> + '_ {
        self.index.answers.keys().copied()
    }
}
