//! Each solve borrows the grounded session for the duration of a single query.
use std::fmt;
use std::time::{Duration, Instant};

use clingo::{Control, Model, Part, SolveHandle, SolveMode, SolveResult, SolverLiteral as Lit};

use crate::{Error, Index};

/// Measurements of a grounded session and its last native solve call.
/// Counts retain the native statistics representation.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct SolverStats {
    /// Time in grounding, excluding source parsing and symbol indexing.
    pub ground_time: Duration,
    /// Time from opening the solve handle through closing it, including model reads.
    pub solve_time: Duration,
    /// Ground program atoms.
    pub atoms: f64,
    /// Ground program rules.
    pub rules: f64,
    /// Solver choices on the last call.
    pub choices: f64,
    /// Solver conflicts on the last call.
    pub conflicts: f64,
}

pub(super) struct Search {
    control: Option<Control>,
    ground_time: Duration,
    solve_time: Option<Duration>,
}

impl fmt::Debug for Search {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Search").finish_non_exhaustive()
    }
}

impl Search {
    pub(super) fn compile(sources: &[&str]) -> Result<(Self, Index), Error> {
        Self::compile_with_seed(sources, None)
    }

    pub(super) fn compile_with_seed(
        sources: &[&str],
        seed: Option<u32>,
    ) -> Result<(Self, Index), Error> {
        // Proofs quantify over all legal worlds, never only the optimal ones.
        let mut args = vec![
            "0".into(),
            "--opt-mode=ignore".into(),
            "--project=project".into(),
            "--stats=1".into(),
        ];
        if let Some(rnd_seed) = seed {
            // Randomize Clasp decision order/signs so draw() avoids low-index clustering.
            args.push(format!("--seed={rnd_seed}"));
            args.push("--sign-def=rnd".into());
            args.push("--rand-freq=0.5".into());
        }
        let mut ctl = clingo::control(args)?;
        ctl.add("base", &[], include_str!("contract.lp"))?;
        for source in sources {
            ctl.add("base", &[], source)?;
        }
        let parts = [Part::new("base", Vec::new())?];
        let start = Instant::now();
        ctl.ground(&parts)?;
        let ground_time = start.elapsed();
        let index = Index::bind(&ctl)?;
        let search = Self {
            control: Some(ctl),
            ground_time,
            solve_time: None,
        };
        Ok((search, index))
    }

    pub(super) fn statistics(&self) -> Result<SolverStats, Error> {
        let ctl = self.control.as_ref().ok_or(Error::Closed)?;
        let solve_time = self.solve_time.ok_or(Error::NotSolved)?;
        let stats = ctl.statistics()?;
        let root = stats.root()?;
        let read = |path| stats.value_get(stats.map_at(root, path)?);
        Ok(SolverStats {
            ground_time: self.ground_time,
            solve_time,
            atoms: read("problem.lp.atoms")?,
            rules: read("problem.lp.rules")?,
            choices: read("solving.solvers.choices")?,
            conflicts: read("solving.solvers.conflicts")?,
        })
    }

    pub(super) fn run<T>(
        &mut self,
        assumptions: &[Lit],
        visit: impl FnOnce(&mut SolveHandle) -> Result<T, Error>,
    ) -> Result<T, Error> {
        let ctl = self.control.take().ok_or(Error::Closed)?;
        let start = Instant::now();
        let mut handle = ctl.solve(SolveMode::YIELD, assumptions)?;
        let result = visit(&mut handle);
        self.control = Some(handle.close()?);
        self.solve_time = Some(start.elapsed());
        result
    }
}

/// None is a proof of exhaustion, never a timeout or interruption.
pub(super) fn next(handle: &mut SolveHandle) -> Result<Option<&Model>, Error> {
    handle.resume()?;
    let status = handle.get()?;
    match handle.model()? {
        Some(model) => Ok(Some(model)),
        None if status.contains(SolveResult::EXHAUSTED)
            && !status.contains(SolveResult::INTERRUPTED) =>
        {
            Ok(None)
        }
        None => Err(Error::Incomplete),
    }
}
