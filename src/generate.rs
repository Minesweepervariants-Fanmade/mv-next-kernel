//! Generation pins private choices only while computing observations.
use std::collections::HashSet;

use crate::index::{selected, signed};
use crate::search::next;
use crate::{Answer, Error, Kernel, Position, Solutions, Term};

/// One world of the generating program. Only `answer/1` counts for uniqueness.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct World {
    answer: Answer,
    hidden: HashSet<Term>,
}

impl World {
    /// The player's objective in this world.
    pub const fn answer(&self) -> &Answer {
        &self.answer
    }

    /// Private `hidden/1` terms retained across changes in layout.
    pub const fn hidden(&self) -> &HashSet<Term> {
        &self.hidden
    }
}

impl Kernel {
    /// Select a feasible world. The seed is evidence, not a random number.
    /// Constraints present only in the seed are not inherited by public queries.
    pub fn draw(&mut self, seed: &Position) -> Result<Option<World>, Error> {
        let index = &self.index;
        self.search.run(&index.assumptions(seed)?, |handle| {
            let Some(model) = next(handle)? else {
                return Ok(None);
            };
            Ok(Some(World {
                answer: index.project(model)?,
                hidden: selected(model, &index.hidden)?,
            }))
        })
    }

    /// Recompute all active observations for a fixed world and a new layout.
    /// Returns `None` if the world cannot support this layout.
    pub fn observe(&mut self, world: &World, layout: &[Term]) -> Result<Option<Position>, Error> {
        let index = &self.index;
        let mut position = Position::default();
        for &slot in layout {
            position.mask(slot);
        }
        let mut assumptions = index.assumptions(&position)?;
        assumptions.extend(
            index
                .answers
                .iter()
                .map(|(&term, &lit)| signed(lit, world.answer.contains(term))),
        );
        assumptions.extend(
            index
                .hidden
                .iter()
                .map(|(&term, &lit)| signed(lit, world.hidden.contains(&term))),
        );
        self.search.run(&assumptions, |handle| {
            let Some(model) = next(handle)? else {
                return Ok(None);
            };
            index.ensure_supported(model)?;
            for (&(slot, value), &lit) in &index.values {
                if position.0.contains_key(&slot) && model.is_true(lit)? {
                    position.reveal(slot, value);
                }
            }
            Ok(Some(position))
        })
    }

    /// Start with `order` as the full layout, then try each deletion once.
    /// Every accepted layout uniquely identifies the answer from public data.
    /// This is a greedy pass, not a minimum-cardinality search.
    pub fn dig(&mut self, world: &World, order: &[Term]) -> Result<Option<Position>, Error> {
        let mut layout = order.to_vec();
        let Some(mut best) = self.unique_layout(world, &layout)? else {
            return Ok(None);
        };
        for &slot in order {
            layout.retain(|&s| s != slot);
            if let Some(candidate) = self.unique_layout(world, &layout)? {
                best = candidate;
            } else {
                layout.push(slot);
            }
        }
        Ok(Some(best))
    }

    fn unique_layout(&mut self, world: &World, layout: &[Term]) -> Result<Option<Position>, Error> {
        let Some(public) = self.observe(world, layout)? else {
            return Ok(None);
        };
        // observe already witnesses feasibility. Uniqueness must be tested
        // without *any* of the private pins, even if only one slot changed.
        match self.solve(&public)? {
            Solutions::Unique(answer) if answer == world.answer => Ok(Some(public)),
            Solutions::Unsatisfiable | Solutions::Multiple(..) | Solutions::Unique(_) => Ok(None),
        }
    }
}
