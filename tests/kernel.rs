//! Public API scenarios for projected solving, explanations, and dynamic digging.
use mv_next_kernel::{Error, Inference, Kernel, Position, Solutions, Term};

fn n(i: i32) -> Term {
    Term::create_number(i)
}

#[test]
fn signed_uniqueness_and_changing_evidence() -> Result<(), Error> {
    let mut kernel = Kernel::compile(&[
        "{ answer(1..3); aux(1..3) }. slot(1..2).",
        "value(1,N) :- N = #count { C : answer(C), C <= 2 }.",
        "value(2,N) :- N = #count { C : answer(C) }.",
    ])?;
    let mut position = Position::default();
    position.reveal(n(1), n(0));
    position.mask(n(2));
    let split = kernel.solve(&position)?;
    assert!(
        matches!(split, Solutions::Multiple(first, second) if first.contains(n(3)) != second.contains(n(3)))
    );
    let forced = kernel.forced(&position)?.ok_or(Error::Incomplete)?;
    assert_eq!(
        [forced.get(&n(1)), forced.get(&n(2)), forced.get(&n(3))],
        [Some(&false), Some(&false), None]
    );
    position.reveal(n(2), n(0));
    assert!(
        matches!(kernel.solve(&position)?, Solutions::Unique(answer) if answer.terms().is_empty())
    );
    position.reveal(n(2), n(1));
    let one = kernel.solve(&position)?;
    assert!(
        matches!(one, Solutions::Unique(answer) if answer.contains(n(3)) && answer.terms().len() == 1)
    );
    assert_eq!(
        kernel
            .forced(&position)?
            .and_then(|forced_map| forced_map.get(&n(3)).copied()),
        Some(true)
    );
    position.remove(n(2));
    assert!(
        matches!(kernel.solve(&position)?, Solutions::Multiple(first, second) if first != second)
    );
    Ok(())
}

#[test]
fn nontrivial_support_with_redundancy_and_contradiction() -> Result<(), Error> {
    let mut kernel = Kernel::compile(&[
        "{ answer(1..3) }. slot(1..3). value(2,N) :- N = #count { C : answer(C) }.",
        "value(1,N) :- N = #count { C : answer(C), C <= 2 }.",
        "value(3,N) :- N = #count { C : answer(C), C >= 2 }.",
    ])?;
    let mut position = Position::default();
    position.reveal(n(1), n(1));
    position.reveal(n(2), n(2));
    position.reveal(n(3), n(1));
    let Inference::Forced { truth, support } = kernel.explain(&position, n(3))? else {
        return Err(Error::Incomplete);
    };
    let mut exp = position.clone();
    exp.mask(n(3));
    assert!(truth);
    assert_eq!(support, exp);
    let open = kernel.explain(&support, n(1))?;
    assert!(
        matches!(open, Inference::Open(first, second) if first.contains(n(1)) != second.contains(n(1)))
    );
    position.reveal(n(3), n(0));
    assert_eq!(kernel.explain(&position, n(3))?, Inference::Inconsistent);
    assert!(kernel.forced(&position)?.is_none());
    Ok(())
}

#[test]
fn dynamic_dig_recomputes_clues_without_leaking_pins() -> Result<(), Error> {
    let mut kernel = Kernel::compile(&[
        "1 { answer(0); answer(1) } 1. 1 { hidden(0); hidden(1) } 1. slot(1..3).",
        "parity(0) :- answer(X), hidden(X). parity(1) :- answer(X), hidden(Y), X != Y.",
        "value(1,H) :- hidden(H). value(3,A) :- answer(A).",
        "value(2,P) :- parity(P), active(3). value(2,10+P) :- parity(P), not active(3).",
    ])?;
    let mut seed = Position::default();
    seed.reveal(n(1), n(1));
    seed.reveal(n(3), n(0));
    let world = kernel.draw(&seed)?.ok_or(Error::Incomplete)?;
    let order = [n(3), n(1), n(2)];
    let mut position = kernel.dig(&world, &order)?.ok_or(Error::Incomplete)?;
    let mut exp = Position::default();
    exp.reveal(n(1), n(1));
    exp.reveal(n(2), n(11));
    assert_eq!(position, exp);
    assert_eq!(
        kernel.solve(&position)?,
        Solutions::Unique(world.answer().clone())
    );
    assert!(kernel.dig(&world, &[n(2)])?.is_none());
    position.remove(n(1));
    assert!(
        matches!(kernel.solve(&position)?, Solutions::Multiple(first, second) if first != second)
    );
    Ok(())
}

#[test]
fn statistics_tracks_solve_without_changing_next_query() -> Result<(), Error> {
    let mut kernel = Kernel::compile(&[
        "{ answer(1..3) }. slot(1..2).",
        "value(1,N) :- N = #count { C : answer(C) }.",
        "value(2,N) :- N = #count { C : answer(C), C <= 2 }.",
    ])?;
    assert!(matches!(kernel.statistics(), Err(Error::NotSolved)));

    let mut position = Position::default();
    position.reveal(n(1), n(2));
    assert!(matches!(
        kernel.solve(&position)?,
        Solutions::Multiple(first, second)
            if !first.terms().is_empty() && !second.terms().is_empty() && first != second
    ));

    let stats: mv_next_kernel::SolverStats = kernel.statistics()?;
    let ground_time: std::time::Duration = stats.ground_time;
    assert!(ground_time.as_secs_f64().is_finite());
    assert!(stats.atoms > 0.0 && stats.rules > 0.0);
    let counts: [f64; 4] = [stats.atoms, stats.rules, stats.conflicts, stats.choices];
    assert!(
        counts
            .into_iter()
            .all(|count| count.is_finite() && count >= 0.0)
    );

    let repeat = kernel.statistics()?;
    assert_eq!(repeat.ground_time, stats.ground_time);
    assert_eq!(repeat.atoms.to_bits(), stats.atoms.to_bits());
    assert_eq!(repeat.rules.to_bits(), stats.rules.to_bits());
    assert_eq!(repeat.conflicts.to_bits(), stats.conflicts.to_bits());
    assert_eq!(repeat.choices.to_bits(), stats.choices.to_bits());

    position.reveal(n(2), n(2));
    assert!(matches!(
        kernel.solve(&position)?,
        Solutions::Unique(answer)
            if answer.contains(n(1)) && answer.contains(n(2)) && answer.terms().len() == 2
    ));
    let after = kernel.statistics()?;
    assert!(after.atoms > 0.0 && after.rules > 0.0);
    let after_counts: [f64; 4] = [after.atoms, after.rules, after.conflicts, after.choices];
    assert!(
        after_counts
            .into_iter()
            .all(|count| count.is_finite() && count >= 0.0)
    );
    Ok(())
}

#[test]
fn unsupported_facts_fail_compile_and_conditional_fail_solve() -> Result<(), Error> {
    let err = Kernel::compile(&["{ answer(1) }. unsupported(b1, r_bad, incompatible_topology)."]);
    assert!(matches!(
        err,
        Err(Error::Unsupported(reasons))
            if reasons == ["unsupported(b1,r_bad,incompatible_topology)"]
    ));

    let mut kernel = Kernel::compile(&[
        "{ answer(1) }. slot(1). value(1, 0).",
        "unsupported(b1, c_dyn, needs_square) :- active(1).",
    ])?;
    assert!(matches!(
        kernel.solve(&Position::default())?,
        Solutions::Multiple(..)
    ));
    let mut active_pos = Position::default();
    active_pos.mask(n(1));
    assert!(matches!(
        kernel.solve(&active_pos),
        Err(Error::Unsupported(reasons))
            if reasons == ["unsupported(b1,c_dyn,needs_square)"]
    ));
    Ok(())
}
