//! Stdio JSON CLI bridge for `mv-next-kernel`.

mod json;

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::{self, BufRead as _, Write as _};
use std::process::ExitCode;

use json::JsonValue;
use mv_next_kernel::{Error, Inference, Kernel, Position, Solutions, Term, parse_term};

#[derive(Debug)]
struct CliError {
    code: Option<&'static str>,
    message: String,
}

impl CliError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            code: None,
            message: message.into(),
        }
    }

    fn from_kernel(action: &str, err: &Error) -> Self {
        let code = matches!(err, Error::Unsupported(_)).then_some("unsupported");
        Self {
            code,
            message: format!("{action} failed: {err}"),
        }
    }
}

#[derive(Debug)]
struct LayoutCandidate {
    target: Term,
    if_true: Option<Term>,
    if_false: Option<Term>,
}

#[derive(Debug)]
enum Operation {
    Compile,
    Close,
    Solve {
        position: Position,
    },
    Forced {
        position: Position,
    },
    Explain {
        position: Position,
        target: Term,
    },
    Hints {
        position: Position,
        target_prefix: Option<String>,
        skip_targets: HashSet<String>,
        limit: Option<usize>,
    },
    Generate {
        seed: Position,
        layout: Vec<Term>,
        candidates: Vec<LayoutCandidate>,
        dig: bool,
    },
    Inspect,
}

#[derive(Debug)]
struct Request {
    source_files: Vec<String>,
    setup: String,
    solver_seed: Option<u32>,
    op: Operation,
}

fn main() -> ExitCode {
    match run_session() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            let _ = write_error(&err);
            ExitCode::FAILURE
        }
    }
}

fn write_error(err: &CliError) -> Result<(), CliError> {
    let mut map = BTreeMap::new();
    map.insert("ok".to_owned(), JsonValue::Bool(false));
    if let Some(code) = err.code {
        map.insert("code".to_owned(), str_val(code));
    }
    map.insert("error".to_owned(), JsonValue::String(err.message.clone()));
    write_json_line(&JsonValue::Object(map))
}

fn write_json_line(value: &JsonValue) -> Result<(), CliError> {
    let encoded = json::encode(value).map_err(|err| CliError::new(err.to_string()))?;
    let stdout = io::stdout();
    let mut handle = stdout.lock();
    handle
        .write_all(encoded.as_bytes())
        .and_then(|()| handle.write_all(b"\n"))
        .and_then(|()| handle.flush())
        .map_err(|err| CliError::new(format!("stdout write failed: {err}")))
}

fn compile_kernel(
    source_files: &[String],
    setup: &str,
    solver_seed: Option<u32>,
) -> Result<Kernel, CliError> {
    let mut owned_sources = Vec::with_capacity(source_files.len().saturating_add(1));
    for path in source_files {
        let text = fs::read_to_string(path)
            .map_err(|err| CliError::new(format!("failed to read '{path}': {err}")))?;
        owned_sources.push(text);
    }
    if !setup.is_empty() {
        owned_sources.push(setup.to_owned());
    }
    let refs: Vec<&str> = owned_sources.iter().map(String::as_str).collect();
    let result = solver_seed.map_or_else(
        || Kernel::compile(&refs),
        |seed| Kernel::compile_randomized(&refs, seed),
    );
    result.map_err(|err| CliError::from_kernel("compile", &err))
}

/// Serve one or more newline-delimited JSON requests reusing a single grounded Kernel.
///
/// A request carrying `source_files` or `setup` (or `op: "compile"`) replaces the
/// active session; subsequent requests omit them to reuse the grounded solver.
fn run_session() -> Result<(), CliError> {
    let stdin = io::stdin();
    let mut kernel: Option<Kernel> = None;
    let mut saw_any = false;

    for line_result in stdin.lock().lines() {
        let line = line_result.map_err(|err| CliError::new(format!("stdin read failed: {err}")))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        saw_any = true;
        let response = handle_line(trimmed, &mut kernel);
        match response {
            Ok(Some(value)) => write_json_line(&value)?,
            Ok(None) => {
                let mut ok = BTreeMap::new();
                ok.insert("ok".to_owned(), JsonValue::Bool(true));
                ok.insert("status".to_owned(), str_val("closed"));
                write_json_line(&JsonValue::Object(ok))?;
                return Ok(());
            }
            Err(err) => {
                write_error(&err)?;
                if kernel.is_none() {
                    return Err(err);
                }
            }
        }
    }

    if !saw_any {
        return Err(CliError::new("empty stdin request"));
    }
    Ok(())
}

fn handle_line(raw: &str, kernel: &mut Option<Kernel>) -> Result<Option<JsonValue>, CliError> {
    let root = json::parse(raw).map_err(|err| CliError::new(format!("invalid JSON: {err}")))?;
    let req = parse_request(root)?;
    if matches!(req.op, Operation::Close) {
        return Ok(None);
    }
    let has_program = !req.source_files.is_empty() || !req.setup.is_empty();
    if matches!(req.op, Operation::Compile) || has_program {
        *kernel = Some(compile_kernel(
            &req.source_files,
            &req.setup,
            req.solver_seed,
        )?);
    }
    let active = kernel.as_mut().ok_or_else(|| {
        CliError::new("no compiled kernel session; send compile or source_files first")
    })?;
    if matches!(req.op, Operation::Compile) {
        let mut out = BTreeMap::new();
        out.insert("ok".to_owned(), JsonValue::Bool(true));
        out.insert("status".to_owned(), str_val("compiled"));
        out.insert("slot_count".to_owned(), usize_val(active.slots().count()));
        out.insert(
            "target_count".to_owned(),
            usize_val(active.targets().count()),
        );
        return Ok(Some(JsonValue::Object(out)));
    }
    execute(active, req.op).map(Some)
}

fn execute(kernel: &mut Kernel, op: Operation) -> Result<JsonValue, CliError> {
    let mut out = BTreeMap::new();
    out.insert("ok".to_owned(), JsonValue::Bool(true));

    match op {
        Operation::Compile | Operation::Close => {}
        Operation::Solve { position } => exec_solve(kernel, &position, &mut out)?,
        Operation::Forced { position } => exec_forced(kernel, &position, &mut out)?,
        Operation::Explain { position, target } => {
            exec_explain(kernel, &position, target, &mut out)?;
        }
        Operation::Hints {
            position,
            target_prefix,
            skip_targets,
            limit,
        } => exec_hints(
            kernel,
            &position,
            target_prefix.as_deref(),
            &skip_targets,
            limit,
            &mut out,
        )?,
        Operation::Generate {
            seed,
            layout,
            candidates,
            dig,
        } => {
            exec_generate(kernel, &seed, &layout, &candidates, dig, &mut out)?;
        }
        Operation::Inspect => exec_inspect(kernel, &mut out),
    }

    if let Ok(stats) = kernel.statistics() {
        let mut st = BTreeMap::new();
        st.insert(
            "ground_ms".to_owned(),
            JsonValue::Float(stats.ground_time.as_secs_f64() * 1000.0),
        );
        st.insert(
            "solve_ms".to_owned(),
            JsonValue::Float(stats.solve_time.as_secs_f64() * 1000.0),
        );
        st.insert("atoms".to_owned(), JsonValue::Float(stats.atoms));
        st.insert("rules".to_owned(), JsonValue::Float(stats.rules));
        st.insert("choices".to_owned(), JsonValue::Float(stats.choices));
        st.insert("conflicts".to_owned(), JsonValue::Float(stats.conflicts));
        out.insert("stats".to_owned(), JsonValue::Object(st));
    }

    Ok(JsonValue::Object(out))
}

fn exec_solve(
    kernel: &mut Kernel,
    position: &Position,
    out: &mut BTreeMap<String, JsonValue>,
) -> Result<(), CliError> {
    let result = kernel
        .solve(position)
        .map_err(|err| CliError::from_kernel("solve", &err))?;
    match result {
        Solutions::Unsatisfiable => {
            out.insert("status".to_owned(), str_val("unsat"));
        }
        Solutions::Unique(answer) => {
            out.insert("status".to_owned(), str_val("unique"));
            out.insert("answer".to_owned(), terms_val(answer.terms()));
        }
        Solutions::Multiple(first, second) => {
            out.insert("status".to_owned(), str_val("multiple"));
            out.insert(
                "answers".to_owned(),
                JsonValue::Array(vec![terms_val(first.terms()), terms_val(second.terms())]),
            );
        }
        _ => return Err(CliError::new("unsupported solve outcome")),
    }
    Ok(())
}

fn exec_forced(
    kernel: &mut Kernel,
    position: &Position,
    out: &mut BTreeMap<String, JsonValue>,
) -> Result<(), CliError> {
    let result = kernel
        .forced(position)
        .map_err(|err| CliError::from_kernel("forced", &err))?;
    match result {
        None => {
            out.insert("status".to_owned(), str_val("unsat"));
        }
        Some(map) => {
            out.insert("status".to_owned(), str_val("ok"));
            let mut forced_map = BTreeMap::new();
            for (term, truth) in map {
                forced_map.insert(term.to_string(), JsonValue::Bool(truth));
            }
            out.insert("forced".to_owned(), JsonValue::Object(forced_map));
        }
    }
    Ok(())
}

fn exec_explain(
    kernel: &mut Kernel,
    position: &Position,
    target: Term,
    out: &mut BTreeMap<String, JsonValue>,
) -> Result<(), CliError> {
    let result = kernel
        .explain(position, target)
        .map_err(|err| CliError::from_kernel("explain", &err))?;
    match result {
        Inference::Inconsistent => {
            out.insert("status".to_owned(), str_val("inconsistent"));
        }
        Inference::Open(first, second) => {
            out.insert("status".to_owned(), str_val("open"));
            out.insert(
                "answers".to_owned(),
                JsonValue::Array(vec![terms_val(first.terms()), terms_val(second.terms())]),
            );
        }
        Inference::Forced { truth, support } => {
            out.insert("status".to_owned(), str_val("forced"));
            out.insert("truth".to_owned(), JsonValue::Bool(truth));
            out.insert("support".to_owned(), position_val(&support));
        }
        _ => return Err(CliError::new("unsupported explain outcome")),
    }
    Ok(())
}

fn exec_hints(
    kernel: &mut Kernel,
    position: &Position,
    target_prefix: Option<&str>,
    skip_targets: &HashSet<String>,
    limit: Option<usize>,
    out: &mut BTreeMap<String, JsonValue>,
) -> Result<(), CliError> {
    let Some(forced) = kernel
        .forced(position)
        .map_err(|err| CliError::from_kernel("forced", &err))?
    else {
        out.insert("status".to_owned(), str_val("unsat"));
        return Ok(());
    };
    let mut candidates: Vec<(Term, bool)> = forced
        .into_iter()
        .filter(|(term, _)| {
            let text = term.to_string();
            !skip_targets.contains(&text)
                && target_prefix.is_none_or(|prefix| text.starts_with(prefix))
        })
        .collect();
    candidates.sort_by_key(|(term, _)| term.to_string());
    let mut items = Vec::new();
    for (target, _) in candidates {
        let info = kernel
            .explain(position, target)
            .map_err(|err| CliError::from_kernel("explain", &err))?;
        if let Inference::Forced { truth, support } = info {
            let count = support
                .slots()
                .values()
                .filter(|reading| reading.is_some())
                .count();
            let mut entry = BTreeMap::new();
            entry.insert("target".to_owned(), str_val(&target.to_string()));
            entry.insert("truth".to_owned(), JsonValue::Bool(truth));
            entry.insert("support".to_owned(), position_val(&support));
            entry.insert("revealed_count".to_owned(), usize_val(count));
            items.push((count, target.to_string(), JsonValue::Object(entry)));
        }
    }
    items.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    if let Some(max_items) = limit {
        items.truncate(max_items);
    }
    out.insert("status".to_owned(), str_val("ok"));
    out.insert(
        "hints".to_owned(),
        JsonValue::Array(items.into_iter().map(|(_, _, val)| val).collect()),
    );
    Ok(())
}

fn exec_generate(
    kernel: &mut Kernel,
    seed: &Position,
    layout: &[Term],
    candidates: &[LayoutCandidate],
    dig: bool,
    out: &mut BTreeMap<String, JsonValue>,
) -> Result<(), CliError> {
    let Some(world) = kernel
        .draw(seed)
        .map_err(|err| CliError::from_kernel("draw", &err))?
    else {
        out.insert("status".to_owned(), str_val("unsat"));
        return Ok(());
    };
    let resolved_layout: Vec<Term> = if candidates.is_empty() {
        layout.to_vec()
    } else {
        candidates
            .iter()
            .filter_map(|cand| {
                if world.answer().contains(cand.target) {
                    cand.if_true
                } else {
                    cand.if_false
                }
            })
            .collect()
    };
    let full = kernel
        .observe(&world, &resolved_layout)
        .map_err(|err| CliError::from_kernel("observe", &err))?
        .ok_or_else(|| CliError::new("world does not support requested layout"))?;
    let puzzle = if dig {
        kernel
            .dig(&world, &resolved_layout)
            .map_err(|err| CliError::from_kernel("dig", &err))?
            .ok_or_else(|| CliError::new("layout does not uniquely determine answer"))?
    } else {
        full.clone()
    };
    out.insert("status".to_owned(), str_val("ok"));
    out.insert("answer".to_owned(), terms_val(world.answer().terms()));
    out.insert("hidden".to_owned(), terms_val(world.hidden()));
    out.insert("full".to_owned(), position_val(&full));
    out.insert("puzzle".to_owned(), position_val(&puzzle));
    Ok(())
}

fn exec_inspect(kernel: &Kernel, out: &mut BTreeMap<String, JsonValue>) {
    let mut slots: Vec<String> = kernel.slots().map(|t| t.to_string()).collect();
    slots.sort();
    let mut targets: Vec<String> = kernel.targets().map(|t| t.to_string()).collect();
    targets.sort();
    out.insert("status".to_owned(), str_val("ok"));
    out.insert(
        "slots".to_owned(),
        JsonValue::Array(slots.into_iter().map(JsonValue::String).collect()),
    );
    out.insert(
        "targets".to_owned(),
        JsonValue::Array(targets.into_iter().map(JsonValue::String).collect()),
    );
}

fn parse_request(root: JsonValue) -> Result<Request, CliError> {
    let JsonValue::Object(mut obj) = root else {
        return Err(CliError::new("request root must be a JSON object"));
    };
    let op_name = take_required_str(&mut obj, "op")?;
    let source_files = take_string_array(&mut obj, "source_files")?;
    let setup = take_optional_str(&mut obj, "setup")?.unwrap_or_default();
    let solver_seed = take_optional_u32(&mut obj, "solver_seed")?;

    let op = match op_name.as_str() {
        "compile" => Operation::Compile,
        "close" => Operation::Close,
        "solve" => Operation::Solve {
            position: take_position(&mut obj, "position")?,
        },
        "forced" => Operation::Forced {
            position: take_position(&mut obj, "position")?,
        },
        "explain" => Operation::Explain {
            position: take_position(&mut obj, "position")?,
            target: parse_clingo_term(&take_required_str(&mut obj, "target")?)?,
        },
        "hints" => Operation::Hints {
            position: take_position(&mut obj, "position")?,
            target_prefix: take_optional_str(&mut obj, "target_prefix")?,
            skip_targets: take_string_array(&mut obj, "skip_targets")?
                .into_iter()
                .collect(),
            limit: take_optional_usize(&mut obj, "limit")?,
        },
        "generate" => Operation::Generate {
            seed: take_position(&mut obj, "seed")?,
            layout: take_term_array(&mut obj, "layout")?,
            candidates: take_layout_candidates(&mut obj, "layout_candidates")?,
            dig: take_optional_bool(&mut obj, "dig")?.unwrap_or(true),
        },
        "inspect" => Operation::Inspect,
        other => return Err(CliError::new(format!("unknown op: {other}"))),
    };

    Ok(Request {
        source_files,
        setup,
        solver_seed,
        op,
    })
}

fn take_required_str(obj: &mut BTreeMap<String, JsonValue>, key: &str) -> Result<String, CliError> {
    take_optional_str(obj, key)?.ok_or_else(|| CliError::new(format!("missing field '{key}'")))
}

fn take_optional_str(
    obj: &mut BTreeMap<String, JsonValue>,
    key: &str,
) -> Result<Option<String>, CliError> {
    match obj.remove(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::String(s)) => Ok(Some(s)),
        Some(_) => Err(CliError::new(format!("field '{key}' must be a string"))),
    }
}

fn take_optional_bool(
    obj: &mut BTreeMap<String, JsonValue>,
    key: &str,
) -> Result<Option<bool>, CliError> {
    match obj.remove(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::Bool(b)) => Ok(Some(b)),
        Some(_) => Err(CliError::new(format!("field '{key}' must be a boolean"))),
    }
}

fn take_optional_u32(
    obj: &mut BTreeMap<String, JsonValue>,
    key: &str,
) -> Result<Option<u32>, CliError> {
    match obj.remove(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::Int(n)) if n >= 0 => u32::try_from(n)
            .map(Some)
            .map_err(|_| CliError::new(format!("field '{key}' exceeds u32 range"))),
        Some(_) => Err(CliError::new(format!(
            "field '{key}' must be a non-negative integer"
        ))),
    }
}

fn take_optional_usize(
    obj: &mut BTreeMap<String, JsonValue>,
    key: &str,
) -> Result<Option<usize>, CliError> {
    match obj.remove(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::Int(n)) if n >= 0 => usize::try_from(n)
            .map(Some)
            .map_err(|_| CliError::new(format!("field '{key}' exceeds usize range"))),
        Some(_) => Err(CliError::new(format!(
            "field '{key}' must be a non-negative integer"
        ))),
    }
}

fn take_string_array(
    obj: &mut BTreeMap<String, JsonValue>,
    key: &str,
) -> Result<Vec<String>, CliError> {
    match obj.remove(key) {
        None | Some(JsonValue::Null) => Ok(Vec::new()),
        Some(JsonValue::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    JsonValue::String(s) => out.push(s),
                    _ => return Err(CliError::new(format!("'{key}' entries must be strings"))),
                }
            }
            Ok(out)
        }
        Some(_) => Err(CliError::new(format!("field '{key}' must be an array"))),
    }
}

fn take_term_array(
    obj: &mut BTreeMap<String, JsonValue>,
    key: &str,
) -> Result<Vec<Term>, CliError> {
    let raw = take_string_array(obj, key)?;
    raw.into_iter().map(|s| parse_clingo_term(&s)).collect()
}

fn take_position(obj: &mut BTreeMap<String, JsonValue>, key: &str) -> Result<Position, CliError> {
    let mut pos = Position::default();
    match obj.remove(key) {
        None | Some(JsonValue::Null) => Ok(pos),
        Some(JsonValue::Array(items)) => {
            for item in items {
                let JsonValue::Object(mut entry) = item else {
                    return Err(CliError::new(format!(
                        "'{key}' entries must be JSON objects"
                    )));
                };
                let slot = parse_clingo_term(&take_required_str(&mut entry, "slot")?)?;
                match take_optional_str(&mut entry, "reading")? {
                    Some(text) => pos.reveal(slot, parse_clingo_term(&text)?),
                    None => pos.mask(slot),
                }
            }
            Ok(pos)
        }
        Some(_) => Err(CliError::new(format!("field '{key}' must be an array"))),
    }
}

fn take_layout_candidates(
    obj: &mut BTreeMap<String, JsonValue>,
    key: &str,
) -> Result<Vec<LayoutCandidate>, CliError> {
    match obj.remove(key) {
        None | Some(JsonValue::Null) => Ok(Vec::new()),
        Some(JsonValue::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let JsonValue::Object(mut entry) = item else {
                    return Err(CliError::new(format!(
                        "'{key}' entries must be JSON objects"
                    )));
                };
                let target = parse_clingo_term(&take_required_str(&mut entry, "target")?)?;
                let if_true = take_optional_str(&mut entry, "if_true")?
                    .map(|s| parse_clingo_term(&s))
                    .transpose()?;
                let if_false = take_optional_str(&mut entry, "if_false")?
                    .map(|s| parse_clingo_term(&s))
                    .transpose()?;
                out.push(LayoutCandidate {
                    target,
                    if_true,
                    if_false,
                });
            }
            Ok(out)
        }
        Some(_) => Err(CliError::new(format!("field '{key}' must be an array"))),
    }
}

fn parse_clingo_term(text: &str) -> Result<Term, CliError> {
    parse_term(text).map_err(|err| CliError::new(format!("invalid term '{text}': {err}")))
}

fn str_val(text: &str) -> JsonValue {
    JsonValue::String(text.to_owned())
}

fn usize_val(n: usize) -> JsonValue {
    i64::try_from(n).map_or_else(|_| JsonValue::String(n.to_string()), JsonValue::Int)
}

fn terms_val(terms: &HashSet<Term>) -> JsonValue {
    let mut sorted: Vec<String> = terms.iter().map(ToString::to_string).collect();
    sorted.sort();
    JsonValue::Array(sorted.into_iter().map(JsonValue::String).collect())
}

fn position_val(pos: &Position) -> JsonValue {
    let mut entries: Vec<(String, Option<String>)> = pos
        .slots()
        .iter()
        .map(|(slot, reading)| (slot.to_string(), reading.map(|t| t.to_string())))
        .collect();
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    JsonValue::Array(
        entries
            .into_iter()
            .map(|(slot, reading)| {
                let mut item = BTreeMap::new();
                item.insert("slot".to_owned(), JsonValue::String(slot));
                item.insert(
                    "reading".to_owned(),
                    reading.map_or(JsonValue::Null, JsonValue::String),
                );
                JsonValue::Object(item)
            })
            .collect(),
    )
}
