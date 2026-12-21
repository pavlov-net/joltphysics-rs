//! Inventory of typed paths across the ABI. This checks signatures, not whether
//! a native value is non-null, initialized or valid for a particular call.

use super::{Abi, Generator};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write,
};

pub(super) struct Signature {
    name: String,
    args: Vec<String>,
    result: String,
    owned: bool,
}

impl Signature {
    pub(super) fn new(name: &str, args: &[Abi], result: &Abi) -> Self {
        Self {
            name: name.into(),
            args: args.iter().map(|a| a.rs.clone()).collect(),
            result: result.rs.clone(),
            owned: result.owned,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Handle<'a> {
    name: &'a str,
    mutable: bool,
}

type Handles<'a> = BTreeSet<Handle<'a>>;

fn pointer(ty: &str) -> Option<Handle<'_>> {
    let (kind, name) = ty.split_once(' ')?;
    match kind {
        "*mut" | "*const" => Some(Handle {
            name,
            mutable: kind == "*mut",
        }),
        _ => None,
    }
}

struct Call<'a> {
    name: &'a str,
    inputs: Vec<Handle<'a>>,
    output: Option<Handle<'a>>,
    receiver: Option<Handle<'a>>,
    scalar_read: bool,
}

// A method that returns its own receiver, or two getters that return each
// other's opaque types, cannot bootstrap a handle without a separate source.
fn reachable<'a>(calls: &[Call<'a>], mut found: Handles<'a>) -> Handles<'a> {
    loop {
        let before = found.len();
        for call in calls {
            if let Some(result) = call.output
                && !found.contains(&result)
                && call.inputs.iter().all(|arg| found.contains(arg))
            {
                found.insert(result);
                found.insert(Handle {
                    mutable: false,
                    ..result
                });
            }
        }
        if found.len() == before {
            return found;
        }
    }
}

// Follow getters and upcasts back from typed scalar or buffer reads. A const
// result needs a const accessor, while a mutable one can use either.
fn readable<'a>(calls: &[Call<'a>], available: &Handles<'a>) -> Handles<'a> {
    let mut found = Handles::new();
    loop {
        let before = found.len();
        for call in calls {
            if let Some(receiver) = call.receiver
                && !found.contains(&receiver)
                && (call.scalar_read || call.output.is_some_and(|r| found.contains(&r)))
                && call
                    .inputs
                    .iter()
                    .skip(1)
                    .all(|arg| available.contains(arg))
            {
                found.insert(receiver);
                found.insert(Handle {
                    mutable: true,
                    ..receiver
                });
            }
        }
        if found.len() == before {
            return found;
        }
    }
}

#[derive(Default)]
struct Row<'a> {
    outputs: usize,
    inputs: usize,
    owned: usize,
    read: bool,
    producer: Option<&'a str>,
    consumer: Option<&'a str>,
    blocked_by: BTreeSet<&'a str>,
}

pub(super) fn audit(g: &Generator<'_>) -> String {
    let canonical = |name| g.abi_aliases.get(name).map_or(name, String::as_str);
    let delete: BTreeSet<_> = g
        .deletable
        .iter()
        .map(|ty| canonical(ty.as_str()))
        .collect();
    // Concrete collector implementations are emitted separately from the scanned records.
    let mut rows: BTreeMap<_, Row> = g
        .types
        .keys()
        .map(String::as_str)
        .chain(delete.iter().copied())
        .map(|ty| (ty, Row::default()))
        .collect();
    let types: BTreeSet<_> = rows.keys().copied().collect();
    let handle = |ty| {
        let mut h = pointer(ty)?;
        h.name = canonical(h.name);
        types.contains(h.name).then_some(h)
    };

    let mut calls = Vec::new();
    for sig in &g.signatures {
        let output = handle(sig.result.as_str());
        if sig.owned {
            assert!(
                output.is_some_and(|h| h.mutable && delete.contains(h.name)),
                "{} returns owned {} without a corresponding Delete implementation",
                sig.name,
                sig.result
            );
            rows.get_mut(output.unwrap().name).unwrap().owned += 1;
        }

        let first = sig.args.first().and_then(|s| pointer(s));
        let member = first.and_then(|h| sig.name.strip_prefix(h.name)?.strip_prefix('_'));
        if matches!(
            member,
            Some("at" | "delete" | "AddRef" | "Release" | "GetRefCount")
        ) {
            continue;
        }

        let receiver = member.and_then(|_| handle(sig.args[0].as_str()));
        let inputs = sig
            .args
            .iter()
            .filter_map(|arg| handle(arg.as_str()))
            .collect();
        let scalar_read = sig.name.ends_with("_into")
            || (output.is_none() && sig.result != "()" && !sig.result.ends_with("::c_void"));
        calls.push(Call {
            name: &sig.name,
            inputs,
            output,
            receiver,
            scalar_read,
        });
    }

    let direct = reachable(&calls, Handles::new());
    let mut supplied = direct.clone();
    for abi in &g.callback_args {
        if let Some(h) = handle(abi.rs.as_str()) {
            supplied.insert(h);
            supplied.insert(Handle {
                mutable: false,
                ..h
            });
        }
    }
    let available = reachable(&calls, supplied);
    let readers = readable(&calls, &available);
    for call in &calls {
        for arg in &call.inputs {
            let row = rows.get_mut(arg.name).unwrap();
            row.inputs += 1;
            row.consumer.get_or_insert(call.name);
        }
        if let Some(result) = call.output {
            let row = rows.get_mut(result.name).unwrap();
            row.outputs += 1;
            row.read |= readers.contains(&result);
            row.producer.get_or_insert(call.name);
            if !available.contains(&result) {
                row.blocked_by.extend(
                    call.inputs
                        .iter()
                        .filter(|a| !available.contains(a))
                        .map(|a| a.name),
                );
            }
        }
    }

    let mut tsv = String::from(
        "rust_type\tsource\taccess\tread_path\toutputs\tinputs\towned\tdelete\tblocked_by\texample_output\texample_input\n",
    );
    for (name, row) in rows {
        let shared = Handle {
            name,
            mutable: false,
        };
        let exclusive = Handle {
            mutable: true,
            ..shared
        };
        let source = if direct.contains(&shared) {
            "reachable"
        } else if available.contains(&shared) {
            "callback"
        } else if row.outputs > 0 {
            "blocked"
        } else if row.inputs > 0 {
            "external"
        } else {
            "unused"
        };
        let access = if available.contains(&exclusive) {
            "mutable"
        } else if available.contains(&shared) {
            "const"
        } else {
            "none"
        };
        let read = if row.outputs == 0 {
            "-"
        } else if row.read {
            "typed"
        } else {
            "opaque"
        };
        let missing = row.blocked_by.into_iter().collect::<Vec<_>>().join(",");
        writeln!(
            tsv,
            "{name}\t{source}\t{access}\t{read}\t{}\t{}\t{}\t{}\t{missing}\t{}\t{}",
            row.outputs,
            row.inputs,
            row.owned,
            delete.contains(name),
            row.producer.unwrap_or(""),
            row.consumer.unwrap_or("")
        )
        .unwrap();
    }
    tsv
}
