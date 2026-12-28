//! Python 3.12.16 `argparse` for parsers made of single (`nargs=None`) positionals and options that are either
//! zero-argument (`-h/--help`, `store_true`) or `store` actions taking a fixed number of arguments (`nargs=None` or
//! an integer), with `allow_abbrev=True` and no option string that looks like a negative number, as `parse_args` or
//! `parse_known_args`. The help texts are supplied verbatim (they come from the pinned parsers; argparse wraps them by
//! terminal width, the replicated texts are those of an 80-column terminal); `wrap_usage` replicates the usage
//! wrapping of `HelpFormatter._format_usage`. Type conversion and `choices` checks are the caller's `check`
//! callback, run at `take_action` time in command-line order.

/// A parser description.
pub struct Parser<'a> {
    pub prog: &'a str,
    pub usage: &'a str,
    pub help: &'a str,
    /// Positional metavars in order (for the "required" error).
    pub positionals: &'a [&'a str],
    /// Zero-argument options: option strings (e.g. `["-h", "--help"]`); index 0 must be the help action.
    pub options: &'a [&'a [&'a str]],
    pub known: bool,
    /// Arguments taken by each option (0 = no argument, 1 = `nargs=None`, n = `nargs=n`, `OPTIONAL` = `nargs='?'`);
    /// empty = all 0.
    pub nargs: &'a [usize],
    /// `_get_values` of a store option: `Err(Arg(msg))` is an `ArgumentError` (`argument NAME: msg`), `Err(Exc(e))`
    /// an exception argparse does not catch (e.g. `OverflowError` from `np.int64`).
    pub check: Option<&'a dyn Fn(usize, &[String]) -> Result<(), CheckErr>>,
    /// Indices of `required=True` options. `_parse_known_args` lists the unseen required actions in registration
    /// order; this port lists the missing positionals first, then the missing required options, which is that
    /// order for parsers that register their positionals before any required option.
    pub required: &'a [usize],
}

/// Error from a `check` callback.
pub enum CheckErr { Arg(String), Exc(String) }

/// `parse_ex` failure: an exit (help or `parser.error`) or an uncaught exception (`Type: message`).
pub enum ParseErr { Exit(Exit), Exception(String) }

/// `HelpFormatter._format_usage` for a usage too long for the line: `usage: ` + prog + the optional and positional
/// usage parts (as `part_regexp` splits them), wrapped by `get_lines` at `text_width` (terminal columns - 2).
/// Returns `usage: ...\n`.
pub fn wrap_usage(prog: &str, opt_parts: &[&str], pos_parts: &[&str], text_width: usize) -> String {
    let prefix = "usage: ";
    let len = |s: &str| s.chars().count();
    let all: Vec<&str> = std::iter::once(prog).chain(opt_parts.iter().copied()).chain(pos_parts.iter().copied()).collect();
    let usage = all.iter().filter(|s| !s.is_empty()).copied().collect::<Vec<_>>().join(" ");
    if len(prefix) + len(&usage) <= text_width { return format!("{prefix}{usage}\n"); }
    let get_lines = |parts: &[&str], indent: &str, prefix: Option<&str>| -> Vec<String> {
        let mut lines = vec![]; let mut line: Vec<&str> = vec![];
        let indent_length = len(indent) as i64;
        let mut line_len = match prefix { Some(p) => len(p) as i64 - 1, None => indent_length - 1 };
        for part in parts {
            if line_len + 1 + len(part) as i64 > text_width as i64 && !line.is_empty() {
                lines.push(format!("{indent}{}", line.join(" ")));
                line.clear(); line_len = indent_length - 1;
            }
            line.push(part);
            line_len += len(part) as i64 + 1;
        }
        if !line.is_empty() { lines.push(format!("{indent}{}", line.join(" "))); }
        if prefix.is_some() { lines[0] = lines[0].chars().skip(len(indent)).collect(); }
        lines
    };
    let lines: Vec<String> = if (len(prefix) + len(prog)) as f64 <= 0.75 * text_width as f64 {
        let indent = " ".repeat(len(prefix) + len(prog) + 1);
        if !opt_parts.is_empty() {
            let mut parts = vec![prog]; parts.extend_from_slice(opt_parts);
            let mut l = get_lines(&parts, &indent, Some(prefix)); l.extend(get_lines(pos_parts, &indent, None)); l
        } else if !pos_parts.is_empty() {
            let mut parts = vec![prog]; parts.extend_from_slice(pos_parts);
            get_lines(&parts, &indent, Some(prefix))
        } else { vec![prog.to_string()] }
    } else {
        let indent = " ".repeat(len(prefix));
        let parts: Vec<&str> = opt_parts.iter().chain(pos_parts.iter()).copied().collect();
        let mut l = get_lines(&parts, &indent, None);
        if l.len() > 1 { l = get_lines(opt_parts, &indent, None); l.extend(get_lines(pos_parts, &indent, None)); }
        let mut out = vec![prog.to_string()]; out.extend(l); out
    };
    format!("{prefix}{}\n", lines.join("\n"))
}

/// Parsed values: positionals, which options were given (by index), and the extras (`parse_known_args`).
#[derive(Debug, Default)]
pub struct Parsed { pub positionals: Vec<String>, pub given: Vec<bool>, pub extras: Vec<String>,
                    /// Arguments of the last occurrence of each store option (`nargs='?'` without one: empty).
                    pub values: Vec<Option<Vec<String>>>,
                    /// Options in the order of their first `take_action` (namespace insertion order of new dests).
                    pub order: Vec<usize>,
                    /// The arguments taken by each consumed positional (`parse_raw_pos`; one each otherwise).
                    pub pos_values: Vec<Vec<String>> }

/// The `nargs` of a positional: None (`(-*A-*)`), '+' (`(-*A[A-]*)`) or PARSER, a subcommand (`(-*A[-AO]*)`).
/// A '+' or PARSER positional must be the last one (the greedy match then needs no backtracking).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PosNargs { One, Plus, Parser }

/// `nargs='?'` (`OPTIONAL`): one argument if the next string is an argument, else none (the const is used).
pub const OPTIONAL: usize = usize::MAX;

/// What `parse_*` does instead of returning: exit code, stdout, stderr (help: 0; errors: 2).
pub type Exit = (i32, String, String);

/// `_parse_optional` result: positional, or the option tuples `(option index, option string, sep, explicit_arg)`
/// (empty = unknown optional; more than one = ambiguous, raised when consumed).
enum Tok { Pos, Opts(Vec<(Option<usize>, String, Option<String>, Option<String>)>) }

impl<'a> Parser<'a> {
    fn nargs(&self, k: usize) -> usize { self.nargs.get(k).copied().unwrap_or(0) }
    fn error(&self, msg: &str) -> Exit { (2, String::new(), format!("{}{}: error: {msg}\n", self.usage, self.prog)) }
    fn name(&self, k: usize) -> String { self.options[k].join("/") }
    fn lookup(&self, s: &str) -> Option<usize> { self.options.iter().position(|o| o.contains(&s)) }
    /// All option strings in registration order (`_option_string_actions`).
    fn strings(&self) -> Vec<(usize, &'a str)> { self.options.iter().enumerate().flat_map(|(k, o)| o.iter().map(move |s| (k, *s))).collect() }

    fn parse_optional(&self, arg: &str) -> Tok {
        if arg.is_empty() || !arg.starts_with('-') { return Tok::Pos; }
        if let Some(k) = self.lookup(arg) { return Tok::Opts(vec![(Some(k), arg.to_string(), None, None)]); }
        if arg.len() == 1 { return Tok::Pos; }
        if let Some((o, x)) = arg.split_once('=') {
            if let Some(k) = self.lookup(o) { return Tok::Opts(vec![(Some(k), o.to_string(), Some("=".into()), Some(x.to_string()))]); }
        }
        let (prefix, sep, explicit) = match arg.split_once('=') { Some((a, b)) => (a, Some("=".to_string()), Some(b.to_string())), None => (arg, None, None) };
        let mut tuples = vec![];
        if arg.as_bytes()[1] == b'-' {
            for (k, s) in self.strings() { if s.starts_with(prefix) { tuples.push((Some(k), s.to_string(), sep.clone(), explicit.clone())); } }
        } else {
            let (short, short_explicit) = arg.split_at(arg.char_indices().nth(2).map_or(arg.len(), |x| x.0));
            for (k, s) in self.strings() {
                if s == short { tuples.push((Some(k), s.to_string(), Some(String::new()), Some(short_explicit.to_string()))); }
                else if s.starts_with(prefix) { tuples.push((Some(k), s.to_string(), sep.clone(), explicit.clone())); }
            }
        }
        if !tuples.is_empty() { return Tok::Opts(tuples); }
        let t = &arg[1..];
        let digits = |x: &str| !x.is_empty() && x.bytes().all(|c| c.is_ascii_digit());
        if digits(t) || t.split_once('.').is_some_and(|(a, b)| (a.is_empty() || digits(a)) && digits(b)) { return Tok::Pos; }
        if arg.contains(' ') { return Tok::Pos; }
        Tok::Opts(vec![(None, arg.to_string(), None, None)])
    }

    /// `parse_args(argv)` / `parse_known_args(argv)`: Python 3.12.16 `_parse_known_args` for this parser shape —
    /// the pattern string ('O' optional, 'A' argument, '-' the first '--', 'A' for everything after it), the
    /// alternation of `consume_positionals` (`_match_arguments_partial` with `(-*A-*)` per positional, removing the
    /// first '--' from a match that contains it) and `consume_optional`, and the final positional pass.
    pub fn parse(&self, argv: &[String]) -> Result<Parsed, Exit> {
        self.parse_ex(argv).map_err(|e| match e { ParseErr::Exit(x) => x, ParseErr::Exception(s) => panic!("uncaught exception without a check: {s}") })
    }

    /// `parse` with the `check` callback's uncaught exceptions.
    pub fn parse_ex(&self, argv: &[String]) -> Result<Parsed, ParseErr> {
        let (p, missing) = self.parse_raw(argv)?;
        if !missing.is_empty() {
            return Err(ParseErr::Exit(self.error(&format!("the following arguments are required: {}", missing.join(", ")))));
        }
        if !self.known && !p.extras.is_empty() { return Err(ParseErr::Exit(self.error(&format!("unrecognized arguments: {}", p.extras.join(" "))))); }
        Ok(p)
    }

    /// `_parse_known_args` up to its final loop over the actions: the parsed values and the names of the missing
    /// required arguments, without raising the "required" error (the caller converts unseen string defaults
    /// first, as that loop does) nor the `parse_args` "unrecognized arguments" error.
    pub fn parse_raw(&self, argv: &[String]) -> Result<(Parsed, Vec<String>), ParseErr> {
        self.parse_raw_with(argv, None)
    }

    /// `parse_ex` with a type conversion for the positionals (`pos_check(positional index, value)`), run when
    /// `consume_positionals` takes each one (argparse's `take_action` order, interleaved with the options).
    pub fn parse_ex_with(&self, argv: &[String], pos_check: Option<&dyn Fn(usize, &str) -> Result<(), CheckErr>>)
                         -> Result<Parsed, ParseErr> {
        let (p, missing) = self.parse_raw_with(argv, pos_check)?;
        if !missing.is_empty() {
            return Err(ParseErr::Exit(self.error(&format!("the following arguments are required: {}", missing.join(", ")))));
        }
        if !self.known && !p.extras.is_empty() { return Err(ParseErr::Exit(self.error(&format!("unrecognized arguments: {}", p.extras.join(" "))))); }
        Ok(p)
    }

    /// `parse_raw` with the optional positional conversion of `parse_ex_with`.
    pub fn parse_raw_with(&self, argv: &[String], pos_check: Option<&dyn Fn(usize, &str) -> Result<(), CheckErr>>)
                          -> Result<(Parsed, Vec<String>), ParseErr> {
        self.parse_raw_pos(argv, &[], pos_check)
    }

    /// `parse_raw_with` with the positionals' `nargs` (`pos_nargs[k]`, `One` when absent). `pos_check` sees the
    /// first argument of a '+' or PARSER positional (the PARSER `choices` check is on `value[0]`; a '+' positional
    /// converts every argument, and this port's callers convert nothing that can fail there).
    pub fn parse_raw_pos(&self, argv: &[String], pos_nargs: &[PosNargs], pos_check: Option<&dyn Fn(usize, &str) -> Result<(), CheckErr>>)
                          -> Result<(Parsed, Vec<String>), ParseErr> {
        let kind = |k: usize| pos_nargs.get(k).copied().unwrap_or(PosNargs::One);
        assert!((0..self.positionals.len()).all(|k| kind(k) == PosNargs::One || k + 1 == self.positionals.len()),
                "a '+' or PARSER positional must be the last");
        let err = |e: Exit| ParseErr::Exit(e);
        let n = argv.len();
        let mut pattern: Vec<u8> = Vec::with_capacity(n);
        let mut opts: Vec<Option<Vec<(Option<usize>, String, Option<String>, Option<String>)>>> = vec![None; n];
        let mut after = false;
        for (i, a) in argv.iter().enumerate() {
            if after { pattern.push(b'A'); continue; }
            if a == "--" { pattern.push(b'-'); after = true; continue; }
            match self.parse_optional(a) { Tok::Pos => pattern.push(b'A'), Tok::Opts(v) => { pattern.push(b'O'); opts[i] = Some(v); } }
        }
        let mut p = Parsed { given: vec![false; self.options.len()], values: vec![None; self.options.len()], ..Default::default() };
        let mut remaining = self.positionals.len();
        // consume_positionals: returns the new start index
        let consume_pos = |start: usize, p: &mut Parsed, remaining: &mut usize| -> Result<usize, ParseErr> {
            let sel = &pattern[start..];
            // regex (-*A-*){i} at the start of sel, greedy, for i = remaining..1
            let done = self.positionals.len() - *remaining;
            for i in (1..=*remaining).rev() {
                let mut groups = vec![]; let mut k = 0usize; let mut ok = true;
                for g in 0..i {
                    let s0 = k;
                    while k < sel.len() && sel[k] == b'-' { k += 1; }
                    if k < sel.len() && sel[k] == b'A' { k += 1; } else { ok = false; break; }
                    // trailing -* (greedy; later groups still need their A, and '-' never precedes an 'A' needed
                    // by an earlier group, so greedy consumption is what the backtracking regex settles on)
                    match kind(done + g) {
                        PosNargs::One => while k < sel.len() && sel[k] == b'-' { k += 1; },
                        PosNargs::Plus => while k < sel.len() && matches!(sel[k], b'A' | b'-') { k += 1; },
                        PosNargs::Parser => k = sel.len(),
                    }
                    groups.push(k - s0);
                }
                if !ok { continue; }
                let mut counts = groups;
                if k < sel.len() && sel[k] == b'O' { while counts.last() == Some(&0) { counts.pop(); } }
                let mut idx = start;
                for c in counts.iter() {
                    let mut args: Vec<String> = argv[idx..idx + c].to_vec();
                    if kind(p.positionals.len()) == PosNargs::Parser {
                        if pattern[idx] == b'-' { args.remove(0); }
                    } else if pattern[idx..idx + c].contains(&b'-') { if let Some(j) = args.iter().position(|x| x == "--") { args.remove(j); } }
                    idx += c;
                    p.pos_values.push(args.clone());
                    let value = args.into_iter().next().unwrap_or_default();
                    if let Some(check) = pos_check {
                        let k = p.positionals.len();
                        match check(k, &value) {
                            Ok(()) => {}
                            Err(CheckErr::Arg(m)) => return Err(ParseErr::Exit(self.error(&format!("argument {}: {m}", self.positionals[k])))),
                            Err(CheckErr::Exc(e)) => return Err(ParseErr::Exception(e)),
                        }
                    }
                    p.positionals.push(value);
                }
                *remaining -= counts.len();
                return Ok(idx);
            }
            Ok(start)
        };
        let opt_idx: Vec<usize> = (0..n).filter(|&i| opts[i].is_some()).collect();
        let max_opt = opt_idx.last().copied();
        let mut start = 0usize;
        if let Some(max_opt) = max_opt {
            while start <= max_opt {
                let next = (start..=max_opt).find(|i| opts[*i].is_some()).unwrap_or(max_opt + 1);
                if start != next {
                    let end = consume_pos(start, &mut p, &mut remaining)?;
                    if end > start { start = end; continue; }
                    start = end;
                }
                if opts[start].is_none() {
                    p.extras.extend(argv[start..next].iter().cloned());
                    start = next;
                }
                // consume_optional(start)
                let a = &argv[start];
                let tuples = opts[start].clone().unwrap();
                if tuples.len() > 1 {
                    let m: Vec<&str> = tuples.iter().map(|t| t.1.as_str()).collect();
                    return Err(err(self.error(&format!("ambiguous option: {a} could match {}", m.join(", ")))));
                }
                let (mut action, mut option_string, mut sep, mut explicit) = tuples.into_iter().next().unwrap();
                let mut queued: Vec<(usize, Vec<String>)> = vec![];
                let expected = |k: usize| -> Exit {
                    let nk = self.nargs(k);
                    let m = if nk == 1 { "expected one argument".to_string() } else { format!("expected {nk} arguments") };
                    self.error(&format!("argument {}: {m}", self.name(k)))
                };
                let mut stop = start + 1;
                loop {
                    let Some(k) = action else { p.extras.push(a.clone()); break };
                    let nk = self.nargs(k);
                    let Some(x) = explicit.clone() else {
                        // match_argument(action, arg_strings_pattern[start + 1:]): '([A])' for nargs None (nk 1) and,
                        // CPython 3.12.16, '([AO]{N})' for an integer nargs N >= 2, so option-like strings are taken
                        // as values (`-w -inf 1`). An explicit nargs=1 ('([AO]{1})') is not distinguished from None.
                        let sel = &pattern[start + 1..];
                        if nk == OPTIONAL {
                            // '(A?)'
                            let c = usize::from(sel.first() == Some(&b'A'));
                            queued.push((k, argv[start + 1..start + 1 + c].to_vec()));
                            stop = start + 1 + c;
                            break
                        }
                        let ok = |c: u8| c == b'A' || (nk >= 2 && c == b'O');
                        if sel.len() < nk || sel[..nk].iter().any(|&c| !ok(c)) { return Err(err(expected(k))); }
                        queued.push((k, argv[start + 1..start + 1 + nk].to_vec()));
                        stop = start + 1 + nk;
                        break
                    };
                    // arg_count = match_argument(action, 'A')
                    let arg_count = match nk { 0 => 0, 1 | OPTIONAL => 1, _ => return Err(err(expected(k))) };
                    if arg_count == 0 && !option_string[1..].starts_with('-') && !x.is_empty() {
                        if sep.as_deref().is_some_and(|s| !s.is_empty()) || x.starts_with('-') {
                            return Err(err(self.error(&format!("argument {}: ignored explicit argument {}", self.name(k), crate::dap_models::py_repr_str(&x)))));
                        }
                        queued.push((k, vec![]));
                        let first: String = x.chars().next().unwrap().to_string();
                        option_string = format!("-{first}");
                        if let Some(j) = self.lookup(&option_string) {
                            action = Some(j);
                            let tail = &x[first.len()..];
                            if tail.is_empty() { sep = None; explicit = None; }
                            else if let Some(t) = tail.strip_prefix('=') { sep = Some("=".into()); explicit = Some(t.to_string()); }
                            else { sep = Some(String::new()); explicit = Some(tail.to_string()); }
                        } else { p.extras.push(format!("-{x}")); break; }
                    } else if arg_count == 1 {
                        queued.push((k, vec![x]));
                        break
                    } else {
                        return Err(err(self.error(&format!("argument {}: ignored explicit argument {}", self.name(k), crate::dap_models::py_repr_str(&x)))));
                    }
                }
                for (k, args) in queued {
                    if k == 0 { return Err(err((0, self.help.to_string(), String::new()))); }
                    if !p.given[k] { p.order.push(k); }
                    if self.nargs(k) > 0 {
                        if let Some(check) = self.check.filter(|_| !(self.nargs(k) == OPTIONAL && args.is_empty())) {
                            match check(k, &args) {
                                Ok(()) => {}
                                Err(CheckErr::Arg(m)) => return Err(err(self.error(&format!("argument {}: {m}", self.name(k))))),
                                Err(CheckErr::Exc(e)) => return Err(ParseErr::Exception(e)),
                            }
                        }
                        p.values[k] = Some(args);
                    }
                    p.given[k] = true;
                }
                start = stop;
            }
        }
        let stop = consume_pos(start, &mut p, &mut remaining)?;
        p.extras.extend(argv[stop..].iter().cloned());
        let mut missing: Vec<String> = self.positionals[self.positionals.len() - remaining..].iter().map(|s| s.to_string()).collect();
        missing.extend(self.required.iter().filter(|&&k| !p.given[k]).map(|&k| self.name(k)));
        Ok((p, missing))
    }
}
