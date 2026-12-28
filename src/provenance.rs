//! `lvmdap/_provenance.py` (`source_git_sha`, `dap_git_sha`) ported by Claude.
use std::path::Path;
use std::process::{Command, Stdio};

/// `check_output(args, cwd=root, stderr=DEVNULL, text=True)`: `None` on OSError or a nonzero exit status.
fn check_output(root: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).current_dir(root).stdin(Stdio::inherit()).stderr(Stdio::null()).output().ok()?;
    if !out.status.success() { return None; }
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// `source_git_sha()` for `SOURCE_ROOT = root`: `None` without `root/.git` (file or directory) or when either git
/// command fails; otherwise `git rev-parse --short HEAD` (Python `str.strip`) plus `-dirty` when
/// `git --no-optional-locks status --porcelain --untracked-files=no` prints anything.
pub fn source_git_sha(root: &Path) -> Option<String> {
    if !root.join(".git").exists() { return None; }
    let sha = check_output(root, &["rev-parse", "--short", "HEAD"])?;
    let sha = sha.trim_matches(crate::py_textio::py_isspace).to_string();
    let changes = check_output(root, &["--no-optional-locks", "status", "--porcelain", "--untracked-files=no"])?;
    Some(if !changes.is_empty() { format!("{sha}-dirty") } else { sha })
}

/// `dap_git_sha()`: a non-empty `source_git_sha()`, else `lvmdap._build_info.DAP_GIT_SHA` when that module exists
/// (`build_info`), else `'unknown'`.
pub fn dap_git_sha(root: &Path, build_info: Option<&str>) -> String {
    match source_git_sha(root) {
        Some(s) if !s.is_empty() => s,
        _ => build_info.unwrap_or("unknown").to_string(),
    }
}
