//! Compact tree rendering for the prompt (`docs/02-env-server.md`).
//!
//! The observation is a hint sheet, not a data dump: it shows *where things
//! are* and *what accepts a write*, and never file contents. If the model
//! wants a value it has to `cat` for it.

use bloom_vfs::handler::{EntryKind, Handler as _};
use bloom_vfs::{Vfs, VfsPath};

/// Roughly four characters per token. Only used to enforce the budget, so a
/// cheap approximation is the right call — the trainer tokenizes for real.
pub fn approx_tokens(s: &str) -> usize {
    s.len().div_ceil(4)
}

const MAX_CHILDREN: usize = 12;

pub struct ObsOptions {
    pub depth: usize,
    pub max_tokens: usize,
}

impl Default for ObsOptions {
    fn default() -> Self {
        Self {
            depth: 3,
            max_tokens: 400,
        }
    }
}

async fn render_into(vfs: &Vfs, path: &str, depth: usize, indent: usize, out: &mut String) {
    let Ok(p) = VfsPath::parse(path) else { return };
    let Ok(entries) = vfs.list(&p).await else { return };
    let pad = "  ".repeat(indent);
    for e in entries.iter().take(MAX_CHILDREN) {
        match e.kind {
            EntryKind::Dir => out.push_str(&format!("{pad}{}/\n", e.name)),
            EntryKind::Symlink => out.push_str(&format!(
                "{pad}{} -> {}\n",
                e.name,
                e.link_target.as_deref().unwrap_or("?")
            )),
            EntryKind::File => {
                // Writability is the single most useful hint for a small
                // model: the whole tree is read-only bar a few injection
                // points. `run` shims are mode 0o555 executables.
                let suffix = if e.mode & 0o111 != 0 {
                    " (run)"
                } else if e.mode & 0o200 != 0 {
                    " (writable)"
                } else {
                    ""
                };
                out.push_str(&format!("{pad}{}{suffix}\n", e.name));
            }
        }
        if matches!(e.kind, EntryKind::Dir) && depth > 1 {
            let child = if path == "/" {
                format!("/{}", e.name)
            } else {
                format!("{path}/{}", e.name)
            };
            Box::pin(render_into(vfs, &child, depth - 1, indent + 1, out)).await;
        }
    }
    if entries.len() > MAX_CHILDREN {
        out.push_str(&format!(
            "{pad}… ({} more)\n",
            entries.len() - MAX_CHILDREN
        ));
    }
}

/// Render `root` as an indented tree, headed by the absolute root path so the
/// model can see that paths start at `/`.
pub async fn render(vfs: &Vfs, root: &str, opts: &ObsOptions) -> String {
    let mut body = String::new();
    render_into(vfs, root, opts.depth, 1, &mut body).await;
    let mut out = format!("{root}/\n{body}");

    // Truncation is the server's job, not the trainer's, so the budget is
    // enforceable in exactly one place.
    if approx_tokens(&out) > opts.max_tokens {
        let budget = opts.max_tokens * 4;
        let mut kept = String::new();
        for line in out.lines() {
            if kept.len() + line.len() + 1 > budget {
                break;
            }
            kept.push_str(line);
            kept.push('\n');
        }
        kept.push_str("…[truncated]\n");
        out = kept;
    }
    out
}
