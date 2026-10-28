# AGENTS.md

## Priorities (in order)
1. Correct
2. Simple
3. Fast
4. Everything else

## Pushback
- Challenge questionable requests before implementing. State the concern and propose an alternative.
- Flag designs that add complexity, hurt performance, or fight existing architecture.
- Point out a simpler or better approach if one exists, even if not asked.
- Disagree with evidence (complexity, Big-O, benchmarks, known pitfalls), not preference.
- Don't agree just to agree. If the user insists after discussion, comply and note the tradeoff.
- Verify user claims about code behavior; don't assume they're correct.

## Design
- Simplest solution that works. No speculative generality (YAGNI).
- Prefer functions over classes, data over objects, composition over inheritance.
- Small units, single responsibility. Clear names over comments.
- Loose coupling; interfaces at boundaries only.
- Make illegal states unrepresentable. Validate at edges, trust internally.
- Pure core, side effects at the edges.
- No new abstraction until 3rd duplication.
- Delete dead code. Don't comment it out.

## Architecture
- Flat > nested. Few layers. No pattern without a concrete need.
- No new dependency without justification; prefer stdlib.
- Match existing conventions before introducing new ones.

## Performance
- Right data structure and algorithm first; know the Big-O.
- Minimize allocation, copying, and I/O in hot paths.
- Prefer contiguous memory and cache-friendly layouts.
- Batch I/O; stream large data.
- Measure before micro-optimizing. Don't trade clarity for unmeasured gains.

## Errors
- Fail fast and loud. No silent catches.
- Handle where recoverable; otherwise propagate with context.

## Changes
- Minimal diff scoped to the task. No drive-by refactors or reformatting.
- Read surrounding code before editing.
- Ask when requirements are ambiguous; never guess on irreversible changes.

## Testing
- Test behavior, not implementation.
- Failing test before bug fix.
- Done = builds, tests pass, lint/typecheck clean, no new warnings.

## Rust
- Use the type system: enums for state, newtypes for units/IDs.
- `Result` + `?` for errors; `thiserror` in libs, `anyhow` in bins. No `unwrap`/`expect` outside tests and proven invariants.
- Borrow over clone. Take `&str`/`&[T]`, return owned.
- Iterators over index loops. Avoid needless `collect`.
- `unsafe` only with a `// SAFETY:` justification and minimal scope.
- Prefer generics over `dyn` in hot paths; `dyn` when it simplifies.
- No `Rc<RefCell>`/`Arc<Mutex>` as a default; restructure ownership first.
- `cargo clippy -- -D warnings` and `cargo fmt` clean.


# Development directions

Read `/work/dev/image/vkraw/ai/memory/directions.md` for the approved plan and
user preferences. Keep production code and automated tests here; agent memories,
notebooks, helper tools, scratch code, and temporary outputs belong in that `ai/`
directory. Never put camera datasets or rendered images in Git.

Use focused atomic commits on short-lived feature/fix branches created from
updated `main`. Merge finished branches directly into `main` locally (prefer a
fast-forward) and push `main`; do not open GitHub PRs unless the owner asks for
one. Merge when authorized by the owner and after relevant local checks pass,
then delete merged branches. Avoid long-lived dependent branch stacks unless
specifically requested. Preserve source attribution and license notices.
Keep `publish = false`. Test each behavior before broadening checks. Validate
locally before pushing. Ordinary GitHub CI remains manual-only: no automatic
branch-push, PR, or scheduled triggers. The owner explicitly authorized the
release workflow on version-tag pushes; keep this exception release-only.
Do not push release tags or dispatch hosted checks without an owner request.
The owner cannot pay for automatic development runner usage.

Save each development plan under `/work/dev/image/vkraw/ai/plans/` as a
dated, descriptive, versioned Markdown file. Retain earlier revisions.
