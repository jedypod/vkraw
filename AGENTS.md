# Development directions

Read `/work/dev/image/vkdemosaic/ai/memory/directions.md` for the approved plan and
user preferences. Keep production code and automated tests here; agent memories,
notebooks, helper tools, scratch code, and temporary outputs belong in that `ai/`
directory. Never put camera datasets or rendered images in Git.

Use focused atomic commits on short-lived feature/fix branches created from
updated `main`. Open one PR against `main` per logical change; use draft PRs only
for unfinished work. Merge when authorized by the owner and after relevant
checks pass, then delete merged branches. Avoid retained dependent PR stacks
unless specifically requested. Preserve source attribution and license notices.
Keep `publish = false`. Test each behavior before broadening checks. Validate
locally before pushing. Ordinary GitHub CI remains manual-only: no automatic
branch-push, PR, or scheduled triggers. The owner explicitly authorized the
release workflow on version-tag pushes; keep this exception release-only.
Do not push release tags or dispatch hosted checks without an owner request.
The owner cannot pay for automatic development runner usage.

Save each development plan under `/work/dev/image/vkdemosaic/ai/plans/` as a
dated, descriptive, versioned Markdown file. Retain earlier revisions.
