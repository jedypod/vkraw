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
locally before pushing. GitHub Actions must remain manual-only: no automatic
push, PR, tag, or scheduled CI triggers. Run hosted checks only when explicitly
requested by the owner; the owner cannot pay for automatic runner usage.

Save each development plan under `/work/dev/image/vkdemosaic/ai/plans/` as a
dated, descriptive, versioned Markdown file. Retain earlier revisions.
