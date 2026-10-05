# Development directions

Read `/work/dev/image/vkdemosaic/ai/memory/directions.md` for the approved plan and
user preferences. Keep production code and automated tests here; agent memories,
notebooks, helper tools, scratch code, and temporary outputs belong in that `ai/`
directory. Never put camera datasets or rendered images in Git.

Use focused atomic commits and retained dependent draft PRs. Do not merge them
without the owner's review. Preserve source attribution and license notices.
Keep `publish = false`. Test each behavior before broadening checks.

Save each development plan under `/work/dev/image/vkdemosaic/ai/plans/` as a
dated, descriptive, versioned Markdown file. Retain earlier revisions.
