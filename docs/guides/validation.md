# Scaffold validation

Run from the repository root:

```sh
python3 scripts/validate_scaffold.py
python3 skills/agentix-knowledge/scripts/validate.py
python3 skills/agentix-knowledge/scripts/index.py --check
python3 -m unittest discover -s tests/knowledge -v
python3 -m unittest discover -s tests/integration -v
git diff --check
git status --short
```

The validator checks required scaffold paths, local inline Markdown links and heading fragments, strict JSON syntax, simple skill frontmatter, project-map paths and module dependencies, state fields, and basic Mermaid structure. It verifies this repository's small YAML subset (plain single-line `name` and `description` strings), not arbitrary YAML. Markdown uses inline links, ATX headings, and fenced code blocks; reference-style links, raw HTML links and complex nested link syntax are outside this checker. External URLs are not fetched.

The file map deliberately lists meaningful files rather than `.gitkeep` markers or every file on disk. Template maps have no fabricated source paths. Mermaid checks require `flowchart TD` and known node references; they do not replace a Mermaid parser or visual rendering. Manually review diagram relationships against actual folders and lifecycle instructions. No Mermaid renderer is bundled.

The original ten scaffold tests exercise rejection of broken links, bad JSON, invalid skill metadata, unsafe or missing mapped paths, invalid dependencies and undeclared diagram nodes. Knowledge tests cover entry/catalog validation, ranking and filters, selective loading, stale content, deterministic behavior, context budgets and benchmark metrics. Integration tests also exercise the real seed library through its CLI. Only the FlowMap engine test directory remains reserved.

Knowledge metadata uses JSON-compatible frontmatter and a declarative JSON Schema subset implemented with the standard library. Unknown schema keywords fail closed; this is not a general JSON Schema validator. Knowledge validation compares generated artifacts and checks local evidence fields but cannot establish factual truth, live source freshness, licensing or approval authenticity. Review those explicitly. Section/full retrieval checks selected-body digests; metadata/summary search uses the validated catalog snapshot.

On the unborn initial branch, ordinary `git diff` does not include new files. Inspect them directly, use the validator's whitespace checks, and optionally use an isolated temporary Git index to review an initial staged diff without changing the real index. Never report an empty diff as proof that untracked content was reviewed.

For import preservation, compare the complete imported file set and file contents with the global source if that installation is available. The recorded digest is in [the import record](../architecture/workflow-import.md). Review tracked candidates for accidental credentials; ignore rules alone do not prove the absence of secrets.

The [retrieval evaluation](../evaluation/knowledge-retrieval.md) reports actual local ranking/context measurements. These checks do not establish end-to-end task correctness, automatic FlowMap freshness, live Antigravity integration or agent token savings. Seed implementation examples were source-checked but not executed with their external libraries.
