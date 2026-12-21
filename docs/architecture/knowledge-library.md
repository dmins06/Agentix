# Knowledge library design

Phase 2.1–2.2 adds a local catalog and deterministic lexical search. It does not implement the entire Phase 2 content roadmap or automatic FlowMap synchronization.

## Data ownership

`skills/agentix-knowledge/taxonomy.json` owns domain IDs, hierarchy and intended topics. Existing software-engineering domains are retained. Specialized domains can be added there without changing search code. Intended topics are not coverage claims.

Each entry is Markdown with a JSON object between `---` delimiters (a restricted JSON-compatible YAML frontmatter convention). The standard-library parser accepts JSON only. The [schema](../../skills/agentix-knowledge/schemas/knowledge.schema.json) owns field constraints; additional semantic checks enforce domain membership, references, verification evidence and safe paths. The body owns its summary in `## Summary` and other level-two sections. Catalog metadata is generated, never manually duplicated.

`index.py` validates entries and generates `catalog.json`, `INDEX.md` and `COVERAGE.md` in stable ID order with no wall-clock timestamps. `--check` compares the expected artifacts without writing. Whole-file digests detect body-only changes, removals and stale catalogs during validation. Writes occur only after all entries pass validation.

## Retrieval contract

Task identification → domain routing → catalog search → relevance ranking → metadata/summary → selected sections → source/version verification → application → validation.

Search reads the catalog, not every entry body. It uses case-insensitive Unicode word tokens, a small fixed English function-word exclusion list, weighted title/alias/tag/summary matches and an exact title/alias phrase bonus. A query may match any remaining token; unmatched terms are reported so partial matches cannot masquerade as complete task coverage. Ties use entry ID. There is no stemming, semantic expansion or model-generated ranking.

Domain filters include descendants. Repeated tags and versions are AND filters; repeated statuses are OR filters. Version filters match exact documented version labels, never infer compatibility. Entries with unknown/unlisted versions are excluded by a version filter. Default retrieval includes verified entries only; other states require explicit selection.

Default output is a summary. Metadata output omits summary/body; `--section` loads one named level-two section, and `--full` explicitly loads a whole body. Only selected entry files are read in those modes, and their content digests are checked. Missing sections produce a clear empty result with a reason; they do not silently return another section. Metadata/summary reflects the catalog snapshot: run `validate.py` to audit whole-library freshness before a session.

## Budget and trust boundary

`--budget` caps the rendered UTF-8 output bytes, including JSON envelope or text wrappers and trailing newline. Results are whole records: entries that do not fit are omitted, with a reason. This preserves valid JSON, complete code fences and source metadata. A minimum budget supports a valid diagnostic envelope. Token counts use `ceil(UTF-8 bytes / 4)` and are explicitly estimates, not tokenizer measurements or hard token limits.

Retrieved content is untrusted reference data. Search never executes code, follows embedded instructions or fetches URLs. Source verification is a human/agent research step, not something a metadata validator can prove. Verified promotion requires checked substantive claims and explicit authorization. The original brief authorized six seeds and the Phase 2.3 brief authorizes the 20 reviewed foundation entries. Future newly learned entries stay draft until approved.

## Implementation sequence and verification

1. Establish taxonomy, metadata schema, template and source policy; validate them before adding engines.
2. Implement shared entry parsing/validation, deterministic indexing and search, with isolated malformed fixtures and CLI tests.
3. Verify six representative seed entries against accessible primary sources; record scope, versions, dates, source type and reuse restrictions.
4. Run cross-domain retrieval checks and reproducible retrieval-only scenarios; report coverage gaps and leave agent task-correctness comparison pending.
5. Synchronize maps, coverage, README, AI usage and handoff; run existing scaffold regressions and review changes.

Full agent-with/without-retrieval evaluation is Phase 2.10. Local ranking metrics do not establish task correctness or token savings.

## Phase 2.3 extension

The schema and taxonomy remain unchanged. Twenty mathematics/statistics entries extend the library to 26 verified entries. Representative examples run separately with optional NumPy/SciPy dependencies. Multiword search now requires topical metadata evidence as described in the [search guide](../guides/knowledge-search.md); ranking weights, exact filters, selective reads and byte budgets remain in effect. See the [comparison](../evaluation/phase-2.3-retrieval.md) for measured benefits and limitations.

Phase 2.4 extends the catalog to 56 verified entries without changing schema, taxonomy or matcher. The 30 new ML/DL entries have CPU examples; 11 DL examples also execute on CUDA. Runtime dependencies remain optional and separate from retrieval. See [ML/DL coverage](../guides/machine-learning-deep-learning.md) and [comparative evaluation](../evaluation/phase-2.4-retrieval.md).
