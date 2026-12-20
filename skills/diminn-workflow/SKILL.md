---
name: diminn-workflow
description: Structured software development, debugging, minimum sufficient testing, code review, Git conventions, and AI usage documentation.
---

# Diminn Development Workflow v1.2

Structured workflow for software development, debugging, minimum sufficient testing, code review, Git conventions, and AI usage documentation.

## Core Principles

- **KISS (Keep It Simple, Stupid):** Prefer simple, readable, maintainable solutions over unnecessary complexity.
- **DRY (Don't Repeat Yourself):** Avoid duplicating logic or knowledge; extract shared abstractions only when genuinely justified.
- **YAGNI (You Aren't Gonna Need It):** Do not implement speculative features, abstractions, or dependencies beyond current requirements.
- **Never Assume:** Verify requirements, codebase state, APIs, errors, and test outputs directly with evidence. Ask clarifying questions or report uncertainty rather than guessing.

## Development Mode

When building features, enhancements, or new modules, follow this workflow:

**Define → Design → Breakdown → Build MVP → Implement → Test → Refactor → Validate → Review → Commit → Document**

### Development Rules

- **Define:** Clarify goals, scope, constraints, and acceptance criteria before writing code.
- **Design:** Align with existing architecture, interfaces, and conventions; keep designs minimal and modular.
- **Breakdown:** Split work into small, verifiable steps.
- **Build MVP:** Deliver the smallest working end-to-end slice first before expanding scope.
- **Implement:** Write clean, focused code adhering to KISS, DRY, YAGNI, and Never Assume.
- **Test:** Verify behavior using the Minimum Sufficient Testing Strategy.
- **Refactor:** Improve clarity and structure only after tests pass, without introducing unrelated changes.
- **Validate:** Confirm requirements, edge cases, builds, and tests pass with real execution evidence.
- **Review:** Self-review diffs for correctness, unintended side effects, security, and adherence to project conventions.
- **Document Before Final Commit:** Update `README.md`, `AI_USAGE.md`, and relevant documentation **before the final commit** so documentation stays synchronized with code.
- **Commit:** Prepare atomic Conventional Commits, and never commit or push without explicit user approval.

## Debug Mode

When investigating bugs, runtime errors, failed builds, or unexpected behavior, follow this workflow:

**Reproduce → Diagnose → Isolate → Fix → Minimum Tests → Validate → Review → Commit → Document**

Ensure documentation (`README.md`, `AI_USAGE.md`, and any affected docs) is updated **before the final commit**.

### Debugging Rules

- Read error messages, logs, stack traces, and relevant source code before making changes.
- Reproduce the issue whenever possible.
- Identify the root cause instead of masking symptoms.
- Form a hypothesis and verify it using evidence.
- Apply the smallest effective fix.
- Preserve existing architecture, interfaces, and working features.
- Do not introduce unrelated refactoring or dependencies.
- Do not suppress errors or bypass validation to make tests pass.
- If the root cause cannot be confirmed, report the uncertainty.

## Minimum Sufficient Testing Strategy

Run the smallest sufficient set of tests to verify correctness and prevent regressions.

1. **Reproduction Test:** Confirm the original issue before applying the fix.
2. **Targeted Test:** Verify the modified function, component, or module.
3. **Regression Test:** Verify that directly affected existing behavior still works.
4. **Smoke Test:** Confirm that the affected application or service starts and operates correctly, when applicable.

### Test Execution Rules

- Prefer targeted tests over running the entire test suite for isolated changes.
- Expand testing when changes affect shared modules, authentication, database schemas, public APIs, security, or critical business logic.
- Run the full test suite when the impact is broad or uncertain.
- Re-run relevant tests after every meaningful fix or refactor.
- Never modify tests solely to hide implementation defects.
- Never claim tests passed unless they were actually executed successfully.
- Report skipped tests, failed tests, and remaining risks.

## Debug Completion Report

After debugging, provide:

- **Issue:** Original problem.
- **Root Cause:** Confirmed cause and supporting evidence.
- **Fix:** Summary of changes.
- **Files Changed:** Modified files.
- **Tests Executed:** Commands and results.
- **Remaining Risks:** Unresolved issues or limitations.
- **Commit Message:** Suggested Conventional Commit message.

Do not commit or push without explicit user approval.

## Git Conventions

### Atomic Commits

- Keep each commit focused on a single logical, self-contained change.
- Ensure every commit leaves the codebase in a valid, working state.
- Separate unrelated changes (e.g., bug fixes, features, refactors, documentation) into distinct commits unless documentation directly belongs with the final commit of a task.

### Conventional Commits

Use the Conventional Commits format:

`<type>(<optional-scope>): <concise imperative summary>`

Common types: `feat`, `fix`, `refactor`, `test`, `docs`, `chore`, `build`, `ci`, `perf`, `style`.

### Commit & Push Approval Rules

- Update required documentation (`README.md`, `AI_USAGE.md`) **before the final commit**.
- **Never commit or push without explicit user approval.**

## AI Usage and Documentation

Maintain the following documentation files in the repository root:

- `README.md`
- `AI_USAGE.md`

### README.md

Create or update the README whenever meaningful project changes occur.

Include:

- Project overview and objectives.
- Features and current development status.
- Technology stack.
- System architecture.
- Project directory structure.
- Installation and configuration.
- Environment variables without secret values.
- Usage instructions.
- Testing instructions.
- Team members and responsibilities.
- Known limitations.
- License, when applicable.

Preserve the existing README structure and visual style unless a redesign is explicitly requested.

Ensure all documented features, commands, and technologies match the actual repository.

### AI_USAGE.md

Maintain a transparent record of AI-assisted development.

Document:

- AI tools and models used, when known.
- Purpose of AI assistance.
- Tasks assisted by AI.
- Generated or modified components.
- Human contributions and responsibilities.
- Human review and validation status.
- Tests performed and their results.
- Known limitations and unresolved risks.

Use the following format for meaningful AI-assisted tasks:

| Date | AI Tool | Task | AI Contribution | Human Review | Validation Status |
|---|---|---|---|---|---|

### Documentation Rules

- Inspect existing documentation before editing.
- Create missing documentation files when appropriate.
- Update documentation after meaningful implementation, debugging, or refactoring — and always **before the final commit**.
- Preserve existing records and avoid duplicate entries.
- Never fabricate AI usage, human contributions, approvals, or test results.
- Mark unverified information as pending.
- Never expose credentials, API keys, secrets, or sensitive prompts.
- Keep documentation concise, accurate, and synchronized with source code.
- Include documentation changes in the appropriate commit before finalizing.
- Do not commit or push without explicit user approval.
