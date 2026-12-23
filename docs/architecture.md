# Architecture

## Components

### diminn-workflow

The preserved development lifecycle defines Define → Design → Breakdown → Build MVP → Implement → Test → Refactor → Validate → Review → Commit → Document and required review gates. It is not replaced or rephrased by platform adapters.

### agentix-knowledge

The Knowledge Engine uses local taxonomy metadata, source records, a generated catalog and deterministic ranked search. Validation verifies schema and catalog integrity; it does not prove every factual claim.

### agentix-flowmap

FlowMap reads Git state and performs non-executing Python AST and lightweight lexical analysis. It detects freshness, builds dependency and symbol evidence, and computes change impact. Dynamic imports and reflection are not fully inferred.

### Integration Engine

The integration layer coordinates activation and adaptive profiles: FAST, STANDARD, DEEP and RECOVERY. It assembles budgeted context and exposes Python CLI entry points.

### Context Recovery Engine

Recovery stores local session memory and checkpoints, supports compaction and conflict detection, and validates portable handoffs. Public distribution must exclude private local memory.

## Overall architecture

```mermaid
flowchart TD
    A[AI coding agent]
    I[Integration Engine]
    W[diminn-workflow]
    K[Knowledge Engine]
    F[FlowMap Engine]
    R[Recovery Engine]
    C[ranked knowledge context]
    M[project map and impact]
    H[checkpoints and handoffs]
    A --> I
    I --> W
    I --> K
    I --> F
    I --> R
    K --> C
    F --> M
    R --> H
    C --> I
    M --> I
    H --> I
    I --> A
```

## Adaptive execution lifecycle

```mermaid
flowchart TD
    T[Task request]
    P[Preflight profile]
    FAST[FAST]
    STANDARD[STANDARD]
    DEEP[DEEP]
    RECOVERY[RECOVERY]
    V[Verify minimal scope]
    C[Recover checkpoint]
    X[Execute with approval gates]
    K[Checkpoint or handoff]
    T --> P
    P --> FAST
    P --> STANDARD
    P --> DEEP
    P --> RECOVERY
    FAST --> V
    STANDARD --> V
    DEEP --> V
    RECOVERY --> C
    C --> V
    V --> X
    X --> K
```

## Knowledge retrieval

```mermaid
flowchart TD
    Q[Query and domain]
    I[metadata routing]
    S[deterministic search]
    R[ranked verified entries]
    B[byte and token budget]
    X[bounded context]
    Q --> I
    I --> S
    S --> R
    R --> B
    B --> X
```

## Incremental FlowMap synchronization

```mermaid
flowchart TD
    G[Git and filesystem state]
    D[change detection]
    A[AST and lexical analysis]
    E[dependency graph and symbols]
    I[incremental impact]
    DR[drift check]
    SYNC[dry-run preview]
    APPLY[atomic snapshot update]
    G --> D
    D --> A
    A --> E
    E --> I
    I --> DR
    DR --> SYNC
    SYNC --> APPLY
```

## Session recovery

```mermaid
flowchart TD
    S[Interrupted session]
    CP[local checkpoint]
    V[validate provenance and integrity]
    C[compact durable state]
    CF[detect conflicts]
    H[portable handoff]
    X[read-only recovery plan]
    S --> CP
    CP --> V
    V --> C
    C --> CF
    CF --> H
    H --> X
```
