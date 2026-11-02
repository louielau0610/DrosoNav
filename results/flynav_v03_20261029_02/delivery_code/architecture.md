# Implemented architecture and evidence boundary

Latest scope adds a non-gradient memory candidate; gradient networks below remain comparison baselines. Formal execution is delegated in `sol_high_handoff.md`.

```mermaid
flowchart LR
    I[Causal images] --> V[Shared LK / LC4 / local motion]
    V --> K[Engineered sparse KC code]
    G[Goal and own motion] --> K
    K --> M[Plastic MBON-like readout]
    M --> A[Action plus fixed goal prior]
    A --> W[Delayed 2D dynamics]
    W --> I
    W --> D[Observed contact: two aversive gates]
    K --> E[Eligibility for executed action]
    E --> U[Local synaptic update]
    D --> U
    U --> M
```

The memory candidate has 97 observation dimensions plus nine action-code dimensions, 256 sparse KC-like units, 3,072 fixed projection coefficients and 256 allowed plastic coefficients in two synthetic compartments. Its fixed projection and action conditioning are engineering choices. Neither biological KC identities nor two real PPL101 cells are loaded. Both modulators receive the same punishment; no extra computational advantage is claimed for their count. See `dopamine_training_design.md` for equations, reset/terminal semantics and controls.

The inherited 128x128 Lucas–Kanade encoder reads only the current and previous image. Four half-wave motion directions retain a 4x4 spatial grid (64 numbers). Sixteen validity fractions are explicit. An 8x8 grayscale grid is additionally shared by all deployed policies. Simulation depth never enters the student. The goal bearing/distance and own forward velocity are task/proprioceptive inputs, not obstacle state.

LC4 uses the archived 71x867 and 55x875 real normalized K, 126 body identities and 126x2 original DN counts, with separately normalized W. Camera-to-column projection remains `engineering_surrogate_bilateral_q_stripes`: image x increases right; left q=-1 maps to image center and q=+1 toward the left; right maps oppositely. q is not calibrated vision. Coverage is retained per column. Kz may be cached exactly because K is frozen; a scrambled support uses its own cached Kz.

LC4 modes: `LC4_frozen` freezes branch parameters and real matrices; `LC4_gain` trains nonnegative cell gain, threshold, divisive scale, causal retention, and four readout gains; `LC4_sparse_tune` additionally learns only existing K edges, bounded by 25% of each original value, with a configurable mean squared relative adjustment penalty. Raw counts, fixed K, and trained effective weights are separate. ReLU and divisive dynamics are engineering learning choices, not measured LC4 physiology. The branch is nonlinear, so no claim rests on a purely linear two-layer naming convention.

LPLC2-inspired local supports reuse v0.2's 9 centers x 4 arms x 2 rings. Trainable positive outward/inward gains, two-ring surround mixing, pooling, branch interaction and causal retention preserve local support. These parameters are not extracted MaleCNS LPLC2 synapses. BioScrambled permutes K column correspondence and local directional correspondence with fixed seed 303; this is not a degree-preserving topology rewire.

Per-step branch output is 4 LC4 + 9 local features, concatenated with 16 validity fractions. Current and causal mean form 58 dimensions. A 32-unit MLP outputs collision logit and two direction components. The policy has the same 32-unit capacity for all comparisons and reads 58+64 image+4 context inputs, producing 9 discrete velocity commands. Positive omega turns left. DNp02/DNp11 are never renamed turn commands.

UnstructuredSmall uses a 64→8→13 MLP in place of both biological branches; trainable risk size is checked within 10% of BioTrainable. BioFrozen, BioScrambled, NoLC4, NoLocalInhibition, MOMENT, L2_fixed and MASK-only retain the same risk head. Fixed L2 features are inherited without tuning. LEARNED_spatial's original two-filter risk model and preprocessing are fitted unchanged as the historical strong baseline; its deployable policy adapter is explicitly a new head, not the old 183-parameter classifier. Counts and observed feature ranks are measured after fitting, not inferred from cell count.

Policies use causal windows of at most 16 steps with reset on a 16-step boundary, matching behavior-cloning training blocks. Risk pretraining uses full 24-pair prefixes and a final-frame 2-second label. Action learning uses teacher actions; no hardware or protection layer is present.
