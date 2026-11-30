# Resume trace: one cut and one restoration of the SDXL fine-tune

Bead `sd-scripts-syv.35.9`, written 2026-11-28 at the start of section 15's
second pass, before any owner's cut state is built (`tasks.md` 15.5). It
follows one cut and one restoration of the design's SDXL fine-tune (D17, "An
SDXL fine-tune, in outline") through every owner, and says what each owner
saves and how it comes back. Its findings feed the authority's cut state
(section 15), the unit's and backend coordination's (16), the producer's and
the late checks' (18), requests and handlers (23) and the cut protocol and
resume (24).

It describes what a valid cut contains and what restoration must establish.
It assumes no scheduler, event loop, queue implementation or way of reaching
a boundary: those belong to the runtime and to section 29. Where it needs
something from the runtime, it states it as a condition the cut must satisfy.

Proposals for review are marked **Proposed**. Everything else restates the
design (D15–D20, G4.4) or the specs, with the place it comes from.

## 1. The run being cut

The run is D17's outline, filled in with the baseline's choices:

- **Participants.** `@unet`, trained; `@text_encoder_1`, `@text_encoder_2`
  and `@vae`, frozen and materialized from the released checkpoint.
- **Unit.** `@denoiser` of `@unet`: AdamW8bit, `max_grad_norm` 1.0, a
  learning-rate schedule, the standard profile, and the late non-finite check
  (D17, D20).
- **Stream.** `@batches`, `bounds(outstanding 4, ready 2)`.
- **Producer.** `@data` walks the dataset in a bucketed order for each pass,
  draws augmentation (random crop, caption dropout), and encodes latents and
  conditioning with the frozen encoders, then yields each batch into
  `@batches`.
- **Training.** `iro.repeat @training until @max_steps`, each iteration one
  `iro.train.window %unit members 4`: take a batch, draw noise and timesteps,
  denoise under `realize(@mixed_precision, "bfloat16")`, compute the loss,
  contribute, dispose the claim. The window's end steps the optimizer through
  update leases on the unit and `@unet`.
- **Capabilities.** Triggers request `@validation`, `@sampling` and
  `@checkpoint` at the version at the request; their handlers read `@unet`
  with protected live access, so advancement waits for them (D17). Reporting a
  loss is an owner update on the observation owner.

Every random draw in a call comes from its activity's random state, which the
device adapter holds per activity, seeded from the run's seed and the
activity's name (D15, Physical calls; `library/iro/devices/torch_context.py`).
The producer's draws are `@data`'s; the window's noise and timesteps are
`@training`'s.

## 2. Where the cut is, and what makes it valid

**The boundary.** The training repeat declares `between_settled_iterations`,
the boundary the IR offers a repeat (`Quiescence` in
`library/iro/operation_contracts.py`; `workflow-composition`, "Regions declare
quiescence boundaries"). One iteration is one window, so at this boundary no
window is open: it is the "quiescent optimization boundary" of
`training-optimization` ("Snapshot uses a quiescent optimization boundary").

A quiescent boundary is not an empty run. The producer keeps its position and
may have items ready in the stream; a handler may hold a request. Those are
settled continuation state that owners hold, not work in progress.

**The conditions.** A cut is valid when all of these hold, however the
runtime brings them about:

| | Condition | Why (source) |
| --- | --- | --- |
| C1 | No call is running on any state the cut records, and every device copy the cut takes is physically complete | Protection lasts through backend completion (G4.4) |
| C2 | Every item the unit's saved progress has consumed is consumed in the producer's and stream's saved state; no consumed item can be produced again; every item not yet consumed is saved or can be produced again identically | "The saved input position cannot omit a result that the saved optimizer state already used" (G4.4) |
| C3 | The producer is at an item boundary: no item is partly produced | Proposed, from C2: a partly produced item has drawn random numbers and advanced the position without being saved |
| C4 | Each participant's recorded version is the one the owners' saved progress implies: `@unet`'s numeric version counts the advancements the unit's progress records | One coherent cut across owners (G4.4) |
| C5 | Every random state is recorded once, by the one owner whose activity draws from it | Unambiguous ownership (G4.4; review of 2026-11-28) |
| C6 | Every outstanding request is in one of three states: not started, recorded with the state its reservation needs; finished, with its outcome recorded; or in progress, only where its handler declares how its effects are replayed or reconciled | Outstanding requests are infrastructure continuation state, and uncertain effects never imply safe replay (G4.4; `training-capability-coordination`, "Recovery preserves unfinished work and effect distinctions") |
| C7 | Every owner that checks late has settled: the unit's non-finite record has been read, and a non-finite value fails the cut as it fails the run | D17's late check; persistence settles first for the same reason (`tasks.md` 18.5) |
| C8 | The cut records one accepted run, its obligation revision and stage, and the code evidence it ran with | Restoration re-checks the saved strategy (D17, D16) |
| C9 | No owner's position is on the far side of a governed transition another owner's position is not | "A snapshot cannot combine inconsistent pre- and post-transition owner positions" (G4.4) |

## 3. Owner by owner

Each row says what the owner holds at the cut, what the cut records, and
what restoration does with it: **preserve** (the same logical value),
**restore** (the same numbers in new objects), **reconstruct** (new
process-local objects), **renew** (a new identity, by design) or
**re-derive** (rebuilt from preserved and restored state, then checked).

### Run authority (D19)

| Holds | Recorded | Restoration |
| --- | --- | --- |
| Run identity, accepted strategy identity, obligation revision, current stage | As they are | Preserve |
| Every participant and relationship reference, lifecycle, retired references, lineage | As they are | Preserve; no reference is ever reused, including one the abandoned continuation minted after the cut (Q5) |
| `@unet`'s binding: bf16 weights on the device | A snapshot read of its whole state as its component lists it, copied by the runtime on the device's stream (D15; `sd-scripts-syv.58`), with a digest of that state: every parameter and persistent buffer by name, dtype, shape and value | Restore into a new object |
| The frozen encoders' bindings | The source each re-materializes from (released checkpoint, materializer and its settings, with their evidence) and a digest of the loaded state as for `@unet`, instead of the state itself (D19, "The authority's part of a cut") | Restore by re-materializing; the digest must match |
| Each binding's revision and each participant's numeric version | As they are | Preserve, once the contents are shown equal (Q1) |
| Routes and views: prepared callables, revisions, coverage | Their names only | Re-derive by preparation; route revisions renew |
| Storage identity of each binding | Nothing | Re-derive: the check runs again on the new objects, sorting reachable storage into own, reached through a declared relationship, or an undeclared alias (D19) |

### Trainer optimization: the unit (D20)

| Holds | Recorded | Restoration |
| --- | --- | --- |
| Unit reference, definition revision, member correspondence (parameter names) | As they are | Preserve; members re-resolve against the restored `@unet`, and the names must correspond before the optimizer is built (`training-optimization`, "Same run resumes with recreated optimizer objects") |
| AdamW8bit state: quantized moments and their scales, on the device; step count | Copied by the runtime like any device storage the owner names | Restore into an optimizer built on the final members (D19, "Optimizers target the final members") |
| Learning-rate schedule state, progress (advancements), the unit's numeric version | As they are | Preserve |
| An open window: position, contributions and masses so far, accumulated gradients, pending norms, claims taken but not disposed | Empty at this boundary; the fields are part of the unit's cut state from the start (Q2) | Nothing to restore here; a cut inside a window restores them |
| Gradient buffers | Zero after the step | Nothing |
| The non-finite record and its pinned buffers | Settled before the cut (C7) | Reconstruct empty |

### Backend coordination, single process (D20; `tasks.md` 16.1)

Nothing numerical in this run: no loss scaling (bf16), no synchronization
state. The device settings chosen at launch (deterministic algorithms, cuDNN
benchmarking, the cuBLAS workspace) are run settings recorded with the run,
re-applied on restore (reconstruct). Under DDP or FSDP2 this owner records
scaling and synchronization state and its correspondence to the unit (D20;
section 20).

### Producer `@data` (D15's input row: producers in `library/data`, each with its cut state)

| Holds | Recorded | Restoration |
| --- | --- | --- |
| Traversal position: pass number, the pass's bucketed order, position in it | As it is: the order itself or what regenerates it exactly | Preserve |
| Items produced but not yet taken, in the stream | **Proposed (Q3):** saved with their provenance, copied by the runtime | Restore into the stream in order |
| Its random state (`@data`'s) | Recorded by the IR runtime's contribution (below), not by the producer | Restore |
| Encoders' versions it used | In each saved item's provenance | Preserve; admission compares them (Q1) |

### The stream `@batches` and its claims (IR runtime)

At this boundary every claim the finished windows took is settled consumed,
and no window holds one. The stream records its ready items (saved, Q3), its
item ordinals and its admission policy's state. Ordinals are preserved, so
provenance and admission continue across the cut; the bounds and the
waiting machinery are reconstructed.

### Random states (held by the device adapter, owned per activity)

`@data`'s and `@training`'s states, one per device each uses, the host's
included. The IR runtime records them in its contribution, each under its
activity's name, and restores them into the new device adapter before any
call runs (C5). No other owner records a random state it does not own: the
producer's library code keeps none of its own that changes a result, since
such state is owned state (D16, scratch). PyTorch's default generator is no
owner's state and is not recorded (`test_stochastic_recomputation.py` checks
the run leaves it untouched).

### Requests and handlers (IR runtime; capabilities in section 23)

A handler that reads with protected live access keeps the unit from
advancing, so a request outstanding at this boundary reserved `@unet`'s
current version, the one the cut records. C1 does not mean no handler is
active: a handler between two of its calls still holds its protected lease,
which a cut's snapshot read does not exclude, and it may already have done
something outside the run, such as writing a sample image or a product's
file without publishing it. Preserving a request's identity does not make
re-issuing it safe. **Proposed:** the cut puts each outstanding request in
one of three states.

- **Not started.** Recorded with its identity, the trigger that made it, its
  handler and its reserved versions. Restoration re-issues it under the same
  identity before training resumes; its reserved version is the restored
  current one, so it reads what it would have read.
- **Finished.** Its outcome is recorded, with persistence's write and
  publication outcomes kept apart (`training-artifact-persistence`), and it
  is never re-issued.
- **In progress.** Valid in a cut only where its handler declares how its
  effects are replayed or reconciled, such as a product write that can be
  repeated over its unpublished file. Otherwise the cut is not valid until
  the request settles; where it cannot settle, the continuation guarantee is
  reported unavailable and the effect is never silently repeated
  (`training-capability-coordination`, "Unfinished external interaction
  cannot be recovered").

A request reserved at an older version, as a snapshot handler's can be
while training continues, also needs that snapshot captured, or it settles
before the cut. Saving the snapshot is the persistence and capture topic of
sections 18 and 23.

### Observation owner (D15)

Reported losses and other facts are history, not continuation state (G4.4:
logging history is not required unless an adaptive algorithm uses it). The
cut records nothing. If a strategy feeds a reported value back into a
decision, the owner of that decision records it.

### Persistence

A trained product and a cut are separate results: either may succeed when
the other fails (G4.4). The `@checkpoint` handler's products are not part of
the cut, and the cut is not a product.

### The IR runtime's own continuation

The repeat's iteration count, the trigger state that follows unit and
producer progress (derived from those owners' progress, so nothing extra to
record), request and claim identities, and the stage. Preserved. The
coordinator, workers, streams, events, admission state, held setups such as
module mode, compiled kernels and other scratch are process-local and
reconstructed. The executable run and the execution session's identity are
renewed: facts after restoration carry the new session, references stay the
same (G4.4).

## 4. Restoration, in order

1. **Re-check the saved strategy at launch** (`tasks.md` 24.1): the same
   accepted run, and code evidence equal to the cut's. Restoring under changed
   code is 24.5's topic; until then a difference refuses the restoration.
2. **Check eligibility** against the run's durable record of what was
   published after the cut (Q5). An established retirement of a participant
   the cut holds live makes this continuation unavailable; a record too
   incomplete to tell is reported as uncertain, never read as "nothing
   happened". Start a new continuation for everything restoration issues.
3. **Restore the authority's cut state**: the run identity and every
   reference, lifecycle and lineage. Re-materialize the frozen encoders from
   their recorded sources and compare digests. Restore `@unet`'s contents.
   Restore binding revisions and numeric versions where the digests match (Q1).
4. **Prepare as usual** (D19): routes, coverage, realizations and the storage
   identity check run again on the new objects, and publish.
5. **Restore the unit**: re-resolve members, check correspondence by name,
   build the optimizer on the final members, load its state, restore progress
   and the schedule.
6. **Restore the random states** into the device adapters, each under its
   activity's name.
7. **Restore the producer and the stream**: the traversal position, the saved
   ready items in order, the ordinals.
8. **Check readiness and renew the executable run**: a new session, the same
   references and versions. Re-issue recorded requests. Resume the training
   repeat at its next iteration.

Missing facts at any step leave restoration incomplete, and dependent work
stays unavailable; restoration never becomes a new run (`run-participant-state`,
"Same-run restoration lacks required identity facts").

## 5. Questions the trace settles

### Q1. Do logical revisions survive restoration?

**Proposed: yes, when restoration shows the participant's whole state equal
to the cut's.** The cut records a digest of each binding's complete state as
its component lists it (every parameter and persistent buffer by name, dtype,
shape and value), and for a re-materialized participant also its
materializer, settings and source evidence. Restoration compares them after
re-materializing or restoring, and only then restores the binding revision
and numeric version. Parameter values alone are not enough: a buffer, a
dtype or a different source can change what the participant computes.

Why they must survive: the saved ready items carry the encoders' versions as
provenance, and a recorded request reserved `@unet`'s version. With a new
revision, every saved item would become incomparable (D19: versions across a
bound-state replacement are incomparable, and admission gives them its
explicit disposition) and would have to be produced again, and restoration
would look like a bound-state replacement, which it is not. Same-run
restoration keeps incarnations (`training-capability-coordination`,
"Same-run restoration keeps incarnations and establishes fresh readiness").

When a digest differs, the state is not the cut's: restoration is
incomplete for that participant and is reported so, never treated as a
replacement.

Preserving the cut's versions does not settle the versions issued after
it. A resumed run almost always restores a cut the old run had already
passed, and naming the session in facts does not cover values that outlive
their session, such as a product saved at step 120 carrying `@unet`'s
version 120. Q5 settles it.

### Q2. May a declared boundary fall inside a window?

The specs allow both policies. `training-optimization` has "Snapshot uses a
quiescent optimization boundary" (no unfinished window) and "Exact
continuation needs an unfinished gradient window" (the unit supplies its
pending contributions). D20's sentence, "pending gradients appear only when
the cut is not taken at a quiescent boundary", agrees with both, so neither
D20 nor the spec needs changing. The 2026-11-28 review's point that a
quiescent cut need not be empty holds for the producer's buffer, not for
windows: a quiescent optimization boundary is defined by having no open
window.

This run declares `between_settled_iterations`, so its cut has no open
window. A cut inside a window adds the accumulated gradients (device copies),
the window's position, contributions and masses so far, its pending
non-finite norms, and the claims its contributions took but have not yet
disposed, which couples C2 to the open window. **Proposed:** both are built,
not one left for later. The unit's cut state carries the open window's
fields from the start (section 16), so supporting a boundary inside a window
never reshapes it, and section 24's protocol realizes a declared boundary
inside a window as it does one between iterations.

### Q3. What happens to items ready in the stream?

G4.4 allows saving ready results or producing them again under a rule that
keeps their identity.

- **(a) Save them. Proposed.** At most `ready` plus the items held for takers,
  a few batches of latents and conditioning, about 1 MB each in this run,
  copied by the runtime like other device storage. Exact, and needs no
  replay rule. With C3, the producer's position and random state are recorded
  after its last produced item.
- **(b) Produce them again.** The producer would keep, for each item not yet
  consumed, the position and random state from before it, so restoration
  could rewind. Exact too, but it adds a record per item and a rewind path.
- **(c) Draw each item's random numbers from a state keyed by its ordinal**
  (seed, activity, item), so producing again needs only the position. It
  changes D15's per-activity random state for producers.

(c) matters once producers overlap, since several workers drawing from one
sequential state make the draws depend on the schedule. Overlap is section
29's (and 23's) topic, so this trace adds it to section 29's inventory and
proposes (a) now.

### Q4. Does an arrangement amendment change the cut's shape?

Traced on paper with a two-stage run: at step K a declared transition
attaches an adapter (a new relationship and participant) and brings the
second stage's obligations into force (`tasks.md` 27.1). A cut after K
records stage 2, obligation revision r2, the new participant and
relationship with their states, and any retired references with their
lineage. A cut before K records stage 1 and r1. C9 forbids a cut whose owners
straddle K. So the authority's cut state needs these fields from the start,
though they do not change until 27.1: the obligation revision, the stage,
retired references, relationship states and lineage. Nothing else in the
cut's shape depends on amendments.

### Q5. What happens to identities after the cut?

Restoring a cut the run had already passed creates a second history from
that point. The old one may be partly or wholly unknown after a crash, and
restoring again later creates a third.

```text
original:   ... 95 ── 100 ── 110 ── 120        (abandoned after the crash)
                       │
restored:              └──── 110' ── 120'      (same run, its own continuation)
```

**Eligibility** is an existing rule (design G4.4, "Earlier capture versus
later restore eligibility"; `run-participant-state`, "Earlier snapshot
predates an established retirement"). If a governed change after the cut is
established to have retired a participant the cut holds live, restoring the
cut cannot make it live again; a new session does not override that, and a
successor at the same address does not stand in for it. The continuation is
reported unavailable, and a later eligible cut may be used. Where the run's
durable record after the cut is incomplete, eligibility is reported
uncertain, not assumed.

**Identities.** **Proposed and written to D19 ("Identities across
restoration"):** each identity is sorted by its lifetime and use.

| Kind | Examples | Across restoration |
| --- | --- | --- |
| Content-derived | Strategy and obligation revisions, code evidence, state digests | The same for the same content; cannot collide |
| Allocated, surviving, compared | References; numeric versions; binding and relationship revisions; units' versions; stream ordinals; request and claim identities | Carry their continuation and compare by ancestry |
| Process-local | Generation numbers; section revisions used as dependencies; preparation attempts and bases; route revisions; admission state | Renewed with the session; never compared across sessions, never recorded durably |

Comparison by ancestry:

| Comparison | Result |
| --- | --- |
| The same version, issued once | Equal |
| An earlier version on the current ancestry (at or before each divergence) | Comparable, as now |
| A version issued in an abandoned continuation after the divergence | Incomparable: admission gives it its explicit disposition under every policy, `bounded_lag` included, however close its ordinal |
| A different incarnation or binding lineage | Incomparable, as now |

A continuation names its parent and the point it diverged at, so repeated
restorations form a tree. A run never restored has one continuation, and
everything compares as it does now.

**References after a crash.** Minting past "every serial issued" has the
same problem as versions: after a crash the highest serial may be unknown.
Either a durable high-water mark is written before serials are issued, or
each minted reference carries its continuation. Section 24 chooses with the
cut protocol. Until then no reference is minted after a run's seed (no
successor can be declared before `tasks.md` 27.1), so none can be reused.

## 6. What this asks of each section

| Section | Asks |
| --- | --- |
| 15 | The authority's cut state with every field in section 3, including stage, obligation revision, retired references, relationship states and lineage; digests of each participant's whole state; the continuation in `Version` and the other allocated identities that survive restoration, compared by ancestry (Q5); restoring binding revisions and numeric versions after digest checks; minting past restored serials; incomplete restoration as a reported result |
| 16 | The unit's cut state (section 3), with an open window's fields from the start; restoring the optimizer onto re-resolved members after the correspondence check; backend coordination's cut state, empty for a single process apart from re-applied device settings |
| 18 | The producer's cut state (position, item boundary C3); saving ready items with provenance; settling the late check before a cut as before a save (C7) |
| 23 | Requests in C6's three states: re-issued under their identity if not started, recorded if finished, and in progress only where the handler declares how its effects are replayed or reconciled; a snapshot handler's reserved snapshot captured or settled before the cut |
| 24 | The `cut` word and protocol checking C1–C9, at boundaries between iterations and inside windows; the eligibility check against the run's durable record, reporting uncertainty; a new continuation per restoration; how references are never reused after a crash (Q5); restoration in section 4's order; the runtime's contribution: random states per activity, the repeat's iteration count, request and claim identities, stream ordinals |
| 29 | Inventory item: producers that overlap need random draws that do not depend on the schedule (Q3 c) |
