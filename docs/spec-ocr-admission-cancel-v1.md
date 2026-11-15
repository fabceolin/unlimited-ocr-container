---
id: OCR-SVC-1
title: Deliver authenticated admission and cancellation contract v1
status: superseded
superseded_by: OCR-SVC-2 (docs/spec-ocr-failure-reason-v1.md)
superseded_on: 2026-11-14
owner: Fabricio
repository: fabceolin/unlimited-ocr-container
baseline_commit: 0122ed1904fa6b404fec19362f495c7420796b66
required_capability: ocr-admission-cancel/v1
consumer: licityeasy Epic 77
created: 2026-08-17
---

# OCR-SVC-1 — Deliver authenticated admission and cancellation contract v1

> **Superseded on 2026-11-14 by OCR-SVC-2** (`spec-ocr-failure-reason-v1.md`). LicitaEasy corrected Epic 77
> (`licityeasy:_bmad-output/planning-artifacts/sprint-change-proposal-2026-11-14-epic-77-ocr-por-preempcao.md`):
> Kubernetes preemption is the only priority guarantee, so the consumer needs no admission and no cancel. The
> scheduling part of this spec (the opportunistic PriorityClass and zero grace on service-created Jobs) is
> delivered in `665b5bf`. The rest of this document is history and is not to be implemented.

## Purpose

The LicitaEasy OCR recovery plane needs the OCR service to admit work atomically only when a GPU slot is
available, reject submit without that admission, and cancel a request idempotently until its Kubernetes Job
is terminal or absent. The service remains the sole creator and lifecycle owner of its per-document Jobs.

This work item is the cross-repository prerequisite for LicitaEasy Epic 77. It does not move Kubernetes
workload-write permission into LicitaEasy and does not make OCR part of the nightly mutex. Kubernetes Pod
priority remains the authoritative capacity-ordering guarantee: every service-created OCR Job is
opportunistic and may be preempted by priming.

## Current Baseline

- Git commit: `0122ed1904fa6b404fec19362f495c7420796b66`.
- Deployed chart: `unlimited-ocr-0.1.0`.
- Deployed API image tag observed on 2026-08-17:
  `localhost:5000/unlimited-ocr-api:0122ed1`.
- Existing API behavior: asynchronous submit at `POST /v1/ocr/async` and poll at
  `GET /v1/ocr/async/{request_id}`.
- Missing behavior: authenticated capability discovery, atomic capacity admission, submit-with-admission,
  idempotent cancellation, and the mandatory opportunistic Job scheduling contract.

The tag above is baseline evidence only. Completion requires immutable image digests and a release receipt;
the target digests must be produced by the implementation and must not be guessed in this specification.

## Binding Capability Contract

### Authentication

- `/v1/health` may remain unauthenticated for Kubernetes probes.
- Capability, admission, submit, poll, and cancel operations require the same internal authentication
  mechanism.
- Authentication material comes from a Kubernetes Secret reference. It never appears in chart values,
  request IDs, admission IDs, Job names, labels, annotations, logs, or response bodies.
- Missing or invalid authentication returns `401` or `403` and creates no admission, file, directory, or Job.

### Capability discovery

An authenticated capability operation reports exact contract `ocr-admission-cancel/v1`. Its bounded response
also declares the admission TTL limits, whether submit consumes admission, idempotent cancel support, and
terminal-or-absent acknowledgement support.

Missing, mismatched, malformed, stale, or unauthenticated capability evidence is fail-closed for the
LicitaEasy consumer. A health response alone is not capability evidence.

### Atomic admission

The service exposes one atomic `can_admit`/admission operation with these invariants:

1. one critical section evaluates live service-owned OCR Jobs plus unexpired unconsumed admissions against
   the configured service concurrency;
2. when capacity exists, it creates one opaque, short-lived, single-use admission in process memory and
   returns its expiry;
3. when capacity does not exist, it creates no admission and returns a bounded unavailable response;
4. two concurrent callers cannot both reserve the same final slot;
5. expired, unknown, consumed, contradictory, or replayed admissions are invalid;
6. an API restart loses in-memory admissions, causing later submit to fail closed; it never reconstructs a
   bearer capability from PostgreSQL, files, Kubernetes metadata, or logs;
7. admission IDs and authentication values are never logged or persisted.

The P0 deployment remains one API replica. Any future replica increase requires a replacement atomic
admission authority before it is allowed; per-process locks across replicas are insufficient.

### Submit with admission

`POST /v1/ocr/async` preserves its exact-PDF multipart contract but additionally requires one valid
admission. The service atomically consumes the admission before Job creation.

- A submit without admission, with an expired/unknown/consumed admission, or after capacity contradiction
  creates no Job and leaves no accepted request.
- One admission can create at most one request and one Kubernetes Job.
- Retrying the same consumed admission cannot create another Job.
- The successful response retains `request_id` and also returns the service-owned Job name and UID.
- The service persists only the existing bounded scratch/evidence necessary for OCR. It does not expose the
  admission value in a Job, response log, or error.

### Poll

The existing bounded asynchronous poll remains authoritative for `queued`, `running`, terminal success, and
terminal failure. It remains authenticated and preserves the existing consume-on-success behavior unless an
explicit, tested compatibility change is approved.

Poll responses must distinguish a Job that exists but is still Pending from a running Job. They must not
call a Pending GPU Job “running” merely because the Job object is active.

### Idempotent cancel

The service exposes authenticated `cancel(request_id)` owned by the same request identity used for poll.

- Unknown/already-absent and already-terminal requests converge successfully.
- For a Pending or Running Job, cancel requests deletion through the service's Kubernetes identity and waits
  only within a configured finite acknowledgement deadline.
- Success is acknowledged only when the service-owned Job is terminal or absent.
- Repeating cancel after success remains successful and creates no replacement Job.
- A timeout or Kubernetes API failure returns a bounded non-success response; it must not claim terminal or
  absent.
- Cancellation cleans or retains request scratch data according to a declared bounded policy without
  returning OCR text in the control response.

## Mandatory Kubernetes Job Shape

Every Job created by the API must render and be created with:

- `priorityClassName: licityeasy-ocr-opportunistic`;
- `terminationGracePeriodSeconds: 0` on its Pod template;
- `restartPolicy: Never`;
- `backoffLimit: 0`;
- exactly one `nvidia.com/gpu` request and limit;
- the existing closed OCR component labels plus bounded request correlation that contains no credential or
  document content;
- finite `activeDeadlineSeconds` covering Pending plus Running time;
- finite TTL cleanup after completion;
- the existing non-privileged runtime and only the storage mounts required by this service.

The service must not create a second wrapper Job. The one API-owned per-document GPU Job is the only
intentional workload object for OCR.

## Acceptance Criteria

### AC1 — Capability and authentication fail closed

Given the immutable API image is running,
when an authenticated consumer queries capabilities,
then it receives exact `ocr-admission-cancel/v1` and the bounded admission/cancel feature declaration.

Given credentials are absent or invalid,
when capability, admission, submit, poll, or cancel is called,
then the operation is refused and no admission, request, file, or Job is created.

### AC2 — Admission is atomic, finite, single-use, and memory-only

Given only one service slot remains,
when two admission requests race,
then exactly one receives an admission and the other receives unavailable.

Given an admission is expired, consumed, replayed, unknown, or lost through API restart,
when submit attempts to use it,
then submit is refused before Job creation.

Given service state and logs are inspected,
when an admission is granted or consumed,
then the value exists only in process memory and is absent from files, Kubernetes objects, logs, and
responses other than the one grant response.

### AC3 — Submit consumes admission and creates exactly one bounded Job

Given one valid admission and one exact PDF,
when submit succeeds,
then it consumes that admission, creates exactly one Job, and returns the request ID plus Job name/UID.

Given submit has no valid admission,
when it is called repeatedly,
then zero Jobs are created.

Given the created Job is inspected,
when its server-admitted Pod template is compared with this specification,
then its GPU, priority, grace, restart, retry, deadline, TTL, label, and secret boundaries all match.

### AC4 — Cancel converges only on terminal or absent

Given a request's Job is Pending or Running,
when cancel is called,
then the service requests deletion and acknowledges success only after terminal-or-absent observation.

Given cancel is repeated for the same terminal or absent request,
when it is called again,
then it succeeds idempotently and creates no Job.

Given Kubernetes cannot confirm terminal or absent inside the bounded deadline,
when cancel returns,
then it returns a bounded non-success result and never fabricates acknowledgement.

### AC5 — Scheduler priority remains externally provable

Given a service-owned OCR Job is admitted on the destination cluster,
when its Pod is inspected,
then its server-populated priority corresponds to `licityeasy-ocr-opportunistic` and is strictly below the
live priming Pod priority.

The LicitaEasy Epic 77 live preemption smoke owns proof that priming queues ahead of or preempts this Pod;
this service work item owns the Job shape that makes that proof possible.

### AC6 — Release evidence is immutable and consumable

Given all automated tests and the focused service smoke pass,
when `OCR-SVC-1` is proposed as complete,
then a release receipt records:

- service Git commit;
- immutable API image name and digest;
- immutable OCR worker image name and digest;
- chart version and deployed Helm revision;
- authenticated capability response version;
- admission race, invalid-submit, repeated-cancel, and Job-shape test results;
- one successful terminal-or-absent cancellation observation; and
- known limitations or blockers.

LicitaEasy Epic 77 remains suspended and unpromoted if any field is missing, mutable, mismatched, or failed.

## Test Plan

Automated tests must cover, without requiring a real GPU:

- authentication denial on every control operation;
- exact capability response and mismatch handling;
- concurrent last-slot admission race;
- TTL expiry, replay, consumption, and restart-loss behavior;
- submit without/with invalid admission creates zero Jobs;
- exactly one Job from one valid admission;
- Pending versus Running poll classification;
- cancel of Pending, Running, terminal, and absent Jobs;
- repeated cancel convergence and bounded cancel timeout;
- complete Job object shape, including PriorityClass and zero grace;
- secret/admission redaction in structured logs and error paths; and
- Helm rendering of API configuration and service-created Job settings.

Focused cluster smoke must use immutable images, a disposable request, and the existing internal namespace.
It must not unsuspend LicitaEasy OCR recovery and must not claim the later cross-repository priming-preemption
smoke complete.

## Delivery and Dependency Order

1. Implement and review this work item in `fabceolin/unlimited-ocr-container`.
2. Publish immutable API and worker image digests.
3. Deploy the compatible chart revision with the opportunistic PriorityClass already available.
4. Produce and accept the `OCR-SVC-1` release receipt.
5. Only then promote LicitaEasy Epic 77 for implementation/live integration.
6. LicitaEasy Story 77.6 performs the final one-document, cutoff, Running OCR Job, Pending/blocked CUDA NER,
   and native scheduler-preemption gates before its recurring schedule can be enabled.

LicitaEasy Epics 75 and 76 do not depend on this release and may proceed independently.

## Non-Goals

- No second OCR service or HTTP client.
- No database-backed admission token store in P0.
- No multi-replica API admission without a shared atomic authority.
- No LicitaEasy Kubernetes workload-write permission.
- No OCR participation in the nightly Argo mutex.
- No raw PDF or OCR text in capability, admission, cancel, logs, or release receipts.
- No claim that OCR text is correct or that a returned text means recovery succeeded.
- No enablement of the LicitaEasy recurring OCR schedule in this repository.

## Completion Gate

`OCR-SVC-1` may move from `planned` to `done` only when the immutable release receipt exists and every
acceptance criterion above has passing evidence. Code merged without the deployed capability and receipt is
not completion.
