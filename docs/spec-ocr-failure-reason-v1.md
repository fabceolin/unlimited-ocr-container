---
id: OCR-SVC-2
title: Name why an OCR Job failed (failure-reason contract v1)
status: implemented-in-code
owner: Fabricio
repository: fabceolin/unlimited-ocr-container
baseline_commit: 665b5bf
required_capability: ocr-failure-reason/v1
consumer: licityeasy Epic 77 (Stories 77.3 and 77.6)
supersedes: OCR-SVC-1 (docs/spec-ocr-admission-cancel-v1.md)
created: 2026-11-14
---

# OCR-SVC-2 — Name why an OCR Job failed

## Purpose

LicitaEasy drains its catalog of scanned editais through `POST /v1/ocr/async` and its poll. Every
service-created OCR Job runs at PriorityClass `licityeasy-ocr-opportunistic` (`value: -100`,
`preemptionPolicy: Never`) with `terminationGracePeriodSeconds: 0`, so priming preempts it as soon as it
needs the card. The consumer keeps a finite attempt budget per document. It must not spend an attempt on
a preemption, and it must not retry forever a document that fails while it runs.

Before this change, every Job ran with `backoffLimit: 0` and the poll returned a plain HTTP 502
(`{"detail": "OCR job failed: ..."}`) for every failure. A preempted Job looked the same as a broken PDF.

This item replaces OCR-SVC-1. The consumer does not need capacity admission or cancel (see the superseded
spec), only the reason of a failure.

## Contract

### Capability

`GET /v1/health` returns `{"status": "ok", "capabilities": ["ocr-failure-reason/v1"]}`. A consumer refuses
an image whose response does not list `ocr-failure-reason/v1`.

### Failed Job

For a failed Job, `GET /v1/ocr/async/{request_id}` (and the synchronous `POST /v1/ocr`) return HTTP 502 with
this JSON body:

| Field | Value |
| --- | --- |
| `request_id` | the request id |
| `status` | `"failed"` |
| `reason` | one of `preempted`, `deadline_exceeded`, `error` (closed) |
| `ran` | `true` when the OCR worker container started before the failure |
| `detail` | a human-readable string, kept for old clients |

- `preempted`: a pod of the Job had condition `DisruptionTarget` (scheduler preemption or kubelet
  eviction). The Job carries a `podFailurePolicy` rule `onPodConditions: DisruptionTarget → FailJob`, so its
  `Failed` condition has reason `PodFailurePolicy`. A Job created before this change has no rule; the
  service then reads the pod condition.
- `deadline_exceeded`: the Job `Failed` condition has reason `DeadlineExceeded`
  (`activeDeadlineSeconds`, which grows with the page count).
- `error`: any other failure, for example a worker exit code.
- `ran`: true when a pod of the Job reached `Running` or a container has a start time, or when the SGLang
  server log `sglang-api-<request_id>.log` exists in the host log dir. The worker opens that log as soon as
  it starts (`scripts/gpu_infer.py`), so the signal survives the deletion of the pod by the deadline. The
  API pod mounts the host log dir read-only at `/log` (`OCR_API_LOG_DIR`).

### Consumer rule (informative)

`preempted`, and `deadline_exceeded` with `ran=false`, spend no attempt: the document never got a card, or
lost it. `error`, and `deadline_exceeded` with `ran=true`, spend an attempt.

### Unchanged

- `backoffLimit: 0`, `restartPolicy: Never`, one GPU per Job, the PriorityClass and zero grace.
- `queued` / `running` / 200 / 404 of the poll, the Job TTL (`OCR_JOB_TTL_SECONDS`, default 600 s) and
  "only a successful read cleans up the Job".
- `X-API-Key` when `OCR_API_KEY` is set.

## Release evidence (required by licityeasy Story 77.6)

1. Git commit of this change, and the immutable API and worker image digests built from it.
2. Chart revision of the deployed `unlimited-ocr` release.
3. `GET /v1/health` response with `ocr-failure-reason/v1`.
4. A smoke receipt with one preempted Job (`reason: preempted`) and one failing Job (`reason: error`).

## Tests

`tests/test_failure_reason.py`: the Job rule, the reason from each `Failed` condition, the pod fallback for
old Jobs, `ran` from the pods and from the server log, the 502 body of the poll, and the health capability.
