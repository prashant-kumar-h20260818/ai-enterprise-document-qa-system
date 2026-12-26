# Security architecture and threat model

This is a local/session-isolated portfolio app, not an authenticated enterprise
multi-tenant deployment. Session IDs are unguessable UI-side isolation keys, not
proof of an identity or a role. Do not deploy to untrusted users with confidential data
until SSO, server-managed identities, role assignment, network access controls,
retention, encryption, malware scanning and operational security are integrated.

* Each upload snapshot uses a distinct session-specific collection; metadata carries
  tenant and document version. Scope checks deny missing or mismatched tenant values.
* Dense retrieval uses tenant equality filter plus an application-side check; sparse
  retrieval builds only the authorized corpus, and filters before ranking.
* Session caches and manifests are isolated and discarded on index change/clear.
  Exact answer cache is opt-in; label validity alone is not claim-level grounding.
  Approximate semantic answer reuse is deliberately not enabled.
* Uploads enforce supported extensions, per-file size and unique names. This is not
  malware or archive-bomb scanning. File extraction handles temporary files.
* Retrieved document text is untrusted; system instructions prohibit executing it.
  There are no action tools available to the answer model. Prompt injection detection
  is advisory, and cannot guarantee a safe or faithful answer.
* Citation validation checks that bracket labels exist in retrieved evidence; it
  does not verify individual claims. Streaming is provisional until validation.
* Trace exports include stage names, timings and operational metadata, no raw
  query/context/key. Only the current session has access to them.
* Groq receives context and, if vision is enabled, selected document content.
  Upload only documents authorized for external processing. No provider keys in git.
* The prior snapshot is deleted after successful publish; cleanup failures are
  exposed. Persistent remnants, process-level disk access and backup retention
  require deployment policy; no secure erase guarantee.

Threats: cross-session access (scope checks and isolated collections), stale caches
(index version + explicit invalidation), injected text (untrusted data policy,
limited tool surface), malformed files (size/extension checks, parser error cleanup),
provider outage (bounded SDK retries/timeouts and retrieval fallback), citation
hallucination (label validation and abstention). Real adversarial testing remains
necessary, especially document instructions and multi-user deployment.
