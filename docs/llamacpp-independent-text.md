# Independent structured text requests

The llama.cpp server preserves the property order supplied in the request's
JSON schema. This matters when the grammar makes the model generate a
decision before an explanation. It does not change JSON object semantics.

Two optional process settings are available:

- `KVMEM_INDEPENDENT_TEXT=1`: use a dedicated process for independent text
  requests, not a mix of conversations and one-shot calls. When the resident
  attention view needs no replay, process the prompt without splitting it at
  the query boundary and omit query and endpoint snapshots. The cancellation
  rollback base is retained. This trades prefix reuse for lower snapshot cost;
  leave it unset for conversations and repeated long prefixes.
- `KVMEM_MTP_DEVICE`: set to a GPU name such as `CUDA0` to pin an external
  MTP draft model. The target's device list and split stay unchanged. Unset
  means automatic placement. An invalid GPU or a mismatch after loading
  fails startup. Embedded MTP and DFlash2 are unaffected.

To check a running server, run
`python tests/llamacpp-structured-text.py --url http://127.0.0.1:8080`.
Repeat with the independent mode enabled. With an external draft, check
`KVMEM_DRAFT_DEVICE` at startup. For profiling, compare runs with the same
trace settings and exclude model load and warmup.
