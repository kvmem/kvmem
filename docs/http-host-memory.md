# HTTP workers and host memory

The llama.cpp KVMem server runs inference on HTTP workers. Its automatic pool
is fixed at four workers for a single inference lane and two workers per lane
for multiple lanes (`--parallel`), independent of the host CPU count. Both
omitted and nonpositive `--threads-http` values select this default. A positive
value selects that fixed number of workers. The pool does not expand when
requests queue. With `--kvmem-trace`, the `KVMEM_STARTUP ready` log reports
`http.threads` and `http.max_threads`.

This bounds the number of allocator arenas used by successive host-KV
allocations. With the previous hardware-sized/expanding pool, a glibc CPU
reproducer retained freed KV memory in different workers' arenas and RSS grew
with independent conversations, although live storage stayed constant. A
fixed pool reuses those arenas. It does not promise that RSS immediately falls
after releasing a conversation, or that all allocator fragmentation disappears.
The pool policy is portable; the demonstrated arena mechanism is specific to
glibc and is not evidence of identical Windows or musl behavior.

The single-lane minimum leaves capacity for monitoring while a non-streaming
request and a keep-alive connection occupy workers. A fully occupied HTTP pool
queues further requests, including health requests. Increase `--threads-http`
explicitly if the expected concurrent HTTP load requires it, accounting for the
extra memory high-water marks. An explicit single worker can delay control
requests during generation.

## Returning unused memory on Linux

On glibc 2.33 and later, the llama.cpp server with KVMem enabled checks for
unused heap pages after an inference lane finishes. The HTTP listener waits
for a quiet interval, then schedules one job in the existing pool when all
lanes have been free for at least two seconds and the admission queue is empty.
The job rechecks the lanes before inspecting the heap. Busy lanes,
queued turns and continuing connections can delay reclamation.

When glibc reports at least 64 MiB of free arena memory, the worker calls
`malloc_trim(0)` at most once every five seconds. The allocator can return
unused pages anywhere in the process. Live KV records, reservations and
session state remain intact. A new document may need to fault pages back in.
This does not impose a hard limit on process RSS. A workload that never goes
idle can still retain memory across turns.

## Tests

The model-free HTTP test checks queue bounds, health traffic and streaming.
The Linux/glibc memory test uses the real host KV store, keeps a lane busy
while checking the plateau, then checks idle reclamation. It includes an optional
`--unbounded-control` diagnostic to demonstrate that the old pool fails its
memory plateau invariant.
