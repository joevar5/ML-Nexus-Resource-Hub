// Deep Dives (#deep-dives): 28 numbered cards in 4 tracks (same frame as #system-design), and a code-trace page per topic (#deep-dives/<id>).
// Data: LAYERS below (one entry per track) (topics with `id` open animations/deep-dives/<id>.trace.json; `core` opens the older
// Learn the core panel). Trace schema: animations/deep-dives/TRACE.md. Progress: localStorage['dd-trace'].
// The Tailwind CDN rescans the page on DOM changes, so this re-renders only on clicks and slider input.
(function () {
    // 28 days in 4 weeks of 7 (the same frame as #system-design). Day n = position in this list.
    const LAYERS = [
        { title: 'Serving LLMs', blurb: 'One server turning requests into tokens, then many servers sharing KV cache.',
          topics: [{ id: 'vllm-v1-engine', tag: 'engine', title: 'vLLM V1 engine', sub: 'token budget · KV blocks' }, { id: 'sglang-radix', tag: 'prefix', title: 'SGLang', sub: 'RadixAttention · overlap scheduler' }, { id: 'eagle-spec-decoding', tag: 'decode', title: 'Speculative decoding', sub: 'EAGLE drafts · rejection sampler' }, { id: 'flashinfer', tag: 'kernel', title: 'FlashInfer', sub: 'attention kernels for serving' }, { id: 'nvidia-dynamo', tag: 'routing', title: 'NVIDIA Dynamo', sub: 'KV-aware routing · disaggregation' }, { id: 'lmcache-tiers', tag: 'kv tiers', title: 'LMCache', sub: 'GPU → CPU → disk KV tiers' }, { id: 'llm-d-gateway', tag: 'gateway', title: 'llm-d gateway', sub: 'model-aware load balancing' }] },
        { title: 'GPUs and training', blurb: 'The code that runs on the GPU, and many GPUs acting as one.',
          topics: [{ id: 'torch-compile', tag: 'compiler', title: 'torch.compile', sub: 'Dynamo → Inductor → Triton' }, { id: 'triton-matmul', tag: 'kernel', title: 'Triton', sub: 'tiling one matmul' }, { id: 'fsdp2', tag: 'sharding', title: 'FSDP2 and DTensor', sub: 'per-parameter sharding' }, { id: 'nccl-allreduce', tag: 'collective', title: 'NCCL all-reduce', sub: 'ring vs tree' }, { id: 'deepep-moe', tag: 'moe', title: 'DeepEP', sub: 'MoE dispatch and combine' }, { id: 'async-checkpoint', tag: 'checkpoint', title: 'Async checkpoints', sub: 'save without stalling' }, { core: 'deep-dives/kubernetes-dra', tag: 'scheduling', title: 'Kubernetes DRA', sub: 'claims, classes, slices' }] },
        { title: 'Data, messaging and RPC', blurb: 'The storage, streams and calls that ML platforms sit on.',
          topics: [{ core: 'deep-dives/kafka-4-share-groups', tag: 'queue', title: 'Kafka share groups', sub: 'queues on Kafka' }, { core: 'deep-dives/redis-8-io-threads', tag: 'cache', title: 'Redis 8 I/O threads', sub: 'more cores, one main thread' }, { core: 'deep-dives/postgres-18-async-io', tag: 'storage', title: 'Postgres 18 async I/O', sub: 'io_uring and workers' }, { core: 'deep-dives/turbopuffer-ann-v3', tag: 'vectors', title: 'turbopuffer ANN v3', sub: '100B vectors on object storage' }, { core: 'deep-dives/databricks-grpc-load-balancing', tag: 'rpc', title: 'gRPC load balancing', sub: 'client-side over xDS' }, { id: 'caching-patterns', tag: 'caching', title: 'Caching patterns', sub: 'thundering herd' }, { id: 'backpressure', tag: 'overload', title: 'Backpressure', sub: 'load shedding under overload' }] },
        { title: 'Distributed systems core', blurb: 'The ideas under every design, each traced through a real system.',
          topics: [{ id: 'raft-etcd', tag: 'consensus', title: 'Raft inside etcd', sub: 'leader election · log replication' }, { id: 'quorum-replication', tag: 'replication', title: 'Quorums, R + W > N', sub: 'leaderless replication' }, { id: 'lsm-vs-btree', tag: 'storage', title: 'LSM tree vs B-tree', sub: 'storage engines' }, { id: 'isolation-levels', tag: 'isolation', title: 'Isolation levels', sub: 'what each one allows' }, { id: 'sharding-rebalancing', tag: 'sharding', title: 'Sharding and rebalancing', sub: 'moving data live' }, { id: 'idempotency-outbox', tag: 'exactly-once', title: 'Idempotency and the outbox', sub: 'exactly-once effects' }, { id: 'sagas-vs-2pc', tag: 'transactions', title: 'Sagas vs two-phase commit', sub: 'transactions across services' }] }
    ];
    // Pure helpers, checked by scripts/check-animations.js.
    const logic = {
        // Nodes shown at a zoom level: their own level or below, plus anything the stop lights up.
        visible: (nodes, zoom, on = []) => Object.keys(nodes).filter(id => (nodes[id].z || 0) <= zoom || on.includes(id)),
        // Progress per trace: { "<stop index>": picked option, _n: number of stops }. Done = every checkpoint answered.
        done: (p = {}) => !!p._n && Object.keys(p).filter(k => k !== '_n').length >= p._n
    };
    // One line drawing per topic (viewBox 0 0 86 50, stroke only; .b = card fill, .f = accent fill, .f.soft = tinted). Keyed by id, or the core's last path part.
    const ICONS = {
        'vllm-v1-engine': '<path d="M26.4 17.3A10 10 0 1 1 18.3 15.2"/><path d="M14.5 18.4L18.3 15.2L13.6 13.5"/><circle class="f" cx="20" cy="25" r="2.5"/><path d="M34 25h6"/><rect class="f soft" x="44" y="12" width="8" height="10" rx="1.5"/><rect class="f soft" x="54" y="12" width="8" height="10" rx="1.5"/><rect class="f soft" x="64" y="12" width="8" height="10" rx="1.5"/><rect x="74" y="12" width="8" height="10" rx="1.5"/><rect class="f soft" x="44" y="26" width="8" height="10" rx="1.5"/><rect x="54" y="26" width="8" height="10" rx="1.5"/><rect x="64" y="26" width="8" height="10" rx="1.5"/><rect x="74" y="26" width="8" height="10" rx="1.5"/>',
        'sglang-radix': '<circle class="f" cx="9" cy="25" r="3"/><path d="M12 25h14"/><circle class="f" cx="29" cy="25" r="3"/><path d="M32 23l14-9M32 27l14 9"/><circle class="b" cx="49" cy="13" r="3"/><circle class="f" cx="49" cy="37" r="3"/><path d="M52 13h12M52 36l12-6M52 38l12 6"/><rect x="64" y="9" width="16" height="8" rx="2"/><rect class="f soft" x="64" y="26" width="16" height="8" rx="2"/><rect class="f soft" x="64" y="40" width="16" height="8" rx="2"/>',
        'eagle-spec-decoding': '<rect x="4" y="9" width="11" height="10" rx="2"/><rect x="18" y="9" width="11" height="10" rx="2"/><rect class="f soft" x="34" y="9" width="11" height="10" rx="2" stroke-dasharray="2 2"/><rect class="f soft" x="48" y="9" width="11" height="10" rx="2" stroke-dasharray="2 2"/><rect x="62" y="9" width="11" height="10" rx="2" stroke-dasharray="2 2"/><path d="M35 33l3 3 6-6M49 33l3 3 6-6M63 30l6 6M69 30l-6 6"/><path d="M4 43h76" stroke-dasharray="1 3"/>',
        'flashinfer': '<path class="f soft" d="M18 7h7v7h7v7h7v7h7v7h7v7H18z"/><rect x="18" y="7" width="35" height="35" rx="1.5"/><path d="M25 7v35M32 7v35M39 7v35M46 7v35M18 14h35M18 21h35M18 28h35M18 35h35" stroke-width=".6"/><path class="f" d="M71 9l-8 16h6l-3 14 10-19h-6l4-11z"/>',
        'nvidia-dynamo': '<path d="M4 25l9-9 9 9-9 9z"/><circle class="f" cx="13" cy="25" r="2"/><path d="M22 25h5M27 25V12h8M27 25v13h8"/><rect x="35" y="6" width="22" height="12" rx="2"/><rect x="35" y="32" width="22" height="12" rx="2"/><path d="M40 12h12M40 38h7" stroke-width=".9"/><path d="M57 12h12v26H57" stroke-dasharray="2 2"/><rect class="f" x="66" y="20" width="6" height="9" rx="1"/><path d="M60 35l-3 3 3 3"/>',
        'lmcache-tiers': '<rect x="5" y="15" width="18" height="18" rx="2"/><rect class="f soft" x="10" y="20" width="8" height="8"/><path d="M9 11v4M14 11v4M19 11v4M9 33v4M14 33v4M19 33v4"/><path d="M27 24h7M31 21l3 3-3 3"/><rect x="37" y="18" width="19" height="12" rx="1"/><path d="M41 22v4M46 22v4M51 22v4M40 30v3M53 30v3"/><path d="M59 24h6M62 21l3 3-3 3"/><ellipse cx="75" cy="15" rx="7" ry="3"/><path d="M68 15v18c0 1.7 3.1 3 7 3s7-1.3 7-3V15"/><path d="M68 24c0 1.7 3.1 3 7 3s7-1.3 7-3"/>',
        'llm-d-gateway': '<path d="M5 41V17a8 8 0 0 1 16 0v24"/><path d="M2 41h22"/><circle class="f" cx="13" cy="20" r="2"/><path d="M21 29h7M28 29L40 12M28 29h12M28 29l12 15"/><rect x="42" y="8" width="38" height="8" rx="2"/><rect class="f soft" x="42" y="8" width="29" height="8" rx="2"/><rect x="42" y="25" width="38" height="8" rx="2"/><rect class="f" x="42" y="25" width="9" height="8" rx="2"/><rect x="42" y="40" width="38" height="8" rx="2"/><rect class="f soft" x="42" y="40" width="20" height="8" rx="2"/>',
        'torch-compile': '<circle class="b" cx="9" cy="13" r="4"/><circle class="b" cx="9" cy="37" r="4"/><circle class="b" cx="25" cy="25" r="4"/><path d="M12 15l9 7M12 35l9-7"/><path d="M31 25h14M41 21l4 4-4 4"/><rect x="50" y="10" width="31" height="30" rx="3"/><path class="f" d="M68 14l-8 12h5l-2 10 9-13h-5l2-9z"/>',
        'triton-matmul': '<rect x="44" y="3" width="36" height="13" rx="1.5"/><rect class="f soft" x="57" y="3" width="9" height="13"/><rect x="5" y="20" width="32" height="27" rx="1.5"/><rect class="f soft" x="5" y="29" width="32" height="9"/><rect x="44" y="20" width="36" height="27" rx="1.5"/><path d="M57 20v27M66 20v27M44 29h36M44 38h36" stroke-dasharray="1.5 2"/><rect class="f" x="57" y="29" width="9" height="9"/>',
        'fsdp2': '<rect x="6" y="5" width="22" height="40" rx="2"/><path d="M6 15h22M6 25h22M6 35h22"/><rect class="f soft" x="6" y="5" width="22" height="10" rx="2"/><path d="M28 25h12M40 8v36M40 8h14M40 20h14M40 32h14M40 44h14"/><rect x="54" y="4" width="26" height="8" rx="2"/><rect class="f" x="57" y="6" width="4" height="4" rx=".5"/><rect x="54" y="16" width="26" height="8" rx="2"/><rect class="f" x="62" y="18" width="4" height="4" rx=".5"/><rect x="54" y="28" width="26" height="8" rx="2"/><rect class="f" x="67" y="30" width="4" height="4" rx=".5"/><rect x="54" y="40" width="26" height="8" rx="2"/><rect class="f" x="72" y="42" width="4" height="4" rx=".5"/>',
        'nccl-allreduce': '<circle cx="22" cy="25" r="15"/><rect class="b" x="18.5" y="6.5" width="7" height="7" rx="1.5"/><rect class="b" x="33.5" y="21.5" width="7" height="7" rx="1.5"/><rect class="b" x="18.5" y="36.5" width="7" height="7" rx="1.5"/><rect class="b" x="3.5" y="21.5" width="7" height="7" rx="1.5"/><path class="f" d="M32.6 14.4m-1.6-1.6l3.2 1.6-3.2 1.6z" transform="rotate(45 32.6 14.4)"/><path class="f" d="M32.6 35.6m-1.6-1.6l3.2 1.6-3.2 1.6z" transform="rotate(135 32.6 35.6)"/><path class="f" d="M11.4 35.6m-1.6-1.6l3.2 1.6-3.2 1.6z" transform="rotate(225 11.4 35.6)"/><path class="f" d="M11.4 14.4m-1.6-1.6l3.2 1.6-3.2 1.6z" transform="rotate(315 11.4 14.4)"/><path d="M64 10L54 26M64 10l10 16M54 26l-5 15M54 26l5 15M74 26l-5 15M74 26l5 15"/><circle class="f" cx="64" cy="9" r="3.5"/><circle class="b" cx="54" cy="26" r="3"/><circle class="b" cx="74" cy="26" r="3"/><circle class="b" cx="49" cy="42" r="3"/><circle class="b" cx="59" cy="42" r="3"/><circle class="b" cx="69" cy="42" r="3"/><circle class="b" cx="79" cy="42" r="3"/>',
        'deepep-moe': '<rect x="4" y="11" width="9" height="6" rx="1.5"/><rect x="4" y="22" width="9" height="6" rx="1.5"/><rect x="4" y="33" width="9" height="6" rx="1.5"/><path d="M13 14L50 7M13 14l37 21M13 25l37-6M13 25l37 22M13 36l37-17M13 36l37 11" stroke-width=".9"/><rect x="50" y="3" width="15" height="8" rx="2"/><rect class="f soft" x="50" y="15" width="15" height="8" rx="2"/><rect x="50" y="27" width="15" height="8" rx="2"/><rect class="f soft" x="50" y="39" width="15" height="8" rx="2"/><path d="M65 19l9 6M65 43l9-18"/><circle class="f" cx="77" cy="25" r="4"/>',
        'async-checkpoint': '<rect x="4" y="8" width="10" height="9" rx="1.5"/><rect class="f soft" x="17" y="8" width="10" height="9" rx="1.5"/><rect x="30" y="8" width="10" height="9" rx="1.5"/><rect x="43" y="8" width="10" height="9" rx="1.5"/><rect x="56" y="8" width="10" height="9" rx="1.5"/><rect x="69" y="8" width="10" height="9" rx="1.5"/><path d="M22 17v10"/><rect x="18" y="29" width="40" height="9" rx="1.5" stroke-dasharray="2 2"/><path d="M58 33.5h6M61 30.5l3 3-3 3"/><ellipse cx="75" cy="27" rx="7" ry="3"/><path d="M68 27v12c0 1.7 3.1 3 7 3s7-1.3 7-3V27"/>',
        'kubernetes-dra': '<path d="M15 13l10 6v12l-10 6-10-6V19z"/><circle class="f" cx="15" cy="25" r="2.5"/><path d="M25 25h8"/><path d="M33 18h17l6 7-6 7H33z"/><circle cx="39" cy="25" r="1.6"/><path d="M43 23h6M43 27h4" stroke-width=".9"/><path d="M56 25h6"/><rect x="62" y="15" width="20" height="20" rx="2"/><rect class="f soft" x="67" y="20" width="10" height="10"/><path d="M66 12v3M72 12v3M78 12v3M66 35v3M72 35v3M78 35v3"/>',
        'kafka-4-share-groups': '<rect x="4" y="7" width="77" height="11" rx="2"/><path d="M15 7v11"/><path d="M26 7v11"/><path d="M37 7v11"/><path d="M48 7v11"/><path d="M59 7v11"/><path d="M70 7v11"/><rect class="f soft" x="15" y="7" width="11" height="11"/><rect class="f soft" x="37" y="7" width="11" height="11"/><rect class="f soft" x="48" y="7" width="11" height="11"/><path d="M20 37V18M42 37V18M64 37l-10-19" stroke-dasharray="2 2"/><circle class="b" cx="20" cy="41" r="4.5"/><circle class="b" cx="42" cy="41" r="4.5"/><circle class="b" cx="64" cy="41" r="4.5"/>',
        'redis-8-io-threads': '<path d="M4 11c3-4 6 4 9 0s6 4 9 0s6 4 9 0"/><path d="M4 25c3-4 6 4 9 0s6 4 9 0s6 4 9 0"/><path d="M4 39c3-4 6 4 9 0s6 4 9 0s6 4 9 0"/><path d="M33 11l14 10M33 25h13M33 39l14-10"/><circle cx="62" cy="25" r="14"/><path class="f" d="M64 15l-7 11h5l-2 9 8-12h-5l2-8z"/>',
        'postgres-18-async-io': '<path class="f soft" d="M25.0 8.0A17 17 0 0 1 37.0 13.0L31.4 18.6A9 9 0 0 0 25.0 16.0z"/><path class="f soft" d="M37.0 13.0A17 17 0 0 1 42.0 25.0L34.0 25.0A9 9 0 0 0 31.4 18.6z"/><path class="f soft" d="M42.0 25.0A17 17 0 0 1 37.0 37.0L31.4 31.4A9 9 0 0 0 34.0 25.0z"/><circle cx="25" cy="25" r="17"/><circle cx="25" cy="25" r="9"/><path d="M34.0 25.0L42.0 25.0"/><path d="M31.4 31.4L37.0 37.0"/><path d="M25.0 34.0L25.0 42.0"/><path d="M18.6 31.4L13.0 37.0"/><path d="M16.0 25.0L8.0 25.0"/><path d="M18.6 18.6L13.0 13.0"/><path d="M25.0 16.0L25.0 8.0"/><path d="M31.4 18.6L37.0 13.0"/><path d="M46 25h11M54 22l3 3-3 3"/><ellipse cx="72" cy="14" rx="9" ry="3.5"/><path d="M63 14v22c0 1.9 4 3.5 9 3.5s9-1.6 9-3.5V14"/><path d="M63 25c0 1.9 4 3.5 9 3.5s9-1.6 9-3.5"/>',
        'turbopuffer-ann-v3': '<circle class="b" cx="8" cy="12" r="1.8"/><circle class="b" cx="16" cy="32" r="1.8"/><circle class="b" cx="22" cy="9" r="1.8"/><circle class="b" cx="28" cy="40" r="1.8"/><circle class="b" cx="12" cy="43" r="1.8"/><circle class="b" cx="40" cy="14" r="1.8"/><circle class="b" cx="44" cy="34" r="1.8"/><circle class="b" cx="6" cy="26" r="1.8"/><circle cx="29" cy="23" r="10" stroke-dasharray="2 2"/><circle class="f" cx="29" cy="23" r="2.6"/><circle class="f soft" cx="24" cy="19" r="2"/><circle class="f soft" cx="34" cy="27" r="2"/><circle class="f soft" cx="33" cy="17" r="2"/><path d="M46 25h8M51 22l3 3-3 3"/><path d="M59 14h22l-3 28H62z"/><ellipse cx="70" cy="14" rx="11" ry="3.5"/><path d="M61 24h18" stroke-width=".9"/>',
        'databricks-grpc-load-balancing': '<rect x="30" y="3" width="22" height="9" rx="2" stroke-dasharray="2 2"/><path d="M41 12v6H13v4" stroke-dasharray="2 2"/><rect x="4" y="22" width="19" height="16" rx="2"/><circle class="f" cx="13.5" cy="30" r="2.5"/><path d="M23 30L60 15M23 30h37M23 30l37 14"/><rect class="f soft" x="60" y="11" width="21" height="8" rx="2"/><rect x="60" y="26" width="21" height="8" rx="2"/><rect class="f soft" x="60" y="40" width="21" height="8" rx="2"/>',
        'caching-patterns': '<path d="M5 7L29 25" stroke-width=".9"/><circle class="b" cx="5" cy="7" r="1.8"/><path d="M5 16L29 25" stroke-width=".9"/><circle class="b" cx="5" cy="16" r="1.8"/><path d="M5 25L29 25" stroke-width=".9"/><circle class="b" cx="5" cy="25" r="1.8"/><path d="M5 34L29 25" stroke-width=".9"/><circle class="b" cx="5" cy="34" r="1.8"/><path d="M5 43L29 25" stroke-width=".9"/><circle class="b" cx="5" cy="43" r="1.8"/><rect x="30" y="14" width="20" height="22" rx="2.5"/><path class="f" d="M41 17l-5 9h4l-2 7 6-10h-4l2-6z"/><path d="M50 25h12" stroke-dasharray="2 2"/><ellipse cx="73" cy="15" rx="8" ry="3"/><path d="M65 15v20c0 1.7 3.6 3 8 3s8-1.3 8-3V15"/>',
        'backpressure': '<path d="M3 25h11M11 22l3 3-3 3"/><rect x="16" y="16" width="44" height="18" rx="2"/><rect class="f soft" x="19" y="19" width="5" height="12" rx="1"/><rect class="f soft" x="26" y="19" width="5" height="12" rx="1"/><rect class="f soft" x="33" y="19" width="5" height="12" rx="1"/><rect class="f soft" x="40" y="19" width="5" height="12" rx="1"/><rect class="f soft" x="47" y="19" width="5" height="12" rx="1"/><path d="M64 12v26" stroke-width="2.6"/><path d="M58 8H26M29 5l-3 3 3 3"/><path d="M60 25h4"/><path d="M72 25h10M79 22l3 3-3 3"/><rect x="18" y="40" width="5" height="5" rx="1" stroke-dasharray="1.5 1.5"/><rect x="27" y="43" width="5" height="5" rx="1" stroke-dasharray="1.5 1.5"/><path d="M16 36l3 3"/>',
        'raft-etcd': '<path d="M38 3l2 4 3-3 3 3 2-4v6H38z"/><circle class="f" cx="43" cy="16" r="6"/><path d="M38 20L16 35M40 22l-7 15M46 22l7 15M48 20l22 15"/><circle class="b" cx="14" cy="38" r="5"/><circle class="b" cx="31" cy="42" r="5"/><circle class="b" cx="55" cy="42" r="5"/><circle class="b" cx="72" cy="38" r="5"/>',
        'quorum-replication': '<path d="M34.4 3.7A23 23 0 0 1 52.4 46.0"/><path d="M59.1 38.5A21 21 0 0 1 26.0 12.7" stroke-dasharray="2.5 2"/><circle class="f soft" cx="43.0" cy="8.0" r="4.5"/><circle class="f soft" cx="59.2" cy="19.7" r="4.5"/><circle class="f" cx="53.0" cy="38.8" r="4.5"/><circle class="b" cx="33.0" cy="38.8" r="4.5"/><circle class="b" cx="26.8" cy="19.7" r="4.5"/>',
        'lsm-vs-btree': '<rect class="f soft" x="4" y="6" width="12" height="7" rx="1.5"/><rect x="4" y="18" width="22" height="7" rx="1.5"/><path d="M15 18v7" stroke-width=".9"/><rect x="4" y="30" width="36" height="7" rx="1.5"/><path d="M13 30v7M22 30v7M31 30v7" stroke-width=".9"/><path d="M4 43h36" stroke-dasharray="1.5 2"/><path d="M45 6v38" stroke-dasharray="1 3"/><rect class="f soft" x="59" y="5" width="16" height="8" rx="1.5"/><path d="M63 13l-7 10M71 13l7 10"/><rect x="49" y="23" width="14" height="7" rx="1.5"/><rect x="71" y="23" width="13" height="7" rx="1.5"/><path d="M53 30l-3 9M59 30l3 9M75 30l-2 9M80 30l3 9"/><rect x="46" y="39" width="8" height="6" rx="1"/><rect x="58" y="39" width="8" height="6" rx="1"/><rect x="69" y="39" width="7" height="6" rx="1"/><rect x="79" y="39" width="6" height="6" rx="1"/>',
        'isolation-levels': '<path d="M4 14h78M4 36h78"/><path d="M28 6v40" stroke-dasharray="2 2"/><circle class="b" cx="14" cy="14" r="3"/><circle class="f" cx="40" cy="14" r="3.5"/><circle class="b" cx="66" cy="14" r="3"/><circle class="b" cx="20" cy="36" r="3"/><circle class="b" cx="52" cy="36" r="3"/><circle class="f soft" cx="74" cy="36" r="3.5"/><path d="M42 17l9 16" stroke-dasharray="2 2"/><path d="M48 29l3 4 1-5"/>',
        'sharding-rebalancing': '<rect x="4" y="6" width="78" height="10" rx="2"/><path d="M24 6v10M44 6v10M62 6v10"/><rect class="f soft" x="44" y="6" width="18" height="10"/><rect x="5" y="33" width="20" height="12" rx="2"/><rect x="33" y="33" width="20" height="12" rx="2"/><rect x="61" y="33" width="20" height="12" rx="2"/><path d="M53 16c0 8 18 6 18 15" stroke-dasharray="2 2"/><path d="M68 28l3 3 3-3"/><rect class="f" x="67" y="37" width="8" height="4" rx="1"/>',
        'idempotency-outbox': '<ellipse cx="17" cy="11" rx="12" ry="4"/><path d="M5 11v26c0 2.2 5.4 4 12 4s12-1.8 12-4V11"/><rect class="f soft" x="10" y="21" width="14" height="12" rx="1"/><path d="M10 25h14M10 29h14" stroke-width=".8"/><path d="M29 25h9M35 22l3 3-3 3"/><circle class="b" cx="44" cy="25" r="5"/><path d="M42 25l1.5 1.5L46.5 23"/><path d="M49 25h7"/><rect x="56" y="19" width="26" height="12" rx="2"/><path d="M62.5 19v12M69 19v12M75.5 19v12" stroke-width=".9"/><rect class="f" x="57.5" y="21" width="4" height="8" rx="1"/><rect x="58" y="38" width="12" height="7" rx="1.5" stroke-dasharray="1.5 1.5"/><path d="M73 38l6 7M79 38l-6 7"/>',
        'sagas-vs-2pc': '<circle class="f" cx="13" cy="16" r="6"/><circle class="f soft" cx="43" cy="16" r="6"/><circle class="b" cx="73" cy="16" r="6"/><path d="M19 16h18M49 16h18"/><path d="M70 13l6 6M76 13l-6 6"/><path d="M68 26c-5 11-20 11-25 2" stroke-dasharray="2 2"/><path d="M41 32l2-4 4 2"/><path d="M38 26c-5 11-20 11-25 2" stroke-dasharray="2 2"/><path d="M11 32l2-4 4 2"/>'
    };
    const key = t => t.id || t.core.split('/').pop();
    if (typeof module !== 'undefined') { module.exports = { LAYERS, logic, ICONS, key }; return; }

    const DIR = 'animations/deep-dives/', KEY = 'dd-trace';
    const DATA_V = '20261227-1'; // bump when any .trace.json changes, so browsers refetch
    const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
    const fmt = s => esc(s).replace(/`([^`]+)`/g, '<code>$1</code>').replace(/\*\*(.+?)\*\*/g, '<b>$1</b>');
    const ico = n => `<span class="ms" aria-hidden="true">${n}</span>`;
    const pad = n => String(n).padStart(2, '0');
    const load = () => { try { return JSON.parse(localStorage.getItem(KEY)) || {}; } catch (e) { return {}; } };
    const save = v => { try { localStorage.setItem(KEY, JSON.stringify(v)); } catch (e) { /* private mode: progress isn't kept */ } };
    const cache = {};
    const getTrace = id => cache[id] ||= fetch(`${DIR}${id}.trace.json?v=${DATA_V}`).then(r => { if (!r.ok) throw new Error(r.status); return r.json(); });

    // Tiny syntax colouring: comments, strings, keywords, calls, numbers. Works line by line on raw text.
    const KW = new Set('def class return if elif else for while in not and or is async await yield import from with as try except raise None True False lambda pass break continue func go struct const let var fn pub impl match type interface new self this void int auto template typename switch case default static public private package range defer select chan nil true false'.split(' '));
    function hl(line) {
        return line.replace(/(#.*|\/\/.*)|("[^"]*"|'[^']*')|(\b\d+(?:\.\d+)?\b)|([A-Za-z_]\w*)(?=\s*\()|([A-Za-z_]\w*)|([\s\S])/g, (m, c, s, n, f, w, o) =>
            c ? `<span class="c">${esc(c)}</span>` : s ? `<span class="s">${esc(s)}</span>` : n ? `<span class="n">${n}</span>` :
            f ? (KW.has(f) ? `<span class="k">${f}</span>` : `<span class="f">${f}</span>`) : w ? (KW.has(w) ? `<span class="k">${w}</span>` : w) : esc(o));
    }

    // ── Map: four tracks of seven numbered cards ──
    const ALL = LAYERS.flatMap((l, li) => l.topics.map(t => ({ ...t, track: li })));
    const state = t => t.id ? (logic.done(load()[t.id]) ? 'done' : Object.keys(load()[t.id] || {}).some(k => k !== '_n') ? 'part' : '')
        : window.CorePanel?.isDone?.(t.core) ? 'done' : '';

    // Number each shape so the hover can redraw them in order (pathLength=1 makes the dash trick size-free).
    // Dashed shapes keep their own units (pathLength would rescale the dash pattern).
    const drawing = k => { let i = 0; return (ICONS[k] || '').replace(/<(path|rect|circle|ellipse|line)\b([^>]*)>/g, (m, tag, rest) => rest.includes('stroke-dasharray') ? m : `<${tag} pathLength="1" style="--i:${i++}"${rest}>`); };

    function map(view) {
        io?.disconnect();
        const st = ALL.map(state), done = st.filter(x => x === 'done').length;
        const nTrace = ALL.filter(t => t.id).length, readTrace = ALL.filter((t, i) => t.id && st[i] === 'done').length;
        const next = st.findIndex(x => x !== 'done');
        const card = (t, i) => {
            const s = st[i], cur = i === next, n = pad(i + 1);
            const attr = t.id ? `href="#deep-dives/${t.id}"` : `href="#deep-dives" data-core="${esc(t.core)}"`;
            const foot = s === 'done' ? `<span class="ok">${ico('check')}Read</span><span>${t.id ? 'Trace' : 'Walkthrough'}</span>`
                : t.id ? `<span data-stops>Code trace</span><span class="b" data-min></span>` : `<span>Walkthrough</span><span class="b">Panel</span>`;
            return `<a class="dd-day${s === 'done' ? ' is-done' : ''}${cur ? ' is-next' : ''}" ${attr} ${t.id ? `data-trace="${t.id}"` : ''} aria-label="${n}: ${esc(t.title)}${s === 'done' ? ', read' : ''}">
                <span class="dd-glow" aria-hidden="true"></span>
                <span class="dd-dh"><b>${n}</b><em>${cur ? 'Up next' : esc(t.tag)}</em></span>
                <span class="dd-dt">${esc(t.title)}</span><span class="dd-ds">${esc(t.sub)}</span>
                <span class="dd-thumb"><svg class="dd-ico" viewBox="0 0 86 50" aria-hidden="true">${drawing(key(t))}</svg></span>
                <span class="dd-df">${foot}</span></a>`;
        };
        view.innerHTML = `<div class="dd"><div class="dd-wrap dd-map">
            <header class="dd-hero"><div><h1>Deep Dives</h1>
                <p>How ML infrastructure works inside, read from the code. Each deep dive follows one request, one batch or one write through a real system's call path, a function at a time.</p></div>
                <div class="dd-stats"><div><b>${done}<small> / ${ALL.length}</small></b><span>Read</span></div><div><b>${readTrace}<small> / ${nTrace}</small></b><span>Code traces</span></div><div><b>${LAYERS.length}</b><span>Tracks</span></div></div></header>
            <div class="dd-strip"><span>Your ${ALL.length} deep dives</span>
                <div class="dd-cells">${ALL.map((t, i) => `<a class="dd-cell${st[i] ? ' is-' + st[i] : ''}" href="#deep-dives/${t.id || ''}"${t.id ? '' : ` data-core="${esc(t.core)}"`} title="${pad(i + 1)} · ${esc(t.title)}" aria-label="${pad(i + 1)}: ${esc(t.title)}"></a>`).join('')}</div>
                ${next >= 0 ? `<a class="dd-go" ${ALL[next].id ? `href="#deep-dives/${ALL[next].id}"` : `href="#deep-dives" data-core="${esc(ALL[next].core)}"`}>${done ? 'Continue' : 'Start'} · ${pad(next + 1)} ${ico('arrow_forward')}</a>` : `<span>All ${ALL.length} read</span>`}</div>
            ${LAYERS.map((l, li) => {
                const from = ALL.findIndex(t => t.track === li), ds = ALL.slice(from, from + l.topics.length);
                return `<section class="ct-section dd-track"><div class="dd-th"><span class="n">Track ${li + 1}</span><h2 class="ct-title">${esc(l.title)}</h2><p>${esc(l.blurb)}</p>
                    <span class="c">${ds.filter((_, k) => st[from + k] === 'done').length} / ${ds.length} read</span></div>
                    <div class="dd-grid">${ds.map((t, k) => card(t, from + k)).join('')}</div></section>`;
            }).join('')}
            <p class="dd-foot">Every deep dive is open, in any order. Progress is saved in this browser.</p></div></div>`;
        view.querySelectorAll('[data-core]').forEach(a => a.addEventListener('click', e => e.preventDefault()));
        // Fill each trace card's stop count and reading time (the fetch is reused when the trace opens).
        view.querySelectorAll('[data-trace]').forEach(a => getTrace(a.dataset.trace).then(T => {
            const sEl = a.querySelector('[data-stops]'), mEl = a.querySelector('[data-min]');
            if (sEl) sEl.textContent = `${T.stops.length} stops`;
            if (mEl) mEl.textContent = `~${T.minutes} min`;
        }).catch(() => {}));
        // The card glow follows the cursor: one update per frame, transform only.
        if (!view.dataset.ddfx) {
            view.dataset.ddfx = '1';
            let raf = 0, last = null;
            view.addEventListener('pointermove', e => {
                last = e;
                if (raf) return;
                raf = requestAnimationFrame(() => {
                    raf = 0;
                    const c = last.target.closest?.('.dd-day');
                    if (!c) return;
                    const r = c.getBoundingClientRect();
                    c.style.setProperty('--gx', `${last.clientX - r.left}px`);
                    c.style.setProperty('--gy', `${last.clientY - r.top}px`);
                });
            });
        }
    }

    // ── Trace page: a scroll story. The diagram is pinned on the left; each stop is a section on the right,
    // and the diagram follows whichever section is in the middle of the screen. ──
    let io = null;
    async function trace(view, id) {
        io?.disconnect();
        let T;
        try { T = await getTrace(id); } catch (e) { view.innerHTML = `<div class="dd"><div class="dd-wrap"><p class="dd-note">This deep dive did not load. <a href="#deep-dives">Back to the map</a></p></div></div>`; return; }
        const layerIx = LAYERS.findIndex(l => l.topics.some(t => t.id === id)), layer = LAYERS[layerIx], num = ALL.findIndex(t => t.id === id) + 1;
        const n = T.stops.length, B = T.brief;
        const st = { at: 'intro', zoom: 2, peek: null };  // at: 'intro' | stop index | 'end'
        const prog = load(); prog[id] ||= {}; prog[id]._n = n;
        const W = 140, H = 56;
        const center = nd => [nd.x + W / 2, nd.y + H / 2];
        const zooms = T.zooms || ['System', 'Process', 'Function'];
        const link = (href, text) => `<a href="${esc(href)}" target="_blank" rel="noopener noreferrer">${esc(text)}</a>`;
        const codeUrl = s => { const repo = s.repo || T.repo; return repo && `https://github.com/${repo}/blob/${s.ref || T.ref || 'main'}/${s.file}`; }; // a stop may quote a second repo

        const stop = (s, i) => {
            const picked = prog[id][i], url = codeUrl(s);
            return `<section class="dd-sec" data-at="${i}" aria-labelledby="dd-s${i}">
                <h2 id="dd-s${i}"><span class="dd-num" aria-label="Step ${i + 1} of ${n}">${i + 1}</span>${esc(s.title)}</h2>
                <p class="dd-lead">${fmt(s.cap)}</p>
                <p>${fmt(s.why)}</p>
                <figure class="dd-codebox"><figcaption><span>${url ? 'Simplified from ' : ''}${esc(s.repo ? s.repo + ' · ' : '')}${esc(s.file)}</span>${url ? `<a href="${esc(url)}" target="_blank" rel="noopener noreferrer">Real file ${ico('arrow_outward')}</a>` : ''}</figcaption>
                    <pre class="dd-pre">${s.code.split('\n').map((l, j) => `<span class="ln${(s.hl || []).includes(j + 1) ? ' hl' : ''}"><i>${j + 1}</i>${hl(l)}</span>`).join('')}</pre></figure>
                <div class="dd-check" data-i="${i}"><p><b>Quick check.</b> ${fmt(s.check.q)}</p>
                    <div class="dd-opts">${s.check.options.map((o, j) => `<button type="button" class="dd-opt${picked == null ? '' : j === s.check.answer ? ' right' : j === picked ? ' wrong' : ''}" data-o="${j}"${picked != null ? ' disabled' : ''}>${fmt(o)}</button>`).join('')}</div>
                    <p class="dd-cwhy"${picked == null ? ' hidden' : ''}>${picked === s.check.answer ? '<b>Right.</b> ' : '<b>Not quite.</b> '}${fmt(s.check.why)}</p></div>
            </section>`;
        };
        const r = T.result;
        view.innerHTML = `<div class="dd"><div class="dd-wrap dd-story">
            <a class="dd-back" href="#deep-dives/${layerIx}">${ico('arrow_back')}All deep dives</a>
            <header class="dd-intro">
                <div class="dd-intro-main">
                    <p class="dd-meta">${pad(num)} · ${esc(layer?.title)} · ${n} steps · ${T.minutes} min</p>
                    <h1>${esc(T.title)}</h1>
                    <p class="dd-hook">${fmt(T.hook)}</p>
                    ${B ? `<p class="dd-scenario">${fmt(B.scenario)}</p>` : ''}
                </div>
                ${B ? `<aside class="dd-learn"><h2>What you'll learn</h2><ol>${B.learn.map(x => `<li>${fmt(x)}</li>`).join('')}</ol></aside>` : ''}
            </header>
            <p class="dd-sources">${(T.papers || []).map(p => `<span>Read before: ${link(p.link, p.title)}</span>`).join('')}<span>Sources: ${[T.source, ...(T.extra || [])].map(s => link(s.link, `${s.label} (${s.date})`)).join(', ')}</span></p>
            <div class="dd-scroll">
                <div class="dd-pin"><div class="dd-stage">
                    <div class="dd-sh"><span class="dd-where" aria-live="polite"></span>
                        <div class="dd-zoom" role="group" aria-label="Diagram detail">${zooms.map((z, i) => `<button type="button" class="dd-zb" data-z="${i}">${esc(z)}</button>`).join('')}</div></div>
                    <svg viewBox="0 0 640 ${T.height || 500}" role="img" aria-label="System diagram"></svg>
                    <div class="dd-dots" aria-hidden="true">${T.stops.map((_, i) => `<i data-i="${i}"></i>`).join('')}</div>
                </div></div>
                <div class="dd-flow">
                    <section class="dd-sec dd-sec-intro" data-at="intro" aria-labelledby="dd-cast-h">
                        <h2 id="dd-cast-h">${B?.cast?.length ? 'The parts in the diagram' : 'The system'}</h2>
                        <p class="dd-lead">Scroll down and the diagram follows you, one step at a time. Lit boxes are what each step touches.</p>
                        ${B?.cast?.length ? `<dl class="dd-cast">${B.cast.map(c => `<div data-node="${esc(c.node)}" tabindex="0"><dt>${esc(T.nodes[c.node]?.label || c.node)}</dt><dd>${fmt(c.text)}</dd></div>`).join('')}</dl>` : ''}
                    </section>
                    ${T.stops.map(stop).join('')}
                    <section class="dd-sec dd-sec-end" data-at="end" aria-labelledby="dd-end-h">
                        <h2 id="dd-end-h">What to remember</h2>
                        <p class="dd-lead">${fmt(r.cap)}</p>
                        <ul class="dd-list">${r.takeaways.map(t => `<li>${fmt(t)}</li>`).join('')}</ul>
                        <h3>In production</h3><ul class="dd-list">${r.production.map(t => `<li>${fmt(t)}</li>`).join('')}</ul>
                        ${r.avoid ? `<h3>When not to</h3><ul class="dd-list">${r.avoid.map(t => `<li>${fmt(t)}</li>`).join('')}</ul>` : ''}
                        <p class="dd-score"></p>
                    </section>
                </div>
            </div>
            ${T.instrument ? `<section class="dd-inst" aria-labelledby="dd-inst-h"><div class="dd-inst-head"><h2 id="dd-inst-h">Try the numbers</h2><p>${fmt(T.instrument.intro)}</p></div>
                <div class="dd-inst-body"><div class="dd-ctl"><div class="dd-inputs"></div></div><div class="dd-viz"><pre class="dd-formula">${esc(T.instrument.formula)}</pre><div class="dd-bars"></div><p class="dd-legend">${fmt(T.instrument.legend || '')}</p></div><div class="dd-out"><div class="dd-verdict"></div><p class="dd-legend">${fmt(T.instrument.note || '')}</p></div></div></section>` : ''}
            <p class="dd-note">${fmt(T.note || 'Code excerpts are simplified from the real files for teaching; follow "Real file" for the source.')}</p>
            <a class="dd-back dd-back-end" href="#deep-dives/${layerIx}">${ico('arrow_back')}All deep dives</a>
        </div></div>`;
        const $ = s => view.querySelector(s);

        function drawStage() {
            const at = st.at, s = at === 'intro' || at === 'end' ? { on: [], flow: [] } : T.stops[at];
            const on = st.peek ? [st.peek] : s.on, still = at === 'intro' || at === 'end';
            const vis = new Set(logic.visible(T.nodes, st.zoom, on));
            const flows = new Set((st.peek ? [] : s.flow || []).map(f => f.join('>')));
            let g = '<defs><marker id="dd-ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="currentColor"/></marker></defs>';
            for (const b of T.boxes || []) if ((b.z || 0) <= st.zoom) g += `<rect class="dd-box" x="${b.x}" y="${b.y}" width="${b.w}" height="${b.h}" rx="14"/><text class="dd-boxl" x="${b.x + 14}" y="${b.y + 20}">${esc(b.label)}</text>`;
            for (const [a, b] of T.edges) {
                if (!vis.has(a) || !vis.has(b)) continue;
                const f = flows.has(`${a}>${b}`), rev = flows.has(`${b}>${a}`);
                const [p, q] = rev ? [T.nodes[b], T.nodes[a]] : [T.nodes[a], T.nodes[b]];
                const [x1, y1] = center(p), [x2, y2] = center(q);
                // stop the line at the target box edge so the arrow head shows
                const dx = x2 - x1, dy = y2 - y1, t = Math.min(Math.abs(dx) > 1e-6 ? (W / 2 + 4) / Math.abs(dx) : 9, Math.abs(dy) > 1e-6 ? (H / 2 + 4) / Math.abs(dy) : 9);
                g += `<path class="dd-edge${f || rev ? ' on' : ''}" d="M${x1} ${y1}L${x2 - dx * t} ${y2 - dy * t}"${f || rev ? ' marker-end="url(#dd-ar)"' : ''}/>`;
            }
            for (const nid of Object.keys(T.nodes)) {
                if (!vis.has(nid)) continue;
                const nd = T.nodes[nid], lit = on.includes(nid);
                g += `<g class="dd-node${lit ? ' on' : still && !st.peek ? '' : ' dim'}"><rect x="${nd.x}" y="${nd.y}" width="${W}" height="${H}" rx="10"/><text x="${nd.x + 12}" y="${nd.y + 24}">${esc(nd.label)}</text><text class="s" x="${nd.x + 12}" y="${nd.y + 42}">${esc(nd.sub || '')}</text></g>`;
            }
            // Crop to what this detail level shows, so the diagram fills the pinned panel.
            // On a phone the whole diagram is too small to read, so a step crops to the boxes it lights.
            const near = on.length && matchMedia('(max-width: 640px)').matches;
            const bx = (near ? on : [...vis]).map(i => [T.nodes[i].x, T.nodes[i].y, W, H]).concat(near ? [] : (T.boxes || []).filter(b => (b.z || 0) <= st.zoom).map(b => [b.x, b.y, b.w, b.h]));
            if (near) bx.push([bx[0][0] - 60, bx[0][1], W + 120, H]); // a lone box keeps some of its surroundings
            const x0 = Math.min(...bx.map(b => b[0])) - 20, y0 = Math.min(...bx.map(b => b[1])) - 20;
            const x1 = Math.max(...bx.map(b => b[0] + b[2])) + 20, y1 = Math.max(...bx.map(b => b[1] + b[3])) + 20;
            $('svg').setAttribute('viewBox', `${x0} ${y0} ${x1 - x0} ${y1 - y0}`);
            $('svg').innerHTML = g;
            $('.dd-where').textContent = at === 'intro' ? 'Overview' : at === 'end' ? 'Wrap-up' : `Step ${at + 1} · ${T.stops[at].title}`;
            view.querySelectorAll('.dd-zb').forEach(b => { b.classList.toggle('on', +b.dataset.z === st.zoom); b.setAttribute('aria-pressed', +b.dataset.z === st.zoom); });
            view.querySelectorAll('.dd-dots i').forEach((d, i) => { d.classList.toggle('on', i === at); d.classList.toggle('done', prog[id][i] != null); });
        }
        const score = () => {
            const got = T.stops.filter((s, i) => prog[id][i] === s.check.answer).length, seen = T.stops.filter((_, i) => prog[id][i] != null).length;
            $('.dd-score').innerHTML = seen ? `Quick checks: <b>${got} of ${n}</b> right${seen < n ? `, ${n - seen} still open` : ''}.` : '';
        };
        const goTo = at => {
            if (at === st.at) return;
            st.at = at; st.peek = null;
            st.zoom = at === 'intro' ? 2 : at === 'end' ? 0 : T.stops[at].zoom ?? st.zoom;
            view.querySelectorAll('.dd-sec').forEach(x => x.classList.toggle('is-on', x.dataset.at === String(at)));
            drawStage();
        };

        // The section crossing the middle band of the screen drives the diagram.
        io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { const a = e.target.dataset.at; goTo(a === 'intro' || a === 'end' ? a : +a); } }), { rootMargin: '-45% 0px -50% 0px' });
        view.querySelectorAll('.dd-sec').forEach(x => io.observe(x));

        view.querySelector('.dd-flow').addEventListener('click', e => {
            const opt = e.target.closest('.dd-opt'), box = opt?.closest('.dd-check');
            if (!opt || !box) return;
            const i = +box.dataset.i;
            if (prog[id][i] != null) return;
            prog[id][i] = +opt.dataset.o; save(prog);
            const s = T.stops[i];
            box.querySelectorAll('.dd-opt').forEach((b, j) => { b.disabled = true; b.classList.toggle('right', j === s.check.answer); b.classList.toggle('wrong', j === prog[id][i] && j !== s.check.answer); });
            const w = box.querySelector('.dd-cwhy'); w.hidden = false; w.innerHTML = (prog[id][i] === s.check.answer ? '<b>Right.</b> ' : '<b>Not quite.</b> ') + fmt(s.check.why);
            drawStage(); score();
        });
        // Hovering or focusing a part in "The parts in the diagram" lights its box.
        const cast = view.querySelector('.dd-cast');
        if (cast) {
            const peek = e => { const d = e.target.closest('[data-node]'); const v = d ? d.dataset.node : null; if (v !== st.peek) { st.peek = v; drawStage(); } };
            cast.addEventListener('pointerover', peek); cast.addEventListener('focusin', peek);
            cast.addEventListener('pointerleave', () => { st.peek = null; drawStage(); });
            cast.addEventListener('focusout', () => { st.peek = null; drawStage(); });
        }
        view.querySelectorAll('.dd-zb').forEach(b => b.addEventListener('click', () => { st.zoom = +b.dataset.z; drawStage(); }));
        view.querySelector('.dd-sec-intro').classList.add('is-on');
        drawStage(); score();
        if (T.instrument) instrument($('.dd-inst'), T.instrument);
    }

    // ── Instrument: the same inputs/values/bars/verdict formulas as a Learn the core "Do the math" tab ──
    const num = v => !isFinite(v) ? '—' : Number.isInteger(v) ? v.toLocaleString() : Math.abs(v) < 0.1 ? v.toPrecision(2) : Math.abs(v) >= 100 ? Math.round(v).toLocaleString() : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2);
    function instrument(box, m) {
        const ids = m.inputs.map(x => x.id), vn = Object.keys(m.values || {}), names = [...ids, ...vn];
        const fn = (ns, e) => new Function(...ns, `return (${e});`); // formulas come from our own same-origin JSON files
        const vf = vn.map((k, i) => fn([...ids, ...vn.slice(0, i)], m.values[k]));
        const bars = m.bars.map(b => fn(names, b.expr)), verd = (m.verdict || []).map(v => [fn(names, v.when), v.text]);
        box.querySelector('.dd-inputs').innerHTML = m.inputs.map(x => x.options
            ? `<label class="dd-in"><span>${esc(x.label)}</span><select data-id="${x.id}">${x.options.map((o, i) => `<option value="${i}"${i === x.value ? ' selected' : ''}>${esc(o)}</option>`).join('')}</select></label>`
            : `<label class="dd-in"><span>${esc(x.label)} <b data-v="${x.id}"></b></span><input type="range" data-id="${x.id}" min="${x.min}" max="${x.max}" step="${x.step}" value="${x.value}"></label>`).join('');
        const inputs = [...box.querySelectorAll('[data-id]')];
        const run = () => {
            const a = inputs.map(i => +i.value);
            vf.forEach(f => a.push(f(...a)));
            const scope = Object.fromEntries(names.map((k, i) => [k, a[i]]));
            const v = bars.map(f => f(...a)), max = Math.max(...v.map(x => isFinite(x) ? Math.abs(x) : 0), 1e-9);
            m.inputs.forEach((x, i) => { const el = box.querySelector(`[data-v="${x.id}"]`); if (el) el.textContent = `${num(a[i])} ${x.unit || ''}`; });
            box.querySelector('.dd-bars').innerHTML = m.bars.map((b, i) => `<div class="dd-bar"><span>${esc(b.label)}</span><div><i style="width:${Math.max(1, Math.abs(v[i]) / max * 100)}%"></i></div><b>${num(v[i])} ${esc(b.unit || '')}</b></div>`).join('');
            v.forEach((x, i) => scope['b' + i] = x);
            const hit = verd.find(([f]) => f(...a));
            box.querySelector('.dd-verdict').innerHTML = hit ? fmt(hit[1].replace(/\{(\w+)\}/g, (_, k) => num(scope[k]))) : '';
        };
        inputs.forEach(i => i.addEventListener('input', run));
        run();
    }

    async function show(view, section) {
        window.LessonUI?.stopScenes?.();
        const topic = LAYERS.flatMap(l => l.topics).find(t => t.id && t.id === section);
        if (topic) await trace(view, topic.id);
        else map(view);
    }
    window.DeepDives = { show, layers: LAYERS };
})();
