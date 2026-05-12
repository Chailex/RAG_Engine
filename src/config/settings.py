EMBEDDING_MODEL_NAME: str = "all-MiniLM-L6-v2"
EMBEDDING_DIM: int = 384

TOP_K: int = 3

SIMILARITY_METRIC = "cosine"

BENCHMARK_QUERIES = [
    "How does the system handle peak load?",
    "What are the security measures for data protection?",
    "How is fault tolerance implemented in the architecture?",
]

CORPUS= [
    (
        "The platform is built on a microservices architecture that allows each service "
        "to scale independently. During peak load events, the auto-scaler monitors CPU and "
        "memory utilisation in real-time and provisions additional container replicas within "
        "seconds. A global load balancer distributes traffic across regions using weighted "
        "round-robin, ensuring no single node becomes a bottleneck under heavy traffic conditions."
    ),
    (
        "Data encryption is applied at every layer of the stack. All data at rest is encrypted "
        "using AES-256 managed keys stored in a dedicated Key Management Service (KMS). "
        "Data in transit is protected with TLS 1.3. Role-Based Access Control (RBAC) and "
        "attribute-based policies restrict access to sensitive resources, and all access events "
        "are written to an immutable audit log for compliance purposes."
    ),
    (
        "Fault tolerance is achieved through a combination of circuit breakers, bulkheads, "
        "and retry logic implemented via a service mesh. If a downstream dependency exceeds "
        "its latency threshold, the circuit breaker opens automatically and returns a cached "
        "or degraded response. Bulkheads isolate failure domains so that a saturated payment "
        "service cannot cascade failures into the recommendation or search services."
    ),
    (
        "The event-driven backbone of the system uses a distributed message broker. Producers "
        "publish domain events to topic partitions, while consumers maintain their own read "
        "offsets for independent replay capability. This decoupling allows services to be "
        "deployed, updated, or rolled back without coordination windows, significantly reducing "
        "planned downtime and enabling zero-downtime deployments."
    ),
    (
        "Observability is powered by a unified telemetry pipeline that aggregates logs, "
        "metrics, and distributed traces into a central platform. Each microservice emits "
        "structured JSON logs with correlation identifiers, enabling engineers to trace a "
        "single user request across dozens of services. Anomaly detection models flag "
        "deviations in p99 latency before they impact end-users."
    ),
    (
        "The CI/CD pipeline enforces quality gates at every stage. Static analysis, unit tests, "
        "integration tests, and container image vulnerability scans must all pass before an "
        "artifact is promoted to staging. Blue-green deployments in production allow instant "
        "rollback in under two minutes if post-deployment canary metrics degrade beyond "
        "configured thresholds."
    ),
    (
        "Rate limiting and throttling policies protect the public API layer. Each authenticated "
        "client is assigned a quota bucket that is replenished at a fixed rate. Burst capacity "
        "allows short-lived spikes above the sustained rate, while clients that consistently "
        "exceed quotas are subject to exponential back-off enforcement. During traffic surges, "
        "the API gateway sheds non-critical requests to preserve core transaction processing."
    ),
    (
        "Data residency requirements are met through geo-partitioned storage. Customer records "
        "are pinned to the regulatory zone of the customer's origin country. Cross-region reads "
        "are served via read replicas, but writes always route to the authoritative partition. "
        "The schema layer enforces residency constraints at the ORM level so application code "
        "cannot inadvertently write data to an out-of-jurisdiction shard."
    ),
]
