
from dataclasses import dataclass
from statistics import fmean
from typing import Any

from incident_copilot.knowledge.evaluation import evaluate_retrieval
from incident_copilot.knowledge.retriever import HybridRetriever
from incident_copilot.services.knowledge_embedding import (
    KnowledgeEmbeddingService,
)
from incident_copilot.services.knowledge_ingestion import (
    KnowledgeIngestionService,
)
from incident_copilot.storage.knowledge_repository import KnowledgeRepository


@dataclass(frozen=True)
class BenchmarkCase:
    """One labelled operational knowledge retrieval query."""

    case_id: str
    query: str
    document_title: str
    document_content: str
    relevance_explanation: str


BENCHMARK_CASES = (
    BenchmarkCase(
        case_id="cpu_utilization",
        query="Why is CPU utilization consistently high?",
        document_title="CPU Utilization Troubleshooting",
        document_content=(
            "High CPU utilization can result from excessive process "
            "activity, inefficient application loops, or unexpected "
            "background workloads. Identify resource-intensive processes "
            "using operating system monitoring tools. Compare process "
            "CPU usage over time and inspect application logs. "
            "Sustained CPU saturation can increase request latency "
            "and reduce application throughput."
        ),
        relevance_explanation=(
            "Explains high CPU utilization, process-level investigation, "
            "and its impact on application performance."
        ),
    ),
    BenchmarkCase(
        case_id="memory_pressure",
        query="What could cause steadily increasing memory usage?",
        document_title="Memory Pressure Troubleshooting",
        document_content=(
            "Increasing memory consumption may indicate a memory leak, "
            "unbounded caching, excessive object allocation, or workloads "
            "that retain unused resources. Monitor resident memory over "
            "time and compare application behavior across requests. "
            "Memory pressure can trigger swapping, slow garbage "
            "collection, and eventually cause process termination."
        ),
        relevance_explanation=(
            "Describes memory growth, common causes, and operational "
            "consequences of memory pressure."
        ),
    ),
    BenchmarkCase(
        case_id="disk_io",
        query="How can disk I/O saturation affect services?",
        document_title="Disk I/O Saturation Troubleshooting",
        document_content=(
            "Disk I/O saturation occurs when storage operations approach "
            "the available device capacity. High read or write activity, "
            "slow storage, and queue buildup can increase I/O wait time. "
            "Monitor disk utilization, read throughput, write throughput, "
            "and queue depth. Storage saturation can delay database "
            "operations and increase service response times."
        ),
        relevance_explanation=(
            "Explains disk I/O saturation, monitoring indicators, "
            "and its impact on service latency."
        ),
    ),
    BenchmarkCase(
        case_id="network_latency",
        query="What causes intermittent network latency?",
        document_title="Network Latency Troubleshooting",
        document_content=(
            "Intermittent network latency can result from congestion, "
            "packet loss, overloaded network interfaces, routing "
            "instability, or retransmissions. Monitor interface traffic, "
            "packet drops, connection latency, and network errors. "
            "Network delays can increase application response time "
            "and cause downstream request timeouts."
        ),
        relevance_explanation=(
            "Describes network latency causes, relevant monitoring "
            "signals, and application impact."
        ),
    ),
    BenchmarkCase(
        case_id="tcp_timeouts",
        query="What can cause repeated TCP timeout errors?",
        document_title="TCP Timeout Troubleshooting",
        document_content=(
            "Repeated TCP timeouts may indicate packet loss, network "
            "congestion, unreachable peers, overloaded endpoints, or "
            "connection handling problems. Inspect TCP timeout counters, "
            "connection states, retransmissions, and network interface "
            "statistics. Persistent timeouts can interrupt communication "
            "between dependent services."
        ),
        relevance_explanation=(
            "Directly covers TCP timeout causes, diagnostic signals, "
            "and effects on service communication."
        ),
    ),
    BenchmarkCase(
        case_id="service_restarts",
        query="Why is a service repeatedly restarting?",
        document_title="Service Restart Troubleshooting",
        document_content=(
            "Repeated service restarts can result from application "
            "crashes, failed health checks, memory exhaustion, invalid "
            "configuration, or dependency failures. Inspect process "
            "exit codes, service logs, restart counters, and health "
            "check results. Correlate restart events with resource "
            "utilization and dependency availability."
        ),
        relevance_explanation=(
            "Explains recurring service restarts, likely causes, "
            "and useful diagnostic information."
        ),
    ),
    BenchmarkCase(
        case_id="resource_contention",
        query="How can resource contention affect application performance?",
        document_title="Infrastructure Resource Contention",
        document_content=(
            "Resource contention occurs when multiple processes or "
            "workloads compete for limited CPU, memory, storage, or "
            "network capacity. It can cause scheduling delays, increased "
            "I/O wait, memory pressure, and reduced throughput. Compare "
            "resource utilization across workloads and correlate "
            "performance degradation with competing activity."
        ),
        relevance_explanation=(
            "Explains resource contention across infrastructure "
            "resources and its effect on application performance."
        ),
    ),
)

def run_benchmark(
    repository: KnowledgeRepository,
    embedding_service: Any,
    *,
    top_k: int = 5,
) -> dict[str, Any]:
    """
    Ingest benchmark knowledge, generate embeddings, and evaluate retrieval.

    The caller must supply an isolated benchmark repository.
    Embedding generation and retrieval use the injected embedding service.
    """

    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k < 1
    ):
        raise ValueError("top_k must be a positive integer")

    ingestion_service = KnowledgeIngestionService(
        repository=repository,
    )

    embedding_pipeline = KnowledgeEmbeddingService(
        repository=repository,
        embedding_service=embedding_service,
    )

    retriever = HybridRetriever(
        repository=repository,
        embedding_service=embedding_service,
    )

    # Ingest documents and capture their actual persisted chunk IDs.
    relevant_chunks_by_case: dict[str, list[str]] = {}

    for case in BENCHMARK_CASES:
        document = ingestion_service.ingest_text(
            title=case.document_title,
            source_name=f"benchmark_{case.case_id}.txt",
            content=case.document_content,
            source_type="synthetic",
            metadata={
                "benchmark": True,
                "benchmark_case_id": case.case_id,
            },
        )

        document_id = document["document_id"]

        chunks = repository.get_chunks(document_id)

        if not chunks:
            raise RuntimeError(
                f"No chunks created for benchmark case: {case.case_id}"
            )

        relevant_chunks_by_case[case.case_id] = [
            chunk["chunk_id"]
            for chunk in chunks
        ]

        # Existing embeddings are reused when their model matches.
        embedding_pipeline.embed_document(document_id)

    # Evaluate each query against the complete benchmark corpus.
    case_results = []

    for case in BENCHMARK_CASES:
        retrieved_chunks = retriever.retrieve(
            case.query,
            top_k=top_k,
        )

        ranked_ids = [
            chunk["chunk_id"]
            for chunk in retrieved_chunks
        ]

        relevant_ids = relevant_chunks_by_case[case.case_id]

        metrics = evaluate_retrieval(
            ranked_ids,
            relevant_ids,
            k=top_k,
        )

        case_results.append({
            "case_id": case.case_id,
            "query": case.query,
            "relevance_explanation": case.relevance_explanation,
            "ranked_chunk_ids": ranked_ids,
            "relevant_chunk_ids": relevant_ids,
            "metrics": metrics,
        })

    # Macro-average: each benchmark query contributes equally.
    metric_names = [
        f"precision@{top_k}",
        f"recall@{top_k}",
        "mrr",
        f"ndcg@{top_k}",
    ]

    macro_average = {
        metric: fmean(
            result["metrics"][metric]
            for result in case_results
        )
        for metric in metric_names
    }

    return {
        "top_k": top_k,
        "case_count": len(case_results),
        "cases": case_results,
        "macro_average": macro_average,
    }
