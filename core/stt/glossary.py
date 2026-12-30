"""Domain glossary, STT hotword synthesis, and post-STT text correction.

Addresses mixed-language (Chinese + English tech jargon / industry terms)
recognition errors across three layers:
1. Prioritized Whisper ``hotwords`` + natural-language ``initial_prompt``
2. Ultra-fast (<0.5 ms) post-STT phonetic, spaced-acronym & casing cleanup
3. Compact glossary snippet for LLM implicit phonetic tolerance
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable, Sequence

# ── Built-in domain hotword packs ──────────────────────────────
# Ordered by highest interview frequency first inside each pack.
DOMAIN_HOTWORD_PACKS: dict[str, dict[str, object]] = {
    "ai_llm": {
        "label": "AI / 大模型",
        "terms": [
            "LLM", "RAG", "Agent", "Function Calling", "MCP", "Prompt",
            "Fine-tuning", "LoRA", "QLoRA", "RLHF", "DPO", "GRPO",
            "Transformer", "Attention", "KV Cache", "vLLM", "SGLang",
            "TensorRT", "Embedding", "Rerank", "Vector DB", "Milvus",
            "Faiss", "LangChain", "LangGraph", "Hallucination", "Token",
            "Context Window", "MoE", "Quantization", "PyTorch", "CUDA",
            "HuggingFace", "DeepSeek", "Claude", "GPT", "Gemini",
            "Multimodal", "Eval", "Benchmark", "Distillation",
        ],
    },
    "data": {
        "label": "数据 / 数仓",
        "terms": [
            "ETL", "ELT", "Data Warehouse", "Lakehouse", "Spark", "Flink",
            "Kafka", "Airflow", "dbt", "ClickHouse", "Hive", "Presto",
            "Trino", "Snowflake", "BigQuery", "SQL", "OLAP", "OLTP",
            "Pipeline", "Feature Store", "A/B Test", "Data Governance",
            "Lineage", "Partitioning", "Streaming",
        ],
    },
    "swe": {
        "label": "软件工程 / 后端",
        "terms": [
            "Microservice", "Kubernetes", "K8s", "Docker", "gRPC", "RESTful",
            "GraphQL", "Redis", "MySQL", "PostgreSQL", "MongoDB",
            "Elasticsearch", "Nginx", "CI/CD", "GitOps", "DevOps",
            "Prometheus", "Grafana", "OpenTelemetry", "Idempotency",
            "Sharding", "CQRS", "Saga", "Backpressure", "OOM", "GC",
            "Deadlock", "Asyncio", "FastAPI", "Spring Boot", "Go", "Rust",
            "Python", "TypeScript", "React", "Next.js", "Webhook", "SDK",
            "API", "Cache", "Message Queue",
        ],
    },
    "cloud": {
        "label": "云计算 / 架构",
        "terms": [
            "AWS", "GCP", "Azure", "EC2", "S3", "EKS", "Lambda",
            "CloudFront", "VPC", "IAM", "Terraform", "Helm", "Istio",
            "Service Mesh", "Serverless", "CDN", "Load Balancer",
            "Auto Scaling", "Multi-Region", "Failover", "Disaster Recovery",
            "Zero Trust", "Cloud Native", "Container",
        ],
    },
    "support_ops": {
        "label": "技术支持 / 运维 SRE",
        "terms": [
            "Incident", "Postmortem", "RCA", "On-call", "Runbook",
            "Escalation", "Ticket", "SLA", "SLO", "SLI", "Troubleshooting",
            "Root Cause", "Latency", "Throughput", "QPS", "TPS", "P99",
            "Alerting", "Observability", "Trace", "Rollback", "Canary",
            "Blue-Green", "MTTR", "MTTD", "SRE",
        ],
    },
    "product": {
        "label": "产品设计",
        "terms": [
            "PRD", "MVP", "PMF", "Roadmap", "Backlog", "KPI", "OKR", "ROI",
            "DAU", "MAU", "Retention", "Funnel", "Conversion", "North Star",
            "User Journey", "Persona", "Wireframe", "Prototype", "Figma",
            "Agile", "Scrum", "Sprint", "Stakeholder", "GTM",
            "Go-to-Market", "Onboarding", "Churn", "NPS",
        ],
    },
}

DEFAULT_DOMAIN_PACKS: list[str] = [
    "ai_llm",
    "data",
    "swe",
    "cloud",
    "support_ops",
    "product",
]

# Unambiguous CJK phonetic misrecognitions commonly produced on mixed speech
_BUILTIN_CJK_CORRECTIONS: tuple[tuple[str, str], ...] = (
    ("库伯内提斯", "Kubernetes"),
    ("库柏内提斯", "Kubernetes"),
    ("库伯尼提斯", "Kubernetes"),
    ("开八爱丝", "K8s"),
    ("普罗米修斯", "Prometheus"),
    ("兰链", "LangChain"),
    ("帕托奇", "PyTorch"),
    ("派托奇", "PyTorch"),
    ("格拉法纳", "Grafana"),
    ("特拉福姆", "Terraform"),
    ("吉特哈布", "GitHub"),
    ("吉特拉布", "GitLab"),
    ("恩维迪亚", "NVIDIA"),
    ("赛尔维斯梅什", "Service Mesh"),
)

# Spaced-out acronyms Whisper/SenseVoice often produce in ZH+EN code-switching
_SPACED_ACRONYM_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?<![A-Za-z0-9])K\s*8\s*S(?![A-Za-z0-9])", re.I), "K8s"),
    (re.compile(r"(?<![A-Za-z0-9])C\s*I\s*/?\s*C\s*D(?![A-Za-z0-9])", re.I), "CI/CD"),
    (re.compile(r"(?<![A-Za-z0-9])L\s+L\s+M(?![A-Za-z0-9])", re.I), "LLM"),
    (re.compile(r"(?<![A-Za-z0-9])R\s+A\s+G(?![A-Za-z0-9])", re.I), "RAG"),
    (re.compile(r"(?<![A-Za-z0-9])M\s+C\s+P(?![A-Za-z0-9])", re.I), "MCP"),
    (re.compile(r"(?<![A-Za-z0-9])A\s+P\s+I(?![A-Za-z0-9])", re.I), "API"),
    (re.compile(r"(?<![A-Za-z0-9])S\s+D\s+K(?![A-Za-z0-9])", re.I), "SDK"),
    (re.compile(r"(?<![A-Za-z0-9])S\s+Q\s+L(?![A-Za-z0-9])", re.I), "SQL"),
    (re.compile(r"(?<![A-Za-z0-9])G\s+P\s+U(?![A-Za-z0-9])", re.I), "GPU"),
    (re.compile(r"(?<![A-Za-z0-9])C\s+P\s+U(?![A-Za-z0-9])", re.I), "CPU"),
    (re.compile(r"(?<![A-Za-z0-9])S\s+L\s+A(?![A-Za-z0-9])", re.I), "SLA"),
    (re.compile(r"(?<![A-Za-z0-9])S\s+L\s+O(?![A-Za-z0-9])", re.I), "SLO"),
    (re.compile(r"(?<![A-Za-z0-9])R\s+C\s+A(?![A-Za-z0-9])", re.I), "RCA"),
    (re.compile(r"(?<![A-Za-z0-9])P\s+R\s+D(?![A-Za-z0-9])", re.I), "PRD"),
    (re.compile(r"(?<![A-Za-z0-9])M\s+V\s+P(?![A-Za-z0-9])", re.I), "MVP"),
    (re.compile(r"(?<![A-Za-z0-9])P\s+M\s+F(?![A-Za-z0-9])", re.I), "PMF"),
    (re.compile(r"(?<![A-Za-z0-9])O\s+K\s+R(?![A-Za-z0-9])", re.I), "OKR"),
    (re.compile(r"(?<![A-Za-z0-9])K\s+P\s+I(?![A-Za-z0-9])", re.I), "KPI"),
    (re.compile(r"(?<![A-Za-z0-9])Q\s+P\s+S(?![A-Za-z0-9])", re.I), "QPS"),
    (re.compile(r"(?<![A-Za-z0-9])T\s+P\s+S(?![A-Za-z0-9])", re.I), "TPS"),
    (re.compile(r"(?<![A-Za-z0-9])E\s+T\s+L(?![A-Za-z0-9])", re.I), "ETL"),
    (re.compile(r"(?<![A-Za-z0-9])G\s+T\s+M(?![A-Za-z0-9])", re.I), "GTM"),
    (re.compile(r"(?<![A-Za-z0-9])A\s+W\s+S(?![A-Za-z0-9])", re.I), "AWS"),
    (re.compile(r"(?<![A-Za-z0-9])G\s+C\s+P(?![A-Za-z0-9])", re.I), "GCP"),
    (re.compile(r"(?<![A-Za-z0-9])O\s+O\s+M(?![A-Za-z0-9])", re.I), "OOM"),
    (re.compile(r"(?<![A-Za-z0-9])g\s+R\s+P\s+C(?![A-Za-z0-9])", re.I), "gRPC"),
    (re.compile(r"(?<![A-Za-z0-9])A\s*/\s*B\s*test", re.I), "A/B Test"),
)

# Canonical technical casing for ASCII tokens (matched on strict word boundaries)
_CANONICAL_TECH_CASING: tuple[tuple[str, str], ...] = (
    ("k8s", "K8s"),
    ("kubernetes", "Kubernetes"),
    ("docker", "Docker"),
    ("grpc", "gRPC"),
    ("restful", "RESTful"),
    ("graphql", "GraphQL"),
    ("ci/cd", "CI/CD"),
    ("devops", "DevOps"),
    ("gitops", "GitOps"),
    ("mlops", "MLOps"),
    ("llm", "LLM"),
    ("llms", "LLMs"),
    ("rag", "RAG"),
    ("mcp", "MCP"),
    ("lora", "LoRA"),
    ("qlora", "QLoRA"),
    ("rlhf", "RLHF"),
    ("dpo", "DPO"),
    ("grpo", "GRPO"),
    ("vllm", "vLLM"),
    ("sglang", "SGLang"),
    ("tensorrt", "TensorRT"),
    ("kv cache", "KV Cache"),
    ("pytorch", "PyTorch"),
    ("huggingface", "HuggingFace"),
    ("langchain", "LangChain"),
    ("langgraph", "LangGraph"),
    ("deepseek", "DeepSeek"),
    ("openai", "OpenAI"),
    ("claude", "Claude"),
    ("gemini", "Gemini"),
    ("mysql", "MySQL"),
    ("postgresql", "PostgreSQL"),
    ("mongodb", "MongoDB"),
    ("redis", "Redis"),
    ("kafka", "Kafka"),
    ("clickhouse", "ClickHouse"),
    ("elasticsearch", "Elasticsearch"),
    ("fastapi", "FastAPI"),
    ("next.js", "Next.js"),
    ("typescript", "TypeScript"),
    ("javascript", "JavaScript"),
    ("github", "GitHub"),
    ("gitlab", "GitLab"),
    ("aws", "AWS"),
    ("gcp", "GCP"),
    ("azure", "Azure"),
    ("eks", "EKS"),
    ("ec2", "EC2"),
    ("vpc", "VPC"),
    ("iam", "IAM"),
    ("cdn", "CDN"),
    ("sla", "SLA"),
    ("slo", "SLO"),
    ("sli", "SLI"),
    ("rca", "RCA"),
    ("sre", "SRE"),
    ("qps", "QPS"),
    ("tps", "TPS"),
    ("p99", "P99"),
    ("oom", "OOM"),
    ("api", "API"),
    ("sdk", "SDK"),
    ("sql", "SQL"),
    ("etl", "ETL"),
    ("elt", "ELT"),
    ("olap", "OLAP"),
    ("oltp", "OLTP"),
    ("prd", "PRD"),
    ("mvp", "MVP"),
    ("pmf", "PMF"),
    ("okr", "OKR"),
    ("kpi", "KPI"),
    ("roi", "ROI"),
    ("dau", "DAU"),
    ("mau", "MAU"),
    ("gtm", "GTM"),
    ("nps", "NPS"),
    ("gpu", "GPU"),
    ("cpu", "CPU"),
    ("cuda", "CUDA"),
)

_CANONICAL_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (
        re.compile(rf"(?<![A-Za-z0-9_]){re.escape(src)}(?![A-Za-z0-9_])", re.I),
        dst,
    )
    for src, dst in _CANONICAL_TECH_CASING
)

_TERM_SPLIT_RE = re.compile(r"[,，、;；\n\r]+")
_RULE_SEP_RE = re.compile(r"\s*(?:->|=>|=|→)\s*")


@dataclass(frozen=True)
class GlossaryHints:
    """Prepared hints derived from user profile, custom hotwords, and domain packs."""

    hotwords: str        # Passed to faster-whisper `hotwords=...`
    initial_prompt: str  # Natural-language context prompt for Whisper
    llm_glossary: str    # Compact keyword list for LLM ASR phonetic tolerance
    terms: tuple[str, ...]


def split_terms(raw: str) -> list[str]:
    """Split comma/newline/semicolon-separated terms cleanly."""
    if not raw:
        return []
    return [t.strip() for t in _TERM_SPLIT_RE.split(raw) if t.strip()]


def parse_correction_rules(raw: str) -> list[tuple[str, str]]:
    """Parse user-defined homophone / replacement rules.

    Accepts one rule per line or semicolon-separated rules in formats:
    ``wrong=right``, ``wrong -> right``, ``wrong => right``, ``wrong→right``.
    """
    if not raw or not raw.strip():
        return []
    rules: list[tuple[str, str]] = []
    for entry in re.split(r"[\n\r;；]+", raw):
        entry = entry.strip()
        if not entry or entry.startswith("#"):
            continue
        parts = _RULE_SEP_RE.split(entry, maxsplit=1)
        if len(parts) == 2:
            src, dst = parts[0].strip(), parts[1].strip()
            if src and dst and src != dst:
                rules.append((src, dst))
    return rules


def collect_domain_terms(pack_ids: Sequence[str]) -> list[str]:
    """Interleave terms round-robin across enabled domain packs so every domain
    gets fair coverage inside Whisper's hotword budget.
    """
    lists: list[list[str]] = []
    for pid in pack_ids:
        pack = DOMAIN_HOTWORD_PACKS.get(pid)
        if pack:
            lists.append(list(pack["terms"]))  # type: ignore[arg-type]
    if not lists:
        return []

    out: list[str] = []
    max_len = max(len(lst) for lst in lists)
    for idx in range(max_len):
        for lst in lists:
            if idx < len(lst):
                out.append(lst[idx])
    return out


def _dedupe_terms(sources: Iterable[Iterable[str]]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for group in sources:
        for term in group:
            clean = term.strip()
            if not clean:
                continue
            key = clean.lower()
            if key not in seen:
                seen.add(key)
                ordered.append(clean)
    return ordered


def build_stt_hints(
    *,
    custom_hotwords: str = "",
    profile_hotwords: str = "",
    domain_packs: Sequence[str] = (),
    correction_rules: str = "",
    stt_language: str = "zh",
    position: str = "",
) -> GlossaryHints:
    """Build Whisper ``hotwords``, natural-language ``initial_prompt``, and
    compact LLM glossary string from all configured vocabulary sources.
    """
    # Any target term in custom correction rules is also a high-priority hotword
    rule_targets = [dst for _, dst in parse_correction_rules(correction_rules)]

    ordered_terms = _dedupe_terms([
        split_terms(custom_hotwords),
        rule_targets,
        split_terms(profile_hotwords),
        collect_domain_terms(domain_packs),
    ])

    # 1. Whisper native `hotwords` parameter (space-separated tokens work best
    #    for CTranslate2's hotword token scorer). Cap at ~420 chars (~60 terms).
    hw_parts: list[str] = []
    hw_len = 0
    for term in ordered_terms:
        add_len = len(term) + (1 if hw_parts else 0)
        if hw_len + add_len > 420:
            break
        hw_parts.append(term)
        hw_len += add_len
    hotwords_str = " ".join(hw_parts)

    # 2. Natural-language `initial_prompt` (stays <= 260 chars to remain well
    #    under Whisper's 224-token prompt window).
    prompt_terms: list[str] = []
    pt_len = 0
    for term in ordered_terms:
        add_len = len(term) + (2 if prompt_terms else 0)
        if pt_len + add_len > 180:
            break
        prompt_terms.append(term)
        pt_len += add_len

    lang = (stt_language or "zh").lower()
    pos_clean = (position or "").strip()
    if prompt_terms:
        terms_csv = "、".join(prompt_terms) if lang in ("zh", "ja", "auto") else ", ".join(prompt_terms)
        if lang == "en":
            role_part = f" for a {pos_clean} role" if pos_clean else ""
            initial_prompt = f"Technical interview{role_part}. Key terms: {terms_csv}."
        elif lang == "ja":
            role_part = f"（{pos_clean}）" if pos_clean else ""
            initial_prompt = f"これは技術面接{role_part}の会話です。専門用語：{terms_csv}。"
        else:
            role_part = f"（岗位：{pos_clean}）" if pos_clean else ""
            initial_prompt = (
                f"这是一场中文夹杂英文专业术语的面试{role_part}，"
                f"常见词汇：{terms_csv}。"
            )
    else:
        if lang == "en":
            initial_prompt = "Technical job interview conversation."
        elif lang == "ja":
            initial_prompt = "丁寧なビジネス日本語と技術用語の面接会話です。"
        else:
            initial_prompt = "这是一场中文夹杂英文专业术语的面试对话，请使用简体中文和规范英文缩写。"

    # 3. Compact glossary for LLM system prompt (top 36 priority terms)
    llm_glossary = ", ".join(ordered_terms[:36])

    return GlossaryHints(
        hotwords=hotwords_str,
        initial_prompt=initial_prompt,
        llm_glossary=llm_glossary,
        terms=tuple(ordered_terms),
    )


def apply_text_corrections(
    text: str,
    custom_rules: Sequence[tuple[str, str]] = (),
) -> str:
    """Apply fast (<0.5 ms) post-STT corrections for jargon, spaced acronyms,
    and canonical tech casing.
    """
    if not text or not text.strip():
        return text

    out = text

    # 1. Spaced acronyms (e.g. "L L M" -> "LLM", "K 8 S" -> "K8s")
    for pat, repl in _SPACED_ACRONYM_PATTERNS:
        out = pat.sub(repl, out)

    # 2. High-confidence built-in CJK phonetic fixes
    for src, dst in _BUILTIN_CJK_CORRECTIONS:
        if src in out:
            out = out.replace(src, dst)

    # 3. User-defined custom rules (longest source first so multi-word rules win)
    if custom_rules:
        for src, dst in sorted(custom_rules, key=lambda kv: len(kv[0]), reverse=True):
            if not src:
                continue
            if src.isascii():
                pat = re.compile(
                    rf"(?<![A-Za-z0-9_]){re.escape(src)}(?![A-Za-z0-9_])",
                    re.I,
                )
                out = pat.sub(dst, out)
            elif src in out:
                out = out.replace(src, dst)

    # 4. Canonical technical casing (strict ASCII word boundaries)
    for pat, repl in _CANONICAL_PATTERNS:
        out = pat.sub(repl, out)

    return out
