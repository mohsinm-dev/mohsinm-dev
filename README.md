# Mohsin Mehmood

**Senior AI Product Engineer at Kodamai**  
AI coding agents · Developer infrastructure · ML systems

Pakistan · Open to relocation  
[Website](https://mohsinmehmood.com) · [LinkedIn](https://www.linkedin.com/in/mohsinmehmood-m/) · [Email](mailto:to.mohsinmehmood@gmail.com)

I build AI developer tools that help coding agents understand repositories, make changes, and verify that those changes meet requirements. At Kodamai, I integrate coding agents with Kelvingrove’s typed, compositional workflows, isolated execution environments, and automated verification.

I’ve also built production ML and backend systems for healthcare, enterprise supply chains, and early-stage startups. My open-source work spans Flax NNX, CPython’s C implementation, and causal inference algorithms in Uber CausalML.

## Current Work

- **Coding agents** — Repository understanding, implementation planning, and code changes in isolated environments.
- **Developer infrastructure** — Application execution, automated builds, and reproducible verification.
- **Workflow orchestration** — Integrating typed, compositional workflows from Kelvingrove into AI-assisted software development.
- **Evaluation and verification** — Using executable requirements, independent review, and regression evidence to check whether agent-generated changes meet requirements and preserve existing behavior.

## Open-Source Contributions

### Google Flax · 14 merged PRs · Top 5 contributors over 24 months

I contribute to Flax NNX, a neural network library built on JAX. My work covers module introspection, transformations, and JIT compilation. [Flax contributor rankings](https://github.com/google/flax/graphs/contributors?from=2024-12-06T19%3A00%3A00.000Z)

| Selected contribution | Pull request |
|---|---|
| Restore module methods when `nnx.tabulate` fails | [#5674](https://github.com/google/flax/pull/5674) |
| Fix `MultiMetric` `GraphDef` hashing under JIT | [#5492](https://github.com/google/flax/pull/5492) |
| Fix bound method handling in NNX transforms | [#5055](https://github.com/google/flax/pull/5055) |
| Fix JIT static argument handling with input sharding | [#4996](https://github.com/google/flax/pull/4996) |
| Fix variable hooks in `nnx.tabulate` | [#5008](https://github.com/google/flax/pull/5008) |
| Fix crashes involving empty dictionaries and `None` values | [#4891](https://github.com/google/flax/pull/4891) |

### CPython · 5 fixes and 2 backports

Fixed an assertion failure in the C implementation of `TextIOWrapper.tell()` when a file ended with a standalone carriage return. The fix landed in CPython and was backported to Python 3.13 and 3.14.

I also corrected documentation on `asyncio` cancellation, regular expressions, buffered I/O, and object comparison semantics.

### Uber CausalML · 4 merged PRs

| Contribution | Pull request |
|---|---|
| Fix a silently ignored estimation sample size parameter in uplift random forests | [#850](https://github.com/uber/causalml/pull/850) |
| Fix prediction failures on read-only arrays | [#878](https://github.com/uber/causalml/pull/878) |
| Fix bootstrap seed handling in doubly robust learners | [#879](https://github.com/uber/causalml/pull/879) |
| Enable optional backend tests on pull requests | [#977](https://github.com/uber/causalml/pull/977) |

## Technical Stack

| Area | Technologies and practices |
|---|---|
| Languages | Python, Julia, TypeScript, C/C++, Cython, SQL, Bash |
| AI agents | Tool use, MCP, LangGraph, LangChain, PydanticAI, multi-agent orchestration |
| AI infrastructure | Model routing, provider failover, structured outputs, RAG, hybrid retrieval, reranking |
| Machine learning | JAX, Flax NNX, PyTorch, Hugging Face, XGBoost, scikit-learn, LoRA, supervised fine-tuning |
| Evaluation and verification | Agent evaluation, DeepEval, regression testing, executable specifications, workflow validation |
| Backend and data | Distributed services, asynchronous pipelines, REST APIs, PostgreSQL, Redis, Qdrant, RabbitMQ, BigQuery, Airflow |
| Cloud and infrastructure | GCP, Vertex AI, AWS, Docker, GitHub Actions, OpenTelemetry |

## Engineering Interests

Formal methods and automated reasoning for AI-generated software, evaluation of autonomous agents, compositional and distributed systems, and ML framework internals.

## Research

- **Ongoing research:** How weight and KV-cache quantization affect Urdu reasoning in Qalb and Llama 3.1.
- **Interests:** Low-resource NLP, efficient ML, formal verification of AI-generated code, and coding agent evaluation.
