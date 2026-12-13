# Mohsin Mehmood

Senior AI Product Engineer at Kodamai · AI Agents · ML Systems · Distributed Software

Website · LinkedIn · Email (mailto:to.mohsinmehmood@gmail.com) · Pakistan · Open to relocation

I build AI systems that write, execute and evaluate software. My work sits at the intersection of agentic AI, developer infrastructure, formal methods and distributed systems.

At Kodamai, I work on AI-powered developer tools, integrating coding agents with mathematically structured workflow orchestration, application execution and automated verification through Kelvingrove.

I’ve also built production ML and backend systems across healthcare, enterprise supply chains and early-stage startups, and contributed directly to the internals of Google Flax, CPython and Uber CausalML.

## What I'm Working On

- AI-powered software engineering — Coding agents that understand repositories, plan implementations, modify applications and evaluate their own work.
- Trustworthy AI systems — Connecting AI-generated software with executable requirements, independent review and regression evidence.
- Kelvingrove applications — Integrating typed, compositional workflows into AI-assisted software development.
- Developer infrastructure — Application execution, isolated coding environments, automated build pipelines and reproducible verification.
- Agent evaluation — Exploring how to identify unintended behavioral changes and preserve previously established application behavior.

## Open-Source Contributions

### Google Flax · 14 merged PRs [#5 in last 24 Months]

Contributing to the internals of Flax NNX, the neural network library built on JAX.

| Contribution | PR |
|---|---|
| Restore module methods when nnx.tabulate fails | #5674 |
| Fix MultiMetric GraphDef hashing under JIT | #5492 |
| Fix bound method handling in NNX transforms | #5055 |
| Fix JIT static arguments with input sharding | #4996 |
| Fix variable hooks in nnx.tabulate | #5008 |
| Fix crashes involving empty dictionaries and None values | #4891 |

View all merged Flax contributions →

### Python CPython · 5 fixes and 2 backports

Fixed an assertion failure in the C implementation of TextIOWrapper.tell() triggered by files ending with a standalone carriage return.

The fix was merged into CPython and backported to Python 3.13 and 3.14.

Original fix · Python 3.13 · Python 3.14

Additional contributions include documentation corrections covering asyncio cancellation, regular expressions, buffered I/O and object comparison semantics.

### Uber CausalML · 4 merged PRs

Contributions to causal inference algorithms, uplift modeling and testing infrastructure.

- #850 — Fixed a silently ignored estimation sample size parameter in uplift random forests.
- #878 — Fixed prediction failures on read-only arrays.
- #879 — Fixed bootstrap seed handling in doubly robust learners.
- #977 — Enabled optional backend tests on pull requests.

## Technical Stack

| Domain | Technologies |
|---|---|
| Languages | Python, Julia, TypeScript, C/C++, Cython, SQL, Bash |
| AI Agents | Tool-use architectures, MCP, LangGraph, LangChain, PydanticAI, multi-agent orchestration |
| AI Infrastructure | Model routing, provider failover, structured outputs, RAG, hybrid retrieval, reranking |
| Machine Learning | JAX, Flax NNX, PyTorch, Hugging Face, XGBoost, scikit-learn, LoRA, SFT |
| Evaluation & Verification | Agent evaluation, DeepEval, regression testing, executable specifications, workflow validation |
| Backend | Distributed services, asynchronous pipelines, REST APIs, message queues |
| Infrastructure | GCP, Vertex AI, AWS, Docker, GitHub Actions, OpenTelemetry |
| Data | PostgreSQL, Redis, Qdrant, RabbitMQ, BigQuery, Airflow |

## Engineering Interests

- AI agents for software engineering
- Formal methods for AI-generated software
- Compositional and distributed systems
- Automated reasoning and program verification
- ML framework internals
- Reliable evaluation of autonomous agents

———

mohsinmehmood.com · LinkedIn · Email (mailto:to.mohsinmehmood@gmail.com)
