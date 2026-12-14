"""On-call AI agent for the task pipeline (HW 6).

It answers questions about the running system and performs a few safe operations, using only
the interfaces the pipeline already exposes: Prometheus, Loki, Tempo, the RabbitMQ Management
API and our own HTTP API. See docs/agent.md.
"""
