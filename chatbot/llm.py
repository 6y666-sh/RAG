"""claude -p 헤드리스 호출 래퍼 (API 키 없이 쓰는 CLI 방식).

개발·테스트 호출은 claude-haiku-5-5가 기본이다. 최종 시연은 CHATBOT_MODEL 환경변수로 바꾼다.
각 호출의 비용·시간·입력/캐시 토큰을 ledger에 남겨 Prefix cache 측정에 쓴다.
"""
from __future__ import annotations

import os
import time

from pipeline.evalset import call_claude
from pipeline.retrieve_v2 import CLI_ISOLATION

DEFAULT_MODEL = "claude-haiku-5-5"


class Llm:
    """call(step, system, user, schema) -> dict. self.ledger에 호출 기록이 쌓인다."""

    def __init__(self, model: str | None = None):
        self.model = model or os.environ.get("CHATBOT_MODEL") or DEFAULT_MODEL
        self.effort = os.environ.get("CHATBOT_EFFORT", "low")  # 추론 토큰을 줄여 응답을 빠르게
        self.ledger: list[dict] = []

    def call(self, step: str, system: str, user: str, schema: dict) -> dict:
        t0 = time.perf_counter()
        resp = call_claude(system, user, model=self.model, schema=schema, extra_args=CLI_ISOLATION + (("--effort", self.effort) if self.effort else ()))
        sec = time.perf_counter() - t0
        out = resp.get("structured_output")
        if not isinstance(out, dict):
            raise RuntimeError(f"{step}: structured_output 없음: {str(resp)[:300]}")
        usage = resp.get("usage") or {}
        self.ledger.append({
            "step": step, "model": self.model, "sec": round(sec, 2),
            "cost": float(resp.get("total_cost_usd") or 0),
            "input_tokens": usage.get("input_tokens"),
            "cache_read": usage.get("cache_read_input_tokens"),
            "cache_create": usage.get("cache_creation_input_tokens"),
            "output_tokens": usage.get("output_tokens"),
        })
        return out
