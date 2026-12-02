"""claude -p 헤드리스 호출 래퍼 (API 키 없이 쓰는 CLI 방식).

개발·테스트 호출은 claude-haiku-5-5가 기본이다. 최종 시연은 CHATBOT_MODEL 환경변수로 바꾼다.
각 호출의 비용·시간·입력/캐시 토큰을 ledger에 남겨 Prefix cache 측정에 쓴다.
"""
from __future__ import annotations

import json
import os
import subprocess
import time

from pipeline.evalset import CLAUDE_BIN, CLAUDE_TIMEOUT_S, MAX_BUDGET_USD
from pipeline.retrieve_v2 import CLI_ISOLATION

DEFAULT_MODEL = "claude-haiku-5-5"
ANSWER_STEP = "05-07 answer"


def _run_claude(system: str, user: str, model: str, schema: dict, extra_args: tuple, env: dict | None) -> dict:
    """pipeline.evalset.call_claude와 같은 명령을 만들되 자식 프로세스 환경(env)을 지정할 수 있다."""
    cmd = [
        CLAUDE_BIN, "-p", user,
        "--model", model,
        "--output-format", "json",
        "--json-schema", json.dumps(schema, ensure_ascii=False),
        "--system-prompt", system,
        "--tools", "",
        "--no-session-persistence",
        "--max-budget-usd", str(MAX_BUDGET_USD),
        *extra_args,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=CLAUDE_TIMEOUT_S, env=env)
    if proc.returncode != 0:
        raise RuntimeError(
            f"claude -p 실패 (exit {proc.returncode}): {proc.stderr.strip()[:300]} {proc.stdout[:300]}"
        )
    return json.loads(proc.stdout)


class Llm:
    """call(step, system, user, schema) -> dict. self.ledger에 호출 기록이 쌓인다."""

    def __init__(self, model: str | None = None, answer_thinking: int | None = None):
        self.model = model or os.environ.get("CHATBOT_MODEL") or DEFAULT_MODEL
        self.effort = os.environ.get("CHATBOT_EFFORT", "low")  # 추론 토큰을 줄여 응답을 빠르게
        if answer_thinking is None:  # 인자 > 환경변수 > 기본 0(측정 fin10에서 채택)
            answer_thinking = int(os.environ.get("CHATBOT_ANSWER_THINKING") or 0)
        self.answer_thinking = answer_thinking  # 답변 단계만 추론 토큰 상한(MAX_THINKING_TOKENS)을 건다
        self.ledger: list[dict] = []

    def call(self, step: str, system: str, user: str, schema: dict) -> dict:
        t0 = time.perf_counter()
        env = None
        if step == ANSWER_STEP and self.answer_thinking is not None:
            env = {**os.environ, "MAX_THINKING_TOKENS": str(self.answer_thinking)}
        extra = CLI_ISOLATION + (("--effort", self.effort) if self.effort else ())
        resp, out = {}, None
        for attempt in (1, 2):  # 간헐적 실패(실행 오류·시간 초과·잘못된 JSON·구조화 출력 없음)는 한 번만 다시 시도한다
            try:
                resp = _run_claude(system, user, self.model, schema, env=env, extra_args=extra)
                out = resp.get("structured_output")
                if not isinstance(out, dict):
                    raise RuntimeError(f"{step}: structured_output 없음: {str(resp)[:300]}")
                break
            except (RuntimeError, subprocess.TimeoutExpired, json.JSONDecodeError):
                if attempt == 2:
                    raise
        sec = time.perf_counter() - t0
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
