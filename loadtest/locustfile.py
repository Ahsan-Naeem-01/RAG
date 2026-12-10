"""Locust workload: users ask insurance questions through the gateway.

Cache is bypassed by default (USE_CACHE=false) so every request exercises the full pipeline.
"""
import json
import os
import random

from locust import HttpUser, between, events, task

QUESTIONS = [
    "What risks are covered under the motor insurance policy?",
    "What are the major exclusions under the home insurance policy?",
    "Does international travel insurance cover medical emergencies?",
    "What documents are required to submit a motor insurance claim?",
    "Does motor insurance cover damage caused by flooding?",
    "What is the difference between domestic and international travel insurance coverage?",
    "Under what circumstances can an insurance claim be rejected?",
    "Does home insurance cover theft? What conditions apply?",
    "Does travel insurance cover damage to a spacecraft?",
    "What is the price of Bitcoin today?",
]
_qfile = os.path.join(os.path.dirname(__file__), "..", "eval", "questions.jsonl")
if os.path.exists(_qfile):
    with open(_qfile, encoding="utf-8") as fh:
        QUESTIONS += [json.loads(line)["question"] for line in fh if line.strip()]

USE_CACHE = os.getenv("USE_CACHE", "false").lower() == "true"
THINK_MIN = float(os.getenv("THINK_MIN", "0.5"))  # seconds between a user's questions
THINK_MAX = float(os.getenv("THINK_MAX", "1.5"))


class RagUser(HttpUser):
    wait_time = between(THINK_MIN, THINK_MAX)

    @task
    def ask(self):
        q = random.choice(QUESTIONS)
        with self.client.post("/query", json={"question": q, "use_cache": USE_CACHE}, name="/query",
                              catch_response=True, timeout=120) as r:
            if r.status_code == 200:
                r.success()
            else:
                r.failure(f"HTTP {r.status_code}")


@events.init_command_line_parser.add_listener
def _(parser):
    parser.add_argument("--scenario", default="", help="label only")
