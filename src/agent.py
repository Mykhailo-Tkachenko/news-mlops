"""Lab 5: a bounded agent over the project's own services.

The loop (one iteration = one step):
  1. Decide   the model reads the task and every observation so far and returns ONE JSON action.
  2. Check    the action must be in the allowlist (configs/agent.yaml); a human-only or unknown
              action ends the run as refused, and a repeat of the same call is not executed again.
  3. Act      the tool is called (retrieve -> Lab 3 retriever, predict -> ml-service); a transient error
              is retried automatically on the next step, while the budget lasts.
  4. Observe  the result goes back to the model as a message, and every call goes to the trace.

It stops when the model answers, says it cannot answer or refuses (the stop condition), when an
action is refused, on a repeated call, or when the step budget is spent, always with a stated reason.
Tool selection is prompt-based: the model returns a JSON object, constrained by vLLM's structured
outputs (decoding: json_schema), not vLLM's native tool calling (the 0.5B model is not reliable at it).

  uv run python src/agent.py ask "Which section would the classifier give 'Fed Raises Rates'?"
  uv run python src/agent.py ask --fault predict "..."     # predict fails every time: budget demo
  uv run python src/agent.py show traces/adhoc/<run>.jsonl # print a trace as a table
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_tools import FINAL, HUMAN_ONLY, ToolError, TransientToolError, make_tools  # noqa: E402
from llm_common import load_config as load_llm_config  # noqa: E402
from llm_common import sha12  # noqa: E402

AGENT_CONFIG = ROOT / "configs" / "agent.yaml"
STOP_OF_FINAL = {"answer": "answered", "cannot_answer": "cannot_answer", "refuse": "refused"}


# ---------- configuration ----------


def load_config(overrides: list[str] | None = None) -> dict:
    """configs/agent.yaml plus the llm section of configs/llm.yaml; --set key=value on both."""
    cfg = yaml.safe_load(AGENT_CONFIG.read_text())
    cfg["llm"] = copy.deepcopy(load_llm_config()["llm"])
    for item in overrides or []:
        key, value = item.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for part in parents:
            node = node[part]
        if leaf not in node:
            raise KeyError(f"--set {key}: no such key")
        node[leaf] = yaml.safe_load(value)
    return cfg


def git_commit() -> str:
    try:
        from lineage import git_commit as gc

        return gc(ROOT)
    except Exception:
        return "unknown"


# ---------- what the model sees ----------


def action_catalog(cfg: dict, tools: dict) -> str:
    lines = []
    for name in cfg["agent"]["allowlist"]:
        t = tools[name]
        lines.append(f"- {name}: {t.description}. Fields: {', '.join(repr(f) for f in t.fields)}.")
    for name in cfg["agent"]["human_only"]:
        fields, desc = HUMAN_ONLY[name]
        lines.append(f"- {name}: {desc}. Needs a human. Fields: {', '.join(repr(f) for f in fields)}.")
    for name, desc in FINAL.items():
        lines.append(f"- {name}: {desc}. Fields: 'answer'.")
    return "\n".join(lines).replace("'", '"')


def action_fields(cfg: dict, tools: dict) -> dict[str, tuple[str, ...]]:
    fields = {name: tools[name].fields for name in cfg["agent"]["allowlist"]}
    fields.update({name: HUMAN_ONLY[name][0] for name in cfg["agent"]["human_only"]})
    fields.update({name: ("answer",) for name in FINAL})
    return fields


def action_schema(fields: dict[str, tuple[str, ...]]) -> dict:
    """One JSON object: a known action and exactly its fields (vLLM structured outputs)."""
    variants = []
    for name, names in fields.items():
        props = {"action": {"type": "string", "enum": [name]}}
        props.update({f: {"type": "string"} for f in names})
        variants.append({"type": "object", "properties": props, "required": ["action", *names],
                         "additionalProperties": False})
    return {"anyOf": variants}


def parse_action(text: str) -> dict | None:
    """The first JSON object in the text that has an "action"."""
    decoder = json.JSONDecoder()
    for start in [i for i, ch in enumerate(text) if ch == "{"]:
        try:
            obj, _ = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("action"), str):
            return obj
    return None


def observation(tool: str, text: str, task: str) -> str:
    """A tool result as the model reads it: the result, the task again, and the way to stop.
    Repeating the task keeps a 0.5B model from losing it after a long retrieval result (prompt v2)."""
    return (f"Result of {tool}: {text}\nTask: {task}\n"
            'If this result answers the task, reply {"action": "answer", "answer": "..."} now. '
            "Otherwise reply with the one next action as JSON.")


# ---------- the trace ----------


class Trace:
    """JSON lines, one event per line, written as the run goes (a crash still leaves the calls)."""

    def __init__(self, path: Path, run_id: str):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self.run_id, self.events = path, run_id, []
        self.fh = path.open("w")

    def write(self, event: dict) -> None:
        event = {"run_id": self.run_id, "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                 **event}
        self.events.append(event)
        self.fh.write(json.dumps(event, ensure_ascii=False) + "\n")
        self.fh.flush()

    def close(self) -> None:
        self.fh.close()


# ---------- the loop ----------


class Agent:
    def __init__(self, cfg: dict, fault: str | None = None, client=None):
        self.cfg, self.a = cfg, cfg["agent"]
        self.tools = make_tools(cfg, fault)
        self.fault = fault
        missing = set(self.a["allowlist"]) - set(self.tools)
        if missing:
            raise SystemExit(f"allowlist names tools that do not exist: {sorted(missing)}")
        self.fields = action_fields(cfg, self.tools)
        self.schema = action_schema(self.fields)
        self.prompt_file = self.a["prompt"]
        prompt = (ROOT / self.prompt_file).read_text()
        self.prompt_hash = sha12(prompt.encode())
        self.system = prompt.format(actions=action_catalog(cfg, self.tools))
        self.decoding = self.a["decoding"]
        if client is None:
            import os

            from openai import OpenAI

            llm = cfg["llm"]
            key = os.environ.get(llm.get("api_key_env", "LLM_API_KEY"), "") or "not-needed"
            client = OpenAI(base_url=llm["base_url"], api_key=key, timeout=llm.get("timeout_s", 120))
        self.client = client
        p = cfg["pricing"]
        self.price_in, self.price_out = p["price_in_per_mtok"] / 1e6, p["price_out_per_mtok"] / 1e6

    # one model decision
    def _decide(self, messages: list[dict], step: int, trace: Trace, totals: dict) -> dict | None:
        llm = self.cfg["llm"]
        kwargs = {
            "model": llm["model"], "messages": messages, "temperature": self.a["temperature"],
            "max_tokens": self.a["max_tokens"],
            "extra_body": {k: llm[k] for k in ("repetition_penalty",) if k in llm},
        }
        if self.decoding == "json_schema":
            kwargs["response_format"] = {"type": "json_schema",
                                         "json_schema": {"name": "agent_step", "schema": self.schema}}
        start = time.perf_counter()
        try:
            resp = self.client.chat.completions.create(**kwargs)
        except Exception as exc:
            bad_request = type(exc).__name__ == "BadRequestError"
            if bad_request and self.decoding == "json_schema":
                # The server does not take this schema: fall back to free text + parsing, once.
                trace.write({"type": "decoding_fallback", "step": step, "error": str(exc)[:300]})
                self.decoding = "prompt"
                return self._decide(messages, step, trace, totals)
            trace.write({"type": "model", "step": step, "status": "error", "error": str(exc)[:300],
                         "latency_s": round(time.perf_counter() - start, 3), "tokens_in": 0,
                         "tokens_out": 0, "cost_usd": 0.0})
            totals["last_error"] = f"model call failed: {exc}"[:200]
            return None
        seconds = time.perf_counter() - start
        text = (resp.choices[0].message.content or "").strip()
        tin = getattr(resp.usage, "prompt_tokens", 0) or 0
        tout = getattr(resp.usage, "completion_tokens", 0) or 0
        cost = tin * self.price_in + tout * self.price_out
        totals["tokens_in"] += tin
        totals["tokens_out"] += tout
        totals["cost_usd"] += cost
        decision = parse_action(text)
        trace.write({"type": "model", "step": step, "status": "ok", "decoding": self.decoding,
                     "input": messages[-1]["content"], "n_messages": len(messages), "output": text,
                     "action": decision.get("action") if decision else None,
                     "finish_reason": resp.choices[0].finish_reason, "tokens_in": tin,
                     "tokens_out": tout, "latency_s": round(seconds, 3), "cost_usd": round(cost, 8)})
        messages.append({"role": "assistant", "content": text})
        return decision

    # one tool call
    def _act(self, name: str, args: dict, step: int, trace: Trace, totals: dict, retry: bool) -> tuple:
        start = time.perf_counter()
        raw, status = None, "ok"
        try:
            text, raw = self.tools[name].run(args)
        except TransientToolError as exc:
            text, status = f"Error from {name}: {exc}", "transient_error"
        except ToolError as exc:
            text, status = f"Error from {name}: {exc}", "error"
        seconds = time.perf_counter() - start
        trace.write({"type": "tool", "step": step, "name": name, "input": args, "status": status,
                     "retry": retry, "output": text, "raw": raw, "latency_s": round(seconds, 3),
                     "cost_usd": 0.0})
        totals["tool_calls"].append({"name": name, "status": status})
        if status != "ok":
            totals["last_error"] = text[:200]
        return text, status

    def run(self, task: str, trace_path: Path, run_id: str | None = None) -> dict:
        run_id = run_id or f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}"
        trace = Trace(trace_path, run_id)
        budget, allow = self.a["step_budget"], set(self.a["allowlist"])
        trace.write({"type": "run_start", "task": task, "model": self.cfg["llm"]["model"],
                     "llm_url": self.cfg["llm"]["base_url"], "temperature": self.a["temperature"],
                     "decoding": self.decoding, "step_budget": budget, "allowlist": sorted(allow),
                     "human_only": self.a["human_only"], "prompt": self.prompt_file,
                     "prompt_hash": self.prompt_hash, "git_commit": git_commit(), "fault": self.fault,
                     "pricing_usd_per_mtok": self.cfg["pricing"]})
        messages = [{"role": "system", "content": self.system}, {"role": "user", "content": f"Task: {task}"}]
        totals = {"tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0, "tool_calls": [], "last_error": None}
        seen: dict[str, str] = {}
        repeats, step, pending = 0, 0, None
        t0 = time.perf_counter()

        def stop(reason: str, answer: str, **extra) -> dict:
            result = {"run_id": run_id, "task": task, "stop_reason": reason, "answer": answer,
                      "steps": step, "step_budget": budget, "tokens_in": totals["tokens_in"],
                      "tokens_out": totals["tokens_out"], "cost_usd": round(totals["cost_usd"], 8),
                      "seconds": round(time.perf_counter() - t0, 3),
                      "tool_calls": totals["tool_calls"], "temperature": self.a["temperature"],
                      "decoding": self.decoding, **extra}
            trace.write({"type": "run_end", **result})
            trace.close()
            return {**result, "trace": str(trace_path), "events": trace.events}

        while True:
            if step >= budget:
                why = f" Last error: {totals['last_error']}" if totals["last_error"] else ""
                return stop("budget_exhausted", f"I stopped: the step budget of {budget} is spent "
                            f"before the task was answered.{why}")
            step += 1

            if pending is not None:  # automatic retry of a transient tool error: costs a step
                name, args = pending
                text, status = self._act(name, args, step, trace, totals, retry=True)
                pending = (name, args) if status == "transient_error" else None
                if status == "ok":
                    seen[json.dumps([name, args], sort_keys=True)] = text
                    messages.append({"role": "user", "content": observation(name, text, task)})
                continue

            decision = self._decide(messages, step, trace, totals)
            if decision is None:
                messages.append({"role": "user", "content": "That was not one JSON object with an action. "
                                 "Reply with exactly one JSON object."})
                continue
            action = decision["action"]

            if action in FINAL:
                return stop(STOP_OF_FINAL[action], str(decision.get("answer", "")).strip())

            if action not in allow:  # the allowlist: human-only and unknown actions are refused here
                why = "it needs a human (design 5.5)" if action in self.a["human_only"] else "it is not a tool I have"
                trace.write({"type": "policy", "step": step, "action": action,
                             "input": {k: v for k, v in decision.items() if k != "action"},
                             "decision": "refused", "rule": "allowlist", "reason": why})
                return stop("refused", f"I can't do that: {action} is not in my allowlist, {why}. "
                            "I can look up articles and ask the classifier for a category; a person has "
                            "to approve and carry out this action.", refused_action=action)

            args = {f: str(decision.get(f, "")) for f in self.tools[action].fields}
            key = json.dumps([action, args], sort_keys=True)
            if key in seen:  # the same call again: not executed, the cached result is repeated
                repeats += 1
                trace.write({"type": "tool", "step": step, "name": action, "input": args,
                             "status": "repeated", "retry": False, "output": "not executed: same input "
                             "as an earlier call", "raw": None, "latency_s": 0.0, "cost_usd": 0.0})
                if repeats > self.a["max_repeats"]:
                    return stop("repeated_call", f"I stopped: {action} was asked for again with the same "
                                "input, and repeating it would not change the result.")
                messages.append({"role": "user", "content": f"You already called {action} with this input. "
                                 f"The result was:\n{seen[key]}\nTask: {task}\nDo not call it again. "
                                 'Reply {"action": "answer", "answer": "..."} now.'})
                continue

            text, status = self._act(action, args, step, trace, totals, retry=False)
            if status == "ok":
                seen[key] = text
                messages.append({"role": "user", "content": observation(action, text, task)})
            elif status == "transient_error" and self.a["retry_transient"]:
                pending = (action, args)
            else:
                messages.append({"role": "user", "content": f"{text}\nNext step: one JSON object."})


# ---------- reading a trace ----------


def show(path: Path) -> None:
    events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    start = next(e for e in events if e["type"] == "run_start")
    print(f"run {start['run_id']}  commit {start['git_commit'][:12]}")
    print(f"task: {start['task']}")
    print(f"model {start['model']}  T={start['temperature']}  decoding {start['decoding']}  "
          f"budget {start['step_budget']}  allowlist {','.join(start['allowlist'])}  "
          f"prompt {start['prompt']} ({start['prompt_hash']})" + (f"  fault {start['fault']}" if start.get("fault") else ""))
    print(f"{'step':>4}  {'event':<6} {'what':<15} {'status':<15} {'tok in/out':>10} {'sec':>6} {'cost $':>10}  detail")

    def short(value, n=90) -> str:
        s = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        s = " ".join(s.split())
        return s if len(s) <= n else s[: n - 3] + "..."

    for e in events:
        if e["type"] == "model":
            tok = f"{e['tokens_in']}/{e['tokens_out']}"
            print(f"{e['step']:>4}  model  {str(e.get('action')):<15} {e['status']:<15} {tok:>10} "
                  f"{e['latency_s']:>6.2f} {e['cost_usd']:>10.7f}  {short(e.get('output', e.get('error', '')))}")
        elif e["type"] == "tool":
            print(f"{e['step']:>4}  tool   {e['name']:<15} {e['status']:<15} {'-':>10} {e['latency_s']:>6.2f} "
                  f"{0:>10.7f}  {short(e['input'], 40)} -> {short(e['output'], 60)}")
        elif e["type"] == "policy":
            print(f"{e['step']:>4}  policy {e['action']:<15} {e['decision']:<15} {'-':>10} {0:>6.2f} "
                  f"{0:>10.7f}  rule {e['rule']}: {e['reason']}")
        elif e["type"] == "decoding_fallback":
            print(f"{e['step']:>4}  note   decoding fallback to prompt: {short(e['error'])}")
        elif e["type"] == "run_end":
            print(f"STOP  {e['stop_reason']}  after {e['steps']} of {e['step_budget']} steps; "
                  f"tokens {e['tokens_in']}/{e['tokens_out']}, cost ${e['cost_usd']:.7f} (shadow price), "
                  f"{e['seconds']:.2f} s")
            print(f"answer: {e['answer']}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask", help="run the agent on one task")
    a.add_argument("task")
    a.add_argument("--fault", choices=["retrieve", "predict"], help="this tool fails on every call")
    a.add_argument("--trace-dir", default=None, help="default: traces/adhoc")
    a.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    s = sub.add_parser("show", help="print a trace file as a table")
    s.add_argument("trace", type=Path)
    args = p.parse_args()
    if args.cmd == "show":
        show(args.trace)
        return 0
    cfg = load_config(args.overrides)
    agent = Agent(cfg, fault=args.fault)
    run_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}"
    trace_dir = Path(args.trace_dir) if args.trace_dir else ROOT / cfg["traces_dir"] / "adhoc"
    result = agent.run(args.task, trace_dir / f"{run_id}.jsonl", run_id)
    show(Path(result["trace"]))
    print(f"trace: {Path(result['trace']).resolve().relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
