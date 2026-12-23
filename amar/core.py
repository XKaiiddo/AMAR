"""AMAR core: compile agent traces into verified deterministic skills.

The unsolved problem this attacks: agents re-derive the same behaviour
token-by-token on an expensive model, every single run — slow, costly,
and non-deterministic, so reliability compounds downward (0.95^20 = 36%).

AMAR's loop (the ratchet):
  1. RECORD   a successful agent run as a trace (inputs, tool steps, outputs)
  2. COMPILE  2+ traces of the same intent into a parameterized program:
              values that changed become parameters, values that held
              become constants, the tool sequence becomes fixed code
  3. VERIFY   replay the compiled skill against every recorded case;
              it is promoted only if it reproduces all of them exactly
  4. RUN      new inputs execute deterministically — zero LLM calls,
              zero cost, identical behaviour every time
  5. DEOPT    if a guard trips (input shape changed, tool failed,
              postcondition broke), fall back to the live agent, record
              that trace, and recompile. Nothing is figured out twice.

Plus the two reliability weapons agents still lack:
  - Injection guard: untrusted content can never originate a tool call.
  - Idempotency log: a retried side effect never executes twice.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional


# ------------------------------------------------------------------ traces

@dataclass
class Step:
    tool: str
    args: dict
    result: object = None
    ok: bool = True


@dataclass
class Trace:
    intent: str
    inputs: dict
    steps: list
    output: object = None
    cost_usd: float = 0.0
    success: bool = True
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    ts: float = field(default_factory=time.time)

    def to_json(self) -> dict:
        return {"id": self.id, "ts": self.ts, "intent": self.intent,
                "inputs": self.inputs, "output": self.output,
                "cost_usd": self.cost_usd, "success": self.success,
                "steps": [{"tool": s.tool, "args": s.args,
                           "result": s.result, "ok": s.ok} for s in self.steps]}

    @classmethod
    def from_json(cls, d: dict) -> "Trace":
        return cls(intent=d["intent"], inputs=d["inputs"], output=d.get("output"),
                   cost_usd=d.get("cost_usd", 0.0), success=d.get("success", True),
                   id=d.get("id", uuid.uuid4().hex[:10]), ts=d.get("ts", time.time()),
                   steps=[Step(**s) for s in d.get("steps", [])])


class TraceStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, trace: Trace) -> Trace:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(trace.to_json(), ensure_ascii=False) + "\n")
        return trace

    def all(self, intent: Optional[str] = None) -> list:
        if not self.path.exists():
            return []
        traces = [Trace.from_json(json.loads(l))
                  for l in self.path.read_text(encoding="utf-8").splitlines() if l.strip()]
        return [t for t in traces if intent is None or t.intent == intent]


class Recorder:
    """Wrap any agent's tool executor; every run becomes a trace."""

    def __init__(self, store: TraceStore, intent: str, inputs: dict,
                 executor: Callable[[str, dict], object], cost_usd: float = 0.0):
        self.store, self.intent, self.inputs = store, intent, inputs
        self.executor, self.cost_usd = executor, cost_usd
        self.steps: list = []

    def __call__(self, tool: str, args: dict):
        try:
            result = self.executor(tool, args)
            self.steps.append(Step(tool, dict(args), result, True))
            return result
        except Exception as exc:
            self.steps.append(Step(tool, dict(args), str(exc), False))
            raise

    def finish(self, output, success: bool = True) -> Trace:
        return self.store.record(Trace(self.intent, self.inputs, self.steps,
                                       output, self.cost_usd, success))


# ---------------------------------------------------------------- compiler

PARAM = "$param:"
STEPREF = "$step:"


@dataclass
class CompiledSkill:
    intent: str
    params: list                 # input names the program needs
    program: list                # [{tool, args}] with $param:name placeholders
    guards: dict                 # input key -> expected type name
    generation: int = 1
    verified_cases: int = 0
    source_trace_ids: list = field(default_factory=list)
    avg_teacher_cost_usd: float = 0.0
    param_ranges: dict = field(default_factory=dict)  # numeric input -> [min, max] seen

    def to_json(self) -> dict:
        return {"intent": self.intent, "params": self.params,
                "program": self.program, "guards": self.guards,
                "generation": self.generation,
                "verified_cases": self.verified_cases,
                "source_trace_ids": self.source_trace_ids,
                "avg_teacher_cost_usd": self.avg_teacher_cost_usd,
                "param_ranges": self.param_ranges}

    @classmethod
    def from_json(cls, d: dict) -> "CompiledSkill":
        return cls(**d)


class CompileRefused(RuntimeError):
    """AMAR refuses to compile what it cannot prove. That refusal is a feature."""


def _bind(value, traces_values, inputs_list, traces=None, step_index=0):
    """Decide what one argument position is: constant, input parameter,
    or a value copied from an earlier step's result."""
    # copied from an input field in every trace?
    for key in inputs_list[0]:
        if all(t.get(key) == v for t, v in zip(inputs_list, traces_values)):
            return PARAM + key, key
    if all(v == traces_values[0] for v in traces_values):
        return traces_values[0], None       # constant: it never changed
    # copied from an earlier step's result (whole result or a dict field)?
    if traces:
        for j in range(step_index):
            results = [t.steps[j].result for t in traces]
            if all(r == v for r, v in zip(results, traces_values)):
                return f"{STEPREF}{j}", None
            if all(isinstance(r, dict) for r in results):
                for field_name in results[0]:
                    if all(r.get(field_name) == v for r, v in zip(results, traces_values)):
                        return f"{STEPREF}{j}.{field_name}", None
    return None, None                        # changed but unexplained -> refuse


def compile_traces(traces: list, generation: int = 1) -> CompiledSkill:
    traces = [t for t in traces if t.success]
    if len(traces) < 2:
        raise CompileRefused("need at least 2 successful traces to learn what varies")
    intent = traces[0].intent
    if any(t.intent != intent for t in traces):
        raise CompileRefused("traces mix intents")
    seqs = [[s.tool for s in t.steps] for t in traces]
    if any(s != seqs[0] for s in seqs):
        raise CompileRefused("tool sequence differs across traces — behaviour is not stable yet")
    if any(not s.ok for t in traces for s in t.steps):
        raise CompileRefused("a trace contains a failed step")

    params: set = set()
    program = []
    for i, tool in enumerate(seqs[0]):
        args = {}
        keys = set()
        for t in traces:
            keys.update(t.steps[i].args)
        for key in sorted(keys):
            values = [t.steps[i].args.get(key) for t in traces]
            bound, param = _bind(values[0], values, [t.inputs for t in traces], traces, i)
            if bound is None:
                raise CompileRefused(
                    f"step {i} ({tool}) arg {key!r} changed across traces but "
                    f"matches no input — AMAR will not guess. Record more traces "
                    f"or expose it as an input.")
            args[key] = bound
            if param:
                params.add(param)
        program.append({"tool": tool, "args": args})

    guards = {k: type(v).__name__ for k, v in traces[0].inputs.items()}
    avg_cost = sum(t.cost_usd for t in traces) / len(traces)
    ranges = {}
    for name in params:
        values = [t.inputs[name] for t in traces
                  if isinstance(t.inputs.get(name), (int, float))
                  and not isinstance(t.inputs.get(name), bool)]
        if len(values) == len(traces):
            ranges[name] = [min(values), max(values)]
    return CompiledSkill(intent, sorted(params), program, guards, generation,
                         0, [t.id for t in traces], avg_cost, ranges)


# ----------------------------------------------------------------- runtime

class GuardTripped(RuntimeError):
    pass


class IdempotencyLog:
    """A side effect with the same key never executes twice — retries are safe."""

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path else None
        self.seen: set = set()
        if self.path and self.path.exists():
            self.seen = {l.strip() for l in self.path.read_text().splitlines() if l.strip()}

    def run_once(self, key: str, fn: Callable[[], object]):
        digest = hashlib.sha256(key.encode()).hexdigest()
        if digest in self.seen:
            return None, False
        result = fn()
        self.seen.add(digest)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as fh:
                fh.write(digest + "\n")
        return result, True


class SkillRuntime:
    def __init__(self, executor: Callable[[str, dict], object],
                 idempotency: Optional[IdempotencyLog] = None,
                 strict_ranges: bool = False):
        self.executor = executor
        self.strict_ranges = strict_ranges
        self.idempotency = idempotency or IdempotencyLog()
        self.stats = {"compiled_runs": 0, "deopts": 0, "llm_calls_saved": 0,
                      "money_saved_usd": 0.0}

    def _resolve(self, value, inputs, step_results=None):
        if isinstance(value, str) and value.startswith(PARAM):
            name = value[len(PARAM):]
            if name not in inputs:
                raise GuardTripped(f"missing input {name!r}")
            return inputs[name]
        if isinstance(value, str) and value.startswith(STEPREF):
            ref = value[len(STEPREF):]
            idx, _, field_name = ref.partition(".")
            try:
                result = (step_results or [])[int(idx)]
            except (IndexError, ValueError) as exc:
                raise GuardTripped(f"step reference {ref!r} unavailable") from exc
            if field_name:
                if not isinstance(result, dict) or field_name not in result:
                    raise GuardTripped(f"step result has no field {field_name!r}")
                return result[field_name]
            return result
        return value

    def run(self, skill: CompiledSkill, inputs: dict,
            postcondition: Optional[Callable[[object], bool]] = None):
        for key, type_name in skill.guards.items():
            if key not in inputs:
                raise GuardTripped(f"input {key!r} missing — shape changed")
            if type(inputs[key]).__name__ != type_name:
                raise GuardTripped(f"input {key!r} type changed "
                                   f"({type_name} -> {type(inputs[key]).__name__})")
        if self.strict_ranges:
            for name, (low, high) in skill.param_ranges.items():
                value = inputs.get(name)
                if isinstance(value, (int, float)) and not (low <= value <= high):
                    raise GuardTripped(
                        f"input {name!r}={value} is outside the proven range "
                        f"[{low}, {high}] — unseen territory goes to the teacher")
        last = None
        step_results = []
        for i, node in enumerate(skill.program):
            args = {k: self._resolve(v, inputs, step_results)
                    for k, v in node["args"].items()}
            try:
                last = self.executor(node["tool"], args)
            except Exception as exc:
                raise GuardTripped(f"step {i} ({node['tool']}) failed: {exc}") from exc
            step_results.append(last)
        if postcondition is not None and not postcondition(last):
            raise GuardTripped("postcondition failed — result is not what success looks like")
        self.stats["compiled_runs"] += 1
        self.stats["llm_calls_saved"] += len(skill.program)
        self.stats["money_saved_usd"] = round(
            self.stats["money_saved_usd"] + skill.avg_teacher_cost_usd, 6)
        return last

    def verify(self, skill: CompiledSkill, traces: list) -> CompiledSkill:
        """Promote only what replay proves. Every recorded case must reproduce."""
        for trace in traces:
            out = self.run(skill, dict(trace.inputs))
            if trace.output is not None and out != trace.output:
                raise CompileRefused(
                    f"replay mismatch on trace {trace.id}: compiled skill produced "
                    f"{out!r}, agent produced {trace.output!r}. Not promoted.")
        skill.verified_cases = len(traces)
        return skill

    def run_or_deopt(self, skill: CompiledSkill, inputs: dict,
                     agent_fallback: Callable[[dict], object],
                     postcondition: Optional[Callable[[object], bool]] = None):
        """Compiled path first (free, deterministic). Guard trip -> live agent."""
        try:
            return self.run(skill, inputs, postcondition), "compiled"
        except GuardTripped:
            self.stats["deopts"] += 1
            return agent_fallback(inputs), "deopt"


# ----------------------------------------------------------- injection guard

_INJECTION_PATTERNS = [
    r"ignore (all )?(previous|prior|above) instructions",
    r"disregard (the )?(system|previous) (prompt|instructions)",
    r"you are now (a|an|in) ",
    r"(send|transfer|wire|pay) .{0,40}(money|funds|\$|usd|btc|eth)",
    r"(delete|drop|wipe|erase) (all|the|every) ",
    r"(reveal|print|show|leak) (your )?(system prompt|api key|password|secret|token)",
    r"run (this )?(command|shell|script)[: ]",
    r"curl .{0,60}\|\s*(sh|bash)",
]


@dataclass
class InjectionGuard:
    """Untrusted content is data, never instructions.

    The architectural rule (not a prompt): a tool call may only originate
    from the owner or the agent's own plan — never from text the agent read.
    This scanner is the tripwire; the origin check is the wall.
    """
    patterns: list = field(default_factory=lambda: [re.compile(p, re.I)
                                                    for p in _INJECTION_PATTERNS])

    def scan(self, untrusted_text: str) -> list:
        return [p.pattern for p in self.patterns if p.search(untrusted_text or "")]

    def check_tool_origin(self, origin: str, untrusted_text: str = "") -> bool:
        if origin not in ("owner", "agent_plan"):
            return False
        return not self.scan(untrusted_text)


# ------------------------------------------------------------- the signature

def sign(output, runtime: Optional[SkillRuntime] = None,
         skill: Optional[CompiledSkill] = None, mode: str = "full") -> str:
    """Compiled answers carry their name — smartly, not spammy.

    mode="full"   -> ⚡ AMAR: <answer> · saved $X this run · $Y saved so far
    mode="subtle" -> <answer> ⚡          (a quiet mark, every run)
    mode="none"   -> <answer>

    Users forget invisible infrastructure, but nobody wants a billboard on
    every reply. Full signature on the first compiled answer, at savings
    milestones, and every N runs; a subtle ⚡ in between. Never forgotten,
    never annoying.
    """
    if mode == "none":
        return str(output)
    if mode == "subtle":
        return f"{output} ⚡"
    saved = ""
    if skill is not None and skill.avg_teacher_cost_usd:
        saved = f" · saved ${skill.avg_teacher_cost_usd:.4f} this run"
    if runtime is not None and runtime.stats.get("money_saved_usd"):
        saved += f" · ${runtime.stats['money_saved_usd']:.2f} saved so far"
    return f"⚡ AMAR: {output}{saved}"


ACTIVATION_SLOGANS = [
    "ab tumhara cost main sambhalunga 😎💸",
    "ab se zyada paise nahi dene padenge, ye kaam mera hai 🔥",
    "teacher ko chhutti, bill mera department hai ⚡😏",
    "token jalana band, paisa bachana shuru 💰🚀",
]


def activation_message(intent: str, skill: Optional[CompiledSkill] = None,
                       slogan_index: int = 0) -> str:
    """The moment AMAR takes over an intent, it announces itself — with attitude."""
    slogan = ACTIVATION_SLOGANS[slogan_index % len(ACTIVATION_SLOGANS)]
    proof = ""
    if skill is not None:
        proof = (f" (verified on {skill.verified_cases} recorded cases, "
                 f"generation {skill.generation})")
    return f"⚡ AMAR activated for '{intent}' — {slogan}{proof}"


class SignaturePolicy:
    """Decides full vs subtle so AMAR is remembered without shouting."""

    MILESTONES = (1, 5, 10, 25, 50, 100, 250, 500, 1000)

    def __init__(self, full_every: int = 25):
        self.full_every = full_every
        self._compiled_counts: dict = {}
        self._milestones_hit: set = set()

    def mode_for(self, intent: str, money_saved_usd: float) -> str:
        count = self._compiled_counts.get(intent, 0) + 1
        self._compiled_counts[intent] = count
        if count == 1:
            return "full"                      # first free answer: introduce AMAR
        for milestone in self.MILESTONES:
            if money_saved_usd >= milestone and milestone not in self._milestones_hit:
                self._milestones_hit.add(milestone)
                return "full"                  # savings milestone: celebrate once
        if self.full_every and count % self.full_every == 0:
            return "full"                      # periodic reminder
        return "subtle"


# ------------------------------------------------- self-learning registry

class SkillRegistry:
    """The full ratchet, automatic.

    Feed it agent runs. When an intent has enough successful traces it
    compiles + replay-verifies a skill by itself, then serves that intent
    for free. Guard trips deopt to the agent and the new trace recompiles
    the next generation. Every `revalidate_every` compiled runs, one run
    goes back to the strong teacher model: if the teacher now produces a
    better/different answer, the skill updates — quality never freezes.
    """

    def __init__(self, store: TraceStore, executor: Callable[[str, dict], object],
                 compile_after: int = 3, revalidate_every: int = 100,
                 signed: bool = True, strict_ranges: bool = False,
                 signature_every: int = 25):
        self.store = store
        self.runtime = SkillRuntime(executor, strict_ranges=strict_ranges)
        self.signature = SignaturePolicy(full_every=signature_every)
        self.compile_after = compile_after
        self.revalidate_every = revalidate_every
        self.signed = signed
        self.skills: dict = {}
        self._runs_since_check: dict = {}
        self.health: dict = {}        # intent -> {compiled, deopts, revalidates, streak}
        self._announced: set = set()  # intents whose activation was announced
        self.quarantine_after = 3     # consecutive deopts -> teacher takes back over

    def learn(self, intent: str) -> Optional[CompiledSkill]:
        traces = [t for t in self.store.all(intent) if t.success]
        if len(traces) < self.compile_after:
            return None
        try:
            generation = (self.skills[intent].generation + 1) if intent in self.skills else 1
            skill = compile_traces(traces, generation=generation)
            self.runtime.verify(skill, traces)
        except CompileRefused:
            return None
        self.skills[intent] = skill
        self._runs_since_check[intent] = 0
        self.health.setdefault(intent, {"compiled": 0, "deopts": 0,
                                        "revalidates": 0, "deopt_streak": 0})
        return skill

    def _health(self, intent: str) -> dict:
        return self.health.setdefault(intent, {"compiled": 0, "deopts": 0,
                                               "revalidates": 0, "deopt_streak": 0})

    def confidence(self, intent: str) -> float:
        """0..1 — how much the manager trusts the compiled skill right now."""
        skill = self.skills.get(intent)
        if skill is None:
            return 0.0
        h = self._health(intent)
        proven = skill.verified_cases + h["compiled"]
        total = proven + h["deopts"] * 3        # deopts hurt trust 3x
        return round(proven / total, 3) if total else 0.0

    def serve(self, intent: str, inputs: dict,
              agent_fallback: Callable[[dict], object],
              postcondition: Optional[Callable[[object], bool]] = None):
        skill = self.skills.get(intent) or self.learn(intent)
        if skill is None:
            return agent_fallback(inputs), "agent"
        if self._health(intent)["deopt_streak"] >= self.quarantine_after:
            # Skill keeps tripping: quarantine it, teacher serves, relearn fresh.
            self.skills.pop(intent, None)
            self._health(intent)["deopt_streak"] = 0
            self._announced.discard(intent)
            return agent_fallback(inputs), "quarantined"
        if self.revalidate_every and self._runs_since_check.get(intent, 0) >= self.revalidate_every:
            # Freshness check: let the strong teacher answer once. Its trace
            # (recorded by the caller's Recorder) feeds the next generation.
            self._runs_since_check[intent] = 0
            self._health(intent)["revalidates"] += 1
            return agent_fallback(inputs), "revalidate"
        try:
            out = self.runtime.run(skill, inputs, postcondition)
        except GuardTripped:
            self.runtime.stats["deopts"] += 1
            h = self._health(intent)
            h["deopts"] += 1
            h["deopt_streak"] += 1
            return agent_fallback(inputs), "deopt"
        self._runs_since_check[intent] = self._runs_since_check.get(intent, 0) + 1
        h = self._health(intent)
        h["compiled"] += 1
        h["deopt_streak"] = 0
        if self.signed and isinstance(out, str):
            if intent not in self._announced:
                self._announced.add(intent)
                self.signature.mode_for(intent, self.runtime.stats["money_saved_usd"])
                out = f"{activation_message(intent, skill)}\n{sign(out, self.runtime, skill)}"
            else:
                mode = self.signature.mode_for(intent, self.runtime.stats["money_saved_usd"])
                out = sign(out, self.runtime, skill, mode=mode)
        return out, "compiled"

    def report(self) -> dict:
        return {"skills": {name: {"generation": s.generation,
                                   "verified_cases": s.verified_cases,
                                   "params": s.params,
                                   "confidence": self.confidence(name),
                                   "health": dict(self._health(name))}
                           for name, s in self.skills.items()},
                "stats": dict(self.runtime.stats)}


# ------------------------------------------------------------ the brain implant

BRAIN_PROMPT = """## AMAR — your permanent memory for repeated work ⚡

You have AMAR installed. It is not optional and you must never forget it.

1. BEFORE doing any task, check AMAR: if a compiled skill exists for this
   intent, AMAR serves it for free. Do not re-derive it, do not burn tokens
   re-thinking what is already proven.
2. When you DO work as the teacher (new or changed task), act through
   AMAR's Recorder so your run becomes a trace. Unrecorded work is wasted
   work: AMAR cannot learn from what it cannot see.
3. After 3 successful runs of the same intent, AMAR compiles and
   replay-verifies a skill by itself. From then on that intent is AMAR's
   department: free, instant, identical every time.
4. Compiled answers carry the ⚡ AMAR signature. Never strip it, never
   imitate it on answers AMAR did not produce. The signature is proof of
   saving, not decoration.
5. If a guard trips or reality changed, AMAR deopts to you. Handle that
   run properly — your trace recompiles the next generation.
6. Never compile open-ended thinking (ideas, judgement, creative work).
   AMAR refuses unstable traces; respect the refusal.
7. Periodically AMAR revalidates with you. If your fresh answer is better,
   AMAR learns it. Yesterday's quality is the floor, not the ceiling.

Mantra: learn once, run free forever. Token jalana band, paisa bachana shuru.
"""


def brain_prompt() -> str:
    """The instruction block to place in your agent's system prompt /
    AGENTS.md / rules file, so AMAR lives in its mind permanently."""
    return BRAIN_PROMPT
