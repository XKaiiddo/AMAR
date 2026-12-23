<p align="center"><img src="docs/banner.svg" alt="AMAR — The Agent Compiler" width="100%"></p>

<p align="center"><b>Your agent figured it out once. Why does it pay to figure it out forever?</b></p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="Zero dependencies" src="https://img.shields.io/badge/dependencies-zero-brightgreen">
  <img alt="Tests" src="https://img.shields.io/badge/tests-19%20passing-brightgreen">
  <img alt="License MIT" src="https://img.shields.io/badge/license-MIT-blue">
  <img alt="Status" src="https://img.shields.io/badge/status-v0.1%20early-orange">
  <img alt="PRs welcome" src="https://img.shields.io/badge/PRs-welcome-ff69b4">
</p>

<p align="center">
  <a href="#the-problem">Problem</a> ·
  <a href="#how-amar-works">How it works</a> ·
  <a href="#quickstart-10-seconds">Quickstart</a> ·
  <a href="#setup-with-your-agent">Setup</a> ·
  <a href="#accuracy-how-amar-avoids-being-wrong">Accuracy</a> ·
  <a href="#the-signature">Signature</a> ·
  <a href="#faq">FAQ</a>
</p>

---

## The problem

Every agent run re-derives its behaviour token by token on an expensive
model: slow, costly, and non-deterministic. Reliability compounds downward —
a step that is 95% reliable succeeds only **36%** of the time over a 20-step
task. The model already solved your task yesterday. Today it pays full price
to solve it again, and might solve it *differently*.

Frontier labs sell tokens. They will never sell you the thing that makes
tokens unnecessary. **AMAR does.**

## How AMAR works

```text
RECORD ──► COMPILE ──► VERIFY ──► RUN FREE ──► guard trips? ──► DEOPT to teacher
  ▲                                                                 │
  └────────────────────── new trace recompiles ◄────────────────────┘
```

| Stage | What happens |
|---|---|
| **Record** | Successful agent runs become traces: inputs, tool steps, output, cost. |
| **Compile** | 2+ traces of one intent become a deterministic program. Values that changed become parameters, values that held become constants, step results feeding later steps become references, the tool sequence becomes fixed code. |
| **Verify** | The compiled skill is replayed against **every** recorded case. It is promoted only if it reproduces all of them exactly. |
| **Run free** | New inputs execute with zero LLM calls: instant, $0, identical every time. |
| **Deopt** | A guard trips (input shape/type/range changed, tool failed, postcondition broke) → the strong teacher model handles that run, its trace recompiles the next generation. |
| **Revalidate** | Every N compiled runs (default 100), one run returns to the teacher. If the teacher's answer improved, the skill learns it. |

**The refusal is the feature.** AMAR refuses to compile what it cannot prove:
unstable tool sequence, an argument that changed but matches no input or step
result, a replay mismatch. A compiler that guesses is just another
hallucination with a build step.

## Quickstart (10 seconds)

```bash
git clone https://github.com/XKaiiddo/AMAR
cd AMAR
python3 -m amar demo
```

```text
1) Live agent runs the task 3 times (each run: LLM thinking, $0.04):
   Hi Priya, your bill is $80.
   Hi Rohan, your bill is $0.
   Hi Meera, your bill is $180.

2) Compiled into a deterministic skill, verified by replaying 3 recorded cases exactly.

3) 1,000 more runs via the compiled skill: 0.01s total, $0.00 LLM cost
   last output: ⚡ AMAR: Hi Arjun, your bill is $1225. · saved $0.0400 this run · $40.12 saved so far
```

The demo agent is a labelled simulation. AMAR is model-agnostic and wraps
any real agent through its tool executor. Zero dependencies, Python 3.10+,
standard library only.

## Setup with your agent

### The idea: the strong model is the teacher

AMAR does not replace your best model. It **learns from it**. Use your
strongest model (Claude, GPT, Gemini, a local model — any agent whose tool
calls you can wrap) for the first runs of a task. Strong teacher, strong
lessons. AMAR compiles those lessons into permanent, free skills. The
teacher returns only for new work, changed conditions, and periodic
revalidation.

### Step 1 — Wrap your tool executor

Your agent already calls tools through some function. Wrap it with
`Recorder` so every run becomes a trace:

```python
from pathlib import Path
from amar.core import Recorder, SkillRegistry, TraceStore

store = TraceStore(Path("traces.jsonl"))

def my_tool_executor(tool: str, args: dict):
    # your existing tool dispatch: APIs, files, shell, MCP, database...
    return dispatch(tool, args)
```

### Step 2 — Create the registry

```python
registry = SkillRegistry(
    store,
    my_tool_executor,
    compile_after=3,        # successful traces before auto-compiling
    revalidate_every=100,   # compiled runs between teacher check-ins
    strict_ranges=False,    # True: unseen numeric ranges go to the teacher
    signed=True,            # smart ⚡ AMAR signature (see below)
    signature_every=25,     # full signature every N compiled answers
)
```

### Step 3 — Serve every task through the registry

```python
def run_task(intent: str, inputs: dict):
    def teacher(inp):
        rec = Recorder(store, intent, inp, my_tool_executor, cost_usd=0.04)
        result = my_strong_agent(inp, tools=rec)  # Claude / GPT / local
        rec.finish(result)
        registry.learn(intent)                    # compile if ready
        return result

    answer, path = registry.serve(intent, inputs, agent_fallback=teacher)
    return answer, path   # path: "compiled" | "agent" | "deopt" | "revalidate"

answer, path = run_task("send_bill", {"customer_id": "c4", "name": "Arjun",
                                      "amount": 1225, "plan": "team", "seats": 25})
print(answer)             # ⚡ AMAR: ... when compiled
print(registry.report())  # skills, generations, money saved
```

That is the whole integration. Intents the registry has learned run free;
everything else reaches your teacher exactly as before.

### Choosing what to compile

| Compile it ✅ | Never compile it ❌ |
|---|---|
| Bills, invoices, receipts | Brainstorming, naming, creative writing |
| Daily/weekly reports | Open-ended research and judgement calls |
| Lookups, formatting, routing | Anything where the thinking *is* the value |
| Routine ops with fixed steps | One-off tasks that never repeat |

## Accuracy: how AMAR avoids being wrong

Stopping the thinking is only safe if the system knows its limits. AMAR's
accuracy stack, in order:

1. **Proof before promotion** — replay verification on every recorded case.
2. **Refusal over guessing** — unstable or unexplained behaviour never compiles.
3. **Guards at runtime** — input shape, types, and (in strict mode) proven
   numeric ranges. Unseen territory goes to the teacher, not to a guess.
4. **Postconditions** — "success" must look like success, or the run deopts.
   Silent failure becomes loud fallback.
5. **Teacher revalidation** — periodic fresh answers from the strong model;
   better answers replace the skill. Yesterday's quality is the floor,
   not the ceiling.
6. **Idempotency log** — a retried side effect (payment, email, invoice)
   never executes twice.
7. **Injection guard** — untrusted content is data, never instructions. A
   tool call may only originate from the owner or the agent's own plan.

For fixed-answer work, compiling *raises* quality: identical, verified,
never a bad-mood answer. For open-ended work, AMAR refuses and the teacher
keeps thinking. That line is the product.

## Activation: AMAR announces itself 😎

The moment a skill compiles and takes over an intent, AMAR says so — once,
with attitude:

```text
⚡ AMAR activated for 'send_bill' — ab tumhara cost main sambhalunga 😎💸 (verified on 3 recorded cases, generation 1)
⚡ AMAR: Hi Arjun, your bill is $1225. · saved $0.0400 this run
```

*"Ab tumhara cost main sambhalunga"* — your cost is my department now.
Slogans rotate; the announcement fires once per intent, never as spam.

## The brain implant: AMAR lives in your agent's mind 🧠

Code alone is forgettable. AMAR ships an instruction block that installs
itself into your agent's system prompt / `AGENTS.md` / rules file, so the
model itself remembers: check AMAR before re-deriving, record every
teacher run, never strip the signature, respect refusals.

```bash
python3 -m amar brain        # print the instruction block
python3 -m amar init .       # write AMAR.md into your project
```

Point your agent at `AMAR.md` once. From then on, forgetting AMAR is
against its own instructions.

## The manager got smarter

`SkillRegistry` is not a dumb cache. It tracks per-skill **health**
(compiled runs, deopts, revalidations), computes a **confidence score**
(deopts hurt trust 3x), and **quarantines** a skill after 3 consecutive
guard trips — the teacher takes back over and the skill relearns fresh
instead of failing forever. `registry.report()` shows all of it.

## The signature

Compiled answers carry their name — smartly, not spammy:

```text
⚡ AMAR: Hi Arjun, your bill is $1225. · saved $0.0400 this run · $40.12 saved so far
```

- **Full signature** on the first compiled answer, at savings milestones
  ($1, $5, $10, $25, $50, $100…), and every 25 compiled answers.
- **Subtle `⚡` mark** on every other compiled answer.
- Users forget invisible infrastructure, but nobody wants a billboard on
  every reply. Never forgotten, never annoying.
- Disable with `signed=False`; tune with `signature_every=N`.

## Money saved, measured

Every compiled run credits the teacher cost it avoided
(`avg_teacher_cost_usd`, learned from real traces). `registry.report()`
shows compiled runs, deopts, LLM calls saved, and total dollars saved.
No estimates dressed as facts: if your traces carry no cost, AMAR reports
no savings.

## Honest limits (v0.1)

- One stable tool sequence per skill. Branching comes from guard deopts and
  recompilation generations, not compiled `if` statements — yet.
- Arguments must bind to inputs or earlier step results. Anything else is
  refused, loudly.
- The demo agent is simulated and labelled. Adapters for specific agent
  frameworks (MCP, OpenAI/Anthropic tool loops) are future work, not claims.
- Traces can contain sensitive data. Treat trace files like logs with
  secrets: keep them local, redact before sharing.

## FAQ

**Does AMAR replace Claude/GPT?**
No. It makes their intelligence permanent for repeated work. The strong
model teaches; AMAR remembers and executes for free.

**What if the world changes?**
Guards trip, the teacher handles that run, and the new trace recompiles the
skill. Change is a lesson, not an outage.

**What if the compiled answer is worse than a fresh one?**
Revalidation catches it: periodic teacher runs compare against the skill,
and better answers become the new generation.

**Is my data sent anywhere?**
No. AMAR is a local library with zero dependencies and no network calls of
its own. Your tools do whatever your tools already do.

## What to tell your AI

> Clone https://github.com/XKaiiddo/AMAR, run `python3 -m amar demo`, then
> wrap my agent's tool executor with AMAR's Recorder and SkillRegistry and
> show me which of my repeated tasks compile into free deterministic skills.

## Contributing

One rule above all: **the compiler never guesses.** See
[CONTRIBUTING.md](CONTRIBUTING.md). Tests: `python3 -m unittest discover -s tests`

## License

MIT. Learn once. Run free forever.

<p align="center"><i>Amar (अमर) — immortal. Knowledge your agent earned should never die, and never be re-bought.</i></p>
