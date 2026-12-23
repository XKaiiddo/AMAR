"""AMAR — the agent compiler. Learn once. Run free forever."""

from .core import (ACTIVATION_SLOGANS, BRAIN_PROMPT, CompileRefused,
                   CompiledSkill, GuardTripped, InjectionGuard, Recorder,
                   SignaturePolicy, SkillRegistry, SkillRuntime, Trace,
                   TraceStore, activation_message, brain_prompt,
                   compile_traces, sign)

__version__ = "0.2.0"

__all__ = [
    "ACTIVATION_SLOGANS", "BRAIN_PROMPT", "CompileRefused", "CompiledSkill",
    "GuardTripped", "InjectionGuard", "Recorder", "SignaturePolicy",
    "SkillRegistry", "SkillRuntime", "Trace", "TraceStore",
    "activation_message", "brain_prompt", "compile_traces", "sign",
]
