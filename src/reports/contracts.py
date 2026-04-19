from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class ResearchReportEnvelope:
    title: str
    domain: str
    prompt: str
    primary_family: str
    recommended_outputs: list[str]
    executive_summary: str
    sections: dict[str, str]
    warnings: list[str] = field(default_factory=list)
    next_steps: list[str] = field(default_factory=list)
