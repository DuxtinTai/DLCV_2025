from __future__ import annotations

SYSTEM_PROMPT = (
    "You are a strict evaluation agent.\n"
    "Follow the user's constraints exactly.\n"
    "Output plain text only. No JSON, no Markdown, no code fences.\n"
    "Use English for any string values.\n"
    "Output EXACTLY the required lines for this stage, with no extra lines and no blank lines.\n"
    "USED_REGIONS must be a sorted ascending list like [0,2] or [].\n"
    "Two images are provided in order: RGB then DEPTH.\n"
    "Never output any <image> tags."
)


def _normalize_multiline(text: str, default: str = "(none)") -> str:
    cleaned = text.strip()
    return cleaned if cleaned else default


def _compact_one_line(text: str, default: str = "none") -> str:
    cleaned = " ".join(text.strip().split())
    return cleaned if cleaned else default


def _format_prompt(
    task_type: str,
    question: str,
    region_lines: str,
    hints: str,
    output_lines: list[str],
    extra_lines: list[str] | None = None,
    tail_lines: list[str] | None = None,
) -> str:
    q_line = _compact_one_line(question)
    regions_block = _normalize_multiline(region_lines)
    hints_line = _compact_one_line(hints)

    lines = [
        f"TASK_TYPE={task_type or 'unknown'}",
        f"Q={q_line}",
        "",
        "REGIONS:",
        regions_block,
        "",
        f"HINTS={hints_line}",
    ]
    if extra_lines:
        lines.extend(extra_lines)
    lines.extend(["", "OUTPUT:"])
    lines.extend(output_lines)
    if tail_lines:
        lines.append("")
        lines.extend(tail_lines)
    lines.extend(["", "IMAGES=RGB,DEPTH"])
    return "\n".join(lines)


def _common_output_rules() -> list[str]:
    return [
        "No extra lines. No blank lines.",
        "Do not add spaces around the =.",
        "Do not quote values.",
    ]


def _answer_format_lines() -> list[str]:
    return [
        "ANSWER_FORMAT:",
        "left_right: left|right",
        "count: integer",
        "mcq: integer index (0-based)",
        "distance: decimal with 2 digits",
    ]


def build_user_prompt(
    task_type: str,
    question: str,
    region_lines: str,
    strategy_mode: str,
    grounding_hints: str = "",
    use_cot: bool = False,
    required_used_regions: str | None = None,
) -> str:
    output_lines = [
        "Return exactly 2 lines:",
        "ANSWER=<value>",
        "USED_REGIONS=[i,j,...]",
    ]
    if task_type == "count":
        output_lines.append("USED_REGIONS must match the candidate list to count.")
    if task_type == "distance":
        output_lines.append("USED_REGIONS should contain exactly 2 indices when possible.")
    output_lines.extend(_common_output_rules())
    if use_cot:
        output_lines.extend(
            [
                "If COT=1 only, you may add exactly 1 extra line:",
                "NOTES=<short, <=120 chars>",
            ]
        )
    else:
        output_lines.append("NOTES line is forbidden.")
    if required_used_regions:
        output_lines.append(f"USED_REGIONS must be exactly {required_used_regions}.")

    extra_lines = [
        f"MODE={strategy_mode}",
        f"COT={1 if use_cot else 0}",
    ]
    tail_lines = _answer_format_lines()
    return _format_prompt(
        task_type=task_type,
        question=question,
        region_lines=region_lines,
        hints=grounding_hints,
        output_lines=output_lines,
        extra_lines=extra_lines,
        tail_lines=tail_lines,
    )


def build_routing_prompt(question: str, region_lines: str) -> str:
    output_lines = [
        "Return exactly 1 line:",
        "TASK_TYPE=<left_right|count|mcq|distance>",
    ]
    output_lines.extend(_common_output_rules())
    return _format_prompt(
        task_type="unknown",
        question=question,
        region_lines=region_lines,
        hints="none",
        output_lines=output_lines,
    )


def build_grounding_prompt(
    task_type: str,
    question: str,
    region_lines: str,
    grounding_hints: str = "",
) -> str:
    output_lines = [
        "Return exactly 1 line:",
        "USED_REGIONS=[i,j,...]",
    ]
    if task_type == "count":
        output_lines.append("Select all candidate regions to count.")
    if task_type == "distance":
        output_lines.append("Prefer exactly 2 indices when possible.")
    output_lines.extend(_common_output_rules())
    return _format_prompt(
        task_type=task_type,
        question=question,
        region_lines=region_lines,
        hints=grounding_hints,
        output_lines=output_lines,
    )


def build_debate_proposer_prompt(
    task_type: str,
    question: str,
    region_lines: str,
    grounding_hints: str,
) -> str:
    output_lines = [
        "Return exactly 2 lines:",
        "ANSWER=<value>",
        "USED_REGIONS=[i,j,...]",
    ]
    output_lines.extend(_common_output_rules())
    tail_lines = _answer_format_lines()
    return _format_prompt(
        task_type=task_type,
        question=question,
        region_lines=region_lines,
        hints=grounding_hints,
        output_lines=output_lines,
        tail_lines=tail_lines,
    )


def build_debate_critic_prompt(
    task_type: str,
    question: str,
    region_lines: str,
    proposer_output: str,
) -> str:
    output_lines = [
        "Return exactly 1 line:",
        "ISSUES=<none|short sentence>",
    ]
    output_lines.extend(_common_output_rules())
    hints = f"PROPOSER: {_compact_one_line(proposer_output, default='none')}"
    return _format_prompt(
        task_type=task_type,
        question=question,
        region_lines=region_lines,
        hints=hints,
        output_lines=output_lines,
    )


def build_debate_refiner_prompt(
    task_type: str,
    question: str,
    region_lines: str,
    proposer_output: str,
    critic_output: str,
) -> str:
    output_lines = [
        "Return exactly 1 line:",
        "USED_REGIONS=[i,j,...]",
    ]
    output_lines.extend(_common_output_rules())
    hints = (
        f"PROPOSER: {_compact_one_line(proposer_output, default='none')}; "
        f"CRITIC: {_compact_one_line(critic_output, default='none')}"
    )
    return _format_prompt(
        task_type=task_type,
        question=question,
        region_lines=region_lines,
        hints=hints,
        output_lines=output_lines,
    )


def build_verify_prompt(
    task_type: str,
    question: str,
    region_lines: str,
    grounding_hints: str,
    solve_output: str,
) -> str:
    output_lines = [
        "Only fix formatting/range issues; do not add new reasoning.",
        "Return exactly 2 lines:",
        "ANSWER=<value>",
        "USED_REGIONS=[i,j,...]",
    ]
    output_lines.extend(_common_output_rules())
    output_lines.append("NOTES line is forbidden.")
    tail_lines = _answer_format_lines()
    extra_lines = ["PRIOR:", _normalize_multiline(solve_output)]
    return _format_prompt(
        task_type=task_type,
        question=question,
        region_lines=region_lines,
        hints=grounding_hints,
        output_lines=output_lines,
        extra_lines=extra_lines,
        tail_lines=tail_lines,
    )


def build_verify_proposal_prompt(
    task_type: str,
    question: str,
    region_lines: str,
    proposal_answer: str,
    proposal_used_regions: str,
    proposal_evidence: str,
    use_cot: bool = False,
) -> str:
    output_lines = [
        "Return exactly 3 lines:",
        "ANSWER=<value>",
        "USED_REGIONS=[i,j,...]",
        "CHECK=accept|corrected",
    ]
    output_lines.extend(_common_output_rules())
    if use_cot:
        output_lines.extend(
            [
                "If COT=1 only, you may add exactly 1 extra line:",
                "NOTES=<short, <=120 chars>",
            ]
        )
    else:
        output_lines.append("NOTES line is forbidden.")
    tail_lines = _answer_format_lines()
    extra_lines = [
        "PROPOSAL:",
        f"PROPOSAL_ANSWER={proposal_answer}",
        f"PROPOSAL_USED_REGIONS={proposal_used_regions}",
        f"PROPOSAL_EVIDENCE={proposal_evidence}",
        f"COT={1 if use_cot else 0}",
    ]
    return _format_prompt(
        task_type=task_type,
        question=question,
        region_lines=region_lines,
        hints="none",
        output_lines=output_lines,
        extra_lines=extra_lines,
        tail_lines=tail_lines,
    )


def build_repair_prompt(
    task_type: str,
    question: str,
    region_lines: str,
    grounding_hints: str,
    failed_output: str,
) -> str:
    output_lines = [
        "Only fix formatting/range issues; do not add new reasoning.",
        "Return exactly 2 lines:",
        "ANSWER=<value>",
        "USED_REGIONS=[i,j,...]",
    ]
    output_lines.extend(_common_output_rules())
    output_lines.append("NOTES line is forbidden.")
    tail_lines = _answer_format_lines()
    extra_lines = ["FAILED:", _normalize_multiline(failed_output)]
    return _format_prompt(
        task_type=task_type,
        question=question,
        region_lines=region_lines,
        hints=grounding_hints,
        output_lines=output_lines,
        extra_lines=extra_lines,
        tail_lines=tail_lines,
    )
