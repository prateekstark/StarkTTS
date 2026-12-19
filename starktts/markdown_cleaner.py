"""Markdown parser and speech-text normalizer tuned for technical interview guides."""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class SpeechSegment:
    """A single unit of text to synthesize with a given speaker role and trailing pause."""

    text: str
    role: str = "narrator"  # "interviewer" | "candidate" | "narrator"
    pause_after: float = 0.45  # seconds of silence after this segment


@dataclass
class QuestionItem:
    """A numbered interview question (e.g. Q1: ...) extracted from a markdown section."""

    number: int
    title: str
    section_title: str
    raw_markdown: str


@dataclass
class SectionItem:
    """A top-level (##) markdown section."""

    index: int
    title: str
    slug: str
    raw_markdown: str
    questions: list[QuestionItem] = field(default_factory=list)


def slugify(text: str) -> str:
    s = text.lower().strip()
    s = re.sub(r"[^a-z0-9]+", "-", s)
    return s.strip("-") or "section"


def parse_markdown_structure(markdown_text: str) -> list[SectionItem]:
    """Split a markdown document into ## sections and ### Q<n>: questions."""
    lines = markdown_text.splitlines()
    sections: list[SectionItem] = []

    current_sec_title: str | None = None
    current_sec_lines: list[str] = []

    def flush_section() -> None:
        if current_sec_title is None:
            return
        raw = "\n".join(current_sec_lines).strip()
        sec_idx = len(sections) + 1
        sec = SectionItem(
            index=sec_idx,
            title=current_sec_title,
            slug=slugify(current_sec_title),
            raw_markdown=raw,
            questions=_extract_questions(raw, current_sec_title),
        )
        sections.append(sec)

    in_code_fence = False
    for line in lines:
        if line.strip().startswith("```"):
            in_code_fence = not in_code_fence
        if not in_code_fence and line.startswith("## "):
            flush_section()
            current_sec_title = line[3:].strip()
            current_sec_lines = []
        elif current_sec_title is not None:
            current_sec_lines.append(line)

    flush_section()
    return sections


def _extract_questions(section_md: str, section_title: str) -> list[QuestionItem]:
    """Extract ### Q<n>: ... blocks within a section."""
    lines = section_md.splitlines()
    questions: list[QuestionItem] = []

    q_num: int | None = None
    q_title: str = ""
    q_lines: list[str] = []

    q_header_re = re.compile(r"^###\s+Q(\d+)\s*:\s*(.+)$")
    in_code_fence = False

    def flush_q() -> None:
        if q_num is None:
            return
        questions.append(
            QuestionItem(
                number=q_num,
                title=q_title,
                section_title=section_title,
                raw_markdown="\n".join(q_lines).strip(),
            )
        )

    for line in lines:
        if line.strip().startswith("```"):
            in_code_fence = not in_code_fence
        m = q_header_re.match(line) if not in_code_fence else None
        if m:
            flush_q()
            q_num = int(m.group(1))
            q_title = m.group(2).strip()
            q_lines = [line]
        elif q_num is not None:
            # Stop if another ### heading that isn't a question appears
            if not in_code_fence and line.startswith("### "):
                flush_q()
                q_num = None
                q_lines = []
            else:
                q_lines.append(line)

    flush_q()
    return questions


def _table_to_speech(table_lines: list[str]) -> list[str]:
    """Convert a markdown pipe table into natural spoken sentences."""
    rows: list[list[str]] = []
    for raw in table_lines:
        stripped = raw.strip().strip("|")
        cells = [c.strip() for c in stripped.split("|")]
        # Skip separator rows like |---|---|
        if all(re.fullmatch(r"[:\-\s]+", c) for c in cells if c):
            continue
        if any(cells):
            rows.append(cells)

    if len(rows) < 2:
        return []

    headers = [normalize_for_speech(h) for h in rows[0]]
    spoken: list[str] = []
    for row in rows[1:]:
        parts: list[str] = []
        for idx, cell in enumerate(row):
            val = normalize_for_speech(cell)
            if not val:
                continue
            if idx == 0:
                parts.append(val)
            elif idx < len(headers) and headers[idx]:
                parts.append(f"{headers[idx]}: {val}")
            else:
                parts.append(val)
        if parts:
            sentence = ". ".join(parts)
            if not sentence.endswith((".", "!", "?")):
                sentence += "."
            spoken.append(sentence)
    return spoken


def normalize_for_speech(text: str) -> str:
    """Clean markdown formatting and expand technical shorthand for natural TTS."""
    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Convert markdown links [label](url) -> label
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)

    # Remove bare URLs
    text = re.sub(r"https?://\S+", "", text)

    # Remove markdown emphasis & inline code ticks
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"__([^_]+)__", r"\1", text)
    text = re.sub(r"(?<!\w)\*([^*]+)\*(?!\w)", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)

    # Remove blockquote markers and leading list markers
    text = re.sub(r"^\s*>\s*", "", text)
    text = re.sub(r"^\s*[-*+]\s+", "", text)

    # Expand question references: Q1-Q10 -> Questions 1 through 10, Q1 -> Question 1
    text = re.sub(r"\bQ(\d+)\s*[-–—]\s*Q(\d+)\b", r"Questions \1 through \2", text)
    text = re.sub(r"\bQ(\d+)\b", r"Question \1", text)

    # Expand pricing pairs like $2/$10 -> 2 dollars input, 10 dollars output (or 2 dollars and 10 dollars)
    text = re.sub(r"\$(\d+(?:\.\d+)?)\s*/\s*\$(\d+(?:\.\d+)?)", r"\1 dollars and \2 dollars", text)

    # Expand numeric ranges with units: 200-500ms -> 200 to 500 milliseconds
    text = re.sub(r"(\d+(?:\.\d+)?)\s*[-–]\s*(\d+(?:\.\d+)?)\s*ms\b", r"\1 to \2 milliseconds", text)
    text = re.sub(r"(\d+(?:\.\d+)?)\s*ms\b", r"\1 milliseconds", text)
    text = re.sub(r"(\d+(?:\.\d+)?)\s*[-–]\s*(\d+(?:\.\d+)?)\s*%", r"\1 to \2 percent", text)

    # Expand 1K-100K, 1M, 10B shorthand
    text = re.sub(r"\b(\d+(?:\.\d+)?)K\s*[-–]\s*(\d+(?:\.\d+)?)K\b", r"\1 thousand to \2 thousand", text)
    text = re.sub(r"\b(\d+(?:\.\d+)?)K\b", r"\1 thousand", text)
    text = re.sub(r"\b(\d+(?:\.\d+)?)M\b", r"\1 million", text)
    text = re.sub(r"\b(\d+(?:\.\d+)?)B\b", r"\1 billion", text)

    # Expand arrows & comparison operators
    text = text.replace("-->", " to ")
    text = text.replace("->", " to ")
    text = text.replace("=>", " leads to ")
    text = text.replace(">=", " greater than or equal to ")
    text = text.replace("<=", " less than or equal to ")
    text = text.replace("!=", " not equal to ")
    text = text.replace(" vs. ", " versus ")
    text = text.replace(" vs ", " versus ")
    text = text.replace("e.g.", "for example")
    text = text.replace("i.e.", "that is")
    text = text.replace("etc.", "and so on")

    # Clean slashes between words (cost/quality -> cost and quality)
    text = re.sub(r"([A-Za-z]{2,})/([A-Za-z]{2,})", r"\1 or \2", text)

    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def markdown_to_speech_segments(
    markdown_text: str,
    interview_mode: bool = True,
    sample_answer_only: bool = False,
    think_pause: float = 1.5,
) -> list[SpeechSegment]:
    """Convert markdown content into ordered SpeechSegments for TTS synthesis.

    In interview_mode:
    - Question headings and 'Follow-up to expect' are spoken by the 'interviewer' role.
    - 'Sample Answer' is spoken by the 'candidate' role.
    - Rubrics / frameworks / key insights are spoken by the 'narrator' role (or skipped if sample_answer_only=True).
    """
    lines = markdown_text.splitlines()
    segments: list[SpeechSegment] = []

    i = 0
    current_role = "narrator"
    in_sample_answer = False
    in_rubric = False

    def role_for(desired: str) -> str:
        return desired if interview_mode else "narrator"

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Skip horizontal rules & blank lines
        if not stripped or re.fullmatch(r"[-*_]{3,}", stripped):
            i += 1
            continue

        # Handle fenced code blocks (mermaid, python, etc.)
        if stripped.startswith("```"):
            lang = stripped[3:].strip().lower()
            i += 1
            code_lines: list[str] = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1  # consume closing fence
            if lang == "mermaid":
                # Skip mermaid diagram code cleanly
                continue
            # Skip large code blocks with a brief spoken note
            if len(code_lines) > 3 and not sample_answer_only:
                label = f"{lang} " if lang else ""
                segments.append(
                    SpeechSegment(
                        text=f"See the {label}code example in the written guide.",
                        role=role_for("narrator"),
                        pause_after=0.5,
                    )
                )
            continue

        # Handle markdown tables
        if stripped.startswith("|") and "|" in stripped[1:]:
            table_lines: list[str] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                table_lines.append(lines[i])
                i += 1
            if not (sample_answer_only and not in_sample_answer):
                for row_text in _table_to_speech(table_lines):
                    segments.append(
                        SpeechSegment(
                            text=row_text,
                            role=role_for(current_role),
                            pause_after=0.45,
                        )
                    )
            continue

        # Handle headings
        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            heading_text = normalize_for_speech(stripped.lstrip("#").strip())
            i += 1
            if not heading_text:
                continue

            if level == 3 and heading_text.startswith("Question "):
                in_sample_answer = False
                in_rubric = False
                current_role = "interviewer"
                segments.append(
                    SpeechSegment(
                        text=heading_text,
                        role=role_for("interviewer"),
                        pause_after=max(0.8, think_pause),
                    )
                )
            else:
                in_sample_answer = False
                in_rubric = False
                current_role = "narrator"
                segments.append(
                    SpeechSegment(
                        text=heading_text,
                        role=role_for("narrator"),
                        pause_after=0.9,
                    )
                )
            continue

        # Detect sub-section markers inside questions
        lower = stripped.lower()
        if lower.startswith("**sample answer"):
            in_sample_answer = True
            in_rubric = False
            current_role = "candidate"
            remainder = re.sub(r"^\*\*sample answer:?\*\*\s*", "", stripped, flags=re.IGNORECASE)
            if not sample_answer_only:
                segments.append(
                    SpeechSegment(
                        text="Sample answer.",
                        role=role_for("narrator"),
                        pause_after=0.4,
                    )
                )
            if remainder:
                cleaned = normalize_for_speech(remainder)
                if cleaned:
                    segments.append(
                        SpeechSegment(text=cleaned, role=role_for("candidate"), pause_after=0.45)
                    )
            i += 1
            continue

        if lower.startswith("**follow-up") or lower.startswith("**follow up"):
            in_sample_answer = False
            in_rubric = False
            current_role = "interviewer"
            cleaned = normalize_for_speech(stripped)
            if cleaned:
                segments.append(
                    SpeechSegment(text=cleaned, role=role_for("interviewer"), pause_after=0.7)
                )
            i += 1
            continue

        if any(
            lower.startswith(prefix)
            for prefix in (
                "**what interviewers look for",
                "**strong answer",
                "**key insight",
                "**red flags",
                "**common mistakes",
                "**signals",
            )
        ):
            in_sample_answer = False
            in_rubric = True
            current_role = "narrator"
            if not sample_answer_only:
                cleaned = normalize_for_speech(stripped)
                if cleaned:
                    segments.append(
                        SpeechSegment(text=cleaned, role=role_for("narrator"), pause_after=0.45)
                    )
            i += 1
            continue

        # Regular paragraph or list item
        if sample_answer_only and in_rubric and not in_sample_answer:
            i += 1
            continue

        cleaned = normalize_for_speech(stripped)
        if cleaned:
            # Strip wrapping quotes from sample answer paragraphs so it sounds natural
            cleaned = cleaned.strip('"').strip()
            if cleaned:
                segments.append(
                    SpeechSegment(
                        text=cleaned,
                        role=role_for(current_role),
                        pause_after=0.45,
                    )
                )
        i += 1

    return segments


def chunk_text(text: str, max_chars: int = 380) -> list[str]:
    """Split text into sentence-aligned chunks well under Kokoro's 510-phoneme limit."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    # Split on sentence endings
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: list[str] = []
    current = ""

    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if len(sent) > max_chars:
            # Further split long sentences on commas/semicolons/colons
            clauses = re.split(r"(?<=[,;:])\s+", sent)
            for clause in clauses:
                if len(current) + len(clause) + 1 <= max_chars:
                    current = f"{current} {clause}".strip()
                else:
                    if current:
                        chunks.append(current)
                    current = clause
        elif len(current) + len(sent) + 1 <= max_chars:
            current = f"{current} {sent}".strip()
        else:
            if current:
                chunks.append(current)
            current = sent

    if current:
        chunks.append(current)

    return chunks
