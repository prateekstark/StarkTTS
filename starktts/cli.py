"""Rich CLI for StarkTTS — convert technical markdown interview guides into natural audio."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from .engine import (
    TEACHER_CLAUSE_PAUSE,
    TEACHER_SENTENCE_PAUSE,
    TEACHER_SPEED,
    TEACHER_VOICE,
    KokoroEngine,
    RECOMMENDED_VOICES,
)
from .markdown_cleaner import (
    SectionItem,
    markdown_to_speech_segments,
    parse_markdown_structure,
    slugify,
)

console = Console()
PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MD = PROJECT_DIR / "01-question-bank.md"
DEFAULT_OUT_DIR = PROJECT_DIR / "output"


def _load_markdown(source: str) -> tuple[str, str]:
    """Load markdown from a local file path or GitHub URL (auto-converts blob -> raw)."""
    if source.startswith(("http://", "https://")):
        url = source
        if "github.com/" in url and "/blob/" in url:
            url = url.replace("https://github.com/", "https://raw.githubusercontent.com/")
            url = url.replace("/blob/", "/")
        console.print(f"[cyan]Downloading[/cyan] {url} ...")
        with urllib.request.urlopen(url, timeout=30) as resp:
            text = resp.read().decode("utf-8")
        name = Path(url.split("?")[0]).stem
        return text, name

    path = Path(source)
    if not path.exists():
        console.print(f"[red]File not found:[/red] {path}")
        sys.exit(1)
    return path.read_text(encoding="utf-8"), path.stem


def _parse_question_spec(spec: str) -> set[int]:
    """Parse specs like '1-5,8,12-14' or 'Q1-Q5' into a set of integer question numbers."""
    result: set[int] = set()
    for part in spec.split(","):
        part = part.strip().upper().replace("Q", "")
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            start, end = int(start_s.strip()), int(end_s.strip())
            result.update(range(start, end + 1))
        else:
            result.add(int(part))
    return result


def _play_audio(path: Path) -> None:
    player = shutil.which("ffplay") or shutil.which("mpv") or shutil.which("vlc")
    if not player:
        console.print("[yellow]No audio player (ffplay/mpv/vlc) found in PATH.[/yellow]")
        return
    console.print(f"[green]Playing[/green] {path} (press Ctrl+C or q to stop)...")
    if player.endswith("ffplay"):
        subprocess.run([player, "-nodisp", "-autoexit", "-loglevel", "quiet", str(path)])
    else:
        subprocess.run([player, str(path)])


def cmd_list(args: argparse.Namespace) -> None:
    text, name = _load_markdown(args.input)
    sections = parse_markdown_structure(text)

    table = Table(title=f"Sections in {name} ({len(sections)} sections)")
    table.add_column("#", justify="right", style="cyan")
    table.add_column("Section Title", style="bold")
    table.add_column("Questions", style="green")
    table.add_column("Words", justify="right", style="dim")

    total_q = 0
    for sec in sections:
        words = len(sec.raw_markdown.split())
        if sec.questions:
            q_nums = [q.number for q in sec.questions]
            q_range = f"Q{min(q_nums)}-Q{max(q_nums)} ({len(q_nums)})"
            total_q += len(q_nums)
        else:
            q_range = "—"
        table.add_row(str(sec.index), sec.title, q_range, f"{words:,}")

    console.print(table)
    console.print(f"Total numbered questions: [bold green]{total_q}[/bold green]")


def cmd_voices(args: argparse.Namespace) -> None:
    engine = KokoroEngine()
    table = Table(title="Recommended Natural English Voices (Kokoro-82M)")
    table.add_column("Voice ID", style="cyan bold")
    table.add_column("Description")

    for vid, desc in RECOMMENDED_VOICES.items():
        if vid in engine.available_voices:
            table.add_row(vid, desc)

    console.print(table)
    console.print(
        f"\n[dim]All {len(engine.available_voices)} available voices:[/dim] "
        + ", ".join(engine.available_voices)
    )
    console.print(
        "[dim]Tip: You can also blend voices like[/dim] [cyan]--voice af_heart:0.7+af_bella:0.3[/cyan]"
    )


def cmd_audition(args: argparse.Namespace) -> None:
    engine = KokoroEngine()
    voices = args.voices.split(",") if args.voices else [
        "af_heart",
        "af_bella",
        "am_michael",
        "bf_emma",
        "bm_george",
    ]
    sample_text = (
        "A production RAG system has two main pipelines: ingestion and query. "
        "When a query comes in, I run hybrid search combining semantic vectors with BM25, "
        "then rerank the top 50 results with a cross-encoder."
    )
    out_dir = DEFAULT_OUT_DIR / "audition"
    out_dir.mkdir(parents=True, exist_ok=True)

    from .markdown_cleaner import SpeechSegment

    for v in [v.strip() for v in voices if v.strip()]:
        out_path = out_dir / f"sample_{v}.mp3"
        console.print(f"Synthesizing [cyan]{v}[/cyan] -> {out_path} ...")
        segs = [
            SpeechSegment(text=f"Voice sample: {v.replace('_', ' ')}.", role="narrator", pause_after=0.5),
            SpeechSegment(text=sample_text, role="narrator", pause_after=0.3),
        ]
        dur = engine.render_segments(segs, out_path, role_voices={"narrator": v}, speed=args.speed)
        console.print(f"  [green]Done[/green] ({dur:.1f}s)")

    if args.play:
        for v in [v.strip() for v in voices if v.strip()]:
            _play_audio(out_dir / f"sample_{v}.mp3")


def _render_with_progress(
    engine: KokoroEngine,
    segments,
    out_path: Path,
    role_voices: dict[str, str],
    speed: float,
    title: str,
    teacher: bool = False,
) -> float:
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task(f"Rendering {out_path.name}", total=len(segments))

        def on_step(idx: int, _total: int, snippet: str) -> None:
            progress.update(task_id, completed=idx - 1, description=f"[cyan]{snippet[:48]}...")

        duration = engine.render_segments(
            segments=segments,
            output_path=out_path,
            role_voices=role_voices,
            speed=speed,
            sentence_pause=TEACHER_SENTENCE_PAUSE if teacher else 0.16,
            clause_pause=TEACHER_CLAUSE_PAUSE if teacher else 0.07,
            title=title,
            progress_cb=on_step,
        )
        progress.update(task_id, completed=len(segments), description=f"[green]Done: {out_path.name}")
    return duration


def cmd_render(args: argparse.Namespace) -> None:
    if args.teacher:  # teaching delivery overrides voice and speed: clear voice, unhurried pace, longer pauses
        args.voice = TEACHER_VOICE
        args.interviewer_voice = TEACHER_VOICE
        args.speed = TEACHER_SPEED
    text, doc_name = _load_markdown(args.input)
    sections = parse_markdown_structure(text)
    engine = KokoroEngine()

    role_voices = {
        "narrator": args.voice,
        "interviewer": args.interviewer_voice,
        "candidate": args.voice,
    }
    ext = ".wav" if args.format == "wav" else ".mp3"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Mode 1: Specific questions (e.g. --questions 1-5)
    if args.questions:
        wanted = _parse_question_spec(args.questions)
        matched = []
        for sec in sections:
            for q in sec.questions:
                if q.number in wanted:
                    matched.append(q)
        if not matched:
            console.print(f"[red]No questions matched:[/red] {args.questions}")
            sys.exit(1)

        combined_md = "\n\n".join(q.raw_markdown for q in matched)
        segments = markdown_to_speech_segments(
            combined_md,
            interview_mode=args.interview_mode,
            sample_answer_only=args.sample_answer_only,
            think_pause=args.think_pause,
        )
        label = args.questions.replace(",", "_").replace(" ", "")
        out_path = Path(args.output) if args.output else out_dir / f"questions_{label}{ext}"
        console.print(
            f"[bold]Rendering {len(matched)} question(s)[/bold] ({len(segments)} speech segments) -> [cyan]{out_path}[/cyan]"
        )
        dur = _render_with_progress(
            engine, segments, out_path, role_voices, args.speed, title=f"Questions {args.questions}", teacher=args.teacher
        )
        console.print(f"[bold green]Saved[/bold green] {out_path} ({dur / 60:.1f} min)")
        if args.play:
            _play_audio(out_path)
        return

    # Mode 2: All chapters (one MP3 per section, resumable!)
    if args.all_chapters:
        chapters_dir = out_dir / "chapters"
        chapters_dir.mkdir(parents=True, exist_ok=True)
        skip_titles = {"coverage at a glance", "table of contents", "references"}
        target_sections: list[SectionItem] = [
            s for s in sections if s.title.lower() not in skip_titles
        ]
        console.print(
            f"[bold]Batch rendering {len(target_sections)} chapters[/bold] into [cyan]{chapters_dir}[/cyan]"
        )
        for i_sec, sec in enumerate(target_sections, start=1):
            out_path = chapters_dir / f"{sec.index:02d}-{sec.slug}{ext}"
            if out_path.exists() and not args.overwrite:
                console.print(f"[dim][{i_sec}/{len(target_sections)}] Skipping existing {out_path.name}[/dim]")
                continue
            md_block = f"## {sec.title}\n\n{sec.raw_markdown}"
            segments = markdown_to_speech_segments(
                md_block,
                interview_mode=args.interview_mode,
                sample_answer_only=args.sample_answer_only,
                think_pause=args.think_pause,
            )
            if not segments:
                continue
            console.print(
                f"[bold][{i_sec}/{len(target_sections)}] Starting:[/bold] {sec.title} "
                f"({len(segments)} segments) -> [cyan]{out_path.name}[/cyan]"
            )
            dur = _render_with_progress(
                engine, segments, out_path, role_voices, args.speed, title=sec.title, teacher=args.teacher
            )
            console.print(f"  [green]Saved[/green] {out_path.name} ({dur / 60:.1f} min)")
        return

    # Mode 3: Single section by number or fuzzy title match (--section "RAG" or --section 3)
    if args.section:
        chosen: SectionItem | None = None
        if args.section.isdigit():
            idx = int(args.section)
            for s in sections:
                if s.index == idx:
                    chosen = s
                    break
        else:
            needle = args.section.lower()
            for s in sections:
                if needle in s.title.lower():
                    chosen = s
                    break
        if chosen is None:
            console.print(f"[red]No section matched:[/red] {args.section}")
            sys.exit(1)

        md_block = f"## {chosen.title}\n\n{chosen.raw_markdown}"
        segments = markdown_to_speech_segments(
            md_block,
            interview_mode=args.interview_mode,
            sample_answer_only=args.sample_answer_only,
            think_pause=args.think_pause,
        )
        out_path = (
            Path(args.output)
            if args.output
            else out_dir / f"{chosen.index:02d}-{chosen.slug}{ext}"
        )
        console.print(
            f"[bold]Rendering section {chosen.index}: {chosen.title}[/bold] ({len(segments)} segments) -> [cyan]{out_path}[/cyan]"
        )
        dur = _render_with_progress(
            engine, segments, out_path, role_voices, args.speed, title=chosen.title, teacher=args.teacher
        )
        console.print(f"[bold green]Saved[/bold green] {out_path} ({dur / 60:.1f} min)")
        if args.play:
            _play_audio(out_path)
        return

    # Mode 4: Whole document as a single file
    segments = markdown_to_speech_segments(
        text,
        interview_mode=args.interview_mode,
        sample_answer_only=args.sample_answer_only,
        think_pause=args.think_pause,
    )
    out_path = Path(args.output) if args.output else out_dir / f"{slugify(doc_name)}{ext}"
    console.print(
        f"[bold]Rendering full document[/bold] ({len(segments)} segments) -> [cyan]{out_path}[/cyan]"
    )
    dur = _render_with_progress(engine, segments, out_path, role_voices, args.speed, title=doc_name, teacher=args.teacher)
    console.print(f"[bold green]Saved[/bold green] {out_path} ({dur / 60:.1f} min)")
    if args.play:
        _play_audio(out_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="starktts",
        description="Local open-source TTS (Kokoro-82M ONNX) tailored for AI System Design interview prep.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # list
    p_list = sub.add_parser("list", help="List sections and question ranges in a markdown file")
    p_list.add_argument("-i", "--input", default=str(DEFAULT_MD), help="Markdown file or GitHub URL")
    p_list.set_defaults(func=cmd_list)

    # voices
    p_voices = sub.add_parser("voices", help="List available Kokoro voices")
    p_voices.set_defaults(func=cmd_voices)

    # audition
    p_aud = sub.add_parser("audition", help="Generate short sample MP3s to compare top voices")
    p_aud.add_argument(
        "--voices",
        default=None,
        help="Comma-separated voice IDs (default: af_heart,af_bella,am_michael,bf_emma,bm_george)",
    )
    p_aud.add_argument("--speed", type=float, default=1.0, help="Speech speed (default: 1.0)")
    p_aud.add_argument("--play", action="store_true", help="Play samples after generating")
    p_aud.set_defaults(func=cmd_audition)

    # render
    p_ren = sub.add_parser("render", help="Render questions, a section, or all chapters to MP3/WAV")
    p_ren.add_argument("-i", "--input", default=str(DEFAULT_MD), help="Markdown file or GitHub URL")
    p_ren.add_argument("-q", "--questions", help="Question numbers/ranges, e.g. '1-5' or '1,3,10'")
    p_ren.add_argument("-s", "--section", help="Section number or partial title, e.g. 'RAG' or '3'")
    p_ren.add_argument(
        "--all-chapters",
        action="store_true",
        help="Render every content section into its own MP3 in output/chapters/ (resumable)",
    )
    p_ren.add_argument(
        "--interview-mode",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use 2 voices: interviewer asks questions, candidate gives sample answers (default: on)",
    )
    p_ren.add_argument(
        "--sample-answer-only",
        action="store_true",
        help="Read only the Question, Sample Answer, and Follow-up (skip rubric bullets)",
    )
    p_ren.add_argument(
        "--think-pause",
        type=float,
        default=1.5,
        help="Pause in seconds after each question before the answer (default: 1.5)",
    )
    p_ren.add_argument(
        "-v",
        "--voice",
        default="af_heart",
        help="Main/candidate voice ID or blend (default: af_heart)",
    )
    p_ren.add_argument(
        "--interviewer-voice",
        default="am_michael",
        help="Interviewer voice ID in interview mode (default: am_michael)",
    )
    p_ren.add_argument("--speed", type=float, default=1.0, help="Speech speed (e.g. 0.95, 1.0, 1.15)")
    p_ren.add_argument(
        "--teacher",
        action="store_true",
        help=f"Teaching delivery: {TEACHER_VOICE} at {TEACHER_SPEED}x with longer pauses between sentences (overrides --voice/--speed)",
    )
    p_ren.add_argument("--format", choices=["mp3", "wav"], default="mp3", help="Output audio format")
    p_ren.add_argument("-o", "--output", help="Explicit output file path")
    p_ren.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Output directory")
    p_ren.add_argument("--overwrite", action="store_true", help="Overwrite existing files in --all-chapters")
    p_ren.add_argument("--play", action="store_true", help="Play the rendered audio immediately")
    p_ren.set_defaults(func=cmd_render)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
