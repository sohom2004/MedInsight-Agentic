"""
MedInsight — Terminal UI Entry Point
Run: python main.py
"""

import os
import sys
import time
from pathlib import Path

# ── Rich ───────────────────────────────────────────────────────────────────────
try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.text import Text
    from rich.table import Table
    from rich.rule import Rule
    from rich.prompt import Prompt
    from rich.markdown import Markdown
except ImportError:
    os.system(f"{sys.executable} -m pip install rich -q")
    from rich.console import Console
    from rich.panel import Panel
    from rich.text import Text
    from rich.table import Table
    from rich.rule import Rule
    from rich.prompt import Prompt
    from rich.markdown import Markdown

# ── Graph ──────────────────────────────────────────────────────────────────────
try:
    from graphs.graph import build_graph
    from settings import ReflectorDecision
    GRAPH_AVAILABLE = True
except ImportError as e:
    GRAPH_AVAILABLE = False
    IMPORT_ERROR = str(e)

# ── OCR cleanup (optional) ─────────────────────────────────────────────────────
try:
    from tools.ocr_tools import cleanup_temp_files
except ImportError:
    def cleanup_temp_files():
        pass

console = Console()

# ══════════════════════════════════════════════════════════════════════════════
#  THEME
# ══════════════════════════════════════════════════════════════════════════════

BRAND      = "bold cyan"
ACCENT     = "bold green"
MUTED      = "dim white"
WARN       = "bold yellow"
ERR        = "bold red"
STEP_COLOR = "bright_blue"
NODE_COLORS = {
    "planner":   "magenta",
    "executor":  "cyan",
    "reflector": "yellow",
}

# ══════════════════════════════════════════════════════════════════════════════
#  BANNER
# ══════════════════════════════════════════════════════════════════════════════

BANNER = r"""
  ███╗   ███╗███████╗██████╗ ██╗███╗   ██╗███████╗██╗ ██████╗ ██╗  ██╗████████╗
  ████╗ ████║██╔════╝██╔══██╗██║████╗  ██║██╔════╝██║██╔════╝ ██║  ██║╚══██╔══╝
  ██╔████╔██║█████╗  ██║  ██║██║██╔██╗ ██║███████╗██║██║  ███╗███████║   ██║   
  ██║╚██╔╝██║██╔══╝  ██║  ██║██║██║╚██╗██║╚════██║██║██║   ██║██╔══██║   ██║   
  ██║ ╚═╝ ██║███████╗██████╔╝██║██║ ╚████║███████║██║╚██████╔╝██║  ██║   ██║   
  ╚═╝     ╚═╝╚══════╝╚═════╝ ╚═╝╚═╝  ╚═══╝╚══════╝╚═╝ ╚═════╝ ╚═╝  ╚═╝   ╚═╝  
"""

def print_banner():
    console.print(Text(BANNER, style=BRAND))
    console.print(Panel(
        "[dim]Multi-Agent Medical Intelligence Framework[/dim]\n"
        "[dim]Plan → Execute → Reflect  ·  Powered by LangGraph + Gemini[/dim]",
        border_style="cyan",
        padding=(0, 4),
    ))
    console.print()


# ══════════════════════════════════════════════════════════════════════════════
#  HELP
# ══════════════════════════════════════════════════════════════════════════════

def print_help():
    cmd_table = Table(show_header=False, box=None, padding=(0, 3))
    cmd_table.add_column(style="bold cyan", no_wrap=True)
    cmd_table.add_column(style="dim")
    cmd_table.add_row("--file <path>",    "Process a medical file (PDF, image, audio)")
    cmd_table.add_row("--text <message>", "Send a text query or manually enter report data")
    cmd_table.add_row("--patient <id>",   "Switch patient context (default: pt-001)")
    cmd_table.add_row("--search",         "Search for specialist doctors from your report")
    cmd_table.add_row("/help",            "Show this help message")
    cmd_table.add_row("/history",         "Show queries sent this session")
    cmd_table.add_row("/clear",           "Clear the screen")
    cmd_table.add_row("/exit",            "Quit MedInsight")

    ex_table = Table(show_header=False, box=None, padding=(0, 3))
    ex_table.add_column(style="green", no_wrap=True)
    ex_table.add_column(style="dim")
    ex_table.add_row("--file blood-test.pdf",            "Ingest and analyse a PDF report")
    ex_table.add_row("--text Blood pressure: 145/90",    "Manually enter clinical data")
    ex_table.add_row("--patient pt-002 --file scan.jpg", "Switch patient then process image")
    ex_table.add_row("--search",                         "Find specialist doctors")
    ex_table.add_row("find me a cardiologist",           "Natural language doctor search")

    console.print(Panel(cmd_table, title="[bold]Commands[/bold]",  border_style="cyan",  padding=(0, 2)))
    console.print(Panel(ex_table,  title="[bold]Examples[/bold]",  border_style="green", padding=(0, 2)))


# ══════════════════════════════════════════════════════════════════════════════
#  COMMAND PARSING
# ══════════════════════════════════════════════════════════════════════════════

SEARCH_KEYWORDS = [
    'find doctor', 'find doctors', 'search doctor', 'search doctors',
    'find me a doctor', 'find me doctors', 'look for doctor', 'look for doctors',
    'recommend doctor', 'recommend doctors', 'need a doctor', 'need doctor',
    'show me doctors', 'get doctors', 'locate doctor', 'locate doctors',
]

def is_search_command(text: str) -> bool:
    text_lower = text.lower().strip()
    if '--search' in text_lower or text_lower == 'search':
        return True
    return any(kw in text_lower for kw in SEARCH_KEYWORDS)


def parse_command(command: str, current_patient: str) -> dict:
    command = command.strip()

    if command.lower() in ['--exit', 'exit', 'quit', '--quit', '/exit', '/quit']:
        return {"action": "exit"}
    if command.lower() in ['--help', 'help', '/help']:
        return {"action": "help"}
    if command.lower() == '/history':
        return {"action": "history"}
    if command.lower() == '/clear':
        return {"action": "clear"}
    if not command:
        return {"action": "empty"}

    result = {
        "action": "process",
        "file_path": None,
        "text_input": None,
        "patient_id": current_patient,
    }

    if '--patient' in command:
        parts = command.split('--patient', 1)
        command = parts[0].strip()
        patient_tokens = parts[1].strip().split()
        if patient_tokens:
            result["patient_id"] = patient_tokens[0]
            command = (command + ' ' + ' '.join(patient_tokens[1:])).strip()

    if is_search_command(command):
        result["action"] = "search"
        return result

    if '--file' in command:
        parts = command.split('--file', 1)
        tokens = parts[1].strip().split()
        result["file_path"] = tokens[0]
        command = (parts[0].strip() + ' ' + ' '.join(tokens[1:])).strip()

    if '--text' in command:
        parts = command.split('--text', 1)
        result["text_input"] = parts[1].strip()
    elif not result["file_path"] and command:
        result["text_input"] = command

    if not result["file_path"] and not result["text_input"]:
        return {"action": "invalid", "message": "Please provide --file or --text"}

    return result


# ══════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _get(state, key, default=None):
    """Works on Pydantic models, dicts, or partial update dicts."""
    if isinstance(state, dict):
        return state.get(key, default)
    return getattr(state, key, default)


def _merge(accumulated: dict, update: dict) -> dict:
    """
    Merge a node's partial update dict into the accumulated full state.
    This ensures final_state always has all fields, not just the last node's keys.
    """
    merged = dict(accumulated)
    merged.update(update)
    return merged


# ══════════════════════════════════════════════════════════════════════════════
#  NODE EVENT RENDERER
# ══════════════════════════════════════════════════════════════════════════════

def render_node_event(node: str, update: dict, accumulated: dict):
    """
    Render a node's panel.
    `update`      — the partial dict this node returned
    `accumulated` — the full merged state so far (used for context like plan)
    """
    color = NODE_COLORS.get(node, "white")
    label = f"[{color}]▶  {node.upper()}[/{color}]"

    if node == "planner":
        plan = update.get("plan", [])
        steps_text = "\n".join(
            f"  [dim]{i+1}.[/dim] "
            f"{s.get('step', s.step if hasattr(s, 'step') else '?')}  "
            f"[{STEP_COLOR}]→ "
            f"{s.get('agent', s.agent if hasattr(s, 'agent') else '?')}[/{STEP_COLOR}]"
            for i, s in enumerate(plan)
        )
        body = f"Generated [bold]{len(plan)}[/bold] step(s):\n{steps_text}" if plan else "No plan generated."
        console.print(Panel(body, title=label, border_style=color, padding=(0, 2)))

    elif node == "executor":
        # executor returns step_result and execution_history.
        # Use execution_history to get the step that just ran (last entry).
        history = update.get("execution_history", accumulated.get("execution_history", []))
        result  = update.get("step_result")

        if history:
            last = history[-1]
            agent = last.agent      if hasattr(last, "agent") else last.get("agent", "unknown")
            desc  = last.step       if hasattr(last, "step")  else last.get("step",  "—")
        else:
            agent = "unknown"
            desc  = "—"

        preview = ""
        if isinstance(result, dict):
            preview_items = {k: str(v)[:80] for k, v in list(result.items())[:4]}
            preview = f"\n[dim]Preview: {preview_items}[/dim]"
        elif result:
            preview = f"\n[dim]Result: {str(result)[:200]}[/dim]"

        console.print(Panel(
            f"Ran [bold]{agent}[/bold]\n[dim]{desc}[/dim]{preview}",
            title=label, border_style=color, padding=(0, 2),
        ))

    elif node == "reflector":
        decision = str(update.get("reflector_decision", "—"))
        retry    = update.get("retry_count", 0)
        dc = {"continue": "green", "re-execute": "yellow", "replan": "red"}.get(decision, "white")
        suffix = f"  ·  Retry #{retry}" if decision == "re-execute" else ""
        console.print(Panel(
            f"Decision: [{dc}]{decision}[/{dc}]{suffix}",
            title=label, border_style=color, padding=(0, 2),
        ))

    else:
        console.print(Panel("Node fired.", title=label, border_style=color))


# ══════════════════════════════════════════════════════════════════════════════
#  GRAPH RUNNER
# ══════════════════════════════════════════════════════════════════════════════

def run_graph(graph, query: str, patient_id: str, session_id: str) -> dict:
    initial_state = {
        "query":              query,
        "patient_id":         patient_id,
        "plan":               [],
        "current_step_index": 0,
        "step_result":        None,
        "retry_count":        0,
        "execution_history":  [],
        "final_answer":       None,
        "replan_reason":      None,
        "reflector_decision": None,
    }
    config = {"configurable": {"thread_id": session_id}}

    console.print(Rule("[dim]Graph execution started[/dim]", style="dim"))
    console.print()

    start = time.time()

    # accumulated holds the full merged state across all node updates
    accumulated: dict = dict(initial_state)

    try:
        for event in graph.stream(initial_state, config, stream_mode="updates"):
            for node_name, node_update in event.items():
                # node_update is the partial dict the node returned
                update_dict = node_update if isinstance(node_update, dict) else node_update.model_dump()
                render_node_event(node_name, update_dict, accumulated)
                accumulated = _merge(accumulated, update_dict)

    except KeyboardInterrupt:
        console.print(f"\n[{WARN}]Interrupted.[/{WARN}]")
        return accumulated
    except Exception as e:
        console.print(f"\n[{ERR}]Graph error: {e}[/{ERR}]")
        raise

    elapsed = time.time() - start
    console.print()
    console.print(Rule(f"[dim]Completed in {elapsed:.1f}s[/dim]", style="dim"))
    console.print()
    return accumulated


# ══════════════════════════════════════════════════════════════════════════════
#  RESULT DISPLAY
# ══════════════════════════════════════════════════════════════════════════════

def _format_result_value(result) -> str:
    """Format a step result for display in the summary."""
    if result is None:
        return "_No output._"
    if isinstance(result, dict):
        lines = []
        for k, v in result.items():
            if isinstance(v, dict):
                lines.append(f"**{k}:**")
                for sk, sv in list(v.items())[:10]:
                    lines.append(f"  - {sk}: {sv}")
            elif isinstance(v, list):
                lines.append(f"**{k}:** {', '.join(str(i) for i in v[:5])}")
            else:
                lines.append(f"**{k}:** {v}")
        return "\n".join(lines)
    return str(result)


def _build_summary(accumulated: dict) -> str:
    """Build a markdown summary from the full accumulated state."""
    history = accumulated.get("execution_history", [])
    if not history:
        return "_No results recorded._"

    sections = []
    for entry in history:
        idx    = entry.step_index if hasattr(entry, "step_index") else entry.get("step_index", "?")
        step   = entry.step       if hasattr(entry, "step")       else entry.get("step", "?")
        agent  = entry.agent      if hasattr(entry, "agent")      else entry.get("agent", "?")
        result = entry.result     if hasattr(entry, "result")     else entry.get("result")

        sections.append(f"### Step {idx + 1}: {step}")
        sections.append(f"*Agent: `{agent}`*\n")
        sections.append(_format_result_value(result))
        sections.append("")

    return "\n".join(sections)


def show_result(accumulated: dict):
    # Prefer explicit final_answer, fall back to building from history
    answer = accumulated.get("final_answer") or _build_summary(accumulated)
    console.print(Panel(
        Markdown(answer),
        title="[bold green]✦  Result[/bold green]",
        border_style="green",
        padding=(1, 3),
    ))


# ══════════════════════════════════════════════════════════════════════════════
#  COMMAND PROCESSORS
# ══════════════════════════════════════════════════════════════════════════════

SUPPORTED_EXTENSIONS = {
    ".pdf":  "pdf",
    ".png":  "image", ".jpg": "image", ".jpeg": "image",
    ".bmp":  "image", ".tiff": "image",
    ".mp3":  "audio", ".wav": "audio", ".m4a": "audio", ".flac": "audio",
}

def process_file(graph, file_path: str, patient_id: str, session_id: str):
    path = Path(file_path)
    if not path.exists():
        console.print(f"\n[{ERR}]✗ File not found: {file_path}[/{ERR}]\n")
        return

    ext = path.suffix.lower()
    input_type = SUPPORTED_EXTENSIONS.get(ext)
    if not input_type:
        console.print(f"\n[{ERR}]✗ Unsupported file type: {ext}[/{ERR}]\n")
        return

    console.print(Panel(
        f"[bold]{input_type.upper()}[/bold]  {path.name}\n[dim]Patient: {patient_id}[/dim]",
        title="[cyan]▶  File Input[/cyan]",
        border_style="cyan",
        padding=(0, 2),
    ))

    query = (
        f"Process the {input_type} medical file located at '{path}'. "
        f"Extract all clinical data, analyse it, and summarise findings for patient {patient_id}. "
        f"file_path: {path}"
    )
    try:
        accumulated = run_graph(graph, query, patient_id, session_id)
        show_result(accumulated)
    finally:
        cleanup_temp_files()


def process_text(graph, text: str, patient_id: str, session_id: str):
    console.print(Panel(
        f"[dim]Patient: {patient_id}[/dim]\n{text}",
        title="[cyan]▶  Text Query[/cyan]",
        border_style="cyan",
        padding=(0, 2),
    ))
    accumulated = run_graph(graph, text, patient_id, session_id)
    show_result(accumulated)


def process_search(graph, patient_id: str, session_id: str):
    console.print(Panel(
        f"[dim]Patient: {patient_id}[/dim]\n"
        "Searching for specialist doctors based on medical history.",
        title="[cyan]▶  Doctor Search[/cyan]",
        border_style="cyan",
        padding=(0, 2),
    ))
    query = (
        f"Search for specialist doctors for patient {patient_id} "
        "based on their medical report history and diagnosed conditions."
    )
    accumulated = run_graph(graph, query, patient_id, session_id)
    show_result(accumulated)


# ══════════════════════════════════════════════════════════════════════════════
#  SESSION SETUP
# ══════════════════════════════════════════════════════════════════════════════

def setup_session(default: str = "pt-001") -> tuple[str, str]:
    console.print(Panel(
        "[bold]Session Setup[/bold]\n[dim]Enter a patient ID to scope this session.[/dim]",
        border_style="cyan", padding=(0, 2),
    ))
    patient_id = Prompt.ask("[cyan]Patient ID[/cyan]", default=default).strip() or default
    session_id = f"{patient_id}-{int(time.time())}"
    console.print(f"[{MUTED}]Session: {session_id}[/{MUTED}]\n")
    return patient_id, session_id


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN LOOP
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print_banner()

    if not GRAPH_AVAILABLE:
        console.print(Panel(
            f"[{ERR}]Graph modules could not be loaded.[/{ERR}]\n\n"
            f"[dim]{IMPORT_ERROR}[/dim]\n\n"
            "[dim]Run:  python -c \"from graphs.graph import build_graph\"  to debug.[/dim]",
            title="[red]✗  Import Error[/red]",
            border_style="red",
            padding=(1, 2),
        ))
        sys.exit(1)

    console.print(f"[{ACCENT}]✓ Graph loaded successfully.[/{ACCENT}]\n")
    with console.status("[cyan]Building graph…[/cyan]", spinner="dots"):
        graph = build_graph()

    patient_id, session_id = setup_session()
    history: list[str] = []

    console.print(
        f"[{MUTED}]Type a query, use --file / --text / --search, or /help for commands.[/{MUTED}]\n"
    )

    while True:
        try:
            user_input = Prompt.ask(f"[{BRAND}][{patient_id}][/{BRAND}]").strip()
        except (KeyboardInterrupt, EOFError):
            console.print(f"\n[{MUTED}]Thank you for using MedInsight. Goodbye.[/{MUTED}]\n")
            break

        if not user_input:
            continue

        cmd = parse_command(user_input, patient_id)
        action = cmd["action"]

        if action == "exit":
            console.print(f"\n[{MUTED}]Thank you for using MedInsight. Goodbye.[/{MUTED}]\n")
            break

        elif action == "help":
            print_help()

        elif action == "clear":
            console.clear()
            print_banner()

        elif action == "history":
            if not history:
                console.print(f"[{MUTED}]No queries yet this session.[/{MUTED}]")
            else:
                for i, q in enumerate(history, 1):
                    console.print(f"  [dim]{i}.[/dim] {q}")

        elif action == "empty":
            continue

        elif action == "invalid":
            console.print(f"\n[{ERR}]✗ {cmd.get('message')}[/{ERR}]\n")

        elif action in ("process", "search"):
            new_patient = cmd.get("patient_id", patient_id)
            if new_patient != patient_id:
                patient_id = new_patient
                session_id = f"{patient_id}-{int(time.time())}"
                console.print(f"\n[{ACCENT}]✓ Switched to Patient ID: {patient_id}[/{ACCENT}]\n")

            history.append(user_input)
            console.print()

            try:
                if action == "search":
                    process_search(graph, patient_id, session_id)
                elif cmd.get("file_path"):
                    process_file(graph, cmd["file_path"], patient_id, session_id)
                elif cmd.get("text_input"):
                    process_text(graph, cmd["text_input"], patient_id, session_id)
            except KeyboardInterrupt:
                console.print(f"\n[{WARN}]Interrupted. Type /exit to quit or continue.[/{WARN}]\n")
            except Exception as e:
                console.print(f"\n[{ERR}]✗ Unexpected error: {e}[/{ERR}]\n")

            console.print()


if __name__ == "__main__":
    main()