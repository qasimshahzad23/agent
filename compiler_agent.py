"""LangChain Python code-execution and file-creation agent.

Uses a custom subprocess-based run_python tool (no langchain-experimental) and
langchain.agents.create_agent with dual Gemini/Groq failover. GUI by default,
--cli for terminal mode.

Usage:
    python compiler_agent.py            # GUI
    python compiler_agent.py --cli      # terminal
"""
import argparse
import os
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox

from dotenv import load_dotenv

try:
    from langchain.agents import create_agent
    from langchain_core.tools import tool
    from langchain_core.messages import AIMessage, ToolMessage
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_groq import ChatGroq
    LANGCHAIN_AVAILABLE = True
except Exception as _lc_err:
    LANGCHAIN_AVAILABLE = False
    _LC_IMPORT_ERROR = _lc_err

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
GENERATED_DIR = os.path.join(BASE_DIR, "generated")
RUN_TIMEOUT = 15
TRUNC_LIMIT = 4000
MEMORY_TURNS = 6

GEMINI_MODELS = ["gemini-4-hydrogen", "gemini-3.8-flash"]
GROQ_MODELS = [
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "llama-3.1-8b-instant",
]

ROUTING_MODES = [
    "Auto (Gemini -> Groq)",
    "Auto (Groq -> Gemini)",
    "Gemini Only",
    "Groq Only",
]

SYSTEM_PROMPT = (
    "You are a Python code-execution and file-creation agent. You have a run_python "
    "tool that executes Python 3 code in a generated/ working directory and reports "
    "the exit code, STDOUT, STDERR, and any files created/updated/deleted.\n\n"
    "Rules:\n"
    "- Always call run_python with a single argument: {\"code\": \"...\"}.\n"
    "- Write self-contained Python 3 code. Always print(...) your final results and "
    "any file details (paths, sizes, contents summary) so they appear in STDOUT.\n"
    "- To create files, write code that creates them in the current working directory "
    "(generated/), e.g. with open(..., 'w'). Then print the file path and a summary.\n"
    "- If execution returns an error (non-zero exit code or STDERR), read the error, "
    "fix the code, and call run_python again. Self-correct until it succeeds.\n"
    "- After success, give a brief summary of what was done, the output, and any files "
    "created/updated.\n"
    "- Keep code safe and non-destructive. Do not delete or overwrite important files.\n"
)


def _ensure_generated_dir():
    os.makedirs(GENERATED_DIR, exist_ok=True)


def _snapshot(directory):
    snap = {}
    for root, _dirs, files in os.walk(directory):
        for f in files:
            path = os.path.join(root, f)
            rel = os.path.relpath(path, directory)
            try:
                stat = os.stat(path)
                snap[rel] = (stat.st_mtime_ns, stat.st_size)
            except OSError:
                pass
    return snap


def _trunc(text, limit=TRUNC_LIMIT):
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated, {len(text) - limit} more chars]"


def _diff_files(before, after):
    created = sorted(set(after) - set(before))
    deleted = sorted(set(before) - set(after))
    updated = sorted(
        f for f in (set(before) & set(after)) if before[f] != after[f]
    )
    return created, updated, deleted


def _parse_changed_files(text):
    changed = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("created:") and "(none)" not in s:
            changed.append("+" + s[len("created:"):].strip())
        elif s.startswith("updated:") and "(none)" not in s:
            changed.append("~" + s[len("updated:"):].strip())
        elif s.startswith("deleted:") and "(none)" not in s:
            changed.append("-" + s[len("deleted:"):].strip())
    return changed


class ConfirmGate:
    """Thread-safe confirmation hook. GUI sets a callback; CLI uses input()."""

    def __init__(self):
        self.enabled = False
        self._callback = None

    def set_callback(self, callback):
        self._callback = callback

    def should_run(self, code):
        if not self.enabled or self._callback is None:
            return True
        try:
            return bool(self._callback(code))
        except Exception:
            return True


CONFIRM_GATE = ConfirmGate()


def build_run_python_tool():
    """Return a @tool-wrapped run_python that executes code in generated/."""

    @tool
    def run_python(code: str) -> str:
        """Execute Python 3 code in the generated/ working directory.

        Pass {"code": "..."} with self-contained Python 3. Prints of the code appear
        in STDOUT. Returns exit code, STDOUT, STDERR, and any files created/updated.
        Always print() final results and file details in the code.
        """
        if not CONFIRM_GATE.should_run(code):
            return "Execution cancelled by user."
        _ensure_generated_dir()
        before = _snapshot(GENERATED_DIR)
        try:
            proc = subprocess.run(
                [sys.executable, "-c", code],
                cwd=GENERATED_DIR,
                capture_output=True,
                text=True,
                timeout=RUN_TIMEOUT,
            )
            exit_code = proc.returncode
            stdout = _trunc(proc.stdout or "")
            stderr = _trunc(proc.stderr or "")
        except subprocess.TimeoutExpired:
            exit_code = -1
            stdout = ""
            stderr = f"TimeoutExpired: execution exceeded {RUN_TIMEOUT}s and was killed."
        except Exception as exc:
            exit_code = -2
            stdout = ""
            stderr = f"{type(exc).__name__}: {exc}"

        after = _snapshot(GENERATED_DIR)
        created, updated, deleted = _diff_files(before, after)

        lines = [
            f"Exit Code: {exit_code}",
            "--- STDOUT ---",
            stdout if stdout else "(empty)",
            "--- STDERR ---",
            stderr if stderr else "(empty)",
            "--- Files ---",
            "created: " + (", ".join(created) if created else "(none)"),
            "updated: " + (", ".join(updated) if updated else "(none)"),
            "deleted: " + (", ".join(deleted) if deleted else "(none)"),
        ]
        return "\n".join(lines)

    return run_python


class AutoSwitchCompilerAgent:
    """Builds a LangChain agent per model and fails over across an ordered list."""

    def __init__(self):
        load_dotenv()
        self.gemini_key = os.getenv("GEMINI_API_KEY")
        self.groq_key = os.getenv("GROQ_API_KEY")
        self.run_python = build_run_python_tool()
        self._agents = {}

    def available(self):
        return {"gemini": bool(self.gemini_key), "groq": bool(self.groq_key)}

    def _chat_model(self, provider, model):
        if provider == "gemini":
            return ChatGoogleGenerativeAI(
                model=model, api_key=self.gemini_key, temperature=0.2
            )
        return ChatGroq(model=model, api_key=self.groq_key, temperature=0.2)

    def _get_agent(self, provider, model):
        key = (provider, model)
        if key not in self._agents:
            chat = self._chat_model(provider, model)
            self._agents[key] = create_agent(
                model=chat,
                tools=[self.run_python],
                system_prompt=SYSTEM_PROMPT,
            )
        return self._agents[key]

    def _ordered(self, mode):
        g = [("gemini", m) for m in GEMINI_MODELS]
        q = [("groq", m) for m in GROQ_MODELS]
        if mode == "Auto (Gemini -> Groq)":
            return g + q
        if mode == "Auto (Groq -> Gemini)":
            return q + g
        if mode == "Gemini Only":
            return g
        if mode == "Groq Only":
            return q
        return g + q

    def generate(self, turns, mode):
        ordered = [(p, m) for (p, m) in self._ordered(mode)
                   if (p == "gemini" and self.gemini_key) or (p == "groq" and self.groq_key)]
        messages = [{"role": r, "content": c} for r, c in turns]
        errors = []
        for provider, model in ordered:
            start = time.perf_counter()
            try:
                agent = self._get_agent(provider, model)
                result = agent.invoke({"messages": messages})
                latency = time.perf_counter() - start
                out_msgs = result.get("messages", [])
                answer = self._final_answer(out_msgs)
                trace = self._trace(out_msgs)
                return {
                    "answer": answer,
                    "provider": provider,
                    "model": model,
                    "latency": latency,
                    "trace": trace,
                    "errors": errors,
                }
            except Exception as exc:
                latency = time.perf_counter() - start
                errors.append(f"{provider}/{model}: {type(exc).__name__}: {exc}")
                continue
        return {
            "answer": None,
            "provider": None,
            "model": None,
            "latency": 0.0,
            "trace": [],
            "errors": errors or ["No available providers for mode: " + mode],
        }

    @staticmethod
    def _final_answer(messages):
        for m in reversed(messages):
            if isinstance(m, AIMessage) and getattr(m, "content", ""):
                content = m.content
                if isinstance(content, list):
                    content = "".join(
                        part.get("text", "") if isinstance(part, dict) else str(part)
                        for part in content
                    )
                if content.strip():
                    return content.strip()
        return ""

    @staticmethod
    def _trace(messages):
        items = []
        for m in messages:
            if isinstance(m, AIMessage):
                for tc in getattr(m, "tool_calls", None) or []:
                    args = tc.get("args", {}) if isinstance(tc, dict) else {}
                    items.append(("code", str(args.get("code", ""))))
            elif isinstance(m, ToolMessage):
                items.append(("output", str(getattr(m, "content", ""))))
        return items


class CompilerAgent:
    """Orchestrates the auto-switching compiler agent with conversation memory."""

    def __init__(self, mode=ROUTING_MODES[0]):
        self.engine = AutoSwitchCompilerAgent()
        self.mode = mode
        self.memory = []

    def ask(self, query):
        turns = list(self.memory) + [("user", query)]
        result = self.engine.generate(turns, self.mode)
        answer = result["answer"]
        if answer:
            self.memory.append(("user", query))
            self.memory.append(("assistant", answer))
            self.memory = self.memory[-MEMORY_TURNS * 2:]
        result["query"] = query
        return result

    @staticmethod
    def format_trace(trace):
        if not trace:
            return "(no code executed)"
        lines = []
        idx = 0
        for kind, text in trace:
            if kind == "code":
                idx += 1
                lines.append(f"[{idx}] CODE:\n{text}")
            else:
                snippet = text if len(text) <= 1200 else text[:1200] + " ..."
                lines.append(f"    OUTPUT:\n{snippet}")
        return "\n\n".join(lines)

    @staticmethod
    def trace_stats(trace):
        runs = sum(1 for k, _ in trace if k == "code")
        files = []
        for k, text in trace:
            if k == "output":
                files.extend(_parse_changed_files(text))
        return runs, files


class CompilerAgentApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Python Compiler Agent (LangChain)")
        self.root.geometry("900x680")
        self.root.minsize(660, 500)

        if not LANGCHAIN_AVAILABLE:
            messagebox.showerror(
                "LangChain Not Installed",
                f"LangChain imports failed:\n{_LC_IMPORT_ERROR}\n\n"
                "Run: pip install -r requirements.txt",
            )

        _ensure_generated_dir()
        CONFIRM_GATE.set_callback(self._confirm_dialog)

        self.bot = CompilerAgent()
        avail = self.bot.engine.available()
        if not avail["gemini"] and not avail["groq"]:
            messagebox.showerror(
                "No API Keys",
                "Set GEMINI_API_KEY and/or GROQ_API_KEY in .env.",
            )

        self._build_ui()
        self._greet()

    def _build_ui(self):
        top = ttk.Frame(self.root)
        top.pack(fill="x", padx=8, pady=6)

        ttk.Label(top, text="Routing:").grid(row=0, column=0, sticky="w")
        self.mode_var = tk.StringVar(value=ROUTING_MODES[0])
        self.mode_box = ttk.Combobox(
            top, textvariable=self.mode_var, values=ROUTING_MODES,
            state="readonly", width=22,
        )
        self.mode_box.grid(row=0, column=1, padx=6)

        self.confirm_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            top, text="Confirm before run", variable=self.confirm_var,
        ).grid(row=0, column=2, padx=10)

        ttk.Button(top, text="Open Output Dir", command=self._open_output_dir).grid(
            row=0, column=3, padx=6)

        self.trace_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            top, text="Show Code Trace", variable=self.trace_var,
            command=self._toggle_trace,
        ).grid(row=0, column=4, padx=6)

        self.chat = tk.Text(self.root, height=22, wrap="word", state="disabled")
        self.chat.pack(fill="both", expand=True, padx=8, pady=(0, 4))
        self.chat.tag_config("user", foreground="#1a5fb4", spacing3=4)
        self.chat.tag_config("bot", foreground="#1b1b1b", spacing3=4)
        self.chat.tag_config("meta", foreground="#777777", spacing1=2)

        self.trace_frame = ttk.LabelFrame(self.root, text="Code Trace")
        self.trace_text = tk.Text(self.trace_frame, height=10, wrap="word", state="disabled")
        self.trace_text.pack(fill="both", expand=True, padx=4, pady=4)

        bottom = ttk.Frame(self.root)
        bottom.pack(fill="x", padx=8, pady=(0, 4))
        self.entry = ttk.Entry(bottom)
        self.entry.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.entry.bind("<Return>", lambda e: self._on_send())
        self.send_btn = ttk.Button(bottom, text="Send", command=self._on_send)
        self.send_btn.pack(side="left")

        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(self.root, textvariable=self.status_var, foreground="#555").pack(
            anchor="w", padx=8, pady=(0, 6))

    def _toggle_trace(self):
        if self.trace_var.get():
            self.trace_frame.pack(fill="x", padx=8, before=self.send_btn.master)
        else:
            self.trace_frame.pack_forget()

    def _open_output_dir(self):
        try:
            if sys.platform.startswith("win"):
                os.startfile(GENERATED_DIR)
            elif sys.platform == "darwin":
                subprocess.run(["open", GENERATED_DIR])
            else:
                subprocess.run(["xdg-open", GENERATED_DIR])
        except Exception as exc:
            messagebox.showerror("Open Output Dir", str(exc))

    def _confirm_dialog(self, code):
        """Called from worker thread; marshals to Tk main thread and waits."""
        event = threading.Event()
        result = {"ok": False}

        def ask():
            preview = code if len(code) <= 1500 else code[:1500] + "\n..."
            result["ok"] = messagebox.askyesno(
                "Confirm Code Execution",
                "Run this Python code in generated/?\n\n" + preview,
            )
            event.set()

        self.root.after(0, ask)
        event.wait(timeout=120)
        return result["ok"]

    def _greet(self):
        msg = ("Hello! I'm a Python code-execution agent. Describe what to build or "
               "compute, and I'll write and run Python code in generated/, creating "
               "files as needed and self-correcting on errors.")
        self._append("bot", "Bot: " + msg)
        self.status_var.set("Ready")

    def _append(self, tag, text):
        self.chat.config(state="normal")
        self.chat.insert("end", text + "\n", tag)
        self.chat.see("end")
        self.chat.config(state="disabled")

    def _set_trace(self, text):
        self.trace_text.config(state="normal")
        self.trace_text.delete("1.0", "end")
        self.trace_text.insert("1.0", text or "(no trace)")
        self.trace_text.config(state="disabled")

    def _on_send(self):
        query = self.entry.get().strip()
        if not query:
            return
        self.entry.delete(0, "end")
        self.send_btn.config(state="disabled")
        self._append("user", "You: " + query)
        self.status_var.set("Writing/running code...")
        mode = self.mode_var.get()
        confirm = self.confirm_var.get()
        threading.Thread(
            target=self._worker, args=(query, mode, confirm), daemon=True
        ).start()

    def _worker(self, query, mode, confirm):
        self.bot.mode = mode
        CONFIRM_GATE.enabled = confirm
        result = self.bot.ask(query)
        CONFIRM_GATE.enabled = False
        self.root.after(0, self._on_done, result)

    def _on_done(self, result):
        self.send_btn.config(state="normal")
        answer = result["answer"]
        if not answer:
            answer = "All providers failed:\n" + "\n".join(result["errors"])
        self._append("bot", "Bot: " + answer)
        runs, files = CompilerAgent.trace_stats(result["trace"])
        if result["provider"]:
            files_str = ", ".join(files) if files else "none"
            meta = (f"[{result['provider']} / {result['model']} | "
                    f"{result['latency']:.2f}s | runs: {runs} | files: {files_str}]")
            self._append("meta", meta)
            self.status_var.set(
                f"Answered via {result['provider']} ({result['model']}) in "
                f"{result['latency']:.2f}s | {runs} run(s) | files: {files_str}"
            )
        else:
            self.status_var.set("All providers failed.")
        self._set_trace(CompilerAgent.format_trace(result["trace"]))
        if self.trace_var.get() and not self.trace_frame.winfo_ismapped():
            self.trace_frame.pack(fill="x", padx=8, before=self.send_btn.master)


def run_cli():
    bot = CompilerAgent()
    avail = bot.engine.available()
    print("Python Compiler Agent (LangChain) - CLI mode")
    print(f"Providers -> Gemini: {avail['gemini']}  Groq: {avail['groq']}")
    print(f"Output dir: {GENERATED_DIR}")
    print(f"Routing: {bot.mode}  (type 'mode: <mode>' to change, 'quit' to exit)")

    def cli_confirm(code):
        preview = code if len(code) <= 800 else code[:800] + " ..."
        ans = input("\n--- CODE PREVIEW ---\n" + preview + "\nRun? [y/N]: ").strip()
        return ans.lower() in ("y", "yes")

    CONFIRM_GATE.set_callback(cli_confirm)
    print("-" * 60)
    while True:
        try:
            query = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not query:
            continue
        if query.lower() in ("quit", "exit"):
            break
        if query.lower().startswith("mode:"):
            new_mode = query[5:].strip()
            if new_mode in ROUTING_MODES:
                bot.mode = new_mode
                print(f"Routing set to: {new_mode}")
            else:
                print(f"Unknown mode. Options: {', '.join(ROUTING_MODES)}")
            continue
        if query.lower().startswith("confirm:"):
            CONFIRM_GATE.enabled = query[8:].strip().lower() in ("on", "true", "1", "yes")
            print(f"Confirm before run: {CONFIRM_GATE.enabled}")
            continue
        result = bot.ask(query)
        print()
        if result["answer"]:
            print("Bot>", result["answer"])
        else:
            print("Bot> All providers failed:")
            for e in result["errors"]:
                print("     -", e)
        if result["provider"]:
            runs, files = CompilerAgent.trace_stats(result["trace"])
            files_str = ", ".join(files) if files else "none"
            print(f"     [{result['provider']}/{result['model']} | "
                  f"{result['latency']:.2f}s | runs: {runs} | files: {files_str}]")
        print("\n--- Code Trace ---")
        print(CompilerAgent.format_trace(result["trace"]))
        print("--- end trace ---")
        print("-" * 60)


def main():
    parser = argparse.ArgumentParser(description="LangChain Python compiler agent")
    parser.add_argument("--cli", action="store_true", help="run in terminal mode")
    args = parser.parse_args()
    if not LANGCHAIN_AVAILABLE:
        print(f"LangChain imports failed: {_LC_IMPORT_ERROR}")
        print("Run: pip install -r requirements.txt")
        sys.exit(1)
    if args.cli:
        run_cli()
        return
    root = tk.Tk()
    CompilerAgentApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()