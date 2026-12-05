"""Corvit System Rawalpindi RAG chatbot.

Pure-Python BM25 retrieval over assets/corvit.txt with dual Gemini/Groq
auto-switching LLM calls. Run as a Tkinter GUI (default) or with --cli.

Usage:
    python corvit_chatbot.py            # GUI
    python corvit_chatbot.py --cli      # terminal mode
"""
import argparse
import math
import os
import re
import sys
import threading
import time
import tkinter as tk
from collections import Counter
from tkinter import ttk, messagebox

from dotenv import load_dotenv

try:
    from google import genai
    from google.genai import errors as genai_errors
    GEMINI_AVAILABLE = True
except Exception:
    GEMINI_AVAILABLE = False

try:
    from groq import Groq
    from groq import APIError as GroqAPIError
    GROQ_AVAILABLE = True
except Exception:
    GROQ_AVAILABLE = False

KB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "corvit.txt")

GEMINI_PRIMARY = "gemini-4-hydrogen"
GEMINI_FALLBACK = "gemini-3.8-flash"
GROQ_PRIMARY = "openai/gpt-oss-120b"
GROQ_FALLBACK = "llama-3.3-70b-versatile"

ROUTING_MODES = [
    "Auto (Gemini -> Groq)",
    "Auto (Groq -> Gemini)",
    "Gemini Only",
    "Groq Only",
]

SYSTEM_PROMPT = (
    "You are the Corvit System Rawalpindi assistant. Answer the user strictly "
    "using the provided CONTEXT below. Do not invent facts outside the context.\n\n"
    "Rules:\n"
    "- If the relevant detail in the context is marked [SAMPLE DATA], tell the user "
    "that this is sample/placeholder information and should be confirmed with Corvit.\n"
    "- If the context does not contain the requested detail, say you do not have that "
    "information and share Corvit's official contact: phone +92-303-8888555, "
    "email info@corvit.com, website https://corvit.com.\n"
    "- Be concise and helpful. Use bullet points for lists.\n"
    "- Always ground your answer in the retrieved context.\n"
)

MEMORY_TURNS = 6
TOKEN_RE = re.compile(r"\w+")


def tokenize(text):
    return TOKEN_RE.findall(text.lower())


class RAGRetriever:
    """Pure-Python BM25 retriever over section chunks of the knowledge base."""

    def __init__(self, path=KB_PATH, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.chunks = []
        self.titles = []
        self.doc_tokens = []
        self.doc_len = []
        self.df = Counter()
        self.idf = {}
        self.avgdl = 0.0
        self._load(path)
        self._build_index()

    def _load(self, path):
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
        current_title = None
        current_body = []
        for line in text.splitlines():
            if line.startswith("## SECTION:"):
                if current_title is not None:
                    self._add_chunk(current_title, "\n".join(current_body))
                current_title = line[len("## SECTION:"):].strip()
                current_body = []
            elif current_title is not None:
                current_body.append(line)
        if current_title is not None:
            self._add_chunk(current_title, "\n".join(current_body))

    def _add_chunk(self, title, body):
        body = body.strip()
        if not body:
            return
        self.titles.append(title)
        self.chunks.append(body)
        self.doc_tokens.append(tokenize(title + " " + body))
        self.doc_len.append(len(self.doc_tokens[-1]))

    def _build_index(self):
        n = len(self.chunks)
        for tokens in self.doc_tokens:
            for term in set(tokens):
                self.df[term] += 1
        for term, df in self.df.items():
            self.idf[term] = math.log((n - df + 0.5) / (df + 0.5) + 1.0)
        self.avgdl = (sum(self.doc_len) / n) if n else 0.0

    def retrieve(self, query, top_k=3):
        q_terms = tokenize(query)
        if not q_terms or not self.chunks:
            return []
        scores = []
        for i, tokens in enumerate(self.doc_tokens):
            tf = Counter(tokens)
            dl = self.doc_len[i]
            s = 0.0
            for term in q_terms:
                if term not in self.idf:
                    continue
                f = tf.get(term, 0)
                if f == 0:
                    continue
                denom = f + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl if self.avgdl else 0.0))
                s += self.idf[term] * (f * (self.k1 + 1.0)) / denom
            scores.append((s, i))
        scores.sort(reverse=True)
        results = []
        for s, i in scores:
            if s <= 0.0:
                break
            results.append({"title": self.titles[i], "text": self.chunks[i], "score": s})
            if len(results) >= top_k:
                break
        return results

    def context_block(self, query, top_k=3):
        hits = self.retrieve(query, top_k=top_k)
        if not hits:
            return "", []
        parts = []
        for idx, h in enumerate(hits, 1):
            parts.append(f"[{idx}] Section: {h['title']} (score {h['score']:.3f})\n{h['text']}")
        return "\n\n".join(parts), hits


class AutoSwitchLLM:
    """Dual-provider LLM with ordered failover across model pairs."""

    def __init__(self):
        load_dotenv()
        self.gemini_client = None
        self.groq_client = None
        gemini_key = os.getenv("GEMINI_API_KEY")
        groq_key = os.getenv("GROQ_API_KEY")
        if GEMINI_AVAILABLE and gemini_key:
            try:
                self.gemini_client = genai.Client(api_key=gemini_key)
            except Exception:
                self.gemini_client = None
        if GROQ_AVAILABLE and groq_key:
            try:
                self.groq_client = Groq(api_key=groq_key)
            except Exception:
                self.groq_client = None

    def available(self):
        return {
            "gemini": self.gemini_client is not None,
            "groq": self.groq_client is not None,
        }

    def _ordered_models(self, mode):
        g = [(self.gemini_client, "gemini", GEMINI_PRIMARY),
             (self.gemini_client, "gemini", GEMINI_FALLBACK)]
        q = [(self.groq_client, "groq", GROQ_PRIMARY),
             (self.groq_client, "groq", GROQ_FALLBACK)]
        if mode == "Auto (Gemini -> Groq)":
            return g + q
        if mode == "Auto (Groq -> Gemini)":
            return q + g
        if mode == "Gemini Only":
            return g
        if mode == "Groq Only":
            return q
        return g + q

    def generate(self, system_prompt, turns, mode):
        """turns: list of (role, text) with role in {user, assistant}."""
        ordered = self._ordered_models(mode)
        ordered = [(c, p, m) for (c, p, m) in ordered if c is not None]
        errors = []
        for client, provider, model in ordered:
            start = time.perf_counter()
            try:
                if provider == "gemini":
                    text = self._call_gemini(client, model, system_prompt, turns)
                else:
                    text = self._call_groq(client, model, system_prompt, turns)
                latency = time.perf_counter() - start
                return {
                    "text": text,
                    "provider": provider,
                    "model": model,
                    "latency": latency,
                    "errors": errors,
                }
            except Exception as exc:
                latency = time.perf_counter() - start
                errors.append(f"{provider}/{model}: {type(exc).__name__}: {exc}")
                continue
        return {
            "text": None,
            "provider": None,
            "model": None,
            "latency": 0.0,
            "errors": errors or ["No available providers/models for mode: " + mode],
        }

    def _call_gemini(self, client, model, system_prompt, turns):
        contents = []
        for role, text in turns:
            gem_role = "model" if role == "assistant" else "user"
            contents.append({"role": gem_role, "parts": [{"text": text}]})
        response = client.models.generate_content(
            model=model,
            contents=contents,
            config={"system_instruction": system_prompt, "temperature": 0.3},
        )
        return (response.text or "").strip() or "(empty response)"

    def _call_groq(self, client, model, system_prompt, turns):
        messages = [{"role": "system", "content": system_prompt}]
        for role, text in turns:
            messages.append({"role": role, "content": text})
        completion = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.3,
        )
        return (completion.choices[0].message.content or "").strip() or "(empty response)"


class CorvitChatbot:
    """Orchestrates retrieval, grounded prompt, memory, and LLM calls."""

    def __init__(self, mode=ROUTING_MODES[0], top_k=3):
        self.retriever = RAGRetriever()
        self.llm = AutoSwitchLLM()
        self.mode = mode
        self.top_k = top_k
        self.memory = []

    def ask(self, query):
        context, hits = self.retriever.context_block(query, top_k=self.top_k)
        if context:
            system = SYSTEM_PROMPT + "\nCONTEXT:\n" + context
        else:
            system = SYSTEM_PROMPT + "\nCONTEXT:\n(no relevant context retrieved)"
        turns = list(self.memory) + [("user", query)]
        result = self.llm.generate(system, turns, self.mode)
        answer = result["text"]
        if answer:
            self.memory.append(("user", query))
            self.memory.append(("assistant", answer))
            self.memory = self.memory[-MEMORY_TURNS * 2:]
        result["sources"] = [h["title"] for h in hits]
        result["context"] = context
        result["query"] = query
        return result


class ChatbotGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Corvit System Rawalpindi - RAG Chatbot")
        self.root.geometry("860x640")
        self.root.minsize(640, 480)

        self.bot = CorvitChatbot()
        avail = self.bot.llm.available()
        if not avail["gemini"] and not avail["groq"]:
            messagebox.showerror(
                "No LLM Available",
                "Neither Gemini nor Groq client could be initialized.\n"
                "Set GEMINI_API_KEY and/or GROQ_API_KEY in .env and install deps.",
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

        self.ctx_var = tk.BooleanVar(value=False)
        self.ctx_check = ttk.Checkbutton(
            top, text="Show RAG Context", variable=self.ctx_var,
            command=self._toggle_context,
        )
        self.ctx_check.grid(row=0, column=2, padx=10)

        ttk.Label(top, text="Top-K:").grid(row=0, column=3, sticky="w")
        self.topk_var = tk.IntVar(value=3)
        ttk.Spinbox(top, from_=1, to=6, width=4, textvariable=self.topk_var).grid(
            row=0, column=4, padx=4)

        self.chat = tk.Text(self.root, height=20, wrap="word", state="disabled")
        self.chat.pack(fill="both", expand=True, padx=8, pady=(0, 4))
        self.chat.tag_config("user", foreground="#1a5fb4", spacing3=4)
        self.chat.tag_config("bot", foreground="#1b1b1b", spacing3=4)
        self.chat.tag_config("meta", foreground="#777777", spacing1=2)

        self.ctx_frame = ttk.LabelFrame(self.root, text="RAG Context")
        self.ctx_text = tk.Text(self.ctx_frame, height=8, wrap="word", state="disabled")
        self.ctx_text.pack(fill="both", expand=True, padx=4, pady=4)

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

    def _toggle_context(self):
        if self.ctx_var.get():
            self.ctx_frame.pack(fill="x", padx=8, before=self._before_ctx_anchor())
        else:
            self.ctx_frame.pack_forget()

    def _before_ctx_anchor(self):
        for w in self.root.pack_slaves():
            if w is self.ctx_frame:
                continue
            try:
                info = self.root.pack_info(w)
                if info.get("side", "") in ("left", "right", "bottom") or w is self.ctx_frame:
                    pass
            except Exception:
                pass
        return self.send_btn.master

    def _greet(self):
        msg = ("Hello! I'm the Corvit System Rawalpindi assistant. "
               "Ask me about courses, fees, instructors, schedule, or contact details.")
        self._append("bot", "Bot: " + msg)
        self.status_var.set("Ready")

    def _append(self, tag, text):
        self.chat.config(state="normal")
        self.chat.insert("end", text + "\n", tag)
        self.chat.see("end")
        self.chat.config(state="disabled")

    def _set_context(self, text):
        self.ctx_text.config(state="normal")
        self.ctx_text.delete("1.0", "end")
        self.ctx_text.insert("1.0", text or "(no context)")
        self.ctx_text.config(state="disabled")

    def _on_send(self):
        query = self.entry.get().strip()
        if not query:
            return
        self.entry.delete(0, "end")
        self.send_btn.config(state="disabled")
        self._append("user", "You: " + query)
        self.status_var.set("Thinking...")
        mode = self.mode_var.get()
        top_k = int(self.topk_var.get())
        threading.Thread(
            target=self._worker, args=(query, mode, top_k), daemon=True
        ).start()

    def _worker(self, query, mode, top_k):
        self.bot.mode = mode
        self.bot.top_k = top_k
        result = self.bot.ask(query)
        self.root.after(0, self._on_done, result)

    def _on_done(self, result):
        self.send_btn.config(state="normal")
        answer = result["text"]
        if not answer:
            answer = "Sorry, all providers failed. Errors:\n" + "\n".join(result["errors"])
        self._append("bot", "Bot: " + answer)
        if result["provider"]:
            src = ", ".join(result["sources"]) if result["sources"] else "none"
            meta = (f"[{result['provider']} / {result['model']} | "
                    f"{result['latency']:.2f}s | sources: {src}]")
            self._append("meta", meta)
            self.status_var.set(
                f"Answered via {result['provider']} ({result['model']}) in {result['latency']:.2f}s"
            )
        else:
            self.status_var.set("All providers failed.")
        self._set_context(result["context"])
        if self.ctx_var.get() and not self.ctx_frame.winfo_ismapped():
            self.ctx_frame.pack(fill="x", padx=8, before=self.send_btn.master)


def run_cli():
    bot = CorvitChatbot()
    avail = bot.llm.available()
    print("Corvit System Rawalpindi - RAG Chatbot (CLI mode)")
    print(f"Providers -> Gemini: {avail['gemini']}  Groq: {avail['groq']}")
    print(f"Routing: {bot.mode}  (type 'mode: <mode>' to change, 'quit' to exit)")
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
        result = bot.ask(query)
        print()
        if result["text"]:
            print("Bot>", result["text"])
        else:
            print("Bot> All providers failed:")
            for e in result["errors"]:
                print("     -", e)
        if result["provider"]:
            src = ", ".join(result["sources"]) if result["sources"] else "none"
            print(f"     [{result['provider']}/{result['model']} | "
                  f"{result['latency']:.2f}s | sources: {src}]")
        if result["context"]:
            print("\n--- RAG Context ---")
            print(result["context"])
            print("--- end context ---")
        print("-" * 60)


def main():
    parser = argparse.ArgumentParser(description="Corvit RAG chatbot")
    parser.add_argument("--cli", action="store_true", help="run in terminal mode")
    args = parser.parse_args()
    if args.cli:
        run_cli()
        return
    root = tk.Tk()
    ChatbotGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()