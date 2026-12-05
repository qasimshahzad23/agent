import os
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox

from dotenv import load_dotenv
from groq import Groq
from groq import APIError as GroqAPIError

GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "llama-guard-3-8b",
]


class GroqTestApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Groq API Tester")
        self.root.geometry("720x560")
        self.root.minsize(560, 420)

        load_dotenv()
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            messagebox.showerror(
                "Missing Key",
                "GROQ_API_KEY not found in .env. Add it before running.",
            )
        self.client = Groq(api_key=api_key) if api_key else None

        self._build_ui()

    def _build_ui(self):
        pad = {"padx": 8, "pady": 6}

        top = ttk.Frame(self.root)
        top.pack(fill="x", **pad)

        ttk.Label(top, text="Model:").grid(row=0, column=0, sticky="w")
        self.model_var = tk.StringVar(value=GROQ_MODELS[0])
        self.model_box = ttk.Combobox(
            top, textvariable=self.model_var, values=GROQ_MODELS, state="readonly", width=28
        )
        self.model_box.grid(row=0, column=1, sticky="w", padx=6)

        self.run_btn = ttk.Button(top, text="Run", command=self._on_run)
        self.run_btn.grid(row=0, column=2, padx=6)

        ttk.Label(top, text="Prompt:").grid(row=1, column=0, sticky="nw", pady=(8, 0))
        self.prompt_text = tk.Text(top, height=4, width=70, wrap="word")
        self.prompt_text.grid(row=1, column=1, columnspan=2, sticky="we", padx=6, pady=(8, 0))
        self.prompt_text.insert("1.0", "Explain quantum tunneling in two sentences.")
        top.grid_columnconfigure(1, weight=1)

        mid = ttk.Frame(self.root)
        mid.pack(fill="x", **pad)
        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(mid, textvariable=self.status_var, foreground="#555").pack(anchor="w")

        ttk.Label(self.root, text="Response:").pack(anchor="w", padx=8)
        self.response_text = tk.Text(self.root, height=16, wrap="word")
        self.response_text.pack(fill="both", expand=True, padx=8, pady=(0, 8))

    def _on_run(self):
        if not self.client:
            messagebox.showerror("No Client", "GROQ_API_KEY is not set.")
            return
        model = self.model_var.get()
        prompt = self.prompt_text.get("1.0", "end").strip()
        if not prompt:
            messagebox.showwarning("Empty Prompt", "Enter a prompt first.")
            return

        self.run_btn.config(state="disabled")
        self.status_var.set("Running...")
        self.response_text.delete("1.0", "end")

        threading.Thread(
            target=self._worker, args=(model, prompt), daemon=True
        ).start()

    def _worker(self, model, prompt):
        start = time.perf_counter()
        try:
            completion = self.client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
            )
            latency = time.perf_counter() - start
            text = completion.choices[0].message.content or "(empty response)"
            self.root.after(0, self._on_done, text, latency, None)
        except GroqAPIError as exc:
            latency = time.perf_counter() - start
            self.root.after(0, self._on_done, "", latency, f"APIError: {exc}")
        except Exception as exc:
            latency = time.perf_counter() - start
            self.root.after(0, self._on_done, "", latency, f"{type(exc).__name__}: {exc}")

    def _on_done(self, text, latency, error):
        self.run_btn.config(state="normal")
        if error:
            self.status_var.set(f"Error ({latency:.2f}s)")
            self.response_text.delete("1.0", "end")
            self.response_text.insert("1.0", error)
        else:
            self.status_var.set(f"Done in {latency:.2f}s")
            self.response_text.delete("1.0", "end")
            self.response_text.insert("1.0", text)


if __name__ == "__main__":
    root = tk.Tk()
    GroqTestApp(root)
    root.mainloop()