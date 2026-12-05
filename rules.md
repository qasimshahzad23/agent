# Model Rules

## Google Gemini (google-genai SDK)

Latest active text generation models (use with `client.models.generate_content`):

- `gemini-4-hydrogen`
- `gemini-4-neon`
- `gemini-4-carbon`
- `gemini-3.8-flash`
- `gemini-3.7-flash`
- `gemini-3.5-flash-lite`
- `gemini-decision-1`

Embedding model (use with `client.models.embed_content`):

- `gemini-embedding-2`

## Groq (groq SDK)

Latest active chat completion models (use with `client.chat.completions.create`):

- `openai/gpt-oss-120b`
- `openai/gpt-oss-20b`
- `qwen/qwen3.8-27b`
- `llama-3.3-70b-versatile`
- `llama-3.1-8b-instant`

Safety model:

- `llama-guard-3-8b`

Audio transcription models (use with `client.audio.transcriptions.create`):

- `whisper-large-v3`
- `distil-whisper-large-v3-en`