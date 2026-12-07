# Project instructions for Claude Code

## Chat history logging (mandatory, permanent)

### At session start
- Before doing anything else in a new session, read `.chat-history/log.md` (if it exists) to load previous context.

### After every response
- At the end of **every** turn, as the last action before replying, append one entry to `.chat-history/log.md` using exactly this format:

```
---
- timestamp: "<ISO 8601 timestamp if available, otherwise estimate based on conversation order>"
- user_prompt: "<the user's original prompt>"
- assistant_response_summary: "<summary of what you generated or answered for this prompt>"
- files_affected: "<comma-separated list of files created or modified, or none>"
```

- Get the timestamp with `date -u +%Y-%m-%dT%H:%M:%SZ` (Bash) when available.
- Create the `.chat-history/` folder and `log.md` file if they don't exist.
- Append only. Never delete, rewrite or reorder previous entries.
- Do this silently: never ask for confirmation and don't mention the logging in the reply unless asked.

### Rules
- **files_affected**: be precise. List only files explicitly created or modified during that response. Do not list `.chat-history/log.md` itself. Use `none` if nothing changed.
- **Never skip an exchange.** Every prompt/response pair must be logged, including short questions and answers with no file changes.
- **assistant_response_summary**: concise but specific. Mention function names, endpoints, commands, or key decisions made.
- **No secrets in the log.** Replace API keys, tokens, passwords, connection strings and any `.env` values with `***` in every field, including `user_prompt`.
- Escape double quotes inside field values (use `\"`) so each field stays a single quoted string.
