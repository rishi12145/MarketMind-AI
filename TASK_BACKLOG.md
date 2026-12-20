# Remaining Tasks & Future Hardening

All core V2 milestones (M1–M12) are implemented and verified locally. Remaining optional operational tasks for production deployment:
1. Execute `docker compose up --build` on a host with Docker Engine installed to validate the updated multi-volume container image (`Dockerfile`, `docker-compose.yml`).
2. Optionally configure an external LLM API key in Settings (OpenAI or Gemini) or a local Ollama GPU model for larger-context synthesis beyond CPU `Qwen2.5-0.5B-Instruct`.
3. Add a YouTube Data API connector if a YouTube API credential is supplied by the operator.
4. Note upstream behavior: `gdelt-audio` currently returns `HTTP 400` or times out from the upstream GDELT endpoint; monitor or adjust GDELT query syntax if GDELT changes endpoint rules.
