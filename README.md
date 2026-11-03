# go-niceclip-curator 🧠

Microsserviço em Go para **Curadoria Viral Multimodal (`ViralScorer`), Natural Boundary Snapping, NMS por IoU Temporal e Copywriting Paralelo com LLMs**.

## Responsabilidades
1. Consome `niceclip:queue:curate` (ou `POST /internal/curate`).
2. Lê `transcript_segments`, `audio_energy_map`, `visual_motion_map` e `facecam_box` diretamente do PostgreSQL (`jobs`).
3. Detecta Âncoras de Clímax, ajusta fronteiras em pausas de fala (`>= 0.35s`) e pontuação, aplica NMS por IoU e classifica em **Tier S / A / B**.
4. Executa copywriting paralelo (Ollama, Gemini, Groq, OpenAI) e persiste os cortes gerados nas tabelas `jobs` e `clips` do PostgreSQL.

