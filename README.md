# RakshAI Workbench

> Sovereign, High-Throughput Industrial AI Diagnostic Workbench  
> Built for the **Nebius x NVIDIA Global AI Hackathon** (Problem Domain: PS SIH26117).

## Architecture Overview

RakshAI eliminates "Shadow AI" risks and reduces Mean Time to Diagnose (MTTD) across industrial plants and refineries. It integrates a deterministic ReAct agent framework orchestrated via LangGraph, backed by Nebius Token Factory serverless inference running NVIDIA Nemotron models.

### Key Capabilities

- **Model-Tier Routing:** Tasks dynamically route to high-parameter reasoning models (`nvidia/Nemotron-3-Ultra-550b-a55b`) or fast code/tool models (`qwen/qwen2.5-coder-32b-instruct`).
- **Dual Grounding:** Internal plant schematics (LanceDB) cross-verified with official industrial safety standards (OSHA, ASME, API) via Tavily.
- **Cryptographic HITL Gate:** Safety-critical valve overrides require explicit human supervisor sign-off before operational execution.

## Setup Instructions

```bash
# 1. Clone repository
git clone https://github.com/<your-username>/rakshai-workbench.git
cd rakshai-workbench

# 2. Configure virtual environment (Git Bash)
python -m venv venv
source venv/Scripts/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment variables
cp .env.example .env
# Add your NEBIUS_API_KEY
```
