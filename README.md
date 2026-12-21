# RakshAI Workbench

> Sovereign, high-throughput industrial AI diagnostic workbench.  
> Built for the **Nebius x NVIDIA Global AI Hackathon** (Problem Domain: `PS SIH26117`).

![Python](https://img.shields.io/badge/Python-3.11+-blue)
![Framework](https://img.shields.io/badge/Orchestration-LangGraph-orange)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

## Architecture Overview

RakshAI mitigates "Shadow AI" risks and helps reduce Mean Time to Diagnose (MTTD) across industrial plants and refineries. It integrates a deterministic ReAct agent framework orchestrated via **LangGraph**, backed by **Nebius Token Factory** serverless inference running NVIDIA Nemotron and Qwen models.

```mermaid
flowchart LR
    U[Operator Query] --> R[LangGraph Router]
    R -->|Complex Reasoning| N[Nemotron-3-Ultra]
    R -->|Code / Tool Calls| Q[Qwen2.5-Coder-32B]
    R --> L[(LanceDB: Plant Schematics)]
    R --> T[Tavily: OSHA / ASME / API]
    N & Q --> G[HITL Approval Gate]
    G --> O[Diagnostic Output]
```

## Key Capabilities

- **Model-Tier Routing:** Tasks dynamically route to high-parameter reasoning models (`nvidia/Nemotron-3-Ultra-550b-a55b`) or fast code/tool models (`qwen/qwen2.5-coder-32b-instruct`).
- **Dual Grounding:** Cross-verifies internal plant schematics (**LanceDB**) against external industrial safety standards (OSHA, ASME, API) via **Tavily**.
- **Cryptographic HITL Gate:** Safety-critical valve overrides require explicit human supervisor sign-off before execution.

## Tech Stack

- **Orchestration:** LangGraph
- **Inference:** Nebius Token Factory (Nemotron-3-Ultra, Qwen2.5-Coder-32B)
- **Retrieval & Grounding:** LanceDB, Tavily API
- **Runtime:** Python 3.11+

## Setup Instructions

### Prerequisites
- Python 3.11+
- API keys for [Nebius Token Factory](https://nebius.com/) and [Tavily](https://tavily.com/)

### Installation

```bash
# 1. Clone repository
git clone [https://github.com/shubhang25/rakshai-workbench.git](https://github.com/shubhang25/rakshai-workbench.git)
cd rakshai-workbench

# 2. Create and activate virtual environment
python -m venv venv
source venv/Scripts/activate   # Windows (Git Bash)
# source venv/bin/activate     # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment variables
cp .env.example .env
# Add NEBIUS_API_KEY and TAVILY_API_KEY to .env
```

### Run

```bash
npm run dev
```

## Project Status & Roadmap

- [x] Architecture design & Nebius Token Factory routing setup
- [x] LanceDB + Tavily grounding integration
- [ ] Full cryptographic HITL sign-off flow
- [ ] End-to-end diagnostic demo UI

## License

MIT License — see `LICENSE` for details.
