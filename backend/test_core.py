"""
RakshAI Verification Test - Module 1 Core Gateway
Tests Nebius Token Factory connectivity, telemetry extraction, and tier routing.
"""

import asyncio

from backend.core.config import ModelTier, settings
from backend.core.nebius_client import NebiusGateway
from backend.core.tavily_client import compliance_grounder

nebius_gateway = NebiusGateway()


async def main():
    print("=" * 60)
    print(f"Initializing {settings.PROJECT_NAME} Core Tests")
    print(f"Nebius Endpoint: {settings.NEBIUS_BASE_URL}")
    print("=" * 60)

    print("\n[1/3] Testing Nebius API Health & Access...")
    health = await nebius_gateway.check_health()
    if health["status"] == "healthy":
        print(
            f"-> SUCCESS: Connected to Nebius. {health['available_models_count']} models available."
        )
        print(f" -> Sample models: {health['sample_models']}")
    else:
        print(f" -> FAILED: {health.get('error')}")
        return

    print("\n[2/3] Testing Inference & Telemetry (Reasoning Tier)...")
    prompt = [
        {
            "role": "system",
            "content": "You are RakshAI, an industrial plant diagnostics engineer.",
        },
        {
            "role": "user",
            "content": "Identify 3 primary causes of sudden pressure drops in a refinery distillation column.",
        },
    ]

    try:
        response = await nebius_gateway.generate(
            messages=prompt, tier=ModelTier.REASONING, max_tokens=200
        )
        print(" -> SUCCESS: Received generation from Nebius.")
        print(f" -> Model Used: {response.telemetry.model_used}")
        print(f"-> Roundtrip Latency: {response.telemetry.latency_seconds}s")
        print(
            f"-> Tokens {response.telemetry.total_tokens}(Prompt: {response.telemetry.prompt_tokens}, Completion: {response.telemetry.completion_tokens}"
        )
        print("\nModel Output Snippet:")
        print("-" * 40)
        print(response.content[:250] + "...")
        print("-" * 40)

    except Exception as e:
        print(f"-> INFERENCE FAILED: {e!s}")

    print("\n[3/3] Testing Regulatory Grounding Engine (Tavily)...")
    if compliance_grounder.is_active:
        standards = await compliance_grounder.search_standards(
            "pressure relief valve sizing API 520"
        )
        print(f" -> SUCCESS: Retrieved {len(standards)} external standard references.")
        for s in standards:
            print(f"    * [{s['title']}]({s['url']})")
    else:
        print(" -> SKIPPED: TAVILY_API_KEY not configured in .env (Optional).")

    print("\n" + "=" * 60)
    print("Module 1 Core Setup Complete!")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
