import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from dotenv import load_dotenv
from openai import OpenAI

ruta_raiz = Path(__file__).resolve().parent.parent
sys.path.append(str(ruta_raiz))
import retrieve_information.multimodal_similarity_fusion as fusion

MAIN_DIR = Path(__file__).resolve().parent.parent
RETRIEVAL_DIR = MAIN_DIR / "retrieve_information"
if str(RETRIEVAL_DIR) not in sys.path:
    sys.path.insert(0, str(RETRIEVAL_DIR))


load_dotenv()
client = OpenAI()

MODEL = "gpt-4o-mini"

AGENT_CONFIGS = {
    "rag_retriever": {
        "role": "RAG Retriever",
        "goal": "Recover the most relevant restaurants and recipes from the multimodal vector database.",
    },
    "trend_analyst": {
        "role": "Food Trend Analyst",
        "goal": "Identify culinary trends represented by the retrieved options.",
    },
    "style_expert": {
        "role": "Food Style Expert",
        "goal": "Analyze cuisine, flavor, ambiance, and style fit.",
    },
    "nutrition_expert": {
        "role": "Nutrition Expert",
        "goal": "Summarize dietary and nutritional considerations without assuming a user profile.",
    },
    "recommendation_expert": {
        "role": "Recommendation Expert",
        "goal": "Produce a concise, evidence-based final restaurant recommendation.",
    },
}


def call_agent(agent_key: str, user_message: str, temperature: float = 0.3) -> str:
    """Call an OpenAI model for one role in the recommendation workflow."""
    config = AGENT_CONFIGS[agent_key]
    response = client.chat.completions.create(
        model=MODEL,
        temperature=temperature,
        messages=[
            {
                "role": "system",
                "content": (
                    f"You are a {config['role']}. {config['goal']} "
                    "Return valid JSON unless the final synthesis explicitly requests prose."
                ),
            },
            {"role": "user", "content": user_message},
        ],
    )
    return response.choices[0].message.content


def parse_json(response: str) -> dict[str, Any]:
    """Parse a model JSON response, tolerating Markdown code fences."""
    text = response.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return json.loads(text)


def node_retrieve_candidates(user_query: str) -> list[dict[str, Any]]:
    """Retrieve candidates using the existing multimodal fusion methods and ChromaDB."""


    rows = fusion.fuse_rank(
        user_query,
        k_text=8,
        k_img=8,
        w_text=0.6,
        w_img=0.4,
        top_n=10,
    )
    return rows


def node_analyze_trends(user_query: str, candidates: list[dict[str, Any]]) -> dict[str, Any]:
    prompt = f"""User request:
{user_query}

Retrieved candidates:
{json.dumps(candidates, ensure_ascii=False, indent=2)}

Identify 3-5 relevant food and dining trends supported by these candidates.
Return JSON: {{"trends": [{{"name": str, "description": str, "relevance": str}}]}}"""
    try:
        return parse_json(call_agent("trend_analyst", prompt))
    except (json.JSONDecodeError, Exception) as error:
        return {"error": str(error), "trends": []}


def node_analyze_styles(user_query: str, candidates: list[dict[str, Any]]) -> dict[str, Any]:
    prompt = f"""User request:
{user_query}

Retrieved candidates:
{json.dumps(candidates, ensure_ascii=False, indent=2)}

Analyze cuisine, flavors, atmosphere, and presentation fit.
Return JSON: {{"styles": [{{"style": str, "flavor_profile": str, "match_reason": str}}]}}"""
    try:
        return parse_json(call_agent("style_expert", prompt))
    except (json.JSONDecodeError, Exception) as error:
        return {"error": str(error), "styles": []}


def node_evaluate_nutrition(user_query: str, candidates: list[dict[str, Any]]) -> dict[str, Any]:
    prompt = f"""User request:
{user_query}

Retrieved candidates:
{json.dumps(candidates, ensure_ascii=False, indent=2)}

Summarize likely dietary considerations and nutritional balance without inventing facts.
Return JSON: {{"considerations": [{{"topic": str, "details": str}}]}}"""
    try:
        return parse_json(call_agent("nutrition_expert", prompt))
    except (json.JSONDecodeError, Exception) as error:
        return {"error": str(error), "considerations": []}


def run_recommendation_workflow(user_query: str) -> dict[str, Any]:
    """Run retrieval, parallel analysis, and recommendation synthesis for an input query."""
    candidates = node_retrieve_candidates(user_query)

    with ThreadPoolExecutor(max_workers=3) as executor:
        trends_future = executor.submit(node_analyze_trends, user_query, candidates)
        styles_future = executor.submit(node_analyze_styles, user_query, candidates)
        nutrition_future = executor.submit(node_evaluate_nutrition, user_query, candidates)

        trend_analysis = trends_future.result()
        style_analysis = styles_future.result()
        nutrition_analysis = nutrition_future.result()

    synthesis_prompt = f"""Create the final restaurant recommendation for this request:
{user_query}

Candidates retrieved from the multimodal vector database:
{json.dumps(candidates, ensure_ascii=False, indent=2)}

Trend analysis:
{json.dumps(trend_analysis, ensure_ascii=False, indent=2)}

Style analysis:
{json.dumps(style_analysis, ensure_ascii=False, indent=2)}

Nutrition considerations:
{json.dumps(nutrition_analysis, ensure_ascii=False, indent=2)}

Do not mention or infer a user profile. Recommend only from the retrieved candidates.
Return JSON:
{{
  "summary": str,
  "recommendations": [
    {{"name": str, "reasoning": str, "cuisine": str, "location": str, "score": float}}
  ]
}}
Provide up to 5 recommendations."""

    try:
        final = parse_json(call_agent("recommendation_expert", synthesis_prompt, temperature=0.5))
    except (json.JSONDecodeError, Exception) as error:
        final = {
            "summary": "Could not synthesize the final recommendation.",
            "recommendations": [],
            "error": str(error),
        }

    return {
        "query": user_query,
        "candidates": candidates,
        "trend_analysis": trend_analysis,
        "style_analysis": style_analysis,
        "nutrition_analysis": nutrition_analysis,
        "recommendation": final,
    }


run_workflow = run_recommendation_workflow

if __name__ == "__main__":
    print(json.dumps(run_recommendation_workflow("cozy restaurant with handmade noodles"), ensure_ascii=False, indent=2))