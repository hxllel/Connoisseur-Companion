# Libraries to import to create our MCP server and handle data loading
from fastmcp import FastMCP
from pathlib import Path
import json
import sys
ruta_raiz = Path(__file__).resolve().parent.parent
sys.path.append(str(ruta_raiz))
import retrieve_information.multimodal_similarity_fusion as fusion
# Initializing our MCP server instance
mcp = FastMCP("Connoisseur-Server")

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
AGENTS_DIR = PROJECT_DIR / "agents"

CULINARY_MAP_PATH = DATA_DIR / "California-Culinary-Map.txt"
RESTAURANT_DATA_PATH = DATA_DIR / "structured_restaurant_data.json"
REVIEW_DATA_PATH = DATA_DIR / "augmented_user_review.json"

if str(AGENTS_DIR) not in sys.path:
    sys.path.insert(0, str(AGENTS_DIR))

# Helper functions
def load_restaurant_data() -> list[dict]:
    """Load the structured restaurant data produced in Module 1."""
    with open(RESTAURANT_DATA_PATH, "r", encoding="utf-8") as file:
        return json.load(file)

def load_review_data() -> list[dict]:
    """Load the augmented user reviews produced in Module 1."""
    with open(REVIEW_DATA_PATH, "r", encoding="utf-8") as file:
        return json.load(file)

# MCP Resource - Exposing the Raw Culinary Map data
@mcp.resource("culinary-map://california")
def get_culinary_map() -> str:
    """The full raw California Culinary Map text from Module 1.
    Contains detailed descriptions of 100+ restaurants across California
    including their vibes, cuisines, ratings, and price ranges."""
    return CULINARY_MAP_PATH.read_text(encoding="utf-8")


# TOOL 1 — Get Restaurant Info (Structured Search)
@mcp.tool()
def get_restaurant_info(restaurant_name: str) -> str:
    """Search for a restaurant by name and return its structured details
    including cuisine, rating, price range, and signature dish."""
    restaurants = load_restaurant_data()
    query = restaurant_name.lower().strip()

    # Finding restuarants that match the query in the structured JSON data
    matches = []
    for restaurant in restaurants:
        name = restaurant["name"].lower()
        if query in name or name in query:
            matches.append(restaurant)

    # Return a not found message if no matches are found
    if not matches:
        return json.dumps(
            {
                "status": "not_found",
                "message": f"No restaurant found matching '{restaurant_name}'.",
                "suggestion": "Try a partial name like 'Iron' or 'Sakura'.",
            },
            ensure_ascii=False,
            indent=2,
        )

    return json.dumps(
        {"status": "found", "count": len(matches), "results": matches},
        ensure_ascii=False,
        indent=2,
    )


# TOOL 2 — Recommend by Vibe (Semantic Search)
@mcp.tool()
def recommend_by_vibe(vibe: str) -> str:
    """Find restaurants that match a given vibe or atmosphere keyword.
    Searches both structured vibe tags and raw text descriptions.
    Examples of vibe keywords: "moody", "sun-drenched", "romantic"""
    restaurants = load_restaurant_data()
    vibe_lower = vibe.lower().strip()

    # Pass 1: Search structured vibe tags in JSON
    structured_matches = []
    for restaurant in restaurants:
        vibes = str(restaurant.get("vibe", "")).lower()
        environment = str(restaurant.get("environment", "")).lower()
        if vibe_lower in vibes or vibe_lower in environment:
            structured_matches.append(
                {
                    "name": restaurant.get("name"),
                    "location": restaurant.get("location"),
                    "cuisine": restaurant.get("food_style"),
                    "rating": restaurant.get("rating"),
                    "vibe": restaurant.get("vibe"),
                    "price_range": restaurant.get("price_range"),
                }
            )

    # Pass 2: Search the raw text for additional matches 
    paragraphs = CULINARY_MAP_PATH.read_text(encoding="utf-8").split("\n\n")
    text_excerpts = []
    for para in paragraphs:
        if vibe_lower in para.lower() and para.strip():
            text_excerpts.append(para.strip()[:300])

    return json.dumps(
        {
            "vibe_searched": vibe,
            "structured_matches": structured_matches,
            "raw_text_excerpts": text_excerpts[:5],
        },
        ensure_ascii=False,
        indent=2,
    )


# TOOL 3 — Get Review (Returns Review Data)
@mcp.tool()
def get_review(restaurant_name: str) -> str:
    """Retrieve the full review for a restaurant."""
    restaurants = load_restaurant_data()
    query = restaurant_name.lower().strip()
    restaurant = next(
        (
            item
            for item in restaurants
            if query in item.get("name", "").lower()
        ),
        None,
    )

    if restaurant is None:
        return json.dumps(
            {"status": "not_found", "message": "Restaurant not found."},
            ensure_ascii=False,
            indent=2,
        )

    matching_review = next(
        (
            review
            for review in load_review_data()
            if str(review.get("itemId")) == str(restaurant.get("itemId"))
        ),
        None,
    )

    if matching_review is None:
        return json.dumps(
            {"status": "not_found", "message": "No matching review found."},
            ensure_ascii=False,
            indent=2,
        )

    return json.dumps(
        {
            "status": "found",
            "restaurant": restaurant.get("name"),
            "reviewer": matching_review.get("userId"),
            "rating": matching_review.get("rating"),
            "review_text": matching_review.get("text"),
            "image_description": (
                matching_review.get("image_captions", ["N/A"])[0]
                if matching_review.get("image_captions")
                else "N/A"
            ),
            "visit_date": matching_review.get("date"),
        },
        ensure_ascii=False,
        indent=2,
    )


@mcp.tool()
def retrieve_multimodal(query: str, k: int = 8) -> str:
    """Retrieve relevant restaurant and recipe candidates using the existing ChromaDB fusion methods."""
    retrieval_dir = PROJECT_DIR / "retrieve_information"
    if str(retrieval_dir) not in sys.path:
        sys.path.insert(0, str(retrieval_dir))

    

    rows = fusion.fuse_rank(
        query,
        k_text=k,
        k_img=k,
        w_text=0.6,
        w_img=0.4,
        top_n=k,
    )
    return json.dumps(rows, ensure_ascii=False, indent=2)


@mcp.tool()
def recommend_restaurants(query: str) -> str:
    """Run the multi-agent workflow to retrieve candidates and synthesize restaurant recommendations."""
    from multi_agent_recomendation import run_recommendation_workflow

    return json.dumps(
        run_recommendation_workflow(query),
        ensure_ascii=False,
        indent=2,
    )


# Run the Server
if __name__ == "__main__":
    mcp.run()
