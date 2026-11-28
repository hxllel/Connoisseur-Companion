# ================================
# Import libraries
# ================================

# Standard library
import glob
import json
import os
import re
import shutil
from pathlib import Path

# Third-party library
import numpy as np
import torch
from PIL import Image
from langchain_chroma import Chroma
from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer
from transformers import CLIPModel, CLIPProcessor

print("✅ Environment ready")



# ================================
# Load structured data from Module 1
# ================================

# Rutas relativas al archivo para que el script funcione desde cualquier carpeta.
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DATA_DIR = PROJECT_DIR / "data"

with open(DATA_DIR / "structured_restaurant_data.json", "r", encoding="utf-8") as f:
    restaurants = json.load(f)

with open(DATA_DIR / "augmented_food_recipe.json", "r", encoding="utf-8") as f:
    recipes = json.load(f)

# Ordenar las imágenes por número de receta, no por orden alfabético.
IMAGE_DIR = DATA_DIR / "synthetic-recipe-images" / "synthetic_recipe_images"
image_paths = sorted(
    glob.glob(str(IMAGE_DIR / "*.png")),
    key=lambda path: int(re.search(r"(\d+)", Path(path).stem).group(1)),
)

print(f"✅ Loaded restaurants: {len(restaurants)}")
print(f"✅ Loaded recipes:     {len(recipes)}")
print(f"✅ Found recipe images: {len(image_paths)}")


# ================================
# Initialize embedding models
# ================================

# ---- Text embedding model (384-d) ----
text_model = SentenceTransformer("all-MiniLM-L6-v2")


def embed_texts(texts, batch_size=64):
    return text_model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,  # cosine-ready
    ).astype(np.float32)

print("✅ Text embedder ready")


# ---- Image embedding model (512-d) ----
device = "cpu"
clip_name = "openai/clip-vit-base-patch32"
clip_model = CLIPModel.from_pretrained(clip_name).to(device)
clip_processor = CLIPProcessor.from_pretrained(clip_name, use_fast=True)
clip_model.eval()

@torch.no_grad()
def embed_images(paths, batch_size=16):
    vecs = []
    for i in range(0, len(paths), batch_size):
        batch = paths[i:i+batch_size]
        imgs = [Image.open(p).convert("RGB") for p in batch]
        inputs = clip_processor(images=imgs, return_tensors="pt").to(device)

        image_outputs = clip_model.vision_model(
            pixel_values=inputs["pixel_values"]
        )

        pooled = getattr(image_outputs, "pooler_output", None)
        if pooled is None:
            pooled = image_outputs[1]

        feats = clip_model.visual_projection(pooled)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        vecs.append(feats.cpu().numpy().astype(np.float32))
    return np.vstack(vecs)

print("✅ Image embedder ready")

# ================================
# Build article and image documents
# ================================

# -------- articles --------
article_docs = []

for i, r in enumerate(restaurants):
    name = str(r.get("name", "")).strip()
    if not name:
        continue

    text = (
    f"Restaurant: {name}\n"
    f"Cuisine: {r.get('food_style','')}\n"
    f"Location: {r.get('location','')}"
    )

    # GUARANTEED UNIQUE
    doc_id = f"rest_{i}"

    article_docs.append(
        Document(
            page_content=text.strip(),
            metadata={
                "doc_id": doc_id,
                "cuisine": r.get("food_style"),
                "location": r.get("location"),
                "source": "restaurant",
            },
        )
    )

print("✅ article docs:", len(article_docs))


# -------- images --------
image_docs = []

for i, (p, rec) in enumerate(zip(image_paths, recipes)):
    doc_id = f"img_{i}"

    image_docs.append(
        Document(
            # keeps retrieval results readable
            page_content=rec.get("name", f"recipe image {i}"),
            metadata={
                "doc_id": doc_id,
                "image_path": p,
                "source": "recipe_image",
                "recipe_id": rec.get("id"),
                "cuisine": rec.get("cuisine"),
            },
        )
    )

print("✅ image docs:", len(image_docs))


# ================================
# Construct and Persist Multimodal Vector Indexes
# ================================

# Guardar la base vectorial en la ubicación que utilizan los scripts de recuperación.
DB_DIR = str((Path.home() / "chroma_multimodal").resolve())

if os.path.isdir(DB_DIR):
    shutil.rmtree(DB_DIR)  # Reset vector DB (important for reruns)

# ----- article DB -----
A = embed_texts([d.page_content for d in article_docs])

article_db = Chroma(
    collection_name="restaurant_articles",
    persist_directory=DB_DIR,
)

article_db._collection.upsert(
    ids=[d.metadata["doc_id"] for d in article_docs],
    embeddings=A.tolist(),
    documents=[d.page_content for d in article_docs],
    metadatas=[d.metadata for d in article_docs],
)

print("✅ Article DB ready")


# ----- image DB -----
V = embed_images([d.metadata["image_path"] for d in image_docs])

image_db = Chroma(
    collection_name="food_images",
    persist_directory=DB_DIR,
)

image_db._collection.upsert(
    ids=[d.metadata["doc_id"] for d in image_docs],
    embeddings=V.tolist(),
    documents=[d.page_content for d in image_docs],
    metadatas=[d.metadata for d in image_docs],
)

print("✅ Image DB ready")

# ----- portable vector database file -----
# Además de Chroma, guarda ambas colecciones en un único archivo comprimido.
OUTPUT_FILE = SCRIPT_DIR / "multimodal_vector_db.npz"

np.savez_compressed(
    OUTPUT_FILE,
    article_ids=np.array([d.metadata["doc_id"] for d in article_docs]),
    article_embeddings=A,
    article_documents=np.array([d.page_content for d in article_docs]),
    article_metadatas=np.array(json.dumps([d.metadata for d in article_docs], ensure_ascii=False)),
    image_ids=np.array([d.metadata["doc_id"] for d in image_docs]),
    image_embeddings=V,
    image_documents=np.array([d.page_content for d in image_docs]),
    image_metadatas=np.array(json.dumps([d.metadata for d in image_docs], ensure_ascii=False)),
)

print(f"✅ Vector database saved to file: {OUTPUT_FILE}")
print("🎉 Multimodal Vector Index Construction COMPLETE")

