# Connoisseur Companion

Chatbot de recomendación de restaurantes basado en **RAG multimodal**, **sistema multiagente** y **MCP (Model Context Protocol)**. Recomienda restaurantes a partir de descripciones, reseñas, ambiente, platillos y fotos de comida, usando una base de datos vectorial (ChromaDB) que combina embeddings de texto e imagen.

> **Nota:** por ahora todos los datos son **ficticios** (un "mapa culinario" sintético de California). Más abajo se describe cómo podría sustituirse por datos reales, por ejemplo de la Ciudad de México.

---

## Características

- **Chat conversacional** con historial, respuestas en Markdown y sugerencias rápidas.
- **RAG multimodal**: recupera candidatos por similitud de texto (MiniLM) y por similitud texto→imagen (CLIP), y fusiona ambos rankings con pesos configurables.
- **Sistema multiagente**: cinco roles especializados (recuperación, tendencias, estilo, nutrición y recomendación final); tres de ellos se ejecutan en paralelo.
- **Servidor MCP** (FastMCP) que expone herramientas y recursos; el host conecta el LLM con esas herramientas mediante un ciclo ReAct (llamadas a herramientas hasta obtener una respuesta final).
- **Búsquedas exactas y semánticas**: por nombre de restaurante, por "vibe"/ambiente, por reseñas o por recuperación vectorial directa.
- **Respuestas fundamentadas**: el asistente solo recomienda restaurantes que aparecen en la salida de las herramientas.
- **Frontend en React** (Vite) con tema claro/oscuro automático.
- **API REST** con FastAPI.
- **Despliegue con Docker Compose** (backend + frontend con nginx).

---

## Arquitectura

```
┌──────────────┐   /api/chat   ┌──────────────────────┐   stdio (MCP)   ┌───────────────────────────┐
│  React (UI)  │ ────────────▶ │  FastAPI  (api.py)   │ ──────────────▶ │  MCP Server (server.py)   │
│  nginx :3000 │ ◀──────────── │  Host MCP + ReAct    │ ◀────────────── │  Tools + Resources        │
└──────────────┘               │  (agent_host.py)     │                 └─────────────┬─────────────┘
                               │  OpenAI gpt-4o-mini  │                               │
                               └──────────────────────┘                               ▼
                                                                ┌──────────────────────────────────────┐
                                                                │ Multi-agent workflow                 │
                                                                │  RAG Retriever ─▶ Trend Analyst  ┐   │
                                                                │                ─▶ Style Expert   ├─▶ │ Recommendation
                                                                │                ─▶ Nutrition Exp. ┘   │ Expert
                                                                └──────────────────┬───────────────────┘
                                                                                   ▼
                                                                ┌──────────────────────────────────────┐
                                                                │ ChromaDB (~/chroma_multimodal)       │
                                                                │  restaurant_articles  (MiniLM, 384d) │
                                                                │  food_images          (CLIP, 512d)   │
                                                                └──────────────────────────────────────┘
```

### Flujo de una consulta

1. El usuario escribe en la interfaz React; se envía `POST /api/chat` con el mensaje y el historial.
2. `agent_host.py` lanza el servidor MCP por stdio, descubre sus herramientas y se las pasa al LLM (`gpt-4o-mini`) como *function tools*.
3. El LLM decide qué herramientas llamar (ciclo ReAct, máx. 10 iteraciones). Para recomendaciones usa `recommend_restaurants`, que ejecuta el flujo multiagente.
4. El flujo multiagente recupera candidatos de ChromaDB (fusión texto + imagen), los analiza en paralelo y sintetiza una recomendación en JSON.
5. El LLM redacta la respuesta final basándose en la salida de las herramientas.

---

## Herramientas MCP

Definidas en [`MCP_Server/server.py`](MCP_Server/server.py):

| Tipo | Nombre | Descripción |
|---|---|---|
| Tool | `get_restaurant_info(restaurant_name)` | Búsqueda por nombre en los datos estructurados (cocina, rating, precio, platillos). |
| Tool | `recommend_by_vibe(vibe)` | Busca por ambiente en etiquetas estructuradas y en el texto original. |
| Tool | `get_review(restaurant_name)` | Devuelve la reseña de un restaurante (texto, rating, descripción de la imagen, fecha). |
| Tool | `retrieve_multimodal(query, k)` | Recuperación vectorial directa con fusión texto + imagen. |
| Tool | `recommend_restaurants(query)` | Ejecuta el flujo multiagente completo. |
| Resource | `culinary-map://california` | Texto completo del mapa culinario. |

## Agentes

Definidos en [`agents/multi_agent_recomendation.py`](agents/multi_agent_recomendation.py):

| Agente | Función |
|---|---|
| RAG Retriever | Recupera los 10 mejores candidatos (`fuse_rank`, pesos texto 0.6 / imagen 0.4). |
| Food Trend Analyst | Identifica 3–5 tendencias gastronómicas presentes en los candidatos. |
| Food Style Expert | Analiza cocina, sabores, ambiente y presentación. |
| Nutrition Expert | Resume consideraciones dietéticas sin inventar datos. |
| Recommendation Expert | Sintetiza hasta 5 recomendaciones con razonamiento y puntuación. |

Los agentes de tendencias, estilo y nutrición corren en paralelo (`ThreadPoolExecutor`).

---

## Datos

Todos los datos están en [`data/`](data/) y son sintéticos:

| Archivo | Contenido |
|---|---|
| `California-Culinary-Map.txt` | Texto libre con descripciones de restaurantes. |
| `structured_restaurant_data.json` | 210 restaurantes estructurados: `name`, `location`, `type`, `food_style`, `rating`, `price_range`, `signatures`, `vibe`, `environment`, `shortcomings`, `itemId`. |
| `Synthetic-User-Reviews.json` / `augmented_user_review.json` | Reseñas de usuarios; la versión aumentada incluye `image_captions` generadas por un modelo de visión. |
| `Recipes.json` / `augmented_food_recipe.json` | 109 recetas; la versión aumentada incluye `image_description`. |
| `synthetic-recipe-images/` | 109 imágenes de platillos. |

### Pipeline de preparación

| Paso | Script | Qué hace |
|---|---|---|
| 1 | [`preprocess_data/structure_data_1st_step.py`](preprocess_data/structure_data_1st_step.py) | Convierte el texto libre en JSON estructurado con `gpt-4o-mini`, con validación y auto-reparación del JSON. |
| 2 | [`preprocess_data/multimodal_data_2nd_step.py`](preprocess_data/multimodal_data_2nd_step.py) | Genera descripciones de imágenes de recetas y reseñas con un modelo de visión. |
| 3 | [`vector_database/multimodal_vector_db.py`](vector_database/multimodal_vector_db.py) | Calcula embeddings (MiniLM para texto, CLIP para imágenes), crea las colecciones de ChromaDB en `~/chroma_multimodal` y exporta una copia portable en `multimodal_vector_db.npz`. |
| — | [`retrieve_information/multimodal_similarity_fusion.py`](retrieve_information/multimodal_similarity_fusion.py) | Funciones de recuperación y fusión (`retrieve_articles`, `retrieve_images_by_text`, `fuse_rank`). |

---

## Estructura del proyecto

```
.
├── MCP_Server/
│   ├── agent_host.py        # Host MCP: ciclo ReAct LLM ↔ herramientas
│   ├── api.py               # API FastAPI (/api/chat, /api/health)
│   ├── server.py            # Servidor MCP (tools + resources)
│   └── client.py            # Cliente MCP de demostración (sampling, roots)
├── agents/
│   └── multi_agent_recomendation.py
├── retrieve_information/
│   └── multimodal_similarity_fusion.py
├── vector_database/
│   ├── multimodal_vector_db.py
│   └── multimodal_vector_db.npz
├── preprocess_data/
├── data/
├── frontend/                # React + Vite
│   ├── src/ (App.jsx, api.js, App.css, main.jsx)
│   ├── nginx.conf
│   └── Dockerfile
├── Dockerfile               # Backend
├── docker-compose.yml
├── requirements.txt         # Dependencias del backend (CPU)
└── librerias.txt            # Freeze completo del entorno de desarrollo
```

---

## Tecnologías

- **LLM:** OpenAI `gpt-4o-mini`
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (texto), `openai/clip-vit-base-patch32` (imagen)
- **Base vectorial:** ChromaDB vía `langchain-chroma`
- **Protocolo de herramientas:** MCP con FastMCP
- **Backend:** Python 3.13, FastAPI, Uvicorn
- **Frontend:** React 19, Vite, react-markdown
- **Infraestructura:** Docker, Docker Compose, nginx

---

## Requisitos

- Una API key de OpenAI.
- La base vectorial construida en `~/chroma_multimodal` (ver "Construir la base vectorial").
- Para Docker: Docker y Docker Compose.
- Para desarrollo local: Python 3.13 y Node.js 20+.

Crea un archivo `.env` en la raíz del proyecto:

```env
OPENAI_API_KEY=sk-...
```

### Construir la base vectorial

Solo es necesario la primera vez (o cuando cambien los datos):

```bash
python vector_database/multimodal_vector_db.py
```

---

## Ejecución con Docker (recomendado)

```bash
docker compose up -d --build
```

- Interfaz: http://localhost:3000
- API: http://localhost:8000/api/health

El compose monta `~/chroma_multimodal` dentro del backend (se puede cambiar con la variable `CHROMA_DIR`) y guarda los modelos de Hugging Face en el volumen `hf_cache`, así que la primera consulta tarda más porque descarga CLIP y MiniLM.

Para detenerlo:

```bash
docker compose down
```

## Ejecución local (desarrollo)

Backend:

```bash
pip install -r requirements.txt
```

```bash
cd MCP_Server && uvicorn api:app --reload --port 8000
```

Frontend (en otra terminal; Vite redirige `/api` al puerto 8000):

```bash
cd frontend && npm install && npm run dev
```

Abre http://localhost:5173.

### Probar el servidor MCP sin interfaz

```bash
cd MCP_Server && python client.py
```

---

## API

### `POST /api/chat`

```json
{
  "message": "Find a romantic restaurant with ocean views",
  "history": [
    { "role": "user", "content": "..." },
    { "role": "assistant", "content": "..." }
  ]
}
```

Respuesta:

```json
{ "reply": "..." }
```

### `GET /api/health`

```json
{ "status": "ok" }
```

---

## Ejemplos de consultas

- "Find me some moody restaurants"
- "Tell me about The Gilded Artichoke"
- "Find a zen dining experience in Little Tokyo"
- "Cozy restaurant with handmade noodles"
- "Romantic place with ocean views and seafood"

---

## Limitaciones conocidas

- **Datos ficticios**: los restaurantes, reseñas e imágenes son sintéticos.
- **Latencia**: cada mensaje lanza un proceso nuevo del servidor MCP, que vuelve a cargar los modelos de embeddings; una respuesta suele tardar 15–30 s o más. Mantener el servidor MCP vivo entre peticiones lo reduciría mucho.
- **Ruta fija de ChromaDB**: los scripts usan `~/chroma_multimodal`.
- **Sin autenticación** en la API.

---

## Hoja de ruta: datos reales (p. ej. Ciudad de México)

Es posible sustituir los datos ficticios por restaurantes reales manteniendo la misma estructura:

| Fuente | Aporta | Costo |
|---|---|---|
| DENUE (INEGI) | Catálogo oficial de establecimientos: nombre, dirección, coordenadas, alcaldía, giro | Gratis (API oficial) |
| OpenStreetMap (Overpass API) | Restaurantes con tipo de cocina, horarios y sitio web | Gratis |
| Google Places API (New) | Rating, nivel de precio, hasta 5 reseñas, fotos, resumen editorial y atributos | De pago por consulta |
| Foursquare Places / TripAdvisor Content API | Tips, fotos y reseñas parciales | Plan gratuito limitado o requiere aprobación |

Pipeline propuesto:

1. **Catálogo base** desde DENUE u OSM, filtrado por alcaldía o colonia.
2. **Enriquecimiento** con Google Places (rating, precio, reseñas, fotos).
3. **Estructuración con LLM** reutilizando el paso 1 para generar `vibe`, `environment`, `signatures`, `shortcomings`, etc., a partir de reseñas reales.
4. **Fotos**: descarga, descripción con modelo de visión y embeddings CLIP.
5. **Reconstrucción de ChromaDB** con las mismas colecciones, usando colonia/alcaldía como `location`.
6. **Nuevas herramientas MCP** opcionales: búsqueda por cercanía, "abierto ahora", filtros por alcaldía.

Consideraciones: usar las APIs oficiales en lugar de hacer scraping (Google Maps y TripAdvisor lo prohíben en sus términos), respetar las reglas de almacenamiento de cada proveedor (Google permite guardar el `place_id` indefinidamente, pero el resto del contenido debe refrescarse) y atribuir las reseñas a sus autores.
