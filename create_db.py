import json
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# Load cleaned data
with open("cleaned_recipes.json", "r", encoding="utf-8") as f:
    data = json.load(f)

documents = []
metadatas = []

for item in data:
    # --- Handle empty fields safely ---
    ingredients = item.get("ingredients", [])
    instructions = item.get("instructions", [])

    if not ingredients:
        ingredients = ["unknown"]

    if not instructions:
        instructions = ["no instructions"]

    # --- Create text for embedding ---
    text = f"""
    Recipe: {item.get('name', 'unknown')}
    Ingredients: {", ".join(ingredients)}
    Genre: {item.get('genre', 'unknown')}
    """

    documents.append(text.strip())

    # --- Store metadata (IMPORTANT: no lists, only strings) ---
    metadatas.append({
        "name": item.get("name", "unknown"),
        "ingredients": ", ".join(ingredients),
        "instructions": " ".join(instructions),
        "genre": item.get("genre", "unknown")
    })

# --- Load FREE embedding model ---
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

# --- Create vector database ---
db = Chroma.from_texts(
    texts=documents,
    embedding=embeddings,
    metadatas=metadatas,
    persist_directory="chroma_store"
)

# --- Save database ---
db.persist()

print("✅ Vector database created successfully (ChromaDB + HuggingFace)")