import streamlit as st
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
import os
from google import genai

# -----------------------------
# Load env
# -----------------------------
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

client = genai.Client(api_key=api_key)

# -----------------------------
# Load models
# -----------------------------
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

db = Chroma(
    persist_directory="chroma_store",
    embedding_function=embeddings
)

# -----------------------------
# UI
# -----------------------------
st.set_page_config(page_title="AI Recipe Assistant", layout="centered")

st.title("🍳 AI Recipe Assistant")
st.write("Enter ingredients and get recipe suggestions!")

# Chat history
if "history" not in st.session_state:
    st.session_state.history = ""

query = st.text_input("Enter ingredients:")

if st.button("Get Recipe"):

    if query:
        results = db.similarity_search(query, k=5)

        # Re-ranking
        query_ingredients = [i.strip().lower() for i in query.split(",")]

        def score(recipe):
            recipe_ingredients = recipe.metadata.get("ingredients", "").lower()
            return sum(1 for i in query_ingredients if i in recipe_ingredients)

        results = sorted(results, key=score, reverse=True)[:3]

        # Build context
        context = ""
        for res in results:
            meta = res.metadata
            context += f"""
Recipe: {meta.get('name', 'unknown')}
Ingredients: {meta.get('ingredients', '')}
Instructions: {meta.get('instructions', '')}
"""

        prompt = f"""
You are a helpful cooking assistant.

Previous conversation:
{st.session_state.history}

User input:
{query}

Recipes:
{context}

Give:
- Best recipe
- Why it matches
- Steps clearly
- Missing ingredients
"""

        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt
            )

            st.subheader("🤖 AI Response")
            st.write(response.text)

            # Save history
            st.session_state.history += f"\nUser: {query}\nAI: {response.text}\n"

        except Exception as e:
            st.error(f"Error: {e}")