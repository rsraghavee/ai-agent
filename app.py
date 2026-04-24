import streamlit as st
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
import os
from google import genai
import time

# -----------------------------
# Load environment variables
# -----------------------------
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    st.error("❌ GOOGLE_API_KEY not found in .env file")
    st.stop()

# -----------------------------
# Gemini Client
# -----------------------------
client = genai.Client(api_key=api_key)

# -----------------------------
# Load Embeddings + DB
# -----------------------------
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

db = Chroma(
    persist_directory="chroma_store",
    embedding_function=embeddings
)

# -----------------------------
# UI Setup
# -----------------------------
st.set_page_config(page_title="AI Recipe Assistant", layout="centered")

st.title("🍳 AI Recipe Assistant")
st.caption("Smart cooking suggestions using AI + your ingredients")

# -----------------------------
# Session State
# -----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# -----------------------------
# Clear Chat
# -----------------------------
if st.button("🧹 Clear Chat"):
    st.session_state.messages = []

# -----------------------------
# Display Chat
# -----------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# -----------------------------
# Input
# -----------------------------
query = st.chat_input("Enter ingredients or request...")

# -----------------------------
# Process Query
# -----------------------------
if query:

    # Show user message
    st.session_state.messages.append({"role": "user", "content": query})

    with st.chat_message("user"):
        st.markdown(query)

    # -----------------------------
    # Retrieve Recipes
    # -----------------------------
    results = db.similarity_search(query, k=5)

    if not results:
        msg = "❌ No recipes found"
        with st.chat_message("assistant"):
            st.markdown(msg)
        st.session_state.messages.append({"role": "assistant", "content": msg})
        st.stop()

    # -----------------------------
    # Filter: Avoid oven recipes
    # -----------------------------
    if "no oven" in query.lower() or "without oven" in query.lower():
        results = [
            r for r in results
            if "oven" not in r.metadata.get("instructions", "").lower()
        ]

    # -----------------------------
    # Improved Scoring
    # -----------------------------
    query_ingredients = [i.strip().lower() for i in query.split(",")]

    def score(recipe):
        recipe_ingreds = set(recipe.metadata.get("ingredients", "").lower().split(", "))
        user_ingreds = set(query_ingredients)

        matches = user_ingreds.intersection(recipe_ingreds)
        missing_user = user_ingreds - recipe_ingreds
        extra_recipe = recipe_ingreds - user_ingreds

        return (
            len(matches) * 5
            - len(missing_user) * 4
            - len(extra_recipe) * 1
        )

    results = sorted(results, key=score, reverse=True)[:3]

    # -----------------------------
    # Debug Expander
    # -----------------------------
    with st.expander("🔍 See Retrieved Recipes (Debug)"):
        for r in results:
            st.write(r.metadata)

    # -----------------------------
    # Build Context
    # -----------------------------
    context = ""
    for res in results:
        meta = res.metadata
        context += f"""
Recipe: {meta.get('name', 'unknown')}
Ingredients: {meta.get('ingredients', '')}
Instructions: {meta.get('instructions', '')}
"""

    # -----------------------------
    # Chat History
    # -----------------------------
    history_text = ""
    for msg in st.session_state.messages:
        history_text += f"{msg['role']}: {msg['content']}\n"

    # -----------------------------
    # Prompt
    # -----------------------------
    prompt = f"""
You are a helpful cooking assistant.

Conversation:
{history_text}

User input:
{query}

Recipes:
{context}

IMPORTANT:
- Understand user intent (ingredients, dessert, time, etc.)
- If user says no oven → avoid baked recipes
- Prefer recipes using most ingredients
- If not all ingredients can be used, explain clearly
- Suggest quick recipes if time is mentioned
- If input is unclear, guide user politely.

Your task:
1. Suggest best recipe
2. Explain briefly (1-2 lines)
3. Give clear step-by-step instructions
4. Mention missing ingredients
5. Suggest how to use leftover ingredients

If input is unclear, guide user politely.

Keep it friendly and clear.
"""

    # -----------------------------
    # Gemini Call with Retry
    # -----------------------------
    with st.chat_message("assistant"):
        with st.spinner("Cooking... 🍳"):

            response = None
            for _ in range(3):
                try:
                    response = client.models.generate_content(
                        model="gemini-flash-latest",
                        contents=prompt
                    )
                    break
                except Exception:
                    time.sleep(2)

            if response is None:
                msg = "⚠️ Server is busy. Please try again in a few seconds."
                st.markdown(msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": msg
                })
            else:
                text = response.text
                st.markdown(text)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": text
                })