import streamlit as st
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
import os
from google import genai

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
# Page Config
# -----------------------------
st.set_page_config(page_title="AI Recipe Assistant", layout="centered")

st.title("🍳 AI Recipe Assistant")
st.caption("Smart cooking suggestions using AI + your ingredients")

# -----------------------------
# Session State (Chat Memory)
# -----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# -----------------------------
# Clear Chat Button
# -----------------------------
if st.button("🧹 Clear Chat"):
    st.session_state.messages = []

# -----------------------------
# Display Chat Messages
# -----------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# -----------------------------
# Chat Input
# -----------------------------
query = st.chat_input("Enter ingredients (e.g., egg, rice)...")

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
        with st.chat_message("assistant"):
            st.markdown("❌ No recipes found")
        st.session_state.messages.append({"role": "assistant", "content": "No recipes found"})
        st.stop()

    # -----------------------------
    # Re-ranking (Better Accuracy)
    # -----------------------------
    query_ingredients = [i.strip().lower() for i in query.split(",")]

    def score(recipe):
        recipe_ingredients = recipe.metadata.get("ingredients", "").lower()
        return sum(1 for i in query_ingredients if i in recipe_ingredients)

    results = sorted(results, key=score, reverse=True)[:3]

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
    # Chat History (for context)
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

Your task:
1. Suggest the best recipe
2. Explain why it matches in simple words for 1 to 2 sentences
3. Give step-by-step instructions
4. Mention missing ingredients

Keep it friendly and clear.
"""

    # -----------------------------
    # Generate Response
    # -----------------------------
    with st.chat_message("assistant"):
        with st.spinner("Cooking... 🍳"):

            try:
                response = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt
                )

                response_text = response.text

                st.markdown(response_text)

                # Save to chat
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response_text
                })

            except Exception as e:
                error_msg = f"❌ Error: {e}"
                st.markdown(error_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg
                })