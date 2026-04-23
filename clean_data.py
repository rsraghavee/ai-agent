import pandas as pd
import ast

# Load dataset
df = pd.read_csv("recipes.csv", encoding="latin-1")

cleaned_data = []

for _, row in df.iterrows():
    try:
        # --- Recipe Name ---
        name = str(row["Recipe_Name"]).strip()

        # --- Ingredients ---
        ingredients_raw = row["Ingredients"]

        if isinstance(ingredients_raw, str):
            try:
                ingredients = ast.literal_eval(ingredients_raw)
                if not isinstance(ingredients, list):
                    ingredients = [ingredients_raw]
            except:
                # fallback if parsing fails
                ingredients = [ingredients_raw]
        else:
            ingredients = []

        # Normalize ingredients
        ingredients = [i.lower().strip() for i in ingredients]

        # --- Instructions ---
        instructions_raw = row["Instructions"]

        if isinstance(instructions_raw, str):
            try:
                instructions = ast.literal_eval(instructions_raw)
                if isinstance(instructions, list):
                    instructions = [step.strip() for step in instructions]
                else:
                    instructions = [instructions_raw.strip()]
            except:
                instructions = [instructions_raw.strip()]
        else:
            instructions = []

        # --- Genre ---
        genre = str(row["Genre"]).lower().strip()

        # Store cleaned data
        cleaned_data.append({
            "name": name,
            "ingredients": ingredients,
            "instructions": instructions,
            "genre": genre
        })

    except Exception as e:
        print("Error:", e)

# Convert to DataFrame
clean_df = pd.DataFrame(cleaned_data)

# Save as JSON
clean_df.to_json("cleaned_recipes.json", orient="records", indent=2)

print("✅ Data cleaning completed. File saved as cleaned_recipes.json")