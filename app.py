from flask import Flask, request, jsonify
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import json
import os

app = Flask(_name_)

# Cargar el modelo y el tokenizador
model_path = "./seren_model"
try:
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float32)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
except Exception as e:
    print(f"Error loading model or tokenizer: {e}")
    raise

# Archivo para guardar interacciones
DATA_FILE = "user_interactions.jsonl"

@app.route("/ask", methods=["POST"])
def ask():
    try:
        data = request.get_json()
        question = data.get("question", "")
        feedback = data.get("feedback", "")  # Retroalimentación opcional
        if not question:
            return jsonify({"error": "No question provided"}), 400

        # Generar respuesta
        prompt = f"Pregunta sobre Blender: {question}\nRespuesta clara y concisa en español:"
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]

        outputs = model.generate(
            input_ids,
            attention_mask=attention_mask,
            max_length=150,
            num_return_sequences=1,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            no_repeat_ngram_size=3,
            min_length=20
        )
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        response = response.replace(prompt, "").strip()

        # Guardar interacción
        interaction = {
            "question": question,
            "response": response,
            "feedback": feedback
        }
        with open(DATA_FILE, "a") as f:
            f.write(json.dumps(interaction) + "\n")

        return jsonify({"answer": response})
    except Exception as e:
        return jsonify({"error": f"Error generating response: {str(e)}"}), 500

@app.route("/feedback", methods=["POST"])
def feedback():
    try:
        data = request.get_json()
        question = data.get("question", "")
        response = data.get("response", "")
        feedback = data.get("feedback", "")
        if not question or not response or not feedback:
            return jsonify({"error": "Missing question, response, or feedback"}), 400

        # Guardar retroalimentación
        interaction = {
            "question": question,
            "response": response,
            "feedback": feedback
        }
        with open(DATA_FILE, "a") as f:
            f.write(json.dumps(interaction) + "\n")

        return jsonify({"message": "Feedback received"})
    except Exception as e:
        return jsonify({"error": f"Error saving feedback: {str(e)}"}), 500

if _name_ == "_main_":
    app.run(host="0.0.0.0", port=8000)  # Hugging Face usa puerto 8000