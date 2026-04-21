from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
import google.generativeai as genai
import os
import json
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def serve_frontend():
    # Busca el archivo en la carpeta frontend que está un nivel arriba
    index_path = os.path.join(os.path.dirname(__file__), "..", "frontend", "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"status": "online", "message": "Backend listo, pero no se encontró index.html"}

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# Suffix para prompts de imagen educativo
IMAGE_STYLE = "Minimalist children's educational illustration, flat vector art, thick black outlines, pure white background, no shading, high contrast, subject centered, no labels, no text."

PLANIFICACION_PROMPT = """
Eres un experto en pedagogía NEEP (Necesidades Educativas Especiales Permanentes) y diseño instruccional.
Tu misión es diseñar una guía de aprendizaje de 4 páginas altamente visual y estructurada.

Concepto: {concept}
Nivel: {gradeLevel}
Asignatura: {subject}

Genera un JSON con la siguiente estructura exacta para 7 actividades progresivas:

{{
  "learningObjectives": ["objetivo 1", "objetivo 2"],
  "oa": "Asignatura: {subject} | OA: ...",
  "neep": "Identificar y reconocer {concept} mediante estímulos visuales y táctiles.",
  "concept": "{concept}",
  "levels": {{
    "act1_intro": {{
        "title": "LAS PARTES DE {concept}",
        "description": "El/La {concept} es fundamental. Repasa sus partes principales:",
        "items": [
            {{ "name": "PARTE 1", "info": "Descripción simple", "prompt": "Ilustración de PARTE 1" }},
            {{ "name": "PARTE 2", "info": "Descripción simple", "prompt": "Ilustración de PARTE 2" }},
            {{ "name": "PARTE 3", "info": "Descripción simple", "prompt": "Ilustración de PARTE 3" }}
        ]
    }},
    "act2_matching": {{
        "title": "UNIR CON SU FUNCIÓN",
        "description": "Une con una línea cada parte con el objeto o acción representativa.",
        "pairs": [
            {{ "left": "CONCEPTO A", "right": "FUNCIÓN A", "emoji": "🧠" }},
            {{ "left": "CONCEPTO B", "right": "FUNCIÓN B", "emoji": "🛡️" }},
            {{ "left": "CONCEPTO C", "right": "FUNCIÓN C", "emoji": "🍮" }}
        ]
    }},
    "act3_visual_selection": {{
        "title": "IDENTIFICAR EL ELEMENTO",
        "description": "Encierra en un círculo la opción correcta según se indica:",
        "instruction": "Marca la opción que muestra el/la [ELEMENTO CLAVE].",
        "options": [
            {{ "label": "Opción A", "prompt": "Imagen incorrecta/distractor" }},
            {{ "label": "Opción B", "prompt": "Imagen correcta destacada" }}
        ]
    }},
    "act4_word_copy": {{
        "title": "COPIAR LA ORACIÓN",
        "description": "Copia las letras en las cajas de abajo para formar la frase:",
        "phrase": "{concept_upper} ES VIDA"
    }},
    "act5_tracing": {{
        "title": "TRAZAR NOMBRES",
        "description": "Usa tu lápiz para trazar las palabras importantes:",
        "words": [
            {{ "word": "{concept_upper}", "emoji": "🦠" }},
            {{ "word": "APRENDER", "emoji": "📖" }}
        ]
    }},
    "act6_workshop_3d": {{
        "title": "TALLER: MI {concept_upper} EN 3D",
        "description": "¡Vamos a construir! Sigue los pasos usando plasticina u otros materiales:",
        "steps": [
            {{ "step": "1", "name": "LA BASE", "desc": "Haz una forma base con color azul.", "color": "blue" }},
            {{ "step": "2", "name": "EL CENTRO", "desc": "Agrega una bolita roja al centro.", "color": "red" }},
            {{ "step": "3", "name": "EL BORDE", "desc": "Rodea todo con un cordón amarillo.", "color": "yellow" }}
        ]
    }},
    "act7_coloring": {{
        "title": "PINTAR EL MODELO",
        "description": "Pinta el dibujo siguiendo las instrucciones de colores:",
        "instruction": "Pinta de rojo el centro, de azul el borde y de amarillo el fondo."
    }},
    "ticket_salida": {{
        "question": "¿TODAS LAS COSAS RELACIONADAS CON {concept_upper} SON IMPORTANTES?",
        "options": [
            {{ "text": "SÍ", "emoji": "👍", "color": "green" }},
            {{ "text": "NO", "emoji": "👎", "color": "red" }}
        ]
    }}
  }}
}}

IMPORTANTE: Los 'prompt' deben ser descripciones precisas para generación de imágenes (en inglés preferiblemente) agregando siempre el concepto de ilustración educativa.
"""

class GuideRequest(BaseModel):
    concept: str
    gradeLevel: str
    subject: str = "Ciencias Naturales"

@app.post("/generate-guide")
async def generate_guide(request: GuideRequest):
    # Pre-procesar variables para el prompt
    concept_upper = request.concept.upper()
    
    prompt = PLANIFICACION_PROMPT.format(
        concept=request.concept,
        concept_upper=concept_upper,
        gradeLevel=request.gradeLevel,
        subject=request.subject
    )
    
    models = ['gemini-2.0-flash', 'gemini-flash-latest', 'gemini-1.5-pro']
    
    for model_name in models:
        try:
            model = genai.GenerativeModel(model_name)
            response = model.generate_content(prompt)
            text = response.text
            
            # Extract JSON
            if "```json" in text:
                text = text.split("```json")[1].split("```")[0]
            elif "```" in text:
                text = text.split("```")[1].split("```")[0]
            
            return json.loads(text.strip())
        except Exception as e:
            print(f"Error con {model_name}: {e}")
            continue
            
    # Mock data if all fail
    return { "status": "error", "message": "No se pudo generar con IA" }

@app.post("/rethink-activity")
async def rethink_activity(request: dict):
    # Lógica para "repensar" una actividad específica
    block_type = request.get("type")
    current_content = request.get("content")
    user_request = request.get("userRequest")
    
    rethink_prompt = f"""
    Como experto pedagogo, rediseña esta actividad de tipo '{block_type}'.
    Contenido actual: {json.dumps(current_content)}
    Pedido del usuario: "{user_request}"
    Devuelve un JSON con la nueva estructura de la actividad.
    """
    
    try:
        model = genai.GenerativeModel('gemini-2.0-flash')
        response = model.generate_content(rethink_prompt)
        text = response.text
        if "```json" in text: text = text.split("```json")[1].split("```")[0]
        return json.loads(text.strip())
    except:
        return current_content

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
