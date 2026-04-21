import os
import json
from google import genai
from google.genai import types
from pydantic import BaseModel
from dotenv import load_dotenv
import datetime
from PIL import Image

load_dotenv(dotenv_path=".env.local.test")

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

class ChunkDef(BaseModel):
    chunk_id: str
    word: str
    romaji: str
    type: str

class TranslatedChunk(BaseModel):
    chunk_id: str
    meaning: str

class TranslationDef(BaseModel):
    language: str
    full_translation: str
    chunk_meanings: list[TranslatedChunk]

class BubbleDef(BaseModel):
    id: int
    box: list[int]
    chunks: list[ChunkDef]
    original_text: str
    translations: list[TranslationDef]

class BatchTranslationResult(BaseModel):
    page_id: str
    bubbles: list[BubbleDef]

model = "gemini-3-flash-preview"
target_langs = ["vi", "en"]
page_id_input = "page_01"

prompt = f"""
Analyze the provided manga page.
Extract text from bubbles reading from top-right to bottom-left.
For each bubble, extract the bounding box [x_min, y_min, width, height] based on the image pixels.
Extract the original Japanese text.
Split the original text into meaningful chunks, assigning a unique chunk_id (e.g., c1, c2), the romaji, and grammatical type.
Translate the content into the following languages: {', '.join(target_langs)}.
For each translated language, provide the full translation of the bubble and the specific meaning for each chunk_id.
Set the page_id to '{page_id_input}'.
"""

image_path = 'input/DLRAW.TO_0002.jpg'
with Image.open(image_path) as img:
    orig_w, orig_h = img.size

image = client.files.upload(file=image_path)

response = client.models.generate_content(
    model=model,
    contents=[prompt, image],
    config=types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=BatchTranslationResult,
    ),
)

client.files.delete(name=image.name)

result = BatchTranslationResult.model_validate_json(response.text)

timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
output_dir = os.path.join("output", timestamp)
os.makedirs(output_dir, exist_ok=True)

original_metadata = {
    "page_id": result.page_id,
    "bubbles": []
}

scale_x = float(orig_w) / 1000.0
scale_y = float(orig_h) / 1000.0

for b in result.bubbles:
    box_x, box_y, box_w, box_h = b.box
    real_box = [
        int(float(box_x) * scale_x),
        int(float(box_y) * scale_y),
        int(float(box_w) * scale_x),
        int(float(box_h) * scale_y)
    ]

    original_metadata["bubbles"].append({
        "id": b.id,
        "box": real_box,
        "chunks": [c.model_dump() for c in b.chunks],
        "original_text": b.original_text
    })

with open(os.path.join(output_dir, "original_metadata.json"), "w", encoding="utf-8") as f:
    json.dump(original_metadata, f, ensure_ascii=False, indent=4)

for lang in target_langs:
    lang_metadata = {
        "page_id": result.page_id,
        "bubbles": []
    }
    
    for b in result.bubbles:
        lang_trans = next((t for t in b.translations if t.language == lang), None)
        if lang_trans:
            chunk_meanings_list = [{tc.chunk_id: tc.meaning} for tc in lang_trans.chunk_meanings]
            lang_metadata["bubbles"].append({
                "id": b.id,
                "full_translation": lang_trans.full_translation,
                "chunk_meanings": chunk_meanings_list
            })
            
    with open(os.path.join(output_dir, f"translation_metadata_{lang}.json"), "w", encoding="utf-8") as f:
        json.dump(lang_metadata, f, ensure_ascii=False, indent=4)

print("Pipeline execution completed.")