import os
import json
import cv2
import datetime
import argparse
import numpy as np
from PIL import Image
from google import genai
from google.genai import types
from pydantic import BaseModel
from dotenv import load_dotenv

# Import từ các file local của bạn
from manga_engine import MangaOcrEngine

# 1. Định nghĩa Schema cho Gemini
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
    id: int  # Phải khớp với ID trên ảnh Set-of-Mark
    chunks: list[ChunkDef]
    original_text: str 
    translations: list[TranslationDef]
    is_floating: bool = False

class BatchTranslationResult(BaseModel):
    page_id: str
    bubbles: list[BubbleDef]

# 2. Cấu hình môi trường
load_dotenv(dotenv_path=".env.local.test")
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
MODEL_ID = "gemini-3-flash-preview"
TARGET_LANGS = ["vi", "en"]

def create_som_image(image_path, metadata_list):
    """Vẽ bounding box và ID lên ảnh để làm mỏ neo cho Gemini"""
    img = cv2.imread(image_path)
    for b in metadata_list:
        x, y, w, h = b['box']
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 3)
        label = f"#{b['id']}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), _ = cv2.getTextSize(label, font, 1.2, 3)
        cv2.rectangle(img, (x, y - th - 15), (x + tw + 10, y), (0, 0, 255), -1)
        cv2.putText(img, label, (x + 5, y - 10), font, 1.2, (255, 255, 255), 3)
    return img

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    args = parser.parse_args()

    # --- SETUP OUTPUT DIRECTORY ---
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join("output", timestamp)
    debug_dir = os.path.join(output_dir, "debug")
    os.makedirs(debug_dir, exist_ok=True)

    # --- STEP 1: LOCAL OCR & INPAINTING ---
    print(f"[*] Step 1: Running Local OCR & Inpainting on {args.image}...")
    engine = MangaOcrEngine()
    cleaned_img_pil, local_metadata, mask_pil = engine.process(args.image)
    
    # Lưu ảnh cleaned và ảnh mask (nếu engine có lộ ra mask)
    cleaned_img_pil.save(os.path.join(output_dir, "cleaned_image.jpg"))
    mask_pil.save(os.path.join(output_dir, "mask_pil.jpg"))

    # --- STEP 2: GENERATE SET-OF-MARK IMAGE ---
    print("[*] Step 2: Generating Set-of-Mark image for Gemini...")
    som_cv = create_som_image(args.image, local_metadata)
    som_path = os.path.join(debug_dir, "set_of_mark.jpg")
    cv2.imwrite(som_path, som_cv)

    # --- STEP 3: PREPARE PROMPT & CALL GEMINI ---
    print("[*] Step 3: Sending SoM image and OCR data to Gemini...")
    
    # Rút gọn dữ liệu gửi kèm vào prompt
    ocr_data_for_ai = {str(b['id']): b['original_text'] for b in local_metadata}
    
    prompt = f"""
Analyze the provided manga page. Each text block is marked with a red box and an ID (e.g., #1).
I am providing the Raw OCR text for each ID below:
{json.dumps(ocr_data_for_ai, ensure_ascii=False)}

Tasks:
1. Determine the correct reading order (top-right to bottom-left) and sort the IDs.
2. Refine the Japanese text for each ID (fix OCR errors using visual context).
3. For each ID, perform word chunking (romaji, type) and translate to: {', '.join(TARGET_LANGS)}.
Set page_id to 'page_01'.
"""

    # Upload ảnh SoM để Gemini "nhìn" ID
    som_file = client.files.upload(file=som_path)

    response = client.models.generate_content(
        model=MODEL_ID,
        contents=[prompt, som_file],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=BatchTranslationResult,
        ),
    )
    
    client.files.delete(name=som_file.name)
    result = BatchTranslationResult.model_validate_json(response.text)

    # --- STEP 4: POST-PROCESS & SAVE METADATA ---
    print("[*] Step 4: Formatting and saving final metadata...")
    
    # Map tọa độ gốc từ local_metadata vào kết quả của Gemini dựa trên ID
    local_map = {b['id']: {'box': b['box'], 'is_floating': b.get('is_floating', False)} for b in local_metadata}
    
    final_original = {"page_id": result.page_id, "bubbles": []}
    translations_files = {lang: {"page_id": result.page_id, "bubbles": []} for lang in TARGET_LANGS}

    for b in result.bubbles:
        # File Original
        final_original["bubbles"].append({
            "id": b.id,
            "box": local_map.get(b.id, {}).get('box', [0, 0, 0, 0]),
            "chunks": [c.model_dump() for c in b.chunks],
            "original_text": b.original_text,
            "is_floating": local_map.get(b.id, {}).get('is_floating', False)
        })
        
        # Files Translation
        for lang in TARGET_LANGS:
            t_data = next((t for t in b.translations if t.language == lang), None)
            if t_data:
                translations_files[lang]["bubbles"].append({
                    "id": b.id,
                    "full_translation": t_data.full_translation,
                    "chunk_meanings": [{tc.chunk_id: tc.meaning} for tc in t_data.chunk_meanings]
                })

    # Ghi file
    with open(os.path.join(output_dir, "original_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(final_original, f, ensure_ascii=False, indent=4)
        
    for lang, content in translations_files.items():
        with open(os.path.join(output_dir, f"translation_metadata_{lang}.json"), "w", encoding="utf-8") as f:
            json.dump(content, f, ensure_ascii=False, indent=4)

    print(f"[+] DONE! Results saved in: {output_dir}")

if __name__ == "__main__":
    main()