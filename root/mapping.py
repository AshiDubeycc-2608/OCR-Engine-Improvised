import os
import json
from dotenv import load_dotenv
import google.genai as genai
from google.genai import types

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_TIMEOUT_SECONDS = int(
    os.getenv(
        "GEMINI_TIMEOUT_SECONDS",
        "30"
    )
)

GEMINI_MODEL = "gemini-3.1-flash-lite"

_client = None


class MappingError(Exception):
    """Raised when Gemini mapping or JSON parsing fails."""


def _get_client():
    global _client
    if _client is None:
        if not GEMINI_API_KEY:
            raise MappingError(
                "GEMINI_API_KEY is not set. Add it to your .env file."
            )
        _client = genai.Client(api_key=GEMINI_API_KEY)
    return _client


# =========================================================
# LOAD JSON FILE
# =========================================================

def load_json(json_path):

    with open(
        json_path,
        "r",
        encoding="utf-8"
    ) as f:

        data = json.load(f)

    return data


# =========================================================
# SAVE JSON FILE
# =========================================================

def save_json(data, output_path):

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            data,
            f,
            indent=4,
            ensure_ascii=False
        )


# =========================================================
# REMOVE NULL / EMPTY FIELDS RECURSIVELY
# =========================================================

def remove_empty_fields(data, keep_null_fields=False):

    if isinstance(data, dict):

        cleaned = {}

        for k, v in data.items():

            v = remove_empty_fields(v, keep_null_fields=keep_null_fields)

            if keep_null_fields and v is None:
                cleaned[k] = v
                continue

            if v in [
                None,
                "",
                [],
                {},
                "null",
                "NULL",
                "N/A"
            ]:
                continue

            cleaned[k] = v

        return cleaned

    elif isinstance(data, list):

        cleaned = []

        for item in data:

            item = remove_empty_fields(item, keep_null_fields=keep_null_fields)

            if keep_null_fields and item is None:
                cleaned.append(item)
                continue

            if item in [
                None,
                "",
                [],
                {},
                "null",
                "NULL",
                "N/A"
            ]:
                continue

            cleaned.append(item)

        return cleaned

    return data


# =========================================================
# CREATE GEMINI PROMPT
# =========================================================

def create_mapping_prompt(
    extracted_text,
    boilerplate_json
):

    prompt = f"""
You are an industrial intelligent JSON mapping engine.

Your task:

1. Read the OCR extracted text carefully.
2. Read the boilerplate JSON schema carefully.
3. Map OCR values into the correct JSON fields.
4. Preserve original JSON structure.
5. DO NOT hallucinate fake values.
6. If value not found:
   keep field as null.
7. Return ONLY valid JSON.
8. No markdown.
9. No explanation.
10. Maintain exact schema structure.

OCR TEXT:
------------------------
{extracted_text}

BOILERPLATE JSON:
------------------------
{json.dumps(boilerplate_json, indent=2)}
"""

    return prompt


# =========================================================
# GEMINI JSON MAPPING
# =========================================================

def map_text_to_json(
    extracted_text,
    boilerplate_json
):

    prompt = create_mapping_prompt(
        extracted_text,
        boilerplate_json
    )

    client = _get_client()

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                http_options=types.HttpOptions(
                    timeout=GEMINI_TIMEOUT_SECONDS * 1000
                ),
            ),
        )
    except Exception as exc:
        raise MappingError(f"Gemini API call failed: {exc}") from exc

    if not response or not response.text:
        raise MappingError("Gemini returned an empty response")

    text = response.text.strip()

    text = text.replace(
        "```json",
        ""
    )

    text = text.replace(
        "```",
        ""
    )

    text = text.strip()

    try:

        mapped = json.loads(text)

    except Exception as e:

        print(
            f"[ERROR] Failed Parsing Gemini JSON : {e}"
        )

        print(text)

        raise MappingError(f"Failed to parse Gemini JSON: {e}") from e

    return mapped


# =========================================================
# COMPLETE MAPPING PIPELINE
# =========================================================

def run_mapping_pipeline(
    extracted_text,
    boilerplate_json_path,
    output_json_path
):

    print(
        "\n================================================="
    )

    print(
        "GEMINI JSON MAPPING PIPELINE"
    )

    print(
        "================================================="
    )

    # =====================================================
    # LOAD BOILERPLATE
    # =====================================================

    print(
        "\n[STEP 1] Loading Boilerplate JSON"
    )

    boilerplate = load_json(
        boilerplate_json_path
    )

    print(
        "[INFO] Boilerplate Loaded"
    )

    # =====================================================
    # GEMINI MAPPING
    # =====================================================

    print(
        "\n[STEP 2] Running Gemini Mapping"
    )

    mapped = map_text_to_json(
        extracted_text,
        boilerplate
    )

    print(
        "[INFO] Mapping Completed"
    )

    # =====================================================
    # REMOVE EMPTY FIELDS
    # =====================================================

    print(
        "\n[STEP 3] Removing Empty Fields"
    )

    cleaned = remove_empty_fields(
        mapped,
        keep_null_fields=True,
    )

    # =====================================================
    # SAVE OUTPUT
    # =====================================================

    print(
        "\n[STEP 4] Saving Final JSON"
    )

    save_json(
        cleaned,
        output_json_path
    )

    print(
        f"[INFO] Output Saved : "
        f"{output_json_path}"
    )

    print(
        "\n================================================="
    )

    print(
        "MAPPING FINISHED"
    )

    print(
        "================================================="
    )

    return cleaned


# =========================================================
# OCR RESULT → MAPPING HELPER
# =========================================================

def map_ocr_result(
    ocr_result,
    boilerplate_json_path,
    output_json_path="mapped_output.json"
):

    extracted_text = ocr_result.get(
        "text",
        ""
    )

    if len(extracted_text.strip()) == 0:

        print(
            "[ERROR] Empty OCR Text"
        )

        return None

    return run_mapping_pipeline(
        extracted_text=extracted_text,
        boilerplate_json_path=boilerplate_json_path,
        output_json_path=output_json_path
    )
