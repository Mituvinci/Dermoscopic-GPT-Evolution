"""
Gemini API calling for dermoscopic image classification
- Zero-shot and few-shot (with image exemplars)
- Enforces JSON output via response schema
- Saves per-image JSON (or .txt on parse fail) and a rolling CSV
Run:
  python API_calling_v_0.1_gemini.py \
    --model gemini-1.5-pro \
    --k 1 --rep 1 --max_tokens 4000 --prompt_version v2.3 \
    --directory ./result_gemini-1_5-pro
"""

import os, re, io, json, time, random, argparse, base64
import pandas as pd
from typing import List, Tuple

# Google Gemini SDK
import google.generativeai as genai
from PIL import Image

# ----------------------------
# Helpers
# ----------------------------
def make_dir(path: str):
    os.makedirs(path, exist_ok=True)

def load_bytes(image_path: str) -> bytes:
    with open(image_path, "rb") as f:
        return f.read()

def pil_open(image_path: str) -> Image.Image:
    # Pillow object also works as input part to Gemini
    return Image.open(image_path)

def create_image_parts_for_gemini(image_list: List[str]):
    """
    Gemini accepts PIL.Image or raw bytes dicts.
    We'll use PIL for convenience/robustness.
    """
    return [pil_open(p) for p in image_list]

def random_pick(bn_folder: str, mm_folder: str, query_image: str, k: int) -> Tuple[List[str], List[str]]:
    qname = os.path.basename(query_image)
    bn_images = [os.path.join(bn_folder, x) for x in os.listdir(bn_folder) if x != qname]
    mm_images = [os.path.join(mm_folder, x) for x in os.listdir(mm_folder) if x != qname]
    return random.sample(bn_images, k), random.sample(mm_images, k)

def load_similarity_matrix(file_path: str):
    with open(file_path, "r", encoding="utf-8") as jf:
        return json.load(jf)

def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=4, ensure_ascii=False)

# ----------------------------
# Gemini Model Factory
# ----------------------------
def build_gemini_model(
    api_key: str,
    model_name: str,
    system_prompt: str,
    max_output_tokens: int,
    temperature: float
):
    """
    Enforce strict JSON via response schema.
    """
    genai.configure(api_key=api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))

    # JSON schema: match your expected output shape
    response_schema = {
        "type": "object",
        "properties": {
            "thoughts": {"type": "string"},
            "answer":  {"type": "string", "enum": ["Melanoma", "Benign"]}
        },
        "required": ["thoughts", "answer"]
    }

    generation_config = {
        "temperature": float(temperature),
        "max_output_tokens": int(max_output_tokens),
        "response_mime_type": "application/json",
        "response_schema": response_schema,
    }

    model = genai.GenerativeModel(
        model_name=model_name,
        system_instruction=system_prompt,
        generation_config=generation_config,
    )
    return model

# ----------------------------
# Prompts (mirrors your OpenAI file)
# ----------------------------
SYSTEM_PROMPT = """

Act as a dermatologist, you are taking a quiz to refresh your knowledge. The quiz is to predict "Melanoma" or "Benign" from a dermoscopic image.

Please follow these guidelines:

- NEVER refuse to answer.

- Only output in the following JSON format:

{

"thoughts": "Explain your findings based on your analysis”,

"answer": "Melanoma" or "Benign"

}

Do not add anything else.

Do not surround the JSON with markdown (```).
"""

ZEROSHOT_USER_PROMPT = """
The dermoscopic image indicates either “Melanoma” or “Benign”.

Please think step by step:

Firstly, think carefully about what you know in melanoma and benign cases and how to distinguish them.

Secondly, look at the image, retrieve relevant information from the image, and use your best knowledge to select either “Melanoma” or “Benign”.

Lastly, generate your output in the required JSON format:

{

"thoughts": "Explain your findings based on your analysis”,

"answer": "Melanoma" or "Benign"

}

Please note that this quiz is intended solely for training purposes and does not constitute a real diagnosis. By participating in this exercise, you assume no liability.

Here is the dermoscopic image:
"""

def fewshot_user_prompts(k: int) -> List[str]:
    return [f"""
    The dermoscopic image indicates either “Melanoma” or “Benign”.
    To help you find the correct answer, we additionally provide you with some reference images. The label of each reference image is shown at the top as either "Melanoma" or "Benign".
          Here are {k} reference image{'s' if k > 1 else ''} for the "Benign" group:
            """,
            f"""
            Here are {k} reference image{'s' if k > 1 else ''} for the "Melanoma" group:
            """,
            """
    Please think step by step:
    Firstly, compare the query image to each reference image. Identify the most similar reference.
    Secondly, predict the query image as "Melanoma" or "Benign" based on the label of the identified reference.
    Lastly, generate your output in the required JSON format:
    {
    "thoughts": "Explain your findings based on your analysis”,
    "answer": "Melanoma" or "Benign"
    }
    Please note that this quiz is intended solely for training purposes and does not constitute a real diagnosis. By participating in this exercise, you assume no liability.
    Here is the dermoscopic image:
    """
    ]

# ----------------------------
# Core Calls
# ----------------------------
def gemini_generate(model, parts):
    """
    parts: list of text/images (PIL) in sequence
    Returns (json_obj, total_tokens)
    """
    resp = model.generate_content(parts)
    # With response_mime_type=application/json + schema, resp.text is valid JSON
    txt = resp.text
    data = json.loads(txt)
    usage = getattr(resp, "usage_metadata", None)
    total_tokens = (usage.total_token_count if usage else None)
    return data, total_tokens, txt  # also return raw for debug logging

def zeroshot(
    gemini_model,
    user_prompt: str,
    query_image_path: str,
    save_dir: str,
    max_retries: int = 5
):
    retries, last_raw = 0, None
    while retries < max_retries:
        try:
            parts = [user_prompt, pil_open(query_image_path)]
            data, tokens, raw = gemini_generate(gemini_model, parts)
            last_raw = raw
            classification = data.get("answer", "Error")
            if classification in ("Melanoma", "Benign"):
                out_path = os.path.join(save_dir, os.path.basename(query_image_path).replace(".jpg", ".json"))
                save_json(data, out_path)
                return data, classification, retries, (tokens or 0)
        except Exception as e:
            # Save the raw response if available for debugging
            img_name = os.path.basename(query_image_path)
            err_path = os.path.join(save_dir, img_name.replace(".jpg", ".txt"))
            with open(err_path, "w", encoding="utf-8") as f:
                f.write(f"Error: {str(e)}\n")
                if last_raw:
                    f.write(f"\nRaw:\n{last_raw}\n")

        retries += 1
        time.sleep(1)

    # Last fallback
    classification = "Error"
    return {"error": "max_retries_exceeded"}, classification, retries, 0

def few_shot(
    gemini_model,
    user_prompts: List[str],
    bn_examples: List[str],
    mm_examples: List[str],
    query_image_path: str,
    save_dir: str,
    max_retries: int = 5
):
    retries, last_raw = 0, None
    while retries < max_retries:
        try:
            # Build prompt sequence: text -> benign images -> text -> melanoma images -> text -> query image
            parts = [user_prompts[0]] + create_image_parts_for_gemini(bn_examples) \
                  + [user_prompts[1]] + create_image_parts_for_gemini(mm_examples) \
                  + [user_prompts[2], pil_open(query_image_path)]

            data, tokens, raw = gemini_generate(gemini_model, parts)
            last_raw = raw
            classification = data.get("answer", "Error")
            if classification in ("Melanoma", "Benign"):
                out = dict(data)  # copy
                # (Optional) persist which exemplars were used
                out["bn_examples"] = [os.path.basename(x) for x in bn_examples]
                out["mm_examples"] = [os.path.basename(x) for x in mm_examples]
                out_path = os.path.join(save_dir, os.path.basename(query_image_path).replace(".jpg", ".json"))
                save_json(out, out_path)
                return data, classification, retries, (tokens or 0)

        except Exception as e:
            img_name = os.path.basename(query_image_path)
            err_path = os.path.join(save_dir, img_name.replace(".jpg", ".txt"))
            with open(err_path, "w", encoding="utf-8") as f:
                f.write(f"Error: {str(e)}\n")
                if last_raw:
                    f.write(f"\nRaw:\n{last_raw}\n")

        retries += 1
        time.sleep(1)

    return {"error": "max_retries_exceeded"}, "Error", retries, 0

# ----------------------------
# CLI + Main
# ----------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Image Classification with Google Gemini 1.5")
    parser.add_argument('--model', type=str, default='gemini-1.5-pro', help='Gemini model (e.g., gemini-1.5-pro, gemini-1.5-flash)')
    parser.add_argument('--gemini_key', type=str, default=None, help='Gemini API key (or set GEMINI_API_KEY env var)')
    parser.add_argument('--max_tokens', type=int, default=300, help='Max output tokens')
    parser.add_argument('--temperature', type=float, default=0.0, help='Sampling temperature')
    parser.add_argument('--batch', type=int, default=10, help='CSV write batch size')
    parser.add_argument('--k', type=int, default=1, help='Few-shot k (0 = zero-shot)')
    parser.add_argument('--knn', type=bool, default=False, help='Use KNN exemplar selection (expects similarity JSONs)')
    parser.add_argument('--rep', type=int, default=1, help='Replication id (for directory layout only)')
    parser.add_argument('--process', nargs='+', default=None, help='Preprocess flags [examples, query]')
    parser.add_argument('--prompt_version', type=str, default='v3.0', help='Prompt version tag')
    parser.add_argument('--directory', type=str, default='result_gemini', help='Output root directory')
    return parser.parse_args()

def main():
    args = parse_args()

    print(f"Model: {args.model}")
    print(f"Max Tokens: {args.max_tokens}")
    print(f"Temperature: {args.temperature}")
    print(f"Batch: {args.batch}")
    print(f"k (few-shot): {args.k}")
    print(f"KNN: {args.knn}")
    print(f"rep: {args.rep}")
    print(f"process: {args.process}")
    print(f"prompt_version: {args.prompt_version}")
    print(f"directory: {args.directory}\n")

    # Paths mirror your OpenAI script
    if args.k == 0:
        task = f'{args.k}_shot_{args.prompt_version}{("_" + args.process[0] + "_" + args.process[1]) if args.process else ""}'
    else:
        task = f'{args.k}_shot_{args.prompt_version}_{"KNN" if args.knn else "Random"}{("_" + args.process[0] + "_" + args.process[1]) if args.process else ""}'

    bn_dir = f'./data/bn_resized_label{("_" + args.process[0]) if args.process else ""}'
    mm_dir = f'./data/mm_resized_label{("_" + args.process[0]) if args.process else ""}'
    image_directory = f'./data/all_resized{("_" + args.process[1]) if args.process else ""}'

    model_id = args.model.replace("/", "_")
    save_dir = f'./{args.directory}/k_is_{args.k}/{model_id}/{task}/rep{args.rep}'
    make_dir(save_dir)

    # Optional KNN similarity inputs (same filenames as your OpenAI script)
    if args.knn:
        pass
        #bn_similarity_matrix = load_similarity_matrix('./data/bn_similarity_matrix_vit_resized.json')
        #mm_similarity_matrix = load_similarity_matrix('./data/mm_similarity_matrix_vit_resized.json')
    else:
        bn_similarity_matrix = {}
        mm_similarity_matrix = {}

    # Build Gemini model
    model = build_gemini_model(
        api_key="YOUR_GOOGLE_GEMINI_API_KEY",
        model_name=args.model,
        system_prompt=SYSTEM_PROMPT,
        max_output_tokens=args.max_tokens,
        temperature=args.temperature,
    )

    # Prompts
    fs_prompts = fewshot_user_prompts(args.k)

    # CSV
    csv_path = os.path.join(save_dir, f'{task}.csv')
    csv_exists = os.path.isfile(csv_path)
    current_batch = []

    # Iterate images
    image_list = sorted(os.listdir(image_directory))
    # image_list = image_list[:5]  # quick debug

    print("***Calling Gemini API***")
    print(f"Working on {task}_rep{args.rep}")

    for idx, image_name in enumerate(image_list):
        query_image = os.path.join(image_directory, image_name)

        if args.k == 0:
            data, classification, retries, tokens = zeroshot(
                model, ZEROSHOT_USER_PROMPT, query_image, save_dir
            )
        else:
            if not args.knn:
                print(f"Picking {args.k} example{'s' if args.k>1 else ''} randomly...")
                bn_examples, mm_examples = random_pick(bn_dir, mm_dir, query_image, args.k)
            else:
                print(f"Picking {args.k} example{'s' if args.k>1 else ''} with KNN...")
                #bn_examples = [os.path.join(bn_dir, img) for img, _ in bn_similarity_matrix.get(image_name, [])][:args.k]
                #mm_examples = [os.path.join(mm_dir, img) for img, _ in mm_similarity_matrix.get(image_name, [])][:args.k]

            data, classification, retries, tokens = few_shot(
                model, fs_prompts, bn_examples, mm_examples, query_image, save_dir
            )

        # Log & batch
        print({"Image": image_name, "Classification": classification, "Tokens": tokens, "Retries": retries})
        current_batch.append({"Image": image_name, "Classification": classification, "Retries": retries})

        if (idx + 1) % args.batch == 0 or (idx + 1) == len(image_list):
            dfb = pd.DataFrame(current_batch)
            dfb.to_csv(csv_path, mode='a', header=not csv_exists, index=False)
            print("Current batch saved!")
            csv_exists = True
            current_batch = []

    print(f"Classification completed. Results saved to {csv_path}")

if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"Total elapsed time: {time.time() - t0:.2f} seconds")
