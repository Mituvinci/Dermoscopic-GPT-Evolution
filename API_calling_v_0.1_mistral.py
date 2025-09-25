"""
Mistral API calling for dermoscopic image classification (image + text in, strict JSON out)
Mirrors your OpenAI script structure (zero-shot / few-shot, base64 images, CSV batching).
Install:
  pip install mistralai pillow pandas

Auth:
  export MISTRAL_API_KEY="...";  # or pass via env
"""

MISTRAL_API_KEY="YOUR_MISTRAL_API_KEY"; 
import os, re, json, base64, random, argparse, time
import pandas as pd

from mistralai import Mistral  # official SDK
from typing import List, Tuple

# ---------- Utilities ----------
def make_dir(path): os.makedirs(path, exist_ok=True)
def encode_image(path): 
    with open(path, "rb") as f: return base64.b64encode(f.read()).decode("utf-8")

def create_base64_image_objects(image_list: List[str], detail: str):
    # Mistral takes either URLs or data: URIs
    return [
        {"type":"image_url","image_url": f"data:image/jpeg;base64,{encode_image(p)}"}
        for p in image_list
    ]

def random_pick(bn_folder, mm_folder, query_image, k) -> Tuple[List[str], List[str]]:
    q = os.path.basename(query_image)
    bn = [os.path.join(bn_folder, x) for x in os.listdir(bn_folder) if x != q]
    mm = [os.path.join(mm_folder, x) for x in os.listdir(mm_folder) if x != q]
    return random.sample(bn, k), random.sample(mm, k)

def load_similarity_matrix(path): 
    with open(path, "r", encoding="utf-8") as jf: return json.load(jf)

# ---------- Core Calls ----------
def mistral_chat(client: Mistral, model: str, messages, max_tokens: int, temperature: float, json_mode: bool):
    # JSON mode enforcer (returns valid JSON string on success)
    kwargs = dict(model=model, messages=messages, max_tokens=max_tokens, temperature=temperature)
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}  # strict JSON output
    resp = client.chat.complete(**kwargs)
    txt = resp.choices[0].message.content
    return txt, getattr(resp, "usage", None)

def zeroshot(client, model, system_prompt, user_prompt, query_image, max_tokens, temperature, detail, save_dir, max_retries=5):
    base64_query = encode_image(query_image)
    retries, last = 0, None
    tokens_total = 0
    while retries < max_retries:
        messages = [
            {"role":"system","content": system_prompt},
            {"role":"user","content":[
                {"type":"text","text": user_prompt},
                {"type":"image_url","image_url": f"data:image/jpeg;base64,{base64_query}"}
            ]}
        ]
        try:
            txt, usage = mistral_chat(client, model, messages, max_tokens, temperature, json_mode=True)
            last = txt
            tokens_total += (getattr(usage, "total_tokens", 0) or 0)
            data = json.loads(txt)
            ans = data.get("answer","Error")
            if ans in ("Melanoma","Benign"):
                out = os.path.join(save_dir, os.path.basename(query_image).replace(".jpg",".json"))
                with open(out,"w",encoding="utf-8") as f: json.dump(data,f,indent=4)
                return txt, ans, retries, tokens_total
        except Exception:
            # save debug on failure
            err = os.path.join(save_dir, os.path.basename(query_image).replace(".jpg",".txt"))
            with open(err,"w",encoding="utf-8") as f: f.write(str(last or ""))
        retries += 1; time.sleep(1)
    # fallback
    m = re.search(r'"answer":\s*"([^"]+)"', last or "")
    return last or "", (m.group(1) if m else "Error"), retries, tokens_total

def few_shot(client, model, system_prompt, user_prompts, bn_examples, mm_examples, query_image, max_tokens, temperature, detail, save_dir, max_retries=5):
    print(f"bn_examples {bn_examples}")
    print(f"mm_examples {mm_examples}")
    base64_query = encode_image(query_image)
    bn_objs = create_base64_image_objects(bn_examples, detail)
    mm_objs = create_base64_image_objects(mm_examples, detail)

    retries, last = 0, None
    tokens_total = 0
    while retries < max_retries:
        messages = [
            {"role":"system","content": system_prompt},
            {"role":"user","content":
                [{"type":"text","text": user_prompts[0]}] + bn_objs +
                [{"type":"text","text": user_prompts[1]}] + mm_objs +
                [{"type":"text","text": user_prompts[2]},
                 {"type":"image_url","image_url": f"data:image/jpeg;base64,{base64_query}"}]
            }
        ]
        try:
            txt, usage = mistral_chat(client, model, messages, max_tokens, temperature, json_mode=True)
            last = txt
            tokens_total += (getattr(usage, "total_tokens", 0) or 0)
            data = json.loads(txt)
            ans = data.get("answer","Error")
            if ans in ("Melanoma","Benign"):
                out = os.path.join(save_dir, os.path.basename(query_image).replace(".jpg",".json"))
                if "bn_examples" not in data: 
                    data["bn_examples"] = bn_examples; data["mm_examples"] = mm_examples
                with open(out,"w",encoding="utf-8") as f: json.dump(data,f,indent=4)
                return txt, ans, retries, tokens_total
     
        except Exception as e:
            err = os.path.join(save_dir, os.path.basename(query_image).replace(".jpg", ".txt"))
            with open(err, "w", encoding="utf-8") as f:
                f.write(f"EXCEPTION: {repr(e)}\n")
                f.write(f"\nLast partial response:\n{str(last)}\n")
            # also print once so you see it in the console
            print("ERROR:", repr(e))
        retries += 1; time.sleep(1)    

    m = re.search(r'"answer":\s*"([^"]+)"', last or "")
    return last or "", (m.group(1) if m else "Error"), retries, tokens_total

# ---------- CLI ----------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='mistral-small-latest')
    parser.add_argument('--max_tokens', type=int, default=300)
    parser.add_argument('--temperature', type=float, default=0.0)
    parser.add_argument('--batch', type=int, default=10)
    parser.add_argument('--k', type=int, default=1)
    parser.add_argument('--knn', action='store_true')
    parser.add_argument('--rep', type=int, default=1)
    parser.add_argument('--process', nargs='+', default=None)
    parser.add_argument('--prompt_version', default='v3.0')
    parser.add_argument('--directory', default='result_mistral')
    args = parser.parse_args()

    system_prompt = (
    """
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
    )
    zeroshot_prompt = (
     """ The dermoscopic image indicates either “Melanoma” or “Benign”.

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
    )
    fewshot_prompt = [ f"""
    The dermoscopic image indicates either “Melanoma” or “Benign”.
    To help you find the correct answer, we additionally provide you with some reference images. The label of each reference image is shown at the top as either "Melanoma" or "Benign".
          Here are {args.k} reference image{'s' if args.k > 1 else ''} for the "Benign" group:
            """,
            f"""
            Here are {args.k} reference image{'s' if args.k > 1 else ''} for the "Melanoma" group:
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

    # Paths like your OpenAI script
    if args.k == 0:
        task = f'{args.k}_shot_{args.prompt_version}{("_" + args.process[0] + "_" + args.process[1]) if args.process else ""}'
    else:
        task = f'{args.k}_shot_{args.prompt_version}_{"KNN" if args.knn else "Random"}{("_" + args.process[0] + "_" + args.process[1]) if args.process else ""}'
    bn_dir = f'./data/bn_resized_label{("_" + args.process[0]) if args.process else ""}'
    mm_dir = f'./data/mm_resized_label{("_" + args.process[0]) if args.process else ""}'
    img_dir = f'./data/all_resized{("_" + args.process[1]) if args.process else ""}'

    model_id = args.model.replace("/", "_")
    save_dir = f'./{args.directory}/k_is_{args.k}/{model_id}/{task}/rep{args.rep}'
    make_dir(save_dir)

    if args.knn:
        bn_sim = load_similarity_matrix('./data/bn_similarity_matrix_vit_resized.json')
        mm_sim = load_similarity_matrix('./data/mm_similarity_matrix_vit_resized.json')

    client = Mistral(api_key = MISTRAL_API_KEY)
    csv_path = os.path.join(save_dir, f'{task}.csv'); csv_exists = os.path.isfile(csv_path)
    current = []
    images = sorted(os.listdir(img_dir))

    print("***Calling Mistral API***"); print(f"Working on {task}_rep{args.rep}")
    for idx, name in enumerate(images):
        query = os.path.join(img_dir, name)
        if args.k == 0:
            _, cls, retries, toks = zeroshot(client, args.model, system_prompt, zeroshot_prompt, query, args.max_tokens, args.temperature, "high", save_dir)
        else:
            if not args.knn:
                bn_ex, mm_ex = random_pick(bn_dir, mm_dir, query, args.k)
            else:
                bn_ex = [os.path.join(bn_dir, img) for img,_ in bn_sim.get(name, [])][:args.k]
                mm_ex = [os.path.join(mm_dir, img) for img,_ in mm_sim.get(name, [])][:args.k]
            _, cls, retries, toks = few_shot(client, args.model, system_prompt, fewshot_prompt, bn_ex, mm_ex, query, args.max_tokens, args.temperature, "high", save_dir)
        print({"Image": name, "Classification": cls, "Tokens": toks, "Retries": retries})
        current.append({"Image": name, "Classification": cls, "Retries": retries})
        if (idx+1) % args.batch == 0 or (idx+1) == len(images):
            pd.DataFrame(current).to_csv(csv_path, mode='a', header=not csv_exists, index=False)
            print("Current batch saved!"); csv_exists = True; current = []

if __name__ == "__main__":
    t0 = time.time(); main(); print(f"Total elapsed: {time.time()-t0:.2f}s")
