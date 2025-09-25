'''
API calling for dermoscopic image classification
'''
import os
import re
import json
import openai
import base64
import random
import pandas as pd
import argparse
import time


def make_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def create_base64_image_objects(image_list, detail):
    base64_images = [encode_image(image) for image in image_list]
    base64_image_objects = [
        {
            "type": "image_url", 
            "image_url": {
                "url": f"data:image/jpeg;base64,{base64_image}",
                "detail": detail
            }
        }
        for base64_image in base64_images
    ]
    return base64_image_objects
def is_response_model_o_series(model_name):
    return any(model_name.startswith(prefix) for prefix in ["o1", "o3", "o4"])
    
def is_gpt5_model(model_name: str) -> bool:
    return model_name.startswith("gpt-5")

def is_gpt5_non_chat(model_name: str) -> bool:
    # all gpt-5* EXCEPT the chat-latest alias
    return is_gpt5_model(model_name) and model_name != "gpt-5-chat-latest"
    

def zeroshot(
    key,
    model,
    system_prompt,
    user_prompt,
    query_image,
    max_tokens,
    temperature,
    detail,
    save_dir,
    max_retries=5
):
    openai_client = openai.OpenAI(api_key=key)
    base64_query = encode_image(query_image)  # Ensure this is defined
    retries = 0
    tokens = 0
    last_result = None
    last_classification = "Unclassified"

    while retries < max_retries:
        print(f"### Attempt {retries + 1} for model: {model} ###")
        if is_response_model_o_series(model) or is_gpt5_non_chat(model):
            
            response = openai_client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": user_prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{base64_query}",
                                    "detail": detail
                                }
                            },
                        ],
                    }
                ],
                max_completion_tokens=max_tokens
            )
        else:
            response = openai_client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": user_prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{base64_query}",
                                    "detail": detail
                                }
                            },
                        ],
                    }
                ],
                max_tokens=max_tokens,
                temperature=temperature
            )

        result = response.choices[0].message.content
        last_result = result
        tokens += response.usage.total_tokens

        try:
            result_dict = json.loads(result)
            classification = result_dict.get("answer", "Error")
            if classification and classification in ("Melanoma", "Benign"):
                json_path = os.path.join(
                    save_dir,
                    os.path.basename(query_image).replace(".jpg", ".json")
                )
                with open(json_path, "w") as f:
                    json.dump(result_dict, f, indent=4)
                return result, classification, retries, tokens
                
          
            
        except json.JSONDecodeError:
            img_name = os.path.basename(query_image)
            err_path = os.path.join(save_dir, img_name.replace(".jpg", ".txt"))
            with open(err_path, "w", encoding="utf-8") as f:
                f.write(result)
            print(f"Saved problematic result of {img_name} to {err_path}")
            classification = None


        m = re.search(r'"answer":\s*"([^"]*)"', result)
        last_classification = classification or (m.group(1) if m else "Error")

        retries += 1
        time.sleep(1)

    return last_result, last_classification, retries, tokens




import re
def few_shot(key, model, system_prompt, user_prompts, bn_examples, mm_examples, query_image, max_tokens, temperature, detail, save_dir, max_retries=5):
    openai_client = openai.OpenAI(api_key=key)
    base64_query = encode_image(query_image)

    bn_image_objects = create_base64_image_objects(bn_examples, detail)
    mm_image_objects = create_base64_image_objects(mm_examples, detail)

    retries = 0
    tokens = 0
    last_result = None
    last_classification = "Unclassified"

    while retries < max_retries:
        ###to be removed
        print("\nCHECKING ORDER BEFORE USER PROMPT:")
        print(">> Prompt says: Benign group")
        print(">> Images that will follow:")
        for img in bn_examples:
            print("   ", img)

        print("\n>> Prompt says: Melanoma group")
        print(">> Images that will follow:")
        for img in mm_examples:
            print("   ", img)

        ###to removed
        
        
        user_content = (
            [{"type": "text", "text": user_prompts[0]}] +
            bn_image_objects +
            [{"type": "text", "text": user_prompts[1]}] +
            mm_image_objects +
            [{"type": "text", "text": user_prompts[2]}] +
            [{"type": "image_url", "image_url": {
                "url": f"data:image/jpeg;base64,{base64_query}",
                "detail": detail
            }}]
        )

        try:
            if is_response_model_o_series(model) or is_gpt5_non_chat(model):
                response = openai_client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_content}
                    ],
                    max_completion_tokens=max_tokens
                )
            else:
                response = openai_client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_content}
                    ],
                    max_tokens=max_tokens,
                    temperature=temperature
                )

            result = response.choices[0].message.content
            last_result = result
            tokens += response.usage.total_tokens

            result_dict = json.loads(result)
            classification = result_dict.get("answer", "Error")

            if classification in ("Melanoma", "Benign"):
                json_path = os.path.join(save_dir, os.path.basename(query_image).replace(".jpg", ".json"))
                with open(json_path, "w", encoding="utf-8") as f:
                    if not is_response_model_o_series(model):
                        result_dict['bn_examples'] = bn_examples
                        result_dict['mm_examples'] = mm_examples
                    json.dump(result_dict, f, indent=4)
                return result, classification, retries, tokens

        except json.JSONDecodeError:
            img_name = os.path.basename(query_image)
            err_path = os.path.join(save_dir, img_name.replace(".jpg", ".txt"))
            with open(err_path, "w", encoding="utf-8") as f:
                f.write(f"Result: {last_result}\n")
                if not is_response_model_o_series(model):
                    f.write(f"bn_examples: {bn_examples}\n")
                    f.write(f"mm_examples: {mm_examples}\n")
            print(f"Image: {img_name}, Saved problematic result to {err_path}")

            m = re.search(r'"answer":\s*"([^"]*)"', result)
            last_classification = m.group(1) if m else "Error"

        retries += 1
        time.sleep(1)

    return last_result, last_classification, retries, tokens

def random_pick(bn_folder, mm_folder, query_image, k):
    query_image_name = os.path.basename(query_image)
    bn_images = [os.path.join(bn_folder, img) for img in os.listdir(bn_folder) if img != query_image_name]
    mm_images = [os.path.join(mm_folder, img) for img in os.listdir(mm_folder) if img != query_image_name]

    # Randomly pick k examples from each list
    bn_examples = random.sample(bn_images, k)
    mm_examples = random.sample(mm_images, k)

    return bn_examples, mm_examples

def load_similarity_matrix(file_path):
    with open(file_path, 'r') as json_file:
        return json.load(json_file)

def parse_args():
    print("command arguments!")
    print("--model --max_tokens --temperature --detail --batch --batch --k --knn --rep --process --prompt_version")
    parser = argparse.ArgumentParser(description="Image Classification with OpenAI's GPT-4 Vision API")
    parser.add_argument('--model', type=str, default='gpt-4-turbo', help='Model to use for classification. Default is gpt-4-turbo.')
    parser.add_argument('--max_tokens', type=int, default=300, help='Maximum number of tokens for GPT response. Default is 300.')
    parser.add_argument('--temperature', type=int, default=0, help='Temperature for randomness in response. Default is 0.')
    parser.add_argument('--detail', type=str, default='high', help='Input image quality. Default is high.')
    parser.add_argument('--batch', type=int, default=10, help='Breakpoint for result saving. Default is 10.')
    parser.add_argument('--k', type=int, default=1, help='Number of examples for few-shot learning. Default is 1.')
    parser.add_argument('--knn', type=bool, default=False, help='Use knn to pick example or not. Default is False.')
    parser.add_argument('--rep', type=int, default=1, help='Replication ID for setting up API keys and managing experiments. Default is 1.')
    parser.add_argument('--process', nargs='+', default=None, help='Preprocess[examples, query]. Multiple methods separated by spaces. Default is None.') 
    parser.add_argument('--prompt_version', type=str, default='v3.0', help='Version of the text prompts used. Default is v3.0.')
    parser.add_argument('--directory', type=str, default='result', help='Version of the text prompts used. Default is v3.0.')
    return parser.parse_args()

def main():
    args = parse_args()
    # Print settings to ensure everything is loaded correctly
    print(f"Model: {args.model}")
    print(f"Max Tokens: {args.max_tokens}")
    print(f"Temperature: {args.temperature}")
    print(f"Detail: {args.detail}")
    print(f"Batch: {args.batch}")
    print(f"Number of Examples (k): {args.k}")
    print(f"Use KNN: {args.knn}" )
    print(f'Current Repetion: {args.rep}')
    print(f'Image preprocessing: {args.process}')
    print(f'Prompt version: {args.prompt_version}')
    print(f"Directory to save the result: {args.directory} ")
    print(f'\n')

    # Model parameters 1
    model = args.model
    max_tokens = args.max_tokens
    temperature = args.temperature
    detail = args.detail
    batch = args.batch

    # Model parameters 2
    k = args.k
    knn = args.knn
    rep = args.rep
    process = args.process
    prompt_version = args.prompt_version
    
    # Model parameters 3
    bn_similarity_matrix = load_similarity_matrix(f'./data/bn_similarity_matrix_vit_resized.json')
    mm_similarity_matrix = load_similarity_matrix(f'./data/mm_similarity_matrix_vit_resized.json')
    
    api_keys = {
         1: 'YOUR_OPENAI_API_KEY_1',
         2: 'YOUR_OPENAI_API_KEY_2',
         3: 'YOUR_OPENAI_API_KEY_3',
         4: 'YOUR_OPENAI_API_KEY_4',
         5: 'YOUR_OPENAI_API_KEY_5',
         6: 'YOUR_OPENAI_API_KEY_6',
         7: 'YOUR_OPENAI_API_KEY_7',
         8: 'YOUR_OPENAI_API_KEY_8',
         9: 'YOUR_OPENAI_API_KEY_9',
         10:'YOUR_OPENAI_API_KEY_10'

     }

    key = "YOUR_OPENAI_API_KEY"
    
  

    system_prompt = """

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

    zeroshot_prompt = """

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
 
    
    fewshot_prompt =[f"""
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

    
    # Set up directories based on processing type
    if k == 0:
        task =  f'{k}_shot_{prompt_version}{("_" + process[0] + "_" + process[1]) if process else ""}'
    else:
        task =  f'{k}_shot_{prompt_version}_{"KNN" if knn else "Random"}{("_" + process[0] + "_" + process[1]) if process else ""}'
    bn_dir = f'./data/bn_resized_label{("_" + process[0]) if process else ""}'
    mm_dir = f'./data/mm_resized_label{("_" + process[0]) if process else ""}'
    image_directory = f'./data/all_resized{("_" + process[1]) if process else ""}'
    # image_directory = f'./data/test_resized'

    # Construct the result directory path based on task type
    #save_dir = f'./result/{task}/rep{rep}'
    model_id = model.replace("/", "_")  # for safety
    save_dir = f'./{args.directory}/k_is_{k}/{model_id}/{task}/rep{rep}'

    make_dir(save_dir)

    # Classification by openAI API
    print("***Calling API***")
    print(f"Working on {task}_rep{rep}")

    # Path for the CSV file
    csv_save_path = os.path.join(save_dir, f'{task}.csv')

    # Check if the CSV file already exists
    csv_exists = os.path.isfile(csv_save_path)

    current_batch = []
    image_list = sorted(os.listdir(image_directory))
    #image_list = image_list[:5] 
    # print(len(image_list))
    for index, image_name in enumerate(image_list):
        query_image = os.path.join(image_directory, image_name)
       
        if k == 0:
            # Call API for zero_shot
        
                 
            _, classification, retries, tokens = zeroshot(key, model, system_prompt, zeroshot_prompt, query_image, max_tokens, temperature, detail, save_dir)
        else:
            # Call API for few_shot
            if not knn: 
                print(f"Picking {k} example{'s' if k > 1 else ''} randomly...")
                bn_examples, mm_examples = random_pick(bn_dir, mm_dir, query_image, k)
            else:
                print(f"Picking {k} example{'s' if k > 1 else ''} with KNN...")
                bn_examples = [os.path.join(bn_dir, img) for img, _ in bn_similarity_matrix.get(image_name, [])][:k]
                mm_examples = [os.path.join(mm_dir, img) for img, _ in mm_similarity_matrix.get(image_name, [])][:k]
            ## to be removed
            #query_image = "./data/all_resized/ISIC_0012656.jpg"
            #_, classification, retries, tokens = few_shot(key, model, system_prompt, fewshot_prompt, bn_examples, mm_examples, query_image, max_tokens, temperature, detail, save_dir)
            #print(({"Image": image_name, "Classification": classification, "Tokens": tokens, "Retries": retries}))
            #break
            ## tobe removed
            
            _, classification, retries, tokens = few_shot(key, model, system_prompt, fewshot_prompt, bn_examples, mm_examples, query_image, max_tokens, temperature, detail, save_dir)
            print(({"Image": image_name, "Classification": classification, "Tokens": tokens, "Retries": retries}))
            
            
        # Append the result to the list
        current_batch.append({"Image": image_name, "Classification": classification, "Retries": retries})
        print(({"Image": image_name, "Classification": classification, "Tokens": tokens, "Retries": retries}))
        
        # Save the batch to the CSV file after batch results or at the end of the loop
        if (index + 1) % batch == 0 or (index + 1) == len(image_list):
            df_batch = pd.DataFrame(current_batch)
            # Write header only if the file doesn't exist yet, otherwise append without header
            df_batch.to_csv(csv_save_path, mode='a', header=not csv_exists, index=False)
            print(f'Current batch saved!')
            # After the first write, the file exists so set this to False
            csv_exists = True
            current_batch = [] 

    print(f"Classification completed. Results saved to {csv_save_path}")

if __name__ == "__main__":
    start_time = time.time()
    main()
    elapsed_time = time.time() - start_time
    print(f"Total elapsed time: {elapsed_time:.2f} seconds")
