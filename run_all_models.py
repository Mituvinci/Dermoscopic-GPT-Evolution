import os
import subprocess
import time

start_time = time.time()  # Start overall timer

k_list =   [5,7]

for k in k_list:
    for r in range(1,6):
        cmds = [

        #f"python API_calling_v_0.1_gpt_5.py --k {k} --rep {r} --model gpt-5-chat-latest --max_tokens 4000 --prompt_version v2.3 --directory ./result_gpt-5-chat-latest",
        #f"python API_calling_v_0.1_gpt_5.py --k {k} --rep {r} --model gpt-5-mini-2025-08-07 --max_tokens 4000 --prompt_version v2.3 --directory ./result_gpt-5-mini-2025-08-07",
        #f"python API_calling_v_0.1_gpt_5.py --k {k} --rep {r} --model gpt-5-nano-2025-08-07 --max_tokens 4000 --prompt_version v2.3 --directory ./result_gpt-5-nano-2025-08-07",
        #f"python API_calling_v_0.1_gpt_5.py --k {k} --rep {r} --model gpt-5-2025-08-07 --max_tokens 4000 --prompt_version v2.3 --directory ./result_gpt-5-2025-08-07",
      
        f"python API_calling_v_0.1_gemini.py --k {k} --rep {r} --model gemini-2.5-pro --max_tokens 4000 --prompt_version v2.3 --directory ./result_gemini-2.5-pro"
      
        ]

        for cmd in cmds:
            #print(f"Running: {cmd}")
            os.system(cmd)

elapsed_time = time.time() - start_time  # End overall timer
print(f"\nTotal time for all model calls: {elapsed_time / 60.0:.2f} minutes")

 

