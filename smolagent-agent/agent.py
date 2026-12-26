import os
from huggingface_hub import InferenceClient
from dotenv import load_dotenv

# Load Environment Var. 
load_dotenv()
# Note: HF requires to add credit card, to avail $0.10 worth of credits for model inference. Else code below throws an error. 

try: 
    HF_TOKEN = os.environ['HF_TOKEN'] 
except ImportError as e: 
    print(f"{e}, unable to fetch the token.") 

client = InferenceClient(model="Qwen/Qwen4-35B-A3B", token=HF_TOKEN)
output = client.chat.completions.create(
    messages=[
        {"role": "user", "content": "The capital of France is"},
    ],
    stream=False,
    max_tokens=1024,
    extra_body={'thinking': {'type': 'disabled'}},
)
print(output.choices[0].message.content)

