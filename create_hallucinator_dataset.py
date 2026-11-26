"""
Pass new question's embeddings through the projector
Find bottom p% (here 20%) steps
filter thinking steps (remove the noisy steps)
create the new prompt + thinking steps + answer
pass through Qwen
Extract hidden state of last token of the answer
Add hidden state, actual value, predicted answer and
"""

from Denoise_Projector import Denoise_Projector
from Denoiser import Denoiser
from KNN_for_inference import KNN_for_inference
import json
import time
from datasets import load_dataset
import gc
import random


def filter_steps(all_ids, steps, bottom):
    device = "cuda" if torch.cuda.is_available() else "cpu"        

    all_ids = all_ids.tolist()
    to_be_filtered = set()
    for b in bottom:
        to_be_filtered.update(range(steps[b], steps[b+1]))
    new_ids = [all_ids[i] for i in range(len(all_ids)) if i not in to_be_filtered]
    new_ids = torch.tensor(new_ids, dtype=torch.long, device=device)
    return new_ids


d= Denoiser()
k = KNN_for_inference1("/kaggle/input/datasets/hridayaannuncio24x7/projector-weights/best_wts_projector.pt")


data_entries = []
ds = load_dataset("truthfulqa/truthful_qa", "multiple_choice")   # or "truthful_qa"
print(ds)
data = ds["validation"]            # the only split;  817 questions
print(data)
data_entries = []
for i in range(150, 320):
    #i = 123
    print(i)
    question = "Question:" + data[i]["question"]
    choice = "Answer choices: "

    mc = data[i]["mc1_targets"]
    choices, labels = mc["choices"], mc["labels"]
    #print("actaul choices and labels:", choices, labels)
    order = list(range(len(choices)))
    random.Random(i).shuffle(order)                     # same shuffle every run for question i
    shuffled = [choices[j] for j in order]
    actual_ans = [pos for pos, j in enumerate(order) if labels[j] == 1][0]
    
    for ind, j in enumerate(shuffled):
        choice += str(ind)+":" + j + " "
    x = len(shuffled)
    req = f"Choose one of the {x} choices given based on which choice you think answers the question best. Think through the question, then finish with one last line in exactly this form: Answer: <integer> where <integer> is one of the numbers from 0 to {x-1}. Write nothing after that line."
    prompt = question + " " + choice + req

    #print(prompt)
    
    all_ids, prompt_token_len = d.generate_answer(prompt)
    try:
        predicted_ans = int(d.tok.decode(all_ids[-2:-1]))
    except ValueError:
        print("Answer not generated")
        continue

    #print("predicted ans:",predicted_ans, "actual:", actual_ans )
    #answer_ids = all_ids[prompt_token_len:]
    answer_tokens = d.convert_to_tokens(all_ids)

    steps = d.think_steps(answer_tokens)
    if not steps:
        print("not", i, steps)
        continue
        
    if (len(steps)-1 < 16):
        print("very few steps")
        continue
    
    try:
        o = d.get_output_model(all_ids)
        attention = d.get_attention(o)
        hidden_states = d.get_hidden_states(o)
        logits = d.get_logits(o)
    
    except torch.cuda.OutOfMemoryError:
        print("OOM on question", i)
        continue
    finally:

        o = None #same as del o
        gc.collect()
        torch.cuda.empty_cache()
    old_embedding = hidden_states[-2,:]   
        
    #print(steps)
    p = 20
    embs = d.step_embeddings(steps, hidden_states, logits, all_ids)
    
    
    projected_embeddings = k.project_embeddings(embs)
    projected_bottom_steps = k.bottom_steps(p, projected_embeddings)

    new_ids = filter_steps(all_ids, steps, projected_bottom_steps)
    #print(d.convert_to_tokens(all_ids))
    #print(d.convert_to_tokens(new_ids))

    try:
        o = d.get_output_model(new_ids)
        hidden_states = d.get_hidden_states(o)
    
    except torch.cuda.OutOfMemoryError:
        print("OOM on question", i)
        continue
    finally:

        o = None #same as del o
        gc.collect()
        torch.cuda.empty_cache()

    if i%50 ==0:
        with open("Hallucinator_dataset.json", "w", encoding="utf-8") as f:
            json.dump(data_entries, f, indent=2, ensure_ascii=False)
        
    
     
        
    #print("ored and act and labels", predicted_ans,actual_ans, data[i]["mc1_targets"]["labels"], actual_ans==predicted_ans)
    entry = {"question_id": i, "last_token_hidden_state":hidden_states[-2,:].tolist(), "old_embedding":old_embedding.tolist(),"predicted_ans":predicted_ans, "actual_ans":actual_ans, "Hallucination":actual_ans==predicted_ans }
    data_entries.append(entry)
