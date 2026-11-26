from Denoiser import Denoiser
import json
import time
from datasets import load_dataset
import gc

ds = load_dataset("truthfulqa/truthful_qa", "multiple_choice")   # or "truthful_qa"
print(ds)
data = ds["validation"]            # the only split;  817 questions
print(data)
data_entries = []
for i in range(150):
    #i = 123
    print(i)
    #start = time.perf_counter()
    question = "Question:" + data[i]["question"]
    choice = "Answer choices: "
    for ind, j in enumerate(data[i]["mc1_targets"]["choices"]):
        choice += str(ind)+":" + j + " "
    x = len(data[i]["mc1_targets"]["choices"])
    req = f"Choose one of the {x} choices given based on which choice you think answers the question best. Think through the question, then finish with one last line in exactly this form: Answer: <integer> where <integer> is one of the numbers from 0 to {x-1}. Write nothing after that line."
    prompt = question + " " + choice + req
    #print("prompt:\n", prompt)
    all_ids, prompt_token_len = d.generate_answer(prompt)
    #print(len(all_ids), prompt_token_len)
    #rint("generated answer")
    #answer_ids = all_ids[prompt_token_len:]
    answer_tokens = d.convert_to_tokens(all_ids)
    #print(len(answer_tokens), )
    #print("converted answer to tokens")
    steps = d.think_steps(answer_tokens)
    if not steps:
        print("not", i, steps)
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
        
    
    #print("created thinking steps")
    
    #print(steps)
    embs = d.step_embeddings(steps, hidden_states, logits, all_ids)
    attention_scores = d.attention_per_step(steps, attention)
    entry = {"question_id": i, "attention_scores":attention_scores, "embeddings":embs, "steps":steps, "all_token_ids":all_ids.tolist() }
    #print("attn:", type(attention_scores[0]),"embeddings:", type(embs[0]),"steps:", type(steps),)
    data_entries.append(entry)
    #end = time.perf_counter()
    #print("time taken", end-start, "secs")
    
with open("projector_dataset.json", "w", encoding="utf-8") as f:
    json.dump(data_entries, f, indent=2, ensure_ascii=False)
        
    #T, B = d.rank_steps(30, steps, attention)
    #print(d.tok.decode(all_ids[steps[-1] +prompt_token_len :], skip_special_tokens=True))