import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import math
import numpy as np

class Denoiser:

    def __init__(self):
        name = "Qwen/Qwen3-1.7B" #name is the hugging face identifier
        self.tok = AutoTokenizer.from_pretrained(name) #used to build prompts and decode tokens
        #device map auto - places model on gpu n spillsto cpu if needed
        #attn_implementation="eager" helps get attention weights
        self.model = AutoModelForCausalLM.from_pretrained(
            name, torch_dtype=torch.float16, device_map="auto",
            attn_implementation="eager",
        ).eval()
        

    def apply_template(self, prompt):
        """
        string prompt: The question.
        :return: tokenized prompt as a string
        """
        msgs = [{"role": "user", "content": prompt}]

        #the prompt needs to be encoded in a form that Qwen understands. Thus, we 
        #tokenize = False
        prompt = self.tok.apply_chat_template(msgs, tokenize=False,
                                         add_generation_prompt=True, enable_thinking=True)
        return prompt

    def encode_prompt(self, prompt):
        """
        string prompt: The question.

        """
        #tok converts the prompt to token ids
        #return_tensors = "pt" returns PyTorch tensors
        #enc -> a dict : containing input_ids and attention_mask each of shape [1,prompt_token_len] where 1 is the batch size
        prompt = self.apply_template(prompt)
        enc = self.tok(prompt, return_tensors="pt").to(self.model.device)
        #print(enc)
        #print(tok.convert_ids_to_tokens(enc.input_ids[0]))   # id -> token string
        return enc


    def generate_answer(self, prompt,max_new_tokens = 1500, do_sample = True, temperature = 0.6, top_p = 0.95):
        """
        :return: ids of prompt + answer generated and the prompt length
        """
        enc = self.encode_prompt(prompt)
        #print("prompt encoded")
        prompt_token_len = enc.input_ids.shape[1]
        with torch.no_grad():
            #generate -> autoregressive generation i.e. 1 token at a time
            output = self.model.generate(**enc, max_new_tokens = max_new_tokens, do_sample = do_sample, temperature = temperature, top_p = top_p)
            #**enc-> unpacks dict into keyword arguments, do_sample=True-> samples from the prob dist instead of taking most likely token, temperature=0.6-> sharpens distribution-> lower means more deterministic, top_p=0.95->keeps the smallest set of tokens whose probabilities add up to 95% and samples from those
            #Qwen recommends temp 0.6 and top_p 0.95 for sampling because greedily choosing tokens can cause endless repetition in the thinking mode
            #output has the shape [1, total_token_len] where total_token_len is the length of the prompt + generated tokens
        ids = output[0]
        return ids, prompt_token_len

    def convert_to_tokens(self, ids):
        """
        """
        tokens = self.tok.convert_ids_to_tokens(ids)
        return tokens

    def get_output_model(self, ids, output_attentions = True,output_hidden_states = True, logits = True):
        """
        ids: all ids (prompt + answer)
        """

        with torch.no_grad():
            output_model = self.model(ids.unsqueeze(0), output_attentions=output_attentions, output_hidden_states = output_hidden_states)
        return output_model

    def get_attention(self, output_model, layer=-2, ):
        """
        int layer: any integer between 0 and 27 or -1 to -28 since Qwn has 28 layers 
        """
        attention = output_model.attentions[layer][0].detach().cpu().float().numpy().copy() 
        return attention

    def get_hidden_states(self, output_model, layer=-1, batch=0):
        """
        int layer: any integer between 0 and 27 or -1 to -28 since Qwn has 28 layers 
        int batch: 
        """
        hidden_states = output_model.hidden_states[layer][batch].detach().cpu().float().numpy().copy()   # shape [L, 2048]
        return hidden_states

    def get_logits(self, output_model):
        """
        int layer: any integer between 0 and 27 or -1 to -28 since Qwn has 28 layers 
        """
        logits = output_model.logits.detach().cpu().float().numpy().copy()
        return logits

    def PPL(self, logits, position, id_):
        """
        logits: The logit matrix of shape [batch, tokens, vocab]
        position: The position of the token whose perplexity we need to calculate
        id_: The vocab id of the token whose perpleity we want to calculate
        """
        #position-1 becuase (t+1)th token's probability is done in (t)th token's pass
        prob = torch.softmax(torch.from_numpy(logits[0][position-1]), dim=-1)
        prob = prob[id_]
        ppl = 1/prob
        return float(ppl)

    def think_steps(self,all_tokens):
        """
        list all_tokens: list of all the official qwen tokens of the 
        :return: The position of the first token of every thinking step (assuming each sentence is a step). The last value indicates <\think>.
        """
        steps = []
        if "<think>" not in all_tokens or "</think>" not in all_tokens:
            return steps
        think_start = all_tokens.index("<think>")
        think_stop = all_tokens.index("</think>")
        steps = [i+1 for i in range(think_start+1, think_stop+1) if ("." in all_tokens[i]) ]
        steps = [think_start + 1] + steps + [think_stop]
        return steps

    def weighted_embeddings(self, start, end, hidden_state, logits, token_ids):
        """
        int start: The first position of the hidden_state where the step embeddings start
        int start: The last position of the hidden_state where the step embeddings end.
        np array hidden_state: embeddings for all tokens in the last hidden state of the LLM
        logits: The logit matrix of shape [batch, tokens, vocab]

        """
        #print(hidden_state.shape[1])
        e =np.zeros((1,hidden_state.shape[1])) 
        #print(e.shape, hidden_state[1:1+1,:].shape)
        ppl_total = 0

        for i in range(start, end):
            #print(type(i))
            ppl = self.PPL(logits, i, token_ids[i])
            #print(type(ppl))
            ppl_total += ppl
            e += (ppl*hidden_state[i:i+1,:])
        #print(ppl.shape)
        if ppl_total == 0 or not ppl_total:
            ppl_total =  0.00000000001
        e = np.array(e)/float(ppl_total)
        return e

    def step_embeddings(self, steps, hidden_state, logits, token_ids):
        """
        list steps: The position of the first token of every thinking step (assuming each sentence is a step)
        np array hidden_state: embeddings for all tokens in the last hidden state of the LLM
        logits: The logit matrix of shape [batch, tokens, vocab]
        """
        emb = []

        for i in range(len(steps)-1):
            ei = self.weighted_embeddings(steps[i], steps[i+1], hidden_state, logits, token_ids)
            emb.append(ei.tolist())
            #print(ei.shape)
        return emb

    def attention_score(self, start, end, last_layer_attention):
        """
        list steps: The position of the first token of every thinking step (assuming each sentence is a step)
        np array last_layer_attention: 16 heads attention values for
        int start: The first position of the hidden_state where the step embeddings start
        int start: The last position of the hidden_state where the step embeddings end.
        """
        si_total = 0
        for j in range(16):
            si = 0
            for i in range(start, end):
                si += last_layer_attention[j:j+1, -1, i:i+1][0][0]
            si_total += si
            #print(si_total)
        si_avg = si_total/16
        return float(si_avg)

    def attention_per_step(self, steps, last_layer_attention):
        """
        """
        dic = {} #scores with the step number
        for i in range(len(steps) - 1):
            s = self.attention_score(steps[i], steps[i+1], last_layer_attention)
            #print(s)
            dic[i] = s
            #print(dic)
        return dic

    def rank_steps(self, p, attention_scores_dic):
        """
        float p: percentage of steps to be selected in the top and bottom strata
        list steps: The position of the first token of every thinking step (assuming each sentence is a step)
        np array last_layer_attention: 16 heads attention values for    
        :return: Top p steps and bottom p steps.
        """
        scores = list(set(attention_scores_dic.values()))
        scores.sort(reverse=True)
        scores = [i for i in scores if i!=0]
        p_ = math.ceil(p*len(scores)/100)
        T = scores[:p_]
        B = scores[-1:-p_-1:-1]
        T_set = []
        B_set = []
        for i in attention_scores_dic:
            if attention_scores_dic[i] in T:
                T_set.append(i)
            elif attention_scores_dic[i] in B:
                B_set.append(i)
            if len(T_set) == len(T) != 0 and len(B_set) == len(B) !=0:
                break
        #print(dic)
        return T_set, B_set