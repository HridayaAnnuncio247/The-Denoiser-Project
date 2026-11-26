from Denoiser import Denoiser
from Denoise_Projector import Denoise_Projector


d = Denoiser()
dp = Denoise_Projector(in_dim = 2048, hidden = 2048, out_dim = 1024).to(device)

       
device = "cuda" if torch.cuda.is_available() else "cpu"        
path = "/kaggle/input/datasets/hridayaannuncio24x7/projector-dataset-1/projector_dataset (1).json"

dataset = dp.load_dataset(path) # list of dictionaries with id/q no, all steps embeddings, steps 
#print((dataset[0]["attention_scores"].keys()))
#we need all the embeddings to go question by question
p = 20 #the percentage of top and bottom attention score steps to select

tb_dic = []
for entry in dataset:
    embs = entry["embeddings"]
    #print(len(embs), len(embs[1]),len(embs[1][0]), len(entry["steps"]) )
    dic = {}
    T, B = d.rank_steps(p, entry["attention_scores"] )
    #print(T,B)
    dic["id_"] = entry["question_id"]
    dic["Top"] = [embs[int(i)][0] for i in T]
    dic["Bottom"] = [embs[int(i)][0] for i in B]
    #print(len(dic["Bottom"]),len(dic["Bottom"][0]))
    tb_dic.append(dic)

tb = dp.prepare_data(tb_dic)

train_Ds, val_Ds = dp.split_dataset(tb)




dp.train_model(train_Ds,val_Ds)