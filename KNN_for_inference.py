#filtering bottom steps
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader, random_split
import json
from sklearn.neighbors import NearestNeighbors
from Denoise_Projector import Denoise_Projector

class KNN_for_inference:
    def __init__(self, wts_path):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"        

        self.model = Denoise_Projector(in_dim=2048, hidden=2048, out_dim=1024).to(self.device)
        state = torch.load(wts_path, map_location=self.device)
        self.model.load_state_dict(state)
        self.model.eval()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"


    def project_embeddings(self, embeddings):

        e = torch.tensor(embeddings, dtype=torch.float32)
        e = e.reshape(e.shape[0], -1)  
        with torch.no_grad():
                outputs = self.model(e.to(self.device))

        return outputs.detach().cpu().numpy()
    def kth_nearest_neighbour(self, embeddings, k=15):
        nn_ = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(embeddings)
        dist, _ = nn_.kneighbors(embeddings)
        kth_nearest = dist[:, -1] 
        return list(kth_nearest)
         

    def sorted_kth_neighbour(self, embeddings, k=15, ):
        kth_nearest = self.kth_nearest_neighbour(embeddings, k) #distances to the kth nearest neighbour
        kth_nearest_sorted = sorted(enumerate(kth_nearest), key=lambda x: x[1]) #list of (index, distance_value)
        return kth_nearest_sorted

    def bottom_steps(self, p, embeddings, k = 15):
        kth_neigh_sorted = self.sorted_kth_neighbour(embeddings, k)
        p_ = math.ceil(p*len(kth_neigh_sorted)/100)
        B = kth_neigh_sorted[-1:-p_-1:-1]
        steps = [s[0] for s in B ]
        #print(dic)
        return steps
        


        