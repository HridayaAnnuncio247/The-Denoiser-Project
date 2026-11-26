import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader, random_split
import json


class Denoise_Projector(nn.Module):
    def __init__(self, in_dim, hidden, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
    
    def load_dataset(self, path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
            
    def forward(self, x):
        return self.net(x)

    def cosine_similarity_same(self, e):
        sim_matrix = F.normalize(e, dim=-1) @ F.normalize(e, dim=-1).T
        #print(sim_matrix)
        # strictly below the diagonal (diagonal excluded)
        n = e.shape[0]
        below_sum = torch.tril(sim_matrix, diagonal=-1).sum()
        #print("below sum", below_sum)
        #print("n",n)
        avg_ = below_sum/(n*(n-1)/2)
        return avg_


    def cosine_similarity_different(self, e1, e2):
        """
        """

        sim_matrix = F.normalize(e1, dim=-1) @ F.normalize(e2, dim=-1).T
        # strictly below the diagonal (diagonal excluded)
        avg_ = sim_matrix.mean()
        return avg_

    def L_compact(self, top):
        """
        """
        sim = self.cosine_similarity_same(top)
        #print("lc", 1-sim)
        return (1-sim)

    def L_disperse(self, bottom, lambda_disperse = 0.6):
        sim = self.cosine_similarity_same(bottom)
        #print("ls", sim)
        loss = lambda_disperse * sim
        #print("ld", loss)
        return loss
        
    def L_separate(self, top, bottom, lambda_separate = 0.6):
        sim = self.cosine_similarity_different (top, bottom)
        #print("ls", sim)
        loss = lambda_separate * sim   
        #print("ls", loss)
        return loss

    
    def Loss_(self, top, bottom, lambda_disperse = 0.6, lambda_separate =0.6):
        """
        """
        total_loss = self.L_compact(top) + self.L_disperse(bottom, lambda_disperse) + self.L_separate(top, bottom, lambda_separate)
        #print(total_loss)
        return total_loss

    def batch_loss(self, items, device, lam_d=0.6, lam_s=0.6):
        losses = []
        for it in items:
            #print(it["id_"])
            z_top = self(it["TopM"].to(device))
            z_bottom = self(it["BottomM"].to(device))
            losses.append(self.Loss_(z_top, z_bottom))
        return torch.stack(losses).mean()



    def split_dataset(self, dataset, val = 0.2 ):
        n_val = int(val * len(dataset))
        train_ds, val_ds = random_split(dataset, 
                                        [len(dataset) - n_val, n_val],
                                        generator=torch.Generator().manual_seed(0),)
        return train_ds, val_ds
        
    def to_matrix(self,emb_list, device):
        # emb_list: list of [[...2048 floats...]] items, each shaped (1, 2048)
        x = torch.tensor(emb_list, dtype=torch.float32)   # -> (n, 1, 2048)
        #x = x.reshape(x.shape[0], -1)                     # -> (n, 2048)
        #print(x.shape)
        return x

    def prepare_data(self, records):

        for rec in records:
            rec["TopM"] = self.to_matrix(rec["Top"], self.device)
            rec["BottomM"] = self.to_matrix(rec["Bottom"], self.device)

        return records
    

    def project(self, train_item):
        """
        """
        top = self(item["TopM"])        # (n_top, d')
        bottom = self(item["BottomM"])  # (n_bottom, d')
        return top, bottom
        
        
    def train_model(self, train_ds, val_ds, epochs = 100,  batch_size=16, lr=1e-3,weight_decay=1e-5,):
        device = next(self.parameters()).device
        opt = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        early_stop = 10
        bad_val_loss = 0
        
        best_val = float("inf")
        for epoch in range(epochs):
            
            self.train()
            order = torch.randperm(len(train_ds)).tolist() #randomizing order to get different alues in the batches in each epoch
            train_loss = 0.0
            for t in range(0, len(order), batch_size):
                batch = [train_ds[i] for i in order[t:t+batch_size]]
                opt.zero_grad()
                loss = self.batch_loss(batch, device)
                #top,bottom = self.project(t)
                #loss = Loss_(top,bottom)
                loss.backward()
                opt.step()
                train_loss += loss.item()*len(batch)
            train_loss = train_loss/len(train_ds)
            sched.step() #cosine decay
            # ---- validate ----
            self.eval()
            val_loss = 0.0
            with torch.no_grad():
                val_loss =  self.batch_loss(list(val_ds), device).item()
        
            print(f"epoch {epoch}: train {train_loss:.4f} | val {val_loss:.4f}")
        
            if val_loss < best_val:  # keep the best checkpoint
                best_val = val_loss
                torch.save(self.state_dict(), "best_wts_projector.pt")
                bad_val_loss = 0
            else:
                bad_val_loss += 1
                if bad_val_loss == early_stop:
                    print("Early stop")
                    break
    
        
