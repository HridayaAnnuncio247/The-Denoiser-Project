from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
import json


path = "/kaggle/input/datasets/hridayaannuncio24x7/hallucinator-dataset-final/Hallucinator_dataset (8).json"

with open(path, "r", encoding="utf-8") as f:
    dataset = json.load(f)

X_old = [] #embeddings of last answer token before noisy steps are filtered
X_new = [] #embeddings of last answer token after noisy steps are filtered
Y = []	   #Hallucination = 1 else 0
for d in dataset:
    X_old.append(d["old_embedding"])
    X_new.append(d["last_token_hidden_state"])
    Y.append(int(d["predicted_ans"]!=d["actual_ans"]))
    #print(d["Hallucination"], int(d["Hallucination"]), d["predicted_ans"],  d["actual_ans"])
#print(X_old[0] == X_new[0])
#print(len(Y))

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

model = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=50))

#pre filtering
print("pre filtering")
# Accuracy across folds
acc_scores = cross_val_score(model, X_old, Y, cv=cv, scoring="accuracy")
print("Fold accuracies:", acc_scores)
print("Mean accuracy:", acc_scores.mean())

# ROC-AUC across folds (useful for binary/imbalanced classification)
auc_scores = cross_val_score(model, X_old, Y, cv=cv, scoring="roc_auc")
print("Fold AUCs:", auc_scores)
print("Mean AUC:", auc_scores.mean())

#post filtering
print("post filtering")
# Accuracy across folds
acc_scores = cross_val_score(model, X_new, Y, cv=cv, scoring="accuracy")
print("Fold accuracies:", acc_scores)
print("Mean accuracy:", acc_scores.mean())

# ROC-AUC across folds (useful for binary/imbalanced classification)
auc_scores = cross_val_score(model, X_new, Y, cv=cv, scoring="roc_auc")
print("Fold AUCs:", auc_scores)
print("Mean AUC:", auc_scores.mean())
