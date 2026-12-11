"""Contrôle indépendant des estimations et validation interne. Lancer depuis la racine."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, ndtr
from scipy.stats import rankdata

data = pd.read_csv("data/cardio_train_modified.csv", sep=";")
data.columns = data.columns.str.strip()
data["IMC"] = data.poids / (data.taille / 100)**2
data["groupe_2"] = (data.genre == 2).astype(int)
assert (data.groupe_2 == data.femme).all()
cols = ("age_annees taille arterielle_systolique arterielle_diastolique glucose "
        "cholesterol fumeur alcool groupe_2 actif_physiquement poids IMC").split()
assert data[cols+["cardio"]].notna().all().all()
assert set(data.cardio) == {0,1}
s, d = data.arterielle_systolique, data.arterielle_diastolique
order = (s>d) & (d>0)
# Partition fixe par indice de ligne. Même formule dans le script R.
idx = np.arange(len(data),dtype=np.int64)+1
test = ((idx*48271 % 2147483647 * 48271 % 2147483647 * 48271 % 2147483647) % 100) < 20
# Sensibilité aux extrêmes : seuils calculés uniquement sur l'apprentissage.
measures = data[["taille","poids","arterielle_systolique","arterielle_diastolique"]]
lo, hi = measures[order & ~test].quantile([.01,.99]).values
keep = order & ((measures>=lo)&(measures<=hi)).all(axis=1)
print("Bornes incluses",lo,hi,"Effectifs",order.sum(),keep.sum())
X0 = np.c_[np.ones(len(data)),data[cols]]
resid = data.cardio.values-X0@np.linalg.lstsq(X0,data.cardio.values,rcond=None)[0]
print("R² ajusté initial",1-resid.var()/data.cardio.values.var()*(len(data)-1)/(len(data)-X0.shape[1]))
print("VIF",dict(zip(cols,np.linalg.inv(data[cols].corr()).diagonal().round(3))))
out = Path("results")
out.mkdir(exist_ok=True)
rows=[]
for name, mask in [("ordre",order),("sensibilite",keep)]:
    # Une seule mesure de corpulence et deux indicatrices par variable ordinale.
    x = pd.get_dummies(data[cols].drop(columns=["taille","poids"]),
                       columns=["glucose","cholesterol"],drop_first=True,dtype=float)
    train=mask & ~test
    valid=mask & test
    X=np.c_[np.ones(len(x)),(x-x[train].mean())/x[train].std()]
    A=X[train]
    y=data.cardio.values[train]
    target=data.cardio.values[valid]
    for model,link in [("Logit",expit),("Probit",ndtr)]:
        b=np.zeros(A.shape[1])
        for it in range(100):
            eta=A@b
            p=np.clip(link(eta),1e-12,1-1e-12)
            der=p*(1-p) if model=="Logit" else np.exp(-eta**2/2)/np.sqrt(2*np.pi)
            weights=der**2/(p*(1-p))
            step=np.linalg.solve(A.T@(weights[:,None]*A),A.T@((y-p)*der/(p*(1-p))))
            b+=step
            if abs(step).max()<1e-9:
                break
        else:
            print(name,model,"non convergé")
            continue
        prob=link(X[valid]@b)
        n1=target.sum()
        auc=(rankdata(prob)[target==1].sum()-n1*(n1+1)/2)/n1/(len(target)-n1)
        if name=="sensibilite":
            import matplotlib.pyplot as plt
            o=np.argsort(-prob)
            t=target[o]
            ends=np.r_[prob[o][:-1]!=prob[o][1:],True]
            plt.plot(np.r_[0,(1-t).cumsum()[ends]/(len(t)-n1)],np.r_[0,t.cumsum()[ends]/n1],label=model,color="#a2272c" if model=="Logit" else "#006767",ls="-" if model=="Logit" else "--")
            if model=="Probit":
                plt.plot([0,1],[0,1],":",color="gray")
                plt.xlabel("1 − spécificité")
                plt.ylabel("Sensibilité")
                plt.legend(loc="lower right")
                plt.savefig(out/"roc.png",dpi=200,bbox_inches="tight")
        rows.append([name,model,len(y),len(target),auc,np.mean((target-prob)**2)])
result=pd.DataFrame(rows,columns=["analyse","modele","apprentissage","test","AUC","Brier"])
print(result)
result.to_csv(out/"validation_python.csv",index=False,float_format="%.8f")
