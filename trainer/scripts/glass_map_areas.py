"""Glass map with SCHOTT family areas (nearest catalog glass, scale 8 vd / 0.05 nd) and the run-6 objective glasses.
Data: optiland/database (refractiveindex.info, CC0). Run: .venv/bin/python trainer/scripts/glass_map_areas.py"""
import glob, os, re, json, math, collections
import numpy as np, yaml
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
D="/media/linuxmachine/SSDVolume1/optivibe-gym/optiland/database/data-nk/glass/schott"
FAM=["LASF","LAF","LAK","BASF","BAF","BALF","BAK","SSK","PSK","PK","FK","SK","BK","KZFS","KF","LLF","LF","SF","F","K","ZK"]
def family(name):
    n=re.sub(r"^(N|P|H|L)-","",name.upper())
    for f in FAM:
        if n.startswith(f): return f
    return None
def n_of(c,l):
    c=[float(x) for x in c.split()]; s=1+c[0]
    for i in range(1,len(c)-1,2): s+=c[i]*l*l/(l*l-c[i+1])
    return math.sqrt(s)
G=[]
for p in glob.glob(D+"/*.yml"):
    name=os.path.basename(p)[:-4]; f=family(name)
    if not f: continue
    d=yaml.safe_load(open(p))
    fm=[x for x in d["DATA"] if str(x["type"]).strip()=="formula 2"]
    if not fm: continue
    c=fm[0]["coefficients"]
    nd,nF,nC=(n_of(c,l) for l in (0.5875618,0.4861327,0.6562725))
    G.append((name,f,nd,(nd-1)/(nF-nC)))
fams=sorted({g[1] for g in G}); print(len(G),"glasses",len(fams),"families",collections.Counter(g[1] for g in G))
X=np.array([[g[3],g[2]] for g in G]); fi=np.array([fams.index(g[1]) for g in G])
SC=np.array([8.0,0.05])  # vd, nd scale for nearest-glass distance
def classify(vd,nd):
    d=(((X-[vd,nd])/SC)**2).sum(1); return fams[fi[d.argmin()]], math.sqrt(d.min())
# objective glasses
rows=[json.loads(l) for f in glob.glob(os.path.expanduser("~/optivibe-training/data/patent_gym_microscope-staged/*/*.jsonl")) for l in open(f)]
O=[]
for r in rows:
    for s in r["surfaces"]:
        m=s.get("material")
        if s.get("role") in ("object","object_space","image"): continue
        if isinstance(m,dict) and m.get("nd") and m.get("vd") and m["nd"]>1.01: O.append((m["nd"],m["vd"]))
O=sorted(set(O)); cls=[classify(v,n) for n,v in O]
print(len(O),"distinct objective glasses; family counts",collections.Counter(c for c,_ in cls))
far=[(n,v,c,round(d,2)) for (n,v),(c,d) in zip(O,cls) if d>1]; print("far from any catalog glass (>1 ellipse):",len(far),far[:15])
# background regions
vv,nn=np.meshgrid(np.linspace(15,100,500),np.linspace(1.40,2.05,400))
P=np.stack([vv.ravel(),nn.ravel()],1); idx=np.empty(len(P),int)
for i in range(0,len(P),20000):
    d=(((P[i:i+20000,None,:]-X[None])/SC)**2).sum(2); idx[i:i+20000]=fi[d.argmin(1)]
cmap=ListedColormap(plt.cm.tab20(np.linspace(0,1,20)).tolist()+[(0.8,0.8,0.8,1)])
fig,ax=plt.subplots(figsize=(13,8),dpi=90)
ax.imshow(idx.reshape(vv.shape),origin="lower",extent=(15,100,1.40,2.05),aspect="auto",cmap=cmap,alpha=0.35,vmin=0,vmax=20,interpolation="nearest")
ax.scatter(X[:,0],X[:,1],c=fi,cmap=cmap,vmin=0,vmax=20,s=14,edgecolors="k",linewidths=0.3,label="SCHOTT glasses")
for k,f in enumerate(fams):
    m=X[fi==k].mean(0); ax.text(m[0],m[1],f,fontsize=10,weight="bold",ha="center",va="center")
o=np.array([[v,n] for n,v in O]); ax.scatter(o[:,0],o[:,1],marker="x",c="k",s=22,label=f"objective glasses ({len(O)} distinct, 85 objectives)")
ax.set_xlim(100,15); ax.set_ylim(1.40,2.05); ax.set_xlabel("Abbe number vd"); ax.set_ylabel("index nd")
ax.set_title("Glass map: SCHOTT family areas (each point belongs to its nearest catalog glass's family)\nrun 6 glass match = the inserted glass lands in the same area as the removed one")
ax.legend(loc="upper right"); ax.grid(alpha=0.3); fig.tight_layout()
out=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","docs","artifacts","glass-map-schott-areas.png"); fig.savefig(out); print(out)
