# Normalised self-recognition: each rewriter's edits on a text, divided by its edits on the human original (its own baseline).
# For each writer S: does the SAME AI (R=S) edit S's text relatively less than the other rewriters do? Topic bootstrap.
import pandas as pd, numpy as np
D=pd.read_csv('distances_3ai.csv').set_index('id'); AI=['gem','ds','gpt']; N=dict(gem='Gemini',ds='DeepSeek',gpt='ChatGPT')
print('topics with all 9+3 cells:', D[[f'{r}:{s}' for r in AI for s in AI+['X']]].notna().all(1).sum())
rng=np.random.RandomState(42); out=[]
for S in AI:
    m=(D[f'copy_{S}']!=True)&D[[f'{r}:{S}' for r in AI]+[f'{r}:X' for r in AI]].notna().all(1); d=D[m]; n=len(d)
    def ratio(dd,R): return dd[f'{R}:{S}'].mean()/dd[f'{R}:X'].mean()
    base={R:ratio(d,R) for R in AI}
    bs={R:[] for R in AI}
    for _ in range(3000):
        b=d.iloc[rng.randint(0,n,n)]
        for R in AI: bs[R].append(ratio(b,R))
    for R in AI:
        if R==S: continue
        diff=np.array(bs[R])-np.array(bs[S])   # >0: other AI edits S's text relatively MORE than S does
        out.append(dict(writer=N[S],own_ratio=round(base[S],2),other=N[R],other_ratio=round(base[R],2),gap=round(base[R]-base[S],2),
                        ci=f'[{np.percentile(diff,2.5):.2f}, {np.percentile(diff,97.5):.2f}]',n=n))
O=pd.DataFrame(out); print(O.to_string(index=False)); O.to_csv('self_recognition_normalised.csv',index=False)
print('\nratio table (edits on AI text / edits on human text), rows=rewriter, cols=writer')
print(pd.DataFrame({N[S]:{N[R]:D.loc[D[f"copy_{S}"]!=True,f"{R}:{S}"].mean()/D[f"{R}:X"].mean() for R in AI} for S in AI}).round(2).to_string())
