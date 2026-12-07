# Charts for the final doc (v9). All numbers are copied from saved result files (see the v8 doc, section 13).
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, numpy as np
from matplotlib.patches import FancyBboxPatch, Patch
OUT='/tmp/claude-0/-home-user/63f2e648-8eba-5c13-9082-845e448af74e/scratchpad/doc9/'
NAVY='#1f3a5f'; ORANGE='#c2571a'; GREY='#b8bec6'; DARK='#333333'; LIGHT='#8fa3b8'
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'font.family':'DejaVu Sans'})
# 1 flow
fig,ax=plt.subplots(figsize=(7.4,2.7)); ax.axis('off')
boxes=[('1. Existing detectors','Can they catch AI text\nthey never saw in training?','Normal AI text: yes\n(F1 .93 to .99)\nParaphrased AI: no\n(F1 .41 to .66)',ORANGE),
       ('2. Rewriting (RAiDAR)','Can "rewrite and measure\nthe change" catch it cheaply?','No. AUC .553.\nWorks only on\nGemini text',ORANGE),
       ('3. Our method','Does training with hard cases\nfix the paraphrase gap?','Yes, on all 10 models.\nMore false alarms,\nthen hard negatives\ncut them again',NAVY)]
for i,(t,q,a,c) in enumerate(boxes):
    x=0.005+i*0.345
    ax.add_patch(FancyBboxPatch((x,0.03),0.29,0.94,boxstyle='round,pad=0.01,rounding_size=0.03',fc='white',ec=c,lw=1.6,transform=ax.transAxes))
    ax.text(x+0.145,0.88,t,ha='center',va='center',fontsize=9,fontweight='bold',color=c,transform=ax.transAxes)
    ax.text(x+0.145,0.66,q,ha='center',va='center',fontsize=7.2,color=DARK,transform=ax.transAxes)
    ax.text(x+0.145,0.30,a,ha='center',va='center',fontsize=7.2,fontweight='bold',color=c,transform=ax.transAxes,linespacing=1.3)
    if i<2: ax.annotate('',xy=(x+0.345,0.5),xytext=(x+0.297,0.5),xycoords='axes fraction',arrowprops=dict(arrowstyle='->',lw=1.5,color=DARK))
plt.savefig(OUT+'v9_flow.png',dpi=200,bbox_inches='tight'); plt.close()
# 2 paraphrase F1 plain -> +hard -> +hard+HN (classical: seed 42 all folds; CNN: 3 seeds)
models=['LR','SVM','RF','NB','CNN (1 MB)']
plain=[.543,.579,.601,.551,.541]; hard=[.633,.674,.643,.580,.639]; hn=[.640,.686,.648,.569,.655]
x=np.arange(len(models)); w=.26
fig,ax=plt.subplots(figsize=(7.2,3.2))
for k,(vals,c,lab) in enumerate([(plain,GREY,'Plain (Track A recipe)'),(hard,LIGHT,'+ hard cases'),(hn,NAVY,'+ hard cases + hard negatives')]):
    ax.bar(x+(k-1)*w,vals,w,color=c,label=lab)
    for i,v in enumerate(vals): ax.text(x[i]+(k-1)*w,v+.004,f'{v:.2f}',ha='center',fontsize=7)
ax.set_xticks(x); ax.set_xticklabels(models); ax.set_ylim(.4,.75); ax.set_ylabel('Macro-F1 on paraphrased AI set')
ax.legend(frameon=False,fontsize=7.5,loc='upper left',ncol=3)
plt.tight_layout(); plt.savefig(OUT+'v9_para_f1.png',dpi=200,bbox_inches='tight'); plt.close()
# 3 false alarms
fa_plain=[17,24,37,27,27]; fa_hard=[30,35,55,38,47]; fa_hn=[23,24,19,31,36]
fig,ax=plt.subplots(figsize=(7.2,3.2))
for k,(vals,c,lab) in enumerate([(fa_plain,GREY,'Plain'),(fa_hard,LIGHT,'+ hard cases'),(fa_hn,NAVY,'+ hard cases + hard negatives')]):
    ax.bar(x+(k-1)*w,vals,w,color=c,label=lab)
    for i,v in enumerate(vals): ax.text(x[i]+(k-1)*w,v+.8,f'{v}%',ha='center',fontsize=7)
ax.set_xticks(x); ax.set_xticklabels(models); ax.set_ylim(0,66); ax.set_ylabel('Human texts wrongly flagged as AI (%)')
ax.legend(frameon=False,fontsize=7.5,loc='upper left',ncol=3)
plt.tight_layout(); plt.savefig(OUT+'v9_fa.png',dpi=200,bbox_inches='tight'); plt.close()
# 4 cross-rewriter, 3 AIs: edits on AI text divided by edits on human text (300 topics)
M=np.array([[.98,.94,.43],[.87,.29,.12],[.56,.48,.19]]); names=['Gemini','DeepSeek','ChatGPT']
fig,ax=plt.subplots(figsize=(5.2,3.0)); im=ax.imshow(M,cmap='Blues_r',vmin=0,vmax=1.1)
ax.set_xticks(range(3)); ax.set_xticklabels([n+'\nwrote it' for n in names],fontsize=8); ax.set_yticks(range(3)); ax.set_yticklabels([n+' edits' for n in names],fontsize=8)
for i in range(3):
    for j in range(3):
        ax.text(j,i,f'{M[i,j]:.2f}',ha='center',va='center',fontsize=10,fontweight='bold' if i==j else 'normal',color='white' if M[i,j]<.5 else DARK)
        if i==j: ax.add_patch(plt.Rectangle((j-.5,i-.5),1,1,fill=False,ec=ORANGE,lw=2.5))
ax.set_title('Edits on AI text ÷ edits on human text (lower = left more untouched)',fontsize=8)
ax.spines[:].set_visible(False); plt.tight_layout(); plt.savefig(OUT+'v9_cross.png',dpi=200,bbox_inches='tight'); plt.close()
# 5 transformers
tm=['BanglaBERT\nfull','BanglaBERT\nLoRA','IndicBERT v2','MuRIL','XLM-R full']
F={'Track A (plain)':[.659,.411,.599,.613,.575],'+ hard cases':[.748,.783,.724,.700,.595],'+ hard cases + hard negatives':[.797,.813,.761,.756,.656]}
A_={'Track A (plain)':[29.3,31.3,28.3,23.6,28.2],'+ hard cases':[42.7,33.8,45.7,53.3,67.8],'+ hard cases + hard negatives':[23.7,21.4,32.1,36.4,55.0]}
x=np.arange(5); w=.26; fig,(a1,a2)=plt.subplots(1,2,figsize=(7.4,3.0))
for k,(lab,c_) in enumerate(zip(F,[GREY,LIGHT,NAVY])):
    a1.bar(x+(k-1)*w,F[lab],w,color=c_,label=lab); a2.bar(x+(k-1)*w,A_[lab],w,color=c_)
    for i,v in enumerate(F[lab]): a1.text(x[i]+(k-1)*w,v+.006,f'{v:.2f}'[1:],ha='center',fontsize=5.8)
    for i,v in enumerate(A_[lab]): a2.text(x[i]+(k-1)*w,v+.8,f'{v:.0f}',ha='center',fontsize=5.8)
for a in (a1,a2): a.set_xticks(x); a.set_xticklabels(tm,fontsize=6.8)
a1.set_ylim(.35,.9); a1.set_title('Paraphrase macro-F1 (higher is better)',fontsize=8.5); a2.set_ylim(0,75); a2.set_title('Human texts wrongly flagged, % (lower is better)',fontsize=8.5)
fig.legend(*a1.get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False,fontsize=7.5,bbox_to_anchor=(0.5,-0.04))
plt.tight_layout(rect=(0,0.06,1,1)); plt.savefig(OUT+'v9_big.png',dpi=200,bbox_inches='tight'); plt.close()
print('charts ok')
# 6 THE lead claim: paraphrase-set AUC, plain -> hard cases + hard negatives, all 10 model types
# (transformers + classical: seed 42, 5 folds, vs Track A seed 42; CNN: 3 seeds). Source: final-audit/notes/results_claim_strength.md
mods=['BanglaBERT LoRA','BanglaBERT full','MuRIL','IndicBERT v2','SVM','RF','XLM-R full','LR','CNN (1 MB)','NB']
a=[.501,.715,.679,.662,.644,.646,.631,.629,.596,.592]; b=[.867,.856,.837,.826,.759,.752,.746,.718,.715,.612]
fig,ax=plt.subplots(figsize=(7.2,4.0)); y=np.arange(len(mods))[::-1]
for yi,p,q in zip(y,a,b):
    ax.plot([p,q],[yi,yi],color='#c9d3de',lw=2,zorder=1)
    ax.scatter([p],[yi],s=46,color='#9aa3ad',zorder=2,edgecolor='white',linewidth=1.5)
    ax.scatter([q],[yi],s=46,color=NAVY,zorder=3,edgecolor='white',linewidth=1.5)
    ax.text(p-.008,yi,f'{p:.3f}',ha='right',va='center',fontsize=7.5,color='#555555')
    ax.text(q+.008,yi,f'{q:.3f}  (+{q-p:.3f})',ha='left',va='center',fontsize=7.5,color=DARK)
ax.axvline(.5,color='#999999',lw=.8,ls=':'); ax.text(.503,len(mods)-.45,'coin flip',fontsize=7,color='#777777')
ax.set_yticks(y); ax.set_yticklabels(mods); ax.set_xlim(.45,1.0); ax.set_xlabel('AUC on the paraphrase set (higher = better ranking of AI above human)')
ax.grid(axis='x',color='#eeeeee',lw=.6); ax.set_axisbelow(True)
ax.scatter([],[],s=46,color='#9aa3ad',label='Plain model (Track A recipe)'); ax.scatter([],[],s=46,color=NAVY,label='+ hard cases + hard negatives')
ax.legend(frameon=False,fontsize=7.5,loc='lower right')
plt.tight_layout(); plt.savefig(OUT+'v9_claim.png',dpi=200,bbox_inches='tight'); plt.close()
