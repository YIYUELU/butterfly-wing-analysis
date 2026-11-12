# Part of the shared butterfly pipeline; launched by main.py.

# ============================================================

# ============================================================
all_names = sorted(set(manifest['species'].astype(str).str.strip()))
if 'UNSEEN_SAMPLES' in globals():
    all_names += [v['species'] for v in UNSEEN_SAMPLES.values()]
unknown_names = sorted({s for s in all_names if family_of(s) is None})
print('待绘图物种名称数：', len(set(all_names)))
print('科分布：')
print(pd.Series([family_of(s) or '未映射' for s in set(all_names)]).value_counts().to_string())
if unknown_names:
    print('❌ 未映射物种：', unknown_names)
    raise ValueError('请在 FAMILY_OVERRIDES 中补充这些名称，之后重新执行配置与绘图')
print('✅ 当前数据全部匹配六科。若旧图仍出现灰色“未映射”，请重新运行绘图Cell，旧PNG不会自动更新。')

from scipy.spatial.distance import pdist,squareform
from scipy.cluster.hierarchy import linkage,dendrogram,to_tree
from scipy.stats import rankdata,spearmanr
from sklearn.feature_selection import VarianceThreshold
from sklearn.decomposition import PCA
from matplotlib import cm,colors
from IPython.display import display,Image as NotebookImage
import matplotlib.pyplot as plt



def dendro(Z, names, file, title, leaf_colors=None, fig_height=None):
    """Dendro."""
    from matplotlib.lines import Line2D
    names = list(map(str, names))
    unknown = sorted({x for x in names if family_of(x) is None})
    if unknown:
        raise ValueError('树中存在未映射物种，需检查FAMILY_SPECIES/FAMILY_OVERRIDES：' + repr(unknown))
    height = fig_height or max(7.0, len(names) * .24)
    fig, ax = plt.subplots(figsize=(15, height))
    d = dendrogram(Z, labels=names, orientation='right', ax=ax,
                   color_threshold=0,
                   link_color_func=family_branch_color_func(Z, names),
                   above_threshold_color='#8C929B',
                   leaf_font_size=7.5 if len(names)>60 else 10)
    for tick in ax.get_yticklabels():
        name = tick.get_text()
        tick.set_color(species_color(name))
        if 'unseen' in name.lower(): tick.set_fontweight('bold')
        if 'CN_FONT' in globals(): tick.set_fontproperties(CN_FONT)
    
    if len(names) <= 140:
        for icoord, dcoord in zip(d['icoord'], d['dcoord']):
            left, right = float(dcoord[0]), float(dcoord[1])
            
            if right-left >= 0.018:
                ax.text((left+right)/2, icoord[1]+1.7, f'{right-left:.3f}',
                        fontsize=5.1, ha='center', va='bottom', color='#777777')
    fams = list(dict.fromkeys(family_of(x) for x in names))
    handles = [Line2D([0], [0], color=FAMILY_COLORS[f], lw=2.5, label=f) for f in fams]
    handles.append(Line2D([0], [0], color='#8C929B', lw=2.5, label='跨科混合分支'))
    lg = ax.legend(handles=handles, title='科（固定颜色）', loc='upper center',
                   bbox_to_anchor=(.50, -.03), ncol=min(4,len(handles)), frameon=False, fontsize=8)
    if 'CN_FONT' in globals():
        lg.get_title().set_fontproperties(CN_FONT)
        for t in lg.get_texts(): t.set_fontproperties(CN_FONT)
    ax.set_title(title, fontsize=13)
    ax.set_xlabel('UPGMA distance (cosine dissimilarity)')
    ax.grid(axis='x', alpha=.12, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    fig.savefig(file, dpi=220, bbox_inches='tight')
    fig.savefig(file.with_suffix('.svg'), bbox_inches='tight')
    fig.savefig(file.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(fig)

def newick(Z,names):
    def walk(node,parent=None):
        h=float(node.dist)/2
        ext='' if parent is None else f':{max(parent-h,0):.9g}'
        if node.is_leaf():return "'"+str(names[node.id]).replace("'","''")+"'"+ext
        return '('+walk(node.left,h)+','+walk(node.right,h)+')'+ext
    return walk(to_tree(Z))+';'

def save_tree(D,names,folder,title,draw=False,color=None):
    folder.mkdir(parents=True,exist_ok=True)
    D=np.asarray(D,dtype=np.float64);D=(D+D.T)/2;D=np.clip(D,0,2)
    np.fill_diagonal(D,0)
    pd.DataFrame(D,index=names,columns=names).to_csv(folder/'距离矩阵.csv',encoding='utf-8-sig')
    Z=linkage(squareform(D,checks=True),method='average',optimal_ordering=True)
    np.save(folder/'linkage.npy',Z)
    (folder/'UPGMA.nwk').write_text(newick(Z,names),encoding='utf-8')
    if draw:dendro(Z,names,folder/'UPGMA.png',title,color)
    return Z

def draw_heatmap(species,feats,labels,dest,title):
    idx=np.argsort(labels,kind='stable')
    mat=np.asarray(feats,dtype=np.float64)[idx]
    
    mat=(mat-mat.mean(0))/(mat.std(0)+1e-8)
    fig,ax=plt.subplots(figsize=(23,max(7,len(species)*.22)))
    im=ax.imshow(mat,aspect='auto',interpolation='nearest',cmap='coolwarm',vmin=-2.5,vmax=2.5)
    ordered=[species[i] for i in idx]
    labs=[labels[i] for i in idx]
    ax.set_yticks(range(len(species)),ordered,fontsize=6 if len(species)>70 else 8)
    ax.set_xlabel(f'All feature dimensions (0–{mat.shape[1]-1})');ax.set_title(title)
    for k in range(1,len(labs)):
        if labs[k]!=labs[k-1]:ax.axhline(k-.5,color='black',lw=1.1)
    fig.colorbar(im,ax=ax,fraction=.018,pad=.01,label='Column z-score (plot only)')
    fig.tight_layout();fig.savefig(dest,dpi=160,bbox_inches='tight');plt.close(fig)

def save_umap(X, groups, split, dest, title, labels=None, n_neighbors=15):
    """Save umap."""
    if len(X) < 4:
        print('UMAP样本少于4，跳过', title)
        return
    import umap
    from matplotlib.lines import Line2D
    X = np.asarray(X, dtype=np.float32)
    groups = [str(g) if g is not None else '未映射' for g in groups]
    if not np.isfinite(X).all(): raise ValueError('UMAP输入含NaN/Inf')
    unknown = sorted({str(lab) for lab,g in zip((labels if labels is not None else []),groups) if g not in FAMILY_COLORS})
    if unknown:
        raise ValueError('UMAP含未映射物种：'+repr(unknown)+'。请在FAMILY_OVERRIDES中逐一标注')
    if set(groups) - set(FAMILY_COLORS):
        raise ValueError('UMAP存在未知科：'+repr(sorted(set(groups)-set(FAMILY_COLORS))))
    keep = min(UMAP_N_FEATURES, X.shape[1])
    selected = np.sort(np.argsort(X.var(axis=0))[-keep:])
    X500 = X[:, selected]
    reducer = umap.UMAP(n_neighbors=min(n_neighbors,len(X)-1), min_dist=.12,
                        metric='cosine', random_state=CFG['seed'], n_components=2)
    coords = reducer.fit_transform(X500)
    df = pd.DataFrame({'x':coords[:,0], 'y':coords[:,1], 'family':groups, 'split':split})
    if labels is not None: df['species'] = list(map(str,labels))
    df.to_csv(dest.with_suffix('.csv'), index=False, encoding='utf-8-sig')
    fig, ax = plt.subplots(figsize=(18,12) if len(X) <= 200 else (14,10))
    for fam in FAMILY_COLORS:
        mask = np.array([x==fam for x in groups])
        if mask.any():
            ax.scatter(coords[mask,0], coords[mask,1], s=34 if len(X)<=200 else 4,
                       c=FAMILY_COLORS[fam], alpha=.92 if len(X)<=200 else .62,
                       linewidths=0, rasterized=len(X)>200, zorder=3)
    if labels is not None and len(X)<=200:
        for (x,y,name,fam) in zip(coords[:,0],coords[:,1],labels,groups):
            t=ax.annotate(str(name), (x,y), xytext=(3,4), textcoords='offset points',
                          fontsize=7.0, color=FAMILY_COLORS[fam])
            if 'CN_FONT' in globals(): t.set_fontproperties(CN_FONT)
    handles=[Line2D([0],[0], marker='o', linestyle='', markersize=8,
                    color=FAMILY_COLORS[f], label=f) for f in FAMILY_COLORS if f in groups]
    lg=ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.005,1),
                 title='科（固定颜色）', frameon=False, fontsize=10)
    if 'CN_FONT' in globals():
        lg.get_title().set_fontproperties(CN_FONT)
        for t in lg.get_texts():t.set_fontproperties(CN_FONT)
    ax.set(title=title, xlabel='UMAP 1', ylabel='UMAP 2')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(alpha=.12, linestyle='--')
    fig.tight_layout()
    fig.savefig(dest, dpi=300, bbox_inches='tight')
    fig.savefig(dest.with_suffix('.svg'), bbox_inches='tight')
    fig.savefig(dest.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(fig)


rng=np.random.default_rng(CFG['seed'])
selected_all=np.flatnonzero(np.ones(len(manifest),dtype=bool) if TREE_INPUT_SPLIT=='all'
    else manifest.experiment_split.eq(TREE_INPUT_SPLIT).to_numpy())
if not len(selected_all):raise ValueError('TREE_INPUT_SPLIT中没有任何数据')
if UMAP_MAX_CHUNKS>0 and ENABLE_CHUNK_UMAP:
    
    per_species=max(1,int(np.ceil(UMAP_MAX_CHUNKS/max(1,len(CLASSES)))))
    selected=[]
    for sp,group in manifest.iloc[selected_all].groupby('species').indices.items():
        global_ix=selected_all[np.asarray(group)]
        selected.extend(rng.choice(global_ix,size=min(len(global_ix),per_species),replace=False).tolist())
    selected=np.array(sorted(selected),dtype=int)
else:selected=np.array([],dtype=int)
print('UMAP图块抽样:',len(selected))
