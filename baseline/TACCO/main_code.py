import os
import scanpy as sc
import tacco as tc
import numpy as np
from scipy.sparse import issparse

def set_global_seed(seed):
    """设置全局随机种子"""
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except:
        pass

def ensure_adata_integer_counts(adata):
    """将 AnnData.X 转为非负整数计数，满足 TACCO 的输入要求。"""
    if issparse(adata.X):
        x = adata.X.tocsr(copy=True)
        if x.nnz > 0:
            x.data = np.rint(np.clip(x.data, 0, None)).astype(np.int64)
            x.eliminate_zeros()
        adata.X = x
    else:
        x = np.asarray(adata.X)
        adata.X = np.rint(np.clip(x, 0, None)).astype(np.int64)
    return adata

def build_seeded_tacco_reference(reference, cell_key, seed=None, sample_frac=0.85):
    """按细胞类型分层采样参考集，给 TACCO-OT 引入可控的 seed 变化。"""
    if cell_key not in reference.obs.columns:
        raise KeyError(f"TACCO 需要的细胞类型列不存在: {cell_key}")

    rng = np.random.default_rng(seed)
    sampled_idx = []

    # 分层 bootstrap：每个细胞类型都采样，避免类别丢失。
    for _, obs_df in reference.obs.groupby(cell_key, observed=False):
        idx = obs_df.index.to_numpy()
        n = len(idx)
        if n == 0:
            continue

        k = max(1, int(np.ceil(n * sample_frac)))
        chosen = rng.choice(idx, size=k, replace=True)
        sampled_idx.extend(chosen.tolist())

    if not sampled_idx:
        raise ValueError("TACCO 参考集分层采样失败: 未获得任何样本")

    sampled_ref = reference[sampled_idx, :].copy()
    sampled_ref.obs_names_make_unique()
    return sampled_ref

def train_TACCO(sc_file, st_file, output_dir, cell_key='celltype', seed=None):
    print("-------------TACCO模型开始-----------------")
    if seed is not None:
        set_global_seed(seed)

    # 创建输出目录
    output_file_path = os.path.join(output_dir, 'TACCO')
    if not os.path.exists(output_file_path):
        os.makedirs(output_file_path)
    
    # 加载数据
    adata = sc.read_h5ad(st_file)
    reference = sc.read_h5ad(sc_file)
    reference = build_seeded_tacco_reference(reference, cell_key, seed=seed, sample_frac=0.85)

    # TACCO 要求非负整数 counts。
    adata = ensure_adata_integer_counts(adata)
    reference = ensure_adata_integer_counts(reference)
    
    # 运行TACCO
    # annotation_key 是参考集里的细胞类型标签
    # result_key 是结果保存在obsm里的键名
    tc.tl.annotate(
        adata,
        reference,
        annotation_key=cell_key,
        result_key='tacco_composition',
        method='OT',
        bisections=0,
    )
    
    # 提取结果并保存
    # TACCO的结果在obsm中是一个DataFrame
    result_df = adata.obsm['tacco_composition']
    # 确保索引与原始数据一致
    result_df.index = adata.obs_names
    result_df.to_csv(os.path.join(output_file_path, 'TACCO_result.csv'))
    
    print("-------------TACCO模型结束-----------------\n")

main = train_TACCO
