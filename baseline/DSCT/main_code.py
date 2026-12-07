import os
import tempfile
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.sparse import csr_matrix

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

def ensure_adata_x_csr(adata):
    """确保 AnnData.X 为 CSR 稀疏矩阵，兼容 DSCT 内部的 todense 调用。"""
    if hasattr(adata.X, 'tocsr'):
        adata.X = adata.X.tocsr()
    else:
        adata.X = csr_matrix(np.asarray(adata.X))
    return adata

def train_DSCT(sc_file, st_file, output_dir, cell_key='celltype', seed=None):
    print("-------------DSCT模型开始-----------------")
    if seed is not None:
        set_global_seed(seed)

    output_file_path = os.path.join(output_dir, 'DSCT')
    os.makedirs(output_file_path, exist_ok=True)

    sc_data = ensure_adata_x_csr(sc.read_h5ad(sc_file))
    st_data = ensure_adata_x_csr(sc.read_h5ad(st_file))
    st_obs_names = st_data.obs_names.copy()

    if cell_key not in sc_data.obs.columns:
        raise KeyError(f"DSCT 需要的细胞类型列不存在: {cell_key}")

    from src import DSCT_load as dsct_load
    from src import DSCT_train as dsct_train

    use_select = True
    gene_number = 120
    train_num = 80
    num_classes = len(set(sc_data.obs[cell_key]))

    with tempfile.TemporaryDirectory(prefix='dsct_tmp_') as tmp_dir:
        result_save_path = os.path.join(tmp_dir, 'probabilities')
        model_save_path = os.path.join(tmp_dir, 'dsct_model')
        plot_save_path = os.path.join(tmp_dir, 'plot')

        sc_data, st_data = dsct_load.fmap_load(sc_data, st_data, cell_key, gene_number, use_select, seed=seed)
        dsct_train.fmap_train(
            sc_data,
            st_data,
            result_save_path,
            model_save_path,
            plot_save_path,
            train_num,
            num_classes,
            cell_key,
            seed=seed,
        )

        raw_result_path = result_save_path + '_2.csv'
        if not os.path.exists(raw_result_path):
            raise FileNotFoundError(f"DSCT 结果文件未生成: {raw_result_path}")

        result_df = pd.read_csv(raw_result_path)
        if len(result_df) != len(st_obs_names):
            raise ValueError(
                f"DSCT 结果行数({len(result_df)})与空间点数量({len(st_obs_names)})不一致"
            )

        # 与 Cell2location 等方法保持一致: index 为 ST 的 obs_names。
        result_df.index = st_obs_names
        result_df.to_csv(os.path.join(output_file_path, 'DSCT_result.csv'))

    print("-------------DSCT模型结束-----------------\n")

main = train_DSCT
