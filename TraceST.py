import os
from copy import deepcopy

import yaml
import torch
from torch import nn
import numpy as np
import torch.nn.functional as F
from torch.optim import Adam
from torch_geometric.data import Data
from torch.utils.data import DataLoader
from torch_geometric.loader import ClusterData, ClusterLoader
from torch_geometric.nn import SAGEConv


try:
    from .preprocess import *
    from .utils import *
    from .model import *
    from .model import gram_matrix, ReferenceAnchoredStyleTransfer
except ImportError:
    from preprocess import *
    from utils import *
    from model import *
    from model import gram_matrix, ReferenceAnchoredStyleTransfer


class TrustGuidedPolicy(nn.Module):
    """Policy network used to select trustworthy pseudo labels on the spatial graph."""
    def __init__(self, state_dim, hidden_dim=128):
        super(TrustGuidedPolicy, self).__init__()
        policy_hidden = max(hidden_dim // 2, 32)
        self.conv1 = SAGEConv(state_dim, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, hidden_dim)
        self.policy_head = nn.Sequential(
            nn.Linear(hidden_dim, policy_hidden),
            nn.ReLU(),
            nn.Linear(policy_hidden, 1),
            nn.Sigmoid()
        )

    def forward(self, state, edge_index, candidate_idx):
        # state: [N_all, state_dim], candidate_idx: [N_candidate]
        h = F.relu(self.conv1(state, edge_index))
        h = F.relu(self.conv2(h, edge_index))
        candidate_h = h[candidate_idx]
        keep_prob = self.policy_head(candidate_h).squeeze(-1)  # [N_candidate]
        keep_prob = keep_prob.clamp(min=1e-6, max=1.0 - 1e-6)
        return keep_prob



class TraceST:
    def __init__(
        self, 
        sc_file, 
        srt_file, 
        device='cuda', 
        seed=2024,
        # --- Architecture ---
        style_hidden_dims=[512, 256],
        cls_hidden_dims=[512, 256],
        gnn_hidden_dims=[128],
        style_dim=64,        # kept for backward compatibility; Stage 1 uses hidden_dims for style width
        # --- Training epochs ---
        epochs_style_transfer=100,
        epochs_cls=50,
        epochs_rl=50,
        epochs_gnn=120,
        # --- Learning rates ---
        lr_pretrain=1e-4,
        lr_gnn=1e-4,
        agent_lr=1e-4,
        # --- Loss weights ---
        alpha=2.0,
        content_weight=1.0,
        gamma=2.0,          # FocalLoss Gamma
        weight_dict=None,
        # --- Pseudo-label curation ---
        beta=0.3,
        trusted_ratio=0.1,
        rl_threshold=0.4,
        rl_agent_hidden=128,
        # --- Spatial graph and runtime ---
        Kn=5,
        num_parts=10,
        batch_size=2048,
        gnn_input_mode="st_denoised",
    ):

        self.sc_file = sc_file
        self.srt_file = srt_file
        self.device = device
        self.seed = seed

        # Training configuration
        self.epochs_style_transfer = epochs_style_transfer
        self.epochs_cls = epochs_cls
        self.epochs_rl = epochs_rl
        self.epochs_gnn = epochs_gnn
        
        self.lr_pretrain = lr_pretrain
        self.lr_gnn = lr_gnn
        self.agent_lr = agent_lr

        # Architecture
        self.style_hidden_dims = style_hidden_dims
        self.cls_hidden_dims = cls_hidden_dims
        self.gnn_hidden_dims = gnn_hidden_dims
        self.style_dim = style_dim
        self.rl_agent_hidden = rl_agent_hidden


        # Spatial graph and batching
        self.Kn = Kn
        self.num_parts = num_parts
        self.batch_size = batch_size

        # Method controls
        self.alpha = alpha
        self.content_weight = content_weight
        self.gamma = gamma
        self.weight_dict = weight_dict
        self.weight = None

        # Pseudo-label curation controls
        self.beta = beta
        self.trusted_ratio = trusted_ratio
        self.rl_threshold = rl_threshold
        self.gnn_input_mode = gnn_input_mode

        # Load data and initialize dimensions
        self.sc_x, self.sc_y, self.srt_x, self.srt_edges, self.cell_type_dict, self.inverse_dict = load_data(sc_file, srt_file, Kn=Kn)
        self.num_classes = len(self.cell_type_dict)
        self.input_dim = self.sc_x.shape[1]
        self.stage_kwargs = {}

    @staticmethod
    def _deep_update(base, updates):
        for key, value in updates.items():
            if isinstance(value, dict) and isinstance(base.get(key), dict):
                TraceST._deep_update(base[key], value)
            else:
                base[key] = value
        return base

    @staticmethod
    def _resolve_path(config_dir, value):
        if value is None or os.path.isabs(str(value)):
            return value
        return os.path.normpath(os.path.join(config_dir, str(value)))

    @classmethod
    def from_yaml(cls, config_path, overrides=None):
        """Create a TraceST runner from a dataset YAML file."""
        with open(config_path, "r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle) or {}
        if overrides:
            config = cls._deep_update(deepcopy(config), overrides)

        config_dir = os.path.dirname(os.path.abspath(config_path))
        dataset = config.get("dataset", {})
        params = {
            "sc_file": cls._resolve_path(config_dir, dataset.get("sc_file")),
            "srt_file": cls._resolve_path(config_dir, dataset.get("srt_file")),
        }
        for section in ("model", "training", "curation", "graph", "runtime"):
            params.update((config.get(section, {}) or {}))

        cs_weight = params.pop("cs_weight", config.get("cs_weight", 1.0))
        params.pop("dataset_name", None)
        runner = cls(**params)
        runner.stage_kwargs = {"cs_weight": cs_weight}
        runner.config = config
        return runner

    def fit(self, cs_weight=None):
        """Run the three TraceST stages in paper order."""
        if cs_weight is None:
            cs_weight = self.stage_kwargs.get("cs_weight", 1.0)
        self.fit_reference_anchored_style_transfer(cs_weight=cs_weight)
        self.curate_pseudo_labels()
        return self.fit_spatial_graph_annotator()

    def _compute_sc_content_prototypes(self, sc_x, sc_labels=None):
        """
        Compute layer-wise reference content prototypes for each reference class.

        prototype[class_id][layer_idx] stores the mean content feature of that
        class at the corresponding content layer.
        """
        if sc_labels is None:
            sc_labels = self.sc_y

        if torch.is_tensor(sc_labels):
            labels_tensor = sc_labels.to(device=sc_x.device, dtype=torch.long)
        else:
            labels_tensor = torch.as_tensor(sc_labels, dtype=torch.long, device=sc_x.device)

        sc_cont_all = self.style_transfer_model.encode_sc_content(sc_x)
        unique_classes = torch.unique(labels_tensor).detach().cpu().tolist()

        prototypes = {}
        for cls_id in unique_classes:
            cls_id = int(cls_id)
            cls_mask = labels_tensor == cls_id
            if cls_mask.any():
                prototypes[cls_id] = [layer[cls_mask].mean(dim=0) for layer in sc_cont_all]

        return prototypes

    def _match_content_to_sc_prototypes(self, st_cont, sc_content_prototypes):
        """
        Match ST content to the nearest reference content prototype by deepest-layer
        cosine similarity. The returned layer list can be passed directly to
        decode_multilayer().
        """
        if not sc_content_prototypes:
            raise ValueError("SC content prototypes are empty, cannot match ST content.")

        class_ids = sorted(sc_content_prototypes.keys())
        device = st_cont[-1].device

        prototype_layers = []
        for layer_idx in range(len(st_cont)):
            layer_prototypes = torch.stack(
                [sc_content_prototypes[cls_id][layer_idx].to(device) for cls_id in class_ids],
                dim=0
            )
            prototype_layers.append(layer_prototypes)

        st_deep = F.normalize(st_cont[-1], p=2, dim=1)
        proto_deep = F.normalize(prototype_layers[-1], p=2, dim=1)
        similarity = torch.matmul(st_deep, proto_deep.t())
        matched_idx = torch.argmax(similarity, dim=1)

        matched_content = [layer_prototypes[matched_idx] for layer_prototypes in prototype_layers]
        matched_class_ids = torch.as_tensor(class_ids, dtype=torch.long, device=device)[matched_idx]

        return matched_content, matched_class_ids

    def fit_reference_anchored_style_transfer(self, cs_weight=1.0):
        """
        Train the reference-anchored style transfer stage.

        Spatial features are denoised using matched reference content
        representations and spatial style representations.

        Args:
            cs_weight: weight for the cosine similarity loss.
        """
        setup_seed(self.seed)
        
        if self.weight_dict:
            self.weight = torch.tensor(
                [self.weight_dict.get(self.inverse_dict[i], 1.0) for i in range(len(self.inverse_dict))], 
                dtype=torch.float32
            )
        
        # ============================================================
        # Stage 1: reference-anchored style transfer denoising / domain-adaptation training
        # ============================================================
        print("\n" + "=" * 60)
        print("  Stage 1: reference-anchored style transfer denoising model training")
        print("=" * 60)
        
        self.style_transfer_model = ReferenceAnchoredStyleTransfer(
            self.input_dim, 
            self.style_hidden_dims,
            style_dim=self.style_dim
        ).to(self.device)
        
        optimizer_style_transfer = Adam(self.style_transfer_model.parameters(), lr=self.lr_pretrain)
        
        sc_x = torch.FloatTensor(self.sc_x).to(self.device)
        st_x = torch.FloatTensor(self.srt_x).to(self.device)
        
        for epoch in range(self.epochs_style_transfer):
            self.style_transfer_model.train()

            with torch.no_grad():
                sc_content_prototypes_epoch = self._compute_sc_content_prototypes(sc_x)
            
            sc_perm = torch.randperm(sc_x.size(0))
            st_perm = torch.randperm(st_x.size(0))
            
            total_loss = 0
            total_recon_loss = 0
            total_content_loss = 0
            total_cs_loss = 0
            
            n_batches = (sc_x.size(0) + self.batch_size - 1) // self.batch_size
            
            for batch_idx in range(n_batches):
                start = batch_idx * self.batch_size
                end = min(start + self.batch_size, sc_x.size(0))
                batch_len = end - start
                
                sc_batch = sc_x[sc_perm[start:end]]

                st_start = start % st_x.size(0)
                st_offsets = torch.arange(batch_len, device=st_perm.device)
                st_batch_indices = st_perm[(st_start + st_offsets) % st_x.size(0)]
                st_batch = st_x[st_batch_indices]
                
                sc_cont_list = self.style_transfer_model.encode_sc_content(sc_batch)
                st_cont_list = self.style_transfer_model.encode_st_content(st_batch)
                st_style_list = self.style_transfer_model.encode_st_style(st_batch)
                st_recon = self.style_transfer_model.decode_multilayer(st_cont_list, st_style_list)
                matched_sc_cont, _ = self._match_content_to_sc_prototypes(
                    st_cont_list,
                    sc_content_prototypes_epoch
                )
                st_denoised = self.style_transfer_model.decode_multilayer(matched_sc_cont, st_style_list)
                
                st_recon_loss = F.mse_loss(st_recon, st_batch)
                recon_loss = st_recon_loss * self.alpha
                
                content_loss = 0
                for layer_idx in range(len(sc_cont_list)):
                    sc_layer = sc_cont_list[layer_idx]
                    st_layer = st_cont_list[layer_idx]

                    sc_mean = sc_layer.mean(dim=0)
                    st_mean = st_layer.mean(dim=0)
                    sc_var = sc_layer.var(dim=0, unbiased=False)
                    st_var = st_layer.var(dim=0, unbiased=False)

                    content_loss += F.mse_loss(
                        sc_mean,
                        st_mean
                    ) + 0.5 * F.mse_loss(sc_var, st_var)
                content_loss = content_loss * self.content_weight
                
                # ====== 3. Cosine Similarity Loss ======
                cs_loss = (1 - F.cosine_similarity(
                    st_denoised, 
                    st_recon, 
                    dim=1
                ).mean()) * cs_weight
                
                loss = recon_loss + content_loss + cs_loss
                
                optimizer_style_transfer.zero_grad()
                loss.backward()
                optimizer_style_transfer.step()
                
                total_loss += loss.item()
                total_recon_loss += recon_loss.item()
                total_content_loss += content_loss.item()
                total_cs_loss += cs_loss.item()
            
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f'[Stage 1] Epoch {epoch+1}, Loss: {total_loss/n_batches:.4f}, '
                    f'Recon: {total_recon_loss/n_batches:.4f}, Cont: {total_content_loss/n_batches:.4f}, '
                    f'CS: {total_cs_loss/n_batches:.4f}')
        
        # ============================================================
        # ============================================================
        print("\n  Generate denoised ST data (matched SC prototype content + ST style)...")
        self.style_transfer_model.eval()
        with torch.no_grad():
            st_cont = self.style_transfer_model.encode_st_content(st_x)
            st_style = self.style_transfer_model.encode_st_style(st_x)
            sc_content_prototypes = self._compute_sc_content_prototypes(sc_x)
            matched_sc_cont, _ = self._match_content_to_sc_prototypes(
                st_cont,
                sc_content_prototypes
            )
            st_denoised_init = self.style_transfer_model.decode_multilayer(matched_sc_cont, st_style)
        print(f"  ST_denoised shape: {st_denoised_init.shape}")
        
        # ============================================================
        # Stage 2: SC classifier training
        # ============================================================
        print("\n" + "=" * 60)
        print("  Stage 2: SC cell-type classifier training")
        print("=" * 60)
        
        criterion = FocalLoss(gamma=self.gamma, weight=self.weight)
        
        self.model1 = ReferenceAutoencoderClassifier(self.input_dim, self.cls_hidden_dims, self.num_classes).to(self.device)
        
        # initialize_weights(self.model1)

        optimizer_cls = Adam(self.model1.parameters(), lr=self.lr_pretrain)
        
        sc_dataset = SingleCellDataset(self.sc_x, self.sc_y)
        sc_dataloader = DataLoader(sc_dataset, batch_size=self.batch_size, shuffle=True)
        
        for epoch in range(self.epochs_cls):
            self.model1.train()
            
            all_loss = 0
            all_pre = []
            all_label = []
            
            for batch_idx, (x, y) in enumerate(sc_dataloader):
                x = x.clone().detach().to(torch.float32).to(self.device)
                y = y.clone().detach().to(torch.long).to(self.device)
                
                z, class_logits, recon_x = self.model1(x)
                
                class_loss = criterion(class_logits, y)
                recon_loss = F.mse_loss(x, recon_x) * self.alpha
                loss = class_loss + recon_loss
                
                optimizer_cls.zero_grad()
                loss.backward()
                optimizer_cls.step()
                
                all_pre.append(torch.argmax(class_logits, dim=1).cpu().detach().numpy())
                all_label.append(y.cpu().detach().numpy())
                all_loss += loss.item()
            
            predictions = np.concatenate(all_pre)
            label = np.concatenate(all_label)
            acc = ((predictions == label).sum() / len(predictions))
            
            n_batches = batch_idx + 1
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f'[Classifier] Epoch {epoch+1}, Loss: {all_loss/n_batches:.4f}, Train_acc: {acc:.4f}')
        
        # ============================================================
        # Finalize st_denoised features.
        # ============================================================
        print("\n  Finalize st_denoised features...")
        self.st_denoised = st_denoised_init.detach()
        print(f"  Final ST_denoised shape: {self.st_denoised.shape}")


    def _get_gnn_input_features(self):
        mode = str(self.gnn_input_mode).strip().lower()
        raw_x = torch.as_tensor(self.srt_x, dtype=torch.float32)

        if mode in {"raw", "st", "original"}:
            return raw_x

        if mode in {"st_denoised", "denoised", "clean"}:
            if not hasattr(self, "st_denoised"):
                raise ValueError("st_denoised is not available. Please run pretrain_style_transfer_v3 before annotate().")
            return self.st_denoised.detach().cpu().to(torch.float32)

        if mode in {"concat", "both", "raw+denoised"}:
            if not hasattr(self, "st_denoised"):
                raise ValueError("st_denoised is not available. Please run pretrain_style_transfer_v3 before annotate().")
            denoised_x = self.st_denoised.detach().cpu().to(torch.float32)
            if denoised_x.shape[0] != raw_x.shape[0]:
                raise ValueError("raw ST and ST_denoised have different sample counts, cannot concatenate.")
            return torch.cat([raw_x, denoised_x], dim=1)

        raise ValueError(
            f"Unsupported gnn_input_mode='{self.gnn_input_mode}'. Use one of: raw, st_denoised, concat."
        )




    def _compute_node_rewards(self, edge_index, pseudo_targets, trusted_mask, candidate_idx, actions):
        row, col = edge_index
        device = pseudo_targets.device

        if candidate_idx.numel() == 0:
            return torch.tensor([], dtype=torch.float32, device=device)

        candidate_mask = torch.zeros_like(trusted_mask)
        candidate_mask[candidate_idx] = True

        valid = candidate_mask[row] & trusted_mask[col]
        support = torch.full((candidate_idx.numel(),), 0.5, dtype=torch.float32, device=device)

        if valid.any():
            src = row[valid]
            dst = col[valid]
            same = (pseudo_targets[src] == pseudo_targets[dst]).to(torch.float32)

            same_sum = torch.zeros_like(trusted_mask, dtype=torch.float32)
            deg = torch.zeros_like(trusted_mask, dtype=torch.float32)
            same_sum.index_add_(0, src, same)
            deg.index_add_(0, src, torch.ones_like(same))

            deg_candidate = deg[candidate_idx]
            non_zero = deg_candidate > 0
            if non_zero.any():
                support[non_zero] = same_sum[candidate_idx][non_zero] / deg_candidate[non_zero]

        rewards = torch.where(actions.bool(), support, 1.0 - support)
        return rewards.clamp(min=0.0, max=1.0)
    

    def curate_pseudo_labels(self):
        self.model1.eval()

        if hasattr(self, "st_denoised"):
            x = self.st_denoised.detach().to(device=self.device, dtype=torch.float32)
            if x.size(0) != len(self.srt_x):
                raise ValueError("st_denoised and raw ST have different sample counts, cannot curate labels.")
            print("[PseudoLabel] use st_denoised features for model1 prediction.")
        else:
            x = torch.tensor(self.srt_x, dtype=torch.float32, device=self.device)  # [N, input_dim]
            print("[PseudoLabel] st_denoised is not available, fallback to raw ST features.")
        edge_index = torch.LongTensor(self.srt_edges).T.to(self.device)         # [2, E]
        n_samples = x.size(0)

        if n_samples == 0:
            self.curated_labels = np.array([], dtype=np.int64)
            self.pseudo_mask = np.array([], dtype=bool)
            return self.curated_labels, self.pseudo_mask

        with torch.no_grad():
            z, class_logits, _ = self.model1(x)

            st_probs = torch.softmax(class_logits, dim=1)  # [N, C]
            st_preds = torch.argmax(st_probs, dim=1)       # [N]
            max_conf, _ = torch.max(st_probs, dim=1)       # [N]
            entropy = -(st_probs * torch.log(st_probs.clamp(min=1e-12))).sum(dim=1)

        z = z.detach()
        st_probs = st_probs.detach()
        st_preds = st_preds.detach()
        max_conf = max_conf.detach()
        entropy = entropy.detach()

        pred_np = st_preds.cpu().numpy()
        conf_np = max_conf.cpu().numpy()

        trusted_idx_list = []
        candidate_idx_list = []

        print("\n[Trust-Guided Split] per-class statistics:")
        for cls in range(self.num_classes):
            cls_indices = np.where(pred_np == cls)[0]
            n_cls = len(cls_indices)
            if n_cls == 0:
                cls_name = self.inverse_dict.get(cls, f"Class_{cls}")
                print(f"  {cls_name}: pred=0, trusted=0, candidate=0, discard=0")
                continue

            order = np.argsort(conf_np[cls_indices])[::-1]
            sorted_cls_indices = cls_indices[order]

            trusted_cnt = max(int(n_cls * self.trusted_ratio), min(5, n_cls))
            trusted_cnt = min(trusted_cnt, n_cls)

            candidate_end = int(np.ceil(n_cls * self.beta))
            candidate_end = max(candidate_end, trusted_cnt)
            candidate_end = min(candidate_end, n_cls)

            trusted_part = sorted_cls_indices[:trusted_cnt]
            candidate_part = sorted_cls_indices[trusted_cnt:candidate_end]

            trusted_idx_list.extend(trusted_part.tolist())
            candidate_idx_list.extend(candidate_part.tolist())

            discard_cnt = n_cls - candidate_end
            cls_name = self.inverse_dict.get(cls, f"Class_{cls}")
            print(
                f"  {cls_name}: pred={n_cls}, trusted={len(trusted_part)}, "
                f"candidate={len(candidate_part)}, discard={discard_cnt}"
            )

        trusted_idx_np = np.array(sorted(set(trusted_idx_list)), dtype=np.int64)
        candidate_idx_np = np.array(sorted(set(candidate_idx_list)), dtype=np.int64)

        if trusted_idx_np.size == 0:
            global_order = np.argsort(conf_np)[::-1]
            k = min(10, n_samples)
            trusted_idx_np = global_order[:k].astype(np.int64)
            print(f"[Warning] trusted set empty, fallback to global top-{k} confidence samples.")

        trusted_idx = torch.as_tensor(trusted_idx_np, dtype=torch.long, device=self.device)
        candidate_idx = torch.as_tensor(candidate_idx_np, dtype=torch.long, device=self.device)
        pseudo_targets = st_preds.long()

        # state_all: [N, z_dim + 2 + C]
        if candidate_idx.numel() > 0:
            conf_all = max_conf.unsqueeze(1)
            entropy_all = entropy.unsqueeze(1)
            one_hot_all = F.one_hot(pseudo_targets, num_classes=self.num_classes).to(torch.float32)
            state_all = torch.cat([z, conf_all, entropy_all, one_hot_all], dim=1).detach()

            agent = TrustGuidedPolicy(state_dim=state_all.size(1), hidden_dim=self.rl_agent_hidden).to(self.device)
            agent_optimizer = Adam(agent.parameters(), lr=self.agent_lr)

            reward_baseline = torch.tensor(0.0, dtype=torch.float32, device=self.device)
            trusted_mask = torch.zeros(n_samples, dtype=torch.bool, device=self.device)
            trusted_mask[trusted_idx] = True

            for rl_epoch in range(self.epochs_rl):
                agent.train()

                keep_prob = agent(state_all, edge_index, candidate_idx)  # [Nc]
                dist = torch.distributions.Bernoulli(probs=keep_prob)
                actions = dist.sample()   # [Nc], 0/1

                with torch.no_grad():
                    rewards = self._compute_node_rewards(
                        edge_index=edge_index,
                        pseudo_targets=pseudo_targets,
                        trusted_mask=trusted_mask,
                        candidate_idx=candidate_idx,
                        actions=actions,
                    )

                reward_baseline = 0.9 * reward_baseline + 0.1 * rewards.mean()
                advantage = (rewards - reward_baseline).detach()
                log_prob = dist.log_prob(actions)
                entropy_bonus = dist.entropy().mean()
                policy_loss = -(advantage * log_prob).mean() - 0.01 * entropy_bonus

                if torch.isfinite(policy_loss):
                    agent_optimizer.zero_grad()
                    policy_loss.backward()
                    agent_optimizer.step()
                else:
                    print(f"[Warning] RL epoch {rl_epoch+1}: non-finite policy loss, skip update.")

                if (rl_epoch + 1) % 10 == 0 or rl_epoch == 0:
                    keep_ratio = actions.to(torch.float32).mean().item()
                    print(
                        f"  [RL] epoch={rl_epoch+1:03d}, node_reward={rewards.mean().item():.4f}, "
                        f"keep_ratio={keep_ratio:.3f}, policy_loss={policy_loss.item():.4f}"
                    )

            with torch.no_grad():
                final_keep_prob = agent(state_all, edge_index, candidate_idx)  # [Nc]
                final_keep_mask = final_keep_prob > self.rl_threshold
            kept_candidate_idx_np = candidate_idx[final_keep_mask].cpu().numpy().astype(np.int64)
        else:
            kept_candidate_idx_np = np.array([], dtype=np.int64)
            print("[RL] Candidate set empty, skip RL loop and use Trusted set only.")

        final_idx = np.unique(np.concatenate([trusted_idx_np, kept_candidate_idx_np])).astype(np.int64)

        st_preds_np = pseudo_targets.cpu().numpy().astype(np.int64)
        self.curated_labels = np.full(n_samples, -1, dtype=np.int64)
        self.curated_labels[final_idx] = st_preds_np[final_idx]
        self.pseudo_mask = self.curated_labels > -1

        print("\n[RL Pseudo Label Summary]")
        print(f"  trusted_count={trusted_idx_np.size}")
        print(f"  candidate_total={candidate_idx_np.size}")
        print(f"  candidate_kept={kept_candidate_idx_np.size}")
        print(f"  final_labeled={int(self.pseudo_mask.sum())} / {n_samples}")

        return self.curated_labels, self.pseudo_mask

        
    def fit_spatial_graph_annotator(self):
        #fix random seed
        setup_seed(self.seed)

        gnn_x = self._get_gnn_input_features()
        self.gnn_input_dim = gnn_x.shape[1]
        print(f"[GNN] input_mode={self.gnn_input_mode}, feature_dim={self.gnn_input_dim}")

        target_data = Data(x=gnn_x, edge_index=torch.LongTensor(self.srt_edges).T, y=torch.LongTensor(self.curated_labels))
        target_data.pseudo_mask=torch.BoolTensor(self.pseudo_mask)
        target_data.index=torch.LongTensor(list(range(len(self.srt_x))))

        target_dataset = ClusterData(target_data, num_parts=self.num_parts, recursive=False)
        target_loader = ClusterLoader(target_dataset, batch_size=1, shuffle=True, num_workers=0)
        
        self.model2 = SpatialGraphAnnotator(self.gnn_input_dim, self.gnn_hidden_dims, self.num_classes).to(self.device)

        criterion = nn.CrossEntropyLoss()
        
        optimizer = torch.optim.Adam(self.model2.parameters(), lr=self.lr_gnn)

        for epoch in range(self.epochs_gnn): 
            self.model2.train()
            
            sum_loss = 0
            
            for batch_idx, data in enumerate(target_loader):
                data = data.to(self.device)
                
                clas = self.model2(data.x, data.edge_index)
                
                if data.pseudo_mask.sum() > 0:
                    loss = criterion(clas[data.pseudo_mask], data.y[data.pseudo_mask])
                else:
                    loss = clas.sum() * 0.0

                optimizer.zero_grad()
                loss.backward() 
                optimizer.step()

                sum_loss += loss.item()

            self.model2.eval()
            
            all_clas = []
            all_index = []
            
            for batch_idx, data in enumerate(target_loader):
                data = data.to(self.device)
                clas = self.model2(data.x, data.edge_index)
                all_clas.append(clas.cpu().detach().numpy())
                all_index.append(data.index.cpu().detach().numpy())
                
            all_clas = np.concatenate(all_clas)
            annotation = all_clas.argmax(axis=1)
            
            n_batches = batch_idx + 1
            print(f'Epoch {epoch+1}, Loss: {sum_loss/n_batches:.4f}')
            
        all_index=np.concatenate(all_index)
        sorted_indices = np.argsort(all_index)
        
        self.annotation = [self.inverse_dict[p] for p in annotation[sorted_indices]]
        
        return self.annotation
