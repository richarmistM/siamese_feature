import torch
import os
import torch.nn.functional as F
from networks import EnhancedEmbeddingNet  # 确保能导入网络结构


def load_model_from_file(model_path, cuda=True):
    """
    辅助函数：从文件加载模型权重
    """
    print(f"正在从文件加载模型: {model_path}")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件未找到: {model_path}")

    # 1. 初始化网络骨架
    embedding_net = EnhancedEmbeddingNet(pretrained=False)

    if cuda:
        embedding_net = embedding_net.cuda()

    # 2. 加载权重
    device = torch.device("cuda" if cuda else "cpu")
    checkpoint = torch.load(model_path, map_location=device)

    # 3. 智能匹配权重 Key
    if 'embedding_net_state_dict' in checkpoint:
        embedding_net.load_state_dict(checkpoint['embedding_net_state_dict'])
    elif 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith('embedding_net.'):
                new_key = k.replace('embedding_net.', '', 1)
                new_state_dict[new_key] = v

        if len(new_state_dict) > 0:
            embedding_net.load_state_dict(new_state_dict)
        else:
            try:
                embedding_net.load_state_dict(state_dict)
            except:
                raise RuntimeError("无法匹配权重，请检查保存格式。")
    else:
        try:
            embedding_net.load_state_dict(checkpoint)
        except:
            raise RuntimeError("未知的模型文件格式。")

    embedding_net.eval()
    return embedding_net


def compute_embeddings_batched(model, dataset, indices, batch_size=32, cuda=True):
    """
    分批次计算特征向量，防止 OOM (显存溢出)
    """
    embeddings_list = []
    total = len(indices)

    for i in range(0, total, batch_size):
        batch_indices = indices[i: min(i + batch_size, total)]

        # 收集这一个 batch 的图片
        batch_imgs = []
        for idx in batch_indices:
            img, _ = dataset[idx]
            batch_imgs.append(img)

        if len(batch_imgs) == 0:
            continue

        # 堆叠成 Tensor
        batch_tensor = torch.stack(batch_imgs)

        if cuda:
            batch_tensor = batch_tensor.cuda()

        # 提取特征
        with torch.no_grad():
            emb = model.get_embedding(batch_tensor)
            # 关键：计算完立刻转回 CPU，释放 GPU 显存
            embeddings_list.append(emb.cpu())

    # 将所有批次结果拼接
    if len(embeddings_list) > 0:
        return torch.cat(embeddings_list, dim=0)
    else:
        return torch.tensor([])


def evaluate_pair(model_path, test_dataset, class_a_name, class_b_name, cuda=True):
    """
    通用的成对测试逻辑：
    1. 计算中心点
    2. 计算准确率
    3. [新增] 导出判断错误的图片路径
    """
    # 1. 加载模型
    model = load_model_from_file(model_path, cuda)

    print(f"\n--- 开始测试分组: {class_a_name} vs {class_b_name} ---")

    # 2. 获取索引
    idx_a = [i for i, label in enumerate(test_dataset.labels)
             if test_dataset.classes[label] == class_a_name]
    idx_b = [i for i, label in enumerate(test_dataset.labels)
             if test_dataset.classes[label] == class_b_name]

    print(f"类别 '{class_a_name}' 样本数: {len(idx_a)}")
    print(f"类别 '{class_b_name}' 样本数: {len(idx_b)}")

    if len(idx_a) < 2 or len(idx_b) < 2:
        print(f"样本过少，无法进行测试 ({class_a_name} vs {class_b_name})。")
        return 0.0

    # 3. 划分 Support (参考) / Query (测试)
    from datasets import split_groups

    def split_indices(indices):
        lookup = {test_dataset.img_paths[i]: i for i in indices}
        query, ref = split_groups(list(lookup), min(0.5, 100 / len(indices)), 42)
        if not query or not ref:
            raise ValueError('测试类别至少需要两个独立的原图组')
        return [lookup[p] for p in ref], [lookup[p] for p in query]

    ref_a_idx, query_a_idx = split_indices(idx_a)
    ref_b_idx, query_b_idx = split_indices(idx_b)

    print(f"正在提取特征 (参考集: {len(ref_a_idx)}/{len(ref_b_idx)}, 测试集: {len(query_a_idx)}/{len(query_b_idx)})...")

    # 4. 提取特征
    emb_ref_a = compute_embeddings_batched(model, test_dataset, ref_a_idx, batch_size=32, cuda=cuda)
    emb_ref_b = compute_embeddings_batched(model, test_dataset, ref_b_idx, batch_size=32, cuda=cuda)

    # 计算中心点 (Prototypes)
    prototype_a = emb_ref_a.mean(dim=0)
    prototype_b = emb_ref_b.mean(dim=0)

    # 提取测试集特征
    emb_query_a = compute_embeddings_batched(model, test_dataset, query_a_idx, batch_size=32, cuda=cuda)
    emb_query_b = compute_embeddings_batched(model, test_dataset, query_b_idx, batch_size=32, cuda=cuda)

    print("特征提取完成，开始计算距离并记录错误...")

    correct = 0
    total = 0

    # 准备错误日志文件
    error_log_file = f"error_log_{class_a_name}_vs_{class_b_name}.txt"

    with open(error_log_file, "w", encoding="utf-8") as f:
        f.write(f"=== 错误分析报告: {class_a_name} vs {class_b_name} ===\n")
        f.write(f"说明: 以下图片被模型判断错误 (距离'异类'中心比'同类'中心更近)\n\n")

        # --- [A] 预测 Class A (本来应该是 A) ---
        d_a_to_a = torch.sum((emb_query_a - prototype_a) ** 2, dim=1)
        d_a_to_b = torch.sum((emb_query_a - prototype_b) ** 2, dim=1)

        # 找出错误的索引 (True 表示判错了)
        mistakes_a_mask = d_a_to_a > d_a_to_b
        mistakes_a_count = mistakes_a_mask.sum().item()

        correct += (len(emb_query_a) - mistakes_a_count)
        total += len(emb_query_a)

        if mistakes_a_count > 0:
            f.write(f"--- [错误类别: {class_a_name}] (被误判为 {class_b_name}) ---\n")
            # 遍历找出具体的图片路径
            mistake_indices = mistakes_a_mask.nonzero(as_tuple=False).flatten()
            for idx in mistake_indices:
                # idx 是 emb_query_a 中的局部索引
                # query_a_idx[idx] 是 dataset 中的全局索引
                dataset_global_idx = query_a_idx[idx.item()]
                # 获取路径
                if hasattr(test_dataset, 'img_paths'):
                    img_path = test_dataset.img_paths[dataset_global_idx]
                    f.write(f"{img_path}\n")
                else:
                    f.write(f"Index: {dataset_global_idx} (Dataset没有img_paths属性)\n")

        # --- [B] 预测 Class B (本来应该是 B) ---
        d_b_to_a = torch.sum((emb_query_b - prototype_a) ** 2, dim=1)
        d_b_to_b = torch.sum((emb_query_b - prototype_b) ** 2, dim=1)

        # 找出错误的索引 (True 表示判错了: 离 A 更近了)
        mistakes_b_mask = d_b_to_b >= d_b_to_a
        mistakes_b_count = mistakes_b_mask.sum().item()

        correct += (len(emb_query_b) - mistakes_b_count)
        total += len(emb_query_b)

        if mistakes_b_count > 0:
            f.write(f"\n--- [错误类别: {class_b_name}] (被误判为 {class_a_name}) ---\n")
            mistake_indices = mistakes_b_mask.nonzero(as_tuple=False).flatten()
            for idx in mistake_indices:
                dataset_global_idx = query_b_idx[idx.item()]
                if hasattr(test_dataset, 'img_paths'):
                    img_path = test_dataset.img_paths[dataset_global_idx]
                    f.write(f"{img_path}\n")
                else:
                    f.write(f"Index: {dataset_global_idx}\n")

    acc = 100. * correct / total
    print(f"测试完成。")
    print(f"测试集大小: {total}")
    print(f"识别准确率 ({class_a_name} vs {class_b_name}): {acc:.2f}%")
    print(f"错误样本已保存至: {error_log_file}")
    print("---------------------------------------")

    return acc