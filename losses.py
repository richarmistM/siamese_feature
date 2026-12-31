import torch
import torch.nn as nn
import torch.nn.functional as F


class ContrastiveLoss(nn.Module):
    """
    对比损失 (保持不变，供 Siamese 模式使用)
    """

    def __init__(self, margin):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin
        self.eps = 1e-9

    def forward(self, output1, output2, target, size_average=True):
        distances = (output2 - output1).pow(2).sum(1)
        losses = 0.5 * (target.float() * distances +
                        (1 + -1 * target).float() * F.relu(self.margin - (distances + self.eps).sqrt()).pow(2))
        return losses.mean() if size_average else losses.sum()


class OnlineTripletLoss(nn.Module):
    """
    [新增] 在线难例挖掘三元组损失
    不需要外部 Selector，直接在 forward 中完成矩阵计算和难例筛选。
    """

    def __init__(self, margin=1.0):
        super(OnlineTripletLoss, self).__init__()
        self.margin = margin

    def forward(self, embeddings, labels):
        """
        :param embeddings: [Batch_Size, Feature_Dim]
        :param labels: [Batch_Size]
        """
        # 1. 计算成对距离矩阵 (Pairwise Distance Matrix)
        # 避免 sqrt(0) 导致梯度 Nan，使用平方欧氏距离计算
        dot_product = torch.matmul(embeddings, embeddings.t())
        square_norm = torch.diag(dot_product)
        # ||x - y||^2 = ||x||^2 + ||y||^2 - 2<x, y>
        distances = square_norm.unsqueeze(0) - 2.0 * dot_product + square_norm.unsqueeze(1)

        # 处理数值不稳定性 (保证非负)
        distances = torch.clamp(distances, min=0.0)

        # 开根号得到欧氏距离
        euclidean_dist = torch.sqrt(distances + 1e-8)

        same = labels[:, None] == labels[None, :]
        positive = same.clone().fill_diagonal_(False)
        valid = positive.any(1) & (~same).any(1)
        hardest_pos = euclidean_dist.masked_fill(~positive, 0).amax(1)
        hardest_neg = euclidean_dist.masked_fill(same, torch.inf).amin(1)
        losses = F.relu(hardest_pos - hardest_neg + self.margin)
        return (losses * valid).sum() / valid.sum().clamp_min(1)


class TripletLoss(nn.Module):
    def __init__(self, margin):
        super(TripletLoss, self).__init__()
        self.margin = margin

    def forward(self, anchor, positive, negative):
        dist_pos = (anchor - positive).pow(2).sum(1)
        dist_neg = (anchor - negative).pow(2).sum(1)
        loss = F.relu(dist_pos - dist_neg + self.margin)
        return loss.mean()