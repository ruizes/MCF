import torch
from torch.nn import functional as F
import numpy as np
try:
    from medpy import metric
    MEDPY_AVAILABLE = True
except ImportError:
    MEDPY_AVAILABLE = False
    print("Warning: medpy not installed, ASD calculation will be disabled")

def dice_loss(score, target):
    target = target.float()
    smooth = 1e-5
    intersect = torch.sum(score * target)
    y_sum = torch.sum(target * target)
    z_sum = torch.sum(score * score)
    loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
    loss = 1 - loss
    return loss

def dice_loss1(score, target):
    target = target.float()
    smooth = 1e-5
    intersect = torch.sum(score * target)
    y_sum = torch.sum(target)
    z_sum = torch.sum(score)
    loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
    loss = 1 - loss
    return loss

def entropy_loss(p,C=2):
    ## p N*C*W*H*D
    y1 = -1*torch.sum(p*torch.log(p+1e-6), dim=1)/torch.tensor(np.log(C)).cuda()
    ent = torch.mean(y1)

    return ent

def softmax_dice_loss(input_logits, target_logits):
    """Takes softmax on both sides and returns MSE loss

    Note:
    - Returns the sum over all examples. Divide by the batch size afterwards
      if you want the mean.
    - Sends gradients to inputs but not the targets.
    """
    assert input_logits.size() == target_logits.size()
    input_softmax = F.softmax(input_logits, dim=1)
    target_softmax = F.softmax(target_logits, dim=1)
    n = input_logits.shape[1]
    dice = 0
    for i in range(0, n):
        dice += dice_loss1(input_softmax[:, i], target_softmax[:, i])
    mean_dice = dice / n

    return mean_dice


def entropy_loss_map(p, C=2):
    ent = -1*torch.sum(p * torch.log(p + 1e-6), dim=1, keepdim=True)/torch.tensor(np.log(C)).cuda()
    return ent

def softmax_mse_loss(input_logits, target_logits):
    """Takes softmax on both sides and returns MSE loss

    Note:
    - Returns the sum over all examples. Divide by the batch size afterwards
      if you want the mean.
    - Sends gradients to inputs but not the targets.
    """
    assert input_logits.size() == target_logits.size()
    # input_softmax = F.softmax(input_logits, dim=1)
    # target_softmax = F.softmax(target_logits, dim=1)

    mse_loss = (input_logits-target_logits)**2
    return mse_loss

def softmax_kl_loss(input_logits, target_logits):
    """Takes softmax on both sides and returns KL divergence

    Note:
    - Returns the sum over all examples. Divide by the batch size afterwards
      if you want the mean.
    - Sends gradients to inputs but not the targets.
    """
    assert input_logits.size() == target_logits.size()
    input_log_softmax = F.log_softmax(input_logits, dim=1)
    target_softmax = F.softmax(target_logits, dim=1)

    # return F.kl_div(input_log_softmax, target_softmax)
    kl_div = F.kl_div(input_log_softmax, target_softmax, reduction='none')
    # mean_kl_div = torch.mean(0.2*kl_div[:,0,...]+0.8*kl_div[:,1,...])
    return kl_div

def symmetric_mse_loss(input1, input2):
    """Like F.mse_loss but sends gradients to both directions

    Note:
    - Returns the sum over all examples. Divide by the batch size afterwards
      if you want the mean.
    - Sends gradients to both input1 and input2.
    """
    assert input1.size() == input2.size()
    return torch.mean((input1 - input2)**2)


def compute_surface_distance(pred, gt, spacing=None):
    """
    Compute surface distance between prediction and ground truth.
    
    Args:
        pred: Binary prediction array (numpy)
        gt: Binary ground truth array (numpy)
        spacing: Voxel spacing (optional)
    
    Returns:
        Average Surface Distance (ASD)
    """
    if not MEDPY_AVAILABLE:
        return 0.0
    
    if pred.sum() == 0 and gt.sum() == 0:
        return 0.0
    elif pred.sum() == 0 or gt.sum() == 0:
        return 100.0
    
    try:
        asd = metric.binary.asd(pred, gt, voxelspacing=spacing)
        return asd
    except Exception as e:
        return 50.0


def compute_asd_from_output(output_soft, label, class_idx=1):
    """
    Compute ASD from model output softmax probabilities.
    
    Args:
        output_soft: Softmax output tensor [B, C, W, H, D] or [C, W, H, D]
        label: Ground truth label tensor [B, W, H, D] or [W, H, D]
        class_idx: Class index to compute ASD for (default: 1)
    
    Returns:
        Average ASD value
    """
    if not MEDPY_AVAILABLE:
        return torch.tensor(0.0).to(output_soft.device)
    
    with torch.no_grad():
        pred = torch.argmax(output_soft, dim=1) if output_soft.dim() == 5 else torch.argmax(output_soft, dim=0)
        pred_binary = (pred == class_idx)
        gt_binary = (label == class_idx)
        
        pred_np = pred_binary.cpu().numpy().astype(np.uint8)
        gt_np = gt_binary.cpu().numpy().astype(np.uint8)
        
        if pred_np.ndim == 4:
            asd_list = []
            for i in range(pred_np.shape[0]):
                asd = compute_surface_distance(pred_np[i], gt_np[i])
                asd_list.append(asd)
            avg_asd = np.mean(asd_list)
        else:
            avg_asd = compute_surface_distance(pred_np, gt_np)
        
        return torch.tensor(avg_asd).to(output_soft.device)


def normalize_losses(loss1, loss2):
    """
    Normalize two losses to [0, 1] range for weighted combination.
    
    Args:
        loss1: First loss value
        loss2: Second loss value
    
    Returns:
        Normalized (loss1_norm, loss2_norm)
    """
    min_val = min(loss1, loss2)
    max_val = max(loss1, loss2)
    
    if max_val - min_val < 1e-8:
        return 0.5, 0.5
    
    loss1_norm = (loss1 - min_val) / (max_val - min_val + 1e-8)
    loss2_norm = (loss2 - min_val) / (max_val - min_val + 1e-8)
    
    return loss1_norm, loss2_norm
