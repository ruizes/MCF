import os
import sys
from tqdm import tqdm
from tensorboardX import SummaryWriter
import shutil
import argparse
import logging
import time
import random
import numpy as np
import torch
import torch.optim as optim
from torchvision import transforms
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from networks.vnet import VNet
from networks.ResNet34 import Resnet34
from utils import ramps, losses
from dataloaders.la_heart import LAHeart, RandomCrop, ToTensor, TwoStreamBatchSampler

parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str, default='dataset_path', help='Name of Experiment')               # todo change dataset path
parser.add_argument('--exp', type=str,  default="MCF_three_networks_flod0", help='model_name')                               # todo model name
parser.add_argument('--max_iterations', type=int,  default=6000, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int, default=4, help='batch_size per gpu')
parser.add_argument('--labeled_bs', type=int, default=2, help='labeled_batch_size per gpu')
parser.add_argument('--base_lr', type=float,  default=0.01, help='maximum epoch number to train')
parser.add_argument('--deterministic', type=int,  default=1, help='whether use deterministic training')
parser.add_argument('--seed', type=int,  default=1337, help='random seed')
parser.add_argument('--gpu', type=str,  default='0', help='GPU to use')
### costs
parser.add_argument('--ema_decay', type=float,  default=0.999, help='ema_decay')
parser.add_argument('--consistency_type', type=str,  default="mse", help='consistency_type')
parser.add_argument('--consistency', type=float,  default=0.1, help='consistency')
parser.add_argument('--consistency_rampup', type=float,  default=40.0, help='consistency_rampup')

args = parser.parse_args()

train_data_path = args.root_path
snapshot_path = "../model/" + args.exp + "/"

os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
batch_size = args.batch_size * len(args.gpu.split(','))
max_iterations = args.max_iterations
base_lr = args.base_lr
labeled_bs = args.labeled_bs

if args.deterministic:
    cudnn.benchmark = False
    cudnn.deterministic = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

num_classes = 2
patch_size = (112, 112, 80)
T = 0.1

def get_current_consistency_weight(epoch):
    return args.consistency * ramps.sigmoid_rampup(epoch, args.consistency_rampup)

def update_ema_variables(model, ema_model, alpha, global_step):
    alpha = min(1 - 1 / (global_step + 1), alpha)
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data.mul_(alpha).add_(1 - alpha, param.data)

def calculate_uncertainty(outputs):
    eps = 1e-6
    entropy = -torch.sum(outputs * torch.log(outputs + eps), dim=1)
    return entropy

def generate_pseudo_labels_ua_mt(model1, model2, inputs, threshold=0.5):
    with torch.no_grad():
        output1 = F.softmax(model1(inputs), dim=1)
        output2 = F.softmax(model2(inputs), dim=1)
        
        uncertainty1 = calculate_uncertainty(output1)
        uncertainty2 = calculate_uncertainty(output2)
        
        combined_output = torch.where(uncertainty1 < uncertainty2, output1, output2)
        
        max_probs, pseudo_labels = torch.max(combined_output, dim=1)
        pseudo_labels[max_probs < threshold] = -1
        
        return pseudo_labels, combined_output

def aggregate_pseudo_labels_from_two_networks(output1, output2, uncertainty1, uncertainty2, threshold=0.7):
    """
    聚合两个较好网络的预测结果，生成高质量伪标签
    策略：根据不确定性加权融合，不确定性越低权重越高
    """
    with torch.no_grad():
        total_uncertainty = uncertainty1 + uncertainty2 + 1e-16
        weight1 = uncertainty2 / total_uncertainty
        weight2 = uncertainty1 / total_uncertainty
        
        weight1 = weight1.unsqueeze(1)
        weight2 = weight2.unsqueeze(1)
        
        aggregated_output = weight1 * output1 + weight2 * output2
        
        max_probs, pseudo_labels = torch.max(aggregated_output, dim=1)
        pseudo_labels[max_probs < threshold] = -1
        
        return pseudo_labels, aggregated_output

def worker_init_fn(worker_id):
    random.seed(args.seed+worker_id)

def gateher_two_patch(vec):
    b, c, num = vec.shape
    cat_result = []
    for i in range(c-1):
        temp_line = vec[:,i,:].unsqueeze(1)
        star_index = i+1
        rep_num = c-star_index
        repeat_line = temp_line.repeat(1, rep_num,1)
        two_patch = vec[:,star_index:,:]
        temp_cat = torch.cat((repeat_line,two_patch),dim=2)
        cat_result.append(temp_cat)

    result = torch.cat(cat_result,dim=1)
    return  result

if __name__ == "__main__":
    if not os.path.exists(snapshot_path):
        os.makedirs(snapshot_path)
    if os.path.exists(snapshot_path + '/code'):
        shutil.rmtree(snapshot_path + '/code')
    shutil.copytree('.', snapshot_path + '/code', shutil.ignore_patterns(['.git','__pycache__']))

    logging.basicConfig(filename=snapshot_path+"/log.txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))

    def create_model(name ='vnet'):
        if name == 'vnet':
            net = VNet(n_channels=1, n_classes=num_classes, normalization='batchnorm', has_dropout=True)
            model = net.cuda()
        if name == 'resnet34':
            net = Resnet34(n_channels=1, n_classes=num_classes, normalization='batchnorm', has_dropout=True)
            model = net.cuda()
        return model

    model_vnet1 = create_model(name='vnet')
    model_vnet2 = create_model(name='vnet')
    model_resnet = create_model(name='resnet34')

    db_train = LAHeart(base_dir=train_data_path,
                               split='train',
                               train_flod='train0.list',
                               common_transform=transforms.Compose([
                                   RandomCrop(patch_size),
                               ]),
                               sp_transform=transforms.Compose([
                                   ToTensor(),
                               ]))

    labeled_idxs = list(range(16))
    unlabeled_idxs = list(range(16, 80))

    batch_sampler = TwoStreamBatchSampler(labeled_idxs, unlabeled_idxs, batch_size, batch_size - labeled_bs)
    trainloader = DataLoader(db_train, batch_sampler=batch_sampler, num_workers=4, pin_memory=True,
                             worker_init_fn=worker_init_fn)
    vnet1_optimizer = optim.SGD(model_vnet1.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)
    vnet2_optimizer = optim.SGD(model_vnet2.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)
    resnet_optimizer = optim.SGD(model_resnet.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)

    if args.consistency_type == 'mse':
        consistency_criterion = losses.softmax_mse_loss
    elif args.consistency_type == 'kl':
        consistency_criterion = losses.softmax_kl_loss
    else:
        assert False, args.consistency_type

    writer = SummaryWriter(snapshot_path+'/log')
    logging.info("{} itertations per epoch".format(len(trainloader)))
    iter_num = 0
    max_epoch = max_iterations//len(trainloader)+1
    lr_ = base_lr
    model_vnet1.train()
    model_vnet2.train()
    model_resnet.train()

    for epoch_num in tqdm(range(max_epoch), ncols=70):
        time1 = time.time()
        for i_batch, sampled_batch in enumerate(trainloader):
            time2 = time.time()
            print('epoch:{},i_batch:{}'.format(epoch_num,i_batch))
            volume_batch1, volume_label1 = sampled_batch[0]['image'], sampled_batch[0]['label']
            volume_batch2, volume_label2 = sampled_batch[1]['image'], sampled_batch[1]['label']

            v1_input, v1_label = volume_batch1.cuda(), volume_label1.cuda()
            v2_input, v2_label = volume_batch2.cuda(), volume_label2.cuda()
            r_input, r_label = volume_batch1.cuda(), volume_label1.cuda()

            v1_outputs = model_vnet1(v1_input)
            v2_outputs = model_vnet2(v2_input)
            r_outputs = model_resnet(r_input)

            v1_loss_seg = F.cross_entropy(v1_outputs[:labeled_bs], v1_label[:labeled_bs])
            v1_outputs_soft = F.softmax(v1_outputs, dim=1)
            v1_loss_seg_dice = losses.dice_loss(v1_outputs_soft[:labeled_bs, 1, :, :, :], v1_label[:labeled_bs] == 1)

            v2_loss_seg = F.cross_entropy(v2_outputs[:labeled_bs], v2_label[:labeled_bs])
            v2_outputs_soft = F.softmax(v2_outputs, dim=1)
            v2_loss_seg_dice = losses.dice_loss(v2_outputs_soft[:labeled_bs, 1, :, :, :], v2_label[:labeled_bs] == 1)

            r_loss_seg = F.cross_entropy(r_outputs[:labeled_bs], r_label[:labeled_bs])
            r_outputs_soft = F.softmax(r_outputs, dim=1)
            r_loss_seg_dice = losses.dice_loss(r_outputs_soft[:labeled_bs, 1, :, :, :], r_label[:labeled_bs] == 1)

            network_performances = [
                {'name': 'vnet1', 'dice_loss': v1_loss_seg_dice.item(), 'index': 0},
                {'name': 'vnet2', 'dice_loss': v2_loss_seg_dice.item(), 'index': 1},
                {'name': 'resnet', 'dice_loss': r_loss_seg_dice.item(), 'index': 2}
            ]
            
            sorted_networks = sorted(network_performances, key=lambda x: x['dice_loss'])
            best_network_idx = sorted_networks[0]['index']
            second_best_network_idx = sorted_networks[1]['index']
            worst_network_idx = sorted_networks[2]['index']
            
            logging.info(f'Network ranking: 1st={sorted_networks[0]["name"]}, 2nd={sorted_networks[1]["name"]}, 3rd={sorted_networks[2]["name"]}')

            v1_outputs_soft2 = F.softmax(v1_outputs, dim=1)
            v2_outputs_soft2 = F.softmax(v2_outputs, dim=1)
            r_outputs_soft2 = F.softmax(r_outputs, dim=1)

            v1_predict = torch.max(v1_outputs_soft2[:labeled_bs, :, :, :, :], 1)[1]
            v2_predict = torch.max(v2_outputs_soft2[:labeled_bs, :, :, :, :], 1)[1]
            r_predict = torch.max(r_outputs_soft2[:labeled_bs, :, :, :, :], 1)[1]

            def compute_diff_mse(pred1, pred2, output_soft, label):
                diff_mask = ((pred1 == 1) ^ (pred2 == 1)).to(torch.int32)
                mse_dist = consistency_criterion(output_soft[:labeled_bs, 1, :, :, :], label[:labeled_bs])
                mse = torch.sum(diff_mask * mse_dist) / (torch.sum(diff_mask) + 1e-16)
                return mse

            v1_mse_v2 = compute_diff_mse(v1_predict, v2_predict, v1_outputs_soft2, v1_label)
            v1_mse_r = compute_diff_mse(v1_predict, r_predict, v1_outputs_soft2, v1_label)
            v1_mse = (v1_mse_v2 + v1_mse_r) / 2

            v2_mse_v1 = compute_diff_mse(v2_predict, v1_predict, v2_outputs_soft2, v2_label)
            v2_mse_r = compute_diff_mse(v2_predict, r_predict, v2_outputs_soft2, v2_label)
            v2_mse = (v2_mse_v1 + v2_mse_r) / 2

            r_mse_v1 = compute_diff_mse(r_predict, v1_predict, r_outputs_soft2, r_label)
            r_mse_v2 = compute_diff_mse(r_predict, v2_predict, r_outputs_soft2, r_label)
            r_mse = (r_mse_v1 + r_mse_v2) / 2

            v1_supervised_loss = (v1_loss_seg + v1_loss_seg_dice) + 0.5 * v1_mse
            v2_supervised_loss = (v2_loss_seg + v2_loss_seg_dice) + 0.5 * v2_mse
            r_supervised_loss = (r_loss_seg + r_loss_seg_dice) + 0.5 * r_mse

            with torch.no_grad():
                unlabeled_input = v1_input[labeled_bs:]
                
                v1_output_unlabeled = F.softmax(model_vnet1(unlabeled_input), dim=1)
                v2_output_unlabeled = F.softmax(model_vnet2(unlabeled_input), dim=1)
                r_output_unlabeled = F.softmax(model_resnet(unlabeled_input), dim=1)
                
                v1_uncertainty = calculate_uncertainty(v1_output_unlabeled)
                v2_uncertainty = calculate_uncertainty(v2_output_unlabeled)
                r_uncertainty = calculate_uncertainty(r_output_unlabeled)
                
                all_outputs = [v1_output_unlabeled, v2_output_unlabeled, r_output_unlabeled]
                all_uncertainties = [v1_uncertainty, v2_uncertainty, r_uncertainty]
                
                best_output = all_outputs[best_network_idx]
                second_best_output = all_outputs[second_best_network_idx]
                best_uncertainty = all_uncertainties[best_network_idx]
                second_best_uncertainty = all_uncertainties[second_best_network_idx]
                
                pseudo_labels, aggregated_output = aggregate_pseudo_labels_from_two_networks(
                    best_output, second_best_output, 
                    best_uncertainty, second_best_uncertainty,
                    threshold=0.7
                )

            consistency_weight = get_current_consistency_weight(iter_num//150)

            all_outputs_soft = [v1_outputs_soft, v2_outputs_soft, r_outputs_soft]
            worst_output_soft = all_outputs_soft[worst_network_idx]
            
            consistency_dist = consistency_criterion(worst_output_soft[labeled_bs:, :, :, :, :], aggregated_output)
            b, c, w, h, d = consistency_dist.shape
            consistency_dist = torch.sum(consistency_dist) / (b * c * w * h * d)
            consistency_loss = consistency_dist

            if worst_network_idx == 0:
                v1_loss = v1_supervised_loss + consistency_weight * consistency_loss
                v2_loss = v2_supervised_loss
                r_loss = r_supervised_loss
                writer.add_scalar('loss/v1_consistency_loss', consistency_loss, iter_num)
            elif worst_network_idx == 1:
                v1_loss = v1_supervised_loss
                v2_loss = v2_supervised_loss + consistency_weight * consistency_loss
                r_loss = r_supervised_loss
                writer.add_scalar('loss/v2_consistency_loss', consistency_loss, iter_num)
            else:
                v1_loss = v1_supervised_loss
                v2_loss = v2_supervised_loss
                r_loss = r_supervised_loss + consistency_weight * consistency_loss
                writer.add_scalar('loss/r_consistency_loss', consistency_loss, iter_num)

            if (torch.any(torch.isnan(v1_loss)) or torch.any(torch.isnan(v2_loss)) or torch.any(torch.isnan(r_loss))):
                print('nan find')
            
            vnet1_optimizer.zero_grad()
            vnet2_optimizer.zero_grad()
            resnet_optimizer.zero_grad()
            
            v1_loss.backward()
            v2_loss.backward()
            r_loss.backward()
            
            vnet1_optimizer.step()
            vnet2_optimizer.step()
            resnet_optimizer.step()
            
            writer.add_scalar('lr', lr_, iter_num)
            writer.add_scalar('loss/v1_loss', v1_loss, iter_num)
            writer.add_scalar('loss/v1_loss_seg', v1_loss_seg, iter_num)
            writer.add_scalar('loss/v1_loss_seg_dice', v1_loss_seg_dice, iter_num)
            writer.add_scalar('loss/v1_supervised_loss', v1_supervised_loss, iter_num)
            writer.add_scalar('loss/v1_mse', v1_mse, iter_num)
            
            writer.add_scalar('loss/v2_loss', v2_loss, iter_num)
            writer.add_scalar('loss/v2_loss_seg', v2_loss_seg, iter_num)
            writer.add_scalar('loss/v2_loss_seg_dice', v2_loss_seg_dice, iter_num)
            writer.add_scalar('loss/v2_supervised_loss', v2_supervised_loss, iter_num)
            writer.add_scalar('loss/v2_mse', v2_mse, iter_num)
            
            writer.add_scalar('loss/r_loss', r_loss, iter_num)
            writer.add_scalar('loss/r_loss_seg', r_loss_seg, iter_num)
            writer.add_scalar('loss/r_loss_seg_dice', r_loss_seg_dice, iter_num)
            writer.add_scalar('loss/r_supervised_loss', r_supervised_loss, iter_num)
            writer.add_scalar('loss/r_mse', r_mse, iter_num)
            
            writer.add_scalar('train/best_network', best_network_idx, iter_num)
            writer.add_scalar('train/second_best_network', second_best_network_idx, iter_num)
            writer.add_scalar('train/worst_network', worst_network_idx, iter_num)

            logging.info(
                'iteration ： %d '
                'v1_supervised_loss : %f v1_loss_seg : %f v1_loss_seg_dice : %f v1_loss_mse : %f '
                'v2_supervised_loss : %f v2_loss_seg : %f v2_loss_seg_dice : %f v2_loss_mse : %f '
                'r_supervised_loss : %f r_loss_seg : %f r_loss_seg_dice : %f r_loss_mse : %f '
                'best: %d second_best: %d worst: %d' %
                (iter_num,
                 v1_supervised_loss.item(), v1_loss_seg.item(), v1_loss_seg_dice.item(), v1_mse.item(),
                 v2_supervised_loss.item(), v2_loss_seg.item(), v2_loss_seg_dice.item(), v2_mse.item(),
                 r_supervised_loss.item(), r_loss_seg.item(), r_loss_seg_dice.item(), r_mse.item(),
                 best_network_idx, second_best_network_idx, worst_network_idx))

            if iter_num % 2500 == 0 and iter_num!= 0:
                lr_ = lr_ * 0.1
                for param_group in vnet1_optimizer.param_groups:
                    param_group['lr'] = lr_
                for param_group in vnet2_optimizer.param_groups:
                    param_group['lr'] = lr_
                for param_group in resnet_optimizer.param_groups:
                    param_group['lr'] = lr_

            if iter_num >= max_iterations:
                break
            time1 = time.time()

            iter_num = iter_num + 1
            if iter_num >= max_iterations:
                break
        if iter_num >= max_iterations:
            break

    save_mode_path_vnet1 = os.path.join(snapshot_path, 'vnet1_iter_' + str(max_iterations) + '.pth')
    torch.save(model_vnet1.state_dict(), save_mode_path_vnet1)
    logging.info("save model to {}".format(save_mode_path_vnet1))

    save_mode_path_vnet2 = os.path.join(snapshot_path, 'vnet2_iter_' + str(max_iterations) + '.pth')
    torch.save(model_vnet2.state_dict(), save_mode_path_vnet2)
    logging.info("save model to {}".format(save_mode_path_vnet2))

    save_mode_path_resnet = os.path.join(snapshot_path, 'resnet_iter_' + str(max_iterations) + '.pth')
    torch.save(model_resnet.state_dict(), save_mode_path_resnet)
    logging.info("save model to {}".format(save_mode_path_resnet))

    writer.close()
