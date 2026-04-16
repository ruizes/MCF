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
from utils import ramps, losses
from dataloaders.la_heart import LAHeart, RandomCrop, ToTensor, TwoStreamBatchSampler

parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str, default='dataset_path', help='Name of Experiment')
parser.add_argument('--exp', type=str,  default="MCF_EMA_flod0", help='model_name')
parser.add_argument('--max_iterations', type=int,  default=6000, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int, default=4, help='batch_size per gpu')
parser.add_argument('--labeled_bs', type=int, default=2, help='labeled_batch_size per gpu')
parser.add_argument('--base_lr', type=float,  default=0.01, help='maximum epoch number to train')
parser.add_argument('--deterministic', type=int,  default=1, help='whether use deterministic training')
parser.add_argument('--seed', type=int,  default=1337, help='random seed')
parser.add_argument('--gpu', type=str,  default='0', help='GPU to use')
parser.add_argument('--ema_decay', type=float,  default=0.999, help='ema_decay for teacher network')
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

def generate_pseudo_labels_teacher(teacher_model, inputs, threshold=0.5):
    with torch.no_grad():
        teacher_model.eval()
        output = F.softmax(teacher_model(inputs), dim=1)
        teacher_model.train()
        
        max_probs, pseudo_labels = torch.max(output, dim=1)
        confidence_mask = (max_probs >= threshold).float()
        
        return pseudo_labels, output, confidence_mask, max_probs

def worker_init_fn(worker_id):
    random.seed(args.seed+worker_id)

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

    def create_model(name='vnet', ema=False):
        if name == 'vnet':
            net = VNet(n_channels=1, n_classes=num_classes, normalization='batchnorm', has_dropout=True)
            model = net.cuda()
            if ema:
                for param in model.parameters():
                    param.detach_()
        return model

    model_student = create_model(name='vnet', ema=False)
    model_teacher = create_model(name='vnet', ema=True)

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
    student_optimizer = optim.SGD(model_student.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)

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
    model_student.train()
    model_teacher.train()

    for epoch_num in tqdm(range(max_epoch), ncols=70):
        time1 = time.time()
        for i_batch, sampled_batch in enumerate(trainloader):
            time2 = time.time()
            print('epoch:{},i_batch:{}'.format(epoch_num,i_batch))
            
            volume_batch, volume_label = sampled_batch[0]['image'], sampled_batch[0]['label']

            student_input = volume_batch.cuda()
            student_label = volume_label.cuda()
            teacher_input = volume_batch.cuda()

            student_outputs = model_student(student_input)
            student_outputs_soft = F.softmax(student_outputs, dim=1)

            with torch.no_grad():
                teacher_outputs = model_teacher(teacher_input)
                teacher_outputs_soft = F.softmax(teacher_outputs, dim=1)

            loss_seg = F.cross_entropy(student_outputs[:labeled_bs], student_label[:labeled_bs])
            loss_seg_dice = losses.dice_loss(student_outputs_soft[:labeled_bs, 1, :, :, :], student_label[:labeled_bs] == 1)

            student_predict = torch.max(student_outputs_soft[:labeled_bs, :, :, :, :], 1)[1]
            teacher_predict = torch.max(teacher_outputs_soft[:labeled_bs, :, :, :, :], 1)[1]

            diff_mask = ((student_predict == 1) ^ (teacher_predict == 1)).to(torch.int32)

            student_mse_dist = consistency_criterion(student_outputs_soft[:labeled_bs, 1, :, :, :], student_label[:labeled_bs])
            student_mse = torch.sum(diff_mask * student_mse_dist) / (torch.sum(diff_mask) + 1e-16)

            supervised_loss = (loss_seg + loss_seg_dice) + 0.5 * student_mse

            pseudo_labels, teacher_output_plabel, confidence_mask, max_probs = generate_pseudo_labels_teacher(
                model_teacher, teacher_input[labeled_bs:], threshold=0.7
            )

            student_outputs_unlabeled_soft = student_outputs_soft[labeled_bs:, :, :, :, :]
            
            consistency_weight = get_current_consistency_weight(iter_num//150)
            
            consistency_dist = consistency_criterion(student_outputs_unlabeled_soft, teacher_output_plabel)
            
            b, c, w, h, d = consistency_dist.shape
            confidence_mask_expanded = confidence_mask.unsqueeze(1).expand_as(consistency_dist)
            
            masked_consistency_dist = consistency_dist * confidence_mask_expanded
            
            num_high_confidence = torch.sum(confidence_mask)
            num_total_pixels = b * w * h * d
            
            if num_high_confidence > 0:
                consistency_dist = torch.sum(masked_consistency_dist) / (num_high_confidence * c)
            else:
                consistency_dist = torch.tensor(0.0).cuda()
            
            consistency_loss = consistency_dist
            
            high_conf_ratio = num_high_confidence / (num_total_pixels + 1e-16)
            avg_confidence = torch.mean(max_probs)

            student_loss = supervised_loss + consistency_weight * consistency_loss

            if torch.any(torch.isnan(student_loss)):
                print('nan find')
                student_loss = torch.clamp(student_loss, min=0, max=1e6)

            student_optimizer.zero_grad()
            student_loss.backward()
            student_optimizer.step()

            update_ema_variables(model_student, model_teacher, args.ema_decay, iter_num)

            writer.add_scalar('lr', lr_, iter_num)
            writer.add_scalar('loss/student_loss', student_loss, iter_num)
            writer.add_scalar('loss/loss_seg', loss_seg, iter_num)
            writer.add_scalar('loss/loss_seg_dice', loss_seg_dice, iter_num)
            writer.add_scalar('loss/supervised_loss', supervised_loss, iter_num)
            writer.add_scalar('loss/student_mse', student_mse, iter_num)
            writer.add_scalar('loss/consistency_loss', consistency_loss, iter_num)
            writer.add_scalar('loss/consistency_weight', consistency_weight, iter_num)
            writer.add_scalar('confidence/high_conf_ratio', high_conf_ratio, iter_num)
            writer.add_scalar('confidence/avg_confidence', avg_confidence, iter_num)
            writer.add_scalar('confidence/num_high_confidence', num_high_confidence, iter_num)

            logging.info(
                'iteration：%d student_loss: %f loss_seg: %f loss_seg_dice: %f student_mse: %f consistency_loss: %f consistency_weight: %f high_conf_ratio: %f avg_confidence: %f' %
                (iter_num,
                 student_loss.item(), loss_seg.item(), loss_seg_dice.item(), student_mse.item(),
                 consistency_loss.item(), consistency_weight, high_conf_ratio.item(), avg_confidence.item()))

            if iter_num % 2500 == 0 and iter_num != 0:
                lr_ = lr_ * 0.1
                for param_group in student_optimizer.param_groups:
                    param_group['lr'] = lr_

            if iter_num >= max_iterations:
                break
            time1 = time.time()

            iter_num = iter_num + 1
            if iter_num >= max_iterations:
                break
        if iter_num >= max_iterations:
            break

    save_mode_path_student = os.path.join(snapshot_path, 'student_iter_' + str(max_iterations) + '.pth')
    torch.save(model_student.state_dict(), save_mode_path_student)
    logging.info("save student model to {}".format(save_mode_path_student))

    save_mode_path_teacher = os.path.join(snapshot_path, 'teacher_iter_' + str(max_iterations) + '.pth')
    torch.save(model_teacher.state_dict(), save_mode_path_teacher)
    logging.info("save teacher model to {}".format(save_mode_path_teacher))

    writer.close()
