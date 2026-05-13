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
from utils import losses
from test_util import test_all_case_single
from dataloaders.la_heart import LAHeart, RandomCrop, ToTensor, TwoStreamBatchSampler

parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str, default='dataset_path', help='Name of Experiment')
parser.add_argument('--exp', type=str,  default="vnet", help='model_name')
parser.add_argument('--max_iterations', type=int,  default=6000, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int, default=4, help='batch_size per gpu')
parser.add_argument('--labeled_bs', type=int, default=4, help='labeled_batch_size per gpu')
parser.add_argument('--base_lr', type=float,  default=0.01, help='maximum epoch number to train')
parser.add_argument('--deterministic', type=int,  default=1, help='whether use deterministic training')
parser.add_argument('--seed', type=int,  default=1337, help='random seed')
parser.add_argument('--gpu', type=str,  default='0', help='GPU to use')
### DMEL settings
parser.add_argument('--use_dmel', type=int, default=0, help='whether to use DMEL')
parser.add_argument('--dmel_orth_weight', type=float, default=0.1, help='weight for DMEL orthogonal loss')
parser.add_argument('--dmel_rank_weight', type=float, default=0.01, help='weight for DMEL rank loss')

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

    def create_model():
        use_dmel = bool(args.use_dmel)
        net = VNet(n_channels=1, n_classes=num_classes, normalization='batchnorm', has_dropout=True,
                   use_dmel=use_dmel, dmel_input_dims=[256, 5, 7, 7], dmel_output_dims=[64, 2, 3, 3])
        model = net.cuda()
        return model

    model_vnet = create_model()

    db_train = LAHeart(base_dir=train_data_path,
                               split='train',
                               train_flod='train0.list',
                               common_transform=transforms.Compose([
                                   RandomCrop(patch_size),
                               ]),
                               sp_transform=transforms.Compose([
                                   ToTensor(),
                               ]))

    labeled_idxs = list(range(80))

    trainloader = DataLoader(db_train, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True,
                             worker_init_fn=worker_init_fn)
    vnet_optimizer = optim.SGD(model_vnet.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)

    writer = SummaryWriter(snapshot_path+'/log')
    logging.info("{} itertations per epoch".format(len(trainloader)))
    iter_num = 0
    max_epoch = max_iterations//len(trainloader)+1
    lr_ = base_lr
    model_vnet.train()

    for epoch_num in tqdm(range(max_epoch), ncols=70):
        for i_batch, sampled_batch in enumerate(trainloader):
            volume_batch, volume_label = sampled_batch['image'], sampled_batch['label']
            v_input, v_label = volume_batch.cuda(), volume_label.cuda()

            if bool(args.use_dmel):
                v_outputs, v_low_dim = model_vnet(v_input)
            else:
                v_outputs = model_vnet(v_input)
                v_low_dim = None

            v_loss_seg = F.cross_entropy(v_outputs, v_label)
            v_outputs_soft = F.softmax(v_outputs, dim=1)
            v_loss_seg_dice = losses.dice_loss(v_outputs_soft[:, 1, :, :, :], v_label == 1)

            v_dmel_orth_loss = 0.0
            v_dmel_rank_loss = 0.0
            if bool(args.use_dmel) and hasattr(model_vnet, 'dmel'):
                v_dmel_orth_loss = losses.orthogonality_loss(model_vnet.dmel.projections)
                v_dmel_rank_loss = losses.low_rank_loss(model_vnet.dmel.projections)

            v_loss = v_loss_seg + v_loss_seg_dice
            
            if bool(args.use_dmel):
                v_loss = v_loss + args.dmel_orth_weight * v_dmel_orth_loss + args.dmel_rank_weight * v_dmel_rank_loss

            vnet_optimizer.zero_grad()
            v_loss.backward()
            vnet_optimizer.step()

            writer.add_scalar('lr', lr_, iter_num)
            writer.add_scalar('loss/v_loss', v_loss, iter_num)
            writer.add_scalar('loss/v_loss_seg', v_loss_seg, iter_num)
            writer.add_scalar('loss/v_loss_seg_dice', v_loss_seg_dice, iter_num)
            if bool(args.use_dmel):
                writer.add_scalar('loss/v_dmel_orth_loss', v_dmel_orth_loss, iter_num)
                writer.add_scalar('loss/v_dmel_rank_loss', v_dmel_rank_loss, iter_num)

            log_str = 'iteration : %d v_loss : %f v_loss_seg : %f v_loss_seg_dice : %f'
            log_args = [iter_num, v_loss.item(), v_loss_seg.item(), v_loss_seg_dice.item()]
            
            if bool(args.use_dmel):
                log_str += ' v_dmel_orth_loss: %f v_dmel_rank_loss: %f'
                log_args.extend([v_dmel_orth_loss.item(), v_dmel_rank_loss.item()])
            
            logging.info(log_str % tuple(log_args))

            if iter_num % 2500 == 0 and iter_num != 0:
                lr_ = lr_ * 0.1
                for param_group in vnet_optimizer.param_groups:
                    param_group['lr'] = lr_

            if iter_num >= max_iterations:
                break
            iter_num = iter_num + 1
        if iter_num >= max_iterations:
            break

    save_mode_path_vnet = os.path.join(snapshot_path, 'vnet_iter_' + str(max_iterations) + '.pth')
    torch.save(model_vnet.state_dict(), save_mode_path_vnet)
    logging.info("save model to {}".format(save_mode_path_vnet))

    writer.close()

    logging.info("Start testing...")
    model_vnet.eval()
    
    test_list_path = os.path.join(args.root_path, '..', 'test0.list')
    with open(test_list_path, 'r') as f:
        test_image_list = f.readlines()
    test_image_list = [args.root_path + item.replace('\n', '') + "/mri_norm2.h5" for item in test_image_list]
    
    avg_metric, all_metrics = test_all_case_single(
        model_vnet, 
        test_image_list, 
        num_classes=num_classes, 
        patch_size=(112, 112, 80), 
        stride_xy=18, 
        stride_z=4,
        save_result=False
    )
    
    result_file = os.path.join(snapshot_path, 'test_results.txt')
    with open(result_file, 'w') as f:
        f.write(f"Experiment: {args.exp}\n")
        f.write(f"Iterations: {max_iterations}\n")
        f.write(f"Use DMEL: {bool(args.use_dmel)}\n")
        if bool(args.use_dmel):
            f.write(f"DMEL Orth Weight: {args.dmel_orth_weight}\n")
            f.write(f"DMEL Rank Weight: {args.dmel_rank_weight}\n")
        f.write("\n")
        f.write(f"Average Dice: {avg_metric[0]:.4f}\n")
        f.write(f"Average Jaccard: {avg_metric[1]:.4f}\n")
        f.write(f"Average HD95: {avg_metric[2]:.4f}\n")
        f.write(f"Average ASD: {avg_metric[3]:.4f}\n")
        f.write("\n")
        f.write("Per-case results:\n")
        for case_id, metric in all_metrics:
            f.write(f"{case_id}: Dice={metric[0]:.4f}, Jaccard={metric[1]:.4f}, HD95={metric[2]:.4f}, ASD={metric[3]:.4f}\n")
    
    logging.info(f"Test results saved to {result_file}")
    logging.info(f"Average Dice: {avg_metric[0]:.4f}")
