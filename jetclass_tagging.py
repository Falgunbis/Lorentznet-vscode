import os
import glob
from models import LorentzNet
import torch
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader, random_split
from torch.utils.data.distributed import DistributedSampler
import argparse, json, time
import utils
import numpy as np
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

# Import the ParT dataloader you downloaded
from dataloader import read_file

parser = argparse.ArgumentParser(description='JetClass tagging (10-Class)')
parser.add_argument('--exp_name', type=str, default='JetClass_10k_Sanity', metavar='N',
                    help='experiment_name')
parser.add_argument('--test_mode', action='store_true', default=False,
                    help = 'test best model')
parser.add_argument('--batch_size', type=int, default=32, metavar='N',   
                    help='input batch size for training')
parser.add_argument('--epochs', type=int, default=35, metavar='N',
                    help='number of training epochs')
parser.add_argument('--warmup_epochs', type=int, default=5, metavar='N',
                    help='number of warm-up epochs')
parser.add_argument('--c_weight', type=float, default=1e-3, metavar='N',
                    help='weight of x model')                 
parser.add_argument('--seed', type=int, default=99, metavar='N',
                    help='random seed')
parser.add_argument('--log_interval', type=int, default=100, metavar='N',
                    help='how many batches to wait before logging training status')
parser.add_argument('--val_interval', type=int, default=1, metavar='N',
                    help='how many epochs to wait before validation')
parser.add_argument('--datadir', type=str, default='./data/JetClass', metavar='N',
                    help='data dir')
# Added a specific argument for your downloaded JetClass .root file
parser.add_argument('--filepath', type=str, default='/kaggle/input/datasets/muhammadarifhussain/jetclass-single-file/HToBB_120.root', metavar='N',
                    help='path to a specific JetClass .root file')
parser.add_argument('--logdir', type=str, default='./logs/jetclass', metavar='N',
                    help='folder to output logs')
parser.add_argument('--dropout', type=float, default=0.2, metavar='N',
                    help='dropout probability')
parser.add_argument('--lr', type=float, default=1e-3, metavar='N',
                    help='learning rate')
parser.add_argument('--n_hidden', type=int, default=72, metavar='N',
                    help='dim of latent space')
parser.add_argument('--n_layers', type=int, default=6, metavar='N',
                    help='number of LGEBs')
parser.add_argument('--num_workers', type=int, default=4, metavar='N',
                    help='number of workers for the dataloader')
parser.add_argument('--weight_decay', type=float, default=1e-2, metavar='N',
                    help='weight decay')



class JetClassDataset(Dataset):

    def __init__(self, filepaths, num_jets=10000):
        if isinstance(filepaths, str):
            filepaths = [filepaths]

        self.x_list = []
        self.y_list = []

        my_particle_features = [
            'part_px', 'part_py', 'part_pz', 'part_energy',
            'part_d0val', 'part_d0err', 'part_dzval', 'part_dzerr',
            'part_charge', 'part_isChargedHadron',
            'part_isNeutralHadron', 'part_isPhoton',
            'part_isElectron', 'part_isMuon'
        ]

        for filepath in filepaths:
            print(f"Loading {num_jets} jets from {filepath}")

            x_particles, _, y = read_file(
                filepath=filepath,
                max_num_particles=128,
                particle_features=my_particle_features,
                entry_start=0,
                entry_stop=num_jets
            )

            self.x_list.append(
                torch.tensor(x_particles, dtype=torch.float32)
                .transpose(1, 2)
            )

            self.y_list.append(
                torch.tensor(y, dtype=torch.float32).argmax(dim=1)
            )

        self.x = torch.cat(self.x_list, dim=0)
        self.y = torch.cat(self.y_list, dim=0)

        print(f"Total jets loaded: {len(self.y)}")
        print("Class distribution:", torch.bincount(self.y, minlength=10))

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):

        features = self.x[idx]

        # Four-vector convention: (E, px, py, pz)
        coords = features[:, [3, 0, 1, 2]]

        # Ten additional particle features
        scalars = features[:, 4:14]

        mask = (coords[:, 0] != 0).float()

        return self.y[idx], coords, scalars, mask


        label = self.y[idx]
        coords = features[:, 0:4] 
        scalars = features[:, 4:14] 
        # Float mask required for downstream matrix multiplication
        mask = (coords[:, 3] != 0).float() 
        return label, coords, scalars, mask

def collate_fn(batch):
    labels, coords, scalars, masks = zip(*batch)
    labels = torch.stack(labels)
    coords = torch.stack(coords)
    scalars = torch.stack(scalars)
    atom_mask = torch.stack(masks)
    
  
batch_size, n_nodes, _ = coords.shape

# Build fully connected edges with separate indices for each jet
row = torch.arange(n_nodes).repeat(n_nodes)
col = torch.arange(n_nodes).repeat_interleave(n_nodes)

offsets = (
    torch.arange(batch_size).repeat_interleave(n_nodes * n_nodes)
    * n_nodes
)

edges = [
    row.repeat(batch_size) + offsets,
    col.repeat(batch_size) + offsets
]

# Mask edges connected to padded particles
atom_mask_bool = atom_mask.bool()

edge_mask = (
    atom_mask_bool[:, row] &
    atom_mask_bool[:, col]
).float()

return labels, coords, scalars, atom_mask, edge_mask, edges

# ---------------------------------------------------------
# Main Training / Eval Loops
# ---------------------------------------------------------
def run(epoch, loader, partition):
    if partition == 'train':
        train_sampler.set_epoch(epoch)
        ddp_model.train()
    else:
        ddp_model.eval()

    res = {'time':0, 'correct':0, 'loss': 0, 'counter': 0, 'acc': 0,
           'loss_arr':[], 'correct_arr':[],'label':[],'score':[]}

    tik = time.time()
    loader_length = len(loader)

    for i, (label, p4s, nodes, atom_mask, edge_mask, edges) in enumerate(loader):
        if partition == 'train':
            optimizer.zero_grad()

        batch_size, n_nodes, _ = p4s.size()
        atom_positions = p4s.view(batch_size * n_nodes, -1).to(device, dtype)
        atom_mask = atom_mask.view(batch_size * n_nodes, -1).to(device)
        edge_mask = edge_mask.reshape(batch_size * n_nodes * n_nodes, -1).to(device)
        nodes = nodes.view(batch_size * n_nodes, -1).to(device,dtype)
        edges = [a.to(device) for a in edges]
        label = label.to(device, dtype).long()

        pred = ddp_model(scalars=nodes, x=atom_positions, edges=edges, node_mask=atom_mask,
                         edge_mask=edge_mask, n_nodes=n_nodes)
        
        predict = pred.max(1).indices
        correct = torch.sum(predict == label).item()
        loss = loss_fn(pred, label)
        
        if partition == 'train':
            loss.backward()
            optimizer.step()
        elif partition == 'test':
            score = torch.nn.functional.softmax(pred, dim = -1)
            res['label'].append(label)
            res['score'].append(score)

        res['time'] = time.time() - tik
        res['correct'] += correct
        res['loss'] += loss.item() * batch_size
        res['counter'] += batch_size
        res['loss_arr'].append(loss.item())
        res['correct_arr'].append(correct)

        if i != 0 and i % args.log_interval == 0:
            running_loss = sum(res['loss_arr'][-args.log_interval:])/len(res['loss_arr'][-args.log_interval:])
            running_acc = sum(res['correct_arr'][-args.log_interval:])/(len(res['correct_arr'][-args.log_interval:])*batch_size)
            avg_time = res['time']/res['counter'] * batch_size
            tmp_counter = utils.sum_reduce(res['counter'], device = device)
            tmp_loss = utils.sum_reduce(res['loss'], device = device) / tmp_counter
            tmp_acc = utils.sum_reduce(res['correct'], device = device) / tmp_counter
            if (args.local_rank == 0):
                print(">> %s \t Epoch %d/%d \t Batch %d/%d \t Loss %.4f \t Running Acc %.3f \t Total Acc %.3f \t Avg Batch Time %.4f" %
                     (partition, epoch + 1, args.epochs, i, loader_length, running_loss, running_acc, tmp_acc, avg_time))

    torch.cuda.empty_cache()
    # ---------- reduce -----------
    if partition == 'test':
        res['label'] = torch.cat(res['label']).unsqueeze(-1)
        res['score'] = torch.cat(res['score'])
        res['score'] = torch.cat((res['label'],res['score']),dim=-1)
    res['counter'] = utils.sum_reduce(res['counter'], device = device).item()
    res['loss'] = utils.sum_reduce(res['loss'], device = device).item() / res['counter']
    res['acc'] = utils.sum_reduce(res['correct'], device = device).item() / res['counter']
    return res

def train(res):
    for epoch in range(0, args.epochs):
        train_res = run(epoch, dataloaders['train'], partition='train')
        print("Time: train: %.2f \t Train loss %.4f \t Train acc: %.4f" % (train_res['time'],train_res['loss'],train_res['acc']))
        if epoch % args.val_interval == 0:
            if (args.local_rank == 0):
                # Ensure log directory exists
                os.makedirs(f"{args.logdir}/{args.exp_name}", exist_ok=True)
                torch.save(ddp_model.state_dict(), f"{args.logdir}/{args.exp_name}/checkpoint-epoch-{epoch}.pt")
            dist.barrier() 
            with torch.no_grad():
                val_res = run(epoch, dataloaders['val'], partition='val')
            if (args.local_rank == 0): 
                res['lr'].append(optimizer.param_groups[0]['lr'])
                res['train_time'].append(train_res['time'])
                res['val_time'].append(val_res['time'])
                res['train_loss'].append(train_res['loss'])
                res['train_acc'].append(train_res['acc'])
                res['val_loss'].append(val_res['loss'])
                res['val_acc'].append(val_res['acc'])
                res['epochs'].append(epoch)

                if val_res['acc'] > res['best_val']:
                    print("New best validation model, saving...")
                    torch.save(ddp_model.state_dict(), f"{args.logdir}/{args.exp_name}/best-val-model.pt")
                    res['best_val'] = val_res['acc']
                    res['best_epoch'] = epoch

                print("Epoch %d/%d finished." % (epoch, args.epochs))
                print("Train time: %.2f \t Val time %.2f" % (train_res['time'], val_res['time']))
                print("Train loss %.4f \t Train acc: %.4f" % (train_res['loss'], train_res['acc']))
                print("Val loss: %.4f \t Val acc: %.4f" % (val_res['loss'], val_res['acc']))
                print("Best val acc: %.4f at epoch %d." % (res['best_val'],  res['best_epoch']))

                json_object = json.dumps(res, indent=4)
                with open(f"{args.logdir}/{args.exp_name}/train-result.json", "w") as outfile:
                    outfile.write(json_object)

        if (epoch < 31):
            lr_scheduler.step(metrics=val_res['acc'])
        else:
            for g in optimizer.param_groups:
                g['lr'] = g['lr']*0.5

        dist.barrier()

def test(res):
    best_model = torch.load(f"{args.logdir}/{args.exp_name}/best-val-model.pt", map_location=device)
    ddp_model.load_state_dict(best_model)
    with torch.no_grad():
        test_res = run(0, dataloaders['test'], partition='test')

    pred = [torch.zeros_like(test_res['score']) for _ in range(dist.get_world_size())]
    dist.all_gather(pred, test_res['score'] )
    pred = torch.cat(pred).cpu()

    if (args.local_rank == 0):
        os.makedirs(f"{args.logdir}/{args.exp_name}", exist_ok=True)
        np.save(f"{args.logdir}/{args.exp_name}/score.npy", pred)
        
        # Stripped binary AUC metrics for 10-class compatibility
        metric = {'test_loss': test_res['loss'], 'test_acc': test_res['acc']}
        res.update(metric)
        print("Test: Loss %.4f \t Acc %.4f" % (test_res['loss'], test_res['acc']))
        
        json_object = json.dumps(res, indent=4)
        with open(f"{args.logdir}/{args.exp_name}/test-result.json", "w") as outfile:
            outfile.write(json_object)

if __name__ == "__main__":
    args = parser.parse_args()
    utils.args_init(args)

    torch.manual_seed(args.seed + args.local_rank)
    np.random.seed(args.seed + args.local_rank)

    dist.init_process_group(backend='nccl')
    device = torch.device("cuda:{}".format(args.local_rank))
    dtype = torch.float32

    # Load the single 100k chunk
    full_dataset = JetClassDataset(filepath=args.filepath)
    
    # Split: 80% Train, 10% Val, 10% Test
    train_size = int(0.8 * len(full_dataset))
    val_size = int(0.1 * len(full_dataset))
    test_size = len(full_dataset) - train_size - val_size
    train_data, val_data, test_data = random_split(full_dataset, [train_size, val_size, test_size])

    global train_sampler
    train_sampler = DistributedSampler(train_data, shuffle=True)
    val_sampler = DistributedSampler(val_data, shuffle=False)
    test_sampler = DistributedSampler(test_data, shuffle=False)

    dataloaders = {
        'train': DataLoader(train_data, batch_size=args.batch_size, sampler=train_sampler, collate_fn=collate_fn, num_workers=args.num_workers, drop_last=True),
        'val': DataLoader(val_data, batch_size=args.batch_size, sampler=val_sampler, collate_fn=collate_fn, num_workers=args.num_workers, drop_last=True),
        'test': DataLoader(test_data, batch_size=args.batch_size, sampler=test_sampler, collate_fn=collate_fn, num_workers=args.num_workers, drop_last=False)
    }

    # THESIS ARCHITECTURE REWRITE
    # n_scalar bumped from 2 to 10 (Thesis Features)
    # n_class bumped from 2 to 10 (JetClass Categories)
    model = LorentzNet(n_scalar = 10, n_hidden = args.n_hidden, n_class = 10,
                       dropout = args.dropout, n_layers = args.n_layers,
                       c_weight = args.c_weight)
                       
    model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model = model.to(device)
    global ddp_model
    ddp_model = DistributedDataParallel(model, device_ids=[args.local_rank])

    if (args.local_rank == 0):
        pytorch_total_params = sum(p.numel() for p in ddp_model.parameters())
        print("Network Size:", pytorch_total_params)
        for split in dataloaders.keys():
            print(f" {split} samples: {len(dataloaders[split].dataset)}")

    optimizer = optim.AdamW(ddp_model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    base_scheduler = CosineAnnealingWarmRestarts(optimizer, 4, 2 )
    lr_scheduler = utils.GradualWarmupScheduler(optimizer, multiplier=1,
                                                warmup_epoch=args.warmup_epochs,
                                                after_scheduler=base_scheduler) 
    loss_fn = nn.CrossEntropyLoss()

    res = {'epochs': [], 'lr' : [],
           'train_time': [], 'val_time': [],  'train_loss': [], 'val_loss': [],
           'train_acc': [], 'val_acc': [], 'best_val': 0, 'best_epoch': 0}

    if not args.test_mode:
        train(res)
        test(res)
    else:
        test(res)
