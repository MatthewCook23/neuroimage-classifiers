import argparse
import os
import types
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
import torch
import torchvision
from transformers import ViTModel
from peft import LoraConfig, TaskType, get_peft_model
import time
# Importing our custom module(s)
import datasets
import losses
import models
import utils

# python ../src/fine-tune_oasis-3.py 
# --alpha=0.0 
# --batch_size=2 
# --criterion='ERM' 
# --dataset_dir='/cluster/tufts/hugheslab/datasets/OASIS-3_MRI_numpy' 
# --epochs=100 
# --experiments_dir='/cluster/tufts/hugheslab/eharve06/pooling/experiments/test' 
# --lr=0.01 --num_workers=0 
# --model_name='test' 
# --seed=42 
# --weight_decay=0.0
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='main.py')
    #PARSER training hyperparameters arguments
    parser.add_argument('--alpha', default=0.0, help='TODO (default: 0.0)', type=float)
    parser.add_argument('--batch_size', default=64, help='Batch size (default: 64)', type=int)
    parser.add_argument('--criterion', default='ERM', help='TODO (default: \'ERM\')', type=str)
    parser.add_argument('--epochs', default=1000, help='Number of epochs (default: 1000)', type=int)
    parser.add_argument('--lr', default=0.01, help='Learning rate (default: 0.01)', type=float)
    parser.add_argument('--weight_decay', default=0.0, help='Weight decay (default: 0.0)', type=float)
    parser.add_argument('--early_stopping', default=15, type=int)

    #PARSER Misc Hyperparameters
    parser.add_argument("--neighbors", default=1, help="Number of neighbors for SmAP pooling (default: 1)", type=int)
    parser.add_argument('--num_channels', default=2, help='Number of channels (default: 2)', type=int)
    parser.add_argument('--num_workers', default=0, help='Number of workers (default: 0)', type=int)
    parser.add_argument("--pooling", default="max", help="Pooling operation (default: \"max\")", type=str)
    parser.add_argument('--seed', default=42, help='TODO (default: 42)', type=int)
    parser.add_argument('--task', default= 'idWMD')

    #PARSER data arguments
    parser.add_argument('--dataset_dir', default='', help='Directory to dataset (default: \'\')', type=str)
    parser.add_argument('--test_site_ids', default=[9], help='Test splits (default: [9])', nargs='+', type=int)
    parser.add_argument('--train_site_ids', default=[1, 2, 3, 4, 6, 7, 8, 10, 11], help='Train splits (default: [1, 2, 3, 4, 6, 7, 8, 10, 11])', nargs='+', type=int)
    parser.add_argument('--val_site_ids', default=[5], help='Test splits (default: [5])', nargs='+', type=int)

    #PARSER book keeping arguments
    parser.add_argument('--save', action='store_true', default=False, help='Whether or not to save the model (default: False)')
    parser.add_argument('--model_name', default='test', help='Model name (default: \'test\')', type=str)
    parser.add_argument('--experiments_dir', default='', help='Directory to save experiments (default: \'\')', type=str)
    
    #PARSER lora arguments
    parser.add_argument('--LoraModules',default=["q_proj", "v_proj"], type=str, nargs= "+")
    parser.add_argument('--loraR', default= 4, type=int)
    parser.add_argument('--loraA', default= 32, type=int)
    parser.add_argument('--loraDrop', default= 0.1, type=float)

    #PARSER get arguments
    args = parser.parse_args()

    
    os.makedirs(args.experiments_dir, exist_ok=True)


    labels_df = pd.read_csv(f'{args.dataset_dir}/labels.csv')  
    train_df = labels_df[labels_df['SiteID'].isin(args.train_site_ids)]
    val_df = labels_df[labels_df['SiteID'].isin(args.val_site_ids)]
    test_df = labels_df[labels_df['SiteID'].isin(args.test_site_ids)]

    with torch.no_grad():
        transform = torchvision.transforms.Compose([
            lambda path: utils.read_npz(path, modality='T2', scanSkip=2),
            lambda image: image.permute(3, 0, 1, 2),
            lambda image: utils.pad_image(image),
            lambda image: torchvision.transforms.functional.resize(image, (224, 224), antialias=True),
            lambda image: torch.rot90(image, k=1, dims=[-2, -1]),
        ])

        train_dataset = datasets.MILPathDataset(train_df.path.values, torch.tensor(train_df[args.task].values, dtype=torch.float32), transform)
        
        means, stds = [], []

        for image, num_slices, label in train_dataset:
            means.append(torch.mean(image, dim=(0, 2, 3)).tolist())
            stds.append(torch.std(image, dim=(0, 2, 3)).tolist())

        mean = torch.tensor(means).mean(dim=0)
        std = torch.tensor(stds).mean(dim=0)
        
    transform = torchvision.transforms.Compose([
        lambda path: utils.read_npz(path, modality='T2', scanSkip=2),
        lambda image: image.permute(3, 0, 1, 2),
        lambda image: utils.pad_image(image),
        lambda image: torchvision.transforms.functional.resize(image, (224, 224), antialias=True),
        lambda image: torch.rot90(image, k=1, dims=[-2, -1]),
        lambda image: (image - mean.view(1, -1, 1, 1)) / std.view(1, -1, 1, 1),
    ])

    train_dataset = datasets.MILPathDataset(train_df.path.values, torch.tensor(train_df[args.task].values, dtype=torch.float32), transform)
    val_dataset = datasets.MILPathDataset(val_df.path.values, torch.tensor(val_df[args.task].values, dtype=torch.float32), transform)
    test_dataset = datasets.MILPathDataset(test_df.path.values, torch.tensor(test_df[args.task].values, dtype=torch.float32), transform)
    
    shuffled_train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=utils.collate_fn, drop_last=True)
    train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, num_workers=args.num_workers, collate_fn=utils.collate_fn)
    val_dataloader = torch.utils.data.DataLoader(val_dataset, batch_size=args.batch_size, num_workers=args.num_workers, collate_fn=utils.collate_fn)
    test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=args.batch_size, num_workers=args.num_workers, collate_fn=utils.collate_fn)
    
    encoderModel = ViTModel.from_pretrained("google/vit-base-patch16-224",
                                            add_pooling_layer=False)
    old_proj = encoderModel.embeddings.patch_embeddings.projection
    new_proj = torch.nn.Conv2d(
        in_channels=1,
        out_channels=old_proj.out_channels,
        kernel_size=old_proj.kernel_size,
        stride=old_proj.stride,
        padding=old_proj.padding,
        bias=old_proj.bias is not None,
    )
    # Initialize from RGB weights
    with torch.no_grad():
        new_proj.weight.copy_(old_proj.weight.sum(dim=1, keepdim=True))
        if old_proj.bias is not None:
            new_proj.bias.copy_(old_proj.bias)
    encoderModel.embeddings.patch_embeddings.projection = new_proj
    encoderModel.embeddings.patch_embeddings.num_channels = 1
    encoderModel.config.num_channels = 1

    peftConfig = LoraConfig(target_modules=args.LoraModules, 
                            inference_mode=False, 
                            r=args.loraR, lora_alpha=args.loraA, lora_dropout=args.loraDrop)

    peftModel = get_peft_model(encoderModel, peftConfig)

    eToEModel = models.endToEndModel(peftModel, 'Mean', in_features=768, out_features=1)
        
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(device)
    eToEModel.to(device)
    
    assert args.criterion in ['ERM', 'L1', 'L2']
    if args.criterion == 'ERM':
        criterion = losses.ERMLoss(criterion=torch.nn.BCEWithLogitsLoss())
    elif args.criterion == 'L1':
        criterion = losses.L1Loss(alpha=args.alpha, criterion=torch.nn.BCEWithLogitsLoss())
    elif args.criterion == 'L2':
        criterion = losses.L2Loss(alpha=args.alpha, criterion=torch.nn.BCEWithLogitsLoss())
    
    optimizer = torch.optim.SGD(eToEModel.parameters(), lr=args.lr, weight_decay=args.weight_decay, momentum=0.9)
    
    columns = ['epoch', 'test_auroc', 'test_auprc', 'test_bal_acc', 'test_loss', 'test_nll', 'train_auroc', 'train_auprc', 'train_bal_acc', 'train_loss', 'train_nll', 'val_auroc', 'val_auprc', 'val_bal_acc', 'val_loss', 'val_nll', 'time']
    model_history_df = pd.DataFrame(columns=columns)

    #Initial "best" validation auroc for early stopping
    best_val_auroc = -float('inf')

    for epoch in range(args.epochs):
        start_time = time.perf_counter()
        shuffled_train_metrics = utils.train_one_epoch(eToEModel, criterion, optimizer, shuffled_train_dataloader)
        end_time = time.perf_counter()
        total_time = end_time - start_time
        #train_metrics = utils.evaluate(model, criterion, train_dataloader)
        train_metrics = shuffled_train_metrics
        val_metrics = utils.evaluate(eToEModel, criterion, val_dataloader)
        test_metrics = utils.evaluate(eToEModel, criterion, test_dataloader)

        row = [epoch, test_metrics['auroc'], test_metrics['auprc'], test_metrics['bal_acc'], test_metrics['loss'], test_metrics['nll'], train_metrics['auroc'], train_metrics['auprc'], train_metrics['bal_acc'], train_metrics['loss'], train_metrics['nll'], val_metrics['auroc'], val_metrics['auprc'], val_metrics['bal_acc'], val_metrics['loss'], val_metrics['nll'], total_time]
        model_history_df.loc[epoch] = row
        print(model_history_df.iloc[epoch])
        model_history_df.to_csv(f'{args.experiments_dir}/{args.model_name}.csv')

        current_val_auroc = val_metrics['auroc']
        epochs_without_improvement = 0

        if current_val_auroc > best_val_auroc:
            best_val_auroc = current_val_auroc
            epochs_without_improvement = 0
            if args.save:
                torch.save(
                    eToEModel.state_dict(),
                    f'{args.experiments_dir}/{args.model_name}.pt'
                )
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= args.early_stopping:
            break

        '''
        val_auroc_series = model_history_df[model_history_df.train_auroc > model_history_df.val_auroc].val_auroc
        if args.save and epoch == (val_auroc_series.idxmax() if not val_auroc_series.empty else None):
            torch.save(eToEModel.state_dict(), f'{args.experiments_dir}/{args.model_name}.pt')
        '''
            