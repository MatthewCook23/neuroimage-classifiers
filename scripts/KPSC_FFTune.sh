#!/bin/bash
#SBATCH --array=0-5
#SBATCH --error=/cluster/tufts/hugheslab/mcook03/slurmlog/err/log_%A_%a.err
#SBATCH --output=/cluster/tufts/hugheslab/mcook03/slurmlog/out/log_%A_%a.out
#SBATCH --gres=gpu:1
#SBATCH --mem=64g
#SBATCH --ntasks=4
#SBATCH --partition=gpu,hugheslab
#SBATCH --time=48:00:00

source ~/.bashrc
conda activate l3d_2024f_cuda

alphas=(0.1 0.01)
lrs=(0.1 0.01 0.001)
poolings=(Mean)
seed=1001
splits=(test_site_ids=9_train_site_ids=1_2_3_4_6_7_8_10_11_val_site_ids=5)

idx=$SLURM_ARRAY_TASK_ID

split=${splits[$((idx % ${#splits[@]}))]}
idx=$((idx / ${#splits[@]}))

pooling=${poolings[$((idx % ${#poolings[@]}))]}
idx=$((idx / ${#poolings[@]}))

lr=${lrs[$((idx % ${#lrs[@]}))]}
idx=$((idx / ${#lrs[@]}))

alpha=${alphas[$((idx % ${#alphas[@]}))]}
idx=$((idx / ${#alphas[@]}))

test_ids_string=${split#test_site_ids=}
test_ids_string=${test_ids_string%%_train_site_ids=*}

train_ids_string=${split#*_train_site_ids=}
train_ids_string=${train_ids_string%%_val_site_ids=*}

val_ids_string=${split##*_val_site_ids=}

IFS='_' read -ra test_site_ids <<< "$test_ids_string"
IFS='_' read -ra train_site_ids <<< "$train_ids_string"
IFS='_' read -ra val_site_ids <<< "$val_ids_string"

dataset_dir="/cluster/tufts/hugheslabkp/data_irb_required/KPSC_MRI_800_numpy"
experiments_dir="/cluster/tufts/hugheslab/mcook03/FFTuneResults/KP_WMD/${split}"
model_name="alpha=${alpha}_criterion=L1_lr=${lr}_pooling=${pooling}_seed=${seed}"

python ../src/KPSC_FFTune.py \
    --alpha="$alpha" \
    --batch_size=1 \
    --criterion="L1" \
    --dataset_dir="$dataset_dir" \
    --epochs=10 \
    --experiments_dir="$experiments_dir" \
    --test_site_ids "${test_site_ids[@]}" \
    --train_site_ids "${train_site_ids[@]}" \
    --val_site_ids "${val_site_ids[@]}" \
    --lr="$lr" \
    --model_name="$model_name" \
    --num_workers=2 \
    --pooling="$pooling" \
    --scanskip=2 \
    --save \
    --seed="$seed" \
    --weight_decay=0 

conda deactivate