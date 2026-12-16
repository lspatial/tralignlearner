#!/bin/bash

# Function to generate a unique target path and ensure parent directories exist
generate_unique_path() {
  local base_path=$1  # Base path passed as an argument
  local target_path=$base_path
  local counter=1

  # Loop to find a unique target path
  while [[ -e "$target_path" ]]; do
    target_path="${base_path}_${counter}"
    ((counter++))
  done

  # Ensure parent directories exist
  mkdir -p "$(dirname "$target_path")"

  echo "$target_path" "${counter}" # Return the unique path
}

# Declare the model dictionary
declare -A modelmap
# Add key-value pairs for the python program
modelmap["unet"]="unet_train.py"
modelmap["deeplab3+"]="deeplab3plus_train.py"
modelmap["segformer"]="segformer_train.py"
modelmap["doubleswint"]="doubleformer_train.py"
modelmap["swinunet"]="swinunet_train.py"
modelmap["vmunet"]="vmunet_train.py"

# Declare the pretrained model dictionary for the transformer models
declare -A pretrainmap
# Add key-value pairs for the python program
pretrainmap["segformer"]="/sdb/tfpretrained/mit-b3"
pretrainmap["doubleswint"]="/sdb/tfpretrained/doubleswint"
pretrainmap["swinunet"]="/sdb/tfpretrained/swinunet/swin_tiny_patch4_window7_224.pth"
pretrainmap["vmunet"]="/sde/wkspace/vm_unet_pretrained/pre_trained_weights/vmamba_small_e238_ema.pth"

# Parse named arguments
# Default values for these arguments
gpu=0
model="swinunet"
target_land_args=("agriculture")
basic_lr=0.01
basic_lr_stage1=0.005
basic_lr_stage2=0.008
max_epoch=2
max_epoch_stage1=2
max_epoch_stage2=3
pre_input_dim=3 
origin_input_dim=3
augment=true 
opt="sgd"
npreslayer=5 
clip_val=0.008
basechannel_inres=3
rootpath="/sdc/tralgined_test2026"
lr_scheduler="polynomial"
doublestage=false
model="swinunet"
data_root="/sde/deepglobe/samples_border_0/agriculture_land/scheme0" #"/sde/samples_border_0/forest_land/scheme0"
data_split=0.66
split_seed=1
input_align_way="mconvres"
num_classes=1 
batch_size=24
colormap_fl="" 
unknown_label=0 
image_ext=".npz"
label_ext=".npz"
image_size=224 

while [[ "$#" -gt 0 ]]; do
    case $1 in
        --gpu) gpu="$2"; shift ;;        
        --model) model="$2"; shift ;;   
        --image_ext) image_ext="$2"; shift ;;   
        --label_ext) label_ext="$2"; shift ;;   
        --image_size) image_size="$2"; shift ;; 
        --colormap_fl) colormap_fl="$2"; shift ;;
        --unknown_label) unknown_label="$2"; shift ;;
        --target_land)
            shift
            target_land_args=()
            while [[ "$#" -gt 0 && ! "$1" =~ ^-- ]]; do
                target_land_args+=("$1")
                shift
            done
            if [[ "${#target_land_args[@]}" -eq 0 ]]; then
                echo "Error: --target_land requires at least one value" >&2
                exit 1
            fi
            continue
            ;;
        --basic_lr) basic_lr="$2"; shift ;;       
        --basic_lr_stage1) basic_lr_stage1="$2"; shift ;;
        --basic_lr_stage2) basic_lr_stage2="$2"; shift ;;       
        --batch_size) batch_size="$2"; shift ;;
        --max_epoch) max_epoch="$2"; shift ;;   
        --max_epoch_stage1) max_epoch_stage1="$2"; shift ;;
        --max_epoch_stage2) max_epoch_stage2="$2"; shift ;;
        --pre_input_dim) pre_input_dim="$2"; shift ;; 
        --origin_input_dim) origin_input_dim="$2"; shift ;; 
        --augment) augment="$2"; shift ;; 
        --opt) opt="$2"; shift ;;
        --npreslayer) npreslayer="$2"; shift ;;
        --clip_val) clip_val="$2"; shift ;;
        --basechannel_inres) basechannel_inres="$2"; shift ;;
        --rootpath) rootpath="$2"; shift ;;
        --lr_scheduler) lr_scheduler="$2"; shift ;;
        --doublestage) doublestage="$2"; shift ;;
        --data_root) data_root="$2"; shift ;;
        --data_split) data_split="$2"; shift ;;
        --split_seed) split_seed="$2"; shift ;;
        --input_align_way) input_align_way="$2"; shift ;;
        --num_classes) num_classes="$2"; shift ;;
        *) echo "Unknown parameter passed: $1"; exit 1 ;;
    esac
    shift
done

augment_args=""
if [[ "$augment" == "true" ]]; then
    augment_args+=" --augment"
fi

pretained_base_fl_arg=""
if [[ "$model" == "segformer" || "$model" == "doubleswint" || "$model" == "swinunet" || "$model" == "vmunet" ]]; then
    pretained_base_fl_arg+=" --pretrained_base_file ${pretrainmap["${model}"]}"
fi

input_align_way_arg=""
if [[ "$model" == "doubleswint" ]]; then
    input_align_way_arg+=" --input_align_way $input_align_way"
fi  

colormap_fl_args=""
if [[ -n "$colormap_fl" ]]; then
    colormap_fl_args+=" --colormap_fl $colormap_fl"
fi

rmrootpath=1
if [ "$rmrootpath" -eq 1 ]; then
    if [ -d "$rootpath" ]; then
            echo "Removing directory: $rootpath"
            rm -rf "$rootpath"
    fi
fi

if [[ "$doublestage" == "false" ]]; then
    echo "Model training ... ..."
    duty_flag="${model}_${luclass}_lr${basic_lr}_${opt}_cv${clip_val}_baseline"
    targetpath="${rootpath}/${duty_flag}"
    read targetpath_n counter <<< $(generate_unique_path "$targetpath")
    if [ "$counter" -gt 1 ]; then
        duty_flag_n="${duty_flag}_${counter-1}"
        continue 
    else
        duty_flag_n=$duty_flag
    fi
    echo  "targetpath_n:$targetpath_n"
    echo "duty_flag_n:'$duty_flag_n"
    echo "The baseline ${model} training ... ... "

    echo "Target land: ${target_land_args[@]}"
    python   ${modelmap["${model}"]}  --target_land "${target_land_args[@]}"  --data_root $data_root --split $data_split \
        $pretained_base_fl_arg --pre_input_dim $pre_input_dim  --origin_input_dim $origin_input_dim\
        --split_seed $split_seed --batch_size $batch_size --gpu $gpu  $input_align_way_arg \
        --optimizer $opt --learn_para all  --base_lr $basic_lr  --num_classes $num_classes\
        --output_root $rootpath --max_epochs $max_epoch --clip_value $clip_val  $colormap_fl_args  --unknown_label $unknown_label\
        --duty_flag $duty_flag_n $augment_args --lr_scheduler $lr_scheduler --image_ext $image_ext --label_ext $label_ext --image_size $image_size 
else
    echo "Strating double modeling #########################################"
    duty_flag="${model}_${luclass}_stage1_lr${basic_lr_stage1}_${opt}_cv${clip_val}_np${npreslayer}_nc${basechannel_inres}"
    targetpath="${rootpath}/${duty_flag}"
    read targetpath_n counter <<< $(generate_unique_path "$targetpath")
    if [ "$counter" -gt 1 ]; then
        duty_flag_n="${duty_flag}_${counter-1}"
    else
        duty_flag_n=$duty_flag
    fi
    echo  "targetpath_n:$targetpath_n"
    echo "duty_flag_n:'$duty_flag_n"
    echo "The first stage training ... ... "
    python   ${modelmap["${model}"]}  --target_land "${target_land_args[@]}"   --data_root $data_root --split $data_split \
        --split_seed $split_seed --batch_size $batch_size --gpu $gpu  --num_classes $num_classes \
        --pretrained_base_file ${pretrainmap["${model}"]} --origin_input_dim $origin_input_dim\
        --pre_input_dim $pre_input_dim --input_align_way  $input_align_way --npreslayer $npreslayer  \
        --basechannel_inres $basechannel_inres --optimizer $opt --learn_para inalign_decoder  \
        --base_lr $basic_lr_stage1  --output_root $rootpath --max_epochs $max_epoch_stage1 $colormap_fl_args --unknown_label $unknown_label\
        --clip_value $clip_val  --duty_flag $duty_flag_n $augment_args --lr_scheduler $lr_scheduler --image_ext $image_ext --label_ext $label_ext --image_size $image_size 

    wait
    echo "Counter:"$counter
    echo "The first stage task has been completed. Waiting to release GPU memory:"
    sleep 20
#    for pid in $(ps -ef|grep -e '--gpu 1'|awk '{print $2}');do kill -9 $pid; done
#    sleep 10

    pretrained_fl="${targetpath_n}/model/model_statedict_best.tor"
    duty_flag="${model}_${luclass}_stage2_lr${basic_lr_stage2}_${opt}_cv${clip_val}_np${npreslayer}_nc${basechannel_inres}"
    targetpath="${rootpath}/${duty_flag}"
    read targetpath_n counter <<< $(generate_unique_path "$targetpath")
    if [ "$counter" -gt 1 ]; then
        duty_flag_n="${duty_flag}_${counter-1}"
    else
        duty_flag_n=$duty_flag
    fi
    echo  $targetpath_n
    echo 'The second stage training ... ... '
    echo 'The pretrained model:'$pretrained_fl
    echo  "targetpath_n:$targetpath_n"
    echo "duty_flag_n:'$duty_flag_n"
    mkdir -p  $targetpath_n
    python ${modelmap["${model}"]}  --target_land "${target_land_args[@]}" --data_root $data_root --split $data_split \
        --split_seed $split_seed  --batch_size $batch_size --gpu $gpu  --num_classes $num_classes\
        --pretrained_file $pretrained_fl  --origin_input_dim $origin_input_dim \
        --pre_input_dim $pre_input_dim --input_align_way  $input_align_way --npreslayer $npreslayer  \
        --basechannel_inres $basechannel_inres  --optimizer $opt  \
        --learn_para all  --base_lr $basic_lr_stage2  $colormap_fl_args --unknown_label $unknown_label\
        --output_root $rootpath --max_epochs $max_epoch_stage2 --clip_value $clip_val  \
        --duty_flag $duty_flag_n $augment_args --lr_scheduler $lr_scheduler --image_ext $image_ext --label_ext $label_ext --image_size $image_size  
fi


