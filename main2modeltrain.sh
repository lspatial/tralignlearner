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


# Declare the pretrained model dictionary for the transformer models
declare -A pretrainmap
# Add key-value pairs for the python program
pretrainmap["segformer"]="/adt_ai/transferlearn_pretrained/segformer/mit-b3"
pretrainmap["doubleswint"]="/adt_ai/transferlearn_pretrained/doubleswint"
pretrainmap["swinunet"]="/adt_ai/transferlearn_pretrained/swinunet/swin_tiny_patch4_window7_224.pth"


# Parse named arguments
# Default values for these arguments
gpu=0
model="swinunet"
luclass="commercial"
basic_lr=0.01
max_epoch=2
pre_input_dim=3 
origin_input_dim=3

while [[ "$#" -gt 0 ]]; do
    case $1 in
        --gpu) gpu="$2"; shift ;;        
        --model) model="$2"; shift ;;   
        --luclass) luclass="$2"; shift ;;              
        --basic_lr) basic_lr="$2"; shift ;;              
        --max_epoch) max_epoch="$2"; shift ;;   
        --pre_input_dim) pre_input_dim="$2"; shift ;; 
        --origin_input_dim) origin_input_dim="$2"; shift ;; 
        *) echo "Unknown parameter passed: $1"; exit 1 ;;
    esac
    shift
done

#References lr: basic_lr_ar=(0.01 0.02 0.005 0.008)

#The test of the hyperparameters
opt_ar=("sgd")
npreslayer_ar=(6 5)
clip_val_ar=(0.01 0.005 0.008)
basechannel_inres_ar=(3 5)

rootpath="/adt_av2env/tlearn_sysub_test"
rmrootpath=0

if [ "$rmrootpath" -eq 1 ]; then
    if [ -d "$rootpath" ]; then
            echo "Removing directory: $rootpath"
            #rm -rf "$rootpath"
    fi
fi

echo 'basic_lr:'$basic_lr
baselinemodels=("unet" "deeplab3+")
counter=1
# Loop through array elements
for opt in "${opt_ar[@]}"; do
   for clip_val in "${clip_val_ar[@]}"; do
     for ninchannel  in "${basechannel_inres_ar[@]}"; do
        for npreslayer in "${npreslayer_ar[@]}"; do
           if printf "%s\n" "${baselinemodels[@]}" | grep -q "^$model$"; then
               echo "Baseline model training ... ..."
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
               python   ${modelmap["${model}"]}  --target_land $luclass --batch_size 24 --gpu $gpu  \
                   --optimizer $opt --learn_para all  --base_lr $basic_lr  \
                   --output_root $rootpath --max_epochs $max_epoch --clip_value $clip_val  \
                   --duty_flag $duty_flag_n

               wait
               echo "Counter:"$counter
               echo "The baseline task has been completed. Waiting to release GPU memory:"
               sleep 10
               for pid in $(ps -ef|grep -e '--gpu 1'|awk '{print $2}');do kill -9 $pid; done
               sleep 10
           else
               echo "Strating ${counter} #########################################"
               duty_flag="${model}_${luclass}_stage1_lr${basic_lr}_${opt}_cv${clip_val}_np${npreslayer}_nc${ninchannel}"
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
               python   ${modelmap["${model}"]}  --target_land $luclass --batch_size 24 --gpu $gpu  \
                   --pretrained_base_file ${pretrainmap["${model}"]} --origin_input_dim $origin_input_dim\
                   --pre_input_dim $pre_input_dim --input_align_way  mconvres --npreslayer $npreslayer  \
                   --basechannel_inres $ninchannel --optimizer $opt --learn_para inalign_decoder  \
                   --base_lr $basic_lr  --output_root $rootpath --max_epochs $max_epoch \
                   --clip_value $clip_val  --duty_flag $duty_flag_n

               wait
               echo "Counter:"$counter
               echo "The first stage task has been completed. Waiting to release GPU memory:"
               sleep 10
               for pid in $(ps -ef|grep -e '--gpu 1'|awk '{print $2}');do kill -9 $pid; done
               sleep 10


               pretrained_fl="${targetpath_n}/model/model_statedict_best.tor"
               duty_flag="${model}_${luclass}_stage2_lr${basic_lr}_${opt}_cv${clip_val}_np${npreslayer}_nc${ninchannel}"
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
               python swinunet_train.py --target_land $luclass --batch_size 24 --gpu $gpu  \
                   --pretrained_file $pretrained_fl \
                   --optimizer $opt  \
                   --learn_para all  --base_lr $basic_lr  \
                   --output_root $rootpath --max_epochs $max_epoch --clip_value $clip_val  \
                   --duty_flag $duty_flag_n
               wait
               counter=$((counter+1))
               echo "Finished the second stage task. Waiting to release GPU memory:"
               sleep 10
               for pid in $(ps -ef|grep -e '--gpu 1'|awk '{print $2}');do kill -9 $pid; done
               sleep 10
          fi
        done
     done
   done
done


##This code already finished the following testing
<<comment

comment