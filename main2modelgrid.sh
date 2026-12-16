#!/bin/bash
# Hyperparameter grid search for single-stage (baseline) or two-stage training.
set -u -o pipefail

# ---------- models ----------
declare -A modelmap=(
  [unet]="unet_train.py"
  [deeplab3+]="deeplab3plus_train.py"
  [segformer]="segformer_train.py"
  [doubleswint]="doubleformer_train.py"
  [swinunet]="swinunet_train.py"
  [vmunet]="vmunet_train.py"
)
declare -A pretrainmap=(
  [segformer]="/sdb/tfpretrained/mit-b3"
  [doubleswint]="/sdb/tfpretrained/doubleswint"
  [swinunet]="/sdb/tfpretrained/swinunet/swin_tiny_patch4_window7_224.pth"
  [vmunet]="/sde/wkspace/vm_unet_pretrained/pre_trained_weights/vmamba_small_e238_ema.pth"
)

# ---------- grid (each accepts several values) ----------
opt=(sgd adam)
clip_val=(0.01 0.005 0.008)
npreslayer=(6 5 3 2 1)              # two-stage only
basechannel_inres=(3 5)       # two-stage only
basic_lr=(0.01 0.005 0.008)               # single-stage
basic_lr_stage1=(0.005)
basic_lr_stage2=(0.008)

# ---------- fixed settings ----------
gpu=0
model="swinunet"
target_land=(agriculture)
luclass=""
max_epoch=2
max_epoch_stage1=2
max_epoch_stage2=3
pre_input_dim=3
origin_input_dim=3
augment=true
rootpath="/sdc/tralgined_test2026"
lr_scheduler="polynomial"
doublestage=false
data_root="/sde/deepglobe/samples_border_0/agriculture_land/scheme0"
data_split=0.66
split_seed=1
input_align_way="mconvres"
num_classes=1
batch_size=24
skip_existing=true            # skip runs that already finished successfully
dry_run=false                 # print commands only
wait_sec=20

# ---------- arguments ----------
die() { echo "Error: $*" >&2; exit 1; }

while [[ $# -gt 0 ]]; do
  key="${1#--}"
  [[ "$1" == --* ]] || die "Unknown parameter: $1"
  shift
  vals=()
  while [[ $# -gt 0 && "$1" != --* ]]; do vals+=("$1"); shift; done
  [[ ${#vals[@]} -gt 0 ]] || die "--$key requires a value"
  case $key in
    opt|clip_val|npreslayer|basechannel_inres|basic_lr|basic_lr_stage1|basic_lr_stage2|target_land)
      declare -n ref="$key"; ref=("${vals[@]}"); unset -n ref ;;
    gpu|model|luclass|max_epoch|max_epoch_stage1|max_epoch_stage2|pre_input_dim|origin_input_dim|augment|rootpath|lr_scheduler|doublestage|data_root|data_split|split_seed|input_align_way|num_classes|batch_size|skip_existing|dry_run|wait_sec)
      [[ ${#vals[@]} -eq 1 ]] || die "--$key takes one value"
      printf -v "$key" '%s' "${vals[0]}" ;;
    *) die "Unknown parameter: --$key" ;;
  esac
done

[[ -n "${modelmap[$model]:-}" ]] || die "Unknown model: $model"
if [[ -z "$luclass" ]]; then
  if [[ ${#target_land[@]} -gt 3 ]]; then
    luclass="multi${#target_land[@]}"
  else
    luclass=$(IFS=-; echo "${target_land[*]}")
  fi
fi

# ---------- common python arguments ----------
common=(--target_land "${target_land[@]}" --data_root "$data_root" --split "$data_split"
        --split_seed "$split_seed" --batch_size "$batch_size" --gpu "$gpu"
        --num_classes "$num_classes" --origin_input_dim "$origin_input_dim"
        --pre_input_dim "$pre_input_dim" --output_root "$rootpath"
        --lr_scheduler "$lr_scheduler")
[[ "$augment" == true ]] && common+=(--augment)
base_pre=()
[[ -n "${pretrainmap[$model]:-}" ]] && base_pre=(--pretrained_base_file "${pretrainmap[$model]}")

# ---------- helpers ----------
find_done() {      # print the finished run directory for a base name, if any
  local d
  for d in "$rootpath/$1" "$rootpath/$1"_[0-9]*; do
    [[ -f "$d/.done" ]] && { echo "$d"; return 0; }
  done
  return 1
}

unique_name() {    # print an unused run name
  local name=$1 i=1
  while [[ -e "$rootpath/$name" ]]; do name="$1_$i"; ((i++)); done
  echo "$name"
}

failed=()
RUN_DIR=""

# run_stage <base_name> <python args...> ; sets RUN_DIR
run_stage() {
  local base=$1; shift
  if [[ "$skip_existing" == true ]] && RUN_DIR=$(find_done "$base"); then
    echo "SKIP (finished): $RUN_DIR"
    return 0
  fi
  local name rc log
  name=$(unique_name "$base")
  RUN_DIR="$rootpath/$name"
  local cmd=(python "${modelmap[$model]}" "${common[@]}" --duty_flag "$name" "$@")
  echo "=== $(date '+%F %T')  $name"
  printf '%q ' "${cmd[@]}"; echo
  [[ "$dry_run" == true ]] && return 0

  mkdir -p "$rootpath/logs"
  log="$rootpath/logs/$name.log"
  "${cmd[@]}" 2>&1 | tee "$log"
  rc=${PIPESTATUS[0]}
  if [[ $rc -eq 0 ]]; then
    mkdir -p "$RUN_DIR" && touch "$RUN_DIR/.done"
  else
    echo "FAILED (exit $rc): $name, log: $log" >&2
    failed+=("$name:$rc")
    [[ $rc -eq 130 ]] && exit 130     # Ctrl-C stops the whole grid
  fi
  sleep "$wait_sec"                   # let GPU memory be released
  return "$rc"
}

# ---------- grid ----------
for o in "${opt[@]}"; do
for cv in "${clip_val[@]}"; do
  if [[ "$doublestage" == false ]]; then
    extra=()
    [[ "$model" == doubleswint ]] && extra=(--input_align_way "$input_align_way")
    for lr in "${basic_lr[@]}"; do
      run_stage "${model}_${luclass}_lr${lr}_${o}_cv${cv}_baseline" \
        "${base_pre[@]}" "${extra[@]}" --optimizer "$o" --learn_para all \
        --base_lr "$lr" --max_epochs "$max_epoch" --clip_value "$cv"
    done
  else
    for nc in "${basechannel_inres[@]}"; do
    for np in "${npreslayer[@]}"; do
      align=(--input_align_way "$input_align_way" --npreslayer "$np" --basechannel_inres "$nc")
      for lr1 in "${basic_lr_stage1[@]}"; do
        run_stage "${model}_${luclass}_stage1_lr${lr1}_${o}_cv${cv}_np${np}_nc${nc}" \
          "${base_pre[@]}" "${align[@]}" --optimizer "$o" --learn_para inalign_decoder \
          --base_lr "$lr1" --max_epochs "$max_epoch_stage1" --clip_value "$cv" || continue
        best="$RUN_DIR/model/model_statedict_best.tor"
        if [[ "$dry_run" != true && ! -f "$best" ]]; then
          echo "Missing checkpoint: $best" >&2
          failed+=("$best:missing")
          continue
        fi
        for lr2 in "${basic_lr_stage2[@]}"; do
          # s1lr in the name keeps different stage-1 learning rates separate
          run_stage "${model}_${luclass}_stage2_s1lr${lr1}_lr${lr2}_${o}_cv${cv}_np${np}_nc${nc}" \
            --pretrained_file "$best" "${align[@]}" --optimizer "$o" --learn_para all \
            --base_lr "$lr2" --max_epochs "$max_epoch_stage2" --clip_value "$cv"
        done
      done
    done
    done
  fi
done
done

echo "Grid finished. Failures: ${#failed[@]}"
if [[ ${#failed[@]} -gt 0 ]]; then
  printf '  %s\n' "${failed[@]}"
  exit 1
fi