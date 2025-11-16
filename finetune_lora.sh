train_config_name=pi0_vlna_low_mem_finetune
exp_name=lora_vlna_pi0_base_up_down_1016
gpu_use=0,1,2,3

export CUDA_VISIBLE_DEVICES=$gpu_use
echo $CUDA_VISIBLE_DEVICES
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py $train_config_name --exp-name=$exp_name --overwrite