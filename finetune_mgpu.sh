torchrun --nproc_per_node=4 \
    scripts/train_pytorch.py pi0_vlna_finetune --exp_name=vlna_pi0_base_up_down_1118_mgpu --save_interval 300
