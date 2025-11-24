set -x

# cd /opt/tiger
# git clone https://github.com/deepseek-ai/DeepEP.git
# cd DeepEP
# git reset a84a248 --hard
# env | grep ARNOLD_WORKER
# echo "==================================================="
# export NVSHMEM_IB_ENABLE_IBGDA=1
# export NVSHMEM_IBGDA_NIC_HANDLER=gpu
# export NVSHMEM_ENABLE_NIC_PE_MAPPING='1'
# # ibv_devinfo
# export NVSHMEM_HCA_LIST='mlx5_1,mlx5_2,mlx5_3'

# MASTER_PORT_0=$(echo $ARNOLD_WORKER_0_PORT | cut -d ',' -f 6)
# MASTER_ADDR="[${ARNOLD_WORKER_0_HOST}]" 
MASTER_ADDR=${MASTER_ADDR:-"10.124.173.185"}
MASTER_PORT=${MASTER_PORT:-10556}
WORLD_SIZE=${WORLD_SIZE:-2}
RANK=${RANK:-${ARNOLD_ID:-0}}

MASTER_ADDR="$MASTER_ADDR" MASTER_PORT=$MASTER_PORT WORLD_SIZE=$WORLD_SIZE RANK=$RANK \
python ./tests/test_internode.py 2>&1 | tee debug_${RANK}.log

# python ./tests/test_low_latency.py
