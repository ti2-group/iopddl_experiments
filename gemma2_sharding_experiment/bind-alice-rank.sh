#!/usr/bin/env bash
# Run once per GPU inside a Slurm step with block placement and --gpu-bind=none.
set -euo pipefail

if [[ ${SLURM_NTASKS:?} != 4 && $SLURM_NTASKS != 8 ]]; then
    echo "Expected four or eight ranks" >&2
    exit 1
fi
IFS=, read -ra gpus <<<"${CUDA_VISIBLE_DEVICES:?}"
if [[ ${#gpus[@]} != 4 || ${SLURM_LOCALID:?} -ge 4 ]]; then
    echo "Each host must expose its four GPUs to the rank wrapper" >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES="${gpus[$SLURM_LOCALID]}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export NCCL_NET_PLUGIN="${ALICE_PSM2_PLUGIN:?Set an absolute path to the synchronized PSM2 plugin}"
test -f "$NCCL_NET_PLUGIN"
printf '%s  %s\n' "${ALICE_PSM2_SHA256:?Set the expected synchronized plugin SHA-256}" \
    "$NCCL_NET_PLUGIN" | sha256sum --strict --check --status
export NCCL_NET=psm2-nccl
export NCCL_SOCKET_IFNAME="${ALICE_SOCKET_IFNAME:?Set an NCCL socket interface matching this fabric}"
export MPI_LOCALRANKID="$SLURM_LOCALID" MPI_LOCALNRANKS=4
export PSM2_DEVICES=hfi PSM2_CUDA=0 PSM2_GPUDIRECT=0 PSM2_NCCL_USE_GPUDIRECT=0
export NCCL_NET_GDR_LEVEL=LOC NCCL_NET_GDR_READ=0 NCCL_PROTO=^LL128
export NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0
export NCCL_BUFFSIZE=1048576 NCCL_MIN_NCHANNELS=8 NCCL_MAX_NCHANNELS=8 NCCL_NCHANNELS_PER_NET_PEER=8
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH NCCL_SET_THREAD_NAME=1
unset NCCL_IB_DISABLE NCCL_IB_HCA NCCL_ALGO FI_PROVIDER
exec "$@"
