# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.distributed import parallel_state
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator


@pytest.mark.parametrize("ranks,preserve_order", [([0, 1], False), ([1, 0], True)])
def test_dcp_coordinator_rank_order_option(monkeypatch, ranks, preserve_order):
    monkeypatch.setenv("VLLM_USE_PLAIT", "0")
    monkeypatch.delenv("VLLM_PLAIT_TP_GROUP_CONFIG", raising=False)
    coordinator = Mock()
    monkeypatch.setattr(parallel_state, "GroupCoordinator", coordinator)

    parallel_state.init_model_parallel_group(
        [ranks], local_rank=0, backend="gloo", group_name="dcp"
    )

    options = coordinator.call_args.kwargs
    if preserve_order:
        assert options["preserve_rank_order"] is True
    else:
        assert "preserve_rank_order" not in options


def test_slot_ordered_all_to_all_uses_device_scope(monkeypatch):
    torch_exchange = Mock()
    monkeypatch.setattr(torch.distributed, "all_to_all_single", torch_exchange)
    group = parallel_state.GroupCoordinator.__new__(parallel_state.GroupCoordinator)
    group.device_group = Mock()
    input_tensor = torch.empty(2, 3)
    output_tensor = torch.empty_like(input_tensor)

    group.device_communicator = Mock()
    group.all_to_all_single(output_tensor, input_tensor)
    group.device_communicator.all_to_all_single.assert_called_once_with(
        output_tensor, input_tensor
    )
    torch_exchange.assert_not_called()

    group.device_communicator = None
    group.all_to_all_single(output_tensor, input_tensor)
    torch_exchange.assert_called_once_with(
        output_tensor, input_tensor, group=group.device_group
    )


def test_plait_all_to_all_counts_elements_per_destination():
    communicator = PyNcclCommunicator.__new__(PyNcclCommunicator)
    communicator.disabled = False
    communicator.world_size = 2
    communicator.device = torch.device("cpu")
    communicator.comm = Mock()
    communicator.nccl = Mock()
    communicator._current_stream = lambda: SimpleNamespace(cuda_stream=7)
    tensor = torch.empty(4, 3, dtype=torch.float32)
    communicator.all_to_all(torch.empty_like(tensor), tensor)
    args = communicator.nccl.ncclAlltoAll.call_args.args
    assert args[2] == 6
    assert args[-1].value == 7

    misaligned = torch.empty(3, 2, dtype=torch.float32)
    with pytest.raises(ValueError, match="peer buffers"):
        communicator.all_to_all(torch.empty_like(misaligned), misaligned)
