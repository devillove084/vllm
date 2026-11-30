# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import Mock

import pytest

from vllm.distributed import parallel_state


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
