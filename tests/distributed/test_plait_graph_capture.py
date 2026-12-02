# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import parallel_state


class TestPlaitGraphCapture(unittest.TestCase):
    def test_stage_local_graph_eligibility(self):
        parallel = SimpleNamespace(
            pipeline_parallel_size=2,
            tensor_parallel_size=1,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_expert_parallel=False,
        )
        config = SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=False),
            use_v2_model_runner=True,
            speculative_config=None,
            compilation_config=SimpleNamespace(
                cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY
            ),
            parallel_config=parallel,
        )
        with patch.object(parallel_state.envs, "VLLM_USE_PLAIT", True):
            self.assertTrue(parallel_state.uses_stage_local_plait_graphs(config))
            for name in (
                "tensor_parallel_size",
                "data_parallel_size",
                "prefill_context_parallel_size",
                "decode_context_parallel_size",
            ):
                with self.subTest(name=name), patch.object(parallel, name, 2):
                    self.assertFalse(
                        parallel_state.uses_stage_local_plait_graphs(config)
                    )
            with patch.object(parallel, "enable_expert_parallel", True):
                self.assertFalse(parallel_state.uses_stage_local_plait_graphs(config))
            with patch.object(config, "use_v2_model_runner", False):
                self.assertFalse(parallel_state.uses_stage_local_plait_graphs(config))

    def test_capture_uses_native_pipeline_context_only(self):
        device = torch.device("cpu")
        stream = object()
        for plait_pipeline in (None, object()):
            with self.subTest(plait_pipeline=plait_pipeline is not None):
                tp, pp, dp = (Mock() for _ in range(3))
                for group in (tp, pp, dp):
                    group.graph_capture.return_value = nullcontext()
                pp._plait_pipeline = plait_pipeline
                with (
                    patch.object(torch.cuda, "Stream", return_value=stream),
                    patch.object(parallel_state, "get_tp_group", return_value=tp),
                    patch.object(parallel_state, "get_pp_group", return_value=pp),
                    patch.object(parallel_state, "get_dp_group", return_value=dp),
                    parallel_state.graph_capture(device) as context,
                ):
                    self.assertIs(context.stream, stream)

                tp.graph_capture.assert_called_once_with(context)
                dp.graph_capture.assert_called_once_with(context)
                if plait_pipeline is None:
                    pp.graph_capture.assert_called_once_with(context)
                else:
                    pp.graph_capture.assert_not_called()
