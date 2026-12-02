# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pickle
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import parallel_state


class TestPlaitGraphCapture(unittest.TestCase):
    def test_pipeline_metadata_uses_native_frame_and_preserves_large_objects(self):
        group = object.__new__(parallel_state.GroupCoordinator)
        pipeline = Mock(peer_metadata_limit=64 * 1024)
        group._plait_pipeline = pipeline
        group.isend_object = Mock()
        group.recv_object = Mock()
        metadata = [("request", "ready")]
        encoded = pickle.dumps(metadata)
        pipeline.recv_peer_metadata.return_value = encoded

        handle = group._isend_pipeline_metadata(metadata, 1)
        handle.wait()
        pipeline.send_peer_metadata.assert_called_once_with(encoded, 1)
        group.isend_object.assert_not_called()
        self.assertEqual(group._recv_pipeline_metadata(0), metadata)
        pipeline.recv_peer_metadata.assert_called_once_with(0)
        group.recv_object.assert_not_called()

        pipeline.peer_metadata_limit = 1
        pipeline.recv_peer_metadata.return_value = b""
        self.assertIs(
            group._isend_pipeline_metadata(metadata, 1), group.isend_object.return_value
        )
        pipeline.send_peer_metadata.assert_called_with(b"", 1)
        group.isend_object.assert_called_once_with(metadata, 1)
        self.assertIs(group._recv_pipeline_metadata(0), group.recv_object.return_value)
        group.recv_object.assert_called_once_with(src=0)

    def test_pipeline_receive_uses_compatible_input_binding(self):
        group = object.__new__(parallel_state.GroupCoordinator)
        group.world_size = 2
        group.rank_in_group = 1
        group.use_cpu_custom_send_recv = False
        group.device_group = None
        group.cpu_group = None
        group._plait_pipeline = Mock(device=torch.device("meta"), peer_metadata_limit=0)
        metadata = parallel_state.TensorMetadata(
            "cuda", torch.bfloat16, torch.Size([3, 8])
        )
        group.recv_object = Mock(return_value=[("hidden", metadata)])

        device = group._plait_pipeline.device
        target = torch.empty((8, 8), dtype=metadata.dtype, device=device)
        incompatible = (
            target[:2],
            target.to(torch.float16),
            torch.empty((8, 3), dtype=metadata.dtype, device=device).T,
            torch.empty(metadata.size, dtype=metadata.dtype, device="cpu"),
        )
        for binding in (target, *incompatible):
            with (
                self.subTest(binding=binding),
                patch.object(torch.distributed, "is_initialized", return_value=True),
            ):
                group.bind_plait_graph_inputs({"hidden": binding})
                result, handles, postprocess = group.irecv_tensor_dict()
                assert result is not None
                actual = result["hidden"]
                self.assertEqual(actual._base is target, binding is target)
                self.assertEqual(actual.shape, metadata.size)
                self.assertEqual(actual.dtype, metadata.dtype)
                self.assertEqual(actual.device, device)
                self.assertEqual(handles, [])
                self.assertEqual(postprocess, [])
                group._plait_pipeline.recv_into.assert_called_with(actual, 0)

    def test_pipeline_can_prepare_after_metadata_and_before_activations(self):
        group = object.__new__(parallel_state.GroupCoordinator)
        group.world_size = 2
        group.rank_in_group = 1
        group.use_cpu_custom_send_recv = False
        group.device_group = None
        group.cpu_group = None
        pipeline = Mock(device=torch.device("meta"), peer_metadata_limit=65536)
        group._plait_pipeline = pipeline
        shape = torch.Size([3, 8])
        metadata = parallel_state.TensorMetadata("cuda", torch.bfloat16, shape)
        pipeline.recv_peer_metadata.return_value = pickle.dumps([("hidden", metadata)])
        target = torch.empty(shape, dtype=metadata.dtype, device=pipeline.device)
        group.bind_plait_graph_inputs({"hidden": target})

        with patch.object(torch.distributed, "is_initialized", return_value=True):
            result, handles, postprocess = group.irecv_tensor_dict()
        pipeline.recv_peer_metadata.assert_called_once_with(0)
        pipeline.recv_into.assert_not_called()
        self.assertEqual(result, {})
        self.assertEqual(handles, [])
        self.assertEqual(len(postprocess), 1)
        postprocess[0]()
        assert result is not None
        self.assertIs(result["hidden"]._base, target)
        pipeline.recv_into.assert_called_once_with(result["hidden"], 0)
        with self.assertRaisesRegex(RuntimeError, "already started"):
            postprocess[0]()

        with patch.object(torch.distributed, "is_initialized", return_value=True):
            result, _, postprocess = group.irecv_tensor_dict()
        group.bind_plait_graph_inputs({"hidden": target})
        with self.assertRaisesRegex(RuntimeError, "binding has changed"):
            postprocess[0]()
        self.assertEqual(result, {})
        self.assertEqual(pipeline.recv_into.call_count, 1)

        with patch.object(torch.distributed, "is_initialized", return_value=True):
            result, _, postprocess = group.irecv_tensor_dict()
        pipeline.recv_into.side_effect = OSError("activation read failed")
        with self.assertRaisesRegex(OSError, "activation read failed"):
            postprocess[0]()
        with self.assertRaisesRegex(RuntimeError, "already started"):
            postprocess[0]()
        self.assertEqual(result, {})
        self.assertEqual(pipeline.recv_into.call_count, 2)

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
