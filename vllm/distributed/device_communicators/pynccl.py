# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


# ===================== import region =====================
import contextlib
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup, ReduceOp

import vllm.envs as envs
from vllm.distributed.device_communicators.pynccl_wrapper import (
    NCCL_UNIQUE_ID_BYTES,
    NCCLLibrary,
    buffer_type,
    cudaStream_t,
    ncclComm_t,
    ncclDataTypeEnum,
    ncclRedOpTypeEnum,
    ncclUniqueId,
)
from vllm.distributed.utils import StatelessProcessGroup
from vllm.logger import init_logger
from vllm.utils.network_utils import get_ip
from vllm.utils.torch_utils import current_stream

if TYPE_CHECKING:
    from plait_nccl import CommHandle, PeerRequest
    from plait_nccl import NCCLLibrary as PlaitLibrary

    from vllm.distributed.plait_rendezvous import CommittedGroup

logger = init_logger(__name__)

_warmup_tls = threading.local()


def _warmup_deferred() -> bool:
    return getattr(_warmup_tls, "deferred", False)


def _load_collective_library(
    library_path: str | None, device: int | str | torch.device
):
    if not envs.VLLM_USE_PLAIT:
        return NCCLLibrary(library_path)

    from plait_nccl import NCCLLibrary as PlaitLibrary

    index = device if isinstance(device, int) else torch.device(device).index
    if index is None:
        index = torch.get_device_module(torch.device(device)).current_device()
    return PlaitLibrary(device=index)


def join_committed_model_group(
    device: torch.device, group: "CommittedGroup", rank: int, tensor_parallel: int
) -> "tuple[PlaitLibrary, CommHandle, CommHandle]":
    library = _load_collective_library(None, device)
    with torch.accelerator.device_index(device.index):
        tensor, pipeline = library.join_versioned_model_group(
            get_ip(),
            group.seeds,
            group.version,
            group.devices,
            rank,
            tensor_parallel,
            replicated_egress_bytes=group.replicated_egress_bytes,
        )
    return library, tensor, pipeline


def join_committed_decode_context_group(
    device: torch.device,
    group: "CommittedGroup",
    rank: int,
    tensor_parallel: int,
    decode_context_parallel: int,
) -> "tuple[PlaitLibrary, CommHandle, CommHandle, CommHandle]":
    library = _load_collective_library(None, device)
    with torch.accelerator.device_index(device.index):
        tensor, pipeline, context = library.join_versioned_decode_context_group(
            get_ip(),
            group.seeds,
            group.version,
            group.devices,
            rank,
            tensor_parallel,
            decode_context_parallel,
            replicated_egress_bytes=group.replicated_egress_bytes,
        )
    return library, tensor, pipeline, context


def join_committed_context_group(
    device: torch.device,
    group: "CommittedGroup",
    rank: int,
    tensor_parallel: int,
    prefill_context_parallel: int,
    decode_context_parallel: int,
) -> "tuple[PlaitLibrary, CommHandle, CommHandle, CommHandle, CommHandle]":
    library = _load_collective_library(None, device)
    with torch.accelerator.device_index(device.index):
        tensor, pipeline, decode, prefill = library.join_versioned_context_group(
            get_ip(),
            group.seeds,
            group.version,
            group.devices,
            rank,
            tensor_parallel,
            prefill_context_parallel,
            decode_context_parallel,
            replicated_egress_bytes=group.replicated_egress_bytes,
        )
    return library, tensor, pipeline, decode, prefill


def join_committed_expert_group(
    device: torch.device,
    group: "CommittedGroup",
    rank: int,
    layout: tuple[int, int, int, int],
) -> "tuple[PlaitLibrary, tuple[CommHandle, ...]]":
    library = _load_collective_library(None, device)
    with torch.accelerator.device_index(device.index):
        axes = library.join_versioned_expert_group(
            get_ip(),
            group.seeds,
            group.version,
            group.devices,
            rank,
            layout,
            replicated_egress_bytes=group.replicated_egress_bytes,
        )
    return library, axes


def _stream_pointer(stream) -> cudaStream_t:
    if hasattr(stream, "npu_stream"):
        # torch_npu can queue work on the host before it reaches the ACL stream.
        # Flush that queue before Plait reads the device buffer.
        stream.synchronize()
        return cudaStream_t(stream.npu_stream)
    return cudaStream_t(stream.cuda_stream)


@contextlib.contextmanager
def defer_comm_warmup_on_rocm():
    """Build communicators on this thread without their warm-up on ROCm, where
    the warm-up can deadlock if built next to a live engine whose existing
    communicators still have collectives in flight; instead the warm-up is
    deferred to when the engine is quiet (during commit).
    """
    from vllm.platforms import current_platform

    if not current_platform.is_rocm():
        yield
        return
    prev = _warmup_deferred()
    _warmup_tls.deferred = True
    try:
        yield
    finally:
        _warmup_tls.deferred = prev


_NCCL_SYMM_OPS_REGISTERED = False

_NCCL_SUSPEND_MEM = 0x01


def register_nccl_symmetric_ops(pynccl_comm):
    from vllm.distributed.device_communicators.pynccl_allocator import (
        nccl_symm_mem_context,
    )
    from vllm.utils.torch_utils import direct_register_custom_op

    global _NCCL_SYMM_OPS_REGISTERED
    if _NCCL_SYMM_OPS_REGISTERED:
        return
    _NCCL_SYMM_OPS_REGISTERED = True

    def all_reduce_symmetric_with_copy_impl(input_tensor: torch.Tensor) -> torch.Tensor:
        with nccl_symm_mem_context(pynccl_comm):
            symm_input = torch.empty_like(input_tensor)
            symm_output = torch.empty_like(input_tensor)
        symm_input.copy_(input_tensor)
        symm_output = pynccl_comm.all_reduce(symm_input, symm_output)
        return symm_output

    def all_reduce_symmetric_with_copy_fake(input_tensor: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(input_tensor)

    direct_register_custom_op(
        op_name="all_reduce_symmetric_with_copy",
        op_func=all_reduce_symmetric_with_copy_impl,
        fake_impl=all_reduce_symmetric_with_copy_fake,
    )


class PyNcclCommunicator:
    # None for communicators built via `from_unique_id_bytes` (no process group).
    group: ProcessGroup | StatelessProcessGroup | None

    def _current_stream(self):
        if envs.VLLM_USE_PLAIT:
            return torch.get_device_module(self.device).current_stream(self.device)
        return current_stream()

    def __init__(
        self,
        group: ProcessGroup | StatelessProcessGroup,
        device: int | str | torch.device,
        library_path: str | None = None,
        *,
        use_peer_group: bool = False,
        committed_group: "CommittedGroup | None" = None,
        plait_axis: "tuple[PlaitLibrary, CommHandle] | None" = None,
    ):
        """Args:
            group: the process group to work on. If None, it will use the
                default process group.
            device: the device to bind the PyNcclCommunicator to. If None,
                it will be bound to f"cuda:{local_rank}".
            library_path: the path to the NCCL library. If None, it will
                use the default library path.
        It is the caller's responsibility to make sure each communicator
        is bind to a unique device.

        """
        if not isinstance(group, StatelessProcessGroup):
            assert dist.is_initialized()
            assert dist.get_backend(group) != dist.Backend.NCCL, (
                "PyNcclCommunicator should be attached to a non-NCCL group."
            )
            # note: this rank is the rank in the group
            self.rank = dist.get_rank(group)
            self.world_size = dist.get_world_size(group)
        else:
            self.rank = group.rank
            self.world_size = group.world_size

        self.group = group

        # if world_size == 1, no need to create communicator
        if (
            self.world_size == 1 and committed_group is None
        ) or envs.VLLM_DISABLE_PYNCCL:
            self.available = False
            self.disabled = True
            return
        try:
            self.nccl = (
                _load_collective_library(library_path, device)
                if plait_axis is None
                else plait_axis[0]
            )
        except Exception:
            if envs.VLLM_USE_PLAIT:
                raise
            # disable because of missing NCCL library
            # e.g. in a non-GPU environment
            self.available = False
            self.disabled = True
            return

        self.available = True
        self.disabled = False
        self._suspended = False

        self.nccl_version = self.nccl.ncclGetRawVersion()
        if use_peer_group:
            if (
                not envs.VLLM_USE_PLAIT
                or isinstance(group, StatelessProcessGroup)
                or dist.get_backend(group) != dist.Backend.GLOO
            ):
                raise ValueError("Plait peer startup requires a Gloo process group")
            self._init_comm(
                device,
                peer_group=group,
                committed_group=committed_group,
                plait_handle=None if plait_axis is None else plait_axis[1],
            )
            if committed_group is not None:
                logger.info(
                    "vLLM joined committed Plait group %s", committed_group.version
                )
            else:
                logger.info_once(
                    "vLLM device communication is using Plait peer transport"
                )
            return

        if self.rank == 0:
            # get the unique id from NCCL
            self.unique_id = self.nccl.ncclGetUniqueId()
            if envs.VLLM_USE_PLAIT:
                logger.info_once("vLLM tensor collectives are using Plait")
            else:
                logger.info_once("vLLM is using nccl==%s", self.nccl.ncclGetVersion())
        else:
            # construct an empty unique id
            self.unique_id = ncclUniqueId()

        if not isinstance(group, StatelessProcessGroup):
            tensor = torch.ByteTensor(list(self.unique_id.internal))
            ranks = dist.get_process_group_ranks(group)
            # arg `src` in `broadcast` is the global rank
            dist.broadcast(tensor, src=ranks[0], group=group)
            byte_list = tensor.tolist()
            for i, byte in enumerate(byte_list):
                self.unique_id.internal[i] = byte
        else:
            self.unique_id = group.broadcast_obj(self.unique_id, src=0)
        self._init_comm(device)

    def _init_comm(
        self,
        device: int | str | torch.device,
        *,
        peer_group: ProcessGroup | None = None,
        committed_group: "CommittedGroup | None" = None,
        plait_handle: "CommHandle | None" = None,
    ) -> None:
        """Connect the communicator, then run the one-element warm-up."""
        if isinstance(device, int):
            device = torch.device(f"cuda:{device}")
        elif isinstance(device, str):
            device = torch.device(device)
        # now `device` is a `torch.device` object
        assert isinstance(device, torch.device)
        self.device = device
        # nccl communicator and stream will use this device
        with torch.accelerator.device_index(device.index):
            if plait_handle is not None:
                self.comm = plait_handle
            elif committed_group is not None:
                options = {}
                if committed_group.replicated_egress_bytes is not None:
                    options["replicated_egress_bytes"] = (
                        committed_group.replicated_egress_bytes
                    )
                self.comm = self.nccl.join_versioned_group(
                    get_ip(),
                    committed_group.seeds,
                    committed_group.version,
                    committed_group.devices,
                    self.rank,
                    **options,
                )
            elif peer_group is None:
                self.comm: ncclComm_t = self.nccl.ncclCommInitRank(
                    self.world_size, self.unique_id, self.rank
                )
            else:

                def exchange_endpoints(local):
                    members = [None] * self.world_size
                    dist.all_gather_object(members, local, group=peer_group)
                    return members

                options = {}
                egress = envs.VLLM_PLAIT_PEER_REPLICATED_EGRESS_BYTES
                if egress is not None:
                    options["replicated_egress_bytes"] = int(egress)
                self.comm = self.nccl.connect_peers(
                    get_ip(), self.rank, exchange_endpoints, **options
                )

            if _warmup_deferred():
                return

            stream = self._current_stream()
            # A small all_reduce for warmup.
            data = torch.zeros(1, device=device)
            self.all_reduce(data, stream=stream)
            stream.synchronize()
            del data

    @classmethod
    def from_unique_id_bytes(
        cls,
        unique_id_bytes: bytes,
        rank: int,
        world_size: int,
        device: int | str | torch.device,
        library_path: str | None = None,
    ) -> "PyNcclCommunicator":
        """Build a communicator from pre-shared ``ncclUniqueId`` bytes.

        For peers that cannot join a ``StatelessProcessGroup`` / TCPStore (e.g. a
        torch-free JAX trainer): every rank passes the same id, minted once via
        ``ncclGetUniqueId`` and shared out of band. There is no barrier, so all
        ranks must enter init concurrently or ``ncclCommInitRank`` hangs.

        Warm-up handshake: immediately after ``ncclCommInitRank`` this issues a
        one-element ``all_reduce`` (mirroring ``__init__``). It is a collective,
        so every peer -- including a foreign, non-vLLM rank -- must issue a
        matching one-element ``all_reduce`` before any other collective, or all
        ranks deadlock.
        """
        if len(unique_id_bytes) != NCCL_UNIQUE_ID_BYTES:
            raise ValueError(
                f"expected a {NCCL_UNIQUE_ID_BYTES}-byte NCCL unique id, "
                f"got {len(unique_id_bytes)} bytes"
            )
        if not 0 <= rank < world_size:
            raise ValueError(f"rank {rank} out of range for world_size {world_size}")

        self = cls.__new__(cls)
        self.rank = rank
        self.world_size = world_size
        self.group = None

        if self.world_size == 1 or envs.VLLM_DISABLE_PYNCCL:
            self.available = False
            self.disabled = True
            return self
        try:
            self.nccl = _load_collective_library(library_path, device)
        except Exception as e:
            # Unlike the TCPStore path, silently disabling here leaves the peer
            # blocked in ncclCommInitRank until timeout. The caller explicitly
            # asked to join from a unique id, so fail loudly instead.
            raise RuntimeError(
                "failed to load the collective library for unique-id rendezvous"
            ) from e

        self.available = True
        self.disabled = False
        self.nccl_version = self.nccl.ncclGetRawVersion()
        self.unique_id = self.nccl.unique_id_from_bytes(unique_id_bytes)
        self._init_comm(device)
        return self

    def destroy(self):
        if self.available and not self.disabled:
            # ncclCommAbort can block until all CUDA graphs that
            # captured NCCL ops on this comm are destroyed — and
            # those graphs are released later in this same main-
            # thread teardown, so a direct call here self-deadlocks.
            # Run it in a daemon thread with a timeout: the main
            # thread proceeds, the graphs drop, and the abort returns.
            def _abort():
                with torch.accelerator.device_index(self.device.index):
                    self.nccl.ncclCommAbort(self.comm)

            abort_thread = threading.Thread(target=_abort, daemon=True)
            abort_thread.start()
            abort_thread.join(timeout=5.0)
            self.available = False
            self.disabled = True

    def all_reduce(
        self,
        in_tensor: torch.Tensor,
        out_tensor: torch.Tensor = None,
        op: ReduceOp = ReduceOp.SUM,
        stream=None,
    ) -> torch.Tensor:
        if self.disabled:
            return None
        # nccl communicator created on a specific device
        # will only work on tensors on the same device
        # otherwise it will cause "illegal memory access"
        assert in_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {in_tensor.device}"
        )

        if out_tensor is None:
            out_tensor = torch.empty_like(in_tensor)

        if stream is None:
            stream = self._current_stream()
        self.nccl.ncclAllReduce(
            buffer_type(in_tensor.data_ptr()),
            buffer_type(out_tensor.data_ptr()),
            in_tensor.numel(),
            ncclDataTypeEnum.from_torch(in_tensor.dtype),
            ncclRedOpTypeEnum.from_torch(op),
            self.comm,
            _stream_pointer(stream),
        )
        return out_tensor

    def all_gather(
        self, output_tensor: torch.Tensor, input_tensor: torch.Tensor, stream=None
    ):
        if self.disabled:
            return
        # nccl communicator created on a specific device
        # will only work on tensors on the same device
        # otherwise it will cause "illegal memory access"
        assert input_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {input_tensor.device}"
        )
        if stream is None:
            stream = self._current_stream()
        self.nccl.ncclAllGather(
            buffer_type(input_tensor.data_ptr()),
            buffer_type(output_tensor.data_ptr()),
            input_tensor.numel(),
            ncclDataTypeEnum.from_torch(input_tensor.dtype),
            self.comm,
            _stream_pointer(stream),
        )

    def all_to_all(
        self, output_tensor: torch.Tensor, input_tensor: torch.Tensor
    ) -> None:
        if self.disabled:
            raise RuntimeError("Plait AllToAll requires a live communicator")
        if (
            input_tensor.device != self.device
            or output_tensor.device != self.device
            or output_tensor.dtype != input_tensor.dtype
            or not input_tensor.is_contiguous()
            or not output_tensor.is_contiguous()
            or output_tensor.shape != input_tensor.shape
            or input_tensor.ndim == 0
            or input_tensor.shape[0] % self.world_size != 0
        ):
            raise ValueError("Plait AllToAll requires matching contiguous peer buffers")
        if input_tensor.numel() == 0:
            return
        exchange = getattr(self.nccl, "ncclAlltoAll", None)
        if exchange is None:
            raise RuntimeError("The installed Plait library lacks native AllToAll")
        exchange(
            buffer_type(input_tensor.data_ptr()),
            buffer_type(output_tensor.data_ptr()),
            input_tensor.numel() // self.world_size,
            ncclDataTypeEnum.from_torch(input_tensor.dtype),
            self.comm,
            _stream_pointer(self._current_stream()),
        )

    @property
    def supports_all_reduce_requests(self) -> bool:
        return not self.disabled and getattr(
            self.comm, "supports_all_reduce_requests", False
        )

    def try_all_reduce(
        self, input_tensor: torch.Tensor, op: ReduceOp = ReduceOp.SUM
    ) -> Callable[[torch.Tensor], None] | None:
        if not self.supports_all_reduce_requests:
            return None
        assert input_tensor.device == self.device and input_tensor.is_contiguous()
        request = self.comm.try_all_reduce(
            input_tensor.data_ptr(),
            input_tensor.numel(),
            ncclDataTypeEnum.from_torch(input_tensor.dtype),
            ncclRedOpTypeEnum.from_torch(op),
            _stream_pointer(self._current_stream()).value or 0,
        )
        return None if request is None else self._peer_request_waiter(request)

    @property
    def supports_all_gather_requests(self) -> bool:
        return not self.disabled and getattr(
            self.comm, "supports_all_gather_requests", False
        )

    def try_all_gather(
        self,
        input_tensor: torch.Tensor,
    ) -> Callable[[torch.Tensor], None] | None:
        if not self.supports_all_gather_requests:
            return None
        assert input_tensor.device == self.device and input_tensor.is_contiguous()
        dtype = ncclDataTypeEnum.from_torch(input_tensor.dtype)
        request = self.comm.try_all_gather(
            input_tensor.data_ptr(),
            input_tensor.numel(),
            dtype,
            _stream_pointer(self._current_stream()).value or 0,
        )
        return None if request is None else self._peer_request_waiter(request)

    def _peer_request_waiter(
        self, request: "PeerRequest"
    ) -> Callable[[torch.Tensor], None]:
        def wait(output: torch.Tensor) -> None:
            assert output.device == self.device and output.is_contiguous()
            request.wait(
                output.data_ptr(),
                output.nbytes,
                _stream_pointer(self._current_stream()).value or 0,
            )

        return wait

    def all_gatherv(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        sizes: list[int],
        stream=None,
    ):
        if self.disabled:
            return
        # nccl communicator created on a specific device
        # will only work on tensors on the same device
        # otherwise it will cause "illegal memory access"
        assert input_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {input_tensor.device}"
        )
        if stream is None:
            stream = self._current_stream()
        assert output_tensor.shape[0] == sum(sizes)
        split_offset = 0
        self.nccl.ncclGroupStart()
        for root, split_size in enumerate(sizes):
            dst_slice = output_tensor[split_offset : split_offset + split_size]
            split_offset += split_size
            if envs.VLLM_USE_PLAIT and dst_slice.numel() == 0:
                continue
            self.nccl.ncclBroadcast(
                buffer_type(input_tensor.data_ptr()),
                buffer_type(dst_slice.data_ptr()),
                dst_slice.numel(),
                ncclDataTypeEnum.from_torch(input_tensor.dtype),
                root,
                self.comm,
                _stream_pointer(stream),
            )
        self.nccl.ncclGroupEnd()

    def reduce_scatter(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        op: ReduceOp = ReduceOp.SUM,
        stream=None,
    ):
        if self.disabled:
            return
        # nccl communicator created on a specific device
        # will only work on tensors on the same device
        # otherwise it will cause "illegal memory access"
        assert input_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {input_tensor.device}"
        )
        if stream is None:
            stream = self._current_stream()
        self.nccl.ncclReduceScatter(
            buffer_type(input_tensor.data_ptr()),
            buffer_type(output_tensor.data_ptr()),
            output_tensor.numel(),
            ncclDataTypeEnum.from_torch(input_tensor.dtype),
            ncclRedOpTypeEnum.from_torch(op),
            self.comm,
            _stream_pointer(stream),
        )

    def reduce_scatterv(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        sizes: list[int],
        op: ReduceOp = ReduceOp.SUM,
        stream=None,
    ):
        if self.disabled:
            return
        # nccl communicator created on a specific device
        # will only work on tensors on the same device
        # otherwise it will cause "illegal memory access"
        assert input_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {input_tensor.device}"
        )
        if stream is None:
            stream = self._current_stream()

        split_offset = 0
        self.nccl.ncclGroupStart()
        for root, split_size in enumerate(sizes):
            chunk = input_tensor[split_offset : split_offset + split_size, ...]
            split_offset += split_size
            if envs.VLLM_USE_PLAIT and chunk.numel() == 0:
                continue
            self.nccl.ncclReduce(
                buffer_type(chunk.data_ptr()),
                buffer_type(output_tensor.data_ptr()),
                chunk.numel(),
                ncclDataTypeEnum.from_torch(input_tensor.dtype),
                ncclRedOpTypeEnum.from_torch(op),
                root,
                self.comm,
                _stream_pointer(stream),
            )
        self.nccl.ncclGroupEnd()

    def reduce(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        root: int,
        op: ReduceOp = ReduceOp.SUM,
        stream=None,
    ):
        if self.disabled:
            return
        assert input_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {input_tensor.device}"
        )
        if stream is None:
            stream = self._current_stream()
        self.nccl.ncclReduce(
            buffer_type(input_tensor.data_ptr()),
            buffer_type(output_tensor.data_ptr()),
            input_tensor.numel(),
            ncclDataTypeEnum.from_torch(input_tensor.dtype),
            ncclRedOpTypeEnum.from_torch(op),
            root,
            self.comm,
            _stream_pointer(stream),
        )

    def scatter(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        sizes: list[int],
        root: int = 0,
        stream=None,
    ):
        if self.disabled:
            return
        assert output_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the output tensor is on {output_tensor.device}"
        )
        if stream is None:
            stream = self._current_stream()
        self.nccl.ncclGroupStart()
        if self.rank == root:
            split_offset = 0
            for dst, split_size in enumerate(sizes):
                if split_size == 0:
                    continue

                chunk = input_tensor[split_offset : split_offset + split_size, ...]
                if dst == root:
                    output_tensor.copy_(chunk)
                else:
                    self.send(chunk, dst, stream)
                split_offset += split_size
        elif sizes[self.rank] > 0:
            self.recv(output_tensor, root, stream)
        self.nccl.ncclGroupEnd()

    def send(self, tensor: torch.Tensor, dst: int, stream=None):
        if self.disabled:
            return
        assert tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {tensor.device}"
        )
        if stream is None:
            stream = self._current_stream()
        if tensor.dtype in [
            torch.float8_e5m2,
            torch.float8_e4m3fn,
            torch.float8_e4m3fnuz,
            torch.float8_e5m2fnuz,
        ]:
            nccl_dtype = ncclDataTypeEnum.from_torch(torch.uint8)
        else:
            nccl_dtype = ncclDataTypeEnum.from_torch(tensor.dtype)
        self.nccl.ncclSend(
            buffer_type(tensor.data_ptr()),
            tensor.numel(),
            nccl_dtype,
            dst,
            self.comm,
            _stream_pointer(stream),
        )

    def recv(self, tensor: torch.Tensor, src: int, stream=None):
        if self.disabled:
            return
        assert tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {tensor.device}"
        )
        if stream is None:
            stream = self._current_stream()
        if tensor.dtype in [
            torch.float8_e5m2,
            torch.float8_e4m3fn,
            torch.float8_e4m3fnuz,
            torch.float8_e5m2fnuz,
        ]:
            nccl_dtype = ncclDataTypeEnum.from_torch(torch.uint8)
        else:
            nccl_dtype = ncclDataTypeEnum.from_torch(tensor.dtype)
        self.nccl.ncclRecv(
            buffer_type(tensor.data_ptr()),
            tensor.numel(),
            nccl_dtype,
            src,
            self.comm,
            _stream_pointer(stream),
        )

    def broadcast(self, tensor: torch.Tensor, src: int, stream=None):
        if self.disabled:
            return
        assert tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {tensor.device}"
        )
        if stream is None:
            stream = self._current_stream()
        if src == self.rank:
            sendbuff = buffer_type(tensor.data_ptr())
            # NCCL requires the sender also to have a receive buffer
            recvbuff = buffer_type(tensor.data_ptr())
        else:
            sendbuff = buffer_type()
            recvbuff = buffer_type(tensor.data_ptr())
        self.nccl.ncclBroadcast(
            sendbuff,
            recvbuff,
            tensor.numel(),
            ncclDataTypeEnum.from_torch(tensor.dtype),
            src,
            self.comm,
            _stream_pointer(stream),
        )

    def group_start(self):
        self.nccl.ncclGroupStart()

    def group_end(self):
        self.nccl.ncclGroupEnd()

    def register_comm_window(self, tensor: torch.Tensor):
        return self.nccl.ncclCommWindowRegister(
            self.comm,
            buffer_type(tensor.data_ptr()),
            tensor.numel() * tensor.element_size(),
            1,
        )

    def register_comm_window_raw(self, ptr: int, size: int):
        return self.nccl.ncclCommWindowRegister(self.comm, buffer_type(ptr), size, 1)

    def deregister_comm_window(self, window):
        return self.nccl.ncclCommWindowDeregister(self.comm, window)

    def suspend(self):
        """Release comm GPU memory (collective, idempotent); keeps topology."""
        if self.disabled or self._suspended:
            return
        if not self.nccl.has_symbol("ncclCommSuspend"):
            logger.warning_once(
                "ncclCommSuspend is not available in the loaded NCCL/RCCL "
                "library (requires NCCL >= 2.29.7); skipping communicator "
                "memory suspension."
            )
            return
        self.nccl.ncclCommSuspend(self.comm, _NCCL_SUSPEND_MEM)
        self._suspended = True

    def resume(self):
        """Restore a suspended comm (collective); no-op unless suspended."""
        if self.disabled or not self._suspended:
            return
        self.nccl.ncclCommResume(self.comm)
        self._suspended = False

    def batch_isend_irecv(self, p2p_ops: list, stream=None):
        if self.disabled:
            return
        if stream is None:
            stream = self._current_stream()
        self.group_start()
        for op in p2p_ops:
            if op.op is torch.distributed.isend:
                self.send(op.tensor, op.group_peer, stream)
            elif op.op is torch.distributed.irecv:
                self.recv(op.tensor, op.group_peer, stream)

        self.group_end()
