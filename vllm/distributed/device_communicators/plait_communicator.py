# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
from torch.distributed import ProcessGroup

from vllm.distributed.device_communicators.base_device_communicator import (
    DeviceCommunicatorBase,
)
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
from vllm.distributed.plait_rendezvous import CommittedGroup
from vllm.logger import init_logger
from vllm.utils.network_utils import get_ip

if TYPE_CHECKING:
    from plait_nccl import CommHandle
    from plait_nccl import NCCLLibrary as PlaitLibrary

logger = init_logger(__name__)


class PlaitCommunicator(DeviceCommunicatorBase):
    """Use Plait peer transport for device tensors across platforms."""

    def __init__(
        self,
        cpu_group: ProcessGroup,
        device: torch.device,
        unique_name: str,
        committed_group: CommittedGroup | None = None,
        *,
        plait_axis: "tuple[PlaitLibrary, CommHandle] | None" = None,
        use_all2all: bool = False,
    ):
        super().__init__(
            cpu_group, device, unique_name=unique_name, use_all2all=use_all2all
        )
        self.pynccl_comm = PyNcclCommunicator(
            cpu_group,
            device,
            use_peer_group=True,
            committed_group=committed_group,
            plait_axis=plait_axis,
        )
        if self.pynccl_comm.disabled:
            raise RuntimeError(f"Plait communicator {unique_name} is disabled")
        if self.use_all2all:
            from .all2all import AgRsAll2AllManager

            self.all2all_manager = AgRsAll2AllManager(cpu_group)
        if (
            committed_group is not None
            and committed_group.compute_calibration is not None
        ):
            self._publish_compute_calibration(committed_group)

    def _publish_compute_calibration(self, group: CommittedGroup) -> None:
        calibration = group.compute_calibration
        assert calibration is not None
        comm = self.pynccl_comm.comm
        address = get_ip()
        try:
            previous = comm.compute_rate_revision(address, group.seeds, calibration.id)
            speed = calibration.measure(self.device)
            revision = comm.publish_compute_rate(
                address, group.seeds, calibration.id, previous, speed
            )
        except (AttributeError, OSError, RuntimeError, ValueError) as exc:
            logger.warning(
                "Skipping Plait compute calibration %s: %s", calibration.id, exc
            )
            return
        logger.info(
            "Plait compute calibration %s at revision %d: %d operations/s",
            calibration.id,
            revision,
            speed,
        )

    def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
        return self.pynccl_comm.all_reduce(input_.contiguous())

    def try_all_reduce(self, input_: torch.Tensor) -> Callable[[], torch.Tensor] | None:
        reduce = self.pynccl_comm.try_all_reduce(input_.contiguous())
        if reduce is None:
            return None
        shape, dtype = input_.shape, input_.dtype

        def wait() -> torch.Tensor:
            output = torch.empty(shape, dtype=dtype, device=self.device)
            reduce(output)
            return output

        return wait

    def all_gather_into_tensor(
        self, output: torch.Tensor, input_: torch.Tensor
    ) -> None:
        self.pynccl_comm.all_gather(output, input_.contiguous())

    def all_to_all_single(self, output: torch.Tensor, input_: torch.Tensor) -> None:
        self.pynccl_comm.all_to_all(output, input_)

    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        shards = input_.new_empty((self.world_size, *input_.shape))
        self.all_gather_into_tensor(shards, input_)
        dim %= input_.dim()
        return shards.movedim(0, dim).flatten(dim, dim + 1)

    def all_gatherv(
        self,
        input_: torch.Tensor | list[torch.Tensor],
        dim: int = 0,
        sizes: list[int] | None = None,
    ) -> torch.Tensor | list[torch.Tensor]:
        if dim != 0:
            raise NotImplementedError("only dim 0 all-gatherv is supported")
        if sizes is not None and (
            len(sizes) != self.world_size or any(size < 0 for size in sizes)
        ):
            raise ValueError("Plait all-gatherv needs one nonnegative size per member")

        def gather(tensor: torch.Tensor) -> torch.Tensor:
            if sizes is not None and tensor.shape[0] != sizes[self.rank_in_group]:
                raise ValueError("Plait all-gatherv input differs from its slot size")
            uniform = sizes is None or all(size == sizes[0] for size in sizes)
            if uniform and tensor.numel():
                return self.all_gather(tensor, dim=0)
            total = tensor.shape[0] * self.world_size if sizes is None else sum(sizes)
            output = tensor.new_empty((total, *tensor.shape[1:]))
            if output.numel():
                assert sizes is not None
                self.pynccl_comm.all_gatherv(output, tensor.contiguous(), sizes)
            return output

        if isinstance(input_, torch.Tensor):
            return gather(input_)
        return [gather(tensor) for tensor in input_]

    @property
    def supports_all_gather_requests(self) -> bool:
        return self.pynccl_comm.supports_all_gather_requests

    def try_all_gather(
        self, input_: torch.Tensor, dim: int = -1
    ) -> Callable[[], torch.Tensor] | None:
        gather = self.pynccl_comm.try_all_gather(input_.contiguous())
        if gather is None:
            return None
        dim %= input_.dim()
        shape = (self.world_size, *input_.shape)
        dtype = input_.dtype

        def wait() -> torch.Tensor:
            shards = torch.empty(shape, dtype=dtype, device=self.device)
            gather(shards)
            return shards.movedim(0, dim).flatten(dim, dim + 1)

        return wait

    def gather(
        self, input_: torch.Tensor, dst: int = 0, dim: int = -1
    ) -> torch.Tensor | None:
        result = self.all_gather(input_, dim)
        return result if self.rank_in_group == dst else None

    def reduce_scatter(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        packed = input_.movedim(dim, 0).contiguous()
        if packed.shape[0] % self.world_size:
            raise ValueError("Plait reduce-scatter requires equal-sized shards")
        chunk = packed.shape[0] // self.world_size
        output = input_.new_empty((chunk, *packed.shape[1:]))
        if output.numel():
            self.pynccl_comm.reduce_scatter(output, packed)
        return output.movedim(0, dim).contiguous()

    def reduce_scatterv(
        self, input_: torch.Tensor, dim: int = -1, sizes: list[int] | None = None
    ) -> torch.Tensor:
        if sizes is None:
            return self.reduce_scatter(input_, dim)
        if (
            len(sizes) != self.world_size
            or any(size < 0 for size in sizes)
            or sum(sizes) != input_.shape[dim]
        ):
            raise ValueError("Plait reduce-scatterv sizes must match the input")
        packed = input_.movedim(dim, 0).contiguous()
        output = packed.new_empty((sizes[self.rank_in_group], *packed.shape[1:]))
        if packed.numel():
            if all(size == sizes[0] for size in sizes):
                self.pynccl_comm.reduce_scatter(output, packed)
            else:
                self.pynccl_comm.reduce_scatterv(output, packed, sizes)
        return output.movedim(0, dim).contiguous()

    def broadcast(self, tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
        packed = tensor.contiguous()
        self.pynccl_comm.broadcast(packed, src)
        if packed is not tensor:
            tensor.copy_(packed)
        return tensor

    def send(self, tensor: torch.Tensor, dst: int | None = None) -> None:
        if dst is None:
            dst = (self.rank_in_group + 1) % self.world_size
        self.pynccl_comm.send(tensor.contiguous(), dst)

    @property
    def failed(self) -> bool:
        return getattr(self.pynccl_comm.comm, "peer_failed", False) is True

    def report_execution_failure(self) -> None:
        comm = self.pynccl_comm.comm
        report = getattr(comm, "report_execution_failure", None)
        if report is None:
            self.pynccl_comm.nccl.ncclCommAbort(comm)
        else:
            report()

    def recv(
        self, size: torch.Size, dtype: torch.dtype, src: int | None = None
    ) -> torch.Tensor:
        if src is None:
            src = (self.rank_in_group - 1) % self.world_size
        result = torch.empty(size, dtype=dtype, device=self.device)
        self.recv_into(result, src)
        return result

    def recv_into(self, tensor: torch.Tensor, src: int) -> None:
        self.pynccl_comm.recv(tensor, src)

    @property
    def peer_metadata_limit(self) -> int:
        return getattr(self.pynccl_comm.comm, "peer_metadata_limit", 0)

    def send_peer_metadata(self, payload: bytes, dst: int) -> None:
        self.pynccl_comm.comm.send_peer_metadata(dst, payload)

    def recv_peer_metadata(self, src: int) -> bytes:
        return self.pynccl_comm.comm.recv_peer_metadata(src)

    def destroy(self) -> None:
        if self.all2all_manager is not None:
            self.all2all_manager.destroy()
        self.pynccl_comm.destroy()
