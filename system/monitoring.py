"""Lightweight host system resource monitoring for ULTRON."""

from __future__ import annotations

import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


class SystemMonitorError(RuntimeError):
    """Raised when host system metrics cannot be read."""


@dataclass(frozen=True)
class SystemStatus:
    """Host OS, CPU, memory, and disk status summary."""

    os_name: str
    python_version: str
    cpu_percent: float
    memory_used_mb: float
    memory_total_mb: float
    memory_percent: float
    disk_free_gb: float
    disk_total_gb: float
    uptime_seconds: int


class SystemMonitor:
    """Read local system health metrics using ``psutil``."""

    def get_status(self, *, disk_path: Optional[str] = None) -> SystemStatus:
        try:
            import psutil
        except ImportError as exc:
            raise SystemMonitorError("psutil is required for system monitoring.") from exc

        try:
            cpu_percent = float(psutil.cpu_percent(interval=0.05))
            vm = psutil.virtual_memory()
            target_disk = disk_path or str(Path.cwd().anchor or Path.cwd())
            disk = psutil.disk_usage(target_disk)
            uptime = max(0, int(time.time() - psutil.boot_time()))
        except Exception as exc:
            raise SystemMonitorError("Unable to collect system status metrics.") from exc

        return SystemStatus(
            os_name=f"{platform.system()} {platform.release()}",
            python_version=platform.python_version(),
            cpu_percent=cpu_percent,
            memory_used_mb=round(vm.used / (1024 * 1024), 1),
            memory_total_mb=round(vm.total / (1024 * 1024), 1),
            memory_percent=float(vm.percent),
            disk_free_gb=round(disk.free / (1024 * 1024 * 1024), 2),
            disk_total_gb=round(disk.total / (1024 * 1024 * 1024), 2),
            uptime_seconds=uptime,
        )
