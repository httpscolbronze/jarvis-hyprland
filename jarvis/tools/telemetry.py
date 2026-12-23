"""System telemetry reader (CPU, per-core, RAM, GPU, disks, network, temps, battery, uptime)."""

from __future__ import annotations

import json
import time
from typing import Any

import psutil

from jarvis.events import RiskTier
from jarvis.tools.exec_util import run_exec
from jarvis.tools.registry import ToolSpec


_SKIP_FSTYPES = {"squashfs", "tmpfs", "devtmpfs", "overlay", "proc", "sysfs", "cgroup2", "efivarfs", "ramfs"}


class TelemetryCollector:
    def __init__(self, *, mock: bool = False) -> None:
        self.mock = mock
        self._last_net: tuple[float, int, int] | None = None
        self._cpu_primed = False

    async def _read_gpu(self) -> dict[str, Any] | None:
        try:
            out = await run_exec(
                [
                    "nvidia-smi",
                    "--query-gpu=name,utilization.gpu,temperature.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                timeout=2.0,
            )
            if out.ok and out.stdout:
                parts = [p.strip() for p in out.stdout.splitlines()[0].split(",")]
                if len(parts) >= 5:
                    return {
                        "vendor": "nvidia",
                        "name": parts[0],
                        "utilization_percent": float(parts[1]),
                        "temp_c": float(parts[2]),
                        "memory_used_mb": float(parts[3]),
                        "memory_total_mb": float(parts[4]),
                    }
        except FileNotFoundError:
            pass

        try:
            out = await run_exec(["rocm-smi", "--showuse", "--showtemp", "--json"], timeout=2.0)
            if out.ok and out.stdout:
                data = json.loads(out.stdout)
                return {"vendor": "amd", "raw": data}
        except (FileNotFoundError, json.JSONDecodeError):
            pass

        return None

    @staticmethod
    def _read_disks() -> list[dict[str, Any]]:
        disks: list[dict[str, Any]] = []
        seen_devices: set[str] = set()
        try:
            partitions = psutil.disk_partitions(all=False)
        except Exception:  # noqa: BLE001
            return disks

        for part in partitions:
            if part.fstype.lower() in _SKIP_FSTYPES:
                continue
            if part.device.startswith("/dev/loop"):
                continue
            if part.device in seen_devices:
                continue
            seen_devices.add(part.device)
            try:
                usage = psutil.disk_usage(part.mountpoint)
            except OSError:
                continue
            if usage.total < 1_000_000_000:  # Skip tiny <1 GB boot/EFI slices unless root
                if part.mountpoint != "/":
                    continue
            label = "/" if part.mountpoint == "/" else part.mountpoint.rstrip("/").split("/")[-1][:10]
            disks.append(
                {
                    "mount": part.mountpoint,
                    "label": label,
                    "free_gb": round(usage.free / (1024**3), 1),
                    "total_gb": round(usage.total / (1024**3), 1),
                    "used_percent": round(float(usage.percent), 1),
                }
            )
            if len(disks) >= 6:
                break
        return disks

    def _read_network_rates(self) -> dict[str, float] | None:
        try:
            counters = psutil.net_io_counters()
        except Exception:  # noqa: BLE001
            return None
        if counters is None:
            return None
        now = time.monotonic()
        if self._last_net is None:
            self._last_net = (now, counters.bytes_recv, counters.bytes_sent)
            return None
        prev_t, prev_rx, prev_tx = self._last_net
        dt = max(0.05, now - prev_t)
        self._last_net = (now, counters.bytes_recv, counters.bytes_sent)
        down_kbps = max(0.0, (counters.bytes_recv - prev_rx) / 1024.0 / dt)
        up_kbps = max(0.0, (counters.bytes_sent - prev_tx) / 1024.0 / dt)
        return {
            "down_kbps": round(down_kbps, 1),
            "up_kbps": round(up_kbps, 1),
        }

    async def get_telemetry(self) -> dict[str, Any]:
        if self.mock:
            return {
                "cpu_percent": 18.4,
                "cpu_cores": 8,
                "cpu_per_core": [14.0, 22.5, 19.0, 12.0, 26.0, 17.5, 15.0, 21.0],
                "ram_used_gb": 6.8,
                "ram_total_gb": 32.0,
                "ram_percent": 21.3,
                "temperatures_c": {"cpu": 52.0, "nvme": 39.0},
                "gpu": {
                    "vendor": "nvidia",
                    "name": "Mock GPU",
                    "utilization_percent": 11.0,
                    "temp_c": 48.0,
                    "memory_used_mb": 1420.0,
                    "memory_total_mb": 8192.0,
                },
                "disks": [
                    {"mount": "/", "label": "/", "free_gb": 48.2, "total_gb": 120.0, "used_percent": 59.8},
                    {"mount": "/home", "label": "home", "free_gb": 162.4, "total_gb": 380.0, "used_percent": 57.3},
                ],
                "network": {"down_kbps": 124.0, "up_kbps": 42.5},
                "battery": {"percent": 82.0, "plugged_in": True},
                "uptime_minutes": 147,
                "mock": True,
            }

        interval = 0.0 if self._cpu_primed else 0.05
        per_core_raw = psutil.cpu_percent(interval=interval, percpu=True)
        self._cpu_primed = True
        per_core = [round(float(v), 1) for v in per_core_raw]
        cpu_avg = round(sum(per_core) / len(per_core), 1) if per_core else round(float(psutil.cpu_percent(interval=0.0)), 1)

        mem = psutil.virtual_memory()
        temps: dict[str, float] = {}
        try:
            sensor_map = psutil.sensors_temperatures() or {}
            for chip, entries in sensor_map.items():
                if entries:
                    label = entries[0].label or chip
                    temps[f"{chip}:{label}"] = round(float(entries[0].current), 1)
        except Exception:  # noqa: BLE001
            pass

        battery_info: dict[str, Any] | None = None
        try:
            bat = psutil.sensors_battery()
            if bat is not None:
                battery_info = {
                    "percent": round(float(bat.percent), 1),
                    "plugged_in": bool(bat.power_plugged),
                }
        except Exception:  # noqa: BLE001
            pass

        uptime_min = int((time.time() - psutil.boot_time()) // 60)
        gpu = await self._read_gpu()
        disks = self._read_disks()
        network = self._read_network_rates()

        return {
            "cpu_percent": cpu_avg,
            "cpu_cores": len(per_core) or (psutil.cpu_count(logical=True) or 1),
            "cpu_per_core": per_core,
            "ram_used_gb": round(mem.used / (1024**3), 2),
            "ram_total_gb": round(mem.total / (1024**3), 2),
            "ram_percent": round(float(mem.percent), 1),
            "temperatures_c": temps,
            "gpu": gpu,
            "disks": disks,
            "network": network,
            "battery": battery_info,
            "uptime_minutes": uptime_min,
        }

    def tool_specs(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                name="get_telemetry",
                description="Get laptop telemetry: CPU%, per-core load, RAM, GPU, disks, network rates, sensors, battery, uptime.",
                parameters={"type": "object", "properties": {}},
                risk_tier=RiskTier.READ_ONLY,
                handler=lambda _args: self.get_telemetry(),
            ),
        ]
