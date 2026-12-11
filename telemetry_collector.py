import datetime
import json
import platform
import psutil

try:
    import win32evtlog
    WIN32_AVAILABLE = True
except ImportError:
    WIN32_AVAILABLE = False


class SystemTelemetryCollector:
    def __init__(self, max_events: int = 15):
        self.max_events = max_events

    def get_hardware_metrics(self) -> dict:
        """Anlık CPU, RAM, Disk ve Sistem çalışma süresi bilgilerini toplar."""
        cpu_percent = psutil.cpu_percent(interval=0.5)
        virtual_mem = psutil.virtual_memory()
        disk_usage = psutil.disk_usage('C:\\' if platform.system() == 'Windows' else '/')
        boot_time = datetime.datetime.fromtimestamp(psutil.boot_time())
        uptime = datetime.datetime.now() - boot_time

        return {
            "os": f"{platform.system()} {platform.release()} ({platform.version()})",
            "cpu_usage_percent": cpu_percent,
            "cpu_cores_logical": psutil.cpu_count(logical=True),
            "ram_total_gb": round(virtual_mem.total / (1024 ** 3), 2),
            "ram_used_gb": round(virtual_mem.used / (1024 ** 3), 2),
            "ram_usage_percent": virtual_mem.percent,
            "disk_total_gb": round(disk_usage.total / (1024 ** 3), 2),
            "disk_free_gb": round(disk_usage.free / (1024 ** 3), 2),
            "disk_usage_percent": disk_usage.percent,
            "uptime_hours": round(uptime.total_seconds() / 3600, 2)
        }

    def get_top_processes(self, top_n: int = 8) -> list:
        """En çok RAM ve CPU tüketen aktif işlemleri listeler."""
        processes = []
        for proc in psutil.process_iter(['pid', 'name', 'cpu_percent', 'memory_percent', 'status']):
            try:
                info = proc.info
                if info['name'] and info['name'] != 'System Idle Process':
                    processes.append({
                        "pid": info['pid'],
                        "name": info['name'],
                        "cpu_percent": round(info['cpu_percent'] or 0.0, 1),
                        "memory_percent": round(info['memory_percent'] or 0.0, 2),
                        "status": info['status']
                    })
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue

        # Bellek kullanımına göre azalan sırada sırala
        processes.sort(key=lambda x: x['memory_percent'], reverse=True)
        return processes[:top_n]

    def get_windows_event_logs(self, log_types=("System", "Application")) -> list:
        """Windows Event Log üzerinden son Critical ve Error kayıtlarını çeker."""
        if not WIN32_AVAILABLE or platform.system() != "Windows":
            return [{"warning": "pywin32 kurulu değil veya Windows ortamında çalışılmıyor."}]

        collected_events = []
        flags = win32evtlog.EVENTLOG_BACKWARDS_READ | win32evtlog.EVENTLOG_SEQUENTIAL_READ

        # EventType: 1 = Error, 2 = Warning, 4 = Information
        target_types = {1: "ERROR", 2: "WARNING"}

        for log_type in log_types:
            try:
                hand = win32evtlog.OpenEventLog("localhost", log_type)
                events = win32evtlog.ReadEventLog(hand, flags, 0)
                count = 0

                for event in events:
                    if event.EventType in target_types:
                        event_id = event.EventID & 0xFFFF  # Gerçek Event ID maskelemesi
                        source = str(event.SourceName)
                        time_generated = event.TimeGenerated.Format()
                        strings = event.StringInserts
                        message = " ".join([str(s) for s in strings]) if strings else "Detay mesajı yok."

                        collected_events.append({
                            "log_channel": log_type,
                            "level": target_types[event.EventType],
                            "event_id": event_id,
                            "source": source,
                            "timestamp": time_generated,
                            "message_snippet": message[:300]  # Token tasarrufu için ilk 300 karakter
                        })
                        count += 1
                        if count >= self.max_events:
                            break
                win32evtlog.CloseEventLog(hand)
            except Exception as e:
                collected_events.append({
                    "log_channel": log_type,
                    "error": f"Log okuma hatası (Yönetici izni gerekebilir): {str(e)}"
                })

        return collected_events

    def collect_all(self) -> dict:
        """Tüm sistem telemetrisini tek bir kanıt paketinde birleştirir."""
        return {
            "collection_timestamp": datetime.datetime.now().isoformat(),
            "hardware_metrics": self.get_hardware_metrics(),
            "top_processes": self.get_top_processes(),
            "recent_event_logs": self.get_windows_event_logs()
        }


if __name__ == "__main__":
    collector = SystemTelemetryCollector(max_events=10)
    telemetry_data = collector.collect_all()
    print(json.dumps(telemetry_data, indent=2, ensure_ascii=False))