package main

// SystemStats carries live resource usage of the local machine running the
// desktop app: overall CPU load, memory usage, and storage of the Windows
// system drive (normally C:\).
type SystemStats struct {
	CPUPercent       float64 `json:"cpu_percent"`
	MemoryUsedBytes  uint64  `json:"memory_used_bytes"`
	MemoryTotalBytes uint64  `json:"memory_total_bytes"`
	MemoryPercent    float64 `json:"memory_percent"`
	DiskUsedBytes    uint64  `json:"disk_used_bytes"`
	DiskTotalBytes   uint64  `json:"disk_total_bytes"`
	DiskPercent      float64 `json:"disk_percent"`
	DiskPath         string  `json:"disk_path"`
}
