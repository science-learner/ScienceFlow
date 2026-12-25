//go:build !windows

package main

// GetSystemStats returns zeroed values on non-Windows platforms.
func (a *App) GetSystemStats() (SystemStats, error) {
	return SystemStats{}, nil
}
