//go:build server

package main

import (
	"fmt"
	"os"
)

func serverBanner() string {
	host := os.Getenv("WAILS_SERVER_HOST")
	if host == "" {
		host = "localhost"
	}
	port := os.Getenv("WAILS_SERVER_PORT")
	if port == "" {
		port = "8080"
	}
	return fmt.Sprintf("ScienceFlow server listening on http://%s:%s", host, port)
}
