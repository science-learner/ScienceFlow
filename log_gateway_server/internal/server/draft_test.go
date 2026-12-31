package server

import (
	"archive/zip"
	"bytes"
	"encoding/json"
	"io"
	"mime/multipart"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"log_gateway_server/internal/agent"
)

// draftMultipart builds a multipart body with one file part per entry.
func draftMultipart(t *testing.T, files map[string]string) (*bytes.Buffer, string) {
	t.Helper()
	var buf bytes.Buffer
	mw := multipart.NewWriter(&buf)
	for name, content := range files {
		part, err := mw.CreateFormFile("files", name)
		if err != nil {
			t.Fatalf("CreateFormFile: %v", err)
		}
		if _, err := part.Write([]byte(content)); err != nil {
			t.Fatalf("write part: %v", err)
		}
	}
	if err := mw.Close(); err != nil {
		t.Fatalf("close multipart: %v", err)
	}
	return &buf, mw.FormDataContentType()
}

// draftUpload posts files to a draft staging area and returns the HTTP status
// and decoded body.
func draftUpload(t *testing.T, baseURL, token, draftID string, files map[string]string) (int, map[string]any) {
	t.Helper()
	body, contentType := draftMultipart(t, files)
	req, err := http.NewRequest(http.MethodPost, baseURL+"/api/workspace/file/upload?draft_id="+draftID, body)
	if err != nil {
		t.Fatalf("new upload request: %v", err)
	}
	req.Header.Set("Content-Type", contentType)
	if token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("upload request: %v", err)
	}
	defer resp.Body.Close()
	var out map[string]any
	raw, _ := io.ReadAll(resp.Body)
	if len(raw) > 0 {
		_ = json.Unmarshal(raw, &out)
	}
	return resp.StatusCode, out
}

// draftZip builds a zip archive with the given entries and posts it to the
// directory upload endpoint for a draft staging area.
func draftZip(t *testing.T, baseURL, token, draftID string, files map[string]string) int {
	t.Helper()
	var zbuf bytes.Buffer
	zw := zip.NewWriter(&zbuf)
	for name, content := range files {
		fw, err := zw.Create(name)
		if err != nil {
			t.Fatalf("zip create: %v", err)
		}
		if _, err := fw.Write([]byte(content)); err != nil {
			t.Fatalf("zip write: %v", err)
		}
	}
	if err := zw.Close(); err != nil {
		t.Fatalf("zip close: %v", err)
	}
	req, err := http.NewRequest(http.MethodPost, baseURL+"/api/workspace/directory/upload?draft_id="+draftID, &zbuf)
	if err != nil {
		t.Fatalf("new zip request: %v", err)
	}
	req.Header.Set("Content-Type", "application/zip")
	if token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("zip upload request: %v", err)
	}
	defer resp.Body.Close()
	return resp.StatusCode
}

func treePaths(body map[string]any) []string {
	tree, _ := body["tree"].([]any)
	paths := make([]string, 0, len(tree))
	for _, item := range tree {
		if m, ok := item.(map[string]any); ok {
			if p, ok := m["path"].(string); ok {
				paths = append(paths, p)
			}
		}
	}
	return paths
}

func containsPath(paths []string, want string) bool {
	for _, p := range paths {
		if p == want {
			return true
		}
	}
	return false
}

func TestDraftUploadMoveOnCreateSession(t *testing.T) {
	root := t.TempDir()
	env, _ := newRestoreTestEnv(t, root)

	code, login := loginJSON(t, env.ts, "alice", "a")
	if code != http.StatusOK {
		t.Fatalf("login = %d", code)
	}
	tok := login["token"].(string)

	const draftID = "draft-abc123"
	// Plain file upload with a nested relative path.
	if code, body := draftUpload(t, env.ts.URL, tok, draftID, map[string]string{"data/input.csv": "a,b\n1,2\n"}); code != http.StatusOK {
		t.Fatalf("draft upload = %d %v", code, body)
	}
	// Zip (folder) upload into the same draft.
	if code := draftZip(t, env.ts.URL, tok, draftID, map[string]string{"dataset/notes.txt": "hello"}); code != http.StatusOK {
		t.Fatalf("draft zip upload = %d", code)
	}

	stagingDir := filepath.Join(root, "alice", ".staging", draftID)
	if _, err := os.Stat(filepath.Join(stagingDir, "data", "input.csv")); err != nil {
		t.Fatalf("staged file missing: %v", err)
	}

	// Draft file tree lists the staged entries.
	resp, body := doJSON(t, http.MethodGet, env.ts.URL+"/api/workspace/draft/files?draft_id="+draftID, tok, nil)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("draft files = %d %v", resp.StatusCode, body)
	}
	paths := treePaths(body)
	if !containsPath(paths, "data/input.csv") || !containsPath(paths, "dataset/notes.txt") {
		t.Fatalf("draft tree = %v, want staged files", paths)
	}

	// Draft file content preview works before a session exists.
	_, content := doJSON(t, http.MethodGet, env.ts.URL+"/api/workspace/file/content?draft_id="+draftID+"&path=data/input.csv", tok, nil)
	if content["content"] != "a,b\n1,2\n" {
		t.Fatalf("draft content = %v", content["content"])
	}

	// Creating the session with draft_id moves the staged files into the
	// session workspace and removes the staging area.
	resp, created := doJSON(t, http.MethodPost, env.ts.URL+"/sessions", tok, map[string]any{
		"sources":  []string{"agent-logs"},
		"draft_id": draftID,
	})
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("create session = %d %v", resp.StatusCode, created)
	}
	sessionID := created["session_id"].(string)
	sessDir := filepath.Join(root, "alice", sessionID)

	raw, err := os.ReadFile(filepath.Join(sessDir, "data", "input.csv"))
	if err != nil || string(raw) != "a,b\n1,2\n" {
		t.Fatalf("moved file = %q, %v", raw, err)
	}
	raw, err = os.ReadFile(filepath.Join(sessDir, "dataset", "notes.txt"))
	if err != nil || string(raw) != "hello" {
		t.Fatalf("moved zip file = %q, %v", raw, err)
	}
	if _, err := os.Stat(stagingDir); !os.IsNotExist(err) {
		t.Fatalf("staging dir still exists after session creation: %v", err)
	}

	// The session file tree now serves the moved files.
	resp, files := doJSON(t, http.MethodGet, env.ts.URL+"/sessions/"+sessionID+"/files", tok, nil)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("session files = %d %v", resp.StatusCode, files)
	}
	if got := treePaths(files); !containsPath(got, "data/input.csv") || !containsPath(got, "dataset/notes.txt") {
		t.Fatalf("session tree = %v, want moved files", got)
	}

	// The draft staging area is gone: listing yields an empty tree.
	resp, body = doJSON(t, http.MethodGet, env.ts.URL+"/api/workspace/draft/files?draft_id="+draftID, tok, nil)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("draft files after create = %d %v", resp.StatusCode, body)
	}
	if got := treePaths(body); len(got) != 0 {
		t.Fatalf("draft tree after create = %v, want empty", got)
	}
}

func TestCreateSessionWithoutDraftStillWorks(t *testing.T) {
	root := t.TempDir()
	env, _ := newRestoreTestEnv(t, root)
	_, login := loginJSON(t, env.ts, "alice", "a")
	tok := login["token"].(string)

	resp, body := doJSON(t, http.MethodPost, env.ts.URL+"/sessions", tok, map[string]any{"sources": []string{"agent-logs"}})
	if resp.StatusCode != http.StatusOK || body["session_id"] == "" {
		t.Fatalf("create session = %d %v", resp.StatusCode, body)
	}
}

func TestDraftDeleteAndIsolation(t *testing.T) {
	root := t.TempDir()
	env, _ := newRestoreTestEnv(t, root)
	_, aliceLogin := loginJSON(t, env.ts, "alice", "a")
	aliceTok := aliceLogin["token"].(string)
	_, bossLogin := loginJSON(t, env.ts, "boss", "b")
	bossTok := bossLogin["token"].(string)

	const draftID = "draft-xyz"
	if code, _ := draftUpload(t, env.ts.URL, aliceTok, draftID, map[string]string{"a.txt": "alice"}); code != http.StatusOK {
		t.Fatalf("alice upload = %d", code)
	}
	if code, _ := draftUpload(t, env.ts.URL, bossTok, draftID, map[string]string{"b.txt": "boss"}); code != http.StatusOK {
		t.Fatalf("boss upload = %d", code)
	}

	// Deleting alice's draft removes only her staging area.
	resp, _ := doJSON(t, http.MethodDelete, env.ts.URL+"/api/workspace/draft?draft_id="+draftID, aliceTok, nil)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("delete draft = %d", resp.StatusCode)
	}
	if _, err := os.Stat(filepath.Join(root, "alice", ".staging", draftID)); !os.IsNotExist(err) {
		t.Fatalf("alice staging still exists: %v", err)
	}
	if _, err := os.Stat(filepath.Join(root, "boss", ".staging", draftID, "b.txt")); err != nil {
		t.Fatalf("boss staging should survive: %v", err)
	}
	// Deleting again is idempotent.
	resp, _ = doJSON(t, http.MethodDelete, env.ts.URL+"/api/workspace/draft?draft_id="+draftID, aliceTok, nil)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("second delete = %d", resp.StatusCode)
	}
	// Boss's draft is still listed.
	resp, body := doJSON(t, http.MethodGet, env.ts.URL+"/api/workspace/draft/files?draft_id="+draftID, bossTok, nil)
	if resp.StatusCode != http.StatusOK || !containsPath(treePaths(body), "b.txt") {
		t.Fatalf("boss draft files = %d %v", resp.StatusCode, body)
	}
}

func TestDraftValidationAndAuth(t *testing.T) {
	root := t.TempDir()
	env, _ := newRestoreTestEnv(t, root)
	_, login := loginJSON(t, env.ts, "alice", "a")
	tok := login["token"].(string)

	// Malformed draft ids are rejected (no path traversal into the workspace).
	for _, bad := range []string{"..", "../x", "a/b", strings.Repeat("x", 65)} {
		if code, _ := draftUpload(t, env.ts.URL, tok, bad, map[string]string{"f.txt": "x"}); code != http.StatusBadRequest {
			t.Errorf("upload draft_id=%q = %d, want 400", bad, code)
		}
		resp, _ := doJSON(t, http.MethodGet, env.ts.URL+"/api/workspace/draft/files?draft_id="+bad, tok, nil)
		if resp.StatusCode != http.StatusBadRequest {
			t.Errorf("list draft_id=%q = %d, want 400", bad, resp.StatusCode)
		}
		resp, _ = doJSON(t, http.MethodDelete, env.ts.URL+"/api/workspace/draft?draft_id="+bad, tok, nil)
		if resp.StatusCode != http.StatusBadRequest {
			t.Errorf("delete draft_id=%q = %d, want 400", bad, resp.StatusCode)
		}
	}
	// Missing draft_id.
	resp, _ := doJSON(t, http.MethodGet, env.ts.URL+"/api/workspace/draft/files", tok, nil)
	if resp.StatusCode != http.StatusBadRequest {
		t.Errorf("list without draft_id = %d, want 400", resp.StatusCode)
	}
	// Missing token.
	resp, _ = doJSON(t, http.MethodGet, env.ts.URL+"/api/workspace/draft/files?draft_id=draft-1", "", nil)
	if resp.StatusCode != http.StatusUnauthorized {
		t.Errorf("list anonymous = %d, want 401", resp.StatusCode)
	}
	// A malformed draft_id on session creation surfaces as a 400 and must not
	// leave a session behind.
	resp, _ = doJSON(t, http.MethodPost, env.ts.URL+"/sessions", tok, map[string]any{
		"sources":  []string{"agent-logs"},
		"draft_id": "../escape",
	})
	if resp.StatusCode != http.StatusBadRequest {
		t.Errorf("create with bad draft_id = %d, want 400", resp.StatusCode)
	}
	resp, list := doJSON(t, http.MethodGet, env.ts.URL+"/sessions", tok, nil)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("list sessions = %d", resp.StatusCode)
	}
	if sessions, _ := list["sessions"].([]any); len(sessions) != 0 {
		t.Errorf("sessions after failed draft create = %v, want none", sessions)
	}
}

func TestCreateSessionDraftIdMissingIsNoop(t *testing.T) {
	root := t.TempDir()
	env, _ := newRestoreTestEnv(t, root)
	_, login := loginJSON(t, env.ts, "alice", "a")
	tok := login["token"].(string)

	// draft_id that never had uploads: session creation succeeds normally.
	resp, body := doJSON(t, http.MethodPost, env.ts.URL+"/sessions", tok, map[string]any{
		"sources":  []string{"agent-logs"},
		"draft_id": "draft-never-uploaded",
	})
	if resp.StatusCode != http.StatusOK || body["session_id"] == "" {
		t.Fatalf("create session with empty draft = %d %v", resp.StatusCode, body)
	}
}

func TestDraftUploadRejectsMissingAuth(t *testing.T) {
	root := t.TempDir()
	env, _ := newRestoreTestEnv(t, root)
	if code, _ := draftUpload(t, env.ts.URL, "", "draft-1", map[string]string{"f.txt": "x"}); code != http.StatusUnauthorized {
		t.Fatalf("anonymous upload = %d, want 401", code)
	}
}

func TestDiscoverSessionsSkipsStagingDir(t *testing.T) {
	root := t.TempDir()
	// A staging area with a decoy artifact directly inside must not be
	// mistaken for a session named ".staging".
	staging := filepath.Join(root, "alice", ".staging")
	if err := os.MkdirAll(staging, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(staging, agent.FirstUserQueryFile), []byte("decoy"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(staging, "draft-1"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(staging, "draft-1", "data.csv"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}

	found, err := agent.DiscoverSessions(root)
	if err != nil {
		t.Fatalf("DiscoverSessions: %v", err)
	}
	if len(found) != 0 {
		t.Fatalf("DiscoverSessions = %v, want none (staging is not a session)", found)
	}
}

func TestPruneStaleDrafts(t *testing.T) {
	root := t.TempDir()
	env, _ := newRestoreTestEnv(t, root)

	oldDraft := filepath.Join(root, "alice", ".staging", "draft-old")
	freshDraft := filepath.Join(root, "alice", ".staging", "draft-fresh")
	for _, d := range []string{oldDraft, freshDraft} {
		if err := os.MkdirAll(filepath.Join(d, "data"), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(d, "data", "f.txt"), []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	oldTime := time.Now().Add(-staleDraftMaxAge - time.Hour)
	if err := os.Chtimes(filepath.Join(oldDraft, "data", "f.txt"), oldTime, oldTime); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(filepath.Join(oldDraft, "data"), oldTime, oldTime); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(oldDraft, oldTime, oldTime); err != nil {
		t.Fatal(err)
	}

	env.srv.pruneStaleDrafts()

	if _, err := os.Stat(oldDraft); !os.IsNotExist(err) {
		t.Fatalf("stale draft not pruned: %v", err)
	}
	if _, err := os.Stat(filepath.Join(freshDraft, "data", "f.txt")); err != nil {
		t.Fatalf("fresh draft pruned: %v", err)
	}
}
