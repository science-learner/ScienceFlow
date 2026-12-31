package server

import (
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"time"

	"log_gateway_server/internal/filewatch"
)

// Draft staging areas hold workspace uploads made before a session exists
// (a fresh "new session" in the UI). They live next to the session
// directories at <workspace_root>/<user>/.staging/<draft_id>. When the user
// formally creates the session the staged files move into the new session's
// workspace (<workspace_root>/<user>/<session_id>); when the draft is
// abandoned (new session started / switched away) the staging area is
// deleted.
const draftWorkspaceRoot = ".staging"

// draftIDPattern guards draft ids: they become directory names under the
// user's staging root, so only a conservative charset is accepted.
var draftIDPattern = regexp.MustCompile(`^[A-Za-z0-9_-]{1,64}$`)

// errInvalidDraftID marks malformed draft ids (client error, not a 500).
var errInvalidDraftID = errors.New("invalid draft_id")

// staleDraftMaxAge is how long an abandoned staging area survives before the
// gateway prunes it on startup. Draft ids live only in client memory, so a
// page reload or browser crash can leave one behind.
const staleDraftMaxAge = 7 * 24 * time.Hour

// draftDir resolves the staging directory of a (user, draft_id) pair.
func (s *Server) draftDir(user, draftID string) (string, error) {
	if user == "" {
		return "", errors.New("user is required")
	}
	if !draftIDPattern.MatchString(draftID) {
		return "", fmt.Errorf("%w: must match [A-Za-z0-9_-]{1,64}", errInvalidDraftID)
	}
	if s.agent == nil {
		return "", errors.New("workspace root not configured")
	}
	root, err := s.agent.RootPath()
	if err != nil {
		return "", err
	}
	return filepath.Join(root, user, draftWorkspaceRoot, draftID), nil
}

// draftErrorStatus maps draftDir failures to HTTP status codes: malformed
// ids are client errors, everything else means the workspace root is
// unavailable.
func draftErrorStatus(err error) int {
	if errors.Is(err, errInvalidDraftID) {
		return http.StatusBadRequest
	}
	return http.StatusServiceUnavailable
}

// draftDirForRequest authenticates the caller and resolves the staging
// directory addressed by the draft_id query parameter.
func (s *Server) draftDirForRequest(w http.ResponseWriter, r *http.Request) (string, bool) {
	user, ok := s.userFromRequest(w, r)
	if !ok {
		return "", false
	}
	draftID := r.URL.Query().Get("draft_id")
	if draftID == "" {
		http.Error(w, "draft_id query parameter is required", http.StatusBadRequest)
		return "", false
	}
	dir, err := s.draftDir(user, draftID)
	if err != nil {
		http.Error(w, err.Error(), draftErrorStatus(err))
		return "", false
	}
	return dir, true
}

// handleDraftListFiles returns the file tree of a draft staging area. An
// un-uploaded draft has no directory yet and yields an empty tree.
func (s *Server) handleDraftListFiles(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Access-Control-Allow-Origin", "*")
	dir, ok := s.draftDirForRequest(w, r)
	if !ok {
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"root": dir,
		"tree": filewatch.Snapshot(dir),
	})
}

// handleDeleteDraft removes a draft staging area. Idempotent: deleting an
// unknown draft still returns 200.
func (s *Server) handleDeleteDraft(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Access-Control-Allow-Origin", "*")
	dir, ok := s.draftDirForRequest(w, r)
	if !ok {
		return
	}
	if err := os.RemoveAll(dir); err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"deleted": true})
}

// moveDraftToSession moves a draft staging area into the new session's
// workspace directory <root>/<user>/<session_id>, so staged files end up at
// the workspace root exactly where direct uploads to an existing session
// land. The staging directory is removed afterwards; a missing staging dir
// (nothing uploaded) is a no-op.
func (s *Server) moveDraftToSession(user, draftID, sessionID string) error {
	draftDir, err := s.draftDir(user, draftID)
	if err != nil {
		return err
	}
	fi, err := os.Stat(draftDir)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	if !fi.IsDir() {
		return fmt.Errorf("draft staging path %q is not a directory", draftDir)
	}
	root, err := s.agent.RootPath()
	if err != nil {
		return err
	}
	dest := filepath.Join(root, user, sessionID)
	if err := os.MkdirAll(dest, 0o755); err != nil {
		return err
	}
	if err := moveTreeContents(draftDir, dest); err != nil {
		return err
	}
	return os.RemoveAll(draftDir)
}

// moveTreeContents moves every file under src into dst, preserving relative
// paths and recreating subdirectories. Files are renamed (same filesystem);
// a rename that fails (e.g. another device) falls back to copy+remove.
// Existing destination files with the same relative path are overwritten.
func moveTreeContents(src, dst string) error {
	var dirs, files []string
	err := filepath.Walk(src, func(p string, info os.FileInfo, err error) error {
		if err != nil {
			return err
		}
		rel, err := filepath.Rel(src, p)
		if err != nil {
			return err
		}
		switch {
		case rel == ".":
			return nil
		case info.IsDir():
			dirs = append(dirs, rel)
		case info.Mode()&os.ModeSymlink != 0:
			// Uploads never create symlinks; never move them.
		default:
			files = append(files, rel)
		}
		return nil
	})
	if err != nil {
		return err
	}
	for _, rel := range dirs {
		if err := os.MkdirAll(filepath.Join(dst, rel), 0o755); err != nil {
			return err
		}
	}
	for _, rel := range files {
		from := filepath.Join(src, rel)
		to := filepath.Join(dst, rel)
		if err := os.MkdirAll(filepath.Dir(to), 0o755); err != nil {
			return err
		}
		_ = os.Remove(to)
		if err := os.Rename(from, to); err == nil {
			continue
		}
		if err := copyFileContents(from, to); err != nil {
			return err
		}
		_ = os.Remove(from)
	}
	return nil
}

func copyFileContents(from, to string) error {
	in, err := os.Open(from)
	if err != nil {
		return err
	}
	defer in.Close()
	out, err := os.OpenFile(to, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, in); err != nil {
		_ = out.Close()
		return err
	}
	return out.Close()
}

// pruneStaleDrafts removes staging areas whose newest entry is older than
// staleDraftMaxAge. Called once at startup (see RestoreSessions).
func (s *Server) pruneStaleDrafts() {
	if s.agent == nil {
		return
	}
	root, err := s.agent.RootPath()
	if err != nil {
		return
	}
	users, err := os.ReadDir(root)
	if err != nil {
		return
	}
	cutoff := time.Now().Add(-staleDraftMaxAge)
	for _, u := range users {
		if !u.IsDir() || u.Name() == "task_logs" {
			continue
		}
		staging := filepath.Join(root, u.Name(), draftWorkspaceRoot)
		drafts, err := os.ReadDir(staging)
		if err != nil {
			continue
		}
		for _, d := range drafts {
			if !d.IsDir() {
				continue
			}
			dir := filepath.Join(staging, d.Name())
			if treeNewestModTime(dir).After(cutoff) {
				continue
			}
			_ = os.RemoveAll(dir)
		}
	}
}

// treeNewestModTime returns the newest modification time among dir and its
// contents (dir itself for an empty directory).
func treeNewestModTime(dir string) time.Time {
	var newest time.Time
	if fi, err := os.Stat(dir); err == nil {
		newest = fi.ModTime()
	}
	_ = filepath.Walk(dir, func(_ string, info os.FileInfo, err error) error {
		if err != nil {
			return nil
		}
		if info.ModTime().After(newest) {
			newest = info.ModTime()
		}
		return nil
	})
	return newest
}
