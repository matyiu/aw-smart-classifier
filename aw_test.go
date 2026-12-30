package main

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func TestAWNewClientDefaults(t *testing.T) {
	c := NewAWClient("")
	if c.BaseURL != "http://localhost:5600" {
		t.Fatalf("got BaseURL %q, want %q", c.BaseURL, "http://localhost:5600")
	}
	if c.HTTP == nil {
		t.Fatal("expected non-nil HTTP client")
	}
	c2 := NewAWClient("http://127.0.0.1:5601/")
	if c2.BaseURL != "http://127.0.0.1:5601" {
		t.Fatalf("got BaseURL %q, want trailing slash trimmed", c2.BaseURL)
	}
}

func TestAWListBuckets(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet || r.URL.Path != "/api/0/buckets/" {
			http.Error(w, "unexpected request", http.StatusNotFound)
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]AwBucket{
			"aw-watcher-window_host": {ID: "aw-watcher-window_host", Type: "currentwindow", Hostname: "host"},
			"aw-watcher-afk_host":    {ID: "aw-watcher-afk_host", Type: "afkstatus", Hostname: "host"},
		})
	}))
	defer srv.Close()

	client := NewAWClient(srv.URL)
	buckets, err := client.ListBuckets(context.Background())
	if err != nil {
		t.Fatalf("ListBuckets failed: %v", err)
	}
	if len(buckets) != 2 {
		t.Fatalf("got %d buckets, want 2", len(buckets))
	}
	if buckets["aw-watcher-window_host"].Type != "currentwindow" {
		t.Fatalf("unexpected bucket type: %+v", buckets["aw-watcher-window_host"])
	}
}

func TestAWFetchEventsLimitParam(t *testing.T) {
	var gotQuery string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotQuery = r.URL.RawQuery
		_ = json.NewEncoder(w).Encode([]AwEvent{
			{ID: 1, Timestamp: time.Unix(100, 0).UTC(), Duration: 12.5, Data: map[string]any{"app": "firefox"}},
		})
	}))
	defer srv.Close()

	client := NewAWClient(srv.URL)
	events, err := client.FetchEvents(context.Background(), "aw-watcher-window_host", 0)
	if err != nil {
		t.Fatalf("FetchEvents failed: %v", err)
	}
	if gotQuery != "limit=-1" {
		t.Fatalf("got query %q, want %q", gotQuery, "limit=-1")
	}
	if len(events) != 1 || events[0].ID != 1 {
		t.Fatalf("unexpected events: %+v", events)
	}

	_, err = client.FetchEvents(context.Background(), "aw-watcher-window_host", 50)
	if err != nil {
		t.Fatalf("FetchEvents with limit failed: %v", err)
	}
	if gotQuery != "limit=50" {
		t.Fatalf("got query %q, want %q", gotQuery, "limit=50")
	}
}

func TestAWFetchAllEventsFilterAndConcurrency(t *testing.T) {
	var active atomic.Int32
	var maxActive atomic.Int32
	var requested atomic.Int32

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		cur := active.Add(1)
		defer active.Add(-1)
		for {
			prev := maxActive.Load()
			if cur <= prev || maxActive.CompareAndSwap(prev, cur) {
				break
			}
		}
		requested.Add(1)
		time.Sleep(25 * time.Millisecond)

		bucketID := strings.TrimPrefix(r.URL.Path, "/api/0/buckets/")
		bucketID = strings.TrimSuffix(bucketID, "/events")
		_ = json.NewEncoder(w).Encode([]AwEvent{
			{ID: 1, Duration: 10, Data: map[string]any{"title": bucketID}},
		})
	}))
	defer srv.Close()

	buckets := map[string]AwBucket{
		"aw-watcher-window_host1":  {ID: "aw-watcher-window_host1", Type: "currentwindow"},
		"aw-watcher-web-chrome_h1": {ID: "aw-watcher-web-chrome_h1", Type: "web.tab.current"},
		"aw-watcher-window_custom": {ID: "aw-watcher-window_custom", Type: "other"},
		"aw-watcher-web_custom":    {ID: "aw-watcher-web_custom", Type: "other"},
		"aw-watcher-afk_host1":     {ID: "aw-watcher-afk_host1", Type: "afkstatus"},
		"aw-stopwatch":             {ID: "aw-stopwatch", Type: "general.stopwatch"},
	}

	client := NewAWClient(srv.URL)
	events, err := client.FetchAllEvents(context.Background(), buckets, 100, 2)
	if err != nil {
		t.Fatalf("FetchAllEvents failed: %v", err)
	}
	if got := requested.Load(); got != 4 {
		t.Fatalf("fetched %d buckets, want 4 (afk and stopwatch must be excluded)", got)
	}
	if len(events) != 4 {
		t.Fatalf("got %d events, want 4", len(events))
	}
	if gotMax := maxActive.Load(); gotMax > 2 {
		t.Fatalf("max concurrent requests was %d, exceeded bound 2", gotMax)
	}
	if gotMax := maxActive.Load(); gotMax < 2 {
		t.Fatalf("max concurrent requests was %d, expected concurrent execution", gotMax)
	}
	for _, ev := range events {
		if strings.Contains(ev.BucketID, "afk") || strings.Contains(ev.BucketID, "stopwatch") {
			t.Fatalf("unexpected bucket included: %s", ev.BucketID)
		}
	}
}

func TestAWGetClasses(t *testing.T) {
	want := []AwClass{
		{
			ID:   1,
			Name: []string{"Work", "Code"},
			Rule: AwRule{Type: "regex", Regex: "vscode", IgnoreCase: true},
		},
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet || r.URL.Path != "/api/0/settings/classes" {
			http.Error(w, "unexpected request", http.StatusNotFound)
			return
		}
		_ = json.NewEncoder(w).Encode(want)
	}))
	defer srv.Close()

	client := NewAWClient(srv.URL)
	got, err := client.GetClasses(context.Background())
	if err != nil {
		t.Fatalf("GetClasses failed: %v", err)
	}
	if len(got) != 1 || got[0].Rule.Regex != "vscode" {
		t.Fatalf("unexpected classes: %+v", got)
	}
}

func TestAWWriteBackup(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "nested", "backups")
	classes := []AwClass{
		{Name: []string{"Media"}, Rule: AwRule{Type: "regex", Regex: "youtube"}},
	}

	path, err := WriteBackup(dir, classes)
	if err != nil {
		t.Fatalf("WriteBackup failed: %v", err)
	}
	base := filepath.Base(path)
	if !strings.HasPrefix(base, "aw-classes-backup-") || !strings.HasSuffix(base, ".json") {
		t.Fatalf("unexpected backup filename: %s", base)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read backup: %v", err)
	}
	var decoded []AwClass
	if err := json.Unmarshal(raw, &decoded); err != nil {
		t.Fatalf("unmarshal backup: %v", err)
	}
	if len(decoded) != 1 || decoded[0].Rule.Regex != "youtube" {
		t.Fatalf("unexpected backup content: %+v", decoded)
	}
}

func TestAWApplyClassesWritesBackupBeforePost(t *testing.T) {
	backupDir := t.TempDir()
	classes := []AwClass{
		{Name: []string{"Work"}, Rule: AwRule{Type: "regex", Regex: "gopls"}},
	}

	var postCalled atomic.Bool
	var backupPresentDuringPost atomic.Bool
	var received []AwClass

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost || r.URL.Path != "/api/0/settings/classes" {
			http.Error(w, "unexpected request", http.StatusNotFound)
			return
		}
		postCalled.Store(true)
		matches, _ := filepath.Glob(filepath.Join(backupDir, "aw-classes-backup-*.json"))
		if len(matches) == 1 {
			backupPresentDuringPost.Store(true)
		}
		if err := json.NewDecoder(r.Body).Decode(&received); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	client := NewAWClient(srv.URL)
	backupPath, err := client.ApplyClasses(context.Background(), backupDir, classes)
	if err != nil {
		t.Fatalf("ApplyClasses failed: %v", err)
	}
	if !postCalled.Load() {
		t.Fatal("expected POST to be called")
	}
	if !backupPresentDuringPost.Load() {
		t.Fatal("expected backup file to exist on disk before POST was sent")
	}
	if _, err := os.Stat(backupPath); err != nil {
		t.Fatalf("backup path missing: %v", err)
	}
	if len(received) != 1 || received[0].Rule.Regex != "gopls" {
		t.Fatalf("unexpected posted classes: %+v", received)
	}
}

func TestAWApplyClassesAbortsIfBackupFails(t *testing.T) {
	blocker := filepath.Join(t.TempDir(), "not-a-dir")
	if err := os.WriteFile(blocker, []byte("x"), 0o600); err != nil {
		t.Fatalf("create blocker file: %v", err)
	}

	var postCalled atomic.Bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		postCalled.Store(true)
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	client := NewAWClient(srv.URL)
	_, err := client.ApplyClasses(context.Background(), blocker, []AwClass{
		{Name: []string{"Work"}, Rule: AwRule{Type: "regex", Regex: "vim"}},
	})
	if err == nil {
		t.Fatal("expected error when backup fails")
	}
	if postCalled.Load() {
		t.Fatal("POST must not be called when backup fails")
	}
}
