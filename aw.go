package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	defaultAWBaseURL     = "http://localhost:5600"
	defaultAWConcurrency = 4
	defaultAWTimeout     = 60 * time.Second
)

type AWClient struct {
	BaseURL string
	HTTP    *http.Client
}

func NewAWClient(baseURL string) *AWClient {
	u := strings.TrimRight(strings.TrimSpace(baseURL), "/")
	if u == "" {
		u = defaultAWBaseURL
	}
	return &AWClient{
		BaseURL: u,
		HTTP:    &http.Client{Timeout: defaultAWTimeout},
	}
}

func (c *AWClient) httpClient() *http.Client {
	if c.HTTP != nil {
		return c.HTTP
	}
	return http.DefaultClient
}

func (c *AWClient) baseURL() string {
	u := strings.TrimRight(strings.TrimSpace(c.BaseURL), "/")
	if u == "" {
		return defaultAWBaseURL
	}
	return u
}

func (c *AWClient) ListBuckets(ctx context.Context) (map[string]AwBucket, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.baseURL()+"/api/0/buckets/", nil)
	if err != nil {
		return nil, err
	}
	resp, err := c.httpClient().Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, httpStatusError("list buckets", resp)
	}
	var buckets map[string]AwBucket
	if err := json.NewDecoder(resp.Body).Decode(&buckets); err != nil {
		return nil, fmt.Errorf("decode buckets: %w", err)
	}
	return buckets, nil
}

func (c *AWClient) FetchEvents(ctx context.Context, bucketID string, limit int) ([]AwEvent, error) {
	if limit <= 0 {
		// ActivityWatch uses limit=-1 to return all events instead of its default cap.
		limit = -1
	}
	endpoint := c.baseURL() + "/api/0/buckets/" + url.PathEscape(bucketID) + "/events?limit=" + strconv.Itoa(limit)
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)
	if err != nil {
		return nil, err
	}
	resp, err := c.httpClient().Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, httpStatusError("fetch events for "+bucketID, resp)
	}
	var events []AwEvent
	if err := json.NewDecoder(resp.Body).Decode(&events); err != nil {
		return nil, fmt.Errorf("decode events for %s: %w", bucketID, err)
	}
	return events, nil
}

func isRelevantBucket(id string, b AwBucket) bool {
	if b.Type == "currentwindow" || b.Type == "web.tab.current" {
		return true
	}
	return strings.Contains(id, "aw-watcher-window") || strings.Contains(id, "aw-watcher-web")
}

func (c *AWClient) FetchAllEvents(ctx context.Context, buckets map[string]AwBucket, limit int, concurrency int) ([]TaggedEvent, error) {
	type target struct {
		id         string
		bucketType string
	}
	var targets []target
	for id, b := range buckets {
		if isRelevantBucket(id, b) {
			targets = append(targets, target{id: id, bucketType: b.Type})
		}
	}
	if len(targets) == 0 {
		return nil, nil
	}
	sort.Slice(targets, func(i, j int) bool {
		return targets[i].id < targets[j].id
	})

	if concurrency <= 0 {
		concurrency = defaultAWConcurrency
	}
	if concurrency > len(targets) {
		concurrency = len(targets)
	}

	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	jobs := make(chan target, len(targets))
	for _, t := range targets {
		jobs <- t
	}
	close(jobs)

	var (
		wg       sync.WaitGroup
		mu       sync.Mutex
		all      []TaggedEvent
		firstErr error
	)

	for range concurrency {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for t := range jobs {
				if ctx.Err() != nil {
					return
				}
				events, err := c.FetchEvents(ctx, t.id, limit)
				if err != nil {
					mu.Lock()
					if firstErr == nil {
						firstErr = err
						cancel()
					}
					mu.Unlock()
					return
				}
				tagged := make([]TaggedEvent, len(events))
				for i, ev := range events {
					tagged[i] = TaggedEvent{
						BucketID:   t.id,
						BucketType: t.bucketType,
						Event:      ev,
					}
				}
				mu.Lock()
				all = append(all, tagged...)
				mu.Unlock()
			}
		}()
	}

	wg.Wait()
	if firstErr != nil {
		return nil, firstErr
	}
	return all, nil
}

func (c *AWClient) GetClasses(ctx context.Context) ([]AwClass, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.baseURL()+"/api/0/settings/classes", nil)
	if err != nil {
		return nil, err
	}
	resp, err := c.httpClient().Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, httpStatusError("get classes", resp)
	}
	var classes []AwClass
	if err := json.NewDecoder(resp.Body).Decode(&classes); err != nil {
		return nil, fmt.Errorf("decode classes: %w", err)
	}
	return classes, nil
}

func WriteBackup(dir string, classes []AwClass) (string, error) {
	if strings.TrimSpace(dir) == "" {
		dir = "."
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", fmt.Errorf("create backup dir: %w", err)
	}
	data, err := json.MarshalIndent(classes, "", "  ")
	if err != nil {
		return "", fmt.Errorf("marshal backup: %w", err)
	}
	data = append(data, '\n')
	filename := fmt.Sprintf("aw-classes-backup-%s.json", time.Now().Format("20060102-150405"))
	fullPath := filepath.Join(dir, filename)
	if err := os.WriteFile(fullPath, data, 0o600); err != nil {
		return "", fmt.Errorf("write backup: %w", err)
	}
	return fullPath, nil
}

func (c *AWClient) ApplyClasses(ctx context.Context, backupDir string, classes []AwClass) (string, error) {
	backupPath, err := WriteBackup(backupDir, classes)
	if err != nil {
		return "", err
	}
	body, err := json.Marshal(classes)
	if err != nil {
		return backupPath, fmt.Errorf("marshal classes: %w", err)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL()+"/api/0/settings/classes", bytes.NewReader(body))
	if err != nil {
		return backupPath, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := c.httpClient().Do(req)
	if err != nil {
		return backupPath, err
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return backupPath, httpStatusError("apply classes", resp)
	}
	return backupPath, nil
}

func httpStatusError(action string, resp *http.Response) error {
	b, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
	msg := strings.TrimSpace(string(b))
	if msg != "" {
		return fmt.Errorf("%s: HTTP %d: %s", action, resp.StatusCode, msg)
	}
	return fmt.Errorf("%s: HTTP %d", action, resp.StatusCode)
}
