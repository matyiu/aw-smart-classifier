package main

import (
	"archive/tar"
	"archive/zip"
	"bytes"
	"compress/gzip"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

const (
	defaultLlamaModel = "unsloth/Qwen3.5-2B-GGUF:Q4_K_M"
	defaultOllamaURL  = "http://127.0.0.1:11434"
	defaultCtxSize    = 2048
	defaultGPULayers  = 99
	defaultFlashAttn  = "on"
	defaultCacheType  = "q4_0"
	llamaReleaseURL   = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"
	maxStderrTail     = 4096
)

type EngineConfig struct {
	Kind        string
	Model       string
	HFRepo      string
	HFFile      string
	ModelPath   string
	HFToken     string
	LlamaBin    string
	CacheDir    string
	AutoInstall bool
	BaseURL     string
	CtxSize     int
	GPULayers   int
	FlashAttn   string
	CacheType          string
	Explain            string
	Reasoning          string
	ReasoningBudget    int
	HasReasoningBudget bool
	ChatTemplateKwargs string
	ExtraArgs          []string
	OllamaURL   string
	OllamaModel string
}

type GHAsset struct {
	Name               string `json:"name"`
	BrowserDownloadURL string `json:"browser_download_url"`
}

func defaultCacheDir() string {
	if home, err := os.UserHomeDir(); err == nil && home != "" {
		return filepath.Join(home, ".cache", "aw-smart-classifier", "bin")
	}
	return filepath.Join(".cache", "bin")
}

func normalizeEngineConfig(cfg EngineConfig) EngineConfig {
	if cfg.Kind == "" {
		cfg.Kind = "llama-server"
	}
	if cfg.Model == "" && cfg.Kind == "llama-server" {
		cfg.Model = defaultLlamaModel
	}
	if cfg.CacheDir == "" {
		cfg.CacheDir = defaultCacheDir()
	}
	if cfg.CtxSize <= 0 {
		cfg.CtxSize = defaultCtxSize
	}
	if cfg.GPULayers == 0 {
		cfg.GPULayers = defaultGPULayers
	} else if cfg.GPULayers < 0 {
		cfg.GPULayers = 0
	}
	if cfg.FlashAttn == "" {
		cfg.FlashAttn = defaultFlashAttn
	}
	if cfg.CacheType == "" {
		cfg.CacheType = defaultCacheType
	}
	if cfg.OllamaURL == "" {
		cfg.OllamaURL = defaultOllamaURL
	}
	cfg.BaseURL = strings.TrimRight(cfg.BaseURL, "/")
	cfg.OllamaURL = strings.TrimRight(cfg.OllamaURL, "/")
	return cfg
}

func NewEngine(cfg EngineConfig) (Engine, error) {
	cfg = normalizeEngineConfig(cfg)
	switch cfg.Kind {
	case "llama-server":
		return &LlamaServerEngine{
			cfg:    cfg,
			client: &http.Client{Timeout: 5 * time.Minute},
		}, nil
	case "ollama":
		if cfg.OllamaModel == "" {
			return nil, errors.New("ollama engine requires OllamaModel")
		}
		return &OllamaEngine{
			cfg:    cfg,
			client: &http.Client{Timeout: 5 * time.Minute},
		}, nil
	default:
		return nil, fmt.Errorf("unsupported engine kind: %q", cfg.Kind)
	}
}

func SelectLlamaAsset(assets []GHAsset, hasCUDA bool) (GHAsset, error) {
	bestScore := -1
	var best GHAsset
	for _, a := range assets {
		name := strings.ToLower(a.Name)
		if !strings.HasSuffix(name, ".tar.gz") && !strings.HasSuffix(name, ".tgz") && !strings.HasSuffix(name, ".zip") {
			continue
		}
		if strings.HasPrefix(name, "cudart-") {
			continue
		}
		if !strings.Contains(name, "linux") && !strings.Contains(name, "ubuntu") {
			continue
		}
		if !strings.Contains(name, "x64") && !strings.Contains(name, "x86_64") {
			continue
		}
		if strings.Contains(name, "arm64") || strings.Contains(name, "aarch64") ||
			strings.Contains(name, "rocm") || strings.Contains(name, "sycl") ||
			strings.Contains(name, "opencl") || strings.Contains(name, "musa") ||
			strings.Contains(name, "cann") || strings.Contains(name, "kompute") {
			continue
		}

		isCUDA := strings.Contains(name, "cuda")
		isVulkan := strings.Contains(name, "vulkan")

		score := -1
		if hasCUDA {
			switch {
			case isCUDA && strings.Contains(name, "13"):
				score = 100
			case isCUDA && strings.Contains(name, "12"):
				score = 90
			case isCUDA:
				score = 80
			case isVulkan:
				score = 50
			default:
				score = 20
			}
		} else {
			if isCUDA {
				continue
			}
			if isVulkan {
				score = 50
			} else {
				score = 20
			}
		}

		if strings.HasSuffix(name, ".tar.gz") || strings.HasSuffix(name, ".tgz") {
			score += 5
		}
		if score > bestScore {
			bestScore = score
			best = a
		}
	}
	if bestScore < 0 {
		return GHAsset{}, errors.New("no compatible llama-server Linux x64 release asset found")
	}
	return best, nil
}

func EnsureLlamaServer(ctx context.Context, cfg EngineConfig) (string, error) {
	cfg = normalizeEngineConfig(cfg)

	if cfg.LlamaBin != "" {
		if info, err := os.Stat(cfg.LlamaBin); err == nil && !info.IsDir() {
			return cfg.LlamaBin, nil
		}
		return "", fmt.Errorf("llama-server binary not found at %s", cfg.LlamaBin)
	}

	cached := filepath.Join(cfg.CacheDir, "llama-server")
	if info, err := os.Stat(cached); err == nil && !info.IsDir() {
		return cached, nil
	}

	if path, err := exec.LookPath("llama-server"); err == nil {
		return path, nil
	}

	if !cfg.AutoInstall {
		return "", errors.New("llama-server not found (set --llama-bin, install it in PATH, or enable auto-install)")
	}

	hasCUDA := false
	if _, err := exec.LookPath("nvidia-smi"); err == nil {
		hasCUDA = true
	}

	client := &http.Client{
		Transport: &http.Transport{
			Proxy:                 http.ProxyFromEnvironment,
			ResponseHeaderTimeout: 30 * time.Second,
			IdleConnTimeout:       90 * time.Second,
		},
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, llamaReleaseURL, nil)
	if err != nil {
		return "", err
	}
	req.Header.Set("Accept", "application/vnd.github+json")
	req.Header.Set("User-Agent", "aw-smart-classifier")

	resp, err := client.Do(req)
	if err != nil {
		return "", fmt.Errorf("fetch llama.cpp latest release: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		return "", fmt.Errorf("github releases API returned %d: %s", resp.StatusCode, strings.TrimSpace(string(body)))
	}

	var releases []struct {
		Assets []GHAsset `json:"assets"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&releases); err != nil {
		return "", fmt.Errorf("decode llama.cpp release metadata: %w", err)
	}

	var asset GHAsset
	var releaseAssets []GHAsset
	found := false
	for _, rel := range releases {
		if a, err := SelectLlamaAsset(rel.Assets, hasCUDA); err == nil {
			asset = a
			releaseAssets = rel.Assets
			found = true
			break
		}
	}
	if !found {
		return "", errors.New("no compatible llama-server Linux x64 release asset found")
	}

	if err := os.MkdirAll(cfg.CacheDir, 0o755); err != nil {
		return "", fmt.Errorf("create cache dir %s: %w", cfg.CacheDir, err)
	}

	if err := downloadAndExtractAsset(ctx, client, asset, cfg.CacheDir); err != nil {
		return "", err
	}

	if strings.Contains(strings.ToLower(asset.Name), "cuda") {
		cudartName := "cudart-" + asset.Name
		for _, a := range releaseAssets {
			if a.Name == cudartName {
				if err := downloadAndExtractAsset(ctx, client, a, cfg.CacheDir); err != nil {
					return "", err
				}
				break
			}
		}
	}

	if _, err := os.Stat(cached); err != nil {
		return "", fmt.Errorf("extracted %s but llama-server binary missing in %s", asset.Name, cfg.CacheDir)
	}
	return cached, nil
}

func downloadAndExtractAsset(ctx context.Context, client *http.Client, asset GHAsset, destDir string) error {
	doneMarker := filepath.Join(destDir, "."+asset.Name+".done")
	if _, err := os.Stat(doneMarker); err == nil {
		return nil
	}

	partPath := filepath.Join(destDir, asset.Name+".part")
	var offset int64
	if info, err := os.Stat(partPath); err == nil && info.Size() > 0 {
		offset = info.Size()
	}

	dlReq, err := http.NewRequestWithContext(ctx, http.MethodGet, asset.BrowserDownloadURL, nil)
	if err != nil {
		return err
	}
	dlReq.Header.Set("User-Agent", "aw-smart-classifier")
	if offset > 0 {
		dlReq.Header.Set("Range", fmt.Sprintf("bytes=%d-", offset))
	}

	dlResp, err := client.Do(dlReq)
	if err != nil {
		return fmt.Errorf("download %s: %w", asset.Name, err)
	}
	defer dlResp.Body.Close()

	flags := os.O_CREATE | os.O_WRONLY
	total := dlResp.ContentLength
	if dlResp.StatusCode == http.StatusPartialContent && offset > 0 {
		flags |= os.O_APPEND
		if total > 0 {
			total += offset
		}
		fmt.Fprintf(os.Stderr, "resuming %s from %.1f MiB...\n", asset.Name, float64(offset)/(1024*1024))
	} else if dlResp.StatusCode == http.StatusOK {
		offset = 0
		flags |= os.O_TRUNC
		fmt.Fprintf(os.Stderr, "downloading %s...\n", asset.Name)
	} else if dlResp.StatusCode == http.StatusRequestedRangeNotSatisfiable && offset > 0 {
		total = offset
		fmt.Fprintf(os.Stderr, "using completed archive %s (%.1f MiB)\n", asset.Name, float64(offset)/(1024*1024))
	} else {
		return fmt.Errorf("download %s returned HTTP %d", asset.Name, dlResp.StatusCode)
	}

	if dlResp.StatusCode != http.StatusRequestedRangeNotSatisfiable {
		outFile, err := os.OpenFile(partPath, flags, 0o644)
		if err != nil {
			return err
		}
		if err := copyWithProgress(outFile, dlResp.Body, offset, total, asset.Name); err != nil {
			outFile.Close()
			return fmt.Errorf("save archive %s: %w", asset.Name, err)
		}
		if err := outFile.Close(); err != nil {
			return err
		}
	}

	lower := strings.ToLower(asset.Name)
	if strings.HasSuffix(lower, ".zip") {
		err = extractZip(partPath, destDir)
	} else {
		err = extractTarGz(partPath, destDir)
	}
	if err != nil {
		return fmt.Errorf("extract %s: %w", asset.Name, err)
	}
	_ = os.Remove(partPath)
	_ = os.WriteFile(doneMarker, []byte("ok\n"), 0o644)
	return nil
}

func copyWithProgress(dst io.Writer, src io.Reader, startBytes, totalBytes int64, label string) error {
	buf := make([]byte, 256*1024)
	start := time.Now()
	lastPrint := start
	lastBytes := startBytes
	done := startBytes
	minRate := 0.0

	for {
		n, rerr := src.Read(buf)
		if n > 0 {
			if _, werr := dst.Write(buf[:n]); werr != nil {
				return werr
			}
			done += int64(n)
			now := time.Now()
			if now.Sub(lastPrint) >= 500*time.Millisecond {
				dt := now.Sub(lastPrint).Seconds()
				cur := float64(done-lastBytes) / dt
				elapsed := now.Sub(start).Seconds()
				avg := float64(done-startBytes) / elapsed
				if cur > 0 && (minRate == 0 || cur < minRate) && elapsed >= 2.0 {
					minRate = cur
				}
				fmt.Fprintf(os.Stderr, "\r%s", formatProgressLine(label, done, totalBytes, elapsed, avg, cur, minRate))
				lastPrint = now
				lastBytes = done
			}
		}
		if rerr == io.EOF {
			elapsed := time.Since(start).Seconds()
			if elapsed <= 0 {
				elapsed = 0.001
			}
			avg := float64(done-startBytes) / elapsed
			fmt.Fprintf(os.Stderr, "\r%s\n", formatProgressLine(label, done, totalBytes, elapsed, avg, avg, minRate))
			return nil
		}
		if rerr != nil {
			fmt.Fprintln(os.Stderr)
			return rerr
		}
	}
}

func formatProgressLine(label string, done, total int64, elapsed, avg, cur, minRate float64) string {
	const mib = 1024 * 1024
	const width = 20
	doneMiB := float64(done) / mib
	avgMiB := avg / mib
	curMiB := cur / mib
	minMiB := minRate / mib
	if minRate <= 0 {
		minMiB = avgMiB
	}
	if total <= 0 {
		return fmt.Sprintf("%s %.1f MiB | el %s | avg %.2f cur %.2f MiB/s",
			label, doneMiB, fmtDur(elapsed), avgMiB, curMiB)
	}
	pct := float64(done) / float64(total)
	if pct > 1 {
		pct = 1
	}
	filled := int(pct * width)
	bar := strings.Repeat("=", filled) + strings.Repeat(" ", width-filled)
	rem := float64(total - done)
	if rem < 0 {
		rem = 0
	}
	etaAvg := 0.0
	if avg > 0 {
		etaAvg = rem / avg
	}
	etaWorst := etaAvg
	if minRate > 0 {
		etaWorst = rem / minRate
	}
	return fmt.Sprintf("[%s] %5.1f%% %.1f/%.1f MiB | el %s | avg %.2f cur %.2f min %.2f MiB/s | eta %s (worst %s)",
		bar, pct*100, doneMiB, float64(total)/mib, fmtDur(elapsed), avgMiB, curMiB, minMiB, fmtDur(etaAvg), fmtDur(etaWorst))
}

func fmtDur(secs float64) string {
	d := int(secs + 0.5)
	if d < 0 {
		d = 0
	}
	if d >= 3600 {
		return fmt.Sprintf("%dh%02dm", d/3600, (d%3600)/60)
	}
	if d >= 60 {
		return fmt.Sprintf("%dm%02ds", d/60, d%60)
	}
	return fmt.Sprintf("%ds", d)
}

func shouldExtractEntry(base string) bool {
	return base == "llama-server" || strings.Contains(base, ".so")
}

func extractTarGz(archivePath, destDir string) error {
	f, err := os.Open(archivePath)
	if err != nil {
		return err
	}
	defer f.Close()

	gz, err := gzip.NewReader(f)
	if err != nil {
		return err
	}
	defer gz.Close()

	tr := tar.NewReader(gz)
	for {
		hdr, err := tr.Next()
		if errors.Is(err, io.EOF) {
			return nil
		}
		if err != nil {
			return err
		}
		base := filepath.Base(hdr.Name)
		if !shouldExtractEntry(base) {
			continue
		}
		outPath := filepath.Join(destDir, base)
		switch hdr.Typeflag {
		case tar.TypeReg, tar.TypeRegA:
			mode := os.FileMode(0o644)
			if base == "llama-server" {
				mode = 0o755
			}
			if err := writeReaderToFile(outPath, tr, mode); err != nil {
				return err
			}
		case tar.TypeSymlink:
			_ = os.Remove(outPath)
			if err := os.Symlink(filepath.Base(hdr.Linkname), outPath); err != nil {
				return err
			}
		}
	}
}

func extractZip(archivePath, destDir string) error {
	zr, err := zip.OpenReader(archivePath)
	if err != nil {
		return err
	}
	defer zr.Close()

	for _, f := range zr.File {
		if f.FileInfo().IsDir() {
			continue
		}
		base := filepath.Base(f.Name)
		if !shouldExtractEntry(base) {
			continue
		}
		rc, err := f.Open()
		if err != nil {
			return err
		}
		mode := os.FileMode(0o644)
		if base == "llama-server" {
			mode = 0o755
		}
		err = writeReaderToFile(filepath.Join(destDir, base), rc, mode)
		rc.Close()
		if err != nil {
			return err
		}
	}
	return nil
}

func writeReaderToFile(path string, r io.Reader, mode os.FileMode) error {
	out, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, mode)
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, r); err != nil {
		out.Close()
		return err
	}
	return out.Close()
}

func BuildLlamaArgs(cfg EngineConfig, port int) []string {
	cfg = normalizeEngineConfig(cfg)
	var args []string
	switch {
	case cfg.ModelPath != "":
		args = append(args, "-m", cfg.ModelPath)
	case cfg.HFRepo != "":
		args = append(args, "--hf-repo", cfg.HFRepo)
		if cfg.HFFile != "" {
			args = append(args, "--hf-file", cfg.HFFile)
		}
	default:
		args = append(args, "-hf", cfg.Model)
	}
	args = append(args,
		"--no-mmproj",
		"-np", "1",
		"-c", strconv.Itoa(cfg.CtxSize),
		"-ngl", strconv.Itoa(cfg.GPULayers),
		"-fa", cfg.FlashAttn,
		"-ctk", cfg.CacheType,
		"-ctv", cfg.CacheType,
		"--host", "127.0.0.1",
		"--port", strconv.Itoa(port),
	)
	if cfg.Reasoning != "" {
		args = append(args, "--reasoning", cfg.Reasoning)
	}
	if cfg.HasReasoningBudget {
		args = append(args, "--reasoning-budget", strconv.Itoa(cfg.ReasoningBudget))
	}
	if cfg.ChatTemplateKwargs != "" {
		args = append(args, "--chat-template-kwargs", cfg.ChatTemplateKwargs)
	}
	if len(cfg.ExtraArgs) > 0 {
		args = append(args, cfg.ExtraArgs...)
	}
	return args
}

func PrefetchWithHF(ctx context.Context, repo, file, outDir, token string) error {
	hfBin, err := exec.LookPath("hf")
	if err != nil {
		return fmt.Errorf("hf CLI not found in PATH: %w", err)
	}
	args := []string{"download", repo}
	if file != "" {
		args = append(args, file)
	}
	if outDir != "" {
		args = append(args, "--local-dir", outDir)
	}
	cmd := exec.CommandContext(ctx, hfBin, args...)
	cmd.Env = os.Environ()
	if token != "" {
		cmd.Env = append(cmd.Env, "HF_TOKEN="+token)
	}
	out, err := cmd.CombinedOutput()
	if err != nil {
		return fmt.Errorf("hf download failed: %w: %s", err, strings.TrimSpace(string(out)))
	}
	return nil
}

type tailBuffer struct {
	mu  sync.Mutex
	buf []byte
	max int
}

func (b *tailBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.buf = append(b.buf, p...)
	if len(b.buf) > b.max {
		b.buf = append([]byte(nil), b.buf[len(b.buf)-b.max:]...)
	}
	return len(p), nil
}

func (b *tailBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return string(b.buf)
}

type LlamaServerEngine struct {
	cfg    EngineConfig
	client *http.Client
	cmd    *exec.Cmd
	done   chan error
	stderr *tailBuffer
}

func (e *LlamaServerEngine) Start(ctx context.Context) error {
	if e.cfg.BaseURL != "" {
		return e.healthCheck(ctx)
	}

	binPath, err := EnsureLlamaServer(ctx, e.cfg)
	if err != nil {
		return err
	}

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return fmt.Errorf("allocate free port: %w", err)
	}
	port := ln.Addr().(*net.TCPAddr).Port
	_ = ln.Close()

	args := BuildLlamaArgs(e.cfg, port)
	cmd := exec.Command(binPath, args...)
	libDir := filepath.Dir(binPath)
	env := os.Environ()
	ldPath := os.Getenv("LD_LIBRARY_PATH")
	if ldPath != "" {
		env = setEnv(env, "LD_LIBRARY_PATH", libDir+":"+ldPath)
	} else {
		env = setEnv(env, "LD_LIBRARY_PATH", libDir)
	}
	if e.cfg.HFToken != "" {
		env = setEnv(env, "HF_TOKEN", e.cfg.HFToken)
	}
	cmd.Env = env

	e.stderr = &tailBuffer{max: maxStderrTail}
	cmd.Stderr = io.MultiWriter(os.Stderr, e.stderr)
	cmd.Stdout = io.Discard

	if err := cmd.Start(); err != nil {
		return fmt.Errorf("start llama-server: %w", err)
	}

	e.cmd = cmd
	e.done = make(chan error, 1)
	e.cfg.BaseURL = fmt.Sprintf("http://127.0.0.1:%d", port)
	go func() {
		e.done <- cmd.Wait()
	}()

	ticker := time.NewTicker(500 * time.Millisecond)
	defer ticker.Stop()

	hubDir := hfHubCacheDir()
	hfRepo := activeHFRepo(e.cfg)
	startTime := time.Now()
	var lastDLPrint time.Time
	var lastDLBytes int64
	var lastDLPath string
	var dlStart time.Time
	var dlStartBytes int64
	var dlMinRate float64
	printedDL := false

	for {
		if err := e.healthCheck(ctx); err == nil {
			if printedDL {
				fmt.Fprintln(os.Stderr)
			}
			return nil
		}
		select {
		case exitErr := <-e.done:
			if printedDL {
				fmt.Fprintln(os.Stderr)
			}
			e.cmd = nil
			return fmt.Errorf("llama-server exited early (%v): %s", exitErr, strings.TrimSpace(e.stderr.String()))
		case <-ctx.Done():
			if printedDL {
				fmt.Fprintln(os.Stderr)
			}
			_ = e.Close()
			return fmt.Errorf("canceled waiting for llama-server /health (%w): %s", ctx.Err(), strings.TrimSpace(e.stderr.String()))
		case <-ticker.C:
			path, size, ok := FindActiveHFDownload(hubDir, hfRepo, startTime)
			if !ok {
				continue
			}
			now := time.Now()
			if path != lastDLPath {
				lastDLPath = path
				dlStart = now
				dlStartBytes = size
				lastDLBytes = size
				lastDLPrint = now
				dlMinRate = 0
				continue
			}
			if now.Sub(lastDLPrint) < time.Second {
				continue
			}
			dt := now.Sub(lastDLPrint).Seconds()
			cur := float64(size-lastDLBytes) / dt
			if cur < 0 {
				cur = 0
			}
			elapsed := now.Sub(dlStart).Seconds()
			if elapsed <= 0 {
				elapsed = 0.001
			}
			avg := float64(size-dlStartBytes) / elapsed
			if cur > 0 && (dlMinRate == 0 || cur < dlMinRate) && elapsed >= 2.0 {
				dlMinRate = cur
			}
			label := filepath.Base(path)
			if len(label) > 20 {
				label = label[:12] + "..."
			}
			fmt.Fprintf(os.Stderr, "\r%s", formatProgressLine(label, size, 0, elapsed, avg, cur, dlMinRate))
			printedDL = true
			lastDLPrint = now
			lastDLBytes = size
		}
	}
}

func hfHubCacheDir() string {
	if v := os.Getenv("HF_HUB_CACHE"); v != "" {
		return v
	}
	if v := os.Getenv("HF_HOME"); v != "" {
		return filepath.Join(v, "hub")
	}
	if home, err := os.UserHomeDir(); err == nil && home != "" {
		return filepath.Join(home, ".cache", "huggingface", "hub")
	}
	return ""
}

func activeHFRepo(cfg EngineConfig) string {
	if cfg.ModelPath != "" {
		return ""
	}
	if cfg.HFRepo != "" {
		return cfg.HFRepo
	}
	repo := cfg.Model
	if idx := strings.IndexByte(repo, ':'); idx != -1 {
		repo = repo[:idx]
	}
	return repo
}

func FindActiveHFDownload(hubDir, repo string, since time.Time) (string, int64, bool) {
	if hubDir == "" {
		return "", 0, false
	}
	var dirs []string
	if repo != "" {
		slug := "models--" + strings.ReplaceAll(repo, "/", "--")
		dirs = []string{filepath.Join(hubDir, slug, "blobs")}
	} else {
		matches, _ := filepath.Glob(filepath.Join(hubDir, "models--*", "blobs"))
		dirs = matches
	}

	var bestPath string
	var bestSize int64
	var bestMod time.Time
	cutoff := since.Add(-2 * time.Second)

	for _, dir := range dirs {
		entries, err := os.ReadDir(dir)
		if err != nil {
			continue
		}
		for _, e := range entries {
			if e.IsDir() {
				continue
			}
			name := e.Name()
			if !strings.HasSuffix(name, ".downloadInProgress") && !strings.HasSuffix(name, ".incomplete") {
				continue
			}
			info, err := e.Info()
			if err != nil || info.ModTime().Before(cutoff) {
				continue
			}
			if bestPath == "" || info.ModTime().After(bestMod) {
				bestPath = filepath.Join(dir, name)
				bestSize = info.Size()
				bestMod = info.ModTime()
			}
		}
	}
	if bestPath == "" {
		return "", 0, false
	}
	return bestPath, bestSize, true
}

func setEnv(env []string, key, val string) []string {
	prefix := key + "="
	for i, kv := range env {
		if strings.HasPrefix(kv, prefix) {
			env[i] = prefix + val
			return env
		}
	}
	return append(env, prefix+val)
}

func (e *LlamaServerEngine) healthCheck(ctx context.Context) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, e.cfg.BaseURL+"/health", nil)
	if err != nil {
		return err
	}
	resp, err := e.client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	_, _ = io.Copy(io.Discard, resp.Body)
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("llama-server /health returned HTTP %d", resp.StatusCode)
	}
	return nil
}

func (e *LlamaServerEngine) CompleteJSON(ctx context.Context, systemPrompt, userPrompt string, schema json.RawMessage) (string, error) {
	if e.cfg.BaseURL == "" {
		return "", errors.New("llama-server engine not started")
	}

	payload := map[string]any{
		"messages": []map[string]string{
			{"role": "system", "content": systemPrompt},
			{"role": "user", "content": userPrompt},
		},
		"temperature":    0,
		"repeat_penalty": 1.1,
		"max_tokens":     1536,
		"response_format": map[string]any{
			"type": "json_schema",
			"json_schema": map[string]any{
				"name":   "response",
				"strict": true,
				"schema": schema,
			},
		},
		// Qwen3/3.5 models emit reasoning blocks unless thinking is explicitly disabled.
		"chat_template_kwargs": map[string]any{
			"enable_thinking": false,
		},
	}

	body, err := json.Marshal(payload)
	if err != nil {
		return "", err
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, e.cfg.BaseURL+"/v1/chat/completions", bytes.NewReader(body))
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := e.client.Do(req)
	if err != nil {
		return "", fmt.Errorf("llama-server chat completion: %w", err)
	}
	defer resp.Body.Close()

	respBody, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", err
	}
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("llama-server returned HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(respBody)))
	}

	var parsed struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(respBody, &parsed); err != nil {
		return "", fmt.Errorf("decode llama-server response: %w", err)
	}
	if len(parsed.Choices) == 0 {
		return "", errors.New("llama-server returned empty choices")
	}
	return parsed.Choices[0].Message.Content, nil
}

func (e *LlamaServerEngine) Close() error {
	if e.cmd == nil || e.cmd.Process == nil {
		return nil
	}
	proc := e.cmd.Process
	e.cmd = nil

	_ = proc.Signal(syscall.SIGTERM)
	select {
	case <-e.done:
		return nil
	case <-time.After(3 * time.Second):
		_ = proc.Signal(syscall.SIGKILL)
		<-e.done
		return nil
	}
}

type OllamaEngine struct {
	cfg    EngineConfig
	client *http.Client
}

func (e *OllamaEngine) Start(ctx context.Context) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, e.cfg.OllamaURL+"/api/tags", nil)
	if err != nil {
		return err
	}
	resp, err := e.client.Do(req)
	if err != nil {
		return fmt.Errorf("ollama /api/tags: %w", err)
	}
	defer resp.Body.Close()
	_, _ = io.Copy(io.Discard, resp.Body)
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("ollama /api/tags returned HTTP %d", resp.StatusCode)
	}
	return nil
}

func (e *OllamaEngine) CompleteJSON(ctx context.Context, systemPrompt, userPrompt string, schema json.RawMessage) (string, error) {
	payload := map[string]any{
		"model": e.cfg.OllamaModel,
		"messages": []map[string]string{
			{"role": "system", "content": systemPrompt},
			{"role": "user", "content": userPrompt},
		},
		"stream": false,
		"format": schema,
		"options": map[string]any{
			"temperature": 0,
			"num_ctx":     e.cfg.CtxSize,
		},
	}

	body, err := json.Marshal(payload)
	if err != nil {
		return "", err
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, e.cfg.OllamaURL+"/api/chat", bytes.NewReader(body))
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := e.client.Do(req)
	if err != nil {
		return "", fmt.Errorf("ollama chat: %w", err)
	}
	defer resp.Body.Close()

	respBody, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", err
	}
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("ollama returned HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(respBody)))
	}

	var parsed struct {
		Message struct {
			Content string `json:"content"`
		} `json:"message"`
	}
	if err := json.Unmarshal(respBody, &parsed); err != nil {
		return "", fmt.Errorf("decode ollama response: %w", err)
	}
	return parsed.Message.Content, nil
}

func (e *OllamaEngine) Close() error {
	return nil
}
