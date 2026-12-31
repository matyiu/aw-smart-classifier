package main

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"testing"
	"time"
)

func TestBuildLlamaArgs(t *testing.T) {
	tests := []struct {
		name string
		cfg  EngineConfig
		port int
		want []string
	}{
		{
			name: "model path",
			cfg: EngineConfig{
				ModelPath: "/models/qwen.gguf",
				CtxSize:   4096,
				GPULayers: 40,
				FlashAttn: "off",
				CacheType: "q8_0",
				ExtraArgs: []string{"--threads", "4"},
			},
			port: 8081,
			want: []string{
				"-m", "/models/qwen.gguf",
				"--no-mmproj",
				"-np", "1",
				"-c", "4096",
				"-ngl", "40",
				"-fa", "off",
				"-ctk", "q8_0",
				"-ctv", "q8_0",
				"--host", "127.0.0.1",
				"--port", "8081",
				"--threads", "4",
			},
		},
		{
			name: "hf repo and file",
			cfg: EngineConfig{
				HFRepo: "unsloth/Qwen3.5-2B-GGUF",
				HFFile: "Qwen3.5-2B-Q4_K_M.gguf",
			},
			port: 8082,
			want: []string{
				"--hf-repo", "unsloth/Qwen3.5-2B-GGUF",
				"--hf-file", "Qwen3.5-2B-Q4_K_M.gguf",
				"--no-mmproj",
				"-np", "1",
				"-c", "2048",
				"-ngl", "99",
				"-fa", "on",
				"-ctk", "q4_0",
				"-ctv", "q4_0",
				"--host", "127.0.0.1",
				"--port", "8082",
			},
		},
		{
			name: "default hf model",
			cfg:  EngineConfig{},
			port: 8083,
			want: []string{
				"-hf", defaultLlamaModel,
				"--no-mmproj",
				"-np", "1",
				"-c", "2048",
				"-ngl", "99",
				"-fa", "on",
				"-ctk", "q4_0",
				"-ctv", "q4_0",
				"--host", "127.0.0.1",
				"--port", "8083",
			},
		},
		{
			name: "reasoning and chat template kwargs",
			cfg: EngineConfig{
				ModelPath:          "/models/qwen.gguf",
				CtxSize:            4096,
				CacheType:          "f16",
				Reasoning:          "off",
				ReasoningBudget:    0,
				HasReasoningBudget: true,
				ChatTemplateKwargs: `{"enable_thinking":false}`,
			},
			port: 8084,
			want: []string{
				"-m", "/models/qwen.gguf",
				"--no-mmproj",
				"-np", "1",
				"-c", "4096",
				"-ngl", "99",
				"-fa", "on",
				"-ctk", "f16",
				"-ctv", "f16",
				"--host", "127.0.0.1",
				"--port", "8084",
				"--reasoning", "off",
				"--reasoning-budget", "0",
				"--chat-template-kwargs", `{"enable_thinking":false}`,
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := BuildLlamaArgs(tc.cfg, tc.port)
			if !reflect.DeepEqual(got, tc.want) {
				t.Fatalf("BuildLlamaArgs() = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestSelectLlamaAsset(t *testing.T) {
	assets := []GHAsset{
		{Name: "llama-b1000-bin-win-cuda-12.4-x64.zip"},
		{Name: "llama-b1000-bin-macos-arm64.tar.gz"},
		{Name: "cudart-llama-b1000-bin-ubuntu-cuda-12.4-x64.tar.gz"},
		{Name: "llama-b1000-bin-ubuntu-x64.tar.gz"},
		{Name: "llama-b1000-bin-ubuntu-vulkan-x64.tar.gz"},
		{Name: "llama-b1000-bin-ubuntu-cuda-12.4-x64.tar.gz"},
		{Name: "llama-b1000-bin-ubuntu-cuda-13.0-x64.tar.gz"},
	}

	got, err := SelectLlamaAsset(assets, true)
	if err != nil {
		t.Fatalf("SelectLlamaAsset(cuda) error: %v", err)
	}
	if got.Name != "llama-b1000-bin-ubuntu-cuda-13.0-x64.tar.gz" {
		t.Fatalf("SelectLlamaAsset(cuda) = %s", got.Name)
	}

	got, err = SelectLlamaAsset(assets, false)
	if err != nil {
		t.Fatalf("SelectLlamaAsset(no cuda) error: %v", err)
	}
	if got.Name != "llama-b1000-bin-ubuntu-vulkan-x64.tar.gz" {
		t.Fatalf("SelectLlamaAsset(no cuda) = %s", got.Name)
	}

	cpuOnly := []GHAsset{
		{Name: "llama-b1000-bin-ubuntu-x64.zip"},
	}
	got, err = SelectLlamaAsset(cpuOnly, false)
	if err != nil {
		t.Fatalf("SelectLlamaAsset(cpu fallback) error: %v", err)
	}
	if got.Name != "llama-b1000-bin-ubuntu-x64.zip" {
		t.Fatalf("SelectLlamaAsset(cpu fallback) = %s", got.Name)
	}

	if _, err := SelectLlamaAsset([]GHAsset{{Name: "llama-win-x64.zip"}}, false); err == nil {
		t.Fatal("expected error when no compatible Linux x64 asset exists")
	}
}

func TestLlamaServerEngineHTTP(t *testing.T) {
	schema := json.RawMessage(`{"type":"object","properties":{"ok":{"type":"boolean"}}}`)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/health":
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"status":"ok"}`))
		case "/v1/chat/completions":
			var req map[string]any
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				t.Errorf("decode request: %v", err)
			}
			if req["temperature"] != float64(0) {
				t.Errorf("temperature = %v, want 0", req["temperature"])
			}
			kwargs, _ := req["chat_template_kwargs"].(map[string]any)
			if kwargs["enable_thinking"] != false {
				t.Errorf("enable_thinking = %v, want false", kwargs["enable_thinking"])
			}
			rf, _ := req["response_format"].(map[string]any)
			if rf["type"] != "json_schema" {
				t.Errorf("response_format.type = %v, want json_schema", rf["type"])
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"{\"ok\":true}"}}]}`))
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	eng, err := NewEngine(EngineConfig{BaseURL: srv.URL})
	if err != nil {
		t.Fatalf("NewEngine: %v", err)
	}
	if err := eng.Start(context.Background()); err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer eng.Close()

	got, err := eng.CompleteJSON(context.Background(), "sys", "usr", schema)
	if err != nil {
		t.Fatalf("CompleteJSON: %v", err)
	}
	if got != `{"ok":true}` {
		t.Fatalf("CompleteJSON = %q, want {\"ok\":true}", got)
	}
}

func TestOllamaEngineHTTP(t *testing.T) {
	schema := json.RawMessage(`{"type":"object","properties":{"ok":{"type":"boolean"}}}`)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/tags":
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"models":[]}`))
		case "/api/chat":
			var req map[string]any
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				t.Errorf("decode request: %v", err)
			}
			if req["model"] != "qwen3:4b" {
				t.Errorf("model = %v, want qwen3:4b", req["model"])
			}
			if req["stream"] != false {
				t.Errorf("stream = %v, want false", req["stream"])
			}
			opts, _ := req["options"].(map[string]any)
			if opts["temperature"] != float64(0) {
				t.Errorf("temperature = %v, want 0", opts["temperature"])
			}
			if opts["num_ctx"] != float64(4096) {
				t.Errorf("num_ctx = %v, want 4096", opts["num_ctx"])
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"message":{"content":"{\"ok\":true}"}}`))
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	eng, err := NewEngine(EngineConfig{
		Kind:        "ollama",
		OllamaURL:   srv.URL,
		OllamaModel: "qwen3:4b",
		CtxSize:     4096,
	})
	if err != nil {
		t.Fatalf("NewEngine: %v", err)
	}
	if err := eng.Start(context.Background()); err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer eng.Close()

	got, err := eng.CompleteJSON(context.Background(), "sys", "usr", schema)
	if err != nil {
		t.Fatalf("CompleteJSON: %v", err)
	}
	if got != `{"ok":true}` {
		t.Fatalf("CompleteJSON = %q, want {\"ok\":true}", got)
	}
}

func TestNewEngineValidation(t *testing.T) {
	if _, err := NewEngine(EngineConfig{Kind: "ollama"}); err == nil {
		t.Fatal("expected error for ollama without OllamaModel")
	}
	if _, err := NewEngine(EngineConfig{Kind: "unknown"}); err == nil {
		t.Fatal("expected error for unsupported kind")
	}
	eng, err := NewEngine(EngineConfig{})
	if err != nil {
		t.Fatalf("default NewEngine error: %v", err)
	}
	if _, ok := eng.(*LlamaServerEngine); !ok {
		t.Fatalf("default engine type = %T, want *LlamaServerEngine", eng)
	}
}

func TestFindActiveHFDownload(t *testing.T) {
	hubDir := t.TempDir()
	blobs := filepath.Join(hubDir, "models--unsloth--Qwen3.5-2B-GGUF", "blobs")
	if err := os.MkdirAll(blobs, 0o755); err != nil {
		t.Fatal(err)
	}

	since := time.Now()
	active := filepath.Join(blobs, "abc123.downloadInProgress")
	if err := os.WriteFile(active, make([]byte, 1024), 0o644); err != nil {
		t.Fatal(err)
	}
	stale := filepath.Join(blobs, "old.incomplete")
	if err := os.WriteFile(stale, make([]byte, 2048), 0o644); err != nil {
		t.Fatal(err)
	}
	oldTime := since.Add(-10 * time.Minute)
	_ = os.Chtimes(stale, oldTime, oldTime)

	path, size, ok := FindActiveHFDownload(hubDir, "unsloth/Qwen3.5-2B-GGUF", since)
	if !ok || path != active || size != 1024 {
		t.Fatalf("FindActiveHFDownload = (%q, %d, %v), want (%q, 1024, true)", path, size, ok, active)
	}
	if _, _, ok := FindActiveHFDownload(hubDir, "unsloth/other-repo", since); ok {
		t.Fatal("expected no match for different repo")
	}
}
