package main

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

type mockEvalEngine struct {
	proposals map[string]Proposal
	calls     int
}

func (m *mockEvalEngine) Start(ctx context.Context) error { return nil }
func (m *mockEvalEngine) Close() error                    { return nil }

func (m *mockEvalEngine) CompleteJSON(ctx context.Context, systemPrompt, userPrompt string, schema json.RawMessage) (string, error) {
	m.calls++
	var batch []wireProposal
	for k, p := range m.proposals {
		if strings.Contains(userPrompt, k) {
			batch = append(batch, wireProposal{
				Key:      p.Key,
				Action:   p.Action,
				Category: strings.Join(p.Category, " > "),
				Issue:    p.Issue,
			})
		}
	}
	resp := struct {
		Proposals []wireProposal `json:"proposals"`
	}{Proposals: batch}
	data, err := json.Marshal(resp)
	return string(data), err
}

func TestLoadAndSaveEval(t *testing.T) {
	dir := t.TempDir()
	dsPath := filepath.Join(dir, "dataset.json")
	ds := EvalDataset{
		Name:    "test",
		Version: "1.0",
		Categories: []AwClass{
			{Name: []string{"Work", "Coding"}, Rule: AwRule{Type: "regex", Regex: "vscode"}},
		},
		Items: []EvalItem{
			{
				ID:               "1",
				Item:             ItemSummary{Key: "github.com", Source: "web"},
				Mode:             "uncategorized",
				Difficulty:       "common",
				ExpectedAction:   "add",
				ExpectedCategory: []string{"Work", "Coding"},
			},
		},
	}
	raw, err := json.Marshal(ds)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(dsPath, raw, 0o644); err != nil {
		t.Fatal(err)
	}

	loaded, err := LoadEvalDataset(dsPath)
	if err != nil {
		t.Fatalf("LoadEvalDataset failed: %v", err)
	}
	if loaded.Name != "test" || len(loaded.Items) != 1 {
		t.Fatalf("unexpected dataset: %+v", loaded)
	}

	reportPath := filepath.Join(dir, "nested", "report.json")
	report := EvalReport{Metrics: EvalMetrics{Model: "m1", TotalItems: 1}}
	if err := SaveEvalReport(reportPath, report); err != nil {
		t.Fatalf("SaveEvalReport failed: %v", err)
	}
	data, err := os.ReadFile(reportPath)
	if err != nil {
		t.Fatalf("reading saved report: %v", err)
	}
	var decoded EvalReport
	if err := json.Unmarshal(data, &decoded); err != nil {
		t.Fatalf("decoding saved report: %v", err)
	}
	if decoded.Metrics.Model != "m1" || decoded.Metrics.TotalItems != 1 {
		t.Fatalf("unexpected saved report: %+v", decoded)
	}
}

func TestRunEvalScoringAndDifficulty(t *testing.T) {
	ds := EvalDataset{
		Name: "scoring",
		Categories: []AwClass{
			{Name: []string{"Work", "Coding"}},
			{Name: []string{"Work", "Docs"}},
			{Name: []string{"Media", "Video"}},
		},
		Items: []EvalItem{
			{
				ID:               "exact",
				Item:             ItemSummary{Key: "github.com", Source: "web"},
				Mode:             "uncategorized",
				Difficulty:       "common",
				ExpectedAction:   "add",
				ExpectedCategory: []string{"Work", "Coding"},
				MustMatch:        []string{"github.com", "https://github.com/org/repo"},
				MustNotMatch:     []string{"gitlab.com"},
			},
			{
				ID:               "alt",
				Item:             ItemSummary{Key: "notion.so", Source: "web"},
				Mode:             "uncategorized",
				Difficulty:       "niche",
				ExpectedAction:   "add",
				ExpectedCategory: []string{"Work", "Notes"},
				AcceptableAlts:   [][]string{{"Work", "Docs"}},
				MustMatch:        []string{"notion.so"},
			},
			{
				ID:               "toplevel-fp",
				Item:             ItemSummary{Key: "docs.rs", Source: "web"},
				Mode:             "uncategorized",
				Difficulty:       "tricky",
				ExpectedAction:   "add",
				ExpectedCategory: []string{"Work", "Coding"},
				MustMatch:        []string{"docs.rs"},
				MustNotMatch:     []string{"docs.google.com"},
			},
			{
				ID:               "bad-regex",
				Item:             ItemSummary{Key: "crates.io", Source: "web"},
				Mode:             "uncategorized",
				Difficulty:       "tricky",
				ExpectedAction:   "add",
				ExpectedCategory: []string{"Work", "Coding"},
				MustMatch:        []string{"crates.io"},
			},
			{
				ID:               "missing",
				Item:             ItemSummary{Key: "unknown.example", Source: "web"},
				Mode:             "uncategorized",
				Difficulty:       "niche",
				ExpectedAction:   "add",
				ExpectedCategory: []string{"Media", "Video"},
			},
			{
				ID:               "keep",
				Item:             ItemSummary{Key: "youtube.com", Source: "web"},
				Mode:             "full",
				Difficulty:       "common",
				ExpectedAction:   "keep",
				ExpectedCategory: []string{"Media", "Video"},
				MustMatch:        []string{"ignored-for-keep"},
				MustNotMatch:     []string{"ignored-for-keep"},
			},
		},
	}

	eng := &mockEvalEngine{
		proposals: map[string]Proposal{
			"github.com": {
				Key:      "GitHub.com",
				Action:   "add",
				Category: []string{"work", "coding"},
				Regex:    `github\.com`,
			},
			"notion.so": {
				Key:      "notion.so",
				Action:   "add",
				Category: []string{"Work", "Docs"},
				Regex:    `notion\.so`,
			},
			"docs.rs": {
				Key:      "docs.rs",
				Action:   "add",
				Category: []string{"Work", "Docs"},
				Regex:    `docs\.`,
			},
			"crates.io": {
				Key:      "crates.io",
				Action:   "add",
				Category: []string{"Work", "Coding"},
				Regex:    `[unclosed`,
			},
			"youtube.com": {
				Key:      "youtube.com",
				Action:   "keep",
				Category: []string{"Media", "Video"},
				Regex:    "",
			},
		},
	}

	cfg := EngineConfig{
		Model:     "test-model",
		Kind:      "llama-server",
		CtxSize:   2048,
		FlashAttn: "on",
		CacheType: "q8_0",
	}

	report, err := RunEval(context.Background(), eng, ds, cfg, 10)
	if err != nil {
		t.Fatalf("RunEval failed: %v", err)
	}
	if len(report.Results) != 6 {
		t.Fatalf("expected 6 results, got %d", len(report.Results))
	}
	if eng.calls != 3 {
		t.Fatalf("expected 3 calls (uncategorized + 1 missing retry + full), got %d", eng.calls)
	}

	byID := make(map[string]EvalResult, len(report.Results))
	for _, r := range report.Results {
		byID[r.ID] = r
	}

	if r := byID["exact"]; !r.ExactMatch || !r.Acceptable || !r.TopLevelMatch || !r.ActionMatch || !r.RegexValid || !r.MustMatchOK || r.FalsePositive || r.Missing {
		t.Fatalf("unexpected exact result: %+v", r)
	}
	if r := byID["alt"]; r.ExactMatch || !r.Acceptable || !r.TopLevelMatch || !r.MustMatchOK {
		t.Fatalf("unexpected alt result: %+v", r)
	}
	if r := byID["toplevel-fp"]; r.ExactMatch || r.Acceptable || !r.TopLevelMatch || r.FalsePositive || !r.RegexValid || r.ProposedRegex != `\bdocs\.rs\b` {
		t.Fatalf("unexpected toplevel-fp result: %+v", r)
	}
	if r := byID["bad-regex"]; !r.RegexValid || !r.MustMatchOK || r.FalsePositive || r.ProposedRegex != `\bcrates\.io\b` {
		t.Fatalf("unexpected bad-regex result: %+v", r)
	}
	if r := byID["missing"]; !r.Missing || r.ExactMatch || r.RegexValid {
		t.Fatalf("unexpected missing result: %+v", r)
	}
	if r := byID["keep"]; !r.ExactMatch || !r.ActionMatch || !r.RegexValid || !r.MustMatchOK || r.FalsePositive {
		t.Fatalf("unexpected keep result: %+v", r)
	}

	m := report.Metrics
	if m.TotalItems != 6 || m.Batches != 3 {
		t.Fatalf("unexpected totals: %+v", m)
	}
	if m.Model != "test-model" || m.Engine != "llama-server" || m.BatchSize != 10 {
		t.Fatalf("unexpected metadata: %+v", m)
	}

	common := m.ByDifficulty["common"]
	if common.Count != 2 || common.ExactRate != 1.0 || common.FalsePosRate != 0 {
		t.Fatalf("unexpected common stats: %+v", common)
	}
	tricky := m.ByDifficulty["tricky"]
	if tricky.Count != 2 || tricky.FalsePosRate != 0 || tricky.RegexValid != 1.0 {
		t.Fatalf("unexpected tricky stats: %+v", tricky)
	}
	niche := m.ByDifficulty["niche"]
	if niche.Count != 2 || niche.AcceptRate != 0.5 || niche.ExactRate != 0 {
		t.Fatalf("unexpected niche stats: %+v", niche)
	}
}

func TestScoreEvalItemBadRegexAndFP(t *testing.T) {
	fpItem := EvalItem{
		ID:               "fp",
		Item:             ItemSummary{Key: "docs.rs", Source: "web"},
		ExpectedCategory: []string{"Work", "Coding"},
		MustNotMatch:     []string{"docs.google.com"},
	}
	res := scoreEvalItem(fpItem, Proposal{Key: "docs.rs", Action: "assign", Category: []string{"Work", "Docs"}, Regex: `docs\.`}, true)
	if !res.FalsePositive || !res.RegexValid {
		t.Fatalf("expected false positive for overly broad regex, got %+v", res)
	}

	badItem := EvalItem{
		ID:               "bad",
		Item:             ItemSummary{Key: "crates.io", Source: "web"},
		ExpectedCategory: []string{"Work", "Coding"},
	}
	res = scoreEvalItem(badItem, Proposal{Key: "crates.io", Action: "assign", Category: []string{"Work", "Coding"}, Regex: `[unclosed`}, true)
	if res.RegexValid {
		t.Fatalf("expected invalid regex, got %+v", res)
	}
}

func TestFormatEvalMarkdownAndComparison(t *testing.T) {
	r1 := EvalReport{
		Metrics: EvalMetrics{
			Model:          "slow-accurate",
			Engine:         "llama-server",
			BatchSize:      8,
			CtxSize:        2048,
			FlashAttn:      "on",
			CacheType:      "q8_0",
			TotalItems:     10,
			ElapsedSeconds: 75.5,
			ItemsPerSec:    0.13,
			AvgBatchSecs:   37.75,
			Batches:        2,
			ExactRate:      0.8,
			AcceptRate:     0.9,
			TopLevelRate:   1.0,
			ActionRate:     0.9,
			RegexValidRate: 1.0,
			MustMatchRate:  0.9,
			FalsePosRate:   0.1,
			MissingRate:    0.0,
			ByDifficulty: map[string]DifficultyStats{
				"common": {Count: 6, ExactRate: 1.0, AcceptRate: 1.0, TopLevelRate: 1.0, ActionRate: 1.0, RegexValid: 1.0},
				"tricky": {Count: 4, ExactRate: 0.5, AcceptRate: 0.75, TopLevelRate: 1.0, ActionRate: 0.75, RegexValid: 1.0, FalsePosRate: 0.25},
			},
		},
	}
	r2 := EvalReport{
		Metrics: EvalMetrics{
			Model:          "fast-good",
			Engine:         "llama-server",
			BatchSize:      12,
			CtxSize:        2048,
			FlashAttn:      "on",
			CacheType:      "f16",
			ElapsedSeconds: 22.4,
			AcceptRate:     0.9,
			ExactRate:      0.8,
		},
	}
	r3 := EvalReport{
		Metrics: EvalMetrics{
			Model:          "fast-weak",
			Engine:         "ollama",
			BatchSize:      10,
			CtxSize:        2048,
			ElapsedSeconds: 12.0,
			AcceptRate:     0.6,
		},
	}

	md := FormatEvalMarkdown(r1)
	for _, want := range []string{"## Eval Summary", "slow-accurate", "75.50s", "no", "### By Difficulty", "common", "tricky"} {
		if !strings.Contains(md, want) {
			t.Errorf("FormatEvalMarkdown missing %q in:\n%s", want, md)
		}
	}

	cmp := FormatEvalComparison([]EvalReport{r3, r1, r2})
	idxFastGood := strings.Index(cmp, "fast-good")
	idxSlowAcc := strings.Index(cmp, "slow-accurate")
	idxFastWeak := strings.Index(cmp, "fast-weak")
	if idxFastGood == -1 || idxSlowAcc == -1 || idxFastWeak == -1 {
		t.Fatalf("missing rows in comparison:\n%s", cmp)
	}
	if !(idxFastGood < idxSlowAcc && idxSlowAcc < idxFastWeak) {
		t.Fatalf("unexpected sort order in comparison:\n%s", cmp)
	}
	if !strings.Contains(cmp, "yes") || !strings.Contains(cmp, "no") {
		t.Fatalf("expected <= 60s indicator in comparison:\n%s", cmp)
	}
}
