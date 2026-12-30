package main

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"
)

func LoadEvalDataset(path string) (EvalDataset, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return EvalDataset{}, fmt.Errorf("read eval dataset: %w", err)
	}
	var ds EvalDataset
	if err := json.Unmarshal(data, &ds); err != nil {
		return EvalDataset{}, fmt.Errorf("parse eval dataset: %w", err)
	}
	return ds, nil
}

func RunEval(ctx context.Context, eng Engine, dataset EvalDataset, cfg EngineConfig, batchSize int) (EvalReport, error) {
	if batchSize <= 0 {
		batchSize = 10
	}

	categories := extractCategoryPaths(dataset.Categories)
	grouped := make(map[string][]EvalItem)
	for _, it := range dataset.Items {
		mode := normalizeMode(it.Mode)
		grouped[mode] = append(grouped[mode], it)
	}

	modes := orderedModes(grouped)
	proposalsByMode := make(map[string]map[string]Proposal, len(modes))

	start := time.Now()
	totalBatches := 0
	for _, mode := range modes {
		group := grouped[mode]
		items := make([]ItemSummary, len(group))
		for i, gi := range group {
			items[i] = gi.Item
		}
		proposals, batches, err := RunBatches(ctx, eng, mode, categories, items, batchSize, cfg.Explain)
		if err != nil {
			return EvalReport{}, fmt.Errorf("eval mode %s: %w", mode, err)
		}
		totalBatches += batches
		byKey := make(map[string]Proposal, len(proposals))
		for _, p := range proposals {
			k := normalizeKey(p.Key)
			if k == "" {
				continue
			}
			byKey[k] = p
		}
		proposalsByMode[mode] = byKey
	}
	elapsed := time.Since(start).Seconds()

	results := make([]EvalResult, 0, len(dataset.Items))
	for _, expected := range dataset.Items {
		mode := normalizeMode(expected.Mode)
		actual, ok := proposalsByMode[mode][normalizeKey(expected.Item.Key)]
		results = append(results, scoreEvalItem(expected, actual, ok))
	}

	metrics := computeEvalMetrics(cfg, batchSize, results, elapsed, totalBatches)
	return EvalReport{
		Metrics: metrics,
		Results: results,
	}, nil
}

func SaveEvalReport(path string, report EvalReport) error {
	if dir := filepath.Dir(path); dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return fmt.Errorf("create report dir: %w", err)
		}
	}
	data, err := json.MarshalIndent(report, "", "  ")
	if err != nil {
		return fmt.Errorf("marshal eval report: %w", err)
	}
	data = append(data, '\n')
	if err := os.WriteFile(path, data, 0o644); err != nil {
		return fmt.Errorf("write eval report: %w", err)
	}
	return nil
}

func FormatEvalMarkdown(report EvalReport) string {
	m := report.Metrics
	var b strings.Builder

	fmt.Fprintf(&b, "## Eval Summary\n\n")
	if m.Model != "" || m.Engine != "" {
		fmt.Fprintf(&b, "- **Model:** `%s` | **Engine:** `%s` | **Batch:** `%d` | **Ctx:** `%d` | **FA:** `%s` | **Cache:** `%s`\n",
			m.Model, m.Engine, m.BatchSize, m.CtxSize, m.FlashAttn, m.CacheType)
	}
	target := "no"
	if m.ElapsedSeconds <= 60 {
		target = "yes"
	}
	fmt.Fprintf(&b, "- **Elapsed:** `%.2fs` (`<= 60s`: %s) | **Items/s:** `%.2f` | **Avg batch:** `%.2fs` | **Batches:** `%d`\n\n",
		m.ElapsedSeconds, target, m.ItemsPerSec, m.AvgBatchSecs, m.Batches)

	b.WriteString("| Metric | Value |\n")
	b.WriteString("|---|---:|\n")
	fmt.Fprintf(&b, "| Total items | %d |\n", m.TotalItems)
	fmt.Fprintf(&b, "| Exact match | %.1f%% |\n", m.ExactRate*100)
	fmt.Fprintf(&b, "| Acceptable | %.1f%% |\n", m.AcceptRate*100)
	fmt.Fprintf(&b, "| Top-level match | %.1f%% |\n", m.TopLevelRate*100)
	fmt.Fprintf(&b, "| Action match | %.1f%% |\n", m.ActionRate*100)
	fmt.Fprintf(&b, "| Regex valid | %.1f%% |\n", m.RegexValidRate*100)
	fmt.Fprintf(&b, "| Must-match OK | %.1f%% |\n", m.MustMatchRate*100)
	fmt.Fprintf(&b, "| False positive | %.1f%% |\n", m.FalsePosRate*100)
	fmt.Fprintf(&b, "| Missing | %.1f%% |\n", m.MissingRate*100)

	if len(m.ByDifficulty) > 0 {
		b.WriteString("\n### By Difficulty\n\n")
		b.WriteString("| Difficulty | Count | Exact | Accept | Top-Level | Action | Regex Valid | FP |\n")
		b.WriteString("|---|---:|---:|---:|---:|---:|---:|---:|\n")
		for _, diff := range orderedDifficulties(m.ByDifficulty) {
			ds := m.ByDifficulty[diff]
			fmt.Fprintf(&b, "| %s | %d | %.1f%% | %.1f%% | %.1f%% | %.1f%% | %.1f%% | %.1f%% |\n",
				diff, ds.Count, ds.ExactRate*100, ds.AcceptRate*100, ds.TopLevelRate*100, ds.ActionRate*100, ds.RegexValid*100, ds.FalsePosRate*100)
		}
	}

	return b.String()
}

func FormatEvalComparison(reports []EvalReport) string {
	sorted := make([]EvalReport, len(reports))
	copy(sorted, reports)

	sort.SliceStable(sorted, func(i, j int) bool {
		a, b := sorted[i].Metrics, sorted[j].Metrics
		if a.AcceptRate != b.AcceptRate {
			return a.AcceptRate > b.AcceptRate
		}
		if a.ExactRate != b.ExactRate {
			return a.ExactRate > b.ExactRate
		}
		return a.ElapsedSeconds < b.ElapsedSeconds
	})

	var b strings.Builder
	b.WriteString("| Model | Engine | Batch | Ctx | FA | Cache | Exact | Accept | Top-Level | Regex | FP | Elapsed | Items/s | <= 60s |\n")
	b.WriteString("|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|\n")
	for _, r := range sorted {
		m := r.Metrics
		meets := "no"
		if m.ElapsedSeconds <= 60 {
			meets = "yes"
		}
		fmt.Fprintf(&b, "| %s | %s | %d | %d | %s | %s | %.1f%% | %.1f%% | %.1f%% | %.1f%% | %.1f%% | %.2fs | %.2f | %s |\n",
			m.Model, m.Engine, m.BatchSize, m.CtxSize, m.FlashAttn, m.CacheType,
			m.ExactRate*100, m.AcceptRate*100, m.TopLevelRate*100, m.RegexValidRate*100, m.FalsePosRate*100,
			m.ElapsedSeconds, m.ItemsPerSec, meets)
	}
	return b.String()
}

func scoreEvalItem(expected EvalItem, actual Proposal, found bool) EvalResult {
	res := EvalResult{
		ID:             expected.ID,
		Key:            expected.Item.Key,
		Difficulty:     expected.Difficulty,
		Mode:           normalizeMode(expected.Mode),
		ExpectedAction: expected.ExpectedAction,
		ExpectedCat:    expected.ExpectedCategory,
	}
	if !found {
		res.Missing = true
		return res
	}

	res.ActualAction = actual.Action
	res.ActualCat = actual.Category
	res.ProposedRegex = actual.Regex
	res.ActionMatch = strings.EqualFold(strings.TrimSpace(actual.Action), strings.TrimSpace(expected.ExpectedAction))
	res.ExactMatch = categoryEqual(actual.Category, expected.ExpectedCategory)
	res.Acceptable = res.ExactMatch
	if !res.Acceptable {
		for _, alt := range expected.AcceptableAlts {
			if categoryEqual(actual.Category, alt) {
				res.Acceptable = true
				break
			}
		}
	}
	res.TopLevelMatch = matchesTopLevel(actual.Category, expected.ExpectedCategory, expected.AcceptableAlts)

	if strings.EqualFold(strings.TrimSpace(actual.Action), "keep") {
		res.RegexValid = true
		res.MustMatchOK = true
		res.FalsePositive = false
		return res
	}

	pattern := strings.TrimSpace(actual.Regex)
	var re *regexp.Regexp
	if pattern != "" {
		compiled, err := regexp.Compile("(?i)" + pattern)
		if err == nil {
			re = compiled
			res.RegexValid = true
		}
	}

	if len(expected.MustMatch) == 0 {
		res.MustMatchOK = true
	} else if re != nil {
		allMatch := true
		for _, s := range expected.MustMatch {
			if !re.MatchString(s) {
				allMatch = false
				break
			}
		}
		res.MustMatchOK = allMatch
	}

	if re != nil {
		for _, s := range expected.MustNotMatch {
			if re.MatchString(s) {
				res.FalsePositive = true
				break
			}
		}
	}

	return res
}

func computeEvalMetrics(cfg EngineConfig, batchSize int, results []EvalResult, elapsed float64, batches int) EvalMetrics {
	total := len(results)
	m := EvalMetrics{
		Model:          cfg.Model,
		Engine:         cfg.Kind,
		BatchSize:      batchSize,
		CtxSize:        cfg.CtxSize,
		FlashAttn:      cfg.FlashAttn,
		CacheType:      cfg.CacheType,
		Explain:        normalizeExplainMode(cfg.Explain),
		TotalItems:     total,
		ElapsedSeconds: elapsed,
		Batches:        batches,
		ByDifficulty:   make(map[string]DifficultyStats),
	}
	if elapsed > 0 && total > 0 {
		m.ItemsPerSec = float64(total) / elapsed
	}
	if batches > 0 {
		m.AvgBatchSecs = elapsed / float64(batches)
	}
	if total == 0 {
		return m
	}

	var exact, accept, topLevel, action, regexValid, mustMatch, falsePos, missing int
	type diffAcc struct {
		count, exact, accept, topLevel, action, regexValid, falsePos int
	}
	diffs := make(map[string]*diffAcc)

	for _, r := range results {
		if r.ExactMatch {
			exact++
		}
		if r.Acceptable {
			accept++
		}
		if r.TopLevelMatch {
			topLevel++
		}
		if r.ActionMatch {
			action++
		}
		if r.RegexValid {
			regexValid++
		}
		if r.MustMatchOK {
			mustMatch++
		}
		if r.FalsePositive {
			falsePos++
		}
		if r.Missing {
			missing++
		}

		d := diffs[r.Difficulty]
		if d == nil {
			d = &diffAcc{}
			diffs[r.Difficulty] = d
		}
		d.count++
		if r.ExactMatch {
			d.exact++
		}
		if r.Acceptable {
			d.accept++
		}
		if r.TopLevelMatch {
			d.topLevel++
		}
		if r.ActionMatch {
			d.action++
		}
		if r.RegexValid {
			d.regexValid++
		}
		if r.FalsePositive {
			d.falsePos++
		}
	}

	ft := float64(total)
	m.ExactRate = float64(exact) / ft
	m.AcceptRate = float64(accept) / ft
	m.TopLevelRate = float64(topLevel) / ft
	m.ActionRate = float64(action) / ft
	m.RegexValidRate = float64(regexValid) / ft
	m.MustMatchRate = float64(mustMatch) / ft
	m.FalsePosRate = float64(falsePos) / ft
	m.MissingRate = float64(missing) / ft

	for k, d := range diffs {
		fc := float64(d.count)
		m.ByDifficulty[k] = DifficultyStats{
			Count:        d.count,
			ExactRate:    float64(d.exact) / fc,
			AcceptRate:   float64(d.accept) / fc,
			TopLevelRate: float64(d.topLevel) / fc,
			ActionRate:   float64(d.action) / fc,
			RegexValid:   float64(d.regexValid) / fc,
			FalsePosRate: float64(d.falsePos) / fc,
		}
	}
	return m
}

func extractCategoryPaths(classes []AwClass) [][]string {
	seen := make(map[string]bool, len(classes))
	paths := make([][]string, 0, len(classes))
	for _, c := range classes {
		if len(c.Name) == 0 {
			continue
		}
		key := strings.ToLower(strings.Join(c.Name, "\x00"))
		if seen[key] {
			continue
		}
		seen[key] = true
		cp := make([]string, len(c.Name))
		copy(cp, c.Name)
		paths = append(paths, cp)
	}
	return paths
}

func categoryEqual(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if !strings.EqualFold(strings.TrimSpace(a[i]), strings.TrimSpace(b[i])) {
			return false
		}
	}
	return true
}

func matchesTopLevel(actual, expected []string, alts [][]string) bool {
	if len(actual) == 0 {
		return false
	}
	a0 := strings.TrimSpace(actual[0])
	if len(expected) > 0 && strings.EqualFold(a0, strings.TrimSpace(expected[0])) {
		return true
	}
	for _, alt := range alts {
		if len(alt) > 0 && strings.EqualFold(a0, strings.TrimSpace(alt[0])) {
			return true
		}
	}
	return false
}

func normalizeKey(s string) string {
	return strings.ToLower(strings.TrimSpace(s))
}

func normalizeMode(mode string) string {
	m := strings.ToLower(strings.TrimSpace(mode))
	if m == "" {
		return "uncategorized"
	}
	return m
}

func orderedModes(grouped map[string][]EvalItem) []string {
	pref := []string{"uncategorized", "full"}
	seen := make(map[string]bool, len(grouped))
	var out []string
	for _, p := range pref {
		if len(grouped[p]) > 0 {
			out = append(out, p)
			seen[p] = true
		}
	}
	var rest []string
	for k := range grouped {
		if !seen[k] {
			rest = append(rest, k)
		}
	}
	sort.Strings(rest)
	return append(out, rest...)
}

func orderedDifficulties(diffs map[string]DifficultyStats) []string {
	pref := []string{"common", "niche", "tricky"}
	seen := make(map[string]bool, len(diffs))
	var out []string
	for _, p := range pref {
		if _, ok := diffs[p]; ok {
			out = append(out, p)
			seen[p] = true
		}
	}
	var rest []string
	for k := range diffs {
		if !seen[k] {
			rest = append(rest, k)
		}
	}
	sort.Strings(rest)
	return append(out, rest...)
}
