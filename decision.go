package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"sort"
	"strings"
	"time"
)

type DecisionResult struct {
	Key        string             `json:"key"`
	Category   []string           `json:"category"`
	Confidence float64            `json:"confidence"`
	Margin     float64            `json:"margin"`
	Top1Prob   float64            `json:"top1_prob"`
	Top2Prob   float64            `json:"top2_prob"`
	Scores     map[string]float64 `json:"scores,omitempty"`
}

type DecisionThresholdRow struct {
	MinConf      float64 `json:"min_conf"`
	MinMargin    float64 `json:"min_margin"`
	Accepted     int     `json:"accepted"`
	Total        int     `json:"total"`
	Coverage     float64 `json:"coverage"`
	ExactPrec    float64 `json:"exact_precision"`
	AcceptPrec   float64 `json:"accept_precision"`
	TopLevelPrec float64 `json:"top_level_precision"`
	Escalated    int     `json:"escalated"`
	EscalateRate float64 `json:"escalate_rate"`
}

type systemOneRequest struct {
	Model     string                       `json:"model,omitempty"`
	State     string                       `json:"state"`
	Questions map[string]systemOneQuestion `json:"questions"`
}

type systemOneQuestion struct {
	Type         string            `json:"type"`
	Instructions string            `json:"instructions"`
	Criteria     map[string]string `json:"criteria"`
}

type systemOneResponse struct {
	Model   string                     `json:"model"`
	Answers map[string]systemOneAnswer `json:"answers"`
}

type systemOneAnswer struct {
	Type          string             `json:"type"`
	Choice        string             `json:"choice"`
	Probabilities map[string]float64 `json:"probabilities"`
	Confidence    float64            `json:"confidence"`
}

func (e *LlamaServerEngine) BaseURL() string {
	return e.cfg.BaseURL
}

func formatDecisionState(item ItemSummary) string {
	var b strings.Builder
	fmt.Fprintf(&b, "source: %s\nkey: %s\n", item.Source, item.Key)
	if len(item.SampleTitles) > 0 {
		fmt.Fprintf(&b, "titles: %s\n", strings.Join(item.SampleTitles, " | "))
	}
	if len(item.Category) > 0 {
		fmt.Fprintf(&b, "current_category: %s\n", strings.Join(item.Category, " > "))
	}
	return strings.TrimSpace(b.String())
}

func buildCategoryCriteria(categories [][]string) (map[string]string, map[string][]string) {
	criteria := make(map[string]string, len(categories))
	lookup := make(map[string][]string, len(categories))
	for _, cat := range categories {
		if len(cat) == 0 {
			continue
		}
		label := strings.Join(cat, " > ")
		criteria[label] = label
		cp := make([]string, len(cat))
		copy(cp, cat)
		lookup[label] = cp
	}
	return criteria, lookup
}

func ClassifyWithSystemOne(ctx context.Context, client *http.Client, baseURL, model string, item ItemSummary, categories [][]string) (DecisionResult, error) {
	criteria, lookup := buildCategoryCriteria(categories)
	reqBody := systemOneRequest{
		Model: model,
		State: formatDecisionState(item),
		Questions: map[string]systemOneQuestion{
			"category": {
				Type:         "choice",
				Instructions: "Choose the single best ActivityWatch category for this app or website activity.",
				Criteria:     criteria,
			},
		},
	}
	payload, err := json.Marshal(reqBody)
	if err != nil {
		return DecisionResult{}, err
	}

	url := strings.TrimRight(baseURL, "/") + "/v1/systemone"
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(payload))
	if err != nil {
		return DecisionResult{}, err
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := client.Do(req)
	if err != nil {
		return DecisionResult{}, fmt.Errorf("systemone request: %w", err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return DecisionResult{}, err
	}
	if resp.StatusCode != http.StatusOK {
		return DecisionResult{}, fmt.Errorf("systemone HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(body)))
	}

	var parsed systemOneResponse
	if err := json.Unmarshal(body, &parsed); err != nil {
		return DecisionResult{}, fmt.Errorf("decode systemone response: %w", err)
	}
	ans, ok := parsed.Answers["category"]
	if !ok || ans.Choice == "" {
		return DecisionResult{}, fmt.Errorf("systemone missing category answer for %q", item.Key)
	}

	probs := make([]float64, 0, len(ans.Probabilities))
	for _, p := range ans.Probabilities {
		probs = append(probs, p)
	}
	sort.Slice(probs, func(i, j int) bool { return probs[i] > probs[j] })

	var top1, top2 float64
	if len(probs) > 0 {
		top1 = probs[0]
	}
	if len(probs) > 1 {
		top2 = probs[1]
	}
	conf := ans.Confidence
	if conf <= 0 {
		conf = top1
	}

	cat := lookup[ans.Choice]
	if len(cat) == 0 {
		cat = splitCategoryPath(ans.Choice)
	}
	return DecisionResult{
		Key:        item.Key,
		Category:   cat,
		Confidence: conf,
		Margin:     top1 - top2,
		Top1Prob:   top1,
		Top2Prob:   top2,
		Scores:     ans.Probabilities,
	}, nil
}

func ShouldAcceptDecision(res DecisionResult, minConf, minMargin float64) bool {
	return res.Confidence >= minConf && res.Margin >= minMargin
}

func FilterClosedSetItems(items []EvalItem, categories [][]string) []EvalItem {
	valid := make(map[string]bool, len(categories))
	for _, cat := range categories {
		if len(cat) > 0 {
			valid[strings.ToLower(strings.Join(cat, "\x00"))] = true
		}
	}
	out := make([]EvalItem, 0, len(items))
	for _, it := range items {
		if strings.EqualFold(it.ExpectedAction, "new_category") {
			continue
		}
		key := strings.ToLower(strings.Join(it.ExpectedCategory, "\x00"))
		if !valid[key] {
			continue
		}
		out = append(out, it)
	}
	return out
}

func RunDecisionEval(ctx context.Context, client *http.Client, baseURL, model string, ds EvalDataset, cfg EngineConfig) (EvalReport, []DecisionResult, []DecisionThresholdRow, error) {
	categories := extractCategoryPaths(ds.Categories)
	closed := FilterClosedSetItems(ds.Items, categories)
	if len(closed) == 0 {
		return EvalReport{}, nil, nil, fmt.Errorf("no closed-set items found in dataset")
	}

	decisions := make([]DecisionResult, 0, len(closed))
	results := make([]EvalResult, 0, len(closed))
	start := time.Now()

	for i, expected := range closed {
		dec, err := ClassifyWithSystemOne(ctx, client, baseURL, model, expected.Item, categories)
		if err != nil {
			return EvalReport{}, nil, nil, fmt.Errorf("item %d (%s): %w", i+1, expected.Item.Key, err)
		}
		decisions = append(decisions, dec)

		action := "assign"
		if normalizeMode(expected.Mode) == "full" {
			if len(expected.Item.Category) > 0 && categoryEqual(dec.Category, expected.Item.Category) {
				action = "keep"
			} else {
				action = "reclassify"
			}
		}
		prop := Proposal{
			Key:      expected.Item.Key,
			Action:   action,
			Category: dec.Category,
			Regex:    BuildDeterministicRegex(expected.Item.Key, expected.Item.Source),
		}
		results = append(results, scoreEvalItem(expected, prop, true))

		if (i+1)%50 == 0 || i+1 == len(closed) {
			el := time.Since(start).Seconds()
			fmt.Printf("[decision] %d/%d items | el %.1fs | %.2f items/s\n", i+1, len(closed), el, float64(i+1)/el)
		}
	}

	elapsed := time.Since(start).Seconds()
	metrics := computeEvalMetrics(cfg, 1, results, elapsed, len(closed))
	report := EvalReport{Metrics: metrics, Results: results}
	sweep := ComputeDecisionThresholdSweep(decisions, results)
	return report, decisions, sweep, nil
}

func ComputeDecisionThresholdSweep(decisions []DecisionResult, results []EvalResult) []DecisionThresholdRow {
	confs := []float64{0.50, 0.65, 0.75, 0.85, 0.90}
	margins := []float64{0.10, 0.20, 0.30}
	rows := make([]DecisionThresholdRow, 0, len(confs)*len(margins))
	total := len(results)
	if total == 0 || len(decisions) != total {
		return rows
	}

	for _, minConf := range confs {
		for _, minMargin := range margins {
			var acc, exact, accept, top int
			for i, d := range decisions {
				if !ShouldAcceptDecision(d, minConf, minMargin) {
					continue
				}
				acc++
				if results[i].ExactMatch {
					exact++
				}
				if results[i].Acceptable {
					accept++
				}
				if results[i].TopLevelMatch {
					top++
				}
			}
			row := DecisionThresholdRow{
				MinConf:      minConf,
				MinMargin:    minMargin,
				Accepted:     acc,
				Total:        total,
				Coverage:     float64(acc) / float64(total),
				Escalated:    total - acc,
				EscalateRate: float64(total-acc) / float64(total),
			}
			if acc > 0 {
				row.ExactPrec = float64(exact) / float64(acc)
				row.AcceptPrec = float64(accept) / float64(acc)
				row.TopLevelPrec = float64(top) / float64(acc)
			}
			rows = append(rows, row)
		}
	}
	return rows
}

func FormatDecisionSweepMarkdown(rows []DecisionThresholdRow) string {
	var b strings.Builder
	b.WriteString("\n### Decision Threshold Sweep (Tier 1 Auto-Accept vs Tier 2 Escalate)\n\n")
	b.WriteString("| Min Conf | Min Margin | Auto-Accept | Coverage | Exact Prec | Accept Prec | Top-Level Prec | Escalated |\n")
	b.WriteString("|---:|---:|---:|---:|---:|---:|---:|---:|\n")
	for _, r := range rows {
		fmt.Fprintf(&b, "| %.2f | %.2f | %d/%d | %.1f%% | %.1f%% | %.1f%% | %.1f%% | %d (%.1f%%) |\n",
			r.MinConf, r.MinMargin, r.Accepted, r.Total, r.Coverage*100,
			r.ExactPrec*100, r.AcceptPrec*100, r.TopLevelPrec*100, r.Escalated, r.EscalateRate*100)
	}
	return b.String()
}

type HybridStats struct {
	Tier1Accepted int     `json:"tier1_accepted"`
	Tier2Handled  int     `json:"tier2_handled"`
	Tier1Seconds  float64 `json:"tier1_seconds"`
	Tier2Seconds  float64 `json:"tier2_seconds"`
	TotalSeconds  float64 `json:"total_seconds"`
	MinConf       float64 `json:"min_conf"`
	MinMargin     float64 `json:"min_margin"`
}

func PartitionByDecision(items []EvalItem, decisions []DecisionResult, minConf, minMargin float64) (accepted map[string]Proposal, escalated []EvalItem) {
	accepted = make(map[string]Proposal, len(items))
	for i, expected := range items {
		d := decisions[i]
		if !ShouldAcceptDecision(d, minConf, minMargin) || strings.EqualFold(expected.ExpectedAction, "new_category") {
			escalated = append(escalated, expected)
			continue
		}
		action := "assign"
		if normalizeMode(expected.Mode) == "full" {
			if len(expected.Item.Category) > 0 && categoryEqual(d.Category, expected.Item.Category) {
				action = "keep"
			} else {
				action = "reclassify"
			}
		}
		accepted[normalizeKey(expected.Item.Key)] = Proposal{
			Key:      expected.Item.Key,
			Action:   action,
			Category: d.Category,
			Regex:    BuildDeterministicRegex(expected.Item.Key, expected.Item.Source),
			Reason:   fmt.Sprintf("tier1 conf=%.2f margin=%.2f", d.Confidence, d.Margin),
		}
	}
	return accepted, escalated
}

func RunHybridEval(ctx context.Context, t1Cfg, t2Cfg EngineConfig, ds EvalDataset, batchSize int, minConf, minMargin float64) (EvalReport, HybridStats, error) {
	var stats HybridStats
	stats.MinConf = minConf
	stats.MinMargin = minMargin
	categories := extractCategoryPaths(ds.Categories)
	totalStart := time.Now()

	t1Start := time.Now()
	t1Cfg.ExtraArgs = append(append([]string(nil), t1Cfg.ExtraArgs...), "-b", "2048", "-ub", "2048")
	t1Eng, err := NewEngine(t1Cfg)
	if err != nil {
		return EvalReport{}, stats, fmt.Errorf("init tier1: %w", err)
	}
	if err := t1Eng.Start(ctx); err != nil {
		return EvalReport{}, stats, fmt.Errorf("start tier1: %w", err)
	}
	t1LS, ok := t1Eng.(*LlamaServerEngine)
	if !ok {
		_ = t1Eng.Close()
		return EvalReport{}, stats, fmt.Errorf("hybrid tier1 requires llama-server engine")
	}

	client := &http.Client{Timeout: 2 * time.Minute}
	decisions := make([]DecisionResult, len(ds.Items))
	for i, expected := range ds.Items {
		dec, err := ClassifyWithSystemOne(ctx, client, t1LS.BaseURL(), t1Cfg.Model, expected.Item, categories)
		if err != nil {
			_ = t1Eng.Close()
			return EvalReport{}, stats, fmt.Errorf("tier1 item %d (%s): %w", i+1, expected.Item.Key, err)
		}
		decisions[i] = dec
		if (i+1)%50 == 0 || i+1 == len(ds.Items) {
			fmt.Printf("[hybrid-t1] %d/%d items | el %.1fs\n", i+1, len(ds.Items), time.Since(t1Start).Seconds())
		}
	}
	if err := t1Eng.Close(); err != nil {
		return EvalReport{}, stats, fmt.Errorf("close tier1: %w", err)
	}
	stats.Tier1Seconds = time.Since(t1Start).Seconds()

	accepted, escalated := PartitionByDecision(ds.Items, decisions, minConf, minMargin)
	stats.Tier1Accepted = len(accepted)
	stats.Tier2Handled = len(escalated)
	fmt.Printf("[hybrid] Tier 1 unloaded in %.1fs | auto-accepted=%d | escalated=%d\n",
		stats.Tier1Seconds, stats.Tier1Accepted, stats.Tier2Handled)

	t2Proposals := make(map[string]Proposal, len(escalated))
	totalBatches := len(ds.Items)
	if len(escalated) > 0 {
		t2Start := time.Now()
		t2Eng, err := NewEngine(t2Cfg)
		if err != nil {
			return EvalReport{}, stats, fmt.Errorf("init tier2: %w", err)
		}
		if err := t2Eng.Start(ctx); err != nil {
			return EvalReport{}, stats, fmt.Errorf("start tier2: %w", err)
		}
		grouped := make(map[string][]EvalItem)
		for _, it := range escalated {
			m := normalizeMode(it.Mode)
			grouped[m] = append(grouped[m], it)
		}
		for _, mode := range orderedModes(grouped) {
			group := grouped[mode]
			items := make([]ItemSummary, len(group))
			for i, gi := range group {
				items[i] = gi.Item
			}
			props, batches, err := RunBatches(ctx, t2Eng, mode, categories, items, batchSize, t2Cfg.Explain)
			if err != nil {
				_ = t2Eng.Close()
				return EvalReport{}, stats, fmt.Errorf("tier2 mode %s: %w", mode, err)
			}
			totalBatches += batches
			for _, p := range props {
				if k := normalizeKey(p.Key); k != "" {
					t2Proposals[k] = p
				}
			}
		}
		if err := t2Eng.Close(); err != nil {
			return EvalReport{}, stats, fmt.Errorf("close tier2: %w", err)
		}
		stats.Tier2Seconds = time.Since(t2Start).Seconds()
	}

	results := make([]EvalResult, 0, len(ds.Items))
	for _, expected := range ds.Items {
		k := normalizeKey(expected.Item.Key)
		if p, ok := accepted[k]; ok {
			results = append(results, scoreEvalItem(expected, p, true))
			continue
		}
		p, ok := t2Proposals[k]
		results = append(results, scoreEvalItem(expected, p, ok))
	}
	stats.TotalSeconds = time.Since(totalStart).Seconds()
	metrics := computeEvalMetrics(t2Cfg, batchSize, results, stats.TotalSeconds, totalBatches)
	return EvalReport{Metrics: metrics, Results: results}, stats, nil
}
