package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"
)

func main() {
	awURL := flag.String("aw-url", "http://localhost:5600", "ActivityWatch server URL")
	mode := flag.String("mode", "uncategorized", "Audit mode: uncategorized or full")
	minMinutes := flag.Float64("min-minutes", 5, "Minimum total minutes for an item to be sent to the LLM")
	batchSize := flag.Int("batch-size", 12, "Items per LLM JSON-schema batch")
	limit := flag.Int("limit", -1, "Max events per ActivityWatch bucket (-1 for all)")
	concurrency := flag.Int("concurrency", 4, "Concurrent ActivityWatch bucket fetches")

	engineKind := flag.String("engine", "llama-server", "LLM engine: llama-server or ollama")
	model := flag.String("model", "unsloth/Qwen3.5-2B-GGUF:Q4_K_M", "HF repo:quant (llama-server) or model tag (ollama)")
	hfRepo := flag.String("hf-repo", "", "Explicit Hugging Face repo")
	hfFile := flag.String("hf-file", "", "Explicit Hugging Face GGUF file")
	modelPath := flag.String("model-path", "", "Local GGUF path override")
	hfToken := flag.String("hf-token", os.Getenv("HF_TOKEN"), "Hugging Face token for gated repos")
	llamaBin := flag.String("llama-bin", "", "Path to llama-server binary")
	cacheDir := flag.String("cache-dir", "", "Project-local cache dir for auto-installed llama-server")
	noAutoInstall := flag.Bool("no-auto-install", false, "Disable automatic llama-server binary install")
	baseURL := flag.String("base-url", "", "Reuse an already-running llama-server base URL")
	ctxSize := flag.Int("ctx", 2048, "Context window size")
	ngl := flag.Int("ngl", 99, "GPU layers to offload")
	flashAttn := flag.String("flash-attn", "on", "Flash attention mode (on/off/auto)")
	cacheType := flag.String("cache-type", "q4_0", "KV cache quantization type (q4_0, q8_0, f16)")
	explain := flag.String("explain", "none", "Include reason field in LLM output: none, before, or after")
	reasoning := flag.String("reasoning", "", "llama-server --reasoning mode: on, off, or auto")
	reasoningBudget := flag.Int("reasoning-budget", -1, "llama-server --reasoning-budget token limit (0 for immediate end)")
	chatTemplateKwargs := flag.String("chat-template-kwargs", "", "llama-server --chat-template-kwargs JSON string")
	ollamaURL := flag.String("ollama-url", "http://127.0.0.1:11434", "Ollama API URL")

	backupDir := flag.String("backup-dir", ".", "Directory for timestamped AW class backups")
	apply := flag.Bool("apply", false, "Apply proposed rules to ActivityWatch (writes backup first)")
	asJSON := flag.Bool("json", false, "Print machine-readable JSON output")

	runEvalMode := flag.Bool("eval", false, "Run ground-truth benchmark dataset instead of ActivityWatch")
	evalDatasetPath := flag.String("eval-dataset", "testdata/benchmark_dataset.json", "Benchmark dataset JSON path")
	evalOut := flag.String("eval-out", "", "Save benchmark EvalReport JSON to path")
	decisionModel := flag.String("decision-model", "", "HF repo for /v1/systemone decision model evaluation")
	decisionFile := flag.String("decision-file", "", "Optional explicit GGUF file in --decision-model repo")
	decisionConf := flag.Float64("decision-conf", 0.80, "Minimum confidence to auto-accept decision model output")
	decisionMargin := flag.Float64("decision-margin", 0.15, "Minimum top1-top2 probability margin to auto-accept")
	hybrid := flag.Bool("hybrid", false, "Run sequential Tier 1 decision model then Tier 2 LLM on escalated items")
	fallbackUncatPct := flag.Float64("fallback-uncat-pct", 0.30, "Escalate batch to Tier 2 LLM if uncertain rate exceeds this")
	comparePaths := flag.String("compare", "", "Comma-separated eval report JSON paths to compare")
	flag.Parse()

	_ = fallbackUncatPct

	hasReasoningBudget := false
	flag.Visit(func(f *flag.Flag) {
		if f.Name == "reasoning-budget" {
			hasReasoningBudget = true
		}
	})

	if *comparePaths != "" {
		if err := runCompare(*comparePaths); err != nil {
			fatalf("compare failed: %v", err)
		}
		return
	}

	if *mode != "uncategorized" && *mode != "full" {
		fatalf("invalid --mode %q (expected uncategorized or full)", *mode)
	}
	if *explain != "none" && *explain != "before" && *explain != "after" {
		fatalf("invalid --explain %q (expected none, before, or after)", *explain)
	}
	if *reasoning != "" && *reasoning != "on" && *reasoning != "off" && *reasoning != "auto" {
		fatalf("invalid --reasoning %q (expected on, off, or auto)", *reasoning)
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	cfg := EngineConfig{
		Kind:        *engineKind,
		Model:       *model,
		HFRepo:      *hfRepo,
		HFFile:      *hfFile,
		ModelPath:   *modelPath,
		HFToken:     *hfToken,
		LlamaBin:    *llamaBin,
		CacheDir:    *cacheDir,
		AutoInstall: !*noAutoInstall,
		BaseURL:     *baseURL,
		CtxSize:     *ctxSize,
		GPULayers:   *ngl,
		FlashAttn:   *flashAttn,
		CacheType:          *cacheType,
		Explain:            *explain,
		Reasoning:          *reasoning,
		ReasoningBudget:    *reasoningBudget,
		HasReasoningBudget: hasReasoningBudget,
		ChatTemplateKwargs: *chatTemplateKwargs,
		OllamaURL:          *ollamaURL,
		OllamaModel:        *model,
	}

	if *runEvalMode && *hybrid && *decisionModel != "" {
		t1Cfg := cfg
		t1Cfg.Model = *decisionModel
		if *decisionFile != "" {
			t1Cfg.HFRepo = *decisionModel
			t1Cfg.HFFile = *decisionFile
		}
		if err := executeHybridEval(ctx, t1Cfg, cfg, *evalDatasetPath, *evalOut, *batchSize, *decisionConf, *decisionMargin, *asJSON); err != nil {
			fatalf("hybrid eval failed: %v", err)
		}
		return
	}

	if *runEvalMode && *decisionModel != "" {
		dcfg := cfg
		dcfg.Model = *decisionModel
		if *decisionFile != "" {
			dcfg.HFRepo = *decisionModel
			dcfg.HFFile = *decisionFile
		}
		dcfg.ExtraArgs = append(append([]string(nil), dcfg.ExtraArgs...), "-b", "2048", "-ub", "2048")
		if err := executeDecisionEval(ctx, dcfg, *evalDatasetPath, *evalOut, *asJSON); err != nil {
			fatalf("decision eval failed: %v", err)
		}
		return
	}

	if *runEvalMode {
		if err := executeEval(ctx, cfg, *evalDatasetPath, *evalOut, *batchSize, *asJSON); err != nil {
			fatalf("eval failed: %v", err)
		}
		return
	}

	start := time.Now()
	client := NewAWClient(*awURL)
	buckets, err := client.ListBuckets(ctx)
	if err != nil {
		fatalf("list buckets: %v", err)
	}
	events, err := client.FetchAllEvents(ctx, buckets, *limit, *concurrency)
	if err != nil {
		fatalf("fetch events: %v", err)
	}
	classes, err := client.GetClasses(ctx)
	if err != nil {
		fatalf("get classes: %v", err)
	}

	report := BuildAuditReport(events, classes)
	items := PrepareItems(report, *mode, *minMinutes)
	scanElapsed := time.Since(start)

	if len(items) == 0 {
		fmt.Printf("Scanned %d events in %s (%.1f%% uncategorized). No items >= %.1fm for mode=%s.\n",
			report.TotalEvents, scanElapsed.Round(time.Millisecond), uncatPct(report), *minMinutes, *mode)
		return
	}

	categories := make([][]string, 0, len(classes))
	for _, c := range classes {
		if len(c.Name) > 0 {
			categories = append(categories, c.Name)
		}
	}

	if *decisionModel != "" {
		dcfg := cfg
		dcfg.Model = *decisionModel
		if *decisionFile != "" {
			dcfg.HFRepo = *decisionModel
			dcfg.HFFile = *decisionFile
		}
		dcfg.ExtraArgs = append(append([]string(nil), dcfg.ExtraArgs...), "-b", "2048", "-ub", "2048")
		if err := runLiveDecision(ctx, dcfg, client, classes, categories, report, items, scanElapsed, *backupDir, *decisionConf, *decisionMargin, *apply, *asJSON); err != nil {
			fatalf("live decision failed: %v", err)
		}
		return
	}

	eng, err := NewEngine(cfg)
	if err != nil {
		fatalf("init engine: %v", err)
	}
	if err := eng.Start(ctx); err != nil {
		fatalf("start engine: %v", err)
	}
	defer func() { _ = eng.Close() }()

	llmStart := time.Now()
	rawProposals, batches, err := RunBatches(ctx, eng, *mode, categories, items, *batchSize, *explain)
	if err != nil {
		fatalf("classify batches: %v", err)
	}
	llmElapsed := time.Since(llmStart)

	valid, rejected := ValidateProposals(rawProposals)
	merged := MergeClasses(classes, valid)

	var backupPath string
	if *apply && len(valid) > 0 {
		backupPath, err = client.ApplyClasses(ctx, *backupDir, merged)
		if err != nil {
			fatalf("apply classes: %v", err)
		}
	}

	if *asJSON {
		out := map[string]any{
			"scan_seconds": scanElapsed.Seconds(),
			"llm_seconds":  llmElapsed.Seconds(),
			"batches":      batches,
			"total_events": report.TotalEvents,
			"warnings":     report.Warnings,
			"proposals":    valid,
			"rejected":     rejected,
			"applied":      *apply && backupPath != "",
			"backup_path":  backupPath,
		}
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(out)
		return
	}

	fmt.Printf("Scanned %d events in %s (%.1f%% uncategorized) | %d items sent across %d batches in %s\n",
		report.TotalEvents, scanElapsed.Round(time.Millisecond), uncatPct(report), len(items), batches, llmElapsed.Round(time.Millisecond))
	for _, w := range report.Warnings {
		fmt.Printf("WARN: %s\n", w)
	}
	fmt.Printf("\nValid proposals: %d | Rejected: %d\n", len(valid), len(rejected))
	for _, p := range valid {
		if p.Action == "keep" {
			continue
		}
		fmt.Printf("  [%s] %s -> %s  /%s/\n", p.Action, p.Key, strings.Join(p.Category, " > "), p.Regex)
	}
	for _, r := range rejected {
		fmt.Printf("  [rejected] %s: %s\n", r.Proposal.Key, r.Reason)
	}
	if backupPath != "" {
		fmt.Printf("\nApplied updated classes. Backup written to: %s\n", backupPath)
	} else {
		fmt.Printf("\nDry run only. Re-run with --apply to update ActivityWatch (writes backup first).\n")
	}
}

func runLiveDecision(ctx context.Context, cfg EngineConfig, client *AWClient, classes []AwClass, categories [][]string, report AuditReport, items []ItemSummary, scanElapsed time.Duration, backupDir string, minConf, minMargin float64, apply, asJSON bool) error {
	eng, err := NewEngine(cfg)
	if err != nil {
		return err
	}
	if err := eng.Start(ctx); err != nil {
		return err
	}
	defer func() { _ = eng.Close() }()

	ls, ok := eng.(*LlamaServerEngine)
	if !ok {
		return fmt.Errorf("decision mode requires llama-server engine")
	}

	httpClient := &http.Client{Timeout: 2 * time.Minute}
	llmStart := time.Now()
	var rawProposals []Proposal
	var deferred []DecisionResult
	for _, it := range items {
		dec, err := ClassifyWithSystemOne(ctx, httpClient, ls.BaseURL(), cfg.Model, it, categories)
		if err != nil {
			return fmt.Errorf("classify %s: %w", it.Key, err)
		}
		if ShouldAcceptDecision(dec, minConf, minMargin) {
			rawProposals = append(rawProposals, Proposal{
				Key:      it.Key,
				Action:   "assign",
				Category: dec.Category,
				Regex:    BuildDeterministicRegex(it.Key, it.Source),
				Reason:   fmt.Sprintf("conf=%.2f margin=%.2f", dec.Confidence, dec.Margin),
			})
		} else {
			deferred = append(deferred, dec)
		}
	}
	llmElapsed := time.Since(llmStart)

	valid, rejected := ValidateProposals(rawProposals)
	merged := MergeClasses(classes, valid)

	var backupPath string
	if apply && len(valid) > 0 {
		backupPath, err = client.ApplyClasses(ctx, backupDir, merged)
		if err != nil {
			return err
		}
	}

	if asJSON {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(map[string]any{
			"scan_seconds": scanElapsed.Seconds(),
			"llm_seconds":  llmElapsed.Seconds(),
			"total_events": report.TotalEvents,
			"proposals":    valid,
			"rejected":     rejected,
			"deferred":     deferred,
			"applied":      apply && backupPath != "",
			"backup_path":  backupPath,
		})
	}

	fmt.Printf("Scanned %d events in %s (%.1f%% uncategorized) | %d items scored in %s\n",
		report.TotalEvents, scanElapsed.Round(time.Millisecond), uncatPct(report), len(items), llmElapsed.Round(time.Millisecond))
	fmt.Printf("\nAuto-accepted (conf>=%.2f, margin>=%.2f): %d | Deferred for weekly LLM: %d | Rejected: %d\n",
		minConf, minMargin, len(valid), len(deferred), len(rejected))
	for _, p := range valid {
		fmt.Printf("  [assign] %s -> %s  /%s/  (%s)\n", p.Key, strings.Join(p.Category, " > "), p.Regex, p.Reason)
	}
	for _, d := range deferred {
		fmt.Printf("  [defer]  %s  best=%s  (conf=%.2f margin=%.2f)\n", d.Key, strings.Join(d.Category, " > "), d.Confidence, d.Margin)
	}
	for _, r := range rejected {
		fmt.Printf("  [rejected] %s: %s\n", r.Proposal.Key, r.Reason)
	}
	if backupPath != "" {
		fmt.Printf("\nApplied updated classes. Backup written to: %s\n", backupPath)
	} else {
		fmt.Printf("\nDry run only. Re-run with --apply to update ActivityWatch (writes backup first).\n")
	}
	return nil
}

func executeHybridEval(ctx context.Context, t1Cfg, t2Cfg EngineConfig, datasetPath, outPath string, batchSize int, minConf, minMargin float64, asJSON bool) error {
	ds, err := LoadEvalDataset(datasetPath)
	if err != nil {
		return err
	}
	report, stats, err := RunHybridEval(ctx, t1Cfg, t2Cfg, ds, batchSize, minConf, minMargin)
	if err != nil {
		return err
	}
	if outPath != "" {
		if err := SaveEvalReport(outPath, report); err != nil {
			return err
		}
	}
	if asJSON {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(map[string]any{"report": report, "hybrid_stats": stats})
	}
	fmt.Print(FormatEvalMarkdown(report))
	fmt.Printf("\n### Hybrid Breakdown\n\n- **Tier 1:** `%d` auto-accepted in `%.1fs` (`conf >= %.2f`, `margin >= %.2f`)\n- **Tier 2:** `%d` escalated in `%.1fs`\n- **Total (incl. load/unload):** `%.1fs`\n",
		stats.Tier1Accepted, stats.Tier1Seconds, stats.MinConf, stats.MinMargin, stats.Tier2Handled, stats.Tier2Seconds, stats.TotalSeconds)
	return nil
}

func executeDecisionEval(ctx context.Context, cfg EngineConfig, datasetPath, outPath string, asJSON bool) error {
	ds, err := LoadEvalDataset(datasetPath)
	if err != nil {
		return err
	}
	eng, err := NewEngine(cfg)
	if err != nil {
		return err
	}
	if err := eng.Start(ctx); err != nil {
		return err
	}
	defer func() { _ = eng.Close() }()

	ls, ok := eng.(*LlamaServerEngine)
	if !ok {
		return fmt.Errorf("decision eval requires llama-server engine")
	}
	client := &http.Client{Timeout: 2 * time.Minute}
	report, decisions, sweep, err := RunDecisionEval(ctx, client, ls.BaseURL(), cfg.Model, ds, cfg)
	if err != nil {
		return err
	}
	if outPath != "" {
		if err := SaveEvalReport(outPath, report); err != nil {
			return err
		}
	}
	if asJSON {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(map[string]any{"report": report, "decisions": decisions, "threshold_sweep": sweep})
	}
	fmt.Print(FormatEvalMarkdown(report))
	fmt.Print(FormatDecisionSweepMarkdown(sweep))
	return nil
}

func executeEval(ctx context.Context, cfg EngineConfig, datasetPath, outPath string, batchSize int, asJSON bool) error {
	ds, err := LoadEvalDataset(datasetPath)
	if err != nil {
		return err
	}
	eng, err := NewEngine(cfg)
	if err != nil {
		return err
	}
	if err := eng.Start(ctx); err != nil {
		return err
	}
	defer func() { _ = eng.Close() }()

	report, err := RunEval(ctx, eng, ds, cfg, batchSize)
	if err != nil {
		return err
	}
	if outPath != "" {
		if err := SaveEvalReport(outPath, report); err != nil {
			return err
		}
	}
	if asJSON {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(report)
	}
	fmt.Print(FormatEvalMarkdown(report))
	return nil
}

func runCompare(paths string) error {
	var reports []EvalReport
	for _, raw := range strings.Split(paths, ",") {
		p := strings.TrimSpace(raw)
		if p == "" {
			continue
		}
		data, err := os.ReadFile(p)
		if err != nil {
			return err
		}
		var rep EvalReport
		if err := json.Unmarshal(data, &rep); err != nil {
			return fmt.Errorf("%s: %w", p, err)
		}
		reports = append(reports, rep)
	}
	fmt.Print(FormatEvalComparison(reports))
	return nil
}

func uncatPct(r AuditReport) float64 {
	if r.TotalSeconds <= 0 {
		return 0
	}
	return (r.UncategorizedSecs / r.TotalSeconds) * 100
}

func fatalf(format string, args ...any) {
	fmt.Fprintf(os.Stderr, "error: "+format+"\n", args...)
	os.Exit(1)
}
