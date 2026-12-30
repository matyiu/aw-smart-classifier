package main

import (
	"reflect"
	"strings"
	"testing"
	"unicode/utf8"
)

func TestCompileRules_IgnoreCaseAndInvalidWarning(t *testing.T) {
	classes := []AwClass{
		{
			Name: []string{"Work", "Code"},
			Rule: AwRule{Type: "regex", Regex: "vscode", IgnoreCase: true},
		},
		{
			Name: []string{"Broken"},
			Rule: AwRule{Type: "regex", Regex: "[unclosed"},
		},
		{
			Name: []string{"None"},
			Rule: AwRule{Type: "none"},
		},
		{
			Name: []string{"Empty"},
			Rule: AwRule{Type: "regex", Regex: ""},
		},
	}

	rules, warnings := CompileRules(classes)
	if len(rules) != 1 {
		t.Fatalf("expected 1 compiled rule, got %d", len(rules))
	}
	if len(warnings) != 1 {
		t.Fatalf("expected 1 warning, got %d: %v", len(warnings), warnings)
	}
	if !strings.Contains(warnings[0], "Broken") {
		t.Fatalf("expected warning to mention Broken, got %q", warnings[0])
	}
	if !rules[0].re.MatchString("VSCode") {
		t.Fatalf("expected ignore_case rule to match VSCode")
	}
	if rules[0].depth != 2 || rules[0].index != 0 {
		t.Fatalf("unexpected depth/index: depth=%d index=%d", rules[0].depth, rules[0].index)
	}
}

func TestClassifyEvent_Precedence(t *testing.T) {
	t.Run("explicit priority overrides depth", func(t *testing.T) {
		classes := []AwClass{
			{
				Name: []string{"Work", "Code", "Deep"},
				Rule: AwRule{Type: "regex", Regex: "github"},
			},
			{
				Name: []string{"Override"},
				Rule: AwRule{Type: "regex", Regex: "github"},
				Data: AwClassData{Priority: 10},
			},
		}
		rules, _ := CompileRules(classes)
		matched, _, _, _ := ClassifyEvent(rules, TaggedEvent{
			BucketType: "web.tab.current",
			Event: AwEvent{Data: map[string]any{
				"url": "https://github.com/org/repo",
			}},
		})
		if matched == nil || !reflect.DeepEqual(matched.class.Name, []string{"Override"}) {
			t.Fatalf("expected Override, got %+v", matched)
		}
	})

	t.Run("deepest match overrides parent", func(t *testing.T) {
		classes := []AwClass{
			{
				Name: []string{"Work"},
				Rule: AwRule{Type: "regex", Regex: "github"},
			},
			{
				Name: []string{"Work", "Code", "PR"},
				Rule: AwRule{Type: "regex", Regex: "github\\.com/.*/pull"},
			},
		}
		rules, _ := CompileRules(classes)
		matched, _, _, _ := ClassifyEvent(rules, TaggedEvent{
			BucketType: "web.tab.current",
			Event: AwEvent{Data: map[string]any{
				"url": "https://github.com/org/repo/pull/42",
			}},
		})
		if matched == nil || !reflect.DeepEqual(matched.class.Name, []string{"Work", "Code", "PR"}) {
			t.Fatalf("expected Work > Code > PR, got %+v", matched)
		}
	})

	t.Run("list order tie breaker", func(t *testing.T) {
		classes := []AwClass{
			{
				Name: []string{"First"},
				Rule: AwRule{Type: "regex", Regex: "docs"},
			},
			{
				Name: []string{"Second"},
				Rule: AwRule{Type: "regex", Regex: "docs"},
			},
		}
		rules, _ := CompileRules(classes)
		matched, _, _, _ := ClassifyEvent(rules, TaggedEvent{
			BucketType: "currentwindow",
			Event: AwEvent{Data: map[string]any{
				"app":   "chrome",
				"title": "Project docs",
			}},
		})
		if matched == nil || !reflect.DeepEqual(matched.class.Name, []string{"First"}) {
			t.Fatalf("expected First, got %+v", matched)
		}
	})
}

func TestClassifyEvent_ExtractionAndFallback(t *testing.T) {
	t.Run("web hostname lowercase", func(t *testing.T) {
		_, source, key, title := ClassifyEvent(nil, TaggedEvent{
			BucketType: "web.tab.current",
			Event: AwEvent{Data: map[string]any{
				"url":   "https://Docs.GitHub.COM:8443/en/actions",
				"title": "  GitHub Actions  ",
			}},
		})
		if source != "web" {
			t.Fatalf("expected source web, got %q", source)
		}
		if key != "docs.github.com" {
			t.Fatalf("expected docs.github.com, got %q", key)
		}
		if title != "GitHub Actions" {
			t.Fatalf("expected trimmed title, got %q", title)
		}
	})

	t.Run("window event with url counts as web", func(t *testing.T) {
		_, source, key, _ := ClassifyEvent(nil, TaggedEvent{
			BucketType: "currentwindow",
			Event: AwEvent{Data: map[string]any{
				"url": "https://Example.ORG/page",
				"app": "Firefox",
			}},
		})
		if source != "web" || key != "example.org" {
			t.Fatalf("expected web/example.org, got %q/%q", source, key)
		}
	})

	t.Run("window app fallback to title", func(t *testing.T) {
		_, source, key, title := ClassifyEvent(nil, TaggedEvent{
			BucketType: "currentwindow",
			Event: AwEvent{Data: map[string]any{
				"app":   "   ",
				"title": "  Untitled Window  ",
			}},
		})
		if source != "window" || key != "Untitled Window" || title != "Untitled Window" {
			t.Fatalf("unexpected result: source=%q key=%q title=%q", source, key, title)
		}
	})

	t.Run("title truncated to 80 runes", func(t *testing.T) {
		longTitle := strings.Repeat("á", 100)
		_, _, _, title := ClassifyEvent(nil, TaggedEvent{
			BucketType: "currentwindow",
			Event: AwEvent{Data: map[string]any{
				"app":   "App",
				"title": longTitle,
			}},
		})
		if utf8.RuneCountInString(title) != 80 {
			t.Fatalf("expected 80 runes, got %d", utf8.RuneCountInString(title))
		}
	})
}

func TestBuildAuditReport_AggregationAndSorting(t *testing.T) {
	classes := []AwClass{
		{
			Name: []string{"Work", "Code"},
			Rule: AwRule{Type: "regex", Regex: "Code"},
		},
		{
			Name: []string{"Invalid"},
			Rule: AwRule{Type: "regex", Regex: "("},
		},
	}

	events := []TaggedEvent{
		{
			BucketType: "currentwindow",
			Event: AwEvent{
				Duration: 120,
				Data:     map[string]any{"app": "Code", "title": "main.go"},
			},
		},
		{
			BucketType: "currentwindow",
			Event: AwEvent{
				Duration: 60,
				Data:     map[string]any{"app": "Code", "title": "main.go"},
			},
		},
		{
			BucketType: "currentwindow",
			Event: AwEvent{
				Duration: 60,
				Data:     map[string]any{"app": "Code", "title": "classify.go"},
			},
		},
		{
			BucketType: "currentwindow",
			Event: AwEvent{
				Duration: 60,
				Data:     map[string]any{"app": "Code", "title": "aw.go"},
			},
		},
		{
			BucketType: "currentwindow",
			Event: AwEvent{
				Duration: 60,
				Data:     map[string]any{"app": "Code", "title": "ignored.go"},
			},
		},
		{
			BucketType: "web.tab.current",
			Event: AwEvent{
				Duration: 500,
				Data:     map[string]any{"url": "https://news.ycombinator.com", "title": "HN"},
			},
		},
	}

	report := BuildAuditReport(events, classes)
	if report.TotalEvents != 6 {
		t.Fatalf("expected 6 events, got %d", report.TotalEvents)
	}
	if report.TotalSeconds != 860 {
		t.Fatalf("expected 860 total seconds, got %v", report.TotalSeconds)
	}
	if report.UncategorizedSecs != 500 {
		t.Fatalf("expected 500 uncategorized seconds, got %v", report.UncategorizedSecs)
	}
	if len(report.Warnings) != 1 {
		t.Fatalf("expected 1 warning, got %v", report.Warnings)
	}
	if len(report.Items) != 2 {
		t.Fatalf("expected 2 items, got %d", len(report.Items))
	}
	if report.Items[0].Key != "news.ycombinator.com" || report.Items[0].TotalSeconds != 500 {
		t.Fatalf("expected HN first, got %+v", report.Items[0])
	}
	codeItem := report.Items[1]
	if codeItem.Key != "Code" || codeItem.EventCount != 5 || codeItem.TotalSeconds != 360 {
		t.Fatalf("unexpected Code item: %+v", codeItem)
	}
	if !reflect.DeepEqual(codeItem.SampleTitles, []string{"main.go", "classify.go", "aw.go"}) {
		t.Fatalf("unexpected sample titles: %v", codeItem.SampleTitles)
	}
	if !reflect.DeepEqual(codeItem.Category, []string{"Work", "Code"}) {
		t.Fatalf("unexpected category: %v", codeItem.Category)
	}
}

func TestPrepareItems_ModeAndMinMinutes(t *testing.T) {
	report := AuditReport{
		Items: []ItemSummary{
			{Key: "big-uncat", Source: "web", TotalSeconds: 600},
			{Key: "big-cat", Source: "window", TotalSeconds: 600, Category: []string{"Work"}},
			{Key: "small-uncat", Source: "web", TotalSeconds: 120},
		},
	}

	uncat := PrepareItems(report, "uncategorized", 5)
	if len(uncat) != 1 || uncat[0].Key != "big-uncat" {
		t.Fatalf("expected [big-uncat], got %+v", uncat)
	}

	full := PrepareItems(report, "full", 5)
	if len(full) != 2 || full[0].Key != "big-uncat" || full[1].Key != "big-cat" {
		t.Fatalf("expected [big-uncat big-cat], got %+v", full)
	}

	none := PrepareItems(report, "full", 20)
	if len(none) != 0 {
		t.Fatalf("expected empty slice, got %+v", none)
	}
}
