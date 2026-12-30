package main

import (
	"fmt"
	"net/url"
	"regexp"
	"sort"
	"strings"
)

const (
	maxTitleRunes   = 80
	maxSampleTitles = 3
)

type compiledRule struct {
	class    AwClass
	re       *regexp.Regexp
	index    int
	depth    int
	priority int
}

func CompileRules(classes []AwClass) ([]compiledRule, []string) {
	rules := make([]compiledRule, 0, len(classes))
	var warnings []string

	for i, c := range classes {
		if c.Rule.Type != "regex" || c.Rule.Regex == "" {
			continue
		}
		pattern := c.Rule.Regex
		if c.Rule.IgnoreCase {
			pattern = "(?i)" + pattern
		}
		re, err := regexp.Compile(pattern)
		if err != nil {
			warnings = append(warnings, fmt.Sprintf("invalid regex in class %q (%q): %v", strings.Join(c.Name, " > "), c.Rule.Regex, err))
			continue
		}
		rules = append(rules, compiledRule{
			class:    c,
			re:       re,
			index:    i,
			depth:    len(c.Name),
			priority: c.Data.Priority,
		})
	}

	return rules, warnings
}

func ClassifyEvent(rules []compiledRule, te TaggedEvent) (*compiledRule, string, string, string) {
	rawApp := stringField(te.Event.Data, "app")
	rawURL := stringField(te.Event.Data, "url")
	rawTitle := stringField(te.Event.Data, "title")

	source := "window"
	if te.BucketType == "web.tab.current" || strings.TrimSpace(rawURL) != "" {
		source = "web"
	}

	var key string
	if source == "web" {
		key = extractHost(rawURL)
		if key == "" {
			key = strings.TrimSpace(rawTitle)
		}
	} else {
		key = strings.TrimSpace(rawApp)
		if key == "" {
			key = strings.TrimSpace(rawTitle)
		}
	}

	title := truncateRunes(strings.TrimSpace(rawTitle), maxTitleRunes)

	parts := make([]string, 0, 3)
	for _, s := range []string{rawApp, rawURL, rawTitle} {
		if s != "" {
			parts = append(parts, s)
		}
	}
	haystack := strings.Join(parts, " ")

	var best *compiledRule
	for i := range rules {
		r := &rules[i]
		if !r.re.MatchString(haystack) {
			continue
		}
		// AW precedence: highest explicit priority, then deepest category path, then earliest rule index.
		if best == nil ||
			r.priority > best.priority ||
			(r.priority == best.priority && r.depth > best.depth) ||
			(r.priority == best.priority && r.depth == best.depth && r.index < best.index) {
			best = r
		}
	}

	return best, source, key, title
}

func BuildAuditReport(events []TaggedEvent, classes []AwClass) AuditReport {
	rules, warnings := CompileRules(classes)

	type itemAcc struct {
		summary ItemSummary
		seen    map[string]bool
		bestDur float64
	}

	byKey := make(map[string]*itemAcc)
	report := AuditReport{
		TotalEvents: len(events),
		Warnings:    warnings,
	}

	for _, te := range events {
		matched, source, key, title := ClassifyEvent(rules, te)
		dur := te.Event.Duration
		if dur < 0 {
			dur = 0
		}

		report.TotalSeconds += dur
		if matched == nil {
			report.UncategorizedSecs += dur
		}

		mapKey := source + "|" + key
		acc, ok := byKey[mapKey]
		if !ok {
			acc = &itemAcc{
				summary: ItemSummary{
					Key:    key,
					Source: source,
				},
				seen:    make(map[string]bool, maxSampleTitles),
				bestDur: -1,
			}
			byKey[mapKey] = acc
		}

		acc.summary.TotalSeconds += dur
		acc.summary.EventCount++

		if title != "" && len(acc.summary.SampleTitles) < maxSampleTitles && !acc.seen[title] {
			acc.seen[title] = true
			acc.summary.SampleTitles = append(acc.summary.SampleTitles, title)
		}

		if matched != nil && (len(acc.summary.Category) == 0 || dur > acc.bestDur) {
			acc.bestDur = dur
			acc.summary.Category = append([]string(nil), matched.class.Name...)
			acc.summary.MatchedRegex = matched.class.Rule.Regex
		}
	}

	items := make([]ItemSummary, 0, len(byKey))
	for _, acc := range byKey {
		items = append(items, acc.summary)
	}
	sort.Slice(items, func(i, j int) bool {
		if items[i].TotalSeconds != items[j].TotalSeconds {
			return items[i].TotalSeconds > items[j].TotalSeconds
		}
		if items[i].Source != items[j].Source {
			return items[i].Source < items[j].Source
		}
		return items[i].Key < items[j].Key
	})

	report.Items = items
	return report
}

func PrepareItems(report AuditReport, mode string, minMinutes float64) []ItemSummary {
	minSecs := minMinutes * 60
	out := make([]ItemSummary, 0)
	for _, item := range report.Items {
		if item.TotalSeconds < minSecs {
			continue
		}
		if mode == "uncategorized" && len(item.Category) > 0 {
			continue
		}
		if mode == "full" || mode == "uncategorized" {
			out = append(out, item)
		}
	}
	return out
}

func stringField(data map[string]any, key string) string {
	if data == nil {
		return ""
	}
	v, ok := data[key]
	if !ok || v == nil {
		return ""
	}
	s, ok := v.(string)
	if !ok {
		return ""
	}
	return s
}

func extractHost(raw string) string {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return ""
	}
	u, err := url.Parse(raw)
	if err == nil && u.Hostname() != "" {
		return strings.ToLower(u.Hostname())
	}
	if !strings.Contains(raw, "://") {
		u, err = url.Parse("https://" + raw)
		if err == nil && u.Hostname() != "" {
			return strings.ToLower(u.Hostname())
		}
	}
	return ""
}

func truncateRunes(s string, max int) string {
	r := []rune(s)
	if len(r) <= max {
		return s
	}
	return string(r[:max])
}
