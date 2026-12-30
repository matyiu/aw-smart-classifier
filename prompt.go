package main

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"regexp"
	"strings"
	"time"
)

const defaultBatchSize = 12

var proposalSchema = json.RawMessage(`{
  "type": "object",
  "additionalProperties": false,
  "required": ["proposals"],
  "properties": {
    "proposals": {
      "type": "array",
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": ["key", "action", "category", "reason", "issue"],
        "properties": {
          "key": { "type": "string" },
          "action": { "type": "string", "enum": ["assign", "new_category", "reclassify", "keep"] },
          "category": { "type": "array", "items": { "type": "string" } },
          "reason": { "type": "string" },
          "issue": { "type": "string", "enum": ["", "false_positive", "false_negative"] }
        }
      }
    }
  }
}`)

var rejectedExactPatterns = map[string]string{
	".*":    "overly broad wildcard pattern",
	".+":    "overly broad wildcard pattern",
	"com":   "bare TLD is too broad",
	"org":   "bare TLD is too broad",
	"net":   "bare TLD is too broad",
	"io":    "bare TLD is too broad",
	"app":   "bare TLD/generic term is too broad",
	"code":  "generic single-word pattern causes false positives",
	"mail":  "generic single-word pattern causes false positives",
	"git":   "generic single-word pattern causes false positives",
	"web":   "generic single-word pattern causes false positives",
	"video": "generic single-word pattern causes false positives",
	"home":  "generic single-word pattern causes false positives",
	"docs":  "generic single-word pattern causes false positives",
	"chat":  "generic single-word pattern causes false positives",
}

func normalizeExplainMode(explain string) string {
	switch strings.ToLower(strings.TrimSpace(explain)) {
	case "before":
		return "before"
	case "after":
		return "after"
	default:
		return "none"
	}
}

func ProposalResponseSchema() json.RawMessage {
	return ProposalResponseSchemaFor("none")
}

func ProposalResponseSchemaFor(explain string) json.RawMessage {
	switch normalizeExplainMode(explain) {
	case "before":
		return json.RawMessage(`{
  "type": "object",
  "additionalProperties": false,
  "required": ["proposals"],
  "properties": {
    "proposals": {
      "type": "array",
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": ["key", "reason", "action", "category", "issue"],
        "properties": {
          "key": { "type": "string" },
          "reason": { "type": "string" },
          "action": { "type": "string", "enum": ["assign", "new_category", "reclassify", "keep"] },
          "category": { "type": "array", "items": { "type": "string" } },
          "issue": { "type": "string", "enum": ["", "false_positive", "false_negative"] }
        }
      }
    }
  }
}`)
	case "after":
		out := make(json.RawMessage, len(proposalSchema))
		copy(out, proposalSchema)
		return out
	default:
		return json.RawMessage(`{
  "type": "object",
  "additionalProperties": false,
  "required": ["proposals"],
  "properties": {
    "proposals": {
      "type": "array",
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": ["key", "action", "category", "issue"],
        "properties": {
          "key": { "type": "string" },
          "action": { "type": "string", "enum": ["assign", "new_category", "reclassify", "keep"] },
          "category": { "type": "array", "items": { "type": "string" } },
          "issue": { "type": "string", "enum": ["", "false_positive", "false_negative"] }
        }
      }
    }
  }
}`)
	}
}

func BuildPrompts(mode string, categories [][]string, batch []ItemSummary) (systemPrompt, userPrompt string) {
	var catLines []string
	for _, cat := range categories {
		if len(cat) == 0 {
			continue
		}
		catLines = append(catLines, "- "+strings.Join(cat, " > "))
	}

	var sys strings.Builder
	sys.WriteString("Classify ActivityWatch items into categories using strict JSON.\n")
	sys.WriteString("Rules:\n")
	sys.WriteString("- Copy each item's exact key verbatim.\n")
	sys.WriteString("- Do not invent unnecessary new categories; prefer the best matching existing category.\n")
	sys.WriteString("- Regex rules are generated deterministically by the host, so only return the classification.\n")

	if mode == "full" {
		sys.WriteString("Mode: full audit. Review each item's current category and matched_regex. ")
		sys.WriteString("Return action=\"keep\" with issue=\"\" if accurate, or action=\"reclassify\" with issue=\"false_positive\" or \"false_negative\".\n")
	} else {
		sys.WriteString("Mode: uncategorized. Return action=\"assign\" for an existing category or action=\"new_category\" with a concise hierarchy (issue=\"\").\n")
	}

	if len(catLines) > 0 {
		sys.WriteString("Categories:\n")
		sys.WriteString(strings.Join(catLines, "\n"))
		sys.WriteString("\n")
	}

	data, _ := json.Marshal(batch)
	userPrompt = "Items:\n" + string(data)
	return sys.String(), userPrompt
}

type proposalEnvelope struct {
	Proposals []Proposal `json:"proposals"`
}

func stripLLMWrapper(raw string) string {
	s := strings.TrimSpace(raw)
	for {
		start := strings.Index(s, "<think>")
		if start == -1 {
			break
		}
		end := strings.Index(s[start:], "</think>")
		if end == -1 {
			break
		}
		s = strings.TrimSpace(s[:start] + s[start+end+len("</think>"):])
	}
	if strings.HasPrefix(s, "```") {
		if nl := strings.IndexByte(s, '\n'); nl != -1 {
			s = s[nl+1:]
		}
		if fence := strings.LastIndex(s, "```"); fence != -1 {
			s = s[:fence]
		}
		s = strings.TrimSpace(s)
	}
	return s
}

func RunBatches(ctx context.Context, eng Engine, mode string, categories [][]string, items []ItemSummary, batchSize int, explain ...string) ([]Proposal, int, error) {
	if len(items) == 0 {
		return nil, 0, nil
	}
	if batchSize <= 0 {
		batchSize = defaultBatchSize
	}
	exp := "none"
	if len(explain) > 0 {
		exp = normalizeExplainMode(explain[0])
	}

	schema := ProposalResponseSchemaFor(exp)
	var all []Proposal
	batches := 0
	totalBatches := (len(items) + batchSize - 1) / batchSize
	start := time.Now()

	for i := 0; i < len(items); i += batchSize {
		end := i + batchSize
		if end > len(items) {
			end = len(items)
		}
		batches++

		props, used, err := runBatchWithSplit(ctx, eng, mode, categories, items[i:end], schema)
		if err != nil {
			return all, batches, fmt.Errorf("batch %d: %w", batches, err)
		}
		if used > 1 {
			batches += used - 1
		}
		all = append(all, props...)
		elapsed := time.Since(start).Seconds()
		doneItems := end
		eta := (elapsed / float64(doneItems)) * float64(len(items)-doneItems)
		fmt.Fprintf(os.Stderr, "[%s] batch %d/%d (%d/%d items) | el %.1fs | eta %.1fs\n", mode, batches, totalBatches, doneItems, len(items), elapsed, eta)
	}

	return all, batches, nil
}

func runBatchWithSplit(ctx context.Context, eng Engine, mode string, categories [][]string, batch []ItemSummary, schema json.RawMessage) ([]Proposal, int, error) {
	sysPrompt, userPrompt := BuildPrompts(mode, categories, batch)
	raw, err := eng.CompleteJSON(ctx, sysPrompt, userPrompt, schema)
	if err != nil {
		return nil, 1, err
	}

	var env proposalEnvelope
	cleaned := stripLLMWrapper(raw)
	if err := json.Unmarshal([]byte(cleaned), &env); err == nil {
		attachDeterministicRegexes(env.Proposals, batch)
		return env.Proposals, 1, nil
	} else if len(batch) <= 1 {
		return nil, 1, fmt.Errorf("decode JSON: %w", err)
	}

	mid := len(batch) / 2
	fmt.Fprintf(os.Stderr, "  [retry] splitting truncated/invalid batch of %d -> %d + %d\n", len(batch), mid, len(batch)-mid)
	left, lb, lerr := runBatchWithSplit(ctx, eng, mode, categories, batch[:mid], schema)
	if lerr != nil {
		return nil, 1 + lb, lerr
	}
	right, rb, rerr := runBatchWithSplit(ctx, eng, mode, categories, batch[mid:], schema)
	if rerr != nil {
		return nil, 1 + lb + rb, rerr
	}
	return append(left, right...), lb + rb, nil
}

func isASCIIWord(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9') || b == '_'
}

func BuildDeterministicRegex(key, source string) string {
	s := strings.TrimSpace(key)
	lower := strings.ToLower(s)
	if strings.HasPrefix(lower, "https://") {
		s = s[len("https://"):]
	} else if strings.HasPrefix(lower, "http://") {
		s = s[len("http://"):]
	}
	if s == "" {
		return ""
	}

	var pattern string
	if strings.EqualFold(source, "web") || strings.ContainsAny(s, "./") {
		pattern = regexp.QuoteMeta(s)
	} else {
		tokens := strings.FieldsFunc(s, func(r rune) bool {
			return r == ' ' || r == '\t' || r == '-' || r == '_'
		})
		if len(tokens) == 0 {
			pattern = regexp.QuoteMeta(s)
		} else {
			escaped := make([]string, len(tokens))
			for i, tok := range tokens {
				escaped[i] = regexp.QuoteMeta(tok)
			}
			pattern = strings.Join(escaped, `[\s_-]+`)
		}
	}

	if isASCIIWord(s[0]) {
		pattern = `\b` + pattern
	}
	if isASCIIWord(s[len(s)-1]) {
		pattern += `\b`
	}
	return pattern
}

func attachDeterministicRegexes(proposals []Proposal, batch []ItemSummary) {
	sourceByKey := make(map[string]string, len(batch))
	for _, it := range batch {
		sourceByKey[strings.ToLower(strings.TrimSpace(it.Key))] = it.Source
	}
	for i := range proposals {
		if strings.EqualFold(strings.TrimSpace(proposals[i].Action), "keep") {
			proposals[i].Regex = ""
			continue
		}
		src := sourceByKey[strings.ToLower(strings.TrimSpace(proposals[i].Key))]
		proposals[i].Regex = BuildDeterministicRegex(proposals[i].Key, src)
	}
}

func normalizePatternForCheck(pattern string) string {
	s := strings.ToLower(strings.TrimSpace(pattern))
	// Strip inline flags, anchors, and word boundaries so wrapped traps like \bmail\b are caught.
	for strings.HasPrefix(s, "(?i)") {
		s = strings.TrimPrefix(s, "(?i)")
	}
	s = strings.TrimPrefix(s, "^")
	s = strings.TrimSuffix(s, "$")
	s = strings.TrimPrefix(s, `\b`)
	s = strings.TrimSuffix(s, `\b`)
	s = strings.TrimPrefix(s, `\.`)
	s = strings.TrimSuffix(s, `\.`)
	return strings.TrimSpace(s)
}

func ValidateProposals(proposals []Proposal) ([]Proposal, []RejectedProposal) {
	var valid []Proposal
	var rejected []RejectedProposal

	for _, p := range proposals {
		if p.Action == "keep" {
			valid = append(valid, p)
			continue
		}
		if len(p.Category) == 0 {
			rejected = append(rejected, RejectedProposal{Proposal: p, Reason: "empty category"})
			continue
		}
		pattern := strings.TrimSpace(p.Regex)
		if pattern == "" {
			rejected = append(rejected, RejectedProposal{Proposal: p, Reason: "empty regex"})
			continue
		}
		if _, err := regexp.Compile(pattern); err != nil {
			rejected = append(rejected, RejectedProposal{Proposal: p, Reason: "invalid RE2 regex: " + err.Error()})
			continue
		}
		if len(pattern) < 3 {
			rejected = append(rejected, RejectedProposal{Proposal: p, Reason: "regex shorter than 3 characters"})
			continue
		}
		norm := normalizePatternForCheck(pattern)
		if reason, bad := rejectedExactPatterns[pattern]; bad {
			rejected = append(rejected, RejectedProposal{Proposal: p, Reason: reason})
			continue
		}
		if reason, bad := rejectedExactPatterns[norm]; bad {
			rejected = append(rejected, RejectedProposal{Proposal: p, Reason: reason})
			continue
		}
		valid = append(valid, p)
	}

	return valid, rejected
}

func categoryKey(name []string) string {
	return strings.ToLower(strings.Join(name, " > "))
}

func containsRegexBranch(existing, candidate string) bool {
	for _, part := range strings.Split(existing, "|") {
		if part == candidate {
			return true
		}
	}
	return false
}

func MergeClasses(existing []AwClass, proposals []Proposal) []AwClass {
	merged := make([]AwClass, len(existing))
	index := make(map[string]int, len(existing))
	for i, c := range existing {
		cp := c
		cp.Name = append([]string(nil), c.Name...)
		merged[i] = cp
		index[categoryKey(cp.Name)] = i
	}

	for _, p := range proposals {
		if p.Action == "keep" {
			continue
		}
		if len(p.Category) == 0 {
			continue
		}
		pattern := strings.TrimSpace(p.Regex)
		if pattern == "" {
			continue
		}
		if _, err := regexp.Compile(pattern); err != nil {
			continue
		}

		key := categoryKey(p.Category)
		if idx, ok := index[key]; ok {
			cur := merged[idx].Rule.Regex
			if cur == "" {
				merged[idx].Rule.Regex = pattern
			} else if !containsRegexBranch(cur, pattern) {
				merged[idx].Rule.Regex = cur + "|" + pattern
			}
			continue
		}

		nameCopy := append([]string(nil), p.Category...)
		merged = append(merged, AwClass{
			Name: nameCopy,
			Rule: AwRule{
				Type:       "regex",
				Regex:      pattern,
				IgnoreCase: true,
			},
		})
		index[key] = len(merged) - 1
	}

	return merged
}
