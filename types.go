package main

import (
	"context"
	"encoding/json"
	"strconv"
	"strings"
	"time"
)

type AwRule struct {
	Type       string `json:"type"`
	Regex      string `json:"regex,omitempty"`
	IgnoreCase bool   `json:"ignore_case,omitempty"`
}

// FlexInt accepts either a JSON integer or numeric string (AW UI can save data.score as a string).
type FlexInt int

func (fi *FlexInt) UnmarshalJSON(data []byte) error {
	s := strings.TrimSpace(string(data))
	if s == "" || s == "null" {
		*fi = 0
		return nil
	}
	var n int
	if err := json.Unmarshal(data, &n); err == nil {
		*fi = FlexInt(n)
		return nil
	}
	var str string
	if err := json.Unmarshal(data, &str); err != nil {
		return err
	}
	str = strings.TrimSpace(str)
	if str == "" {
		*fi = 0
		return nil
	}
	parsed, err := strconv.Atoi(str)
	if err != nil {
		return err
	}
	*fi = FlexInt(parsed)
	return nil
}

type AwClassData struct {
	Color    string  `json:"color,omitempty"`
	Score    FlexInt `json:"score,omitempty"`
	Priority int     `json:"priority,omitempty"`
}

type AwClass struct {
	ID   int         `json:"id,omitempty"`
	Name []string    `json:"name"`
	Rule AwRule      `json:"rule"`
	Data AwClassData `json:"data,omitempty"`
}

type AwBucket struct {
	ID       string `json:"id"`
	Type     string `json:"type"`
	Hostname string `json:"hostname"`
	Client   string `json:"client"`
}

type AwEvent struct {
	ID        int64          `json:"id"`
	Timestamp time.Time      `json:"timestamp"`
	Duration  float64        `json:"duration"`
	Data      map[string]any `json:"data"`
}

type TaggedEvent struct {
	BucketID   string
	BucketType string
	Event      AwEvent
}

type ItemSummary struct {
	Key          string   `json:"key"`
	Source       string   `json:"source"`
	TotalSeconds float64  `json:"total_seconds"`
	EventCount   int      `json:"event_count"`
	SampleTitles []string `json:"sample_titles,omitempty"`
	Category     []string `json:"category,omitempty"`
	MatchedRegex string   `json:"matched_regex,omitempty"`
}

type Proposal struct {
	Key      string   `json:"key"`
	Action   string   `json:"action"`
	Category []string `json:"category"`
	Regex    string   `json:"regex"`
	Reason   string   `json:"reason,omitempty"`
	Issue    string   `json:"issue,omitempty"`
}

type RejectedProposal struct {
	Proposal Proposal `json:"proposal"`
	Reason   string   `json:"reason"`
}

type AuditReport struct {
	TotalEvents       int           `json:"total_events"`
	TotalSeconds      float64       `json:"total_seconds"`
	UncategorizedSecs float64       `json:"uncategorized_seconds"`
	Warnings          []string      `json:"warnings,omitempty"`
	Items             []ItemSummary `json:"items"`
}

type EvalItem struct {
	ID               string     `json:"id"`
	Item             ItemSummary `json:"item"`
	Mode             string     `json:"mode"`
	Difficulty       string     `json:"difficulty"`
	ExpectedAction   string     `json:"expected_action"`
	ExpectedCategory []string   `json:"expected_category"`
	AcceptableAlts   [][]string `json:"acceptable_alts,omitempty"`
	ExpectedIssue    string     `json:"expected_issue,omitempty"`
	MustMatch        []string   `json:"must_match,omitempty"`
	MustNotMatch     []string   `json:"must_not_match,omitempty"`
}

type EvalDataset struct {
	Name       string    `json:"name"`
	Version    string    `json:"version"`
	Categories []AwClass `json:"categories"`
	Items      []EvalItem `json:"items"`
}

type EvalResult struct {
	ID             string   `json:"id"`
	Key            string   `json:"key"`
	Difficulty     string   `json:"difficulty"`
	Mode           string   `json:"mode"`
	ExpectedAction string   `json:"expected_action"`
	ActualAction   string   `json:"actual_action"`
	ExpectedCat    []string `json:"expected_category"`
	ActualCat      []string `json:"actual_category"`
	ProposedRegex  string   `json:"proposed_regex"`
	ExactMatch     bool     `json:"exact_match"`
	Acceptable     bool     `json:"acceptable"`
	TopLevelMatch  bool     `json:"top_level_match"`
	ActionMatch    bool     `json:"action_match"`
	RegexValid     bool     `json:"regex_valid"`
	MustMatchOK    bool     `json:"must_match_ok"`
	FalsePositive  bool     `json:"false_positive"`
	Missing        bool     `json:"missing"`
}

type DifficultyStats struct {
	Count         int     `json:"count"`
	ExactRate     float64 `json:"exact_rate"`
	AcceptRate    float64 `json:"accept_rate"`
	TopLevelRate  float64 `json:"top_level_rate"`
	ActionRate    float64 `json:"action_rate"`
	RegexValid    float64 `json:"regex_valid"`
	FalsePosRate  float64 `json:"false_positive_rate"`
}

type EvalMetrics struct {
	Model          string                     `json:"model"`
	Engine         string                     `json:"engine"`
	BatchSize      int                        `json:"batch_size"`
	CtxSize        int                        `json:"ctx_size"`
	FlashAttn      string                     `json:"flash_attn"`
	CacheType      string                     `json:"cache_type"`
	Explain        string                     `json:"explain,omitempty"`
	TotalItems     int                        `json:"total_items"`
	ElapsedSeconds float64                    `json:"elapsed_seconds"`
	ItemsPerSec    float64                    `json:"items_per_sec"`
	AvgBatchSecs   float64                    `json:"avg_batch_secs"`
	Batches        int                        `json:"batches"`
	ExactRate      float64                    `json:"exact_rate"`
	AcceptRate     float64                    `json:"accept_rate"`
	TopLevelRate   float64                    `json:"top_level_rate"`
	ActionRate     float64                    `json:"action_rate"`
	RegexValidRate float64                    `json:"regex_valid_rate"`
	MustMatchRate  float64                    `json:"must_match_rate"`
	FalsePosRate   float64                    `json:"false_positive_rate"`
	MissingRate    float64                    `json:"missing_rate"`
	ByDifficulty   map[string]DifficultyStats `json:"by_difficulty"`
}

type EvalReport struct {
	Metrics EvalMetrics  `json:"metrics"`
	Results []EvalResult `json:"results"`
}

type Engine interface {
	Start(ctx context.Context) error
	CompleteJSON(ctx context.Context, systemPrompt, userPrompt string, schema json.RawMessage) (string, error)
	Close() error
}
