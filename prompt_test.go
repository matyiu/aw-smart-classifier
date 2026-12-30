package main

import (
	"context"
	"encoding/json"
	"errors"
	"reflect"
	"regexp"
	"strings"
	"testing"
)

type mockEngine struct {
	responses []string
	errs      []error
	calls     int
	schemas   []json.RawMessage
	sys       []string
	users     []string
}

func (m *mockEngine) Start(ctx context.Context) error { return nil }
func (m *mockEngine) Close() error                    { return nil }
func (m *mockEngine) CompleteJSON(ctx context.Context, systemPrompt, userPrompt string, schema json.RawMessage) (string, error) {
	i := m.calls
	m.calls++
	m.sys = append(m.sys, systemPrompt)
	m.users = append(m.users, userPrompt)
	m.schemas = append(m.schemas, schema)
	if i < len(m.errs) && m.errs[i] != nil {
		return "", m.errs[i]
	}
	if i < len(m.responses) {
		return m.responses[i], nil
	}
	return `{"proposals":[]}`, nil
}

func TestProposalResponseSchema(t *testing.T) {
	raw := ProposalResponseSchema()
	var schema map[string]any
	if err := json.Unmarshal(raw, &schema); err != nil {
		t.Fatalf("schema is not valid JSON: %v", err)
	}
	if schema["additionalProperties"] != false {
		t.Fatalf("expected root additionalProperties=false, got %v", schema["additionalProperties"])
	}
	props, ok := schema["properties"].(map[string]any)
	if !ok {
		t.Fatalf("missing properties object")
	}
	proposalsProp, ok := props["proposals"].(map[string]any)
	if !ok {
		t.Fatalf("missing proposals property")
	}
	items, ok := proposalsProp["items"].(map[string]any)
	if !ok {
		t.Fatalf("missing proposals.items object")
	}
	if items["additionalProperties"] != false {
		t.Fatalf("expected item additionalProperties=false, got %v", items["additionalProperties"])
	}
	itemProps, ok := items["properties"].(map[string]any)
	if !ok {
		t.Fatalf("missing item properties")
	}
	for _, field := range []string{"key", "action", "category", "new_category", "issue"} {
		if _, exists := itemProps[field]; !exists {
			t.Errorf("missing required item property %q", field)
		}
	}
	for _, excluded := range []string{"regex", "reason"} {
		if _, exists := itemProps[excluded]; exists {
			t.Errorf("default schema should not ask LLM to emit %q", excluded)
		}
	}

	catSchema := ProposalResponseSchemaForCategories("none", [][]string{{"Work", "Coding"}, {"Media", "Video"}})
	var cs struct {
		Properties struct {
			Proposals struct {
				Items struct {
					Properties struct {
						Category struct {
							Enum []string `json:"enum"`
						} `json:"category"`
					} `json:"properties"`
				} `json:"items"`
			} `json:"proposals"`
		} `json:"properties"`
	}
	if err := json.Unmarshal(catSchema, &cs); err != nil {
		t.Fatalf("catSchema invalid: %v", err)
	}
	wantEnum := []string{"Work > Coding", "Media > Video", "NEW"}
	if !reflect.DeepEqual(cs.Properties.Proposals.Items.Properties.Category.Enum, wantEnum) {
		t.Fatalf("enum = %v, want %v", cs.Properties.Proposals.Items.Properties.Category.Enum, wantEnum)
	}

	for _, mode := range []string{"before", "after"} {
		var s struct {
			Properties struct {
				Proposals struct {
					Items struct {
						Required []string `json:"required"`
					} `json:"items"`
				} `json:"proposals"`
			} `json:"properties"`
		}
		if err := json.Unmarshal(ProposalResponseSchemaFor(mode), &s); err != nil {
			t.Fatalf("explain=%s schema invalid: %v", mode, err)
		}
		req := s.Properties.Proposals.Items.Required
		if mode == "before" && !reflect.DeepEqual(req, []string{"key", "reason", "action", "category", "new_category", "issue"}) {
			t.Fatalf("explain=before order = %v", req)
		}
		if mode == "after" && !reflect.DeepEqual(req, []string{"key", "action", "category", "new_category", "reason", "issue"}) {
			t.Fatalf("explain=after order = %v", req)
		}
	}

	raw[0] = 'X'
	if ProposalResponseSchema()[0] != '{' {
		t.Fatalf("ProposalResponseSchema must return a copy")
	}
}

func TestBuildPrompts(t *testing.T) {
	cats := [][]string{
		{"Work", "Coding"},
		{"Comms", "Email"},
	}
	batch := []ItemSummary{
		{
			Key:          "github.com",
			Source:       "web",
			TotalSeconds: 600,
			EventCount:   10,
			SampleTitles: []string{"PR #1"},
			Category:     []string{"Work", "Coding"},
			MatchedRegex: `github\.com`,
		},
	}

	sysU, userU := BuildPrompts("uncategorized", cats, batch)
	for _, want := range []string{"Work > Coding", "Comms > Email", "assign", "new_category", "deterministically"} {
		if !strings.Contains(sysU, want) {
			t.Errorf("uncategorized system prompt missing %q:\n%s", want, sysU)
		}
	}
	if !strings.Contains(userU, `"github.com"`) {
		t.Errorf("user prompt missing item key:\n%s", userU)
	}

	sysF, userF := BuildPrompts("full", cats, batch)
	for _, want := range []string{"keep", "reclassify", "false_positive", "false_negative"} {
		if !strings.Contains(sysF, want) {
			t.Errorf("full system prompt missing %q:\n%s", want, sysF)
		}
	}
	if !strings.Contains(userF, `"matched_regex"`) {
		t.Errorf("full user prompt missing matched_regex:\n%s", userF)
	}
}

func TestRunBatches(t *testing.T) {
	items := make([]ItemSummary, 15)
	for i := range items {
		items[i] = ItemSummary{Key: "item-" + string(rune('a'+i))}
	}

	eng := &mockEngine{
		responses: []string{
			"<think>reasoning here</think>\n```json\n{\"proposals\":[{\"key\":\"item-a\",\"action\":\"assign\",\"category\":\"Work\",\"new_category\":\"\",\"issue\":\"\"}]}\n```",
			`{"proposals":[{"key":"item-m","action":"keep","category":"Work","new_category":"","issue":""}]}`,
		},
	}

	props, batches, err := RunBatches(context.Background(), eng, "uncategorized", [][]string{{"Work"}}, items, 0)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if batches < 2 || eng.calls < 2 {
		t.Fatalf("expected at least 2 batches (default size 12 + missing retries), got batches=%d calls=%d", batches, eng.calls)
	}
	if len(props) != 2 {
		t.Fatalf("expected 2 proposals, got %d", len(props))
	}
	if props[0].Key != "item-a" || props[0].Regex != `\bitem[\s_-]+a\b` || props[1].Action != "keep" || props[1].Regex != "" {
		t.Fatalf("unexpected proposals: %+v", props)
	}

	emptyProps, emptyBatches, err := RunBatches(context.Background(), eng, "uncategorized", nil, nil, 5)
	if err != nil || emptyBatches != 0 || len(emptyProps) != 0 {
		t.Fatalf("expected empty result, got %v %d %v", emptyProps, emptyBatches, err)
	}

	errEng := &mockEngine{errs: []error{errors.New("boom")}}
	if _, _, err := RunBatches(context.Background(), errEng, "uncategorized", nil, items[:2], 5); err == nil {
		t.Fatalf("expected engine error to propagate")
	}
}

func TestValidateProposals(t *testing.T) {
	in := []Proposal{
		{Key: "ok-keep", Action: "keep", Category: []string{"Work"}, Regex: ""},
		{Key: "ok-assign", Action: "assign", Category: []string{"Work", "Code"}, Regex: `github\.com`},
		{Key: "bad-cat", Action: "assign", Category: nil, Regex: `github\.com`},
		{Key: "bad-empty-regex", Action: "assign", Category: []string{"Work"}, Regex: "   "},
		{Key: "bad-re2", Action: "assign", Category: []string{"Work"}, Regex: `[unclosed`},
		{Key: "bad-star", Action: "assign", Category: []string{"Work"}, Regex: `.*`},
		{Key: "bad-plus", Action: "assign", Category: []string{"Work"}, Regex: `.+`},
		{Key: "bad-short", Action: "assign", Category: []string{"Work"}, Regex: `go`},
		{Key: "bad-tld", Action: "assign", Category: []string{"Work"}, Regex: `com`},
		{Key: "bad-tld-dot", Action: "assign", Category: []string{"Work"}, Regex: `\.org$`},
		{Key: "bad-generic", Action: "assign", Category: []string{"Work"}, Regex: `mail`},
		{Key: "bad-generic-wb", Action: "assign", Category: []string{"Work"}, Regex: `\bcode\b`},
		{Key: "bad-generic-case", Action: "assign", Category: []string{"Work"}, Regex: `(?i)Chat`},
	}

	valid, rejected := ValidateProposals(in)
	if len(valid) != 2 {
		t.Fatalf("expected 2 valid proposals, got %d: %+v", len(valid), valid)
	}
	if len(rejected) != len(in)-2 {
		t.Fatalf("expected %d rejected proposals, got %d: %+v", len(in)-2, len(rejected), rejected)
	}
}

func TestDecodeProposalsEnumAndNew(t *testing.T) {
	cats := [][]string{{"Work", "Coding"}, {"Media", "Video"}}
	raw := `{"proposals":[
		{"key":"a","action":"assign","category":"work > coding","new_category":"","issue":""},
		{"key":"b","action":"new_category","category":"NEW","new_category":"Finance > Banking","issue":""}
	]}`
	got, err := decodeProposals(raw, cats)
	if err != nil {
		t.Fatalf("decodeProposals error: %v", err)
	}
	if !reflect.DeepEqual(got[0].Category, []string{"Work", "Coding"}) {
		t.Fatalf("expected canonical casing, got %v", got[0].Category)
	}
	if !reflect.DeepEqual(got[1].Category, []string{"Finance", "Banking"}) {
		t.Fatalf("expected split NEW category, got %v", got[1].Category)
	}
}

func TestBuildDeterministicRegex(t *testing.T) {
	cases := []struct {
		key    string
		source string
		match  []string
		reject []string
	}{
		{
			key:    "code-oss",
			source: "window",
			match:  []string{"Code - OSS", "code-oss"},
			reject: []string{"codecanyon.net", "codewars.com"},
		},
		{
			key:    "android-studio",
			source: "window",
			match:  []string{"Android Studio", "android-studio"},
			reject: []string{"androidpolice.com", "studio.youtube.com"},
		},
		{
			key:    "youtube.com/watch?v=go-concurrency",
			source: "web",
			match:  []string{"youtube.com/watch?v=go-concurrency"},
			reject: []string{"netflix", "youtube.com/watch?v=pasta-recipe"},
		},
		{
			key:    "https://github.com",
			source: "web",
			match:  []string{"https://github.com/foo/bar", "github.com"},
			reject: []string{"mygithub.com", "gitlab.com"},
		},
	}

	for _, tc := range cases {
		pat := BuildDeterministicRegex(tc.key, tc.source)
		if pat == "" {
			t.Fatalf("empty regex for %q", tc.key)
		}
		re, err := regexp.Compile("(?i)" + pat)
		if err != nil {
			t.Fatalf("invalid RE2 %q for %q: %v", pat, tc.key, err)
		}
		for _, m := range tc.match {
			if !re.MatchString(m) {
				t.Errorf("pattern %q (from %q) should match %q", pat, tc.key, m)
			}
		}
		for _, r := range tc.reject {
			if re.MatchString(r) {
				t.Errorf("pattern %q (from %q) should reject %q", pat, tc.key, r)
			}
		}
	}
}

func TestMergeClassesIdempotentAndPreservesMetadata(t *testing.T) {
	existing := []AwClass{
		{
			ID:   7,
			Name: []string{"Work", "Coding"},
			Rule: AwRule{Type: "regex", Regex: `github\.com`, IgnoreCase: false},
			Data: AwClassData{Color: "#112233", Score: 10, Priority: 5},
		},
	}
	proposals := []Proposal{
		{Key: "ignore-keep", Action: "keep", Category: []string{"Work", "Coding"}, Regex: `ignored`},
		{Key: "ignore-invalid", Action: "assign", Category: []string{"Work", "Coding"}, Regex: `[bad`},
		{Key: "dup", Action: "assign", Category: []string{"work", "coding"}, Regex: `github\.com`},
		{Key: "add", Action: "assign", Category: []string{"WORK", "CODING"}, Regex: `gitlab\.com`},
		{Key: "new", Action: "new_category", Category: []string{"Media", "Video"}, Regex: `youtube\.com`},
		{Key: "new-dup", Action: "new_category", Category: []string{"media", "video"}, Regex: `vimeo\.com`},
	}

	once := MergeClasses(existing, proposals)
	if existing[0].Rule.Regex != `github\.com` || len(existing) != 1 {
		t.Fatalf("MergeClasses mutated existing input: %+v", existing)
	}
	if len(once) != 2 {
		t.Fatalf("expected 2 classes, got %d: %+v", len(once), once)
	}

	work := once[0]
	if work.ID != 7 || work.Data.Color != "#112233" || work.Data.Score != 10 || work.Data.Priority != 5 || work.Rule.IgnoreCase != false {
		t.Fatalf("expected metadata preserved, got %+v", work)
	}
	if work.Rule.Regex != `github\.com|gitlab\.com` {
		t.Fatalf("unexpected merged regex: %q", work.Rule.Regex)
	}

	media := once[1]
	if !media.Rule.IgnoreCase || media.Rule.Type != "regex" {
		t.Fatalf("expected new class to default to regex with IgnoreCase=true, got %+v", media)
	}
	if media.Rule.Regex != `youtube\.com|vimeo\.com` {
		t.Fatalf("unexpected new class regex: %q", media.Rule.Regex)
	}

	twice := MergeClasses(once, proposals)
	if !reflect.DeepEqual(once, twice) {
		t.Fatalf("MergeClasses is not idempotent:\nonce:  %+v\ntwice: %+v", once, twice)
	}
}
